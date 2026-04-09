import os
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from dotenv import load_dotenv
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import AutoModelForAudioClassification
from modelscope.hub.snapshot_download import snapshot_download
import umap
import hdbscan

import config
from utils.utils_math import find_max_energy_window_start, segment_energy_sum_squares


def _resolve_env_path(var_name: str) -> Path:
	value = os.getenv(var_name)
	if not value:
		raise ValueError(f"Missing required environment variable: {var_name}")
	return Path(value).expanduser().resolve()


def _select_device() -> torch.device:
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	print(f"Device: {device}")
	return device


def _load_ast_model() -> torch.nn.Module:
	model_source = str(getattr(config, "MODEL_SOURCE", "huggingface")).strip().lower()
	model_name = str(getattr(config, "MODEL_NAME", "")).strip()
	if not model_name:
		raise ValueError("config.MODEL_NAME is required")

	if model_source == "huggingface":
		model = AutoModelForAudioClassification.from_pretrained(model_name)
	elif model_source == "modelscope":
		model_dir = snapshot_download(model_name)
		model = AutoModelForAudioClassification.from_pretrained(model_dir)
	else:
		raise ValueError(f"Unsupported MODEL_SOURCE: {model_source}")

	return model


def _get_ast_backbone(model: torch.nn.Module) -> torch.nn.Module:
	if hasattr(model, "ast"):
		return model.ast
	if hasattr(model, "audio_spectrogram_transformer"):
		return model.audio_spectrogram_transformer
	raise AttributeError("Loaded model does not expose .ast or .audio_spectrogram_transformer")


def _to_fixed_length(feature: torch.Tensor, target_length: int = 1024) -> torch.Tensor:
	if feature.dim() != 3:
		raise ValueError(f"Expected tensor shape (1, 128, length), got: {tuple(feature.shape)}")

	length = int(feature.size(-1))
	if length == target_length:
		return feature

	if length < target_length:
		pad_len = target_length - length
		return torch.nn.functional.pad(feature, (0, pad_len), mode="constant", value=0.0)

	start = find_max_energy_window_start(feature, target_length)
	window = feature[:, :, start : start + target_length]
	_ = segment_energy_sum_squares(window)
	return window


def _extract_encoder_output(ast_model: torch.nn.Module, feature: torch.Tensor, device: torch.device) -> torch.Tensor:
	use_bf16 = bool(getattr(config, "USE_BF16", False)) and device.type == "cuda"
	feature = feature.to(device=device)

	with torch.no_grad():
		with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
			try:
				encoder_output = ast_model(input_values=feature)
			except Exception:
				# Fallback for checkpoints expecting (batch, time, mel)
				encoder_output = ast_model(input_values=feature.transpose(1, 2))

	if hasattr(encoder_output, "last_hidden_state"):
		return encoder_output.last_hidden_state
	if isinstance(encoder_output, (tuple, list)) and len(encoder_output) > 0:
		return encoder_output[0]
	raise ValueError("Unexpected AST encoder output format")


def _build_feature_matrices(embeddings: list[torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
	global_vectors: list[np.ndarray] = []
	pooled_vectors: list[np.ndarray] = []

	for embedding in embeddings:
		if embedding.dim() != 3:
			raise ValueError(f"Expected embedding dim=3, got: {tuple(embedding.shape)}")
		if embedding.size(0) != 1 or embedding.size(2) != 768:
			raise ValueError(f"Expected embedding shape (1, seq, 768), got: {tuple(embedding.shape)}")

		global_vec = embedding[:, 0, :]
		pooled_vec = embedding.mean(dim=1)

		global_vectors.append(global_vec.squeeze(0).cpu().numpy())
		pooled_vectors.append(pooled_vec.squeeze(0).cpu().numpy())

	global_matrix = np.stack(global_vectors, axis=0)
	pooled_matrix = np.stack(pooled_vectors, axis=0)
	return global_matrix, pooled_matrix


def _standardize_matrix(matrix: np.ndarray) -> np.ndarray:
	return StandardScaler().fit_transform(matrix)


def _run_umap(matrix: np.ndarray) -> np.ndarray:
	reducer = umap.UMAP(n_components=2, random_state=42)
	return reducer.fit_transform(matrix)


def _run_hdbscan(matrix: np.ndarray) -> np.ndarray:
	clusterer = hdbscan.HDBSCAN()
	return clusterer.fit_predict(matrix)


def _plot_results(
	global_2d: np.ndarray,
	pooled_2d: np.ndarray,
	global_labels: np.ndarray,
	pooled_labels: np.ndarray,
	output_dir: Path,
) -> None:
	fig, axes = plt.subplots(2, 2, figsize=(14, 10))

	axes[0, 0].scatter(global_2d[:, 0], global_2d[:, 1], s=10, alpha=0.8)
	axes[0, 0].set_title("Global Vector A UMAP")
	axes[0, 0].set_xlabel("UMAP-1")
	axes[0, 0].set_ylabel("UMAP-2")

	axes[0, 1].scatter(pooled_2d[:, 0], pooled_2d[:, 1], s=10, alpha=0.8)
	axes[0, 1].set_title("Pooled Vector B UMAP")
	axes[0, 1].set_xlabel("UMAP-1")
	axes[0, 1].set_ylabel("UMAP-2")

	sc1 = axes[1, 0].scatter(global_2d[:, 0], global_2d[:, 1], c=global_labels, s=10, cmap="tab20")
	axes[1, 0].set_title("Global Vector A HDBSCAN")
	axes[1, 0].set_xlabel("UMAP-1")
	axes[1, 0].set_ylabel("UMAP-2")
	fig.colorbar(sc1, ax=axes[1, 0], fraction=0.046, pad=0.04)

	sc2 = axes[1, 1].scatter(pooled_2d[:, 0], pooled_2d[:, 1], c=pooled_labels, s=10, cmap="tab20")
	axes[1, 1].set_title("Pooled Vector B HDBSCAN")
	axes[1, 1].set_xlabel("UMAP-1")
	axes[1, 1].set_ylabel("UMAP-2")
	fig.colorbar(sc2, ax=axes[1, 1], fraction=0.046, pad=0.04)

	fig.tight_layout()
	plot_path = output_dir / "umap_hdbscan_overview.png"
	fig.savefig(plot_path, dpi=200, bbox_inches="tight")
	plt.close(fig)


def _save_cluster_results(
	output_dir: Path,
	global_2d: np.ndarray,
	pooled_2d: np.ndarray,
	global_labels: np.ndarray,
	pooled_labels: np.ndarray,
) -> None:
	# Save compact binary artifacts.
	np.save(output_dir / "global_umap_2d.npy", global_2d)
	np.save(output_dir / "pooled_umap_2d.npy", pooled_2d)
	np.save(output_dir / "global_hdbscan_labels.npy", global_labels)
	np.save(output_dir / "pooled_hdbscan_labels.npy", pooled_labels)

	# Save human-readable tables.
	np.savetxt(
		output_dir / "global_umap_hdbscan.csv",
		np.column_stack([global_2d, global_labels]),
		delimiter=",",
		header="umap_x,umap_y,cluster_label",
		comments="",
	)
	np.savetxt(
		output_dir / "pooled_umap_hdbscan.csv",
		np.column_stack([pooled_2d, pooled_labels]),
		delimiter=",",
		header="umap_x,umap_y,cluster_label",
		comments="",
	)


def _save_song_clusters_json(
	output_dir: Path,
	song_names: list[str],
	global_labels: np.ndarray,
	pooled_labels: np.ndarray,
) -> None:
	def group_by_label(names: list[str], labels: np.ndarray) -> dict[str, list[str]]:
		grouped: dict[str, list[str]] = {}
		for name, label in zip(names, labels.tolist()):
			key = str(int(label))
			grouped.setdefault(key, []).append(name)
		for key in grouped:
			grouped[key].sort()
		return grouped

	result = {
		"global_clusters": group_by_label(song_names, global_labels),
		"pooled_clusters": group_by_label(song_names, pooled_labels),
	}

	json_path = output_dir / "song_clusters.json"
	with json_path.open("w", encoding="utf-8") as f:
		json.dump(result, f, ensure_ascii=False, indent=2)


def main() -> None:
	load_dotenv()
	processed_dir = _resolve_env_path("PROCESSED_DIR")
	output_dir = _resolve_env_path("OUTPUT_DIR")
	output_dir.mkdir(parents=True, exist_ok=True)

	if not processed_dir.exists() or not processed_dir.is_dir():
		raise NotADirectoryError(f"PROCESSED_DIR does not exist or is not a directory: {processed_dir}")

	device = _select_device()
	model = _load_ast_model().to(device)
	model.eval()
	ast_backbone = _get_ast_backbone(model)

	pt_files = sorted(processed_dir.rglob("*.pt"))
	if not pt_files:
		print(f"No .pt files found under: {processed_dir}")
		return

	song_names = [p.stem for p in pt_files]
	embeddings: list[torch.Tensor] = []
	progress = tqdm(pt_files, desc="Embedding", unit="file")
	for path in progress:
		feature = torch.load(path, map_location="cpu")
		if not isinstance(feature, torch.Tensor):
			raise TypeError(f"Expected Tensor in {path}, got: {type(feature).__name__}")

		feature = _to_fixed_length(feature, target_length=1024)
		embedding = _extract_encoder_output(ast_backbone, feature, device)
		if tuple(embedding.shape) != (1, 1214, 768):
			raise ValueError(f"Expected embedding shape (1, 1214, 768), got: {tuple(embedding.shape)} from {path}")
		embeddings.append(embedding.detach().to("cpu"))

	if not embeddings:
		print("No valid embeddings were extracted.")
		return

	global_matrix, pooled_matrix = _build_feature_matrices(embeddings)
	print(f"Global matrix shape: {global_matrix.shape}")
	print(f"Pooled matrix shape: {pooled_matrix.shape}")

	global_scaled = _standardize_matrix(global_matrix)
	pooled_scaled = _standardize_matrix(pooled_matrix)

	global_2d = _run_umap(global_scaled)
	pooled_2d = _run_umap(pooled_scaled)

	global_labels = _run_hdbscan(global_scaled)
	pooled_labels = _run_hdbscan(pooled_scaled)

	_save_cluster_results(output_dir, global_2d, pooled_2d, global_labels, pooled_labels)
	_save_song_clusters_json(output_dir, song_names, global_labels, pooled_labels)
	_plot_results(output_dir=output_dir, global_2d=global_2d, pooled_2d=pooled_2d, global_labels=global_labels, pooled_labels=pooled_labels)
	print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
	main()
