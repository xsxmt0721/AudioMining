import csv
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
import torchaudio
from dotenv import load_dotenv
from torchaudio import transforms as T

import config


def _set_csv_field_size_limit() -> None:
	# Some MP3 metadata (e.g., embedded artwork) can exceed the default CSV field limit.
	max_int = sys.maxsize
	while True:
		try:
			csv.field_size_limit(max_int)
			break
		except OverflowError:
			max_int = max_int // 10


def _resolve_env_path(var_name: str) -> Path:
	value = os.getenv(var_name)
	if not value:
		raise ValueError(f"Missing required environment variable: {var_name}")
	return Path(value).expanduser().resolve()


def _iter_mp3_files(root: Path):
	for dirpath, _, filenames in os.walk(root):
		for filename in filenames:
			if filename.lower().endswith(".mp3"):
				yield Path(dirpath) / filename


def _read_metadata_csv(csv_path: Path) -> dict[str, str]:
	metadata: dict[str, str] = {}
	if not csv_path.exists():
		return metadata

	_set_csv_field_size_limit()

	with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
		reader = csv.DictReader(f)
		for row in reader:
			key = (row.get("field") or "").strip()
			value = (row.get("value") or "").strip()
			if key:
				metadata[key] = value
	return metadata


def _metadata_value(metadata: dict[str, str], *keys: str) -> str | None:
	for key in keys:
		if key in metadata:
			return metadata[key]
	return None


def _to_bool(value: str | None) -> bool | None:
	if value is None:
		return None
	text = value.strip().lower()
	if text in {"true", "1", "yes", "y"}:
		return True
	if text in {"false", "0", "no", "n"}:
		return False
	return None


def _to_int(value: str | None) -> int | None:
	if value is None or not value.strip():
		return None
	try:
		return int(float(value.strip()))
	except ValueError:
		return None


def _build_mel_transform() -> T.MelSpectrogram:
	return T.MelSpectrogram(
		sample_rate=config.sample_rate,
		n_fft=config.n_fft,
		win_length=config.win_length,
		hop_length=config.hop_length,
		n_mels=config.n_mels,
		f_min=config.f_min,
		f_max=config.f_max,
		power=config.power,
	)


def _normalize_feature(feature: torch.Tensor) -> torch.Tensor:
	std = float(config.feature_std)
	if std == 0.0:
		raise ValueError("config.feature_std cannot be 0.")
	feature = torch.log(feature + 1e-6) 
	return (feature - float(config.feature_mean)) / std


def _load_audio(path: Path) -> tuple[torch.Tensor, int]:
	"""Load audio with librosa to avoid torchcodec dependency in torchaudio.load."""
	# sr=None keeps the original sampling rate; mono=False preserves channel layout.
	audio_np, sample_rate = librosa.load(str(path), sr=None, mono=False)

	# Keep behavior aligned with torchaudio.load(normalize=True): peak normalization.
	peak = float(np.max(np.abs(audio_np))) if np.size(audio_np) > 0 else 0.0
	if peak > 0.0:
		audio_np = audio_np / peak

	if audio_np.ndim == 1:
		waveform = torch.from_numpy(audio_np).to(torch.float32).unsqueeze(0)
	elif audio_np.ndim == 2:
		waveform = torch.from_numpy(audio_np).to(torch.float32)
	else:
		raise ValueError(f"Unexpected audio shape from librosa: {audio_np.shape}")

	return waveform, int(sample_rate)


def main() -> None:
	load_dotenv()

	data_dir = _resolve_env_path("DATA_DIR")
	meta_dir = _resolve_env_path("META_DIR")
	processed_dir = _resolve_env_path("PROCESSED_DIR")

	if not data_dir.exists() or not data_dir.is_dir():
		raise NotADirectoryError(f"DATA_DIR does not exist or is not a directory: {data_dir}")

	mel_transform = _build_mel_transform()
	processed_count = 0
	skipped_count = 0

	for mp3_path in _iter_mp3_files(data_dir):
		relative_path = mp3_path.relative_to(data_dir)
		metadata_csv_path = (meta_dir / relative_path).with_suffix(".csv")
		metadata = _read_metadata_csv(metadata_csv_path)

		sketchy = _to_bool(_metadata_value(metadata, "info.sketchy", "info_sketchy"))
		if sketchy is not False:
			skipped_count += 1
			print(f"[SKIP] sketchy!=False or missing sketchy flag: {mp3_path}")
			continue

		try:
			waveform, loaded_sample_rate = _load_audio(mp3_path)

			channels_from_meta = _to_int(_metadata_value(metadata, "info.channels", "info_channels"))
			is_multichannel = (
				channels_from_meta is not None and channels_from_meta > 1
			) or (waveform.dim() > 1 and waveform.size(0) > 1)

			if is_multichannel:
				waveform = waveform.mean(dim=0, keepdim=True)

			sample_rate_from_meta = _to_int(
				_metadata_value(metadata, "info.sample_rate", "info_sample_rate")
			)
			source_sample_rate = sample_rate_from_meta or int(loaded_sample_rate)

			if source_sample_rate != config.sample_rate:
				waveform = torchaudio.functional.resample(
					waveform,
					orig_freq=source_sample_rate,
					new_freq=config.sample_rate,
				)

			mel = mel_transform(waveform)
			mel = _normalize_feature(mel)

			output_path = (processed_dir / relative_path).with_suffix(".pt")
			output_path.parent.mkdir(parents=True, exist_ok=True)
			torch.save(mel, output_path)

			processed_count += 1
			print(f"[OK] {mp3_path} -> {output_path}")
		except Exception as exc:
			skipped_count += 1
			print(f"[ERROR] {mp3_path}: {exc}")

	print(f"Done. Processed: {processed_count}, Skipped: {skipped_count}")


if __name__ == "__main__":
	main()
