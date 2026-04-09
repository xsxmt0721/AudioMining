import csv
import os
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from mutagen import File as MutagenFile


def resolve_env_path(var_name: str) -> Path:
	"""Read a required path variable from .env and return an absolute Path."""
	value = os.getenv(var_name)
	if not value:
		raise ValueError(f"Missing required environment variable: {var_name}")
	return Path(value).expanduser().resolve()


def iter_mp3_files(root: Path) -> Iterable[Path]:
	"""Yield all MP3 files under root recursively (case-insensitive extension)."""
	for dirpath, _, filenames in os.walk(root):
		for filename in filenames:
			if filename.lower().endswith(".mp3"):
				yield Path(dirpath) / filename


def extract_info_rows(audio) -> list[tuple[str, str]]:
	"""Extract technical stream info from mutagen audio.info."""
	rows: list[tuple[str, str]] = []
	info = getattr(audio, "info", None)
	if info is None:
		return rows

	for attr in dir(info):
		if attr.startswith("_"):
			continue
		try:
			value = getattr(info, attr)
		except Exception:
			continue
		if callable(value):
			continue
		rows.append((f"info.{attr}", str(value)))
	return rows


def extract_tag_rows(audio) -> list[tuple[str, str]]:
	"""Extract all available tag entries from mutagen tags."""
	rows: list[tuple[str, str]] = []
	tags = getattr(audio, "tags", None)
	if tags is None:
		return rows

	try:
		items = tags.items()
	except Exception:
		return rows

	for key, value in items:
		if isinstance(value, (list, tuple)):
			if not value:
				rows.append((str(key), ""))
			else:
				for item in value:
					rows.append((str(key), str(item)))
		else:
			rows.append((str(key), str(value)))
	return rows


def write_csv(output_path: Path, rows: list[tuple[str, str]]) -> None:
	output_path.parent.mkdir(parents=True, exist_ok=True)
	with output_path.open("w", newline="", encoding="utf-8-sig") as f:
		writer = csv.writer(f)
		writer.writerow(["field", "value"])
		writer.writerows(rows)


def main() -> None:
	load_dotenv()

	data_dir = resolve_env_path("DATA_DIR")
	meta_dir = resolve_env_path("META_DIR")

	if not data_dir.exists() or not data_dir.is_dir():
		raise NotADirectoryError(f"DATA_DIR does not exist or is not a directory: {data_dir}")

	processed = 0
	skipped = 0

	for mp3_path in iter_mp3_files(data_dir):
		try:
			audio = MutagenFile(mp3_path, easy=False)
			if audio is None:
				skipped += 1
				print(f"[SKIP] Unable to parse: {mp3_path}")
				continue

			rows: list[tuple[str, str]] = [("source_file", str(mp3_path))]
			rows.extend(extract_info_rows(audio))
			rows.extend(extract_tag_rows(audio))

			relative_path = mp3_path.relative_to(data_dir)
			output_csv = (meta_dir / relative_path).with_suffix(".csv")
			write_csv(output_csv, rows)

			processed += 1
			print(f"[OK] {mp3_path} -> {output_csv}")
		except Exception as exc:
			skipped += 1
			print(f"[ERROR] {mp3_path}: {exc}")

	print(f"Done. Processed: {processed}, Skipped: {skipped}")


if __name__ == "__main__":
	main()
