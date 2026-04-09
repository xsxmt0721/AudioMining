import torch


def segment_energy_sum_squares(segment: torch.Tensor) -> torch.Tensor:
	"""Compute segment energy as sum of squared amplitudes."""
	return torch.sum(segment * segment)


def find_max_energy_window_start(feature: torch.Tensor, window_size: int) -> int:
	"""Find the start index of the max-energy window in O(length) time.

	Args:
		feature: Tensor with shape (1, n_mels, length).
		window_size: Sliding window length on the last dimension.

	Returns:
		Start index of the window with maximum energy.
	"""
	if feature.dim() != 3:
		raise ValueError(f"Expected feature dim=3, got shape: {tuple(feature.shape)}")
	if window_size <= 0:
		raise ValueError(f"window_size must be positive, got: {window_size}")

	length = int(feature.size(-1))
	if window_size > length:
		raise ValueError(
			f"window_size ({window_size}) cannot be greater than feature length ({length})"
		)

	# Aggregate energy along mel/channel dimensions -> shape (length,)
	per_frame_energy = (feature * feature).sum(dim=(0, 1))

	# Prefix-sum sliding window in O(length)
	prefix = torch.cumsum(per_frame_energy, dim=0)
	window_energies = prefix[window_size - 1 :].clone()
	if window_size < length:
		window_energies[1:] = window_energies[1:] - prefix[: length - window_size]

	start = int(torch.argmax(window_energies).item())
	return start
