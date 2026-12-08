"""Per-sample tensor transforms, usable as ``Column`` transforms or as ``sample_transform`` of the :class:`DataModule`."""

import torch


class MinMaxNormalize:
    """Normalize a tensor to [0, 1], treating constant tensors as zero."""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        denominator = (tensor.max() - tensor.min()).clamp_min(torch.finfo(tensor.dtype).eps)
        return (tensor - tensor.min()) / denominator


class AbsMaxNormalize:
    """Normalize a tensor by its largest absolute value."""

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        denominator = tensor.abs().max().clamp_min(torch.finfo(tensor.dtype).eps)
        return tensor / denominator


class ConcatChannels:
    """Concatenate the columns of a sample into one tensor along ``dim``.

    Use it as the ``sample_transform`` of the :class:`DataModule` to stack several image columns
    into one multi-channel image, e.g. an RGB and a grayscale column into a 4-channel tensor. The
    channel order follows the order of the columns.

    Args:
        dim: Dimension to concatenate along. Defaults to 0, the channel axis of a ``(C, H, W)`` sample.
    """

    def __init__(self, dim: int = 0):
        self.dim = dim

    def __call__(self, sample: list[torch.Tensor] | tuple[torch.Tensor, ...] | dict[str, torch.Tensor]) -> torch.Tensor:
        tensors = list(sample.values()) if isinstance(sample, dict) else list(sample)
        if not tensors:
            raise ValueError("ConcatChannels needs at least one column")
        return torch.cat(tensors, dim=self.dim)
