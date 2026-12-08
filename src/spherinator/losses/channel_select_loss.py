import torch
from torch import nn


class ChannelSelectLoss(nn.Module):
    """Apply a loss to selected channels (dimension 1) of the input and the target.

    Combined with :class:`CombinedLoss`, it gives the parts of a multi-channel image their own
    loss and weight, e.g. an RGB perceptual loss on channels 0-2 and a grayscale perceptual loss on
    channel 3 of a stacked star and gas image.

    Args:
        loss: Loss applied to ``x[:, channels]`` and ``target[:, channels]``.
        channels: Indices of the channels to select, in the order passed to ``loss``.
    """

    def __init__(self, loss: nn.Module, channels: list[int]):
        if not channels:
            raise ValueError("channels must not be empty")
        if any(channel < 0 for channel in channels):
            raise ValueError("channels must be non-negative")
        super().__init__()
        self.loss = loss
        self.channels = list(channels)

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or max(self.channels) >= x.shape[1]:
            raise ValueError(f"channels {self.channels} out of range for input of shape {tuple(x.shape)}")
        return self.loss(x[:, self.channels], target[:, self.channels])
