import math

import torch
from torch import nn


def adapt_input_conv(conv: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Return a copy of ``conv`` that accepts ``in_channels`` input channels.

    The pretrained weights are reused: for a single channel they are summed over the input
    channels, so a grayscale image gives the same activations as the image repeated to every
    original channel. For any other channel count they are repeated along the input channel
    axis and rescaled by ``conv.in_channels / in_channels`` to keep the activation magnitude.
    """
    if in_channels < 1:
        raise ValueError(f"in_channels must be at least 1, got {in_channels}")
    if conv.groups != 1:
        raise ValueError("Only convolutions with groups=1 can be adapted")
    if in_channels == conv.in_channels:
        return conv

    weight = conv.weight.detach()
    if in_channels == 1:
        new_weight = weight.sum(dim=1, keepdim=True)
    else:
        repeats = math.ceil(in_channels / conv.in_channels)
        new_weight = weight.repeat(1, repeats, 1, 1)[:, :in_channels] * (conv.in_channels / in_channels)

    new_conv = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        new_conv.weight.copy_(new_weight)
        if conv.bias is not None:
            new_conv.bias.copy_(conv.bias)
    new_conv.weight.requires_grad_(conv.weight.requires_grad)
    if conv.bias is not None:
        new_conv.bias.requires_grad_(conv.bias.requires_grad)
    return new_conv
