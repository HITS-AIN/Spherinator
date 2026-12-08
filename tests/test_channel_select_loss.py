import pytest
import torch
from spherinator.losses import ChannelSelectLoss, CombinedLoss
from torch import nn


def test_selects_channels():
    x = torch.rand(2, 4, 8, 8)
    target = torch.rand(2, 4, 8, 8)

    assert torch.isclose(ChannelSelectLoss(nn.MSELoss(), [0, 1, 2])(x, target), nn.MSELoss()(x[:, :3], target[:, :3]))
    assert torch.isclose(ChannelSelectLoss(nn.MSELoss(), [3])(x, target), nn.MSELoss()(x[:, 3:], target[:, 3:]))


def test_passes_selected_shape_to_loss():
    shapes = []

    class RecordingLoss(nn.Module):
        def forward(self, x, target):
            shapes.append((x.shape, target.shape))
            return (x - target).abs().mean()

    ChannelSelectLoss(RecordingLoss(), [3])(torch.rand(2, 4, 8, 8), torch.rand(2, 4, 8, 8))

    assert shapes == [((2, 1, 8, 8), (2, 1, 8, 8))]


def test_inside_combined_loss():
    x = torch.rand(2, 4, 8, 8)
    target = torch.rand(2, 4, 8, 8)
    loss = CombinedLoss(
        [ChannelSelectLoss(nn.MSELoss(), [0, 1, 2]), ChannelSelectLoss(nn.L1Loss(), [3])],
        [1.0, 2.0],
    )

    expected = nn.MSELoss()(x[:, :3], target[:, :3]) + 2.0 * nn.L1Loss()(x[:, 3:], target[:, 3:])
    assert torch.isclose(loss(x, target), expected)


def test_gradient_reaches_selected_channels_only():
    x = torch.rand(2, 4, 8, 8, requires_grad=True)

    ChannelSelectLoss(nn.MSELoss(), [3])(x, torch.zeros(2, 4, 8, 8)).backward()

    assert torch.all(x.grad[:, :3] == 0)
    assert torch.any(x.grad[:, 3] != 0)


@pytest.mark.parametrize("channels", [[], [-1], [0, -2]], ids=["empty", "negative", "mixed"])
def test_rejects_invalid_channels(channels):
    with pytest.raises(ValueError):
        ChannelSelectLoss(nn.MSELoss(), channels)


def test_rejects_out_of_range_channel():
    with pytest.raises(ValueError, match="out of range"):
        ChannelSelectLoss(nn.MSELoss(), [4])(torch.rand(2, 4, 8, 8), torch.rand(2, 4, 8, 8))
