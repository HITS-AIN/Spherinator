import pytest
import spherinator.losses.perceptional_loss as perceptual_module
import torch
from torch import nn


class Capture(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = None

    def forward(self, value):
        self.value = value
        return value


class TinyVGG:
    def __init__(self, capture):
        self.features = nn.Sequential(capture)


def test_perceptual_loss_applies_imagenet_normalization(monkeypatch):
    capture = Capture()
    monkeypatch.setattr(perceptual_module, "vgg16", lambda **_kwargs: TinyVGG(capture))
    loss = perceptual_module.PerceptualLoss(layers=(0,), weights=(1.0,))
    image = torch.ones(1, 1, 4, 4)

    assert loss(image, image) == 0
    expected = (torch.ones(1, 3, 4, 4) - loss.mean) / loss.std
    assert torch.allclose(capture.value, expected)


def test_perceptual_loss_normalization_not_in_state_dict(monkeypatch):
    monkeypatch.setattr(perceptual_module, "vgg16", lambda **_kwargs: TinyVGG(Capture()))
    loss = perceptual_module.PerceptualLoss(layers=(0,), weights=(1.0,))

    assert "mean" not in loss.state_dict()
    assert "std" not in loss.state_dict()


def test_perceptual_loss_validates_configuration(monkeypatch):
    monkeypatch.setattr(perceptual_module, "vgg16", lambda **_kwargs: TinyVGG(Capture()))

    with pytest.raises(ValueError, match="same length"):
        perceptual_module.PerceptualLoss(layers=(0,), weights=(1.0, 2.0))


def test_perceptual_loss_folds_extra_channels_into_batch(monkeypatch):
    capture = Capture()
    monkeypatch.setattr(perceptual_module, "vgg16", lambda **_kwargs: TinyVGG(capture))
    loss = perceptual_module.PerceptualLoss(layers=(0,), weights=(1.0,))
    image = torch.rand(2, 5, 4, 4)

    assert loss(image, image) == 0
    assert capture.value.shape == (10, 3, 4, 4)


def test_perceptual_loss_multichannel_is_mean_of_channel_losses(monkeypatch):
    torch.manual_seed(0)
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
    monkeypatch.setattr(perceptual_module, "vgg16", lambda **_kwargs: TinyVGG(conv))
    loss = perceptual_module.PerceptualLoss(layers=(0,), weights=(1.0,))
    x = torch.rand(2, 5, 8, 8)
    target = torch.rand(2, 5, 8, 8)

    per_channel = [loss(x[:, c : c + 1], target[:, c : c + 1]) for c in range(5)]
    assert torch.allclose(loss(x, target), torch.stack(per_channel).mean())


@pytest.mark.parametrize(
    ("x_shape", "target_shape"),
    [((1, 2, 4, 4), (1, 3, 4, 4)), ((2, 4, 4), (2, 4, 4))],
)
def test_perceptual_loss_validates_input_shapes(monkeypatch, x_shape, target_shape):
    monkeypatch.setattr(perceptual_module, "vgg16", lambda **_kwargs: TinyVGG(Capture()))
    loss = perceptual_module.PerceptualLoss(layers=(0,), weights=(1.0,))

    with pytest.raises(ValueError, match="matching NCHW shapes"):
        loss(torch.rand(*x_shape), torch.rand(*target_shape))
