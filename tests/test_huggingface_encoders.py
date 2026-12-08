import pytest
import torch
from spherinator.models import HuggingFaceResNetEncoder, HuggingFaceViTEncoder
from spherinator.models._input_conv import adapt_input_conv
from torch import nn
from transformers import ResNetConfig, ResNetModel, ViTConfig, ViTModel


@pytest.fixture(autouse=True)
def local_pretrained_models(monkeypatch):
    resnet = ResNetModel(ResNetConfig(hidden_sizes=[8, 16, 24, 32], depths=[1, 1, 1, 1]))
    vit = ViTModel(
        ViTConfig(
            image_size=32,
            patch_size=8,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
        )
    )
    monkeypatch.setattr(ResNetModel, "from_pretrained", lambda *_args, **_kwargs: resnet)
    monkeypatch.setattr(ViTModel, "from_pretrained", lambda *_args, **_kwargs: vit)


@pytest.mark.parametrize("output_dim", [None, 64])
def test_resnet_encoder_output_shape(output_dim):
    encoder = HuggingFaceResNetEncoder(output_dim=output_dim)
    x = torch.randn(2, 3, 128, 128)
    out = encoder(x)
    expected_dim = output_dim if output_dim is not None else 32
    assert out.shape == (2, expected_dim)


def test_resnet_encoder_freeze():
    encoder = HuggingFaceResNetEncoder(freeze=True)
    for param in encoder.resnet.parameters():
        assert not param.requires_grad


def test_resnet_encoder_example_input():
    encoder = HuggingFaceResNetEncoder()
    assert encoder.example_input_array.shape == (1, 3, 128, 128)


@pytest.mark.parametrize("output_dim", [None, 64])
def test_vit_encoder_output_shape(output_dim):
    encoder = HuggingFaceViTEncoder(output_dim=output_dim)
    x = torch.randn(2, 3, 32, 32)
    out = encoder(x)
    expected_dim = output_dim if output_dim is not None else 32
    assert out.shape == (2, expected_dim)


def test_vit_encoder_freeze():
    encoder = HuggingFaceViTEncoder(freeze=True)
    for param in encoder.vit.parameters():
        assert not param.requires_grad


def test_vit_encoder_example_input():
    encoder = HuggingFaceViTEncoder()
    assert encoder.example_input_array.shape == (1, 3, 32, 32)


class StateDictWeights:
    def __init__(self, state_dict):
        self.state_dict = state_dict

    def get_state_dict(self):
        return self.state_dict


def test_adapt_input_conv_single_channel_matches_repeated_input():
    conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
    adapted = adapt_input_conv(conv, 1)
    x = torch.randn(2, 1, 16, 16)
    assert adapted.in_channels == 1
    assert torch.allclose(adapted(x), conv(x.repeat(1, 3, 1, 1)), atol=1e-6)


def test_adapt_input_conv_more_channels_preserves_magnitude():
    conv = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
    adapted = adapt_input_conv(conv, 6)
    x = torch.randn(2, 3, 16, 16)
    assert adapted.in_channels == 6
    assert adapted.bias is None
    assert torch.allclose(adapted(x.repeat(1, 2, 1, 1)), conv(x), atol=1e-6)


def test_adapt_input_conv_same_channels_returns_conv():
    conv = nn.Conv2d(3, 8, kernel_size=3)
    assert adapt_input_conv(conv, 3) is conv


def test_adapt_input_conv_rejects_invalid_channels():
    with pytest.raises(ValueError, match="at least 1"):
        adapt_input_conv(nn.Conv2d(3, 8, kernel_size=3), 0)


@pytest.mark.parametrize("in_channels", [1, 5])
def test_resnet_encoder_in_channels(in_channels):
    encoder = HuggingFaceResNetEncoder(in_channels=in_channels)
    assert encoder.example_input_array.shape == (1, in_channels, 128, 128)
    out = encoder(torch.randn(2, in_channels, 128, 128))
    assert out.shape == (2, 32)


def test_resnet_encoder_in_channels_freeze():
    encoder = HuggingFaceResNetEncoder(in_channels=1, freeze=True)
    assert encoder.resnet.embedder.embedder.convolution.in_channels == 1
    for param in encoder.resnet.parameters():
        assert not param.requires_grad


def test_resnet_encoder_in_channels_loads_weights(monkeypatch):
    source = HuggingFaceResNetEncoder(in_channels=1, output_dim=64)
    state_dict = {key: value.clone() for key, value in source.state_dict().items()}
    fresh = ResNetModel(ResNetConfig(hidden_sizes=[8, 16, 24, 32], depths=[1, 1, 1, 1]))
    monkeypatch.setattr(ResNetModel, "from_pretrained", lambda *_args, **_kwargs: fresh)
    encoder = HuggingFaceResNetEncoder(in_channels=1, output_dim=64, weights=StateDictWeights(state_dict))
    for key, value in encoder.state_dict().items():
        assert torch.equal(value, state_dict[key])


@pytest.mark.parametrize("in_channels", [1, 5])
def test_vit_encoder_in_channels(in_channels):
    encoder = HuggingFaceViTEncoder(in_channels=in_channels)
    assert encoder.example_input_array.shape == (1, in_channels, 32, 32)
    out = encoder(torch.randn(2, in_channels, 32, 32))
    assert out.shape == (2, 32)
