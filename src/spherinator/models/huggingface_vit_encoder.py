import torch
from torch import nn
from transformers import ViTModel

from ._input_conv import adapt_input_conv
from .weights_provider import WeightsProvider


class HuggingFaceViTEncoder(nn.Module):
    """HuggingFaceViTEncoder is a PyTorch module that wraps a Hugging Face ViTModel to be used
    as an encoder in the Spherinator framework. It takes an image input and produces a
    fixed-size embedding vector. The CLS token from the ViT model is used as the output
    representation, and an optional linear projection can be applied on top of it to match a
    desired output dimension.

    Args:
        model_name (str): HuggingFace model name. Defaults to "google/vit-base-patch16-224".
        output_dim (Optional[int]): If set, adds a linear projection on top of the CLS token.
            Defaults to None (uses the model's hidden size directly).
        freeze (bool): Whether to freeze the ViT backbone weights. Defaults to False.
        weights (Optional[WeightsProvider]): Weights to load. Defaults to None.
        in_channels (int): Number of input image channels. If it differs from the pretrained
            model, the patch embedding is adapted from the pretrained weights. Defaults to 3.
    """

    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224",
        output_dim: int | None = None,
        freeze: bool = False,
        weights: WeightsProvider | None = None,
        in_channels: int = 3,
    ) -> None:
        super().__init__()

        self.vit = ViTModel.from_pretrained(model_name)

        patch = self.vit.embeddings.patch_embeddings
        patch.projection = adapt_input_conv(patch.projection, in_channels)
        patch.num_channels = in_channels
        self.vit.config.num_channels = in_channels

        hidden_size = self.vit.config.hidden_size
        self.output_dim = output_dim if output_dim is not None else hidden_size

        self.projection = nn.Linear(hidden_size, self.output_dim) if self.output_dim != hidden_size else nn.Identity()

        image_size = self.vit.config.image_size
        self.example_input_array = torch.randn(1, in_channels, image_size, image_size)

        if freeze:
            for param in self.vit.parameters():
                param.requires_grad = False

        if weights is not None:
            self.load_state_dict(weights.get_state_dict())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = self.vit(pixel_values=x)
        cls_token = outputs.last_hidden_state[:, 0, :]
        return self.projection(cls_token)
