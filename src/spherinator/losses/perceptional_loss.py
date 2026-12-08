import torch
from torch import nn
from torchvision.models import VGG16_Weights, vgg16


class PerceptualLoss(nn.Module):
    """VGG-based perceptual loss for sharper reconstructions."""

    def __init__(self, layers=(3, 8, 15), weights=(1.0, 1.0, 1.0)):
        super().__init__()
        if len(layers) != len(weights):
            raise ValueError("layers and weights must have the same length")
        if not layers or any(layer < 0 for layer in layers) or tuple(layers) != tuple(sorted(layers)):
            raise ValueError("layers must be a non-empty, sorted sequence of non-negative indices")
        vgg = vgg16(weights=VGG16_Weights.DEFAULT).features.eval()
        if layers[-1] >= len(vgg):
            raise ValueError(f"layer index {layers[-1]} is outside VGG16 features")
        for p in vgg.parameters():
            p.requires_grad = False
        self.blocks = nn.ModuleList()
        prev = 0
        for layer in layers:
            self.blocks.append(vgg[prev : layer + 1])
            prev = layer + 1
        self.weights = weights
        # Non-persistent to keep checkpoints compatible with versions without these buffers
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x, target):
        if x.ndim != 4 or target.shape != x.shape or x.shape[1] < 1:
            raise ValueError("x and target must have matching NCHW shapes with at least 1 channel")
        batch, channels, height, width = x.shape
        if channels != 3:
            # Treat every channel as a grayscale image: fold the channels into the batch and
            # expand each one to the 3 channels VGG16 expects (expand is a view, no copy).
            # All channels have the same size, so the mean MSE over the folded batch is the
            # mean of the per-channel losses. A 1-channel input is the special case batch * 1.
            x = x.reshape(batch * channels, 1, height, width).expand(-1, 3, -1, -1)
            target = target.reshape(batch * channels, 1, height, width).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        target = (target - self.mean) / self.std
        loss = 0.0
        for block, w in zip(self.blocks, self.weights):
            x = block(x)
            target = block(target)
            loss += w * nn.functional.mse_loss(x, target)
        return loss
