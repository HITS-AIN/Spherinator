import gc

import numpy as np
import torch
from lightning.pytorch.callbacks import Callback
from matplotlib import figure
from matplotlib.backends.backend_agg import FigureCanvasAgg


class LogReconstructionCallback(Callback):
    """
    Callback that logs the original samples and their reconstructions side by side

    Args:
        samples (Union[int, list[int]], optional): The number of samples or a list of indices to log.
                                                    Defaults to 6.
        channel_groups (list[list[int]], optional): Channels shown together as one image, either 3
            channels (RGB) or 1 channel (grayscale). Each group gets its own original, augmented and
            reconstruction rows, e.g. ``[[0, 1, 2], [3]]`` for an RGB image stacked with a grayscale
            one. Defaults to None: all channels as one image for 1 or 3 channels, otherwise every
            channel as its own grayscale image.
    """

    def __init__(
        self,
        samples: int | list[int] = 6,
        channel_groups: list[list[int]] | None = None,
    ):
        super().__init__()

        if isinstance(samples, int):
            if samples <= 0:
                raise ValueError("The number of samples must be positive")
            self.samples = range(samples)
        elif isinstance(samples, list):
            if any(sample < 0 for sample in samples):
                raise ValueError("The sample indices must be positive")
            self.samples = samples

        if channel_groups is not None:
            if not channel_groups or any(len(group) not in (1, 3) for group in channel_groups):
                raise ValueError("Every channel group must contain 1 (grayscale) or 3 (RGB) channels")
            if any(channel < 0 for group in channel_groups for channel in group):
                raise ValueError("The channel indices must be non-negative")
        self.channel_groups = channel_groups

    def _groups(self, channels: int) -> list[list[int]]:
        """Channel groups to plot for images with ``channels`` channels."""
        if self.channel_groups is None:
            if channels in (1, 3):
                return [list(range(channels))]
            return [[channel] for channel in range(channels)]
        if any(channel >= channels for group in self.channel_groups for channel in group):
            raise ValueError(f"The channel indices must be smaller than the number of channels ({channels})")
        return self.channel_groups

    @staticmethod
    def _show(axis, image: torch.Tensor, title: str):
        """Plot a ``(C, H, W)`` image with 1 (grayscale) or 3 (RGB) channels."""
        array = np.clip(image.detach().float().cpu().numpy(), 0, 1)
        if array.shape[0] == 1:
            axis.imshow(array[0], cmap="gray", vmin=0, vmax=1)
        else:
            axis.imshow(array.transpose(1, 2, 0))
        axis.set_title(title)
        axis.axis("off")

    def on_train_epoch_end(self, trainer, model):
        # Return if no wandb logger is used
        if trainer.logger is None or trainer.logger.__class__.__name__ not in [
            "WandbLogger",
            "MyLogger",
        ]:
            return

        # Check sample indices
        if any(sample >= len(trainer.train_dataloader.dataset) for sample in self.samples):
            raise ValueError("The sample indices must be smaller than the dataset size")

        # Get the samples from the dataset
        def _get_pair(item):
            """Return (augmented, original). For plain tensors, both are the same."""
            if isinstance(item, (list, tuple)):
                return item[0], item[-1]
            return item, item

        pairs = [_get_pair(trainer.train_dataloader.dataset[s]) for s in self.samples]
        images_aug = torch.stack([p[0] for p in pairs])
        images_orig = torch.stack([p[1] for p in pairs])
        groups = self._groups(images_orig.shape[1])

        # Move the samples to the device used by the model
        images_aug = images_aug.to(model.device)
        images_orig = images_orig.to(model.device)

        # Generate reconstructions from augmented images in eval mode and
        # restore the training mode of every submodule afterwards
        training_modes = {module: module.training for module in model.modules()}
        model.eval()
        try:
            with torch.inference_mode():
                recon = model.reconstruct(images_aug)
        finally:
            for module, training in training_modes.items():
                module.training = training

        # Plot original, augmented, and reconstruction rows for every channel group
        nb_samples = len(self.samples)
        rows_per_group = 3
        fig = figure.Figure(figsize=(2 * nb_samples, 3 * rows_per_group * len(groups)))
        FigureCanvasAgg(fig)
        ax = fig.subplots(rows_per_group * len(groups), nb_samples, squeeze=False)
        for g, group in enumerate(groups):
            loss = torch.nn.MSELoss(reduction="none")(images_orig[:, group], recon[:, group]).flatten(1).mean(1)
            suffix = f" ch {','.join(map(str, group))}" if len(groups) > 1 else ""
            row = rows_per_group * g
            for i in range(nb_samples):
                self._show(ax[row, i], images_orig[i, group], f"Original {self.samples[i]}{suffix}")
                self._show(ax[row + 1, i], images_aug[i, group], f"Augmented {self.samples[i]}{suffix}")
                self._show(ax[row + 2, i], recon[i, group], f"Recon ({loss[i]:.4f})")
        fig.tight_layout()

        # Log the figure at W&B
        trainer.logger.log_image(key="Reconstructions", images=[fig])

        # Clear the figure and free memory
        # Memory leak issue: https://github.com/matplotlib/matplotlib/issues/27138
        for axis in ax.flat:
            axis.clear()
        fig.clear()
        gc.collect()
