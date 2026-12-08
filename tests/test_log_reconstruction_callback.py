from types import SimpleNamespace

import matplotlib.pyplot as plt
import pytest
import torch
from lightning.pytorch.loggers import Logger
from lightning.pytorch.trainer import Trainer
from lightning.pytorch.utilities import rank_zero_only
from spherinator.callbacks import LogReconstructionCallback
from spherinator.data import DataModule
from spherinator.models import (
    ConvolutionalDecoder2D,
    ConvolutionalEncoder2D,
    VariationalAutoencoder,
)


class MyLogger(Logger):
    @property
    def name(self):
        return "MyLogger"

    @property
    def version(self):
        return "0.1"

    @rank_zero_only
    def log_hyperparams(self, params):
        pass

    @rank_zero_only
    def log_metrics(self, metrics, step):
        pass

    @rank_zero_only
    def save(self):
        pass

    @rank_zero_only
    def finalize(self, status):
        pass

    def __init__(self):
        self.calls = 0
        self.logged_items = []

    def log_image(self, key, images):
        self.calls += 1
        self.logged_items.append((key, images))
        # Record the subplots now: the callback clears the figure after logging it
        axes = images[0].axes
        self.titles = [axis.get_title() for axis in axes]
        self.cmaps = [axis.images[0].get_cmap().name for axis in axes]
        self.shapes = [axis.images[0].get_array().shape for axis in axes]


class MyNullContext:
    def __enter__(self, *args, **kwargs):
        pass

    def __exit__(self, *args, **kwargs):
        pass


does_not_raise = MyNullContext()


@pytest.mark.parametrize(
    "samples, exception",
    [
        (2, does_not_raise),
        (
            15,
            pytest.raises(
                ValueError,
                match=r"The sample indices must be smaller than the dataset size",
            ),
        ),
        ([0, 1], does_not_raise),
        (
            [0, 42],
            pytest.raises(
                ValueError,
                match=r"The sample indices must be smaller than the dataset size",
            ),
        ),
    ],
)
def test_on_train_epoch_end(samples, exception, parquet_2d_metadata):
    encoder = ConvolutionalEncoder2D([1, 12, 12], 3)
    decoder = ConvolutionalDecoder2D(3, [1, 12, 12], [1, 12, 12])
    model = VariationalAutoencoder(encoder=encoder, decoder=decoder, encoder_out_dim=3)

    datamodule = DataModule(
        str(parquet_2d_metadata),
        validation_size=0.0,
        test_size=0.0,
        batch_size=2,
        num_workers=1,
    )

    logger = MyLogger()

    trainer = Trainer(
        max_epochs=1,
        logger=logger,
        overfit_batches=2,
        log_every_n_steps=1,
        enable_checkpointing=False,
        accelerator="cpu",
    )
    trainer.fit(model, datamodule=datamodule)

    # Set up the callback
    callback = LogReconstructionCallback(samples=samples)

    # Call the callback
    model.train()
    model.sphere_head.eval()
    running_means = [module.running_mean.clone() for module in model.modules() if hasattr(module, "running_mean")]
    with exception:
        callback.on_train_epoch_end(trainer=trainer, model=model)

    if exception != does_not_raise:
        return

    logger.finalize("success")

    # Check that the figure was logged
    assert logger.calls == 1
    assert model.training
    assert not model.sphere_head.training
    assert all(
        torch.equal(before, module.running_mean)
        for before, module in zip(running_means, (m for m in model.modules() if hasattr(m, "running_mean")))
    )
    assert "Reconstructions" in logger.logged_items[0][0]
    assert isinstance(logger.logged_items[0][1][0], plt.Figure)


class StubModel(torch.nn.Module):
    """Model whose reconstruction halves the input."""

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.BatchNorm2d(4)

    @property
    def device(self):
        return torch.device("cpu")

    def reconstruct(self, x):
        return x * 0.5


def _run_callback(callback, channels=4, nb_samples=2):
    dataset = [torch.rand(channels, 6, 6) for _ in range(nb_samples)]
    trainer = SimpleNamespace(logger=MyLogger(), train_dataloader=SimpleNamespace(dataset=dataset))
    model = StubModel()
    model.train()
    callback.on_train_epoch_end(trainer=trainer, model=model)
    assert model.training
    return trainer.logger


def test_channel_groups_get_their_own_rows():
    logger = _run_callback(LogReconstructionCallback(samples=2, channel_groups=[[0, 1, 2], [3]]))

    assert logger.calls == 1
    # 2 groups x (original, augmented, recon) rows x 2 samples
    assert len(logger.titles) == 12
    assert logger.titles[:2] == ["Original 0 ch 0,1,2", "Original 1 ch 0,1,2"]
    assert logger.titles[6:8] == ["Original 0 ch 3", "Original 1 ch 3"]
    assert logger.shapes[:6] == [(6, 6, 3)] * 6
    assert logger.shapes[6:] == [(6, 6)] * 6
    assert logger.cmaps[6:] == ["gray"] * 6


def test_default_groups_show_every_channel_as_grayscale():
    logger = _run_callback(LogReconstructionCallback(samples=2))

    assert len(logger.titles) == 4 * 3 * 2
    assert logger.shapes == [(6, 6)] * 24


@pytest.mark.parametrize("channels", [1, 3])
def test_default_groups_show_one_image_for_gray_and_rgb(channels):
    logger = _run_callback(LogReconstructionCallback(samples=2), channels=channels)

    assert len(logger.titles) == 3 * 2
    assert logger.titles[:2] == ["Original 0", "Original 1"]


@pytest.mark.parametrize("channel_groups", [[], [[0, 1]], [[-1]]], ids=["empty", "two-channels", "negative"])
def test_invalid_channel_groups_are_rejected(channel_groups):
    with pytest.raises(ValueError):
        LogReconstructionCallback(channel_groups=channel_groups)


def test_channel_group_out_of_range_is_rejected():
    with pytest.raises(ValueError, match="smaller than the number of channels"):
        _run_callback(LogReconstructionCallback(samples=2, channel_groups=[[0, 1, 2], [4]]))
