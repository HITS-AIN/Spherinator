import glob
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets import Features, Image, Value, load_dataset
from lightning.pytorch import LightningDataModule
from torch.utils.data import Dataset


def _is_image_struct(feature: Any) -> bool:
    """Whether ``feature`` is an undecoded ``{bytes, path}`` struct, the storage layout of a Hugging Face ``Image``."""
    return (
        isinstance(feature, dict)
        and set(feature) == {"bytes", "path"}
        and isinstance(feature["bytes"], Value)
        and feature["bytes"].dtype in ("binary", "large_binary")
    )


class Column:
    """
    A class representing a data column with its name and associated transformations.

    Args:
        name: The name of the column
        transform: Optional transformation function to apply to the column data
        shape: Optional shape to reshape the data to before applying the transform
    """

    def __init__(
        self,
        name: str,
        transform: Callable[[Any], Any] | None = None,
        shape: tuple[int, ...] | None = None,
    ):
        self.name = name
        self.transform = transform
        self.shape = shape

    def apply_transform(self, data: Any) -> Any:
        """
        Apply the transformation to the given data.

        Args:
            data: The data to transform

        Returns:
            Transformed data if transform is available, otherwise original data
        """
        if isinstance(data, list):
            data = torch.tensor(data)
        if isinstance(data, torch.Tensor) and data.dtype == torch.uint8:
            data = data.float().div(255.0)
        shape = getattr(self, "shape", None)
        if shape is not None:
            data = data.reshape(shape)
        if self.transform is not None:
            if isinstance(data, list):
                return [self.transform(item) for item in data]
            else:
                return self.transform(data)
        return data

    def has_transform(self) -> bool:
        """Check if this column has a transformation function."""
        return self.transform is not None

    def get_metadata(self) -> dict[str, Any]:
        """Get all metadata associated with this column (excluding name and transform)."""
        metadata = {}
        for key, value in self.__dict__.items():
            if key not in ["name", "transform"]:
                metadata[key] = value
        return metadata

    def copy(self, **override_kwargs) -> "Column":
        """
        Create a copy of this column with optional parameter overrides.

        Args:
            **override_kwargs: Parameters to override in the copy

        Returns:
            A new Column instance
        """
        # Get all current attributes except name and transform
        attrs = {}
        for key, value in self.__dict__.items():
            if key not in ["name", "transform"]:
                attrs[key] = value

        # Get name and transform with potential overrides
        name = override_kwargs.pop("name", self.name)
        transform = override_kwargs.pop("transform", self.transform)

        # Add any remaining overrides
        attrs.update(override_kwargs)

        return Column(name, transform, **attrs)

    def __repr__(self) -> str:
        metadata_str = ""
        metadata = self.get_metadata()
        if metadata:
            metadata_items = [f"{k}={v!r}" for k, v in list(metadata.items())[:2]]  # Show first 2 metadata items
            if len(metadata) > 2:
                metadata_items.append(f"... +{len(metadata) - 2} more")
            metadata_str = f", {', '.join(metadata_items)}"

        return f"Column(name='{self.name}', transform={self.transform is not None}{metadata_str})"


class TransformedDataset(Dataset):
    """A PyTorch Dataset wrapper that applies column transformations.

    If ``sample_transform`` is given, it receives the transformed columns of a sample (a list, or a
    dict if ``return_dict`` is set) and its result is returned as the sample.
    """

    def __init__(
        self,
        dataset,
        columns: list[Column],
        return_dict: bool,
        sample_transform: Callable[[Any], Any] | None = None,
    ):
        self.dataset = dataset
        self.columns = columns
        self.return_dict = return_dict
        self.sample_transform = sample_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        if self.return_dict:
            transformed_sample = {}
        else:
            transformed_sample = []

        for column in self.columns:
            if column.name in sample:
                transformed_column = column.apply_transform(sample[column.name])
                if self.return_dict:
                    transformed_sample[column.name] = transformed_column
                else:
                    transformed_sample.append(transformed_column)

        if self.sample_transform is not None:
            return self.sample_transform(transformed_sample)

        # If not returning dict and only one column, return the single value
        if not self.return_dict and len(transformed_sample) == 1:
            return transformed_sample[0]
        return transformed_sample


class DataModule(LightningDataModule):
    """DataModule for loading datasets from Hugging Face Datasets library and preparing them for
    PyTorch. This DataModule supports loading datasets from Hugging Face Datasets format (e.g.
    "ylecun/mnist") or from local parquet files. It also allows specifying which columns to load
    and how to transform them using Column objects. It also handles splitting the dataset into
    training, validation, and test sets based on specified proportions.


    Args:
        path (str): Hugging Face Hub dataset name (e.g. "ylecun/mnist"), a parquet file, a directory of
            parquet files, or a glob pattern (e.g. "data/*.parquet"). For local parquet data, a
            ``<column>_shape`` entry in the schema metadata (e.g. ``data_shape: "(1,12)"``) reshapes
            each sample of that column, and image columns stored as ``{bytes, path}`` structs (the
            Hugging Face ``Image`` layout) are decoded to ``(C, H, W)`` tensors scaled to [0, 1].
        columns (list[dict[str, Any] | str], optional): List of Column objects specifying which columns to load
            and how to transform them. Defaults to a single column named "data" with no transformation.
        return_dict (bool, optional): Whether to return samples as dictionaries (with column names
            as keys) or as tensors/lists. Defaults to False.
        sample_transform (Callable, optional): Transformation applied to the whole sample after the
            column transforms. It receives the list of column values (a dict if ``return_dict`` is
            set) and its result becomes the sample, e.g. ``ConcatChannels`` to stack several image
            columns into one multi-channel image. Defaults to None.
        validation_size (float, optional): Proportion of the dataset to use for validation. Defaults
            to 0.2 (20%).
        test_size (float, optional): Proportion of the validation set to use for testing (if
            validation_size > 0). Defaults to 0.5 (50% of the validation set, which is 10% of the total
            dataset).
        in_gpu_memory (bool, optional): Whether to load the entire dataset into GPU memory. Defaults
            to False (load on CPU and transfer batches to GPU during training).
        **dataloader_kwargs: Additional keyword arguments to pass to the DataLoader (e.g.
            batch_size, shuffle, num_workers, etc.)
    """

    def __init__(
        self,
        path: str,
        columns: list[dict[str, Any] | str] | None = None,
        return_dict: bool = False,
        sample_transform: Callable[[Any], Any] | None = None,
        validation_size: float = 0.2,
        test_size: float = 0.5,
        in_gpu_memory: bool = False,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0,
    ):
        super().__init__()

        if not 0.0 <= validation_size < 1.0:
            raise ValueError("validation_size must be in the range [0, 1)")
        if not 0.0 <= test_size < 1.0:
            raise ValueError("test_size must be in the range [0, 1)")

        if columns is None:
            columns = [Column(name="data")]
        else:
            columns = [Column(**c) if isinstance(c, dict) else Column(name=c) for c in columns]

        self.path: str = path
        self.columns: list[Column] = columns
        self.return_dict: bool = return_dict
        self.sample_transform: Callable[[Any], Any] | None = sample_transform
        self.validation_size: float = validation_size
        self.test_size: float = test_size
        self._train_ds: TransformedDataset | None = None
        self._val_ds: TransformedDataset | None = None
        self._test_ds: TransformedDataset | None = None
        self.in_gpu_memory: bool = in_gpu_memory

        # Store DataLoader kwargs for forwarding
        # When data lives in GPU memory, forked worker processes cannot re-initialize
        # CUDA (the default 'fork' start method on Linux is incompatible with CUDA).
        # GPU-resident data loads instantly, so workers provide no benefit.
        effective_num_workers = 0 if in_gpu_memory else num_workers
        self.dataloader_kwargs = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "num_workers": effective_num_workers,
            "persistent_workers": effective_num_workers > 0,
        }

    def _parquet_data_files(self) -> str | None:
        """``data_files`` pattern for a parquet file, a glob pattern, or a directory with top-level parquet files."""
        path = Path(self.path)
        if path.is_dir():
            return str(path / "*.parquet") if any(path.glob("*.parquet")) else None
        return self.path if path.suffix == ".parquet" else None

    def _local_parquet_files(self) -> list[str]:
        """Local parquet files behind ``path``; empty for Hub or remote datasets."""
        data_files = self._parquet_data_files()
        if data_files is not None:
            # datasets resolves data_files with fsspec glob, which matches Python's glob.glob
            return [data_files] if Path(data_files).is_file() else sorted(glob.glob(data_files, recursive=True))
        if Path(self.path).is_dir():
            # Directory with nested parquet files only; loaded by load_dataset(path)
            return sorted(str(f) for f in Path(self.path).rglob("*.parquet"))
        return []

    def _local_schema(self) -> pa.Schema | None:
        """Schema of the first local parquet file behind ``path``; ``None`` for Hub or remote datasets."""
        files = self._local_parquet_files()
        return pq.read_schema(files[0]) if files else None

    def _features(self) -> Features | None:
        """Features decoding requested ``{bytes, path}`` struct columns as images; ``None`` if there are none."""
        schema = self._local_schema()
        if schema is None:
            return None
        features = Features.from_arrow_schema(schema)
        image_columns = [c.name for c in self.columns if _is_image_struct(features.get(c.name))]
        if not image_columns:
            return None
        for name in image_columns:
            features[name] = Image()
        return features

    def _load_dataset(self, **kwargs):
        features = self._features()
        if features is not None:
            kwargs["features"] = features
        data_files = self._parquet_data_files()
        if data_files is not None:
            return load_dataset("parquet", data_files=data_files, **kwargs)
        return load_dataset(self.path, **kwargs)

    def _schema_metadata(self) -> dict[bytes, bytes]:
        """Schema metadata of the first local parquet file behind ``path``; empty for Hub or remote datasets."""
        schema = self._local_schema()
        return (schema.metadata or {}) if schema is not None else {}

    def _transformed(self, dataset) -> TransformedDataset:
        return TransformedDataset(
            dataset,
            self.columns,
            return_dict=self.return_dict,
            sample_transform=self.sample_transform,
        )

    def prepare_data(self):
        self._load_dataset()

    def setup(self, stage: str | None = None):
        full_ds = self._load_dataset(split="train")

        # Ensure the dataset returns PyTorch tensors
        device = "cpu"
        if self.in_gpu_memory and torch.cuda.is_available():
            device = "cuda"
        full_ds.set_format("torch", device=device)

        # Read parquet schema metadata and attach shape info to columns
        schema_meta = self._schema_metadata()
        for column in self.columns:
            key = column.name.encode() + b"_shape"
            if key in schema_meta:
                parts = schema_meta[key].decode().strip("()").split(",")
                column.shape = tuple(int(p) for p in parts if p.strip())

        if self.validation_size > 0.0:
            split_ds = full_ds.train_test_split(test_size=self.validation_size, seed=42)
            train_ds = split_ds["train"]
            val_test_ds = split_ds["test"]

            if self.test_size > 0.0:
                split_ds = val_test_ds.train_test_split(test_size=self.test_size, seed=42)
                val_ds = split_ds["train"]
                test_ds = split_ds["test"]
            else:
                val_ds = val_test_ds
                test_ds = None
        else:
            val_ds = None
            if self.test_size > 0.0:
                split_ds = full_ds.train_test_split(test_size=self.test_size, seed=42)
                train_ds = split_ds["train"]
                test_ds = split_ds["test"]
            else:
                train_ds = full_ds
                test_ds = None

        # Assign train/val datasets for use in dataloaders
        if stage == "fit" or stage is None:
            self._train_ds = self._transformed(train_ds)
            self._val_ds = self._transformed(val_ds) if val_ds is not None else None

        # Assign train/val datasets for use in dataloaders
        if stage == "test" or stage is None:
            self._test_ds = self._transformed(test_ds) if test_ds is not None else None

    def train_dataloader(self):
        if self._train_ds is None:
            raise ValueError("Train dataset not set up. Call setup('fit') first.")
        return torch.utils.data.DataLoader(
            self._train_ds,
            **self.dataloader_kwargs,
        )

    def val_dataloader(self):
        if self._val_ds is None:
            if self.validation_size == 0.0:
                return []  # No validation split: Lightning skips the validation loop
            raise ValueError("Validation dataset not set up. Call setup('fit') first.")
        return torch.utils.data.DataLoader(
            self._val_ds,
            **{**self.dataloader_kwargs, "shuffle": False},
        )

    def test_dataloader(self):
        if self._test_ds is None:
            raise ValueError("Test dataset not set up. Call setup('test') first.")
        return torch.utils.data.DataLoader(
            self._test_ds,
            **{**self.dataloader_kwargs, "shuffle": False},
        )
