"""DataLoader helpers and dataset metadata."""

from typing import Any

import torch
import torch.utils.data
from torch.utils import data


_NUM_CLASSES = {
    "mnist": 10,
    "fashion-mnist": 10,
    "cifar10": 10,
    "cifar100": 100,
    "svhn": 10,
    "sin": 1,
    "addnist": 20,
    "multnist": 10,
    "cifartile": 4,
    "dry-ricker": 2,
    "language": 10,
    "gutenberg": 6,
    "geoclassing": 10,
    "chesseract": 3,
    "gameoflife": 25,
    "food101": 101,
}


def get_num_classes(dataset_name: str) -> int:
    """Return the number of classes of a known dataset.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset (``dataset_config.name``).

    Returns
    -------
    int
        Number of classes.

    Raises
    ------
    ValueError
        If the dataset is unknown.
    """
    if dataset_name not in _NUM_CLASSES:
        raise ValueError(f"Unknown dataset {dataset_name}")
    return _NUM_CLASSES[dataset_name]


def make_dataloader(
    dataset: data.Dataset,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    device: torch.device | None = None,
    seed: int | None = None,
    drop_last: bool = True,
) -> data.DataLoader:
    """
    Create a DataLoader from a dataset.

    Parameters
    ----------
    dataset : data.Dataset
        The dataset to wrap in a DataLoader.
    batch_size : int, default=64
        Batch size for the dataloader.
    shuffle : bool, default=False
        Whether to shuffle the data.
    num_workers : int, default=0
        Number of worker processes for data loading. Automatically set to 0 when using CPU.
    device : torch.device | None, default=None
        Device to use for data loading. Affects pin_memory and num_workers settings.
        If None, gromo's global device is used.
    seed : int | None, default=None
        Seed for random number generator for shuffling. If None, no generator will be set up.
    drop_last : bool, default=True
        Whether to drop the last incomplete batch.

    Returns
    -------
    data.DataLoader
        DataLoader wrapping the dataset.
    """
    if device is None:
        from gromo.utils.utils import global_device

        device = global_device()
    pin_memory = device != torch.device("cpu")
    num_workers = num_workers if pin_memory else 0

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        generator=torch.Generator().manual_seed(seed) if seed is not None else None,
        drop_last=drop_last,
    )


def dataset_description(dataset: torch.utils.data.Dataset) -> str:
    """Return a comprehensive string description of a Dataset.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        The Dataset to describe.

    Returns
    -------
    str
        A detailed string description of the Dataset including transforms.
    """
    # Duck-typed inspection of arbitrary (wrapped) datasets.
    ds: Any = dataset
    description = [
        "Dataset Information:",
        f"  Type: {type(ds).__name__}",
        f"  Length: {len(ds)}",
    ]

    # Handle different dataset types (wrapped vs direct)
    actual_dataset = ds
    if hasattr(ds, "dataset"):  # Subset wrapper
        actual_dataset = ds.dataset
        description.append(f"  Wrapped dataset type: {type(actual_dataset).__name__}")
        if hasattr(ds, "indices"):
            description.append(f"  Subset indices: {len(ds.indices)} samples")

    # Unwrap nested Subsets to get to the root dataset for transform info
    root_dataset = actual_dataset
    while hasattr(root_dataset, "dataset"):
        root_dataset = root_dataset.dataset

    # Transform information - check root dataset
    if hasattr(root_dataset, "transform") and root_dataset.transform is not None:
        description.append("  Transforms:")
        transform: Any = root_dataset.transform

        if hasattr(transform, "transforms"):  # Compose transform
            for i, t in enumerate(transform.transforms):
                description.append(f"    {i + 1}. {type(t).__name__}")
                # Add specific parameters for common transforms
                if hasattr(t, "__dict__"):
                    params = []
                    for key, value in t.__dict__.items():
                        if not key.startswith("_") and key != "interpolation":
                            if isinstance(value, (int, float, bool, str, tuple, list)):
                                params.append(f"{key}={value}")
                    if params:
                        description.append(f"       {', '.join(params)}")
        else:
            description.append(f"    Single transform: {type(transform).__name__}")
    else:
        description.append("  Transforms: None")

    # Target transform information - check root dataset
    if (
        hasattr(root_dataset, "target_transform")
        and root_dataset.target_transform is not None
    ):
        description.append(
            f"  Target transforms: {type(root_dataset.target_transform).__name__}"
        )
    else:
        description.append("  Target transforms: None")

    # Additional dataset-specific info - check root dataset
    if hasattr(root_dataset, "root"):
        description.append(f"  Root directory: {root_dataset.root}")
    if hasattr(root_dataset, "train"):
        description.append(f"  Training set: {root_dataset.train}")
    if hasattr(root_dataset, "split"):
        description.append(f"  Split: {root_dataset.split}")

    # Try to get a sample to show data shape
    try:
        sample_data, sample_target = dataset[0]
        description.append(f"  Sample data shape: {sample_data.shape}")
        description.append(f"  Sample data type: {sample_data.dtype}")
        description.append(f"  Sample target type: {type(sample_target)}")
        if hasattr(sample_target, "shape"):
            description.append(f"  Sample target shape: {sample_target.shape}")
    except Exception as e:
        description.append(f"  Could not access sample: {e}")

    return "\n".join(description)


def dataloader_description(data_loader: torch.utils.data.DataLoader) -> str:
    """Return a comprehensive string description of a DataLoader.

    Parameters
    ----------
    data_loader : torch.utils.data.DataLoader
        The DataLoader to describe.

    Returns
    -------
    str
        A detailed string description of the DataLoader including dataset info.
    """
    # Basic DataLoader info
    description = [
        "DataLoader Configuration:",
        f"  Batch size: {data_loader.batch_size}",
        f"  Number of batches: {len(data_loader)}",
        f"  Shuffle: {data_loader.sampler.__class__.__name__ != 'SequentialSampler'}",
        f"  Pin memory: {data_loader.pin_memory}",
        f"  Num workers: {data_loader.num_workers}",
        f"  Persistent workers: {data_loader.persistent_workers}",
        f"  Drop last: {data_loader.drop_last}",
        "",
    ]

    # Add dataset description
    dataset_desc = dataset_description(data_loader.dataset)
    description.append(dataset_desc)

    return "\n".join(description)
