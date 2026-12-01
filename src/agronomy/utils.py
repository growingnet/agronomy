"""Small helpers shared by the train-and-grow script."""

import random
from typing import Any

import numpy as np
import torch


def flatten_dict(d: dict, parent_key: str = "", sep: str = "_") -> dict:
    """Flatten a nested dictionary, joining the keys with ``sep``.

    Parameters
    ----------
    d : dict
        Nested dictionary.
    parent_key : str
        Prefix of the keys of ``d``.
    sep : str
        Separator between the keys of the nested levels.

    Returns
    -------
    dict
        Flat dictionary.
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def set_random_seeds(
    seed: int,
    device: torch.device,
    cudnn_deterministic: bool = False,
    cudnn_benchmark: bool = False,
) -> None:
    """
    Set all random seeds for reproducibility.

    Parameters
    ----------
    seed : int
        Random seed value
    device : torch.device
        Device being used (for CUDA-specific settings)
    cudnn_deterministic : bool, optional
        Whether to set cudnn.deterministic to True, by default False
    cudnn_benchmark : bool, optional
        Whether to set cudnn.benchmark to True, by default False
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For deterministic behavior (may impact performance)
        if cudnn_deterministic:
            torch.backends.cudnn.deterministic = True
        if cudnn_benchmark:
            torch.backends.cudnn.benchmark = True


def none_constructor(*args: Any, **kwargs: Any) -> None:  # noqa: ARG001
    """A constructor that does nothing and returns None.

    Parameters
    ----------
    *args : Any
        Ignored.
    **kwargs : Any
        Ignored.
    """
    return None
