"""Experiment-tracking backends for `train_and_grow.py`.

`make_tracker` reads the `tracker` Hydra config group and returns the matching
`ExperimentTracker`. Backend modules import their client (`mlflow` / `wandb`)
lazily, so selecting MLflow never requires WandB to be installed and vice versa.
"""

from __future__ import annotations

import logging
from pathlib import Path

from omegaconf import DictConfig

from agronomy.tracking.base import ExperimentTracker, NoOpTracker


__all__ = ["ExperimentTracker", "NoOpTracker", "make_tracker"]


def make_tracker(
    cfg: DictConfig,
    logger: logging.Logger,
    run_dir: Path | str | None = None,
) -> ExperimentTracker:
    """Build the tracker selected by ``cfg.tracker.backend``.

    Parameters
    ----------
    cfg : DictConfig
        The full Hydra config (reads the ``tracker`` group).
    logger : logging.Logger
        Logger for warnings / info.
    run_dir : Path | str | None
        Hydra run directory; where WandB/NoOp write model checkpoints.
    """
    tracker_cfg = cfg.get("tracker", None)
    if tracker_cfg is None:
        raise KeyError(
            "No `tracker` config group found. Add `tracker: mlflow` to your "
            "defaults list (it replaced the old `mlflow` group)."
        )
    backend = tracker_cfg.get("backend", "mlflow")

    if backend == "mlflow":
        from agronomy.tracking.mlflow_tracker import MLflowTracker

        return MLflowTracker(tracker_cfg, logger, run_dir)
    if backend == "wandb":
        from agronomy.tracking.wandb_tracker import WandbTracker

        return WandbTracker(tracker_cfg, logger, run_dir)
    if backend == "none":
        return NoOpTracker(tracker_cfg, logger, run_dir)

    raise ValueError(
        f"Unknown tracker.backend={backend!r}; expected 'mlflow', 'wandb' or 'none'."
    )
