"""Backend-agnostic experiment-tracking interface.

The training script (`train_and_grow.py`) and its helpers talk to an
`ExperimentTracker` instead of calling MLflow (or WandB) directly. Concrete
backends live in `mlflow_tracker.py` and `wandb_tracker.py`; pick one with
`make_tracker` (see `__init__.py`).
"""

from __future__ import annotations

import logging
import shutil
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


# How a model is written to disk for the WandB / NoOp backends.
ModelSaveFormat = ("full", "mlflow", "state_dict")


class ExperimentTracker(ABC):
    """Backend-agnostic experiment tracking.

    Used as a context manager around the whole run::

        with make_tracker(cfg, logger, run_dir) as tracker:
            tracker.set_tags(...)
            tracker.log_params(...)
            tracker.log_metrics({...}, step=step)
            tracker.log_model(model, "best_model", sample_input, device)

    Subclasses must implement the run lifecycle, the leaf logging primitives
    (`set_tag`, `log_param`, `log_metric`), artifact logging and `log_model`.
    Batched variants (`set_tags`, `log_params`, `log_metrics`) have working
    defaults that loop over the leaf calls; backends override them when a native
    batched call is more efficient (MLflow) or required (WandB step batching).
    """

    backend: str = "base"

    def __init__(
        self,
        cfg: Any,
        logger: logging.Logger,
        run_dir: Path | str | None = None,
    ) -> None:
        self.cfg = cfg
        self.logger = logger
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self._run_id: str | None = None

    # ---- lifecycle ------------------------------------------------------
    @abstractmethod
    def start_run(self) -> "ExperimentTracker":
        """Start the backend run. Returns self."""

    @abstractmethod
    def end_run(self, status: str = "FINISHED") -> None:
        """End the backend run. ``status`` is ``"FINISHED"`` or ``"FAILED"``."""

    def __enter__(self) -> "ExperimentTracker":
        return self.start_run()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.end_run(status="FAILED" if exc_type is not None else "FINISHED")

    @property
    def run_id(self) -> str:
        """Stable id used to name on-disk files. Backends set ``_run_id`` in
        ``start_run``; otherwise a uuid is generated lazily.
        """
        if self._run_id is None:
            self._run_id = uuid.uuid4().hex
        return self._run_id

    # ---- metadata -------------------------------------------------------
    @abstractmethod
    def set_tag(self, key: str, value: Any) -> None: ...

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        for key, value in tags.items():
            self.set_tag(key, value)

    @abstractmethod
    def log_param(self, key: str, value: Any) -> None: ...

    def log_params(self, params: Mapping[str, Any]) -> None:
        for key, value in params.items():
            self.log_param(key, value)

    # ---- metrics --------------------------------------------------------
    @abstractmethod
    def log_metric(self, key: str, value: float, step: int | None = None) -> None: ...

    def log_metrics(self, metrics: Mapping[str, float], step: int | None = None) -> None:
        for key, value in metrics.items():
            self.log_metric(key, value, step=step)

    # ---- artifacts ------------------------------------------------------
    @abstractmethod
    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None: ...

    @abstractmethod
    def log_artifacts(self, local_dir: str, artifact_path: str | None = None) -> None: ...

    # ---- model ----------------------------------------------------------
    @abstractmethod
    def log_model(
        self, model: torch.nn.Module, name: str, sample_input: torch.Tensor, device
    ) -> None: ...

    # ---- informational --------------------------------------------------
    @abstractmethod
    def tracking_location(self) -> str:
        """Human-readable location of the run (for the final log line)."""


def save_model_to_run_dir(
    model: torch.nn.Module,
    name: str,
    sample_input: torch.Tensor,
    device,
    fmt: str,
    run_dir: Path | None,
    logger: logging.Logger,
) -> Path:
    """Write ``model`` into ``run_dir/models`` in the requested format.

    Shared by the WandB and NoOp backends (models are kept on disk, never
    uploaded). ``best_model`` is overwritten in place to avoid disk bloat.

    Parameters
    ----------
    fmt : str
        One of ``"full"`` (``torch.save(model)`` — default), ``"mlflow"``
        (``mlflow.pytorch.save_model``, most portable) or ``"state_dict"``.
    """
    if fmt not in ModelSaveFormat:
        raise ValueError(
            f"Unknown model_save_format={fmt!r}; expected one of {ModelSaveFormat}."
        )
    base = (run_dir if run_dir is not None else Path.cwd()) / "models"
    base.mkdir(parents=True, exist_ok=True)
    model.eval()

    if fmt == "mlflow":
        import mlflow.pytorch
        from mlflow.models import infer_signature

        with torch.no_grad():
            sample_output = model(sample_input.to(device)).cpu().numpy()
        signature = infer_signature(sample_input.cpu().numpy(), sample_output)
        path = base / name
        if path.exists():
            shutil.rmtree(path)
        mlflow.pytorch.save_model(
            pytorch_model=model,
            path=str(path),
            signature=signature,
            pip_requirements=[],
        )
    elif fmt == "state_dict":
        path = base / f"{name}.pt"
        torch.save(model.state_dict(), path)
    else:  # "full"
        path = base / f"{name}.pt"
        torch.save(model, path)

    logger.info(f"Saved model '{name}' to {path} (format={fmt}).")
    return path


class NoOpTracker(ExperimentTracker):
    """Tracking disabled: metrics/params/tags/artifacts are dropped.

    The model is still written to the Hydra run dir (same on-disk path as the
    WandB backend) so local debugging keeps a checkpoint.
    """

    backend = "none"

    def start_run(self) -> "ExperimentTracker":
        self.logger.info("Experiment tracking is disabled (tracker=none).")
        return self

    def end_run(self, status: str = "FINISHED") -> None:
        pass

    def set_tag(self, key: str, value: Any) -> None:
        pass

    def log_param(self, key: str, value: Any) -> None:
        pass

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        pass

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        pass

    def log_artifacts(self, local_dir: str, artifact_path: str | None = None) -> None:
        pass

    def log_model(
        self, model: torch.nn.Module, name: str, sample_input: torch.Tensor, device
    ) -> None:
        save_model_to_run_dir(
            model=model,
            name=name,
            sample_input=sample_input,
            device=device,
            fmt=self.cfg.get("model_save_format", "full"),
            run_dir=self.run_dir,
            logger=self.logger,
        )

    def tracking_location(self) -> str:
        return str((self.run_dir or Path.cwd()) / "models")
