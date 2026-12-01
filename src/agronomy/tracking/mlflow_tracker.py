"""MLflow backend for the experiment-tracking abstraction.

Wraps the existing `SafeMLflowClient` (best-effort + retry on SQLite contention)
and the experiment/run lifecycle that used to live inline in
`train_and_grow._run_experiment`. Behaviour is intended to be identical to the
pre-refactor MLflow path.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from agronomy.tracking.base import ExperimentTracker


class MLflowTracker(ExperimentTracker):
    backend = "mlflow"

    def __init__(self, cfg: Any, logger: logging.Logger, run_dir=None) -> None:
        super().__init__(cfg, logger, run_dir)
        self._safe = None  # SafeMLflowClient, created in start_run

    # ---- lifecycle ------------------------------------------------------
    def _setup_experiment(self) -> None:
        import mlflow

        from agronomy.mlflow_tools import warn_if_sqlite_tracking_uri

        mlflow.set_tracking_uri(self.cfg.tracking_uri)
        experiment_name = self.cfg.experiment_name
        artifact_location = self.cfg.get("artifact_location", None)
        existing_experiment = mlflow.get_experiment_by_name(experiment_name)
        if existing_experiment is None:
            # The artifact location is fixed at experiment creation time, so it
            # can only be set when the experiment does not exist yet.
            mlflow.create_experiment(
                name=experiment_name, artifact_location=artifact_location
            )
        elif (
            artifact_location is not None
            and existing_experiment.artifact_location != artifact_location
        ):
            self.logger.warning(
                f"Experiment '{experiment_name}' already exists with artifact location "
                f"'{existing_experiment.artifact_location}', which differs from the "
                f"configured '{artifact_location}'. MLflow does not allow changing the "
                f"artifact location of an existing experiment; the existing one is kept. "
                f"Use a new experiment_name to apply the configured artifact location."
            )
        mlflow.set_experiment(experiment_name)
        warn_if_sqlite_tracking_uri(self.logger, str(self.cfg.tracking_uri))

    def start_run(self) -> "ExperimentTracker":
        import mlflow

        from agronomy.mlflow_tools import SafeMLflowClient

        self._setup_experiment()
        self._safe = SafeMLflowClient(logger=self.logger)
        mlflow.start_run(
            run_name=self.cfg.get("run_name"),
            log_system_metrics=self.cfg.get("log_system_metrics", True),
        )
        active = mlflow.active_run()
        assert active is not None, "Failed to start MLflow run"
        self._run_id = active.info.run_id
        self.logger.info(f"MLflow run {self._run_id} started")
        return self

    def end_run(self, status: str = "FINISHED") -> None:
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.end_run(status=status)

    # ---- metadata -------------------------------------------------------
    def set_tag(self, key: str, value: Any) -> None:
        self._safe.set_tag(key, value)

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        self._safe.set_tags(dict(tags))

    def log_param(self, key: str, value: Any) -> None:
        self._safe.log_param(key, value)

    def log_params(self, params: Mapping[str, Any]) -> None:
        self._safe.log_params(dict(params))

    # ---- metrics --------------------------------------------------------
    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        self._safe.log_metric(key, value, step=step)

    # ---- artifacts ------------------------------------------------------
    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        self._safe.log_artifact(local_path=local_path, artifact_path=artifact_path)

    def log_artifacts(self, local_dir: str, artifact_path: str | None = None) -> None:
        self._safe.log_artifacts(local_dir=local_dir, artifact_path=artifact_path)

    # ---- model ----------------------------------------------------------
    def log_model(
        self, model: torch.nn.Module, name: str, sample_input: torch.Tensor, device
    ) -> None:
        """Save the model with the MLflow PyTorch flavour and log it as an
        artifact (the historical behaviour).
        """
        import mlflow.pytorch
        from mlflow.models import infer_signature

        self.logger.info(
            f"Creating sample input for model signature: {sample_input.shape}"
        )
        model.eval()
        with torch.no_grad():
            sample_output = model(sample_input.to(device)).cpu().numpy()
        self.logger.info(
            f"Sample output shape for model signature: {sample_output.shape}"
        )

        signature = infer_signature(sample_input.cpu().numpy(), sample_output)
        self.logger.info(f"Inferred model signature: {signature}")

        with tempfile.TemporaryDirectory() as tmpdir:
            local_model_dir = Path(tmpdir) / name
            mlflow.pytorch.save_model(
                pytorch_model=model,
                path=str(local_model_dir),
                signature=signature,
                pip_requirements=[],
                # Recent MLflow versions default to "pt2" (traced graph, needs an
                # input example); keep the pickled model saved by former versions.
                serialization_format="pickle",
            )
            self.logger.info("Model saved.")
            self.log_artifacts(
                local_dir=str(local_model_dir),
                artifact_path=name,
            )
        self.logger.info("Model logged.")

    # ---- informational --------------------------------------------------
    def tracking_location(self) -> str:
        import mlflow

        return mlflow.get_tracking_uri()
