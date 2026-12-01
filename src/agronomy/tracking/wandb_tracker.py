"""Weights & Biases backend for the experiment-tracking abstraction.

Design choices:
- Heavy models are written to the Hydra run dir, never uploaded.
- Per-step metrics are buffered and flushed as a single ``wandb.log({...},
  step=step)`` so the many keys / re-logged ``best_*`` metrics that share a step
  do not collide with WandB's per-call step counter.
- Params/tags go to ``wandb.config`` with their Python types preserved.
- No retry layer: every call logs the error and continues.
- ``offline`` mode needs no internet (e.g. compute nodes); ``online`` reads an API
  key from ``api_key_env`` or ``api_key_file``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from agronomy.tracking.base import ExperimentTracker, save_model_to_run_dir


class WandbTracker(ExperimentTracker):
    backend = "wandb"

    def __init__(self, cfg: Any, logger: logging.Logger, run_dir=None) -> None:
        super().__init__(cfg, logger, run_dir)
        self._run = None
        self._buffer: dict[str, Any] = {}
        self._buffer_step: int | None = None

    # ---- helpers --------------------------------------------------------
    def _safe_call(self, name: str, fn):
        """Run a WandB op, logging (not raising) on failure (Q7)."""
        try:
            return fn()
        except Exception as exc:
            self.logger.warning(f"WandB operation '{name}' failed: {exc}")
            return None

    def _resolve_api_key(self) -> str | None:
        api_key_env = self.cfg.get("api_key_env", "WANDB_KEY")
        if api_key_env and os.environ.get(api_key_env):
            return os.environ[api_key_env]
        api_key_file = self.cfg.get("api_key_file", None)
        if api_key_file:
            path = Path(api_key_file).expanduser()
            if not path.exists():
                raise FileNotFoundError(
                    f"tracker.api_key_file points at a missing file: {path}"
                )
            text = path.read_text().strip()
            # Accept either a bare key or a `key: value` yaml line.
            if ":" in text.splitlines()[0]:
                import yaml

                data = yaml.safe_load(text)
                if isinstance(data, dict):
                    # first value, or a `wandb`/`WANDB_KEY` entry if present
                    for candidate in ("wandb", "WANDB_KEY", api_key_env):
                        if candidate in data:
                            return str(data[candidate])
                    return str(next(iter(data.values())))
            return text
        return None

    # ---- lifecycle ------------------------------------------------------
    def start_run(self) -> "ExperimentTracker":
        import wandb

        mode = self.cfg.get("mode", "online")
        if mode not in ("online", "offline", "disabled"):
            raise ValueError(
                f"Unsupported tracker.mode={mode!r}; expected online|offline|disabled."
            )

        if mode == "online":
            api_key = self._resolve_api_key()
            if api_key:
                self._safe_call("login", lambda: wandb.login(key=api_key))
            else:
                self.logger.warning(
                    "WandB online mode but no API key found "
                    f"(env {self.cfg.get('api_key_env', 'WANDB_KEY')!r} / api_key_file). "
                    "Relying on a prior `wandb login`."
                )

        init_kwargs: dict[str, Any] = {
            "project": self.cfg.experiment_name,
            "name": self.cfg.get("run_name"),
            "entity": self.cfg.get("entity"),
            "dir": str(self.run_dir) if self.run_dir is not None else None,
            "mode": mode,
            "config": {},
        }
        init_kwargs = {k: v for k, v in init_kwargs.items() if v is not None}

        try:
            self._run = wandb.init(**init_kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"wandb.init failed (mode={mode!r}). On a no-internet node use "
                f"`tracker=wandb_offline`. Original error: {exc}"
            ) from exc

        self._run_id = self._run.id
        self.logger.info(f"WandB run {self._run_id} started (mode={mode}).")
        return self

    def end_run(self, status: str = "FINISHED") -> None:
        self._flush()
        if self._run is not None:
            exit_code = 0 if status == "FINISHED" else 1
            self._safe_call("finish", lambda: self._run.finish(exit_code=exit_code))

    # ---- metadata (-> typed wandb.config) -------------------------------
    def set_tag(self, key: str, value: Any) -> None:
        self.log_param(key, value)

    def log_param(self, key: str, value: Any) -> None:
        if self._run is None:
            return
        self._safe_call(
            f"config:{key}",
            lambda: self._run.config.update({key: value}, allow_val_change=True),
        )

    def log_params(self, params: Mapping[str, Any]) -> None:
        if self._run is None:
            return
        self._safe_call(
            "config:update",
            lambda: self._run.config.update(dict(params), allow_val_change=True),
        )

    # ---- metrics (buffered per step) ------------------------------------
    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        if step is None:
            step = self._buffer_step if self._buffer_step is not None else 0
        if self._buffer_step is not None and step != self._buffer_step:
            self._flush()
        self._buffer_step = step
        if torch.is_tensor(value):
            try:
                value = value.item()
            except Exception:
                self.logger.warning(f"Skipping non-scalar tensor metric {key!r}.")
                return
        self._buffer[key] = value

    def _flush(self) -> None:
        if not self._buffer or self._run is None:
            self._buffer = {}
            return
        payload, step = self._buffer, self._buffer_step
        self._buffer = {}
        self._safe_call("log", lambda: self._run.log(payload, step=step))

    # ---- artifacts ------------------------------------------------------
    def _log_path(self, local_path: str, is_dir: bool) -> None:
        if not self.cfg.get("upload_small_artifacts", True) or self._run is None:
            return
        import wandb

        name = f"{Path(local_path).stem}-{self.run_id}"
        artifact = wandb.Artifact(name=name, type="artifact")
        if is_dir:
            artifact.add_dir(local_path)
        else:
            artifact.add_file(local_path)
        self._safe_call(f"log_artifact:{name}", lambda: self._run.log_artifact(artifact))

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        self._log_path(local_path, is_dir=False)

    def log_artifacts(self, local_dir: str, artifact_path: str | None = None) -> None:
        self._log_path(local_dir, is_dir=True)

    # ---- model (local only, never uploaded) -----------------------------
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

    # ---- informational --------------------------------------------------
    def tracking_location(self) -> str:
        if self._run is not None:
            url = getattr(self._run, "url", None)
            if url:
                return url
            return str(getattr(self._run, "dir", self.run_dir))
        return str(self.run_dir)
