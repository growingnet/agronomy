"""End-to-end smoke run: a tiny train-and-grow run on random images (CPU, no download)."""

import os
import subprocess
import sys


TINY_RUN = [
    "dataset_config=fake",
    "general.device=cpu",
    "general.num_workers=0",
    "schedule.layer_order=[0]",
    "schedule.growth_steps_per_layer=1",
    "schedule.training_steps_after_growth=1",
]


def _run_agronomy(*overrides: str, cwd) -> subprocess.CompletedProcess:
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MLFLOW_DISABLE_AGENT_HINT": "1"}
    return subprocess.run(
        [sys.executable, "-m", "agronomy", *overrides],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def test_tiny_fogro_run_with_mlflow(tmp_path):
    """Train, grow once (FoGro) and train again, logging to a local MLflow store."""
    result = _run_agronomy(
        *TINY_RUN, f"paths.output_dir={tmp_path}", "tracker=mlflow", cwd=tmp_path
    )
    log = result.stdout + result.stderr
    assert result.returncode == 0, log[-3000:]
    assert "[growth]" in log
    assert "Termination reason: completed_all_steps (3 steps)" in log
    assert (tmp_path / "mlflow" / "mlflow.db").exists()
