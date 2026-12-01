# Experiment tracking (`tracker/`)

Selects and configures the experiment-tracking backend. Replaces the former
`mlflow/` group. Pick a backend with `tracker=<name>`:

```bash
python train_and_grow.py                       # MLflow (default)
python train_and_grow.py tracker=wandb          # WandB online
python train_and_grow.py tracker=wandb_offline  # WandB offline (no internet)
python train_and_grow.py tracker=none           # tracking disabled
```

## Available configs

| Config | Backend | Notes |
|--------|---------|-------|
| `mlflow.yaml` | mlflow | Default. SQLite store under `~/tau_frugal/$USER/mlflow` (was `mlflow/iceberg`). |
| `mlflow_files.yaml` | mlflow | File store `~/tau_frugal/$USER/mlruns` (was `mlflow/iceberg_files`). |
| `mlflow_local.yaml` | mlflow | Local `./mlruns` (was `mlflow/default`). |
| `wandb.yaml` | wandb | Online W&B; models saved locally, not uploaded. |
| `wandb_offline.yaml` | wandb | Offline mode for SLURM nodes; `wandb sync` later. |
| `none.yaml` | none | No tracking; model still written to the run dir. |

## Common parameters

| Parameter | Backends | Description |
|-----------|----------|-------------|
| `backend` | all | `mlflow` \| `wandb` \| `none`. |
| `experiment_name` | mlflow, wandb | MLflow experiment / WandB project. |
| `run_name` | mlflow, wandb | Run name (`null` = auto). |
| `log_system_metrics` | mlflow, wandb | CPU/GPU/memory metrics. |

## MLflow-only

| Parameter | Description |
|-----------|-------------|
| `tracking_uri` | Backend store URI (`sqlite:///…`, `file:…`, or server URL). |
| `artifact_location` | Artifact store; set only at experiment creation. |

## WandB-only

| Parameter | Description |
|-----------|-------------|
| `entity` | W&B team/user (`null` = default). |
| `mode` | `online` \| `offline` \| `disabled`. |
| `upload_small_artifacts` | Upload config + growth schedule (models are never uploaded). |
| `model_save_format` | `full` (`torch.save(model)`, default) \| `mlflow` \| `state_dict`. |
| `api_key_env` | Env var holding the API key (default `WANDB_KEY`; online only). |
| `api_key_file` | Optional gitignored file with the key. **Never commit a key.** |

## Logged information (mlflow / wandb)

- All Hydra config parameters (flattened; typed for WandB, stringified for MLflow)
- Git commit/branch, SLURM job id / node, device info
- Per-step train/val/test loss & accuracy, best val/test accuracy
- Model checkpoints — MLflow: uploaded; WandB/none: saved to the Hydra run dir
- Training log file and full Hydra config (YAML)
