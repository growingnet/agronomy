# Hydra Configuration (`hydra/`)

Controls the Hydra output directories. Launchers (e.g. SLURM) are chosen on the
command line.

## Output Paths (`default_paths.yaml`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `run.dir` | str | `${paths.output_dir}/hydra_outputs/outputs/${date}/${time}` | Output directory for single runs. |
| `sweep.dir` | str | `${paths.output_dir}/hydra_outputs/multirun/${date}/${time}` | Output directory for multi-run sweeps. |
| `sweep.subdir` | str | `${hydra.job.num}` | Subdirectory per sweep job. |

`paths.output_dir` is set in `config.yaml` from the environment variable
`AGRONOMY_OUTPUT_DIR` (default `./outputs`).

## SLURM launcher

`--multirun` sweeps run sequentially by default. To submit each job to a SLURM
cluster, install the `slurm` extra (`uv sync --extra slurm`, which installs
`hydra-submitit-launcher`) and select its launcher:

```bash
agronomy --config-name=<config> -m hydra/launcher=submitit_slurm \
    hydra.launcher.partition=<partition> hydra.launcher.timeout_min=1440 \
    hydra.launcher.gpus_per_node=1 hydra.launcher.cpus_per_task=5
```

To reuse cluster-specific settings, put a launcher config in your own config
directory, e.g. `<dir>/hydra/launcher/my_cluster.yaml`:

```yaml
# @package hydra.launcher
defaults:
  - submitit_slurm
partition: <partition>
timeout_min: 1440
gpus_per_node: 1
cpus_per_task: 5
exclude: null  # nodes to avoid, e.g. "node01,node02"
```

and run `agronomy ... -m hydra.searchpath=[file://<dir>] hydra/launcher=my_cluster`.
