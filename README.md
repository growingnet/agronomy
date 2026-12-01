# Agronomy

Agronomy runs **train-and-grow** experiments on growing neural networks built with
[GroMo](https://github.com/growingnet/gromo). Training alternates SGD epochs with
*growth steps* that add neurons to the network, following a growth schedule. Every
part of an experiment is set in [Hydra](https://hydra.cc) configs: dataset, model,
optimizer, growth method (FoGro, GradMax, random), schedule and experiment tracker
(MLflow or Weights & Biases).

> **Status:** early development. The code is being ported from an internal research
> repository.

## Installation

```bash
pip install agronomy            # once released
pip install "agronomy[wandb]"   # Weights & Biases tracker
pip install "agronomy[slurm]"   # SLURM launcher (submitit)
```

Development install, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/TheoRudkiewicz/agronomy
cd agronomy
uv sync                  # package + dev tools
uv run pre-commit install
```

## Usage

```bash
agronomy --config-name=<config> [overrides...]
agronomy --config-name=<config> -m [sweep overrides...]   # Hydra multirun
```

Datasets are read from and downloaded to `$AGRONOMY_DATA_DIR` (default `./data`).
Outputs (Hydra run directories, MLflow store) go to `$AGRONOMY_OUTPUT_DIR` (default
`./outputs`).

## Use cases

- **GradMax reproduction**: WRN-28-1 and VGG-11 on CIFAR-10/100
  (`--config-name=gradmax_wrn`, `gradmax_vgg`).
- **EEG (StarVEP)**: growing the classifier head of an EEG CNN
  (`uv sync --group eeg`, then `--config-name=eeg_growth` or `eeg_full`). See
  [`use_cases/`](use_cases/README.md).

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
