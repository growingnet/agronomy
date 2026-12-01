# Agronomy

Agronomy runs **train-and-grow** experiments on growing neural networks built with
[GroMo](https://github.com/growingnet/gromo). Training alternates SGD epochs with
*growth steps* that add neurons to the network, following a growth schedule. Every
part of an experiment is set in [Hydra](https://hydra.cc) configs: dataset, model,
optimizer, growth method (FoGro, GradMax, random), schedule and experiment tracker
(MLflow or Weights & Biases).

> **Status:** early development, not released on PyPI yet. The code is being ported
> from an internal research repository.

## Installation

<!-- installation-start -->
Agronomy is not released yet: install it from a clone of the repository, with
[uv](https://docs.astral.sh/uv/).

**Requirements:** git, Python ≥ 3.11 (uv can install it for you), and uv
(`curl -LsSf https://astral.sh/uv/install.sh | sh`, or see the
[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).

1. Clone the repository:

   ```bash
   git clone https://github.com/growingnet/agronomy.git
   cd agronomy
   ```

2. Create the environment (`.venv/`) with agronomy, its dependencies and the
   development tools (pytest, pre-commit, ty). gromo is installed from its `main`
   branch, at the commit locked in `uv.lock`:

   ```bash
   uv sync
   ```

   Add the options you need to this command, in a single `uv sync` call (each call
   replaces the previous selection):

   | Option | Installs | Needed for |
   |---|---|---|
   | `--extra wandb` | Weights & Biases | `tracker=wandb` (e.g. the GradMax configs) |
   | `--extra slurm` | hydra-submitit-launcher | `hydra/launcher=submitit_slurm` |
   | `--all-extras` | both extras above | |
   | `--group eeg` | the EEG use case (`use_cases/eeg`) | the `eeg_*` configs |
   | `--group doc` | Sphinx and its extensions | building the documentation |

   For example: `uv sync --all-extras --group eeg`.

3. Check the installation:

   ```bash
   uv run agronomy --help
   uv run pytest          # about 15 s, includes a tiny CPU training run
   ```

4. Run an experiment, from the root of the clone:

   ```bash
   uv run agronomy --config-name=<config> [overrides...]
   ```

   or activate the environment once (`source .venv/bin/activate`) and call
   `agronomy` directly.

**For developers**, two more steps:

- Install the pre-commit hooks, which run the linters at each commit:
  `uv run pre-commit install`.
- To develop against a development version of gromo, check gromo out next to
  agronomy (`<parent>/gromo` and `<parent>/agronomy`) and follow
  [Developing against a development version of GroMo](https://github.com/growingnet/agronomy/blob/main/CONTRIBUTING.md#developing-against-a-development-version-of-gromo).
  The shortest form is to prefix any command with `uv run --with-editable ../gromo`.

The checks run by the CI, the conventions and the release process are described in
[CONTRIBUTING.md](https://github.com/growingnet/agronomy/blob/main/CONTRIBUTING.md).
<!-- installation-end -->

## Usage

```bash
uv run agronomy --config-name=<config> [overrides...]
uv run agronomy --config-name=<config> -m [sweep overrides...]   # Hydra multirun
```

Datasets are read from and downloaded to `$AGRONOMY_DATA_DIR` (default `./data`).
Outputs (Hydra run directories, MLflow store) go to `$AGRONOMY_OUTPUT_DIR` (default
`./outputs`).

## Use cases

Reproductions of published experiments, documented in the
[documentation](https://growingnet.github.io/agronomy/):

- **GradMax** (Evci et al., ICLR 2022): WRN-28-1 and VGG-11 on CIFAR-10/100
  (`--config-name=gradmax_wrn`, `gradmax_vgg`).
- **EEG** (Velut et al., IJCNN 2026): growing the classification head of an EEG CNN
  (`uv sync --group eeg`, then `--config-name=eeg_growth` or `eeg_full`). The EEG code
  lives in [`use_cases/`](use_cases/README.md).

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
