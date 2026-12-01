# Reproducing published experiments

The configurations of the experiments of two papers ship with agronomy. Each page
maps the paper's setup to the corresponding config files, gives the commands, and
lists the known differences with the paper. Neither page reports results obtained
with agronomy: the numbers shown are the papers' own, as targets to compare against.

```{toctree}
:maxdepth: 1

GradMax on CIFAR-10/100 <gradmax>
EEG: growing the classification head <eeg>
```

(reproducing-setup)=
## Common setup

Agronomy trains networks built with [gromo](https://github.com/growingnet/gromo),
the library of growing modules. Both experiments use gromo's first-order growth
machinery (the `growing` config group, `method: fogro`); they differ in how the
new neurons are initialised.

**Installation.** Agronomy is not released on PyPI yet: install it from a clone,
with [uv](https://docs.astral.sh/uv/) (see {doc}`../installation`):

```bash
git clone https://github.com/growingnet/agronomy.git
cd agronomy
uv sync --extra wandb            # GradMax (the configs log to Weights & Biases)
uv sync --group eeg              # EEG (installs the EEG use-case code)
```

Combine the options in one `uv sync` call if you need both (a later `uv sync`
replaces the set of installed extras and groups). The commands of both pages run
from the root of the clone with `uv run agronomy --config-name=...`.

**Trackers.** The GradMax configs log to Weights & Biases (`tracker=wandb`, which
needs the `wandb` extra and an API key); the EEG configs log to MLflow (the
default). Any config accepts `tracker=mlflow`, `tracker=wandb`,
`tracker=wandb_offline` or `tracker=none`.

**Paths.** Datasets are read from or downloaded to `$AGRONOMY_DATA_DIR` (default
`./data`). Outputs go to `$AGRONOMY_OUTPUT_DIR` (default `./outputs`): the Hydra run
directories in `$AGRONOMY_OUTPUT_DIR/hydra_outputs/outputs/<date>/<time>/` (single
runs) or `.../multirun/<date>/<time>/<job>/` (sweeps), and the MLflow store in
`$AGRONOMY_OUTPUT_DIR/mlflow/`.

**Steps.** A run follows a *growth schedule*, a list of steps. A step is either an
SGD step, one pass over the training set or a fraction of it, or a growth step,
which adds neurons. The test set is evaluated after every step. "Epochs" count SGD
passes over the training set.
