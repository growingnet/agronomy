# Dataset Configuration (`dataset_config/`)

Defines how datasets are loaded, split, and transformed.

## Shared Parameters (from `base.yaml`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `path` | str | `${paths.data_dir}` | Root directory where datasets are stored/downloaded (`$AGRONOMY_DATA_DIR`, default `./data`). |
| `split_train_val` | float | `0.05` | Fraction of training data reserved for validation. Set to `0.0` to disable validation. |

## Per-Dataset Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | str | **required** | Dataset identifier used for logging and dispatch. |
| `num_classes` | int | **required** | Number of output classes. |
| `dataset._target_` | str | **required** | Fully qualified class name for Hydra instantiation. |
| `dataset.root` | str | `${dataset_config.path}` | Data root directory. |
| `dataset.download` | bool | `true` | Download data if missing. |
| `sources.train.extra_args` | dict | varies | Keyword arguments passed to the dataset constructor for the training split. |
| `sources.test.extra_args` | dict | varies | Keyword arguments passed to the dataset constructor for the test split. |
| `transforms.standard` | Compose | **required** | Transform pipeline for validation, test, and growth evaluation. |
| `transforms.augmented` | Compose | optional | Transform pipeline for training. Training uses `"augmented"` iff this **key** exists under `transforms` (membership), not iff the value is non-null—omit the key to use `standard` for training, rather than `augmented: null`. |
| `cutmix_prob` | float | `0.0` | Must be `0.0`: CutMix is not supported (a positive value raises `NotImplementedError`). |
| `targets_field` | str | (auto) | Attribute name for targets if non-standard (e.g., `_labels` for Food101). |
| `used_classes` | int \| null | `null` | If set, only use this many classes (subset selection). |

## Pre-split datasets (`split_factory`)

Instead of the `dataset` / `sources` / `transforms` blocks, a dataset config can
define `split_factory`: a Hydra `_target_` that returns the `(train, val, test)`
datasets. Agronomy then builds the DataLoaders (train shuffled with `drop_last`,
val/test in order; all with a generator seeded with `general.seed`). This is how
the EEG use case loads its data (`dry-ricker.yaml`, code in `use_cases/eeg`).

## EEG-Specific Parameters (`dry-ricker.yaml`)

The `dry-ricker` dataset (EEG use case, needs `uv sync --group eeg`) uses a
`split_factory` and has its own set of parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `fmin` | int | `1` | Minimum frequency (Hz) for bandpass filtering. |
| `fmax` | int | `40` | Maximum frequency (Hz) for bandpass filtering. |
| `window_size` | float | `0.35` | Window size in seconds for signal segmentation. |
| `sample_freq` | int | `500` | Sampling frequency (Hz). |
| `fps` | int | `60` | **[UNCLEAR]** Frames per second — exact role in the EEG pipeline is not documented. |
| `timewise` | str | `time_sample` | **[UNCLEAR]** Temporal processing mode. Exact options and behavior are not documented. |
| `n_class` | int | `5` | Number of EEG classes. |
| `ncal` | int | `4` | Number of calibration trials. |
| `participant` | str | `"P1"` | Participant identifier (e.g., `P1` through `P24`). |
| `pretrain` | bool | `false` | **[UNCLEAR]** Whether to use a pre-trained model/features. Exact behavior is not documented. |
| `balanced_accuracy` | bool | `true` | Whether to use balanced accuracy as the evaluation metric. |

## Available Configs

| Config | Dataset | Classes |
|--------|---------|---------|
| `fake.yaml` | Random images (`torchvision.datasets.FakeData`, no download; for tests) | 10 |
| `mnist.yaml` | MNIST handwritten digits | 10 |
| `cifar10.yaml` | CIFAR-10 | 10 |
| `cifar100.yaml` | CIFAR-100 | 100 |
| `dry-ricker.yaml` | StarVEP dry-electrode EEG (binary window classification) | 2 |

## Adding a New Dataset

Create `<name>.yaml` with `defaults: [base, _self_]`, a `name`, `num_classes`, and
either a `dataset` block (`_target_` of a torchvision-style dataset class, with
`sources.train.extra_args` / `sources.test.extra_args` and `transforms.standard`,
optionally `transforms.augmented`; see `cifar10.yaml`) or a `split_factory` (see
above). Keep it in your own config directory and add it with `--config-dir <dir>`
or `hydra.searchpath=[file://<dir>]`.
