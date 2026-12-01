import logging
import os
import re
from pathlib import Path
from typing import Any

import torch
import torch.utils.data
from gromo.containers.growing_container import GrowingContainer
from gromo.utils.training_utils import gradient_descent
from hydra.utils import instantiate
from mlflow.utils.git_utils import get_git_branch, get_git_commit
from omegaconf import DictConfig, OmegaConf

from agronomy.create_growth_schedule import (
    BatchLimit,
    generate_schedule,
    write_schedule_file,
)
from agronomy.data_handling import get_dataloaders as new_get_dataloaders
from agronomy.data_handling.datasets import resolve_train_transform_key
from agronomy.data_handling.utils import dataloader_description, make_dataloader
from agronomy.models import get_model_from_config
from agronomy.tracking import ExperimentTracker


def _growable_layer_count(model: GrowingContainer) -> int:
    """Layer count used by `layer_order` indices (same space as `generate_schedule`).

    Prefers `_growable_layers` when present; otherwise falls back to `_growing_layers`.
    """
    if hasattr(model, "_growable_layers"):
        assert isinstance(model._growable_layers, (list, tuple)), (
            "Expected model._growable_layers to be a list"
        )
        return len(model._growable_layers)
    return len(model._growing_layers)


class EarlyStopping:
    """
    Class to handle early stopping.

    Methods
    -------
    __init__ to initialize patience, min_delta and
    choose between maximize or minimize the monitored value.
    check(self, value) to check if training should stop.
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = "min"):
        """
        Initialize the EarlyStopping object.

        Parameters
        ----------
        patience : int
            Number of epochs to wait for improvement before stopping.
        min_delta : float
            Minimum change in the monitored metric to qualify as an improvement.
            In "min" mode, patience is reset if: (metric < best_value - min_delta).
            In "max" mode, patience is reset if: (metric > best_value + min_delta).
        mode : str
            One of {"min", "max"}. In "min" mode, training will stop when the
            quantity monitored has stopped decreasing; in "max" mode it will
            stop when the quantity monitored has stopped increasing.
        """
        self.patience = patience
        self.min_delta = min_delta
        if mode not in ["min", "max"]:
            raise ValueError("mode should be 'min' or 'max'")
        if mode == "min":
            self.sign = -1
        else:
            self.sign = 1
        self.best_value = -float("inf")
        self.counter = 0

    def reset(self) -> None:
        """
        Reset the early stopping counter and best value.
        """
        self.best_value = -float("inf")
        self.counter = 0

    def check(self, value: float) -> bool:
        """
        Check if training should stop based on the monitored value.

        Parameters
        ----------
        value : float
            Current value of the monitored metric.

        Returns
        -------
        bool
            True if training should stop, False otherwise.
        """
        if self.sign * value > (self.best_value + self.sign * self.min_delta):
            self.best_value = max(self.sign * value, self.best_value)
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
            return False


# ---------------------------------------------------------------------------
# Metric grouping
# ---------------------------------------------------------------------------
# The trackers (WandB / MLflow) build their UI sections from the '/'-separated
# metric path. ``grouped_metric_key`` maps the flat keys produced by the training
# loop and growth step onto that grouped namespace. Only the *logged* name is
# rewritten: the internal ``logs`` dict keys (and ``early_stopping.metric_name``)
# keep their flat names, so training logic and configs are untouched.

# Exact flat-key -> grouped-key mapping.
_GROUPED_METRIC_EXACT: dict[str, str] = {
    # performance/loss
    "train_loss": "performance/loss/train",
    "val_loss": "performance/loss/val",
    "test_loss": "performance/loss/test",
    "final_train_loss": "performance/loss/final_train",
    "final_val_loss": "performance/loss/final_val",
    "final_test_loss": "performance/loss/final_test",
    # performance/accuracy
    "train_accuracy": "performance/accuracy/train",
    "val_accuracy": "performance/accuracy/val",
    "test_accuracy": "performance/accuracy/test",
    "best_val_accuracy": "performance/accuracy/best_val",
    "best_test_accuracy": "performance/accuracy/best_test",
    "final_train_accuracy": "performance/accuracy/final_train",
    "final_val_accuracy": "performance/accuracy/final_val",
    "final_test_accuracy": "performance/accuracy/final_test",
    # performance/step (step indices, not loss/accuracy)
    "best_step": "performance/step/best",
    "final_step": "performance/step/final",
    # capacity
    "number_of_parameters": "capacity/number_of_parameters",
    "added_neurons": "capacity/added_neurons",
    "maximum_added_neurons": "capacity/maximum_added_neurons",
    # growth
    "top_eigenvalue": "growth/top_eigenvalue",
    "delta_gamma": "growth/gamma/delta",
    "extension_gamma_input": "growth/gamma/input",
    "extension_gamma_output": "growth/gamma/output",
    "gamma": "growth/gamma/legacy",
    "number_of_line_search_iterations": "growth/line_search/iterations",
    "selected_update": "growth/selected_update",
    "using_growth_schedule": "growth/using_schedule",
    "schedule_step": "growth/schedule_step",
    "grow_all_at_once": "growth/grow_all_at_once",
    # growth diagnostics on the growth set (metric_prefix "train" or "growth_set")
    "initial_train_loss": "growth/initial_loss",
    "initial_train_accuracy": "growth/initial_accuracy",
    "initial_growth_set_loss": "growth/initial_loss",
    "initial_growth_set_accuracy": "growth/initial_accuracy",
    "growth_set_loss": "growth/post_loss",
    "growth_set_accuracy": "growth/post_accuracy",
    # optim / time
    "learning_rate": "optim/learning_rate",
    "is_growth_step": "optim/is_growth_step",
    "step_duration": "time/step_duration",
    "total_duration": "time/total_duration",
}

# Ordered (prefix -> replacement) rules, applied longest/most-specific first.
# The ``*_extra_`` keys arrive from ``MetricTracker.extra_logs``; the
# ``*_statistics`` keys arrive already '/'-nested from ``log_layers_metrics``.
_GROUPED_METRIC_PREFIXES: tuple[tuple[str, str], ...] = (
    ("best_val_extra_", "performance/extra/best_val/"),
    ("best_test_extra_", "performance/extra/best_test/"),
    ("val_extra_", "performance/extra/val/"),
    ("test_extra_", "performance/extra/test/"),
    ("weights_statistics/", "weights/"),
    ("layers_statistics_pre_normalization/", "weights_pre_norm/"),
)

# Per-layer suffixes for the grow-all path (``layer_{i}_{suffix}``).
_GROUPED_METRIC_LAYER_SUFFIXES: dict[str, str] = {
    "added_neurons": "capacity/layer_{i}/added_neurons",
    "top_eigenvalue": "growth/layer_{i}/top_eigenvalue",
    "delta_gamma": "growth/layer_{i}/gamma/delta",
    "extension_gamma_input": "growth/layer_{i}/gamma/input",
    "extension_gamma_output": "growth/layer_{i}/gamma/output",
    "number_of_line_search_iterations": "growth/layer_{i}/line_search/iterations",
    "final_loss": "growth/layer_{i}/final_loss",
    "final_accuracy": "growth/layer_{i}/final_accuracy",
}

# Layer-size suffixes for the single-layer path (``{layer_name}_{suffix}``).
_GROUPED_METRIC_SIZE_SUFFIXES: tuple[str, ...] = (
    "in_neurons",
    "out_features",
    "out_channels",
    "hidden_neurons",
)


def grouped_metric_key(key: str) -> str:
    """Map a flat metric key to its grouped, ``/``-namespaced form.

    Unknown keys are returned unchanged (so nothing silently disappears),
    and the mapping is idempotent.

    Parameters
    ----------
    key : str
        The flat metric key as produced by the training loop / growth step.

    Returns
    -------
    str
        The grouped metric key to log to the tracker.
    """
    if key in _GROUPED_METRIC_EXACT:
        return _GROUPED_METRIC_EXACT[key]

    # updates_information_pre_selection/{i}/{field} -> growth/updates/layer_{i}/{field}
    match = re.match(r"^updates_information_pre_selection/(\d+)/(.+)$", key)
    if match:
        return f"growth/updates/layer_{match.group(1)}/{match.group(2)}"

    # per-layer grow-all keys: layer_{i}_{suffix}
    match = re.match(r"^layer_(\d+)_(.+)$", key)
    if match:
        suffix = match.group(2)
        if suffix in _GROUPED_METRIC_LAYER_SUFFIXES:
            return _GROUPED_METRIC_LAYER_SUFFIXES[suffix].format(i=match.group(1))

    for prefix, replacement in _GROUPED_METRIC_PREFIXES:
        if key.startswith(prefix):
            return replacement + key[len(prefix) :]

    # layer-size keys: {layer_name}_{suffix} -> capacity/{layer_name}/{suffix}
    for suffix in _GROUPED_METRIC_SIZE_SUFFIXES:
        tail = "_" + suffix
        if key.endswith(tail):
            return f"capacity/{key[: -len(tail)]}/{suffix}"

    return key


def log_layers_metrics(
    layer_metrics: dict,
    step: int,
    tracker: ExperimentTracker,
    prefix: str | None = None,
    logger: logging.Logger | None = None,
) -> None:
    """
    Log the (possibly nested) metrics of the layers to the experiment tracker.

    Parameters
    ----------
    layer_metrics : dict
        layers metrics
    step : int
        step number
    tracker : ExperimentTracker
        Backend the metrics are logged to.
    prefix : str, optional
        prefix to add to the keys
    logger : logging.Logger, optional
        Logger to use for logging warnings and errors
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    if prefix is not None:
        prefix = prefix.replace("(", "-").replace(")", "-")
    for key, value in layer_metrics.items():
        if key in [
            "device",
            "device_model",
            "epoch_type",
            "gamma_history",
            "loss_history",
            "aux_loss_history",
            "eigenvalues_extension",
        ]:
            continue
        # Nest with '/' so the trackers group the metric (see grouped_metric_key).
        prefix_key = f"{prefix}/{key}" if prefix is not None else key
        if isinstance(value, dict):
            log_layers_metrics(
                layer_metrics=value,
                step=step,
                tracker=tracker,
                prefix=prefix_key,
                logger=logger,
            )
        else:
            grouped_key = grouped_metric_key(prefix_key)
            try:
                tracker.log_metric(grouped_key, value, step=step)
            except TypeError:
                logger.error(f"Cannot log {grouped_key} with value {value}")


def setup_device(cfg: DictConfig) -> torch.device:
    """
    Setup the device for training.

    Parameters
    ----------
    cfg : DictConfig
        Configuration

    Returns
    -------
    torch.device
        Device to use
    """
    from gromo.utils.utils import global_device, set_device

    set_device(torch.device(cfg.general.device))
    device = global_device()
    logger = logging.getLogger(__name__)
    if cfg.general.device == "cuda" and device.type != "cuda":
        logger.warning(
            f"Requested device 'cuda' but no CUDA device is available. Using '{device.type}' instead."
        )
    logger.info(f"Using device: {device}")
    if device.type == "cuda":
        logger.info(f"CUDA device name: {torch.cuda.get_device_name(0)}")

    return device


def create_dataloaders(
    cfg: DictConfig, device: torch.device
) -> tuple[
    torch.utils.data.DataLoader | None,
    torch.utils.data.DataLoader,
    torch.utils.data.DataLoader,
    torch.utils.data.DataLoader,
    tuple,
]:
    """
    Create dataloaders for training, validation, and testing.

    Parameters
    ----------
    cfg : DictConfig
        Configuration
    device : torch.device
        Device to use

    Returns
    -------
    tuple
        growth_loader (or None), train_loader, val_loader, test_loader, input_shape
    """
    if "split_factory" in cfg.dataset_config:
        # Pre-split datasets: `split_factory` returns (train, val, test) datasets.
        # The loaders are built as the former EEG path did: every loader gets a
        # seeded generator (even without shuffling, an iterator draws its worker
        # base seed from it, otherwise from the global RNG).
        train_dataset, val_dataset, test_dataset = instantiate(
            cfg.dataset_config.split_factory
        )
        loader_options = {
            "batch_size": cfg.general.batch_size,
            "num_workers": cfg.general.num_workers,
            "device": device,
            "seed": cfg.general.get("seed", torch.initial_seed()),
        }
        train = make_dataloader(
            train_dataset, shuffle=True, drop_last=True, **loader_options
        )
        val = make_dataloader(
            val_dataset, shuffle=False, drop_last=False, **loader_options
        )
        test = make_dataloader(
            test_dataset, shuffle=False, drop_last=False, **loader_options
        )
        return (None, train, val, test, train.dataset[0][0].shape)
    elif "dataset" in cfg.dataset_config:
        # New Hydra-configurable dataset API
        split_val = cfg.dataset_config.split_train_val
        separate_growth = cfg.growing.get("separate_growth_and_train_set", False)
        growth_ratio = cfg.growing.get("growth_set_split_ratio", 0.2)
        growth_augmented = cfg.growing.get("growth_set_augmentation", True)
        seed = cfg.general.get("seed", torch.initial_seed())

        train_tf = resolve_train_transform_key(cfg.dataset_config)

        splits: dict[str, dict[str, Any]] = {
            "test": {
                "source": "test",
                "proportion": 1.0,
                "transforms": "standard",
                "shuffle": False,
                "drop_last": False,
            },
        }
        if separate_growth:
            growth_tf = train_tf if growth_augmented else "standard"
            splits["train"] = {
                "source": "train",
                "proportion": 1.0 - split_val - growth_ratio,
                "transforms": train_tf,
                "shuffle": True,
                "drop_last": True,
                "seed": seed,
            }
            splits["val"] = {
                "source": "train",
                "proportion": split_val,
                "transforms": "standard",
            }
            splits["growth"] = {
                "source": "train",
                "proportion": growth_ratio,
                "transforms": growth_tf,
                "shuffle": True,
                "seed": seed,
            }
        else:
            splits["train"] = {
                "source": "train",
                "proportion": 1.0 - split_val,
                "transforms": train_tf,
                "shuffle": True,
                "drop_last": True,
                "seed": seed,
            }
            splits["val"] = {
                "source": "train",
                "proportion": split_val,
                "transforms": "standard",
            }
        loaders = new_get_dataloaders(
            cfg.dataset_config,
            splits=splits,
            batch_size=cfg.general.batch_size,
            num_workers=cfg.general.num_workers,
            device=device,
            seed=seed,
        )

        train_loader = loaders["train"]
        val_loader = loaders["val"]
        test_loader = loaders["test"]
        growth_loader = loaders.get("growth")
        input_shape = train_loader.dataset[0][0].shape

        logger = logging.getLogger(__name__)
        if growth_loader is not None:
            logger.info("Growth loader:")
            logger.info(dataloader_description(growth_loader))
        logger.info("Train loader:")
        logger.info(dataloader_description(train_loader))
        logger.info("Val loader:")
        logger.info(dataloader_description(val_loader))
        logger.info("Test loader:")
        logger.info(dataloader_description(test_loader))

        return growth_loader, train_loader, val_loader, test_loader, input_shape
    else:
        raise ValueError(
            f"dataset_config {cfg.dataset_config.get('name')!r} defines neither a "
            "`dataset` block (with `sources` and `transforms`, see "
            "`configs/dataset_config/cifar10.yaml`) nor a `split_factory`."
        )


def initialize_model(
    cfg: DictConfig,
    input_shape,
    num_classes: int,
    device: torch.device,
):
    """
    Initialize the model from configuration.

    Parameters
    ----------
    cfg : DictConfig
        Configuration
    input_shape : tuple
        Input shape
    num_classes : int
        Number of output classes
    device : torch.device
        Device to use

    Returns
    -------
    GrowingContainer
        Initialized model
    """
    # Load model config
    if "_target_" in cfg.model:
        # External model: the other keys of the model config are passed as they
        # are, the data-dependent arguments are added at call time (outside
        # OmegaConf, so that they keep their Python types).
        model_factory = instantiate(cfg.model, _partial_=True)
        model = model_factory(
            input_shape=tuple(input_shape),
            out_features=num_classes,
            device=device,
        )
        logger = logging.getLogger(__name__)
        logger.info(f"Model:\n{model}")
        return model

    else:
        model_config: dict[Any, Any] = OmegaConf.to_container(cfg.model, resolve=True)  # pyright: ignore[reportAssignmentType]

        model: GrowingContainer = get_model_from_config(
            input_shape=input_shape,
            out_features=num_classes,
            device=device,
            config=model_config,
        )

        logger = logging.getLogger(__name__)
        logger.info(f"Model:\n{model}")

        return model


def create_scheduler(
    cfg: DictConfig,
    optimizer: torch.optim.Optimizer,
    num_batches_per_epoch: int | None = None,
    nb_steps: int | None = None,
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Create learning rate scheduler.

    Parameters
    ----------
    cfg : DictConfig
        Configuration
    optimizer : torch.optim.Optimizer
        Optimizer
    num_batches_per_epoch : int | None
        Number of batches per epoch
    nb_steps : int | None
        Number of total steps

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler
        Scheduler
    """
    scheduler = instantiate(
        cfg.lr_scheduler.scheduler_object,
        optimizer=optimizer,
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Scheduler: {scheduler}")

    return scheduler


def generate_growth_schedule_if_needed(
    cfg: DictConfig,
    model: GrowingContainer,
    tracker: ExperimentTracker,
):
    """
    Generate growth schedule if requested.

    Parameters
    ----------
    cfg : DictConfig
        Configuration
    model : GrowingContainer
        Model
    tracker : ExperimentTracker
        Backend the schedule file is logged to (uses its ``run_id``).

    Returns
    -------
    list or None
        Growth schedule
    """
    if not cfg.general.get("generate_schedule", True):
        return None

    logger = logging.getLogger(__name__)
    # Infer number of layers if not provided (indices match ``model._growable_layers``)
    num_layers = cfg.schedule.get("num_layers", None)
    if num_layers is None:
        num_layers = _growable_layer_count(model)
    elif hasattr(model, "_growable_layers"):
        assert isinstance(model._growable_layers, (list, tuple)), (
            "Expected model._growable_layers to be a list"
        )
        inferred = len(model._growable_layers)
        if num_layers != inferred:
            raise ValueError(
                f"schedule.num_layers ({num_layers}) must equal "
                f"len(model._growable_layers) ({inferred})."
            )

    logger.info(f"Generating growth schedule for {num_layers} layers")

    growth_warmup_steps = int(cfg.schedule.get("growth_warmup_steps", 0))
    if growth_warmup_steps < 0:
        raise ValueError(
            f"schedule.growth_warmup_steps must be positive, got {growth_warmup_steps}"
        )

    schedule = generate_schedule(
        num_layers=num_layers,
        layer_order=cfg.schedule.get("layer_order", None),
        epochs_between_growth=cfg.schedule.epochs_between_growth,
        growth_steps_per_layer=cfg.schedule.growth_steps_per_layer,
        growth_size=cfg.schedule.get("growth_size"),
        training_steps_after_growth=cfg.schedule.get("training_steps_after_growth", 0),
        include_completion_step=cfg.schedule.get("include_completion_step", False),
        growth_warmup_steps=growth_warmup_steps,
    )

    # Save to file and log as artifact
    schedule_file = f"growth_schedule_{tracker.run_id}.txt"
    write_schedule_file(schedule, schedule_file)
    tracker.log_artifact(local_path=schedule_file)
    logger.info(f"Generated and logged growth schedule with {len(schedule)} steps")

    # Save to additional output file if specified
    if cfg.schedule.get("output_file"):
        output_file = cfg.schedule.output_file
        write_schedule_file(schedule, output_file)
        logger.info(f"Also saved growth schedule to {output_file}")

    # Clean up temporary file
    if os.path.exists(schedule_file):
        os.remove(schedule_file)

    return schedule


def resolve_batch_limit(
    raw_value: BatchLimit,
    dataloader_length: int,
    config_fallback: int = -1,
) -> int | None:
    """Resolve a batch_limit value from the schedule into an int usable by dataloaders.

    Parameters
    ----------
    raw_value : BatchLimit
        The value from the schedule's fourth column.
        - ``int``: exact number of batches (``-1`` = full epoch).
        - ``float``: fraction of the dataset in ``(0, 1]``.
        - ``"hyper-parameter"``: defer to *config_fallback*.
    dataloader_length : int
        Number of batches in the dataloader (``len(dataloader)``).
    config_fallback : int, optional
        The config value to use when *raw_value* is ``"hyper-parameter"``.
        ``-1`` means no limit (full epoch). Default is ``-1``.

    Returns
    -------
    int | None
        The resolved batch limit. ``None`` means use all batches (full epoch).
    """
    if isinstance(raw_value, str):
        if raw_value != "hyper-parameter":
            raise ValueError(
                f"Invalid string batch_limit value: '{raw_value}'. "
                "Only 'hyper-parameter' is supported."
            )
        if config_fallback == -1:
            return None
        return config_fallback
    if isinstance(raw_value, float):
        if not (0.0 < raw_value <= 1.0):
            raise ValueError(f"Float batch_limit must be in (0, 1], got {raw_value}")
        return max(1, round(raw_value * dataloader_length))
    # int case
    if raw_value == -1:
        return None
    if raw_value <= 0:
        raise ValueError(f"Integer batch_limit must be -1 or positive, got {raw_value}")
    return raw_value


def perform_training_step(
    cfg: DictConfig,
    model: GrowingContainer,
    step: int,
    train_loader,
    loss_function_train,
    top_1_accuracy,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    batch_limit: int | None = None,
) -> dict:
    """
    Perform a standard training step.

    Parameters
    ----------
    cfg : DictConfig
        Configuration
    model : GrowingContainer
        Model
    step : int
        Current step
    train_loader : DataLoader
        Training data loader
    loss_function_train : callable
        Loss function
    top_1_accuracy : callable
        Accuracy function
    optimizer : torch.optim.Optimizer
        Optimizer
    scheduler : torch.optim.lr_scheduler.LRScheduler | None
        Scheduler
    device : torch.device
        Device
    batch_limit : int or None
        If not None, limit the number of batches to use
        for training.

    Returns
    -------
    dict
        logs
    """
    # scheduler.current_epoch = step - 1
    if cfg.dataset_config.get("cutmix_prob", 0.0) > 0.0:
        # The former CutMix path relied on a deprecated training loop that is
        # incompatible with torch LR schedulers; it is not ported.
        raise NotImplementedError(
            "CutMix (dataset_config.cutmix_prob > 0) is not supported."
        )
    else:
        train_loss, train_accuracy = gradient_descent(
            model=model,
            train_dataloader=train_loader,
            optimizer=optimizer,
            loss_function=loss_function_train,
            metrics=top_1_accuracy,
            batch_limit=batch_limit,
            device=device,
            scheduler=scheduler,
            scheduler_step_granularity=cfg.lr_scheduler.scheduler_step_granularity,
        )

    logs: dict[str, int | float] = dict()
    logs["train_loss"] = train_loss
    logs["train_accuracy"] = train_accuracy
    logs["learning_rate"] = (  # type: ignore
        optimizer.param_groups[0]["lr"]
        if scheduler is None
        else scheduler.get_last_lr()[0]
    )
    logs["selected_update"] = -1

    return logs


def log_git_commit_repo(
    repo_path: Path,
    repo_name: str | None = None,
    tag_dict: dict | None = None,
) -> dict[str, str]:
    """
    Log git commit and branch info for a given repository path using MLflow utilities.

    Parameters
    ----------
    repo_path : str
        Path to the git repository
    repo_name : str, optional
        Name of the repository (used for tagging) if None, end of path is used
    tag_dict : dict, optional
        Dictionary to store tags, if None a new dict is created

    Returns
    -------
    dict
        Git commit and branch information
    """
    if tag_dict is None:
        tag_dict = dict()
    if repo_name is None:
        repo_name = repo_path.name
    logger = logging.getLogger(__name__)
    try:
        git_commit = get_git_commit(str(repo_path))
        git_branch = get_git_branch(str(repo_path))

        if git_commit:
            tag_dict[f"git_commit_{repo_name}"] = git_commit
            logger.info(f"Git commit for {repo_name}: {git_commit}")
        else:
            logger.warning(f"No git commit found for repository at {repo_path}")
        if git_branch:
            tag_dict[f"git_branch_{repo_name}"] = git_branch
            logger.info(f"Git branch for {repo_name}: {git_branch}")
        else:
            logger.warning(f"No git branch found for repository at {repo_path}")
    except Exception as e:
        logger.warning(f"Could not retrieve git information for {repo_path}: {e}")

    return tag_dict


def log_git_commit(
    tag_dict: dict | None = None,
) -> dict[str, str]:
    """
    Log git commit and branch info using MLflow utilities.

    Log the main repository and the gromo repository.

    Parameters
    ----------
    tag_dict : dict, optional
        Dictionary to store tags, if None a new dict is created

    Returns
    -------
    dict
        Git commit and branch information
    """
    if tag_dict is None:
        tag_dict = dict()

    import agronomy

    logger = logging.getLogger(__name__)
    tag_dict["version_agronomy"] = agronomy.__version__
    # Log git commit and branch info using MLflow utilities
    # Main repo (src/agronomy/ -> repository root)
    repo_path = Path(__file__).parent.parent.parent
    log_git_commit_repo(repo_path, repo_name="agronomy", tag_dict=tag_dict)

    # gromo repo
    try:
        import gromo

        tag_dict["version_gromo"] = getattr(gromo, "__version__", "unknown")
        gromo_repo_path = Path(gromo.__file__).parent.parent.parent
        log_git_commit_repo(gromo_repo_path, repo_name="gromo", tag_dict=tag_dict)
    except ImportError:
        logger.warning("Could not import gromo to log its git information.")

    return tag_dict


def save_model(
    model: torch.nn.Module,
    model_name: str,
    sample_input: torch.Tensor,
    device: torch.device,
    tracker: ExperimentTracker,
):
    """
    Save the model through the experiment tracker.

    The backend decides whether the model is uploaded (MLflow) or written to the
    Hydra run directory (WandB / none).

    Parameters
    ----------
    model : torch.nn.Module
        Model to save
    model_name : str
        Name of the saved model (e.g. ``best_model`` / ``final_model``)
    sample_input : torch.Tensor
        Sample input used to infer a model signature (MLflow flavour)
    device : torch.device
        Device the sample input is moved to for the forward pass
    tracker : ExperimentTracker
        Backend the model is saved to.
    """
    tracker.log_model(
        model=model,
        name=model_name,
        sample_input=sample_input,
        device=device,
    )
