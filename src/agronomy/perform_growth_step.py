import logging
from dataclasses import dataclass
from typing import Any, Callable, Literal, cast, get_args

import torch
import torch.utils.data
from gromo.containers.growing_block import GrowingBlock, RestrictedConv2dGrowingBlock
from gromo.containers.growing_container import GrowingContainer
from gromo.containers.growing_mlp import GrowingMLP
from gromo.containers.sequential_growing_container import SequentialGrowingModel
from gromo.modules.conv2d_growing_module import Conv2dGrowingModule
from gromo.modules.growing_module import GrowingModule
from gromo.modules.linear_growing_module import LinearGrowingModule
from gromo.utils.training_utils import compute_statistics, evaluate_model
from omegaconf import DictConfig, ListConfig, OmegaConf

from agronomy.aux_train_and_grow import _growable_layer_count, resolve_batch_limit
from agronomy.create_growth_schedule import ScheduleStep
from agronomy.line_search import (
    default_setter,
    line_search,
    set_extensions_only,
    set_input_extension_only,
)


logger = logging.getLogger(__name__)

# A growable layer is a bare GrowingModule or a GrowingBlock.
GrowableLayer = GrowingModule | GrowingBlock

# The supported FoGro extension-scaling modes (see resolve_scaling_config).
ExtensionScalingMode = Literal[
    "lr_input_only", "line_search_input_only", "line_search_both"
]

# A fixed (output_extension_scale, input_extension_scale) pair: applies both
# scalings verbatim and skips the line search entirely. The first value scales
# the output extension (incoming weights of the new neurons, held on the previous
# module), the second scales the input extension (outgoing weights, on the target
# module).
FixedExtensionScaling = tuple[float, float]

# How statistics are gathered when several layers grow at once.
StatisticsMode = Literal["joint", "separate"]


# ---------------------------------------------------------------------------
# Data structures passed between the steps
# ---------------------------------------------------------------------------
@dataclass
class GrowthTargets:
    """What this growth step should grow and how big.

    Attributes
    ----------
    layers_to_grow : list[int]
        Indices (into the model's growable layers) to grow this step. Filled in
        by the selector for ordinary growth; every growable layer when growing
        all at once.
    maximum_added_neurons : int
        Upper bound on neurons added to a layer (``-1`` means "as many as the
        optimal update yields").
    grow_all_at_once : bool
        True iff every growable layer is grown in this single step.
    last_updated_layer : int
        Rotation pointer for ``selection_method="none"``; returned to the caller
        so the next step grows the next layer.
    selector : Callable[[], int] | None
        Called *after* the optimal updates are computed to pick the layer to
        grow and delete the other layers' updates. ``None`` when growing all at
        once (no selection happens).
    """

    layers_to_grow: list[int]
    maximum_added_neurons: int
    grow_all_at_once: bool
    last_updated_layer: int
    selector: Callable[[], int] | None


@dataclass
class StatisticsStrategy:
    """How statistics are gathered when several layers grow at once.

    The memory bottleneck of a growth step is the accumulated statistics
    (the S/M tensors). They are released by ``reset_computation`` only *after*
    ``compute_optimal_updates`` has consumed them, so a layer's statistics
    cannot be freed mid dataset-pass. The two modes trade dataset passes for
    statistics peak; ``"separate"`` is the default and matches the historical
    single-layer behaviour.
    """

    mode: StatisticsMode
    batch_limit: int | None
    skip: bool


@dataclass
class ScalingConfig:
    """Resolved configuration for the FoGro scaling / line-search dispatch."""

    delta_gamma: float | None  # None => delta participates in the line search
    extension_scaling_mode: ExtensionScalingMode | FixedExtensionScaling
    optimizer_lr: float  # current learning rate (mode A reads it directly)


@dataclass
class ScalingOutcome:
    """Per-layer result of the scaling / line-search phase."""

    final_loss: float | None = None
    final_accuracy: float | None = None
    n_line_search_iters: int = 0
    gamma_history: list[float] | None = None
    loss_history: list[float] | None = None
    aux_loss_history: list[float] | None = None
    delta_gamma: float = 0.0
    extension_gamma_input: float = 0.0
    extension_gamma_output: float = 0.0


@dataclass
class LayerGrowthResult:
    """Everything the orchestrator needs to apply and log one grown layer."""

    layer_index: int
    layer: GrowableLayer
    target_module: GrowingModule
    added_neurons: int
    top_eigenvalue: float
    outcome: ScalingOutcome


# ---------------------------------------------------------------------------
# Phase 0 - resolve targets
# ---------------------------------------------------------------------------
def resolve_growth_targets(
    cfg: DictConfig,
    model: GrowingContainer,
    growth_schedule_step: ScheduleStep | None,
    last_updated_layer: int,
) -> GrowthTargets:
    """Decide which layer(s) to grow, the neuron budget, and the selector.

    Mirrors the historical branching: a schedule step with ``layer_index == -1``
    grows every layer at once, a non-negative index grows that layer, and the
    config-driven path (no schedule) uses ``cfg.growing.selection_method``.
    """
    if growth_schedule_step is not None:
        _, schedule_layer_index, schedule_max_neurons, _ = growth_schedule_step
        grow_all_at_once = schedule_layer_index == -1

        if isinstance(model, SequentialGrowingModel) and not grow_all_at_once:
            model.set_growing_layers(
                scheduling_method="sequential", index=schedule_layer_index
            )

        if schedule_max_neurons != -1:
            maximum_added_neurons = schedule_max_neurons
        elif grow_all_at_once:
            maximum_added_neurons = -1
        elif isinstance(model, SequentialGrowingModel):
            maximum_added_neurons = model.number_of_neurons_to_add(
                number_of_growth_steps=cfg.growing.planned_growing_steps
            )
        else:
            maximum_added_neurons = cfg.growing.maximum_added_neurons

        layers_to_grow = (
            list(range(_growable_layer_count(model))) if grow_all_at_once else []
        )
        return GrowthTargets(
            layers_to_grow=layers_to_grow,
            maximum_added_neurons=maximum_added_neurons,
            grow_all_at_once=grow_all_at_once,
            last_updated_layer=last_updated_layer,
            selector=model.dummy_select_update,
        )

    # ---- config-driven path (no schedule) --------------------------------
    selection_method = cfg.growing.selection_method
    if selection_method == "none":
        last_updated_layer = (last_updated_layer + 1) % _growable_layer_count(model)

        def selector() -> int:
            return model.select_update(layer_index=last_updated_layer)

    elif selection_method == "fo":
        selector = model.select_best_update
    else:
        raise NotImplementedError(f"Selection method {selection_method} not implemented")

    maximum_added_neurons = (
        cfg.growing.compute_optimal_updates_kwargs.maximum_added_neurons
    )
    if isinstance(model, SequentialGrowingModel):
        maximum_added_neurons = model.number_of_neurons_to_add(
            number_of_growth_steps=cfg.growing.planned_growing_steps
        )

    return GrowthTargets(
        layers_to_grow=[],
        maximum_added_neurons=maximum_added_neurons,
        grow_all_at_once=False,
        last_updated_layer=last_updated_layer,
        selector=selector,
    )


# ---------------------------------------------------------------------------
# Phase 1 - statistics & optimal updates
# ---------------------------------------------------------------------------
def compute_growth_seed(
    dataloader: torch.utils.data.DataLoader,
    step: int,
    growth_batch_limit: int | None,
) -> int | None:
    """Seed used to draw the *same* batches for statistics and line search.

    Returns a deterministic seed when the dataloader exposes a generator,
    otherwise ``None`` (and warns if a batch limit is in effect, since the same
    batches then cannot be guaranteed across statistics and line search).
    """
    if hasattr(dataloader, "generator"):
        return torch.initial_seed() + step
    if growth_batch_limit is not None:
        logger.warning(
            "Dataloader does not have a generator attribute. "
            "Cannot set seed for using the same batch for line search."
        )
    return None


def resolve_growing_dtype(cfg: DictConfig) -> torch.dtype:
    """Resolve the dtype used for the optimal-update computation."""
    dtype_str = cfg.growing.compute_optimal_updates_kwargs.get("computation_dtype", None)
    if not dtype_str:
        return torch.float32
    if dtype_str.startswith("float"):
        return getattr(torch, dtype_str)
    return eval(dtype_str)


def build_compute_optimal_updates_kwargs(
    cfg: DictConfig, maximum_added_neurons: int, dtype: torch.dtype
) -> dict[str, Any]:
    """Build the kwargs dict passed to ``model.compute_optimal_updates``."""
    kwargs: dict[str, Any] = OmegaConf.to_container(  # type: ignore[assignment]
        cfg.growing.compute_optimal_updates_kwargs, resolve=True
    )
    assert isinstance(kwargs, dict)
    kwargs.update(
        {
            "statistical_threshold": 0,
            "maximum_added_neurons": maximum_added_neurons,
            "dtype": dtype,
        }
    )
    return kwargs


def resolve_fogro_layer_budget(
    cfg: DictConfig, layer: GrowableLayer, requested_budget: int
) -> int:
    """Resolve the neuron budget for a single FoGro layer.

    ``requested_budget`` is the budget carried by the growth targets. The value
    ``-1`` is the "resolve from the schedule" sentinel that the grow-all path
    leaves unresolved (each layer may need a different count); turn it into a
    concrete count for *this* layer via ``layer.number_of_neurons_to_add`` — the
    same rule the random path applies in ``create_random_extensions``. Any
    non-negative budget is passed through.

    Resolving here is required: a literal ``-1`` reaching
    ``compute_optimal_added_parameters`` is misread as a negative index in the
    singular-value selection (``selected[-1:] = False``), silently keeping
    ``rank - 1`` neurons instead of the intended per-step count.
    """
    if requested_budget >= 0:
        return requested_budget
    return layer.number_of_neurons_to_add(
        number_of_growth_steps=cfg.growing.planned_growing_steps
    )


def compute_fogro_updates_per_layer(
    cfg: DictConfig, model: SequentialGrowingModel, update_kwargs: dict[str, Any]
) -> None:
    """Compute the optimal update of every currently-growing layer, each with its
    own resolved neuron budget.

    Replaces ``model.compute_optimal_updates(**update_kwargs)``, which applies a
    single shared ``maximum_added_neurons`` to all growing layers (and would leak
    the unresolved ``-1`` sentinel). We instead reproduce that loop over
    ``model._growing_layers`` — exactly what the container method does — but pass
    each layer a budget resolved by ``resolve_fogro_layer_budget``. Works for a
    single growing layer (``separate`` statistics) and for all of them at once
    (``joint`` statistics).
    """
    requested_budget = update_kwargs["maximum_added_neurons"]
    for layer in model._growing_layers:
        if not isinstance(layer, (GrowingModule, GrowingContainer)):
            continue
        layer_update_kwargs = {
            **update_kwargs,
            "maximum_added_neurons": resolve_fogro_layer_budget(
                cfg, layer, requested_budget
            ),
        }
        layer.compute_optimal_updates(**layer_update_kwargs)


# ---------------------------------------------------------------------------
# Phase 2a - extension selection / creation
# ---------------------------------------------------------------------------
def create_random_extensions(
    cfg: DictConfig, layer: GrowableLayer, maximum_added_neurons: int
) -> int:
    """Create random extensions on ``layer`` and return the number added.

    The ``-1`` ("automatic") neuron budget is only meaningful for FoGro, where
    the optimal update sizes the extension. Random growth has no such update, so
    a literal ``-1`` cannot be used as an extension size (it would reach
    ``torch.nn.Conv2d`` as a negative ``out_channels``). Resolve it from the
    layer's own target size via ``number_of_neurons_to_add`` — the same rule the
    single-layer ``SequentialGrowingModel`` path uses in
    ``resolve_growth_targets``. This is the grow-all-layers case (schedule
    ``layer_index=-1`` with ``growth_size`` unset): ``resolve_growth_targets``
    leaves the budget at ``-1`` because each layer may need a different count, so
    it must be resolved here, once the specific layer is known.
    """
    layer_name = getattr(layer, "name", "unnamed")
    if maximum_added_neurons < 0:
        maximum_added_neurons = layer.number_of_neurons_to_add(
            number_of_growth_steps=cfg.growing.planned_growing_steps
        )

    # Safeguard: a negative budget can never produce a valid extension and would
    # otherwise surface as a cryptic "negative dimension" error deep inside
    # torch.nn.Conv2d / Linear when the extension layers are created.
    if maximum_added_neurons < 0:
        raise ValueError(
            f"Random growth for layer {layer_name!r} resolved to a negative "
            f"neuron budget ({maximum_added_neurons}); expected >= 0. This means "
            f"number_of_neurons_to_add returned a negative value, usually because "
            f"the layer's target size is smaller than its initial size. Check the "
            f"model's target widths and the growth schedule "
            f"(planned_growing_steps={cfg.growing.planned_growing_steps})."
        )

    if (
        cfg.growing.get("neuron_pairing", None) is not None
        and maximum_added_neurons % 2 != 0
    ):
        raise ValueError(
            f"neuron_pairing requires an even maximum_added_neurons, "
            f"got {maximum_added_neurons}."
        )
    layer.create_layer_extensions(
        extension_size=maximum_added_neurons,
        output_extension_init=cfg.growing.output_extension_init,
        input_extension_init=cfg.growing.input_extension_init,
        neuron_pairing=cfg.growing.get("neuron_pairing", None),
        rescaling=cfg.growing.get("rescaling", None),
        noise_ratio=cfg.growing.get("noise_ratio", 0.001),
    )
    return maximum_added_neurons


def select_and_normalize_extension(
    cfg: DictConfig, layer: GrowableLayer
) -> tuple[int, float]:
    """Sub-select, rescale and normalize a FoGro layer's optimal extension.

    Returns ``(added_neurons, top_eigenvalue)``.
    """
    layer.sub_select_optimal_added_parameters(
        threshold=cfg.growing.compute_optimal_updates_kwargs.statistical_threshold,
        zeros_if_not_enough=cfg.growing.get("zeros_if_not_enough", False),
        zeros_fan_in=cfg.growing.get("zeros_fan_in", True),
        zeros_fan_out=cfg.growing.get("zeros_fan_out", False),
    )

    # Apply variance-transfer rescaling / neuron pairing (after sub-selection).
    rescaling = cfg.growing.get("rescaling", None)
    neuron_pairing = cfg.growing.get("neuron_pairing", None)
    if rescaling is not None:
        layer.apply_rescaling(rescaling=rescaling, neuron_pairing=neuron_pairing)
    if neuron_pairing is not None:
        raise NotImplementedError

    if cfg.growing.normalization.get("normalize_updates", True):
        layer.normalize_optimal_updates(
            normalization_type=cfg.growing.normalization.get(
                "normalization_type", "weird_normalization"
            ),
            gradmax_scale=cfg.growing.normalization.get("gradmax_scale", 1.0),
        )

    if layer.eigenvalues_extension is not None:
        return layer.eigenvalues_extension.size(0), layer.eigenvalues_extension[0].item()
    return 0, 0.0


# ---------------------------------------------------------------------------
# Phase 2c - scaling / line search
# ---------------------------------------------------------------------------
def resolve_scaling_config(
    cfg: DictConfig, optimizer: torch.optim.Optimizer
) -> ScalingConfig:
    """Parse and validate the FoGro scaling configuration.

    ``fixed_delta_gamma`` is overloaded:
      * false / null -> delta participates in the line search;
      * true         -> use the optimizer's current learning rate;
      * numeric       -> use that value verbatim (legacy fixed step).

    ``extension_scaling`` is either one of the four named string modes or a
    ``(output_extension_scale, input_extension_scale)`` tuple. A tuple disables
    the line search and applies both scalings verbatim (e.g. GradMax, which has
    nothing to line-search). Named string modes are restricted to the four
    ``(has_fixed_delta, extension_scaling)`` combinations of the user table.
    """
    optimizer_lr = float(optimizer.param_groups[0]["lr"])

    fixed_delta_gamma_cfg = cfg.growing.get("fixed_delta_gamma", False)
    if fixed_delta_gamma_cfg is True:
        delta_gamma: float | None = optimizer_lr
    elif fixed_delta_gamma_cfg in (False, None):
        delta_gamma = None
    else:
        delta_gamma = float(fixed_delta_gamma_cfg)

    extension_scaling_cfg = cfg.growing.get("extension_scaling", "line_search_both")

    # A (output_extension_scale, input_extension_scale) tuple/list requests fixed
    # scalings with no line search; it is valid for any fixed_delta_gamma.
    if isinstance(extension_scaling_cfg, (tuple, list, ListConfig)):
        values = [float(v) for v in extension_scaling_cfg]
        if len(values) != 2:
            raise ValueError(
                "extension_scaling as a tuple must have exactly 2 elements "
                "(output_extension_scale, input_extension_scale), got "
                f"{list(extension_scaling_cfg)!r}."
            )
        return ScalingConfig(
            delta_gamma=delta_gamma,
            extension_scaling_mode=(values[0], values[1]),
            optimizer_lr=optimizer_lr,
        )

    supported = {
        (True, "lr_input_only"),  # mode (A)
        (True, "line_search_input_only"),  # mode (B)
        (True, "line_search_both"),  # mode (C)
        (False, "line_search_both"),  # mode (D)
    }
    if (delta_gamma is not None, extension_scaling_cfg) not in supported:
        raise NotImplementedError(
            f"Unsupported scaling combination: "
            f"fixed_delta_gamma={fixed_delta_gamma_cfg!r}, "
            f"extension_scaling={extension_scaling_cfg!r}. "
        )
    # The membership check above guarantees a valid mode (an unsupported value
    # can never appear in `supported`), so the cast is safe.
    return ScalingConfig(
        delta_gamma=delta_gamma,
        extension_scaling_mode=cast("ExtensionScalingMode", extension_scaling_cfg),
        optimizer_lr=optimizer_lr,
    )


def resolve_line_search_batch_limit(
    cfg: DictConfig, growth_batch_limit: int | None
) -> int:
    """Resolve the line-search batch limit, validating it against statistics."""
    assert (growth_batch_limit is None) or (
        cfg.line_search.batch_limit == -1
        or growth_batch_limit >= cfg.line_search.batch_limit
    ), "Line search batch limit must be less than or equal to statistics batch limit"
    if cfg.line_search.batch_limit != -1:
        return cfg.line_search.batch_limit
    return growth_batch_limit if growth_batch_limit is not None else -1


def _target_module(layer: GrowableLayer) -> GrowingModule:
    """The GrowingModule that owns the per-component scaling factors.

    For a GrowingBlock that is its ``second_layer``; otherwise the layer itself.
    """
    target = layer.second_layer if isinstance(layer, GrowingBlock) else layer
    assert isinstance(target, GrowingModule)
    return target


def apply_optimal_scaling(
    cfg: DictConfig,
    model: GrowingContainer,
    scaling: ScalingConfig,
    initial_loss: float | None,
    initial_accuracy: float | None,
    dataloader: torch.utils.data.DataLoader,
    loss_function_train,
    top_1_accuracy,
    line_search_batch_limit: int,
    growth_dataloder_seed: int | None,
    device: torch.device,
) -> ScalingOutcome:
    """FoGro scaling dispatch for ``model.currently_updated_layer``.

    Implements the four named modes (A/B/C/D) plus the fixed-tuple mode: pins the
    components held fixed during the search, then either applies fixed scalings
    verbatim, records a no-search evaluation, or runs the line search via the
    matching setter. Returns the per-component scalings and the final metrics /
    line-search histories.
    """
    layer = model.currently_updated_layer
    assert isinstance(layer, (GrowingModule, GrowingBlock))
    target_module = _target_module(layer)

    delta_gamma = scaling.delta_gamma
    mode = scaling.extension_scaling_mode
    has_extension = layer.eigenvalues_extension is not None
    has_delta = delta_gamma is not None and layer.optimal_delta_layer is not None

    # ---- pre-set the components held fixed during the search ----
    if delta_gamma is not None:
        target_module.optimal_delta_scaling = delta_gamma if has_delta else 0.0

    output_pinned_to_one = mode in ("lr_input_only", "line_search_input_only")
    if output_pinned_to_one and isinstance(target_module.previous_module, GrowingModule):
        target_module.previous_module.output_extension_scaling = 1.0

    outcome = ScalingOutcome()

    def _evaluate_for_metrics() -> tuple[float, float]:
        if hasattr(dataloader, "generator"):
            dataloader.generator.manual_seed(growth_dataloder_seed)
        return evaluate_model(
            model=model,
            dataloader=dataloader,
            loss_function=loss_function_train,
            metrics=top_1_accuracy,
            batch_limit=line_search_batch_limit,
            device=device,
        )

    def _record_no_search_metrics() -> None:
        outcome.final_loss, outcome.final_accuracy = _evaluate_for_metrics()
        outcome.n_line_search_iters = 0

    def _do_line_search(setter, first_order_improvement) -> None:
        (
            _gamma,
            final_loss,
            final_accuracy,
            gamma_history,
            loss_history,
            aux_loss_history,
        ) = line_search(
            model=model,
            dataloader=dataloader,
            dataloader_seed=growth_dataloder_seed,
            loss_function=loss_function_train,
            aux_loss_function=top_1_accuracy,
            batch_limit=line_search_batch_limit,
            initial_loss=initial_loss,
            initial_aux_loss=initial_accuracy,
            first_order_improvement=first_order_improvement,
            alpha=cfg.line_search.alpha,
            beta=cfg.line_search.beta,
            max_iter=cfg.line_search.max_iter,
            epsilon=cfg.line_search.epsilon,
            device=device,
            max_gamma=cfg.line_search.get("max_gamma", None),
            extended_search=cfg.line_search.extended_search,
            verbose=True,
            setter=setter,
        )
        outcome.gamma_history = gamma_history
        outcome.loss_history = loss_history
        outcome.aux_loss_history = aux_loss_history
        outcome.n_line_search_iters = len(gamma_history) - 1
        outcome.final_loss = final_loss
        outcome.final_accuracy = final_accuracy

    def _extension_only_first_order_improvement() -> torch.Tensor:
        # When only the extensions vary, the first-order loss decrease is driven
        # by the extension term alone.
        return layer.activation_gradient * (layer.eigenvalues_extension**2).sum()

    # ---- variable components --------------------------------------------
    if isinstance(mode, tuple):
        # Fixed mode: apply both extension scalings verbatim, no line search.
        # mode = (output_extension_scale, input_extension_scale).
        output_scale, input_scale = mode
        if delta_gamma is None:
            # No fixed delta requested: make sure the delta is off (set_scaling_factor
            # left it at 1.0 before this dispatch).
            target_module.optimal_delta_scaling = 0.0
        target_module.input_extension_scaling = input_scale if has_extension else 0.0
        if isinstance(target_module.previous_module, GrowingModule):
            target_module.previous_module.output_extension_scaling = (
                output_scale if has_extension else 0.0
            )
        _record_no_search_metrics()

    elif mode == "lr_input_only":
        # Mode (A): no line search; input extension scaled by the learning rate.
        target_module.input_extension_scaling = (
            scaling.optimizer_lr if has_extension else 0.0
        )
        _record_no_search_metrics()

    elif mode == "line_search_input_only":
        if delta_gamma is None:
            raise NotImplementedError(
                "line_search_input_only mode requires fixed_delta_gamma to be set"
            )
        # Mode (B): line-search the input extension only.
        if has_extension:
            _do_line_search(
                setter=set_input_extension_only,
                first_order_improvement=_extension_only_first_order_improvement(),
            )
        else:
            target_module.input_extension_scaling = 0.0
            _record_no_search_metrics()

    elif mode == "line_search_both":
        if delta_gamma is not None:
            # Mode (C): delta fixed, line-search the extension product.
            if has_extension:
                _do_line_search(
                    setter=set_extensions_only,
                    first_order_improvement=_extension_only_first_order_improvement(),
                )
            else:
                target_module.input_extension_scaling = 0.0
                if isinstance(target_module.previous_module, GrowingModule):
                    target_module.previous_module.output_extension_scaling = 0.0
                _record_no_search_metrics()
        else:
            # Mode (D): joint line search (legacy FoGro).
            if has_extension or layer.optimal_delta_layer is not None:
                _do_line_search(
                    setter=default_setter,
                    first_order_improvement=layer.first_order_improvement,
                )
            else:
                layer.set_scaling_factor(0.0)
                _record_no_search_metrics()

    # ---- per-component scalings (uniform across all four modes) ---------
    outcome.delta_gamma = float(target_module.optimal_delta_scaling.item())
    outcome.extension_gamma_input = float(target_module.input_extension_scaling.item())
    if isinstance(target_module.previous_module, GrowingModule):
        outcome.extension_gamma_output = float(
            target_module.previous_module.output_extension_scaling.item()
        )
    return outcome


# ---------------------------------------------------------------------------
# Phase 2 - per-layer core (shared by single-layer and grow-all)
# ---------------------------------------------------------------------------
def grow_one_layer(
    cfg: DictConfig,
    model: GrowingContainer,
    layer_index: int,
    targets: GrowthTargets,
    scaling: ScalingConfig | None,
    initial_loss: float | None,
    initial_accuracy: float | None,
    dataloader: torch.utils.data.DataLoader,
    loss_function_train,
    top_1_accuracy,
    line_search_batch_limit: int,
    growth_dataloder_seed: int | None,
    device: torch.device,
) -> LayerGrowthResult:
    """Build the extension and choose its scaling for the current layer.

    Assumes ``model.currently_updated_layer_index`` already points at
    ``layer_index`` and the layer's optimal update has been computed. Does not
    apply the change (the orchestrator applies all layers together afterwards).
    """
    layer = model.currently_updated_layer
    assert isinstance(layer, (GrowingModule, GrowingBlock))
    logger.info(f"Layer {layer_index} ({getattr(layer, 'name', 'unnamed')}) growth")

    method = cfg.growing.method
    top_eigenvalue = 0.0

    if method == "random":
        added_neurons = create_random_extensions(
            cfg, layer, targets.maximum_added_neurons
        )
        layer.set_scaling_factor(1.0)
        outcome = ScalingOutcome()
    elif method == "fogro":
        layer.set_scaling_factor(1.0)
        added_neurons, top_eigenvalue = select_and_normalize_extension(cfg, layer)
        assert scaling is not None
        outcome = apply_optimal_scaling(
            cfg=cfg,
            model=model,
            scaling=scaling,
            initial_loss=initial_loss,
            initial_accuracy=initial_accuracy,
            dataloader=dataloader,
            loss_function_train=loss_function_train,
            top_1_accuracy=top_1_accuracy,
            line_search_batch_limit=line_search_batch_limit,
            growth_dataloder_seed=growth_dataloder_seed,
            device=device,
        )
    else:
        raise NotImplementedError(f"Growth method {method} not implemented")

    return LayerGrowthResult(
        layer_index=layer_index,
        layer=layer,
        target_module=_target_module(layer),
        added_neurons=added_neurons,
        top_eigenvalue=top_eigenvalue,
        outcome=outcome,
    )


# ---------------------------------------------------------------------------
# Phase 3 - apply
# ---------------------------------------------------------------------------
def apply_growth_change(cfg: DictConfig, result: LayerGrowthResult) -> bool:
    """Apply the layer's change iff some component carries a non-trivial scaling.

    Returns whether the change was applied. Either way the update is deleted to
    free memory.
    """
    if cfg.growing.method == "fogro":
        applied = (
            abs(result.target_module.optimal_delta_scaling.item()) > 1e-5
            or abs(result.target_module.input_extension_scaling.item()) > 1e-5
        )
    else:
        applied = abs(result.layer.scaling_factor.item()) > 1e-5

    if applied:
        result.layer.apply_change(extension_size=result.added_neurons)
    result.layer.delete_update()
    return applied


# ---------------------------------------------------------------------------
# Phase 4 - logging / post-processing
# ---------------------------------------------------------------------------
def _mlflow_loggable_name(name: str) -> str:
    return name.replace("(", "-").replace(")", "-")


def log_layer_weight_statistics(layer: GrowableLayer, added_neurons: int) -> None:
    """Log std of old vs newly-added weights (single-layer path only)."""
    if added_neurons <= 0:
        return
    if isinstance(layer, RestrictedConv2dGrowingBlock):
        std_in = layer.first_layer.weight.data.std(dim=[1, 2, 3])
        std_out = layer.second_layer.weight.data.std(dim=[0, 2, 3])
    elif isinstance(layer, LinearGrowingModule) and isinstance(
        layer.previous_module, LinearGrowingModule
    ):
        std_in = layer.weight.data.std(dim=1)
        std_out = layer.previous_module.weight.data.std(dim=0)
    else:
        return
    logger.info("After growth, old weights std:")
    logger.info(std_in[:-added_neurons])
    logger.info(std_out[:-added_neurons])
    logger.info("After growth, new weights std:")
    logger.info(std_in[-added_neurons:])
    logger.info(std_out[-added_neurons:])


def record_layer_sizes(layer: GrowableLayer, logs: dict) -> None:
    """Record the (post-growth) layer sizes into ``logs``."""
    name = _mlflow_loggable_name(layer.name)
    if isinstance(layer, LinearGrowingModule):
        logs[f"{name}_in_neurons"] = layer.in_neurons
        logs[f"{name}_out_features"] = layer.out_features
    elif isinstance(layer, Conv2dGrowingModule):
        logs[f"{name}_in_neurons"] = layer.in_neurons
        logs[f"{name}_out_channels"] = layer.out_channels
    elif isinstance(layer, GrowingBlock):
        logs[f"{name}_hidden_neurons"] = layer.hidden_neurons


def maybe_normalize_weights(cfg: DictConfig, model: GrowingContainer, logs: dict) -> None:
    """Optionally normalise the weights of a GrowingMLP after growth."""
    if cfg.growing.get("normalize_weights", False) and isinstance(model, GrowingMLP):
        logs["layers_statistics_pre_normalization"] = model.weights_statistics()
        model.normalise()


def _record_single_layer_logs(
    result: LayerGrowthResult, logs: dict, metric_prefix: str, is_fogro: bool
) -> None:
    """Flat log keys for the single-layer growth path."""
    o = result.outcome
    logs["added_neurons"] = result.added_neurons
    if not is_fogro:
        return
    logs["top_eigenvalue"] = result.top_eigenvalue
    logs["number_of_line_search_iterations"] = o.n_line_search_iters
    if o.gamma_history is not None:
        logs["gamma_history"] = o.gamma_history
        logs["loss_history"] = o.loss_history
        logs["aux_loss_history"] = o.aux_loss_history
    if o.final_loss is not None:
        logs[f"{metric_prefix}_loss"] = o.final_loss
        logs[f"{metric_prefix}_accuracy"] = o.final_accuracy
    logs["delta_gamma"] = o.delta_gamma
    logs["extension_gamma_input"] = o.extension_gamma_input
    logs["extension_gamma_output"] = o.extension_gamma_output
    # Backwards-compat: keep `logs["gamma"]` mapped to the input-extension
    # scaling so existing MLflow dashboards keep working.
    logs["gamma"] = o.extension_gamma_input


def _record_multi_layer_logs(
    result: LayerGrowthResult, logs: dict, is_fogro: bool
) -> None:
    """Per-layer (``layer_{i}_*``) log keys for the grow-all path."""
    i = result.layer_index
    o = result.outcome
    logs[f"layer_{i}_added_neurons"] = result.added_neurons
    if not is_fogro:
        return
    logs[f"layer_{i}_top_eigenvalue"] = result.top_eigenvalue
    logs[f"layer_{i}_number_of_line_search_iterations"] = o.n_line_search_iters
    logs[f"layer_{i}_delta_gamma"] = o.delta_gamma
    logs[f"layer_{i}_extension_gamma_input"] = o.extension_gamma_input
    logs[f"layer_{i}_extension_gamma_output"] = o.extension_gamma_output
    if o.gamma_history is not None:
        logs[f"layer_{i}_gamma_history"] = o.gamma_history
        logs[f"layer_{i}_loss_history"] = o.loss_history
        logs[f"layer_{i}_aux_loss_history"] = o.aux_loss_history
    if o.final_loss is not None:
        logs[f"layer_{i}_final_loss"] = o.final_loss
        logs[f"layer_{i}_final_accuracy"] = o.final_accuracy


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def perform_growth_step(
    cfg: DictConfig,
    model: GrowingContainer,
    step: int,
    growth_schedule_step: ScheduleStep | None,
    dataloader,
    loss_function_growth,
    loss_function_train,
    top_1_accuracy,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    last_updated_layer: int,
    metric_prefix: str = "train",
) -> tuple[dict, int]:
    """
    Perform a growth step.

    If ``growth_schedule_step`` has ``layer_index == -1``, all growable layers
    are grown in one step. In that case logs include ``grow_all_at_once`` and
    per-layer ``layer_i_*`` keys, ``added_neurons`` is the total across layers,
    and the returned layer index is ``-1``. Multi-layer line searches are
    greedy-sequential: layers are processed in order, each search seeing the
    already-chosen scalings of earlier layers. ``cfg.growing.multi_layer_statistics``
    (``"separate"`` default, or ``"joint"``) selects whether statistics are
    gathered one layer at a time (low memory, N dataset passes) or all at once
    (one pass, peak memory proportional to the sum of all layers' statistics).

    Parameters
    ----------
    cfg : DictConfig
        Configuration
    model : GrowingContainer
        Model
    step : int
        Current step
    growth_schedule_step : ScheduleStep or None
        Growth schedule step (4-tuple: step_type, layer_index,
        maximum_added_neurons, batch_limit). If None, falls back to
        config-driven behaviour.
    dataloader : DataLoader
        Data loader for growth statistics and line search
    loss_function_growth : callable
        Loss function for growth
    loss_function_train : callable
        Loss function for training
    top_1_accuracy : callable
        Accuracy function
    optimizer : torch.optim.Optimizer
        Optimizer driving the surrounding training loop. Used by the
        ``scaled_fogro`` family of methods to read the currently-effective
        learning rate.
    device : torch.device
        Device
    last_updated_layer : int
        Last updated layer index
    metric_prefix : str, default="train"
        Prefix for metric names (e.g., 'train' or 'growth_set')

    Returns
    -------
    tuple[dict, int]
        logs dict, and the index of the layer that was grown (``-1`` if all
        layers were grown at once).
    """
    logs: dict[str, float | int | Any] = dict()

    targets: GrowthTargets = resolve_growth_targets(
        cfg, model, growth_schedule_step, last_updated_layer
    )

    schedule_batch_limit_raw = (
        growth_schedule_step[3] if growth_schedule_step is not None else "hyper-parameter"
    )
    growth_batch_limit = resolve_batch_limit(
        raw_value=schedule_batch_limit_raw,
        dataloader_length=len(dataloader),
        config_fallback=cfg.growing.get("batch_limit", -1),
    )
    growth_dataloder_seed = compute_growth_seed(dataloader, step, growth_batch_limit)
    line_search_batch_limit = resolve_line_search_batch_limit(cfg, growth_batch_limit)

    scaling = (
        resolve_scaling_config(cfg, optimizer) if cfg.growing.method == "fogro" else None
    )
    statistics_mode = cfg.growing.get("multi_layer_statistics", "joint")
    if statistics_mode not in get_args(StatisticsMode):
        raise ValueError(
            f"Unsupported multi_layer_statistics={statistics_mode!r}; "
            f"expected one of {get_args(StatisticsMode)}."
        )
    stats = StatisticsStrategy(
        mode=cast("StatisticsMode", statistics_mode),
        batch_limit=growth_batch_limit,
        skip=cfg.growing.skip_compute_statistics,
    )

    logs["maximum_added_neurons"] = targets.maximum_added_neurons
    if growth_schedule_step is not None:
        logs["using_growth_schedule"] = True
        logs["schedule_step"] = step - 1

    update_kwargs = (
        build_compute_optimal_updates_kwargs(
            cfg, targets.maximum_added_neurons, resolve_growing_dtype(cfg)
        )
        if cfg.growing.method == "fogro"
        else None
    )

    common = dict(
        cfg=cfg,
        model=model,
        targets=targets,
        scaling=scaling,
        stats=stats,
        update_kwargs=update_kwargs,
        logs=logs,
        dataloader=dataloader,
        loss_function_growth=loss_function_growth,
        loss_function_train=loss_function_train,
        top_1_accuracy=top_1_accuracy,
        growth_batch_limit=growth_batch_limit,
        line_search_batch_limit=line_search_batch_limit,
        growth_dataloder_seed=growth_dataloder_seed,
        device=device,
        metric_prefix=metric_prefix,
    )

    if targets.grow_all_at_once:
        last_updated_layer = _grow_all_layers(step=step, **common)
    else:
        last_updated_layer = _grow_single_layer_step(**common)

    maybe_normalize_weights(cfg, model, logs)
    return logs, last_updated_layer


def _grow_single_layer_step(
    cfg: DictConfig,
    model: GrowingContainer,
    targets: GrowthTargets,
    scaling: ScalingConfig | None,
    stats: StatisticsStrategy,
    update_kwargs: dict[str, Any] | None,
    logs: dict[str, Any],
    dataloader: torch.utils.data.DataLoader,
    loss_function_growth: Callable,
    loss_function_train: Callable,
    top_1_accuracy: Callable,
    growth_batch_limit: int | None,
    line_search_batch_limit: int,
    growth_dataloder_seed: int | None,
    device: torch.device,
    metric_prefix: str,
) -> int:
    """Grow exactly one layer (the historical single-layer path)."""
    is_fogro = cfg.growing.method == "fogro"
    initial_loss = initial_accuracy = None
    if not stats.skip:
        initial_loss, initial_accuracy = compute_statistics(
            model=model,
            dataloader=dataloader,
            loss_function=loss_function_growth,
            metrics=top_1_accuracy,
            batch_limit=stats.batch_limit,
            dataloader_seed=growth_dataloder_seed,
            device=device,
        )
        logs[f"initial_{metric_prefix}_loss"] = initial_loss
        logs[f"initial_{metric_prefix}_accuracy"] = initial_accuracy

    if is_fogro:
        model.compute_optimal_updates(**update_kwargs)
        model.reset_computation()  # frees the (large) statistics tensors
        logs["updates_information_pre_selection"] = model.update_information()
        logger.info(
            f"Updates information before selection: "
            f"{logs['updates_information_pre_selection']}"
        )

    assert targets.selector is not None
    selected = targets.selector()
    logs["selected_update"] = selected

    result = grow_one_layer(
        cfg,
        model,
        selected,
        targets,
        scaling,
        initial_loss,
        initial_accuracy,
        dataloader,
        loss_function_train,
        top_1_accuracy,
        line_search_batch_limit,
        growth_dataloder_seed,
        device,
    )

    apply_growth_change(cfg, result)
    _record_single_layer_logs(result, logs, metric_prefix, is_fogro)
    log_layer_weight_statistics(result.layer, result.added_neurons)
    record_layer_sizes(result.layer, logs)
    return selected


def _grow_all_layers(
    cfg: DictConfig,
    model: GrowingContainer,
    targets: GrowthTargets,
    scaling: ScalingConfig | None,
    stats: StatisticsStrategy,
    update_kwargs: dict[str, Any] | None,
    logs: dict[str, Any],
    dataloader: torch.utils.data.DataLoader,
    loss_function_growth: Callable,
    loss_function_train: Callable,
    top_1_accuracy: Callable,
    growth_batch_limit: int | None,
    line_search_batch_limit: int,
    growth_dataloder_seed: int | None,
    device: torch.device,
    step: int,
    metric_prefix: str,
) -> int:
    """Grow every growable layer in one step (greedy-sequential line search).

    The statistics strategy only changes *how* the optimal updates are gathered;
    the line searches are greedy-sequential either way (each layer's scaling is
    left active so later layers' searches see it).
    """
    assert isinstance(model, SequentialGrowingModel), (
        "grow_all_at_once is only supported for SequentialGrowingModel"
    )
    is_fogro = cfg.growing.method == "fogro"
    logs["grow_all_at_once"] = True

    joint = stats.mode == "joint" and not stats.skip
    initial_loss = initial_accuracy = None

    if joint:
        # ONE dataset pass: all layers accumulate statistics together (peak
        # memory ∝ sum of all layers), then a single optimal-update pass.
        model.set_growing_layers(scheduling_method="all")
        initial_loss, initial_accuracy = compute_statistics(
            model=model,
            dataloader=dataloader,
            loss_function=loss_function_growth,
            metrics=top_1_accuracy,
            batch_limit=stats.batch_limit,
            dataloader_seed=growth_dataloder_seed,
            device=device,
        )
        logs[f"initial_{metric_prefix}_loss"] = initial_loss
        logs[f"initial_{metric_prefix}_accuracy"] = initial_accuracy
        if is_fogro:
            assert update_kwargs is not None
            # All layers grow at once: resolve and compute each layer's update
            # with its own neuron budget (a single shared budget can't fit every
            # layer, and the unresolved ``-1`` sentinel must not reach the SVD).
            compute_fogro_updates_per_layer(cfg, model, update_kwargs)
            model.reset_computation()  # frees the (large) statistics tensors
            logs["updates_information_pre_selection"] = model.update_information()

    results: list[LayerGrowthResult] = []
    for layer_idx in targets.layers_to_grow:
        if not joint:
            # SEPARATE: one dataset pass per layer; its statistics are freed
            # (by reset_computation) before the next layer, so the peak stays at
            # a single layer's worth.
            model.set_growing_layers(scheduling_method="sequential", index=layer_idx)
            if not stats.skip:
                layer_seed = compute_growth_seed(dataloader, step, growth_batch_limit)
                initial_loss, initial_accuracy = compute_statistics(
                    model=model,
                    dataloader=dataloader,
                    loss_function=loss_function_growth,
                    metrics=top_1_accuracy,
                    batch_limit=stats.batch_limit,
                    dataloader_seed=layer_seed,
                    device=device,
                )
            if is_fogro:
                assert update_kwargs is not None
                # Only this layer is in ``_growing_layers`` here, so the loop
                # resolves and computes its update with its own neuron budget.
                compute_fogro_updates_per_layer(cfg, model, update_kwargs)
                model.reset_computation()  # frees this layer's statistics tensors
            model.currently_updated_layer_index = 0
        else:
            # Point at this layer within the all-layers _growing_layers list.
            model.currently_updated_layer_index = layer_idx

        result = grow_one_layer(
            cfg,
            model,
            layer_idx,
            targets,
            scaling,
            initial_loss,
            initial_accuracy,
            dataloader,
            loss_function_train,
            top_1_accuracy,
            line_search_batch_limit,
            growth_dataloder_seed,
            device,
        )
        # Keep this layer's chosen scaling active so later layers' greedy line
        # searches see it (earlier layers active, later layers still at 0).
        results.append(result)
        _record_multi_layer_logs(result, logs, is_fogro)
        logger.info(
            f"  Layer {layer_idx} "
            f"({getattr(result.layer, 'name', 'unnamed')}): "
            f"added {result.added_neurons} neurons"
        )

    total_added = 0
    for result in results:
        apply_growth_change(cfg, result)
        total_added += result.added_neurons
    model.currently_updated_layer_index = None
    logs["added_neurons"] = total_added

    # One combined evaluation after all layers have been grown.
    final_loss, final_accuracy = evaluate_model(
        model=model,
        dataloader=dataloader,
        loss_function=loss_function_train,
        metrics=top_1_accuracy,
        batch_limit=growth_batch_limit,
        device=device,
    )
    logs[f"{metric_prefix}_loss"] = final_loss
    logs[f"{metric_prefix}_accuracy"] = final_accuracy
    logger.info(
        f"Grow all at once: total {total_added} neurons added "
        f"across {len(targets.layers_to_grow)} layers"
    )
    return -1
