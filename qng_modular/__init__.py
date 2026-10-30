from .bitmask import PauliKey, PauliSum
from .plotting import (
    plot_energy_at_fixed_shots,
    plot_energy_curves,
    plot_energy_vs_total_shots,
    plot_method_legend,
    plot_shots_to_target_energy,
)
from . import qng as _qng

cumulative_shots_for_metric = getattr(_qng, "cumulative_shots_for_metric", None)
run_vqe_qng_compare = getattr(_qng, "run_vqe_qng_compare", None)
run_vqe_qng_compare_compact = getattr(_qng, "run_vqe_qng_compare_compact", None)
get_compact_run_config = getattr(_qng, "get_compact_run_config", None)
COMPACT_RUN_PRESETS = getattr(_qng, "COMPACT_RUN_PRESETS", None)
set_all_seeds = getattr(_qng, "set_all_seeds", None)
build_shadow_pair_mask = getattr(_qng, "build_shadow_pair_mask", None)
build_shadow_pair_mask_from_truncated_supports = getattr(
    _qng, "build_shadow_pair_mask_from_truncated_supports", None
)

__all__ = [
    "PauliKey",
    "PauliSum",
    "plot_energy_curves",
    "plot_energy_vs_total_shots",
    "plot_shots_to_target_energy",
    "plot_energy_at_fixed_shots",
    "plot_method_legend",
    "plot_metric_layer_grad_heatmap",
    "plot_metric_layer_active_heatmap",
    "plot_metric_layer_grad_active_summary",
    "plot_metric_param_active_heatmap",
    "plot_metric_param_termcount_heatmap",
    "plot_metric_layer_param_survival_map",
    "plot_pair_mask_graph",
]

if cumulative_shots_for_metric is not None:
    __all__.append("cumulative_shots_for_metric")
if run_vqe_qng_compare is not None:
    __all__.append("run_vqe_qng_compare")
if run_vqe_qng_compare_compact is not None:
    __all__.append("run_vqe_qng_compare_compact")
if get_compact_run_config is not None:
    __all__.append("get_compact_run_config")
if COMPACT_RUN_PRESETS is not None:
    __all__.append("COMPACT_RUN_PRESETS")
if set_all_seeds is not None:
    __all__.append("set_all_seeds")
if build_shadow_pair_mask is not None:
    __all__.append("build_shadow_pair_mask")
if build_shadow_pair_mask_from_truncated_supports is not None:
    __all__.append("build_shadow_pair_mask_from_truncated_supports")
