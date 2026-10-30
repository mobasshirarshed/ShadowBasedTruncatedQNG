from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


METHOD_COLORS: Dict[str, str] = {
    "shadow_hybrid": "#1b9e77",
    "hybrid_ridge": "#5e3c99",
    "shadow_k2": "#66a61e",
    "shadow_k3": "#d95f02",
    "exact": "#1f78b4",
    "blockdiag": "#D55E00",
    "blockdiag_tensor": "#D55E00",
    "blockdiag_tensor_axis": "#A50F15",
    "rng": "#a6761d",
    "sgd": "#7570b3",
    "ridge_sgd": "#6a3d9a",
    "adam": "#FF1493",
}


SAVE_DPI = 400
FIGSIZE_LINE = (12.5, 7.5)
FIGSIZE_LINE_WIDE = (13.0, 7.8)
FIGSIZE_BAR = (13.0, 8.0)
FIGSIZE_HEAT = (12.5, 7.0)
FIGSIZE_HEAT_WIDE = (13.5, 7.2)
FIGSIZE_PAIR = (10.0, 8.0)

plt.rcParams.update(
    {
        "font.size": 28,
        "axes.titlesize": 28,
        "axes.labelsize": 32,
        "legend.fontsize": 24,
        "xtick.labelsize": 21,
        "ytick.labelsize": 21,
        "figure.titlesize": 28,
        "lines.linewidth": 2.4,
        "lines.markersize": 7.5,
    }
)


def _method_color(method: str) -> str:
    if method in METHOD_COLORS:
        return METHOD_COLORS[method]
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4"])
    idx = abs(hash(method)) % max(1, len(cycle))
    return cycle[idx]


def _sanitize_token(value: Any) -> str:
    text = str(value).strip().lower()
    if text == "":
        return "na"
    out: List[str] = []
    for ch in text:
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        elif ch in (".", ","):
            out.append("p")
        else:
            out.append("-")
    token = "".join(out)
    while "--" in token:
        token = token.replace("--", "-")
    return token.strip("-") or "na"


def build_run_filename(
    run_info: Dict[str, Any],
    prefix: str = "vqe_qng_modular",
) -> str:
    rot = run_info.get("rotation_pattern", None)
    if isinstance(rot, (tuple, list)):
        rot_token = "".join(str(x).lower() for x in rot)
    else:
        rot_token = _sanitize_token(rot)

    metrics = run_info.get("metrics", None)
    if isinstance(metrics, (tuple, list)):
        metrics_token = "-".join(_sanitize_token(m) for m in metrics)
    else:
        metrics_token = _sanitize_token(metrics)

    parts = [
        _sanitize_token(prefix),
        f"n{_sanitize_token(run_info.get('n_wires', 'na'))}",
        f"d{_sanitize_token(run_info.get('depth', 'na'))}",
        f"steps{_sanitize_token(run_info.get('steps', 'na'))}",
        f"shots{_sanitize_token(run_info.get('shadow_shots', 'na'))}",
        f"step{_sanitize_token(run_info.get('step_scale', 'na'))}",
        f"ridge{_sanitize_token(run_info.get('qng_ridge', 'na'))}",
        f"k{_sanitize_token(run_info.get('k_local', 'none'))}",
        f"ks{_sanitize_token(run_info.get('k_local_sym', 'auto'))}",
        f"ent{_sanitize_token(run_info.get('entangler', 'na'))}",
        f"rot{rot_token}",
        f"seed{_sanitize_token(run_info.get('seed', 'na'))}",
        f"metrics{metrics_token}",
    ]
    return "_".join(parts) + ".pdf"


def _resolve_methods(
    available: Sequence[str],
    methods: Optional[Sequence[str]] = None,
) -> List[str]:
    if methods is None:
        return list(available)
    wanted = {str(m) for m in methods}
    selected = [m for m in available if m in wanted]
    return selected


def _method_label(method: str, method_labels: Optional[Dict[str, str]] = None) -> str:
    if method_labels is None:
        return method
    return str(method_labels.get(method, method))


def _apply_plot_legend(
    legend_mode: str = "inside",
    legend_ncol: Optional[int] = None,
) -> None:
    mode = str(legend_mode).lower().strip()
    handles, labels = plt.gca().get_legend_handles_labels()
    if len(handles) == 0 or mode == "none":
        plt.tight_layout()
        return

    ncol = legend_ncol if legend_ncol is not None else min(3, max(1, len(labels)))
    if mode == "inside":
        plt.legend()
        plt.tight_layout()
        return
    if mode == "below":
        plt.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncol=ncol,
            frameon=False,
        )
        plt.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
        return
    if mode == "outside_right":
        plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, ncol=1)
        plt.tight_layout(rect=[0.0, 0.0, 0.78, 1.0])
        return

    raise ValueError("legend_mode must be one of: 'inside', 'below', 'outside_right', 'none'.")


def plot_method_legend(
    methods: Sequence[str],
    method_labels: Optional[Dict[str, str]] = None,
    title: Optional[str] = None,
    style: str = "line",
    ncol: Optional[int] = None,
    line_width: float = 4.0,
    patch_edge_width: float = 1.8,
    patch_alpha: float = 1.0,
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "methods_legend",
    show: bool = True,
):
    methods_use = [str(m) for m in methods]
    if len(methods_use) == 0:
        print("[plot] skipped method legend: methods list is empty.")
        return

    ncol_use = ncol if ncol is not None else min(4, len(methods_use))
    rows = int(np.ceil(len(methods_use) / max(1, ncol_use)))
    fig_w = max(8.0, 2.6 * ncol_use)
    fig_h = 0.95 + 0.58 * rows
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    handles: List[Any] = []
    for m in methods_use:
        label = _method_label(m, method_labels)
        color = _method_color(m)
        if style == "patch":
            handles.append(
                Patch(
                    facecolor=color,
                    edgecolor=color,
                    linewidth=patch_edge_width,
                    alpha=patch_alpha,
                    label=label,
                )
            )
        else:
            handles.append(Line2D([0], [0], color=color, lw=line_width, label=label))

    legend = ax.legend(
        handles=handles,
        loc="center",
        ncol=ncol_use,
        frameon=False,
        handlelength=2.8,
        columnspacing=1.2,
    )
    if title:
        legend.set_title(title)
    fig.tight_layout()

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", methods_use)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        Path(save_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.05)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()


def plot_energy_curves(
    curves: Dict[str, List[float]],
    title: str = "VQE QNG Convergence",
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "vqe_qng_modular",
    show: bool = True,
    methods: Optional[Sequence[str]] = None,
    method_labels: Optional[Dict[str, str]] = None,
    legend_mode: str = "inside",
    legend_ncol: Optional[int] = None,
):
    selected_methods = _resolve_methods(list(curves.keys()), methods)
    if len(selected_methods) == 0:
        print("[plot] skipped energy curves: no selected methods.")
        return

    plt.figure(figsize=FIGSIZE_LINE)
    for key in selected_methods:
        plt.plot(curves[key], label=_method_label(key, method_labels), color=_method_color(key))
    plt.xlabel("Iteration")
    plt.ylabel("Energy")
    plt.title(title)
    _apply_plot_legend(legend_mode=legend_mode, legend_ncol=legend_ncol)

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", selected_methods)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        plt.savefig(save_path, dpi=SAVE_DPI)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()


def plot_energy_vs_total_shots(
    curves: Dict[str, List[float]],
    shot_counts: Dict[str, List[int]],
    title: str = "Convergence vs Total Shot Budget",
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "vqe_qng_modular_shots",
    show: bool = True,
    methods: Optional[Sequence[str]] = None,
    method_labels: Optional[Dict[str, str]] = None,
    legend_mode: str = "inside",
    legend_ncol: Optional[int] = None,
):
    selected_methods = _resolve_methods(list(curves.keys()), methods)
    if len(selected_methods) == 0:
        print("[plot] skipped total-shots plot: no selected methods.")
        return

    plt.figure(figsize=FIGSIZE_LINE)
    plotted = 0
    for key in selected_methods:
        if key not in shot_counts:
            continue
        vals = np.asarray(curves[key], dtype=float)
        shots = np.cumsum(np.asarray(shot_counts[key], dtype=np.int64))
        if shots.size == 0 or int(shots[-1]) == 0:
            continue
        n = min(vals.size, shots.size)
        if n == 0:
            continue
        plt.plot(shots[:n], vals[:n], label=_method_label(key, method_labels), color=_method_color(key))
        plotted += 1
    if plotted == 0:
        plt.close()
        print("[plot] skipped total-shots plot: no metric with non-zero shot counts.")
        return

    plt.xlabel("Cumulative Total Shots")
    plt.ylabel("Energy")
    plt.title(title)
    _apply_plot_legend(legend_mode=legend_mode, legend_ncol=legend_ncol)

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", selected_methods)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        plt.savefig(save_path, dpi=SAVE_DPI)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()


def plot_shots_to_target_energy(
    curves: Dict[str, List[float]],
    shot_counts: Dict[str, List[int]],
    target_energy: float,
    lower_is_better: bool = True,
    title: str = "Shots To Reach Target Energy",
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "shots_to_target_energy",
    show: bool = True,
    methods: Optional[Sequence[str]] = None,
    method_labels: Optional[Dict[str, str]] = None,
    show_target_in_title: bool = True,
):
    selected_methods = _resolve_methods(list(curves.keys()), methods)

    method_keys: List[str] = []
    labels: List[str] = []
    values: List[float] = []
    unresolved: List[str] = []

    for key in selected_methods:
        if key not in shot_counts:
            continue
        vals = np.asarray(curves[key], dtype=float)
        shots = np.cumsum(np.asarray(shot_counts[key], dtype=np.int64))
        n = min(vals.size, shots.size)
        if n == 0:
            continue
        ys = vals[:n]
        shots = shots[:n]
        if lower_is_better:
            hit = np.where(ys <= target_energy)[0]
        else:
            hit = np.where(ys >= target_energy)[0]

        method_keys.append(key)
        labels.append(_method_label(key, method_labels))
        if hit.size == 0:
            unresolved.append(key)
            values.append(np.nan)
        else:
            values.append(float(shots[int(hit[0])]))


    finite = np.asarray([v for v in values if np.isfinite(v)], dtype=float)

    unresolved_fill = float(finite.max() * 1.05)
    bar_vals = [unresolved_fill if not np.isfinite(v) else v for v in values]

    plt.figure(figsize=FIGSIZE_BAR)
    bar_colors = [_method_color(k) for k in method_keys]
    bars = plt.bar(labels, bar_vals, color=bar_colors)
    for i, key in enumerate(method_keys):
        if key in unresolved:
            bars[i].set_alpha(0.35)
            plt.text(i, bar_vals[i], "no-hit", ha="center", va="bottom", fontsize=8)

    plt.ylabel("Cumulative Total Shots")
    plt.xlabel("Metric")
    if show_target_in_title:
        plt.title(f"{title} (target={target_energy:.6f})")
    else:
        plt.title(title)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", method_keys)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        plt.savefig(save_path, dpi=SAVE_DPI)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()


def plot_energy_at_fixed_shots(
    curves: Dict[str, List[float]],
    shot_counts: Dict[str, List[int]],
    shot_budgets: Sequence[int],
    title: str = "Energy At Fixed Shot Budgets",
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "energy_at_fixed_shots",
    show: bool = True,
    methods: Optional[Sequence[str]] = None,
    method_labels: Optional[Dict[str, str]] = None,
    legend_mode: str = "inside",
    legend_ncol: Optional[int] = None,
):
    budgets = np.array(sorted({int(x) for x in shot_budgets if int(x) > 0}), dtype=np.int64)

    selected_methods = _resolve_methods(list(curves.keys()), methods)

    plt.figure(figsize=FIGSIZE_LINE_WIDE)
    plotted = 0
    for key in selected_methods:
        if key not in shot_counts:
            continue
        vals = np.asarray(curves[key], dtype=float)
        shots = np.cumsum(np.asarray(shot_counts[key], dtype=np.int64))
        n = min(vals.size, shots.size)
        if n == 0:
            continue
        ys = vals[:n]
        shots = shots[:n]

        yb: List[float] = []
        for b in budgets:
            idx = int(np.searchsorted(shots, b, side="right") - 1)
            if idx < 0:
                yb.append(np.nan)
            else:
                yb.append(float(ys[idx]))
        yb_arr = np.asarray(yb, dtype=float)
        if np.all(~np.isfinite(yb_arr)):
            continue
        plt.plot(
            budgets,
            yb_arr,
            marker="o",
            label=_method_label(key, method_labels),
            color=_method_color(key),
        )
        plotted += 1

    plt.xlabel("Shot Budget")
    plt.ylabel("Energy")
    plt.title(title)
    _apply_plot_legend(legend_mode=legend_mode, legend_ncol=legend_ncol)

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", selected_methods)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        plt.savefig(save_path, dpi=SAVE_DPI)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()


def _shared_methods_from_runs(curves_runs: Sequence[Dict[str, List[float]]]) -> List[str]:
    if len(curves_runs) == 0:
        return []
    shared = set(curves_runs[0].keys())
    for curves in curves_runs[1:]:
        shared &= set(curves.keys())
    return sorted(shared)


def _mean_std_curve_from_runs(
    curves_runs: Sequence[Dict[str, List[float]]],
    method: str,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if len(curves_runs) == 0:
        return None
    arrays: List[np.ndarray] = []
    for curves in curves_runs:
        if method not in curves:
            return None
        arr = np.asarray(curves[method], dtype=float)
        if arr.size == 0:
            return None
        arrays.append(arr)
    n = min(a.size for a in arrays)
    if n == 0:
        return None
    stack = np.vstack([a[:n] for a in arrays])
    return np.nanmean(stack, axis=0), np.nanstd(stack, axis=0)


def _as_cumulative_shots(shot_counts: Sequence[int]) -> np.ndarray:
    return np.cumsum(np.asarray(shot_counts, dtype=np.int64))


def _normalize_shot_counts_runs(
    shot_counts_runs: Union[Sequence[Dict[str, List[int]]], Dict[str, List[int]]],
    n_runs: int,
) -> List[Dict[str, List[int]]]:
    if isinstance(shot_counts_runs, dict):
        return [shot_counts_runs] * n_runs
    runs = list(shot_counts_runs)
    if len(runs) == n_runs:
        return runs
    if len(runs) == 1 and isinstance(runs[0], dict):
        return [runs[0]] * n_runs
    raise ValueError(
        "shot_counts_runs must be either a single dict or a sequence of dicts matching curves_runs length."
    )


def _normalize_curves_runs(
    curves_runs: Union[Sequence[Dict[str, List[float]]], Dict[str, List[float]]],
) -> List[Dict[str, List[float]]]:
    if isinstance(curves_runs, dict):
        return [curves_runs]
    return list(curves_runs)


def _sample_budget_curve(shots: np.ndarray, ys: np.ndarray, budgets: np.ndarray) -> np.ndarray:
    out = np.full(budgets.shape[0], np.nan, dtype=float)
    if shots.size == 0 or ys.size == 0:
        return out
    idx = np.searchsorted(shots, budgets, side="right") - 1
    valid = (idx >= 0) & (budgets <= shots[-1])
    out[valid] = ys[idx[valid]]
    return out


def plot_energy_curves_seed_stats(
    curves_runs: Union[Sequence[Dict[str, List[float]]], Dict[str, List[float]]],
    title: str = "VQE Convergence (Mean ± SD across seeds)",
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "vqe_qng_modular_mean_sd",
    show: bool = True,
    methods: Optional[Sequence[str]] = None,
    method_labels: Optional[Dict[str, str]] = None,
    legend_mode: str = "inside",
    legend_ncol: Optional[int] = None,
):
    curves_runs_use = _normalize_curves_runs(curves_runs)

    methods_available = _shared_methods_from_runs(curves_runs_use)
    selected_methods = _resolve_methods(methods_available, methods)

    plt.figure(figsize=FIGSIZE_LINE)
    plotted = 0
    for method in selected_methods:
        stats = _mean_std_curve_from_runs(curves_runs_use, method)
        if stats is None:
            continue
        mean, std = stats
        x = np.arange(mean.size)
        c = _method_color(method)
        plt.plot(x, mean, label=_method_label(method, method_labels), color=c)
        plt.fill_between(x, mean - std, mean + std, alpha=0.2, color=c)
        plotted += 1


    plt.xlabel("Iteration")
    plt.ylabel("Energy")
    plt.title(title)
    _apply_plot_legend(legend_mode=legend_mode, legend_ncol=legend_ncol)

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", selected_methods)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        plt.savefig(save_path, dpi=SAVE_DPI)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()


def plot_energy_vs_total_shots_seed_stats(
    curves_runs: Union[Sequence[Dict[str, List[float]]], Dict[str, List[float]]],
    shot_counts_runs: Union[Sequence[Dict[str, List[int]]], Dict[str, List[int]]],
    grid_points: int = 200,
    title: str = "Convergence vs Total Shots (Mean ± SD across seeds)",
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "vqe_qng_convergence_cumulative",
    show: bool = True,
    methods: Optional[Sequence[str]] = None,
    method_labels: Optional[Dict[str, str]] = None,
    legend_mode: str = "inside",
    legend_ncol: Optional[int] = None,
):
    curves_runs_use = _normalize_curves_runs(curves_runs)
    try:
        shot_counts_runs_use = _normalize_shot_counts_runs(shot_counts_runs, len(curves_runs_use))
    except ValueError as exc:
        print(f"[plot] skipped seed-stats shots plot: {exc}")
        return

    methods_available = _shared_methods_from_runs(curves_runs_use)
    selected_methods = _resolve_methods(methods_available, methods)


    plt.figure(figsize=FIGSIZE_LINE)
    plotted = 0
    for method in selected_methods:
        per_seed_shots: List[np.ndarray] = []
        per_seed_energy: List[np.ndarray] = []
        valid = True
        for curves, shot_counts in zip(curves_runs_use, shot_counts_runs_use):
            if method not in curves or method not in shot_counts:
                valid = False
                break
            ys = np.asarray(curves[method], dtype=float)
            shots = _as_cumulative_shots(shot_counts[method])
            if ys.size == 0 or shots.size == 0 or int(shots[-1]) <= 0:
                valid = False
                break
            n = min(ys.size, shots.size)
            per_seed_energy.append(ys[:n])
            per_seed_shots.append(shots[:n])
        if not valid:
            continue

        max_common = min(int(s[-1]) for s in per_seed_shots)
        if max_common <= 0:
            continue

        grid = np.linspace(1, max_common, num=max(10, int(grid_points)))
        samples = []
        for shots, ys in zip(per_seed_shots, per_seed_energy):
            y_grid = _sample_budget_curve(shots=shots, ys=ys, budgets=grid)
            samples.append(y_grid)
        stack = np.vstack(samples)
        valid_cols = np.any(np.isfinite(stack), axis=0)
        if not np.any(valid_cols):
            continue

        stack = stack[:, valid_cols]
        grid = grid[valid_cols]
        mean = np.nanmean(stack, axis=0)
        std = np.nanstd(stack, axis=0)
        c = _method_color(method)
        plt.plot(grid, mean, label=_method_label(method, method_labels), color=c)
        plt.fill_between(grid, mean - std, mean + std, alpha=0.2, color=c)
        plotted += 1


    plt.xlabel("Cumulative Total Shots")
    plt.ylabel("Energy")
    plt.title(title)
    _apply_plot_legend(legend_mode=legend_mode, legend_ncol=legend_ncol)

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", selected_methods)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        plt.savefig(save_path, dpi=SAVE_DPI)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()


def plot_energy_at_fixed_shots_seed_stats(
    curves_runs: Union[Sequence[Dict[str, List[float]]], Dict[str, List[float]]],
    shot_counts_runs: Union[Sequence[Dict[str, List[int]]], Dict[str, List[int]]],
    shot_budgets: Sequence[int],
    title: str = "Energy At Fixed Shot Budgets (Mean ± SD across seeds)",
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "energy_at_fixed_shots_mean_sd",
    show: bool = True,
    methods: Optional[Sequence[str]] = None,
    method_labels: Optional[Dict[str, str]] = None,
    legend_mode: str = "inside",
    legend_ncol: Optional[int] = None,
):
    budgets = np.array(sorted({int(x) for x in shot_budgets if int(x) > 0}), dtype=np.int64)

    curves_runs_use = _normalize_curves_runs(curves_runs)

    try:
        shot_counts_runs_use = _normalize_shot_counts_runs(shot_counts_runs, len(curves_runs_use))
    except ValueError as exc:
        print(f"[plot] skipped seed-stats fixed-shots plot: {exc}")
        return

    methods_available = _shared_methods_from_runs(curves_runs_use)
    selected_methods = _resolve_methods(methods_available, methods)

    plt.figure(figsize=FIGSIZE_LINE_WIDE)
    plotted = 0
    for method in selected_methods:
        samples = []
        valid = True
        for curves, shot_counts in zip(curves_runs_use, shot_counts_runs_use):
            if method not in curves or method not in shot_counts:
                valid = False
                break
            ys = np.asarray(curves[method], dtype=float)
            shots = _as_cumulative_shots(shot_counts[method])
            n = min(ys.size, shots.size)
            if n == 0:
                valid = False
                break
            yb = _sample_budget_curve(shots=shots[:n], ys=ys[:n], budgets=budgets)
            samples.append(yb)
        if not valid or len(samples) == 0:
            continue

        stack = np.vstack(samples)
        valid_cols = np.any(np.isfinite(stack), axis=0)
        if not np.any(valid_cols):
            continue

        stack = stack[:, valid_cols]
        budgets_eff = budgets[valid_cols]
        mean = np.nanmean(stack, axis=0)
        std = np.nanstd(stack, axis=0)
        if np.all(~np.isfinite(mean)):
            continue

        c = _method_color(method)
        plt.plot(
            budgets_eff,
            mean,
            marker="o",
            label=_method_label(method, method_labels),
            color=c,
        )
        plt.fill_between(budgets_eff, mean - std, mean + std, alpha=0.2, color=c)
        plotted += 1

    plt.xlabel("Shot Budget")
    plt.ylabel("Energy")
    plt.title(title)
    _apply_plot_legend(legend_mode=legend_mode, legend_ncol=legend_ncol)

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", selected_methods)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        plt.savefig(save_path, dpi=SAVE_DPI)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()

def summarize_seed_shots_to_target(
    curves_runs: Union[Sequence[Dict[str, List[float]]], Dict[str, List[float]]],
    shot_counts_runs: Union[Sequence[Dict[str, List[int]]], Dict[str, List[int]]],
    target_energy: float,
    lower_is_better: bool = True,
    methods: Optional[Sequence[str]] = None,
    unresolved_policy: str = "omit",
    unresolved_shots_value: Optional[float] = None,
) -> Dict[str, Dict[str, float]]:
    curves_runs_use = _normalize_curves_runs(curves_runs)
    if len(curves_runs_use) == 0:
        return {}

    try:
        shot_counts_runs_use = _normalize_shot_counts_runs(shot_counts_runs, len(curves_runs_use))
    except ValueError:
        return {}

    methods_available = _shared_methods_from_runs(curves_runs_use)
    selected_methods = _resolve_methods(methods_available, methods)
    policy = str(unresolved_policy).lower().strip()
    if policy not in ("omit", "seed_max", "fixed"):
        raise ValueError("unresolved_policy must be one of: 'omit', 'seed_max', 'fixed'.")
    fixed_value: Optional[float] = None
    if policy == "fixed":
        if unresolved_shots_value is None:
            raise ValueError("unresolved_shots_value must be provided when unresolved_policy='fixed'.")
        fixed_value = float(unresolved_shots_value)
        if (not np.isfinite(fixed_value)) or (fixed_value <= 0.0):
            raise ValueError("unresolved_shots_value must be a finite positive number.")

    out: Dict[str, Dict[str, float]] = {}
    for method in selected_methods:
        shots_hit: List[float] = []
        shots_for_stats: List[float] = []
        success = 0
        total = 0
        censored = 0

        for curves, shot_counts in zip(curves_runs_use, shot_counts_runs_use):
            if method not in curves or method not in shot_counts:
                continue
            ys = np.asarray(curves[method], dtype=float)
            shots = _as_cumulative_shots(shot_counts[method])
            n = min(ys.size, shots.size)
            if n == 0:
                continue
            total += 1
            ys = ys[:n]
            shots = shots[:n]
            if lower_is_better:
                hit = np.where(ys <= target_energy)[0]
            else:
                hit = np.where(ys >= target_energy)[0]
            if hit.size > 0:
                success += 1
                hit_shots = float(shots[int(hit[0])])
                shots_hit.append(hit_shots)
                shots_for_stats.append(hit_shots)
            else:
                censored += 1
                if policy == "seed_max":
                    shots_for_stats.append(float(shots[-1]))
                elif policy == "fixed":
                    assert fixed_value is not None
                    shots_for_stats.append(float(fixed_value))

        if total == 0:
            continue

        if len(shots_for_stats) > 0:
            stat_mean = float(np.mean(shots_for_stats))
            stat_std = float(np.std(shots_for_stats))
        else:
            stat_mean = float("nan")
            stat_std = float("nan")

        if len(shots_hit) > 0:
            hit_only_mean = float(np.mean(shots_hit))
            hit_only_std = float(np.std(shots_hit))
        else:
            hit_only_mean = float("nan")
            hit_only_std = float("nan")

        out[method] = {
            "n_seeds": int(total),
            "n_hits": int(success),
            "n_censored": int(censored),
            "success_rate": float(success / total),
            "unresolved_policy": policy,
            "shots_to_target_mean": stat_mean,
            "shots_to_target_std": stat_std,
            "shots_to_target_mean_hit_only": hit_only_mean,
            "shots_to_target_std_hit_only": hit_only_std,
        }
    return out



def plot_shots_to_target_seed_stats(
    curves_runs: Union[Sequence[Dict[str, List[float]]], Dict[str, List[float]]],
    shot_counts_runs: Union[Sequence[Dict[str, List[int]]], Dict[str, List[int]]],
    target_energy: float,
    lower_is_better: bool = True,
    methods: Optional[Sequence[str]] = None,
    title: str = "Shots To Reach Target (Mean ± SD across seeds)",
    save_path: Optional[str] = None,
    save_pdf: bool = False,
    save_subdir: Optional[str] = None,
    run_info: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "shots_to_target_mean_sd",
    show: bool = True,
    method_labels: Optional[Dict[str, str]] = None,
    success_label_style: str = "xtick",
    method_name_style: str = "ticks",
    x_tick_rotation: float = 25.0,
    x_tick_fontsize: int = 12,
    success_count_fontsize: int = 24,
    no_hit_fontsize: int = 14,
    hide_x_tick_labels: bool = False,
    method_legend_loc: str = "best",
    method_legend_outside: bool = False,
    legend_mode: str = "inside",
    legend_ncol: Optional[int] = None,
    show_target_in_title: bool = True,
    unresolved_policy: str = "omit",
    unresolved_shots_value: Optional[float] = None,
):
    mode = str(legend_mode).lower().strip()
    if mode not in ("inside", "below", "outside_right", "none"):
        raise ValueError("legend_mode must be one of: 'inside', 'below', 'outside_right', 'none'.")
    if mode == "none":
        method_name_style = "ticks"
        method_legend_outside = False
    elif mode == "outside_right":
        method_name_style = "legend"
        method_legend_outside = True
    elif mode == "below":
        method_name_style = "legend"
        method_legend_outside = False
    summary = summarize_seed_shots_to_target(
        curves_runs=curves_runs,
        shot_counts_runs=shot_counts_runs,
        target_energy=target_energy,
        lower_is_better=lower_is_better,
        methods=methods,
        unresolved_policy=unresolved_policy,
        unresolved_shots_value=unresolved_shots_value,
    )


    method_keys = list(summary.keys())
    means = np.array([summary[k]["shots_to_target_mean"] for k in method_keys], dtype=float)
    stds = np.array([summary[k]["shots_to_target_std"] for k in method_keys], dtype=float)
    success = np.array([summary[k]["success_rate"] for k in method_keys], dtype=float)
    n_seeds = np.array([summary[k]["n_seeds"] for k in method_keys], dtype=int)

    finite = np.isfinite(means)

    fill_val = float(np.nanmax(means[finite]) * 1.05)
    bar_vals = means.copy()
    bar_vals[~finite] = fill_val
    yerr = stds.copy()
    yerr[~finite] = 0.0

    labels = [_method_label(k, method_labels) for k in method_keys]
    x = np.arange(len(method_keys), dtype=int)

    plt.figure(figsize=FIGSIZE_BAR)
    bar_colors = [_method_color(k) for k in method_keys]
    bars = plt.bar(x, bar_vals, yerr=yerr, capsize=3, color=bar_colors)

    y_top = float(np.nanmax(bar_vals + yerr)) if np.any(np.isfinite(bar_vals + yerr)) else float(np.nanmax(bar_vals))
    y_pad = 0.065 * y_top if y_top > 0 else 1.0

    for i in range(len(labels)):
        hits = int(round(success[i] * n_seeds[i]))
        sr_txt = f"{hits}/{n_seeds[i]}"
        if hits == 0:
            bars[i].set_alpha(0.35)
            bars[i].set_hatch("//")
            plt.text(
                x[i],
                bar_vals[i] + y_pad,
                "no hit",
                ha="center",
                va="bottom",
                fontsize=no_hit_fontsize,
                color="tab:red",
            )
        plt.text(
            x[i],
            bar_vals[i] + 2.1 * y_pad,
            sr_txt,
            ha="center",
            va="bottom",
            fontsize=success_count_fontsize,
            color="black",
        )

    plt.ylim(0.0, max(1.0, y_top + 4.0 * y_pad))

    if success_label_style == "below_axis":
        success_label_style = "below_line"
    if success_label_style not in ("xtick", "below_line", "none"):
        raise ValueError("success_label_style must be one of: 'xtick', 'below_line', 'none'.")

    if success_label_style == "xtick":
        tick_labels = [f"{lab}\n({int(round(success[i] * n_seeds[i]))}/{n_seeds[i]})" for i, lab in enumerate(labels)]
        if method_name_style not in ("ticks", "legend"):
            raise ValueError("method_name_style must be one of: 'ticks', 'legend'.")
        if method_name_style == "ticks":
            plt.xticks(x, tick_labels, rotation=x_tick_rotation, ha="right", fontsize=x_tick_fontsize)
        else:
            plt.xticks(x, [str(i + 1) for i in range(len(labels))], fontsize=x_tick_fontsize)
            handles = [Patch(facecolor=bar_colors[i], label=f"{i+1}: {labels[i]}") for i in range(len(labels))]
            if mode == "below":
                plt.legend(
                    handles=handles,
                    title="Methods",
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.18),
                    ncol=(legend_ncol if legend_ncol is not None else min(4, len(labels))),
                    frameon=False,
                )
                plt.tight_layout(rect=[0.0, 0.10, 1.0, 1.0])
            elif method_legend_outside:
                plt.legend(handles=handles, title="Methods", loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
                plt.tight_layout(rect=[0.0, 0.0, 0.78, 1.0])
            else:
                plt.legend(handles=handles, title="Methods", loc=method_legend_loc, frameon=True)
        plt.tight_layout()
    else:
        if method_name_style not in ("ticks", "legend"):
            raise ValueError("method_name_style must be one of: 'ticks', 'legend'.")
        if method_name_style == "ticks":
            plt.xticks(x, labels, rotation=x_tick_rotation, ha="right", fontsize=x_tick_fontsize)
        else:
            plt.xticks(x, [str(i + 1) for i in range(len(labels))], fontsize=x_tick_fontsize)
            handles = [Patch(facecolor=bar_colors[i], label=f"{i+1}: {labels[i]}") for i in range(len(labels))]
            if mode == "below":
                plt.legend(
                    handles=handles,
                    title="Methods",
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.18),
                    ncol=(legend_ncol if legend_ncol is not None else min(4, len(labels))),
                    frameon=False,
                )
            elif method_legend_outside:
                plt.legend(handles=handles, title="Methods", loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
            else:
                plt.legend(handles=handles, title="Methods", loc=method_legend_loc, frameon=True)

        if success_label_style == "below_line":
            entries = [f"{labels[i]} {int(round(success[i] * n_seeds[i]))}/{n_seeds[i]}" for i in range(len(labels))]
            success_text = "Success (hits/seeds): " + " | ".join(entries)
            plt.gcf().text(0.5, 0.01, success_text, ha="center", va="bottom", fontsize=11)
            if method_name_style == "legend" and method_legend_outside:
                plt.tight_layout(rect=[0.0, 0.08, 0.78, 1.0])
            else:
                plt.tight_layout(rect=[0.0, 0.08, 1.0, 1.0])
        else:
            if method_name_style == "legend" and method_legend_outside:
                plt.tight_layout(rect=[0.0, 0.0, 0.78, 1.0])
            else:
                plt.tight_layout()

    plt.xlabel("Metric")
    plt.ylabel("Shots To Target", labelpad=14)
    if show_target_in_title:
        plt.title(f"{title} (target={target_energy:.6f})")
    else:
        plt.title(title)
    if hide_x_tick_labels:
        ax = plt.gca()
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)
    if method_name_style == "legend" and method_legend_outside:
        plt.tight_layout(rect=[0.10, 0.02, 0.78, 1.0])
    elif method_name_style == "legend" and mode == "below":
        plt.tight_layout(rect=[0.10, 0.10, 1.0, 1.0])
    else:
        plt.tight_layout(rect=[0.10, 0.02, 1.0, 1.0])

    if save_pdf:
        subdir = "plots" if save_subdir is None else save_subdir
        out_dir = Path(subdir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if run_info is None:
            name = f"{_sanitize_token(filename_prefix)}.pdf"
        else:
            info = dict(run_info)
            info.setdefault("metrics", method_keys)
            name = build_run_filename(info, prefix=filename_prefix)
        save_path = str(out_dir / name)

    if save_path is not None:
        plt.savefig(save_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.08)
        print(f"[plot] saved: {save_path}")
    if show:
        plt.show()





















