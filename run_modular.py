import json
from datetime import datetime
from pathlib import Path

from qng_modular.plotting import (
    plot_energy_at_fixed_shots,
    plot_energy_curves,
    plot_energy_vs_total_shots,
    plot_shots_to_target_energy,
)
from qng_modular.qng import cumulative_shots_for_metric, run_vqe_qng_compare_compact


def main():
    compact_cfg = dict(
        preset="balanced",
        n_wires=12,
        depth=6,
        # Short sample run for supplementary-code users. Increase to 150 for the full protocol used by the saved 12q Heisenberg artifacts.
        steps=10,
        step_scale=0.02,
        step_scale_blockdiag_tensor=0.03,
        rotation_pattern=("Y", "Z"),
        step_scale_rng=0.015,
        qng_ridge=0.1,
        hamiltonian_grouping="qwc",
        shadow_shots=10000,
        k_local=4,
        k_local_sym=7,
        lr_sgd=0.02,
        lr_adam=0.01,
        lr_shadow_inactive=0.02,
        shadow_propagation_mode="in_propagation",
        shadow_prop_k_local_mode="kill",
        shadow_vectorized=True,
        shadow_use_vector_cache=True,
        shadow_use_vector_cache_sym=False,
        shadow_use_support_pairs=True,
        shadow_tol_prop=.0001,
        #hamiltonian_type="ising",
        shadow_psd_clip=True,
        rng_shots=2048,
        # Exact finite-shot JSON values depend on this metric subset and order.
        metrics=("shadow_hybrid", "sgd", "adam", "blockdiag_tensor", "rng"),
        seed=7,
        return_shots=True,
        return_config=True,
        # dev_name="lightning.qubit",

    )
    out, cfg = run_vqe_qng_compare_compact(**compact_cfg)
    if len(out) == 3:
        curves, shot_counts, diagnostics = out
    else:
        curves, shot_counts = out
        diagnostics = None


    
    print("Final energies:")
    for key, vals in curves.items():
        print(f"{key}: {vals[-1]:.8f}")
    print("Total shots:")
    for key in curves.keys():
        if key not in shot_counts:
            continue
        total = int(cumulative_shots_for_metric(shot_counts[key])[-1]) if shot_counts[key] else 0
        print(f"{key}: {total}")

    run_info = dict(cfg)
    run_info["metrics"] = list(curves.keys())

    run_id = (
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        f"_n{run_info['n_wires']}_d{run_info['depth']}_steps{run_info['steps']}_seed{run_info['seed']}"
    )
    run_info["run_id"] = run_id

    run_root = Path("run_results")
    run_dir = run_root / run_id
    plots_dir = run_dir / "plots"
    run_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    json_path = run_dir / "run_data.json"
    cumulative_shots = {
        key: cumulative_shots_for_metric(shot_counts[key]).tolist() if shot_counts.get(key) else []
        for key in curves.keys()
    }
    payload = {
        "run_info": run_info,
        "curves": curves,
        "shot_counts": shot_counts,
        "cumulative_shots": cumulative_shots,
    }
    if diagnostics is not None:
        payload["diagnostics"] = diagnostics
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"[results] saved: {json_path}")
    print(f"[results] run folder: {run_dir}")

    plot_energy_curves(
        curves,
        title="Modular VQE QNG Convergence_analytic shots",
        save_pdf=True,
        save_subdir=str(plots_dir),
        run_info=run_info,
        filename_prefix="energy_vs_iter",
        show=False,
    )
    plot_energy_vs_total_shots(
        curves,
        shot_counts=shot_counts,
        title="Modular VQE QNG Convergence vs Total Shots",
        save_pdf=True,
        save_subdir=str(plots_dir),
        run_info=run_info,
        filename_prefix="energy_vs_total_shots",
        show=False,
    )
    target_energy = min(vals[-1] for vals in curves.values())
    plot_shots_to_target_energy(
        curves,
        shot_counts=shot_counts,
        target_energy=target_energy,
        title="Shots To Reach Target (target = best final in run)",
        save_pdf=True,
        save_subdir=str(plots_dir),
        run_info=run_info,
        filename_prefix="shots_to_target",
        show=False,
    )
    totals = [
        int(cumulative_shots_for_metric(shot_counts[key])[-1])
        for key in curves.keys()
        if shot_counts.get(key)
    ]
    if totals:
     
        common_total = min(totals)
        shot_budgets = [
            int(common_total * 0.2),
            int(common_total * 0.4),
            int(common_total * 0.6),
            int(common_total * 0.8),
            int(common_total),
        ]
        shot_budgets = sorted({b for b in shot_budgets if b > 0})
        plot_energy_at_fixed_shots(
            curves,
            shot_counts=shot_counts,
            shot_budgets=shot_budgets,
            title="Energy At Fixed Shot Budgets",
            save_pdf=True,
            save_subdir=str(plots_dir),
            run_info=run_info,
            filename_prefix="energy_at_fixed_shots",
            show=False,
        )


if __name__ == "__main__":
    main()
