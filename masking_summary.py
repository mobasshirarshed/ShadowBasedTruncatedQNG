from statistics import mean
from typing import Dict, Iterable, Tuple

import numpy as np

from qng_modular.qng import _build_A_list, build_shadow_pair_mask_from_truncated_supports


# Change these if you want to inspect a different ansatz/run.
ROTATION_PATTERN = ("Y", "Z")
ENTANGLER = "chain"
SEED = 7
TOL_PROP = 1e-4
PROPAGATION_MODE = "in_propagation"
PROP_K_LOCAL_MODE = "kill"
PROP_N_WORKERS = 1

K_MASKING_CASE = ("12q-d6", 12, 6)
SCALING_MASKING_CASES = (
    ("10q-d4", 10, 4),
    ("12q-d6", 12, 6),
    ("14q-d7", 14, 7),
    ("16q-d8", 16, 8),
)


def support_mask(pauli_keys: Iterable[Tuple[int, int]]) -> int:
    mask = 0
    for x_mask, z_mask in pauli_keys:
        mask |= int(x_mask) | int(z_mask)
    return mask


def make_initial_theta(n_wires: int, depth: int, seed: int = SEED) -> np.ndarray:
    n_params = int(n_wires) * int(depth) * len(ROTATION_PATTERN)
    np.random.seed(int(seed))
    return np.random.uniform(0.0, 2.0 * np.pi, size=n_params).astype(float)


def build_mask_stats(
    label: str,
    n_wires: int,
    depth: int,
    k_local: int,
    seed: int = SEED,
) -> Dict[str, float]:
    theta = make_initial_theta(n_wires=n_wires, depth=depth, seed=seed)

    a_list = _build_A_list(
        theta=theta,
        n_wires=int(n_wires),
        depth=int(depth),
        entangler=ENTANGLER,
        rotation_pattern=ROTATION_PATTERN,
        tol_prop=TOL_PROP,
        k_local=int(k_local),
        prop_max_terms=None,
        prop_skip_disjoint=True,
        prop_k_local_mode=PROP_K_LOCAL_MODE,
        propagation_mode=PROPAGATION_MODE,
        use_single_pauli_cache=True,
        support_window_mode="none",
        lightcone_mode="tight",
        prop_n_workers=PROP_N_WORKERS,
    )

    pair_mask = build_shadow_pair_mask_from_truncated_supports(
        A_list=a_list,
        pair_window=None,
    )

    diag = np.eye(pair_mask.shape[0], dtype=bool)
    offdiag = ~diag
    supports = [support_mask(a.keys()) for a in a_list]
    support_sizes = [int(s.bit_count()) for s in supports]
    term_counts = [int(len(a)) for a in a_list]

    total_pairs = int(pair_mask.size)
    offdiag_pairs = int(np.sum(offdiag))
    kept_total = int(np.sum(pair_mask))
    kept_offdiag = int(np.sum(pair_mask[offdiag]))

    return {
        "label": label,
        "n_wires": int(n_wires),
        "depth": int(depth),
        "k_local": int(k_local),
        "parameters": int(len(a_list)),
        "active": int(sum(count > 0 for count in term_counts)),
        "kept_total": kept_total,
        "total_pairs": total_pairs,
        "rho_total": kept_total / total_pairs,
        "kept_offdiag": kept_offdiag,
        "offdiag_pairs": offdiag_pairs,
        "rho_offdiag": kept_offdiag / offdiag_pairs if offdiag_pairs else 0.0,
        "support_mean": float(mean(support_sizes)),
        "support_max": int(max(support_sizes)),
        "terms_mean": float(mean(term_counts)),
        "terms_max": int(max(term_counts)),
    }


def print_header(title: str) -> None:
    print("")
    print(title)
    print(
        "case       n   d   k       p active   rho_all  rho_off  "
        "supp_avg supp_max term_avg term_max"
    )


def print_stats_row(stats: Dict[str, float]) -> None:
    print(
        f"{stats['label']:<9} "
        f"{int(stats['n_wires']):>2} "
        f"{int(stats['depth']):>3} "
        f"{int(stats['k_local']):>3} "
        f"{int(stats['parameters']):>7} "
        f"{int(stats['active']):>6} "
        f"{stats['rho_total']:>9.5f} "
        f"{stats['rho_offdiag']:>9.5f} "
        f"{stats['support_mean']:>12.3f} "
        f"{int(stats['support_max']):>11} "
        f"{stats['terms_mean']:>10.3f} "
        f"{int(stats['terms_max']):>9}"
    )


def print_k_masking_summary() -> None:
    label, n_wires, depth = K_MASKING_CASE
    print_header("k sweep")
    for k_local in (2, 3, 4):
        stats = build_mask_stats(
            label=label,
            n_wires=n_wires,
            depth=depth,
            k_local=k_local,
        )
        print_stats_row(stats)


def print_scaling_masking_summary() -> None:
    print_header("scaling sweep, k=4")
    for label, n_wires, depth in SCALING_MASKING_CASES:
        stats = build_mask_stats(
            label=label,
            n_wires=n_wires,
            depth=depth,
            k_local=4,
        )
        print_stats_row(stats)


def main() -> None:
    print("masking summary")
    print(f"seed={SEED}, rotations={ROTATION_PATTERN}, entangler={ENTANGLER}")
    print(f"tol={TOL_PROP:g}, propagation={PROPAGATION_MODE}, k-mode={PROP_K_LOCAL_MODE}")
    print_k_masking_summary()
    print_scaling_masking_summary()


if __name__ == "__main__":
    main()
