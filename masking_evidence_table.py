from statistics import mean, pstdev
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

from qng_modular.bitmask import PauliKey, popcount_array
from qng_modular.qng import (
    _build_A_list,
    _build_coeff_matrix,
    _compute_mu_sym_vectorized,
    _sym,
    build_shadow_pair_mask_from_truncated_supports,
    make_energy_qnode,
    make_heisenberg_hamiltonian,
    make_state_qnode,
)


ROTATION_PATTERN = ("Y", "Z")
ENTANGLER = "chain"
LR_SGD = 0.025
TOL_PROP = 1e-4
PROPAGATION_MODE = "in_propagation"
PROP_K_LOCAL_MODE = "kill"
PROP_N_WORKERS = 1

FAST_SCALING_CASES = (
    ("10q-d4", 10, 4),
    ("12q-d6", 12, 6),
)
FULL_SCALING_CASES = (
    ("10q-d4", 10, 4),
    ("12q-d6", 12, 6),
    ("14q-d7", 14, 7),
    ("16q-d8", 16, 8),
)

# Small by default. For the longer table, edit these three lines:
# SEEDS = (5, 7, 9, 11)
# SNAPSHOTS = (1, 50, 100, 150)
# SCALING_CASES = FULL_SCALING_CASES


#SEEDS = (7,)
#SNAPSHOTS = (1,)
K_LIST = (2, 3, 4)
K_EVIDENCE_CASE = ("12q-d6", 12, 6)

SCALING_CASES = FAST_SCALING_CASES


def _remap_mask_to_state_order(mask: int, n_wires: int) -> int:
    out = 0
    for q in range(n_wires):
        if (int(mask) >> q) & 1:
            out |= 1 << (n_wires - 1 - q)
    return out


class ExactStateKeyEstimator:
    def __init__(self, state: np.ndarray, n_wires: int):
        self.state = np.asarray(state, dtype=np.complex128)
        self.n_wires = int(n_wires)
        self.dim = int(self.state.size)
        self.idx_u64 = np.arange(self.dim, dtype=np.uint64)
        self._mean_cache: Dict[Tuple[int, int], float] = {}
        self._remap_cache: Dict[int, int] = {}
        self._phase_cache: Dict[int, complex] = {}

    def _remap(self, mask: int) -> int:
        mask = int(mask)
        if mask not in self._remap_cache:
            self._remap_cache[mask] = _remap_mask_to_state_order(mask, self.n_wires)
        return self._remap_cache[mask]

    def _phase(self, x_and_z: int) -> complex:
        x_and_z = int(x_and_z)
        if x_and_z not in self._phase_cache:
            self._phase_cache[x_and_z] = (1j) ** int(x_and_z.bit_count())
        return self._phase_cache[x_and_z]

    def mean_for_key(self, key: PauliKey) -> float:
        if key in self._mean_cache:
            return self._mean_cache[key]

        x_mask, z_mask = key
        x_m = self._remap(x_mask)
        z_m = self._remap(z_mask)
        perm_u64 = self.idx_u64 ^ np.uint64(x_m)
        perm = perm_u64.astype(np.int64, copy=False)
        parity = popcount_array(perm_u64 & np.uint64(z_m)) & 1
        signs = 1.0 - 2.0 * parity.astype(np.float64)
        phase = self._phase(x_m & z_m)

        acted_state = phase * signs * self.state[perm]
        value = np.vdot(self.state, acted_state)
        out = float(np.real_if_close(value).real)
        self._mean_cache[key] = out
        return out

    def batch_mean_for_keys(self, keys: Iterable[PauliKey]) -> np.ndarray:
        return np.asarray([self.mean_for_key(key) for key in keys], dtype=np.float64)

    def mean_for_paulisum(self, pauli_sum: Dict[PauliKey, float]) -> float:
        total = 0.0
        for key, coeff in pauli_sum.items():
            total += float(coeff) * self.mean_for_key(key)
        return float(total)


def make_initial_theta(n_wires: int, depth: int, seed: int) -> np.ndarray:
    n_params = int(n_wires) * int(depth) * len(ROTATION_PATTERN)
    np.random.seed(int(seed))
    return np.random.uniform(0.0, 2.0 * np.pi, size=n_params).astype(float)


def capture_sgd_snapshots(n_wires: int, depth: int, seed: int) -> Dict[int, np.ndarray]:
    theta = make_initial_theta(n_wires=n_wires, depth=depth, seed=seed)
    max_step = max(int(x) for x in SNAPSHOTS)
    snapshot_set = set(int(x) for x in SNAPSHOTS)

    H = make_heisenberg_hamiltonian(n_wires)
    dev_energy = qml.device("default.qubit", wires=n_wires, shots=None, seed=int(seed))
    qnode_energy = make_energy_qnode(
        dev_energy,
        n_wires=n_wires,
        depth=depth,
        entangler=ENTANGLER,
        rotation_pattern=ROTATION_PATTERN,
        H=H,
    )
    grad_fn = qml.grad(qnode_energy)

    snapshots: Dict[int, np.ndarray] = {}
    for it in range(1, max_step + 1):
        theta_train = pnp.array(theta, requires_grad=True)
        grad = np.asarray(grad_fn(theta_train), dtype=float)
        theta = theta - float(LR_SGD) * grad
        if it in snapshot_set:
            snapshots[it] = theta.copy()
    return snapshots


def compute_exact_truncated_metric(
    theta: np.ndarray,
    qnode_state,
    n_wires: int,
    depth: int,
    k_local: int,
) -> Tuple[np.ndarray, np.ndarray]:
    k_local_sym = int(2 * k_local)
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

    C, key_list, _ = _build_coeff_matrix(a_list)
    if C.size == 0:
        return np.zeros((len(a_list), len(a_list)), dtype=float), pair_mask

    state = np.asarray(qnode_state(theta), dtype=np.complex128)
    estimator = ExactStateKeyEstimator(state=state, n_wires=n_wires)
    means_keys = estimator.batch_mean_for_keys(key_list)
    means_param = C @ means_keys
    mu_prod = np.outer(means_param, means_param)

    mu_sym = _compute_mu_sym_vectorized(
        C=C,
        key_list=key_list,
        pair_mask=np.ones((len(a_list), len(a_list)), dtype=bool),
        est_sym=estimator,
        k_local_sym=k_local_sym,
    )
    F_full = _sym(mu_sym - mu_prod)
    return F_full, pair_mask


def evidence_row(
    label: str,
    n_wires: int,
    depth: int,
    seed: int,
    iteration: int,
    theta: np.ndarray,
    k_local: int,
) -> Dict[str, float]:
    dev_state = qml.device("default.qubit", wires=n_wires, shots=None, seed=int(seed))
    qnode_state = make_state_qnode(
        dev_state,
        n_wires=n_wires,
        depth=depth,
        entangler=ENTANGLER,
        rotation_pattern=ROTATION_PATTERN,
    )

    F_full, mask = compute_exact_truncated_metric(
        theta=theta,
        qnode_state=qnode_state,
        n_wires=n_wires,
        depth=depth,
        k_local=k_local,
    )
    F_masked = F_full * mask
    delta = F_full - F_masked
    op_full = float(np.linalg.norm(F_full, ord=2))
    op_delta = float(np.linalg.norm(delta, ord=2))
    fro_full = float(np.linalg.norm(F_full, ord="fro"))
    fro_masked = float(np.linalg.norm(F_masked, ord="fro"))

    p_dim = int(F_full.shape[0])
    offdiag = ~np.eye(p_dim, dtype=bool)
    return {
        "case": label,
        "n_wires": int(n_wires),
        "depth": int(depth),
        "seed": int(seed),
        "iteration": int(iteration),
        "k_local": int(k_local),
        "op_ratio_delta_over_full": op_delta / op_full if op_full > 0 else 0.0,
        "fro_capture_fraction": (fro_masked * fro_masked) / (fro_full * fro_full)
        if fro_full > 0
        else 1.0,
        "mask_density_total": float(np.mean(mask)),
        "mask_density_offdiag": float(np.mean(mask[offdiag])),
    }


def compute_rows_for_case(
    label: str,
    n_wires: int,
    depth: int,
    k_values: Tuple[int, ...],
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for seed in SEEDS:
        print(f"[{label}] seed={seed}: SGD snapshots", flush=True)
        snapshots = capture_sgd_snapshots(n_wires=n_wires, depth=depth, seed=seed)
        for iteration in sorted(snapshots):
            for k_local in k_values:
                print(
                    f"[{label}] seed={seed} iter={iteration} k={k_local}",
                    flush=True,
                )
                rows.append(
                    evidence_row(
                        label=label,
                        n_wires=n_wires,
                        depth=depth,
                        seed=int(seed),
                        iteration=int(iteration),
                        theta=snapshots[iteration],
                        k_local=int(k_local),
                    )
                )
    return rows


def aggregate(rows: List[Dict[str, float]], group_key: str) -> List[Dict[str, float]]:
    out = []
    groups = sorted({row[group_key] for row in rows})
    for group in groups:
        subset = [row for row in rows if row[group_key] == group]
        out.append(
            {
                group_key: group,
                "n_rows": len(subset),
                "op_ratio_mean": mean(row["op_ratio_delta_over_full"] for row in subset),
                "op_ratio_sd": pstdev(row["op_ratio_delta_over_full"] for row in subset),
                "fro_capture_mean": mean(row["fro_capture_fraction"] for row in subset),
                "fro_capture_sd": pstdev(row["fro_capture_fraction"] for row in subset),
                "rho_all_mean": mean(row["mask_density_total"] for row in subset),
                "rho_off_mean": mean(row["mask_density_offdiag"] for row in subset),
            }
        )
    return out


def print_k_evidence_table() -> None:
    label, n_wires, depth = K_EVIDENCE_CASE
    rows = compute_rows_for_case(label, n_wires, depth, K_LIST)
    print("")
    print("k sweep evidence")
    print("k  rows  op_loss_avg  op_loss_sd  frob_keep_avg  frob_keep_sd  rho_all  rho_off")
    for row in aggregate(rows, "k_local"):
        print(
            f"{int(row['k_local']):<2} "
            f"{int(row['n_rows']):>4} "
            f"{row['op_ratio_mean']:>12.6f} "
            f"{row['op_ratio_sd']:>11.6f} "
            f"{row['fro_capture_mean']:>13.6f} "
            f"{row['fro_capture_sd']:>12.6f} "
            f"{row['rho_all_mean']:>8.5f} "
            f"{row['rho_off_mean']:>8.5f}"
        )


def print_scaling_evidence_table() -> None:
    rows: List[Dict[str, float]] = []
    for label, n_wires, depth in SCALING_CASES:
        rows.extend(compute_rows_for_case(label, n_wires, depth, (4,)))

    print("")
    print("scaling evidence, k=4")
    print("case      rows  op_loss_avg  op_loss_sd  frob_keep_avg  frob_keep_sd  rho_all  rho_off")
    for row in aggregate(rows, "case"):
        print(
            f"{str(row['case']):<9} "
            f"{int(row['n_rows']):>4} "
            f"{row['op_ratio_mean']:>12.6f} "
            f"{row['op_ratio_sd']:>11.6f} "
            f"{row['fro_capture_mean']:>13.6f} "
            f"{row['fro_capture_sd']:>12.6f} "
            f"{row['rho_all_mean']:>8.5f} "
            f"{row['rho_off_mean']:>8.5f}"
        )


def main() -> None:
    print("masking evidence")
    print(f"seeds={SEEDS}, snapshots={SNAPSHOTS}, lr={LR_SGD}")
    print(f"tol={TOL_PROP:g}, propagation={PROPAGATION_MODE}, k-mode={PROP_K_LOCAL_MODE}")
    print_k_evidence_table()
    print_scaling_evidence_table()


if __name__ == "__main__":
    main()
