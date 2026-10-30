import os
import random
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Older NumPy builds used by some environments still expect this alias.
if not hasattr(np, "int"):
    np.int = int  # type: ignore[attr-defined]

# Some SciPy builds do not attach sparse.linalg until it is imported directly.
try:
    import scipy as _sp
    import scipy.sparse.linalg as _sp_sparse_linalg

    if hasattr(_sp, "sparse") and not hasattr(_sp.sparse, "linalg"):
        _sp.sparse.linalg = _sp_sparse_linalg
except Exception:
    pass

import pennylane as qml
from pennylane import numpy as pnp

from .bitmask import (
    PauliKey,
    PauliSum,
    pauli_weight,
    popcount_array,
    symmetrized_product_paulisum,
    truncate_paulisum_k_local,
    truncate_paulisum_support_mask,
)
from .propagation import (
    MaskedSum,
    build_A_list_cached,
    build_A_list_parallel,
    build_hea_gate_list,
    conjugate_maskedsum_by_gate,
    key_mask,
    pl_apply_hea,
    propagate_exact,
)
from .shadows import (
    ShadowBatch,
    ShadowEstimator,
    VectorizedShadowEstimator,
    collect_shadows,
    make_probs_qnode,
    make_probs_qnode_randombasis,
)


def set_all_seeds(seed: int = 0):

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    _pl_seed = getattr(qml, "seed", None)
    if callable(_pl_seed):
        try:
            _pl_seed(seed)
        except Exception:
            pass


def cumulative_shots_for_metric(shot_counts_metric: List[int]) -> np.ndarray:
    return np.cumsum(np.array(shot_counts_metric, dtype=np.int64))


def _tracker_shots(tracker: qml.Tracker, fallback_shots: Optional[int]) -> int:
    shots_total = tracker.totals.get("shots")
    if shots_total is not None:
        return int(shots_total)
    if fallback_shots is None:
        return 0
    execs = int(tracker.totals.get("executions", 0))
    if execs > 0:
        warnings.warn(
            "qml.Tracker did not report 'shots' - estimating shot count as "
            f"executions × fallback_shots ({execs} × {fallback_shots}). "
            "This may undercount for devices that batch shots internally. "
            "Upgrade PennyLane or use a device that reports 'shots' in its tracker.",
            UserWarning,
            stacklevel=3,
        )
    return execs * int(fallback_shots)


def _axiswise_blockdiag_shots(
    blocks: List[List[int]],
    shots_per_axis: Optional[int],
) -> int:
  
    if shots_per_axis is None:
        return 0
    s = int(shots_per_axis)
    if s <= 0:
        return 0
    n_groups = int(len(blocks))
    if n_groups <= 0:
        return 0
    return n_groups * s


def _pair_window_mask(p: int, pair_window: Optional[int]) -> np.ndarray:
  
    if pair_window is None:
        return np.ones((p, p), dtype=bool)
    W = int(pair_window)
    if W < 0:
        raise ValueError("pair_window must be >= 0 or None.")
    idx = np.arange(p, dtype=int)
    return np.abs(idx[:, None] - idx[None, :]) <= W


def _supports_fit_uint64(supports: List[int]) -> bool:

    if len(supports) == 0:
        return True
    max_support = max(int(s) for s in supports)
    return max_support <= int(np.iinfo(np.uint64).max)


def _apply_overlap_filter(pair_mask: np.ndarray, supports: List[int]) -> np.ndarray:

    p = int(pair_mask.shape[0])
    if p == 0:
        return pair_mask

    if _supports_fit_uint64(supports):
        s = np.asarray(supports, dtype=np.uint64)
        overlap = (s[:, None] & s[None, :]) != 0
        out = pair_mask & overlap
        np.fill_diagonal(out, True)
        return out

    out = np.array(pair_mask, copy=True, dtype=bool)
    for j in range(p):
        sj = int(supports[j])
        ks = np.flatnonzero(out[j, j:]) + j
        for k in ks:
            if j == k:
                continue
            if (sj & int(supports[k])) == 0:
                out[j, k] = False
                out[k, j] = False
    np.fill_diagonal(out, True)
    return out


def _single_qubit_axis_wire(axis_key) -> int:
    x, z = axis_key
    mask = x | z
    if mask == 0 or (mask & (mask - 1)) != 0:
        raise ValueError(f"Expected single-qubit axis key, got {axis_key}")
    return mask.bit_length() - 1


def _gate_qubit_masks(gates) -> List[int]:
    masks: List[int] = []
    for g in gates:
        gm = 0
        wires = getattr(g, "qubits", None)
        if wires is None:
            wires = getattr(g, "wires", [])
        for q in list(wires):
            gm |= 1 << int(q)
        masks.append(gm)
    return masks


def _compute_lightcone_masks(
    gates,
    gate_masks: List[int],
    param_pos: List[int],
    gen_axes,
    mode: str = "future_reach",
) -> List[int]:
    mode = mode.lower()
    if mode not in ("future_reach", "tight"):
        raise ValueError("lightcone_mode must be 'future_reach' or 'tight'.")

    if mode == "future_reach":
        future_reach = [0] * len(gate_masks)
        acc = 0
        for i in range(len(gate_masks) - 1, -1, -1):
            future_reach[i] = acc
            acc |= gate_masks[i]
        out: List[int] = []
        for j, pos in enumerate(param_pos):
            q = _single_qubit_axis_wire(gen_axes[j])
            out.append(future_reach[pos] | (1 << q))
        return out

    out = [0] * len(param_pos)
    L = len(gates)
    for j, pos in enumerate(param_pos):
        q = _single_qubit_axis_wire(gen_axes[j])
        cone = 1 << q
        for i in range(pos + 1, L):
            gm = gate_masks[i]
            if gm & cone:
                cone |= gm
        out[j] = cone
    return out


def _resolve_support_window_lightcone_mode(
    support_window_mode: str,
    lightcone_mode: str,
) -> Optional[str]:
    mode = support_window_mode.lower()
    if mode == "none":
        return None
    if mode == "tight_lightcone":
        return "tight"
    if mode == "future_reach_lightcone":
        return "future_reach"
    if mode == "current_lightcone":
        return lightcone_mode


def build_shadow_pair_mask(
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    pair_window: Optional[int] = None,
    use_lightcone_pairs: bool = False,
    lightcone_mode: str = "future_reach",
    gates: Optional[List[Any]] = None,
    param_pos: Optional[List[int]] = None,
    gen_axes: Optional[List[Any]] = None,
) -> np.ndarray:
    if gates is None or param_pos is None or gen_axes is None:
        gates, param_pos, gen_axes = build_hea_gate_list(
            theta,
            n_wires,
            depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
    p = len(param_pos)
    pair_mask = _pair_window_mask(p, pair_window)
    if use_lightcone_pairs:
        gate_masks = _gate_qubit_masks(gates)
        lightcone_masks = _compute_lightcone_masks(
            gates,
            gate_masks,
            param_pos,
            gen_axes,
            mode=lightcone_mode,
        )
        pair_mask = _apply_overlap_filter(pair_mask, lightcone_masks)
    np.fill_diagonal(pair_mask, True)
    return pair_mask


def _support_mask_for_paulisum(S: PauliSum) -> int:
    support = 0
    for key in S.keys():
        support |= key_mask(key)
    return support


def _support_size_for_paulisum(S: PauliSum) -> int:
    return int(_support_mask_for_paulisum(S).bit_count())


def _pauli_weight_from_key(key: Tuple[int, int]) -> int:
    return int(key_mask(key).bit_count())


def _observable_support_mask(op: Any) -> int:
    wires = getattr(op, "wires", None)
    if wires is None:
        return 0
    support = 0
    for q in list(wires):
        support |= 1 << int(q)
    return support


def _hamiltonian_term_support_masks(H: Any) -> List[int]:
    ops = getattr(H, "ops", None)
    coeffs = getattr(H, "coeffs", None)
    if ops is None:
        try:
            coeffs, ops = H.terms()
        except Exception:
            return []
    if ops is None:
        return []
    if coeffs is None or len(coeffs) != len(ops):
        coeffs = [1.0] * len(ops)
    masks: List[int] = []
    for c, op in zip(coeffs, ops):
        try:
            cval = float(c)
        except Exception:
            cval = 1.0
        if abs(cval) <= 0.0:
            continue
        m = _observable_support_mask(op)
        if m != 0:
            masks.append(int(m))
    if not masks:
        return []
    return sorted(set(masks))


def _apply_hamiltonian_objective_pair_filter(
    pair_mask: np.ndarray,
    A_list: List[PauliSum],
    objective_term_masks: Optional[List[int]],
) -> np.ndarray:
    if not objective_term_masks:
        return pair_mask
    p = int(pair_mask.shape[0])
    if pair_mask.shape != (p, p):
        raise ValueError("pair_mask must be square.")
    obj_union = 0
    for m in objective_term_masks:
        obj_union |= int(m)
    if obj_union == 0:
        out = np.zeros_like(pair_mask, dtype=bool)
        np.fill_diagonal(out, True)
        return out
    supports = [_support_mask_for_paulisum(Aj) for Aj in A_list]
    out = np.array(pair_mask, copy=True, dtype=bool)
    for j in range(p):
        ks = np.flatnonzero(out[j, j:]) + j
        sj = supports[j]
        for k in ks:
            if j == k:
                continue
            shared = sj & supports[k]
            if (shared & obj_union) == 0:
                out[j, k] = False
                out[k, j] = False
    np.fill_diagonal(out, True)
    return out


def _resolve_active_criterion(active_criterion: str) -> str:
    crit = str(active_criterion).lower()
    valid = ("nonempty", "term_count", "support_size", "variance")
    if crit not in valid:
        raise ValueError(f"active_criterion must be one of {valid}, got {active_criterion!r}.")
    return crit


def _compute_active_mask_and_signal(
    *,
    criterion: str,
    threshold: float,
    term_count: np.ndarray,
    support_size: np.ndarray,
    X: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, float]:
    thr = float(threshold)
    if not np.isfinite(thr):
        raise ValueError("active_threshold must be finite.")

    if criterion == "nonempty":
        signal = term_count.astype(float)
        thr_use = 0.0
    elif criterion == "term_count":
        signal = term_count.astype(float)
        thr_use = thr
    elif criterion == "support_size":
        signal = support_size.astype(float)
        thr_use = thr
    else:  # variance
        if X is None or X.shape[0] <= 1:
            signal = np.zeros((term_count.shape[0],), dtype=float)
        else:
            signal = np.var(X, axis=0, ddof=1).astype(float)
        thr_use = thr

    active_mask = signal > thr_use
    return active_mask, signal, float(thr_use)


def build_shadow_pair_mask_from_truncated_supports(
    A_list: List[PauliSum],
    pair_window: Optional[int] = None,
) -> np.ndarray:
    p = len(A_list)
    pair_mask = _pair_window_mask(p, pair_window)
    supports = [_support_mask_for_paulisum(Aj) for Aj in A_list]
    return _apply_overlap_filter(pair_mask, supports)


def _build_A_list_from_gate_data(
    gates: List[Any],
    param_pos: List[int],
    gen_axes: List[Any],
    n_wires: int,
    tol_prop: float,
    k_local: Optional[int],
    prop_max_terms: Optional[int],
    prop_skip_disjoint: bool,
    prop_k_local_mode: str,
    propagation_mode: str,
    use_single_pauli_cache: bool,
    support_window_mode: str = "none",
    lightcone_mode: str = "future_reach",
    prop_n_workers: int = 1,
) -> List[PauliSum]:
    if propagation_mode not in ("exact_then_truncate", "in_propagation"):
        raise ValueError("propagation_mode must be 'exact_then_truncate' or 'in_propagation'.")
    support_lightcone_mode = _resolve_support_window_lightcone_mode(
        support_window_mode=support_window_mode,
        lightcone_mode=lightcone_mode,
    )
    support_window_masks: Optional[List[int]] = None
    if support_lightcone_mode is not None:
        gate_masks = _gate_qubit_masks(gates)
        support_window_masks = _compute_lightcone_masks(
            gates,
            gate_masks,
            param_pos,
            gen_axes,
            mode=support_lightcone_mode,
        )

    def apply_support_window(Aj: PauliSum, j_idx: int) -> PauliSum:
        if support_window_masks is None:
            return Aj
        return truncate_paulisum_support_mask(Aj, support_window_masks[j_idx])

    _parallel = prop_n_workers > 1

    if propagation_mode == "exact_then_truncate":
        if _parallel:
            A_list = build_A_list_parallel(
                gates, param_pos, gen_axes, n_wires,
                tol_prop=tol_prop, prop_max_terms=prop_max_terms,
                prop_skip_disjoint=prop_skip_disjoint,
                prop_k_local=None, prop_k_local_mode=prop_k_local_mode,
                n_workers=prop_n_workers,
            )
            return [apply_support_window(truncate_paulisum_k_local(Aj, k_local), j)
                    for j, Aj in enumerate(A_list)]

        if use_single_pauli_cache:
            A_list = build_A_list_cached(
                gates, param_pos, gen_axes, n_wires,
                tol_prop=tol_prop, prop_max_terms=prop_max_terms,
                prop_skip_disjoint=prop_skip_disjoint,
                prop_k_local=None, prop_k_local_mode=prop_k_local_mode,
            )
            out: List[PauliSum] = []
            for j, Aj in enumerate(A_list):
                Aj2 = truncate_paulisum_k_local(Aj, k_local)
                out.append(apply_support_window(Aj2, j))
            return out

        A_list: List[PauliSum] = []
        for j in range(len(param_pos)):
            pos = param_pos[j]
            Pj = gen_axes[j]
            Aj = propagate_exact(Pj, gates_after=gates[pos + 1 :], tol=tol_prop)
            Aj = truncate_paulisum_k_local(Aj, k_local)
            Aj = apply_support_window(Aj, j)
            A_list.append(Aj)
        return A_list

    if _parallel:
        A_list = build_A_list_parallel(
            gates, param_pos, gen_axes, n_wires,
            tol_prop=tol_prop, prop_max_terms=prop_max_terms,
            prop_skip_disjoint=prop_skip_disjoint,
            prop_k_local=k_local, prop_k_local_mode=prop_k_local_mode,
            n_workers=prop_n_workers,
        )
        return [apply_support_window(Aj, j) for j, Aj in enumerate(A_list)]

    if use_single_pauli_cache:
        A_list = build_A_list_cached(
            gates, param_pos, gen_axes, n_wires,
            tol_prop=tol_prop, prop_max_terms=prop_max_terms,
            prop_skip_disjoint=prop_skip_disjoint,
            prop_k_local=k_local, prop_k_local_mode=prop_k_local_mode,
        )
        return [apply_support_window(Aj, j) for j, Aj in enumerate(A_list)]

    A_list: List[PauliSum] = []
    for j, (pos, Pj) in enumerate(zip(param_pos, gen_axes)):
        MS = MaskedSum({Pj: 1.0}, key_mask(Pj))
        for g in gates[pos + 1 :]:
            MS = conjugate_maskedsum_by_gate(
                MS, g, tol=tol_prop, skip_disjoint=prop_skip_disjoint,
                max_terms=prop_max_terms, k_local=k_local, k_local_mode=prop_k_local_mode,
            )
        Aj = dict(MS.S)
        Aj = apply_support_window(Aj, j)
        A_list.append(Aj)
    return A_list


def _build_A_list(
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str,
    rotation_pattern: Tuple[str, ...],
    tol_prop: float,
    k_local: Optional[int],
    prop_max_terms: Optional[int],
    prop_skip_disjoint: bool,
    prop_k_local_mode: str,
    propagation_mode: str,
    use_single_pauli_cache: bool,
    support_window_mode: str = "none",
    lightcone_mode: str = "future_reach",
    prop_n_workers: int = 1,
) -> List[PauliSum]:
    gates, param_pos, gen_axes = build_hea_gate_list(
        theta,
        n_wires,
        depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
    )
    return _build_A_list_from_gate_data(
        gates=gates,
        param_pos=param_pos,
        gen_axes=gen_axes,
        n_wires=n_wires,
        tol_prop=tol_prop,
        k_local=k_local,
        prop_max_terms=prop_max_terms,
        prop_skip_disjoint=prop_skip_disjoint,
        prop_k_local_mode=prop_k_local_mode,
        propagation_mode=propagation_mode,
        use_single_pauli_cache=use_single_pauli_cache,
        support_window_mode=support_window_mode,
        lightcone_mode=lightcone_mode,
        prop_n_workers=prop_n_workers,
    )


def _build_coeff_matrix(
    A_list: List[PauliSum],
) -> Tuple[np.ndarray, List[PauliKey], Dict[PauliKey, int]]:

    key_to_idx: Dict[PauliKey, int] = {}
    for Aj in A_list:
        for k in Aj:
            if k not in key_to_idx:
                key_to_idx[k] = len(key_to_idx)
    key_list: List[PauliKey] = list(key_to_idx.keys())
    n_keys = len(key_list)
    p = len(A_list)
    C = np.zeros((p, n_keys), dtype=np.float64)
    for j, Aj in enumerate(A_list):
        for key, coeff in Aj.items():
            C[j, key_to_idx[key]] = float(coeff)
    return C, key_list, key_to_idx


def _compute_mu_sym_vectorized(
    C: np.ndarray,
    key_list: List[PauliKey],
    pair_mask: np.ndarray,
    est_sym,
    k_local_sym: Optional[int],
    max_keys_dense: int = 4000,
) -> np.ndarray:
  
    p, n_keys = C.shape
    if n_keys == 0:
        return np.zeros((p, p), dtype=float)

    if n_keys > max_keys_dense:
        mu_sym = np.zeros((p, p), dtype=float)
        neighbors = [np.flatnonzero(pair_mask[j, j:]) + j for j in range(p)]
        for j in range(p):
            for k in neighbors[j]:
                Sym = symmetrized_product_paulisum(
                    {key_list[ai]: float(C[j, ai]) for ai in range(n_keys) if C[j, ai] != 0.0},
                    {key_list[ai]: float(C[k, ai]) for ai in range(n_keys) if C[k, ai] != 0.0},
                )
                Sym = truncate_paulisum_k_local(Sym, k_local_sym)
                val = est_sym.mean_for_paulisum(Sym)
                mu_sym[j, k] = val
                mu_sym[k, j] = val
        return mu_sym

    x_arr = np.array([k[0] for k in key_list], dtype=np.uint64)
    z_arr = np.array([k[1] for k in key_list], dtype=np.uint64)

    ai_idx, bi_idx = np.triu_indices(n_keys, k=0)
    x1 = x_arr[ai_idx]
    z1 = z_arr[ai_idx]
    x2 = x_arr[bi_idx]
    z2 = z_arr[bi_idx]

    x3 = x1 ^ x2
    z3 = z1 ^ z2

    comm_bits = (x1 & z2) ^ (z1 & x2)
    commutes_mask = (popcount_array(comm_bits) % 2) == 0

    if k_local_sym is not None:
        weights = popcount_array(x3 | z3)
        valid = commutes_mask & (weights <= k_local_sym)
    else:
        valid = commutes_mask

    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return np.zeros((p, p), dtype=float)

    v_ai = ai_idx[valid_idx]
    v_bi = bi_idx[valid_idx]
    v_x3 = x3[valid_idx]
    v_z3 = z3[valid_idx]

    a = popcount_array(x1[valid_idx] & z1[valid_idx])
    b = popcount_array(x2[valid_idx] & z2[valid_idx])
    c = popcount_array(z1[valid_idx] & x2[valid_idx])
    d = popcount_array(v_x3 & v_z3)
    e = (a.astype(np.int32) + b + 2 * c - d) % 4
    phase_signs = np.where(e == 0, 1.0, -1.0).astype(np.float64)

    prod_tuples = list(zip(v_x3.tolist(), v_z3.tolist()))
    unique_prod = list(dict.fromkeys(prod_tuples))
    pk_to_idx = {pk: i for i, pk in enumerate(unique_prod)}

  
    if hasattr(est_sym, "batch_mean_for_keys"):
        prod_means = est_sym.batch_mean_for_keys(unique_prod)
    else:
        prod_means = np.array(
            [float(est_sym.vector_for_key(pk).mean()) for pk in unique_prod],
            dtype=np.float64,
        )

    pair_mean_idx = np.array([pk_to_idx[pk] for pk in prod_tuples], dtype=np.int32)
    M_vals = phase_signs * prod_means[pair_mean_idx]

    M = np.zeros((n_keys, n_keys), dtype=np.float64)
    M[v_ai, v_bi] = M_vals
    
    off_diag = v_ai != v_bi
    M[v_bi[off_diag], v_ai[off_diag]] = M_vals[off_diag]

    mu_sym = (C @ M) @ C.T
    mu_sym *= pair_mask
    mu_sym = 0.5 * (mu_sym + mu_sym.T)
    return mu_sym


def _resolve_feature_dtype(name: str) -> np.dtype:
    token = str(name).strip().lower()
    if token in ("float64", "f64", "double"):
        return np.float64
    if token in ("float32", "f32", "single"):
        return np.float32
    raise ValueError("shadow_feature_dtype must be 'float64' or 'float32'.")


def _build_support_pair_mask_for_theta(
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str,
    rotation_pattern: Tuple[str, ...],
    tol_prop: float,
    k_local: Optional[int],
    pair_window: Optional[int],
    use_lightcone_pairs: bool,
    lightcone_mode: str,
    support_window_mode: str,
    prop_max_terms: Optional[int],
    prop_skip_disjoint: bool,
    prop_k_local_mode: str,
    propagation_mode: str,
    use_single_pauli_cache: bool,
    prop_n_workers: int = 1,
    use_objective_pairs: bool = False,
    objective_term_masks: Optional[List[int]] = None,
) -> np.ndarray:
    A_list = _build_A_list(
        theta=theta,
        n_wires=n_wires,
        depth=depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
        tol_prop=tol_prop,
        k_local=k_local,
        prop_max_terms=prop_max_terms,
        prop_skip_disjoint=prop_skip_disjoint,
        prop_k_local_mode=prop_k_local_mode,
        propagation_mode=propagation_mode,
        support_window_mode=support_window_mode,
        lightcone_mode=lightcone_mode,
        use_single_pauli_cache=use_single_pauli_cache,
        prop_n_workers=prop_n_workers,
    )
    pair_mask = build_shadow_pair_mask_from_truncated_supports(
        A_list=A_list,
        pair_window=pair_window,
    )
    if use_lightcone_pairs:
        circuit_mask = build_shadow_pair_mask(
            theta=theta,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            pair_window=pair_window,
            use_lightcone_pairs=True,
            lightcone_mode=lightcone_mode,
        )
        pair_mask = pair_mask & circuit_mask
        np.fill_diagonal(pair_mask, True)
    if use_objective_pairs:
        pair_mask = _apply_hamiltonian_objective_pair_filter(
            pair_mask=pair_mask,
            A_list=A_list,
            objective_term_masks=objective_term_masks,
        )
    return pair_mask


def _estimate_qfim_exactprop_ustat_once(
    theta: np.ndarray,
    bits: np.ndarray,
    recipes: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    ridge: float = 0.0,
    tol_prop: float = 0.0,
    k_local: Optional[int] = None,
    k_local_sym: Optional[int] = None,
    pair_window: Optional[int] = None,
    use_lightcone_pairs: bool = False,
    use_support_pairs: bool = False,
    support_window_mode: str = "none",
    lightcone_mode: str = "future_reach",
    use_vectorized_shadow: bool = False,
    use_vector_cache: bool = True,
    use_vector_cache_sym: Optional[bool] = None,
    feature_dtype: str = "float64",
    prop_max_terms: Optional[int] = None,
    prop_skip_disjoint: bool = True,
    prop_k_local_mode: str = "kill",
    propagation_mode: str = "exact_then_truncate",
    precomputed_pair_mask: Optional[np.ndarray] = None,
    use_single_pauli_cache: bool = False,
    prop_n_workers: int = 1,
    use_objective_pairs: bool = False,
    objective_term_masks: Optional[List[int]] = None,
    return_active_indices: bool = False,
    return_active_details: bool = False,
    return_pair_mask_stats: bool = False,
    active_criterion: str = "nonempty",
    active_threshold: float = 0.0,
):
    gates, param_pos, gen_axes = build_hea_gate_list(
        theta,
        n_wires,
        depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
    )
    A_list = _build_A_list_from_gate_data(
        gates=gates,
        param_pos=param_pos,
        gen_axes=gen_axes,
        n_wires=n_wires,
        tol_prop=tol_prop,
        k_local=k_local,
        prop_max_terms=prop_max_terms,
        prop_skip_disjoint=prop_skip_disjoint,
        prop_k_local_mode=prop_k_local_mode,
        propagation_mode=propagation_mode,
        use_single_pauli_cache=use_single_pauli_cache,
        support_window_mode=support_window_mode,
        lightcone_mode=lightcone_mode,
        prop_n_workers=prop_n_workers,
    )
    p = len(A_list)
    active_criterion_use = _resolve_active_criterion(active_criterion)
    need_active = bool(return_active_indices or return_active_details)
    active_idx = None
    active_details = None
    term_count = (
        np.array([len(Aj) for Aj in A_list], dtype=np.int32) if need_active else None
    )
    support_size = (
        np.array([_support_size_for_paulisum(Aj) for Aj in A_list], dtype=np.int16)
        if need_active
        else None
    )

    if k_local_sym is None:
        k_local_sym_use = (2 * k_local) if (k_local is not None) else None
    else:
        k_local_sym_use = k_local_sym

    batch = ShadowBatch(bits=bits, recipes=recipes, n_wires=n_wires)
    est_x = (
        VectorizedShadowEstimator(batch, use_vector_cache=use_vector_cache)
        if use_vectorized_shadow
        else ShadowEstimator(batch, use_vector_cache=use_vector_cache)
    )
    dtype_x = _resolve_feature_dtype(feature_dtype)

    C_mat, key_list_x, _ = _build_coeff_matrix(A_list)
    n_keys_x = len(key_list_x)
    Nshots = bits.shape[0]
    if n_keys_x > 0:
        V = np.empty((n_keys_x, Nshots), dtype=np.float64)
        for ai, key in enumerate(key_list_x):
            V[ai, :] = est_x.vector_for_key(key)
        X = np.asarray((C_mat @ V).T, dtype=dtype_x)  
        del V
    else:
        X = np.zeros((Nshots, p), dtype=dtype_x)
    if need_active:
        assert term_count is not None and support_size is not None
        active_mask, active_signal, active_threshold_use = _compute_active_mask_and_signal(
            criterion=active_criterion_use,
            threshold=active_threshold,
            term_count=term_count,
            support_size=support_size,
            X=(X if active_criterion_use == "variance" else None),
        )
        active_idx = np.flatnonzero(active_mask).astype(int)
        if return_active_details:
            active_details = {
                "active_mask": np.asarray(active_mask, dtype=np.int8),
                "active_signal": np.asarray(active_signal, dtype=float),
                "active_criterion": active_criterion_use,
                "active_threshold": float(active_threshold_use),
                "term_count": term_count,
                "support_size": support_size,
            }

    if precomputed_pair_mask is not None:
        pair_mask = precomputed_pair_mask
    elif use_support_pairs:
        pair_mask = build_shadow_pair_mask_from_truncated_supports(
            A_list=A_list,
            pair_window=pair_window,
        )
        if use_lightcone_pairs:
            circuit_mask = build_shadow_pair_mask(
                theta=theta,
                n_wires=n_wires,
                depth=depth,
                entangler=entangler,
                rotation_pattern=rotation_pattern,
                pair_window=pair_window,
                use_lightcone_pairs=True,
                lightcone_mode=lightcone_mode,
                gates=gates,
                param_pos=param_pos,
                gen_axes=gen_axes,
            )
            pair_mask = pair_mask & circuit_mask
            np.fill_diagonal(pair_mask, True)
    else:
        pair_mask = build_shadow_pair_mask(
            theta=theta,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            pair_window=pair_window,
            use_lightcone_pairs=use_lightcone_pairs,
            lightcone_mode=lightcone_mode,
            gates=gates,
            param_pos=param_pos,
            gen_axes=gen_axes,
        )
    if use_objective_pairs:
        pair_mask = _apply_hamiltonian_objective_pair_filter(
            pair_mask=pair_mask,
            A_list=A_list,
            objective_term_masks=objective_term_masks,
        )
    if pair_mask.shape != (p, p):
        raise ValueError(
            f"pair_mask shape {pair_mask.shape} does not match ({p},{p})."
        )
    pair_mask_stats = (
        _pair_mask_density_stats(pair_mask, active_idx=active_idx)
        if return_pair_mask_stats
        else None
    )

    if Nshots < 2:
        Fhat = np.zeros((p, p), dtype=float)
        if ridge > 0:
            Fhat = Fhat + ridge * np.eye(p)
        if return_pair_mask_stats and return_active_details:
            return Fhat, active_idx, active_details, pair_mask_stats
        if return_pair_mask_stats and return_active_indices:
            return Fhat, active_idx, pair_mask_stats
        if return_pair_mask_stats:
            return Fhat, pair_mask_stats
        if return_active_details:
            return Fhat, active_idx, active_details
        if return_active_indices:
            return Fhat, active_idx
        return Fhat

    S = X.sum(axis=0, dtype=np.float64)
    den = Nshots * (Nshots - 1) + 1e-12
    X64 = np.asarray(X, dtype=np.float64)
    XtX = X64.T @ X64
    mu_prod = (np.outer(S, S) - XtX) / den
    mu_prod *= pair_mask
    mu_prod = 0.5 * (mu_prod + mu_prod.T)

    del X, X64, XtX

    cache_sym = use_vector_cache if use_vector_cache_sym is None else bool(use_vector_cache_sym)
    est_sym = (
        VectorizedShadowEstimator(batch, use_vector_cache=cache_sym)
        if use_vectorized_shadow
        else ShadowEstimator(batch, use_vector_cache=cache_sym)
    )
    mu_sym = _compute_mu_sym_vectorized(
        C=C_mat,
        key_list=key_list_x,
        pair_mask=pair_mask,
        est_sym=est_sym,
        k_local_sym=k_local_sym_use,
    )
    del C_mat

    Fhat = mu_sym - mu_prod
    Fhat = 0.5 * (Fhat + Fhat.T)

    if ridge > 0:
        Fhat = Fhat + ridge * np.eye(p)

    if return_pair_mask_stats and return_active_details:
        return Fhat, active_idx, active_details, pair_mask_stats
    if return_pair_mask_stats and return_active_indices:
        return Fhat, active_idx, pair_mask_stats
    if return_pair_mask_stats:
        return Fhat, pair_mask_stats
    if return_active_details:
        return Fhat, active_idx, active_details
    if return_active_indices:
        return Fhat, active_idx
    return Fhat


def estimate_qfim_exactprop_ustat(
    theta: np.ndarray,
    bits: np.ndarray,
    recipes: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    ridge: float = 0.0,
    tol_prop: float = 0.0,
    k_local: Optional[int] = None,
    k_local_sym: Optional[int] = None,
    use_mom: bool = False,
    mom_blocks: int = 10,
    mom_min_block: int = 200,
    pair_window: Optional[int] = None,
    use_lightcone_pairs: bool = False,
    use_support_pairs: bool = False,
    support_window_mode: str = "none",
    lightcone_mode: str = "future_reach",
    use_vectorized_shadow: bool = False,
    use_vector_cache: bool = True,
    use_vector_cache_sym: Optional[bool] = None,
    feature_dtype: str = "float64",
    prop_max_terms: Optional[int] = None,
    prop_skip_disjoint: bool = True,
    prop_k_local_mode: str = "kill",
    propagation_mode: str = "exact_then_truncate",
    precomputed_pair_mask: Optional[np.ndarray] = None,
    use_single_pauli_cache: bool = False,
    prop_n_workers: int = 1,
    use_objective_pairs: bool = False,
    objective_term_masks: Optional[List[int]] = None,
    return_active_indices: bool = False,
    return_active_details: bool = False,
    return_pair_mask_stats: bool = False,
    active_criterion: str = "nonempty",
    active_threshold: float = 0.0,
):
    N = bits.shape[0]
    if not use_mom:
        return _estimate_qfim_exactprop_ustat_once(
            theta,
            bits,
            recipes,
            n_wires,
            depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            ridge=ridge,
            tol_prop=tol_prop,
            k_local=k_local,
            k_local_sym=k_local_sym,
            pair_window=pair_window,
            use_lightcone_pairs=use_lightcone_pairs,
            use_support_pairs=use_support_pairs,
            support_window_mode=support_window_mode,
            lightcone_mode=lightcone_mode,
            use_vectorized_shadow=use_vectorized_shadow,
            use_vector_cache=use_vector_cache,
            use_vector_cache_sym=use_vector_cache_sym,
            feature_dtype=feature_dtype,
            prop_max_terms=prop_max_terms,
            prop_skip_disjoint=prop_skip_disjoint,
            prop_k_local_mode=prop_k_local_mode,
            propagation_mode=propagation_mode,
            precomputed_pair_mask=precomputed_pair_mask,
            use_single_pauli_cache=use_single_pauli_cache,
            prop_n_workers=prop_n_workers,
            use_objective_pairs=use_objective_pairs,
            objective_term_masks=objective_term_masks,
            return_active_indices=return_active_indices,
            return_active_details=return_active_details,
            return_pair_mask_stats=return_pair_mask_stats,
            active_criterion=active_criterion,
            active_threshold=active_threshold,
        )

    K = int(mom_blocks)
    m = N // K
    if m < mom_min_block:
        return _estimate_qfim_exactprop_ustat_once(
            theta,
            bits,
            recipes,
            n_wires,
            depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            ridge=ridge,
            tol_prop=tol_prop,
            k_local=k_local,
            k_local_sym=k_local_sym,
            pair_window=pair_window,
            use_lightcone_pairs=use_lightcone_pairs,
            use_support_pairs=use_support_pairs,
            support_window_mode=support_window_mode,
            lightcone_mode=lightcone_mode,
            use_vectorized_shadow=use_vectorized_shadow,
            use_vector_cache=use_vector_cache,
            use_vector_cache_sym=use_vector_cache_sym,
            feature_dtype=feature_dtype,
            prop_max_terms=prop_max_terms,
            prop_skip_disjoint=prop_skip_disjoint,
            prop_k_local_mode=prop_k_local_mode,
            propagation_mode=propagation_mode,
            precomputed_pair_mask=precomputed_pair_mask,
            use_single_pauli_cache=use_single_pauli_cache,
            prop_n_workers=prop_n_workers,
            use_objective_pairs=use_objective_pairs,
            objective_term_masks=objective_term_masks,
            return_active_indices=return_active_indices,
            return_active_details=return_active_details,
            return_pair_mask_stats=return_pair_mask_stats,
            active_criterion=active_criterion,
            active_threshold=active_threshold,
        )

    F_blocks = []
    active_idx = None
    active_details = None
    for b in range(K):
        sl = slice(b * m, (b + 1) * m)
        out = _estimate_qfim_exactprop_ustat_once(
            theta,
            bits[sl],
            recipes[sl],
            n_wires,
            depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            ridge=0.0,
            tol_prop=tol_prop,
            k_local=k_local,
            k_local_sym=k_local_sym,
            pair_window=pair_window,
            use_lightcone_pairs=use_lightcone_pairs,
            use_support_pairs=use_support_pairs,
            support_window_mode=support_window_mode,
            lightcone_mode=lightcone_mode,
            use_vectorized_shadow=use_vectorized_shadow,
            use_vector_cache=use_vector_cache,
            use_vector_cache_sym=use_vector_cache_sym,
            feature_dtype=feature_dtype,
            prop_max_terms=prop_max_terms,
            prop_skip_disjoint=prop_skip_disjoint,
            prop_k_local_mode=prop_k_local_mode,
            propagation_mode=propagation_mode,
            precomputed_pair_mask=precomputed_pair_mask,
            use_single_pauli_cache=use_single_pauli_cache,
            prop_n_workers=prop_n_workers,
            use_objective_pairs=use_objective_pairs,
            objective_term_masks=objective_term_masks,
            return_active_indices=return_active_indices and (b == 0),
            return_active_details=return_active_details and (b == 0),
            return_pair_mask_stats=return_pair_mask_stats and (b == 0),
            active_criterion=active_criterion,
            active_threshold=active_threshold,
        )
        if return_pair_mask_stats and return_active_details and (b == 0):
            Fb, active_idx, active_details, pair_mask_stats = out
        elif return_pair_mask_stats and return_active_indices and (b == 0):
            Fb, active_idx, pair_mask_stats = out
        elif return_pair_mask_stats and (b == 0):
            Fb, pair_mask_stats = out
        elif return_active_details and (b == 0):
            Fb, active_idx, active_details = out
        elif return_active_indices and (b == 0):
            Fb, active_idx = out
        else:
            Fb = out
        F_blocks.append(Fb)

    F_blocks = np.stack(F_blocks, axis=0)
    F_mom = np.median(F_blocks, axis=0)
    F_mom = 0.5 * (F_mom + F_mom.T)

    if ridge > 0:
        F_mom = F_mom + ridge * np.eye(F_mom.shape[0])

    if return_pair_mask_stats and return_active_details:
        return F_mom, active_idx, active_details, pair_mask_stats
    if return_pair_mask_stats and return_active_indices:
        return F_mom, active_idx, pair_mask_stats
    if return_pair_mask_stats:
        return F_mom, pair_mask_stats
    if return_active_details:
        return F_mom, active_idx, active_details
    if return_active_indices:
        return F_mom, active_idx
    return F_mom


def make_state_qnode(
    dev,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
):
    @qml.qnode(dev)
    def qnode_state(theta):
        pl_apply_hea(
            theta,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        return qml.state()

    return qnode_state


def make_ising_hamiltonian(n_wires: int, J: float = 1.0, h: float = 1.0):
    coeffs = []
    ops = []
    for i in range(n_wires - 1):
        coeffs.append(J)
        ops.append(qml.PauliZ(i) @ qml.PauliZ(i + 1))
    for i in range(n_wires):
        coeffs.append(h)
        ops.append(qml.PauliX(i))
    return qml.Hamiltonian(coeffs, ops)


def make_heisenberg_hamiltonian(
    n_wires: int,
    Jx: float = 1.0,
    Jy: float = 1.0,
    Jz: float = 1.0,
    hz: float = 0.0,
):
    coeffs = []
    ops = []
    for i in range(n_wires - 1):
        coeffs.extend([Jx, Jy, Jz])
        ops.extend(
            [
                qml.PauliX(i) @ qml.PauliX(i + 1),
                qml.PauliY(i) @ qml.PauliY(i + 1),
                qml.PauliZ(i) @ qml.PauliZ(i + 1),
            ]
        )
    if hz != 0.0:
        for i in range(n_wires):
            coeffs.append(hz)
            ops.append(qml.PauliZ(i))
    return qml.Hamiltonian(coeffs, ops)


def make_qchem_hamiltonian(molname: str = "LiH", bondlength: float = 1.5):
    ds = qml.data.load("qchem", molname=molname, bondlength=bondlength)[0]
    h = ds.hamiltonian
    coeffs, ops = h.terms()
    return qml.Hamiltonian(np.array(coeffs, dtype=float), ops)


def make_energy_qnode(
    dev,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    H=None,
):
    if H is None:
        H = make_ising_hamiltonian(n_wires)

    @qml.qnode(dev)
    def qnode_energy(theta):
        pl_apply_hea(
            theta,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        return qml.expval(H)

    return qnode_energy


def block_indices(n_wires: int, depth: int, rotation_pattern: Tuple[str, ...] = ("Y", "Z")):
    rot_count = len(rotation_pattern)
    blocks = []
    idx = 0
    for _ in range(depth):
        for _ in range(n_wires):
            blocks.append(list(range(idx, idx + rot_count)))
            idx += rot_count
    return blocks


def block_diag_from_full(F: np.ndarray, blocks):
    F_bd = np.zeros_like(F)
    for b in blocks:
        for i in b:
            for j in b:
                F_bd[i, j] = F[i, j]
    return F_bd


def block_indices_commuting_axes(
    n_wires: int,
    depth: int,
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    grouping: str = "wire_axis",
):
    rot_count = len(rotation_pattern)
    blocks = {}
    for layer in range(depth):
        for q in range(n_wires):
            for r_idx, rot in enumerate(rotation_pattern):
                idx = (layer * n_wires + q) * rot_count + r_idx
                if grouping == "wire_axis":
                    key = (q, rot)
                elif grouping == "layer_axis":
                    key = (layer, rot)
                else:
                    raise ValueError(
                        "grouping must be 'wire_axis' or 'layer_axis'."
                    )
                blocks.setdefault(key, []).append(idx)
    return list(blocks.values())


def qng_update(
    theta_np: np.ndarray,
    grad_np: np.ndarray,
    F: np.ndarray,
    step_scale: float = 0.1,
    ridge: float = 1e-3,
):
    p = len(theta_np)
    F_reg = _sym(F) + ridge * np.eye(p)
    delta = np.linalg.solve(F_reg, grad_np)
    return theta_np - step_scale * delta


def project_psd(F: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    F = _sym(F)
    w, V = np.linalg.eigh(F)
    w = np.maximum(w, eps)
    return V @ np.diag(w) @ V.T


def project_psd_active_block(
    F: np.ndarray,
    active_idx: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    out = np.array(F, copy=True)
    if active_idx.size == 0:
        return out
    Fa = _sym(out[np.ix_(active_idx, active_idx)])
    out[np.ix_(active_idx, active_idx)] = project_psd(Fa, eps=eps)
    return out


def cfim_from_probs_jac(probs: np.ndarray, jac: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mask = probs > eps
    if not np.any(mask):
        return np.zeros((jac.shape[1], jac.shape[1]), dtype=float)
    w = 1.0 / probs[mask]
    J = jac[mask, :]
    return (J.T * w) @ J


def _sym(F: np.ndarray) -> np.ndarray:
    return 0.5 * (F + F.T)


def _safe_cond(A: np.ndarray) -> float:
    try:
        return float(np.linalg.cond(A))
    except np.linalg.LinAlgError:
        return float("inf")


def _fmt(x: float) -> str:
    if np.isnan(x):
        return "nan"
    if np.isinf(x):
        return "inf"
    return f"{x:.3e}"


def cos_alignment(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-14 or nb < 1e-14:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def rel_action_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    if denom < 1e-14:
        return float(np.linalg.norm(a))
    return float(np.linalg.norm(a - b) / (denom + 1e-12))


def diag_rel_error(A: np.ndarray, B: np.ndarray) -> float:
    da = np.diag(A)
    db = np.diag(B)
    denom = float(np.linalg.norm(db))
    if denom < 1e-14:
        return float(np.linalg.norm(da))
    return float(np.linalg.norm(da - db) / (denom + 1e-12))


def frob_rel_error(A: np.ndarray, B: np.ndarray) -> float:
    denom = float(np.linalg.norm(B))
    if denom < 1e-14:
        return float(np.linalg.norm(A))
    return float(np.linalg.norm(A - B) / (denom + 1e-12))


def qng_step_with_diagnostics(
    theta_np: np.ndarray,
    grad_np: np.ndarray,
    F: np.ndarray,
    step_scale: float,
    ridge: float,
):
    F_sym = _sym(F)
    eigvals = np.linalg.eigvalsh(F_sym)
    eig_count = int(eigvals.size)
    min_eig = float(np.min(eigvals)) if eigvals.size > 0 else float("nan")
    med_eig = float(np.median(eigvals)) if eigvals.size > 0 else float("nan")
    max_eig = float(np.max(eigvals)) if eigvals.size > 0 else float("nan")
    n_neg = float(np.sum(eigvals < 0.0)) if eigvals.size > 0 else float("nan")
    frac_neg = (
        float(n_neg / max(eig_count, 1))
        if eigvals.size > 0
        else float("nan")
    )
    n_gt_ridge = float(np.sum(eigvals > ridge)) if eigvals.size > 0 else float("nan")
    frac_gt_ridge = (
        float(n_gt_ridge / max(eig_count, 1))
        if eigvals.size > 0
        else float("nan")
    )
    F_reg = F_sym + ridge * np.eye(F_sym.shape[0])
    cond_reg = _safe_cond(F_reg)
    delta = np.linalg.solve(F_reg, grad_np)
    step = -step_scale * delta
    theta_new = theta_np + step
    info: Dict[str, float] = {
        "min_eig": min_eig,
        "med_eig": med_eig,
        "max_eig": max_eig,
        "cond_reg": cond_reg,
        "eig_count": float(eig_count),
        "n_neg": n_neg,
        "frac_neg": frac_neg,
        "n_gt_ridge": n_gt_ridge,
        "frac_gt_ridge": frac_gt_ridge,
        "eig_count_raw": float("nan"),
        "n_neg_raw": float("nan"),
        "frac_neg_raw": float("nan"),
        "n_gt_ridge_raw": float("nan"),
        "frac_gt_ridge_raw": float("nan"),
    }
    return theta_new, step, delta, info


def active_indices_from_truncation(
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    tol_prop: float = 0.0,
    k_local: Optional[int] = None,
    prop_max_terms: Optional[int] = None,
    prop_skip_disjoint: bool = True,
    prop_k_local_mode: str = "kill",
    propagation_mode: str = "exact_then_truncate",
    support_window_mode: str = "none",
    lightcone_mode: str = "future_reach",
    use_single_pauli_cache: bool = False,
) -> np.ndarray:
    A_list = _build_A_list(
        theta=theta,
        n_wires=n_wires,
        depth=depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
        tol_prop=tol_prop,
        k_local=k_local,
        prop_max_terms=prop_max_terms,
        prop_skip_disjoint=prop_skip_disjoint,
        prop_k_local_mode=prop_k_local_mode,
        propagation_mode=propagation_mode,
        support_window_mode=support_window_mode,
        lightcone_mode=lightcone_mode,
        use_single_pauli_cache=use_single_pauli_cache,
    )
    return np.array([j for j, Aj in enumerate(A_list) if len(Aj) > 0], dtype=int)


def qng_update_active_sgd(
    theta_np: np.ndarray,
    grad_np: np.ndarray,
    F: np.ndarray,
    active_idx: np.ndarray,
    step_scale: float,
    ridge: float,
    lr_inactive: float,
    guard_enable: bool = False,
    guard_cond_max: float = 1e4,
    guard_min_lam_reg: float = 1e-3,
    guard_fallback_lr_active: Optional[float] = None,
):
    p = len(theta_np)
    theta_new = np.array(theta_np, copy=True)
    step = np.zeros_like(theta_np)

    active_mask = np.zeros((p,), dtype=bool)
    if active_idx.size > 0:
        active_mask[active_idx] = True

    min_eig = float("nan")
    med_eig = float("nan")
    max_eig = float("nan")
    cond_reg = float("nan")
    eig_count = float("nan")
    n_neg = float("nan")
    frac_neg = float("nan")
    n_gt_ridge = float("nan")
    frac_gt_ridge = float("nan")
    neg_mass_ratio = float("nan")
    abs_lammin_over_ridge = float("nan")
    lam_min_reg = float("nan")
    fallback_active = 0.0
    fallback_reason = ""

    if active_idx.size > 0:
        Fa = _sym(F[np.ix_(active_idx, active_idx)])
        wa = np.linalg.eigvalsh(Fa)
        eig_count = float(wa.size)
        if wa.size > 0:
            min_eig = float(np.min(wa))
            med_eig = float(np.median(wa))
            max_eig = float(np.max(wa))
            n_neg = float(np.sum(wa < 0.0))
            frac_neg = float(n_neg / max(wa.size, 1))
            n_gt_ridge = float(np.sum(wa > ridge))
            frac_gt_ridge = float(n_gt_ridge / max(wa.size, 1))
            abs_sum = float(np.sum(np.abs(wa)))
            if abs_sum > 0.0:
                neg_mass_ratio = float(np.sum(np.abs(wa[wa < 0.0])) / abs_sum)
            if ridge > 0.0:
                abs_lammin_over_ridge = float(abs(min_eig) / ridge)
                lam_min_reg = float(min_eig + ridge)
        Fa_reg = Fa + ridge * np.eye(active_idx.size)
        cond_reg = _safe_cond(Fa_reg)
        guard_reason: Optional[str] = None
        if bool(guard_enable):
            if np.isfinite(cond_reg) and np.isfinite(guard_cond_max) and cond_reg > float(guard_cond_max):
                guard_reason = "cond"
            if (
                guard_reason is None
                and np.isfinite(lam_min_reg)
                and np.isfinite(guard_min_lam_reg)
                and lam_min_reg < float(guard_min_lam_reg)
            ):
                guard_reason = "lam_min"

        if guard_reason is None:
            try:
                delta_a = np.linalg.solve(Fa_reg, grad_np[active_idx])
                step_a = -step_scale * delta_a
            except np.linalg.LinAlgError:
                guard_reason = "solve"

        if guard_reason is not None:
            lr_act = (
                float(guard_fallback_lr_active)
                if guard_fallback_lr_active is not None
                else float(lr_inactive)
            )
            step_a = -lr_act * grad_np[active_idx]
            fallback_active = 1.0
            fallback_reason = guard_reason

        theta_new[active_idx] += step_a
        step[active_idx] = step_a

    inactive_idx = np.where(~active_mask)[0]
    if inactive_idx.size > 0:
        step_i = -lr_inactive * grad_np[inactive_idx]
        theta_new[inactive_idx] += step_i
        step[inactive_idx] = step_i

    info = {
        "min_eig": min_eig,
        "med_eig": med_eig,
        "max_eig": max_eig,
        "cond_reg": cond_reg,
        "eig_count": eig_count,
        "n_neg": n_neg,
        "frac_neg": frac_neg,
        "n_gt_ridge": n_gt_ridge,
        "frac_gt_ridge": frac_gt_ridge,
        "neg_mass_ratio": neg_mass_ratio,
        "abs_lammin_over_ridge": abs_lammin_over_ridge,
        "lam_min_reg": lam_min_reg,
        "fallback_active": fallback_active,
        "fallback_reason": fallback_reason,
        "active_count": float(active_idx.size),
        "inactive_count": float(inactive_idx.size),
    }
    return theta_new, step, info


def ridge_takeover_stats(
    step_vec: np.ndarray,
    grad_np: np.ndarray,
    step_scale_eff: float,
    ridge: float,
    max_eig: float,
    med_eig: float,
) -> Dict[str, float]:
    if ridge <= 0.0 or not np.isfinite(step_scale_eff):
        return {
            "r_rel": float("nan"),
            "cos_ridge": float("nan"),
            "snr_max": float("nan"),
            "snr_med": float("nan"),
        }
    step_ridge = -(step_scale_eff / ridge) * grad_np
    return {
        "r_rel": rel_action_error(step_vec, step_ridge),
        "cos_ridge": cos_alignment(step_vec, step_ridge),
        "snr_max": float(max_eig / ridge) if np.isfinite(max_eig) else float("nan"),
        "snr_med": float(med_eig / ridge) if np.isfinite(med_eig) else float("nan"),
    }


def _layer_param_size(n_wires: int, rotation_pattern: Tuple[str, ...]) -> int:
    return int(n_wires * len(rotation_pattern))


def _layerwise_l2_norms(
    vec: np.ndarray,
    depth: int,
    params_per_layer: int,
) -> np.ndarray:
    out = np.full((depth,), np.nan, dtype=float)
    if params_per_layer <= 0:
        return out
    for layer in range(depth):
        a = layer * params_per_layer
        b = a + params_per_layer
        out[layer] = float(np.linalg.norm(vec[a:b]))
    return out


def _layerwise_active_fraction(
    active_idx: np.ndarray,
    depth: int,
    params_per_layer: int,
) -> np.ndarray:
    out = np.zeros((depth,), dtype=float)
    if params_per_layer <= 0:
        return out
    for layer in range(depth):
        a = layer * params_per_layer
        b = a + params_per_layer
        count = int(np.sum((active_idx >= a) & (active_idx < b)))
        out[layer] = float(count / params_per_layer)
    return out


def _pair_mask_density_stats(
    pair_mask: np.ndarray,
    active_idx: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    p = int(pair_mask.shape[0])
    total = p * p
    off_total = p * (p - 1)
    nnz = int(np.sum(pair_mask))
    nnz_off = int(nnz - np.trace(pair_mask))
    deg_off = np.sum(pair_mask, axis=1, dtype=float) - 1.0
    dens = float(nnz / total) if total > 0 else float("nan")
    dens_off = float(nnz_off / off_total) if off_total > 0 else float("nan")
    stats = {
        "pair_nnz": float(nnz),
        "pair_nnz_offdiag": float(nnz_off),
        "pair_density_total": dens,
        "pair_density_offdiag": dens_off,
        "pair_degree_mean_offdiag": float(np.mean(deg_off)) if p > 0 else float("nan"),
        "pair_degree_max_offdiag": float(np.max(deg_off)) if p > 0 else float("nan"),
    }
    if active_idx is not None:
        idx = np.asarray(active_idx, dtype=int)
        if idx.size > 0:
            pair_mask_a = np.asarray(pair_mask[np.ix_(idx, idx)], dtype=bool)
            p_a = int(pair_mask_a.shape[0])
            total_a = p_a * p_a
            off_total_a = p_a * (p_a - 1)
            nnz_a = int(np.sum(pair_mask_a))
            nnz_off_a = int(nnz_a - np.trace(pair_mask_a))
            deg_off_a = np.sum(pair_mask_a, axis=1, dtype=float) - 1.0
            dens_a = float(nnz_a / total_a) if total_a > 0 else float("nan")
            dens_off_a = float(nnz_off_a / off_total_a) if off_total_a > 0 else float("nan")
            stats.update(
                {
                    "pair_active_size": float(p_a),
                    "pair_nnz_active": float(nnz_a),
                    "pair_nnz_offdiag_active": float(nnz_off_a),
                    "pair_density_total_active": dens_a,
                    "pair_density_offdiag_active": dens_off_a,
                    "pair_degree_mean_offdiag_active": (
                        float(np.mean(deg_off_a)) if p_a > 0 else float("nan")
                    ),
                    "pair_degree_max_offdiag_active": (
                        float(np.max(deg_off_a)) if p_a > 0 else float("nan")
                    ),
                }
            )
    return stats


def _compute_truncation_mass_profile(
    *,
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str,
    rotation_pattern: Tuple[str, ...],
    tol_prop: float,
    k_local: Optional[int],
    prop_max_terms: Optional[int],
    prop_skip_disjoint: bool,
    use_single_pauli_cache: bool,
    prop_n_workers: int = 1,
) -> Dict[str, Any]:
    p = int(theta.shape[0])
    if k_local is None:
        ones = np.ones((p,), dtype=float)
        return {
            "k_local": None,
            "method": "exact_tail_projection",
            "per_param": ones,
        }
    
    A_full = _build_A_list(
        theta=theta,
        n_wires=n_wires,
        depth=depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
        tol_prop=tol_prop,
        k_local=None,
        prop_max_terms=prop_max_terms,
        prop_skip_disjoint=prop_skip_disjoint,
        prop_k_local_mode="kill",
        propagation_mode="exact_then_truncate",
        use_single_pauli_cache=use_single_pauli_cache,
        prop_n_workers=prop_n_workers,
        support_window_mode="none",
        lightcone_mode="tight",
    )
    mass = np.zeros((len(A_full),), dtype=float)
    for j, Aj in enumerate(A_full):
        tot = 0.0
        keep = 0.0
        for key, coeff in Aj.items():
            c2 = float(np.real(coeff * np.conjugate(coeff)))
            tot += c2
            if _pauli_weight_from_key(key) <= int(k_local):
                keep += c2
        mass[j] = (keep / tot) if tot > 0.0 else 0.0
    return {
        "k_local": int(k_local),
        "method": "exact_tail_projection",
        "per_param": mass,
    }


def run_vqe_qng_compare(
    n_wires: int = 4,
    depth: int = 2,
    steps: int = 30,
    step_scale: float = 0.05,
    step_scale_blockdiag: Optional[float] = None,
    step_scale_blockdiag_tensor: Optional[float] = None,
    step_scale_rng: Optional[float] = None,
    qng_ridge: float = 1e-2,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    hamiltonian_type: str = "heisenberg",
    ising_J: float = 1.0,
    ising_h: float = 1.0,
    heisenberg_Jx: float = 1.0,
    heisenberg_Jy: float = 1.0,
    heisenberg_Jz: float = 1.0,
    heisenberg_hz: float = 0.0,
    qchem_molname: str = "LiH",
    qchem_bondlength: float = 1.5,
    hamiltonian_grouping: Optional[str] = "qwc",
    dev_name: str = "default.qubit",
    energy_shots: Optional[int] = None,
    blockdiag_tensor_shots: Optional[int] = None,
    shadow_shots: int = 10000,
    shadow_mode: str = "native",
    k_local: Optional[int] = None,
    k_local_sym: Optional[int] = None,
    shadow_use_mom: bool = True,
    shadow_mom_blocks: int = 10,
    blockdiag_mode: str = "wire",
    blockdiag_commuting_axes_grouping: str = "wire_axis",
    shadow_psd_clip: bool = True,
    shadow_psd_mode: str = "global",
    shadow_psd_eps: float = 1e-6,
    shadow_guard_enable: bool = False,
    shadow_guard_cond_max: float = 1e4,
    shadow_guard_min_lam_reg: float = 1e-3,
    shadow_guard_fallback_lr_active: Optional[float] = None,
    shadow_pair_window: Optional[int] = None,
    shadow_use_lightcone_pairs: bool = False,
    shadow_use_support_pairs: bool = False,
    shadow_use_objective_pairs: bool = False,
    shadow_support_pair_refresh_every: int = 1,
    shadow_support_window_mode: str = "none",
    shadow_lightcone_mode: str = "tight",
    shadow_plot_lightcone_graph: bool = False,
    shadow_lightcone_graph_subdir: Optional[str] = "SHadow/QNG/Work/plots/pdf",
    shadow_vectorized: bool = True,
    shadow_use_vector_cache: bool = True,
    shadow_use_vector_cache_sym: Optional[bool] = None,
    shadow_feature_dtype: str = "float64",
    shadow_tol_prop: float = 0.0,
    shadow_active_criterion: str = "nonempty",
    shadow_active_threshold: float = 0.0,
    shadow_prop_max_terms: Optional[int] = None,
    shadow_prop_skip_disjoint: bool = True,
    shadow_prop_k_local_mode: str = "kill",
    shadow_prop_n_workers: int = 1,
    shadow_propagation_mode: str = "exact_then_truncate",
    shadow_use_cache: bool = False,
    rng_shots: Optional[int] = None,
    rng_prob_eps: float = 1e-12,
    rng_basis: str = "random_pauli",
    rng_basis_layers: int = 2,
    rng_single_qubit_gates: Tuple[str, ...] = ("ry",),
    rng_entanglement_gates: Tuple[str, ...] = ("cz",),
    rng_entanglement: str = "linear",
    lr_sgd: float = 0.02,
    lr_ridge_sgd: Optional[float] = None,
    lr_adam: float = 0.02,
    adam_b1: float = 0.9,
    adam_b2: float = 0.999,
    adam_eps: float = 1e-8,
    seed: int = 0,
    verbose: bool = True,
    progress_every: int = 1,
    diagnose: bool = True,
    diagnose_every: int = 1,
    diagnose_shadow_vs_exact: bool = False,
    diagnose_store_raw_F: bool = False,
    include_ridge_sgd: bool = False,
    include_shadow_hybrid: bool = False,
    lr_shadow_inactive: Optional[float] = None,
    shadow_inactive_lr_mode: str = "match_ridge",
    metrics_override: Optional[Tuple[str, ...]] = None,
    return_shots: bool = False,
    diagnose_layer_stats: bool = False,
    diagnose_truncation_mass: bool = False,
    diagnose_mask_retained_mass: bool = False,
    diagnose_mask_every: int = 25,
    return_diagnostics: bool = False,
):
    set_all_seeds(seed)
    if shadow_prop_k_local_mode not in ("kill", "freeze"):
        raise ValueError("shadow_prop_k_local_mode must be 'kill' or 'freeze'.")
    if int(shadow_prop_n_workers) < 1:
        raise ValueError("shadow_prop_n_workers must be >= 1.")
    shadow_prop_n_workers = int(shadow_prop_n_workers)
    if shadow_propagation_mode not in ("exact_then_truncate", "in_propagation"):
        raise ValueError(
            "shadow_propagation_mode must be 'exact_then_truncate' or 'in_propagation'."
        )
    if shadow_inactive_lr_mode not in ("match_ridge", "sgd"):
        raise ValueError("shadow_inactive_lr_mode must be 'match_ridge' or 'sgd'.")
    if shadow_lightcone_mode not in ("future_reach", "tight"):
        raise ValueError("shadow_lightcone_mode must be 'future_reach' or 'tight'.")
    _resolve_support_window_lightcone_mode(
        support_window_mode=shadow_support_window_mode,
        lightcone_mode=shadow_lightcone_mode,
    )
    if shadow_psd_mode not in ("global", "local"):
        raise ValueError("shadow_psd_mode must be 'global' or 'local'.")
    if int(shadow_support_pair_refresh_every) < 1:
        raise ValueError("shadow_support_pair_refresh_every must be >= 1.")
    if int(diagnose_mask_every) < 1:
        raise ValueError("diagnose_mask_every must be >= 1.")
    _resolve_feature_dtype(shadow_feature_dtype)
    shadow_active_criterion_use = _resolve_active_criterion(shadow_active_criterion)
    shadow_active_threshold_use = float(shadow_active_threshold)
    if not np.isfinite(shadow_active_threshold_use):
        raise ValueError("shadow_active_threshold must be finite.")

    p = depth * n_wires * len(rotation_pattern)
    theta0 = np.random.uniform(0, 2 * np.pi, size=(p,)).astype(float)

    dev_energy = qml.device(dev_name, wires=n_wires, shots=energy_shots, seed=seed)
    dev_state = qml.device(dev_name, wires=n_wires, shots=None, seed=seed)
    dev_blockdiag = qml.device(dev_name, wires=n_wires, shots=blockdiag_tensor_shots, seed=seed)
    dev_probs = qml.device(dev_name, wires=n_wires, shots=rng_shots, seed=seed)
    if hamiltonian_type == "ising":
        H = make_ising_hamiltonian(n_wires, J=ising_J, h=ising_h)
    elif hamiltonian_type == "heisenberg":
        H = make_heisenberg_hamiltonian(
            n_wires,
            Jx=heisenberg_Jx,
            Jy=heisenberg_Jy,
            Jz=heisenberg_Jz,
            hz=heisenberg_hz,
        )
    elif hamiltonian_type == "qchem":
        H = make_qchem_hamiltonian(molname=qchem_molname, bondlength=qchem_bondlength)
        n_h_wires = len(H.wires)
        if n_h_wires != n_wires:
            raise ValueError(
                f"qchem Hamiltonian for molname={qchem_molname}, bondlength={qchem_bondlength} "
                f"has {n_h_wires} wires, but n_wires={n_wires}."
            )
    else:
        raise ValueError("hamiltonian_type must be 'ising', 'heisenberg', or 'qchem'.")
    if hamiltonian_grouping is not None:
        H.compute_grouping(grouping_type=hamiltonian_grouping)
    objective_term_masks = (
        _hamiltonian_term_support_masks(H) if shadow_use_objective_pairs else None
    )

    qnode_energy = make_energy_qnode(
        dev_energy,
        n_wires,
        depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
        H=H,
    )
    qnode_state = make_state_qnode(
        dev_state,
        n_wires,
        depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
    )
    qnode_state_blockdiag = make_state_qnode(
        dev_blockdiag,
        n_wires,
        depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
    )
    qnode_probs = make_probs_qnode(
        dev_probs,
        n_wires,
        depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
    )
    qnode_probs_random = make_probs_qnode_randombasis(
        dev_probs,
        n_wires,
        depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
        basis_layers=rng_basis_layers,
        single_qubit_gates=rng_single_qubit_gates,
        entanglement_gates=rng_entanglement_gates,
        entanglement=rng_entanglement,
    )
    jac_fn = qml.jacobian(qnode_probs, argnum=0)
    jac_fn_random = qml.jacobian(qnode_probs_random, argnum=0)
    grad_fn = qml.gradients.param_shift(qnode_energy)

    if blockdiag_mode == "wire":
        blocks = block_indices(n_wires, depth, rotation_pattern)
    elif blockdiag_mode == "commuting_axes":
        blocks = block_indices_commuting_axes(
            n_wires,
            depth,
            rotation_pattern,
            grouping=blockdiag_commuting_axes_grouping,
        )
    else:
        raise ValueError("blockdiag_mode must be 'wire' or 'commuting_axes'.")

    step_scale_blockdiag_use = step_scale if step_scale_blockdiag is None else step_scale_blockdiag
    step_scale_blockdiag_tensor_use = (
        step_scale if step_scale_blockdiag_tensor is None else step_scale_blockdiag_tensor
    )
    step_scale_rng_use = step_scale if step_scale_rng is None else step_scale_rng
    k_local_sym_eff = (2 * k_local) if (k_local_sym is None and k_local is not None) else k_local_sym
    if include_ridge_sgd and lr_ridge_sgd is None and qng_ridge <= 0.0:
        raise ValueError("For include_ridge_sgd with lr_ridge_sgd=None, qng_ridge must be > 0.")
    lr_ridge_sgd_use = (
        (step_scale / qng_ridge) if (include_ridge_sgd and lr_ridge_sgd is None) else lr_ridge_sgd
    )
    if lr_shadow_inactive is None:
        if shadow_inactive_lr_mode == "match_ridge":
            if qng_ridge <= 0.0:
                raise ValueError(
                    "shadow_inactive_lr_mode='match_ridge' requires qng_ridge > 0 "
                    "when lr_shadow_inactive is not provided."
                )
            lr_shadow_inactive_use = step_scale / qng_ridge
        else:
            lr_shadow_inactive_use = lr_sgd
    else:
        lr_shadow_inactive_use = lr_shadow_inactive

    progress_every = max(1, int(progress_every))
    diagnose_every = max(1, int(diagnose_every))

    default_metrics = []
    if include_shadow_hybrid:
        default_metrics.append("shadow_hybrid")
    default_metrics.extend(["sgd", "blockdiag_tensor", "rng"])
    if include_ridge_sgd:
        default_metrics.append("ridge_sgd")
    default_metrics.append("adam")
    if metrics_override is None:
        metrics = default_metrics
    else:
        metrics = [m for m in metrics_override]
        if "ridge_sgd" in metrics and not include_ridge_sgd:
            raise ValueError("metrics_override includes ridge_sgd but include_ridge_sgd=False.")
        if "shadow_hybrid" in metrics and not include_shadow_hybrid:
            raise ValueError("metrics_override includes shadow_hybrid but include_shadow_hybrid=False.")
    valid_metrics = {
        "exact",
        "blockdiag",
        "blockdiag_tensor",
        "shadow",
        "shadow_hybrid",
        "hybrid_ridge",
        "rng",
        "sgd",
        "ridge_sgd",
        "adam",
    }
    unknown = [m for m in metrics if m not in valid_metrics]
    if unknown:
        raise ValueError(f"Unknown metrics in metrics_override: {unknown}")

    precomputed_shadow_pair_mask: Optional[np.ndarray] = None
    if ("shadow" in metrics or "shadow_hybrid" in metrics) and (
        shadow_pair_window is not None or shadow_use_lightcone_pairs
    ) and (not shadow_use_support_pairs):
        precomputed_shadow_pair_mask = build_shadow_pair_mask(
            theta=theta0,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
            pair_window=shadow_pair_window,
            use_lightcone_pairs=shadow_use_lightcone_pairs,
            lightcone_mode=shadow_lightcone_mode,
        )

    results = {}
    shot_counts = {}
    diagnostics_payload: Optional[Dict[str, Any]] = None
    params_per_layer = _layer_param_size(n_wires=n_wires, rotation_pattern=rotation_pattern)
    if return_diagnostics:
        diagnostics_payload = {
            "layer_count": int(depth),
            "params_per_layer": int(params_per_layer),
            "shadow_active_criterion": shadow_active_criterion_use,
            "shadow_active_threshold": float(shadow_active_threshold_use),
            "metrics": {},
        }
        if diagnose_truncation_mass:
            trunc = _compute_truncation_mass_profile(
                theta=theta0,
                n_wires=n_wires,
                depth=depth,
                entangler=entangler,
                rotation_pattern=rotation_pattern,
                tol_prop=shadow_tol_prop,
                k_local=k_local,
                prop_max_terms=shadow_prop_max_terms,
                prop_skip_disjoint=shadow_prop_skip_disjoint,
                use_single_pauli_cache=shadow_use_cache,
                prop_n_workers=shadow_prop_n_workers,
            )
            mass = np.asarray(trunc["per_param"], dtype=float)
            per_layer = np.zeros((depth,), dtype=float)
            if params_per_layer > 0:
                for layer in range(depth):
                    a = layer * params_per_layer
                    b = a + params_per_layer
                    per_layer[layer] = float(np.mean(mass[a:b])) if b <= mass.shape[0] else float("nan")
            diagnostics_payload["truncation_mass"] = {
                "k_local": trunc["k_local"],
                "method": trunc["method"],
                "mean": float(np.mean(mass)) if mass.size > 0 else float("nan"),
                "per_param": mass.tolist(),
                "per_layer": per_layer.tolist(),
            }
    if verbose:
        print(
            f"[run] n_wires={n_wires} depth={depth} steps={steps} step_scale={step_scale}  entangler={entangler} "
            f"shots={shadow_shots} k_local={k_local} k_local_sym={k_local_sym_eff} "
            f"H={hamiltonian_type} "
            f"grouping={hamiltonian_grouping} "
            f"blockdiag_mode={blockdiag_mode} "
            f"blockdiag_grouping={blockdiag_commuting_axes_grouping} "
            f"energy_shots={energy_shots} blockdiag_tensor_shots={blockdiag_tensor_shots} "
            f"rng_shots={rng_shots} "
            f"ridge={qng_ridge:.3e} cache={shadow_use_cache} "
            f"prop_mode={shadow_prop_k_local_mode}/{shadow_propagation_mode} "
            f"psd={shadow_psd_mode if shadow_psd_clip else 'off'} "
            f"guard={'on' if shadow_guard_enable else 'off'} "
            f"guard_cond_max={shadow_guard_cond_max:.3e} "
            f"guard_lmin_reg={shadow_guard_min_lam_reg:.3e} "
            f"lr_inactive={lr_shadow_inactive_use:.3e} "
            f"lightcone_pairs={shadow_use_lightcone_pairs} "
            f"support_pairs={shadow_use_support_pairs} "
            f"objective_pairs={shadow_use_objective_pairs} "
            f"support_pair_refresh_every={int(shadow_support_pair_refresh_every)} "
            f"support_window_mode={shadow_support_window_mode} "
            f"lightcone_mode={shadow_lightcone_mode} "
            f"inactive_lr_mode={shadow_inactive_lr_mode} "
            f"vec_cache={shadow_use_vector_cache} "
            f"vec_cache_sym={shadow_use_vector_cache_sym} "
            f"feature_dtype={shadow_feature_dtype} "
            f"tol_prop={shadow_tol_prop} "
            f"active_criterion={shadow_active_criterion_use} "
            f"active_threshold={shadow_active_threshold_use:g} "
            f"diag_mask_mass={diagnose_mask_retained_mass} "
            f"diag_mask_every={int(diagnose_mask_every)} "
            f"step_scale_rng={step_scale_rng_use} "
            f"metrics={metrics}"
        )
    
    for metric in metrics:
        theta_np = theta0.copy()
        energies = []
        shots_hist: List[int] = []
        metric_diag: Optional[Dict[str, Any]] = None
        if diagnostics_payload is not None:
            metric_diag = {
                "grad_norm_per_layer": [],
            }
            if metric in ("shadow", "shadow_hybrid"):
                metric_diag["pair_density_total_per_iter"] = []
                metric_diag["pair_density_offdiag_per_iter"] = []
                metric_diag["pair_nnz_per_iter"] = []
                metric_diag["pair_nnz_offdiag_per_iter"] = []
                metric_diag["pair_degree_mean_offdiag_per_iter"] = []
                metric_diag["pair_degree_max_offdiag_per_iter"] = []
                metric_diag["eig_frac_neg_per_iter"] = []
                metric_diag["eig_neg_mass_ratio_per_iter"] = []
                metric_diag["eig_abs_lammin_over_ridge_per_iter"] = []
                metric_diag["eig_frac_neg_raw_per_iter"] = []
                metric_diag["eig_neg_mass_ratio_raw_per_iter"] = []
                metric_diag["eig_abs_lammin_over_ridge_raw_per_iter"] = []
                metric_diag["eig_min_raw_per_iter"] = []
                if metric == "shadow_hybrid":
                    metric_diag["pair_density_total_active_per_iter"] = []
                    metric_diag["pair_density_offdiag_active_per_iter"] = []
                    metric_diag["pair_nnz_active_per_iter"] = []
                    metric_diag["pair_nnz_offdiag_active_per_iter"] = []
                    metric_diag["pair_degree_mean_offdiag_active_per_iter"] = []
                    metric_diag["pair_degree_max_offdiag_active_per_iter"] = []
                if diagnose_mask_retained_mass:
                    metric_diag["mask_retained_mass_per_iter"] = []
                    metric_diag["mask_median_abs_on_per_iter"] = []
                    metric_diag["mask_median_abs_off_per_iter"] = []
            if metric in ("shadow_hybrid", "hybrid_ridge"):
                metric_diag["active_fraction_per_layer"] = []
                metric_diag["active_count"] = []
                metric_diag["inactive_count"] = []
                metric_diag["active_signal_per_param"] = []
                metric_diag["active_mask_per_param"] = []
                metric_diag["term_count_per_param"] = []
                metric_diag["support_size_per_param"] = []
                metric_diag["active_criterion"] = shadow_active_criterion_use
                metric_diag["active_threshold"] = float(shadow_active_threshold_use)
            if metric in (
                "exact",
                "blockdiag",
                "blockdiag_tensor",
                "shadow",
                "shadow_hybrid",
                "hybrid_ridge",
                "rng",
            ):
                metric_diag["diag_rel_exact_per_iter"] = []
                metric_diag["frob_rel_exact_per_iter"] = []
                metric_diag["cos_delta_exact_per_iter"] = []
                metric_diag["rel_action_exact_per_iter"] = []
                metric_diag["diag_rel_exact_raw_per_iter"] = []
                metric_diag["frob_rel_exact_raw_per_iter"] = []
        support_pair_mask_cached: Optional[np.ndarray] = None
        m = np.zeros_like(theta_np)
        v = np.zeros_like(theta_np)
        rng = np.random.default_rng(seed)
        if verbose:
            print(f"[metric={metric}] start")

        for it in range(steps):
            theta_train = pnp.array(theta_np, requires_grad=True)
            shot_count = 0
            with qml.Tracker(dev_energy) as tr_energy:
                energy = float(qnode_energy(theta_train))
                grad = grad_fn(theta_train)
            shot_count += _tracker_shots(tr_energy, energy_shots)
            grad_np = np.array(grad, dtype=float)
            grad_norm = float(np.linalg.norm(grad_np))
            if metric_diag is not None and diagnose_layer_stats:
                grad_layer_norms = _layerwise_l2_norms(
                    vec=grad_np,
                    depth=depth,
                    params_per_layer=params_per_layer,
                )
                metric_diag["grad_norm_per_layer"].append(grad_layer_norms.tolist())
            step_vec = np.zeros_like(theta_np)
            active_idx = np.array([], dtype=int)
            active_details = None
            pair_stats_it: Optional[Dict[str, float]] = None
            mask_mass_it = float("nan")
            mask_med_abs_on_it = float("nan")
            mask_med_abs_off_it = float("nan")
            step_scale_eff = float("nan")
            F_raw = None
            diag_info: Dict[str, float] = {
                "min_eig": float("nan"),
                "med_eig": float("nan"),
                "max_eig": float("nan"),
                "cond_reg": float("nan"),
                "eig_count": float("nan"),
                "n_neg": float("nan"),
                "frac_neg": float("nan"),
                "n_gt_ridge": float("nan"),
                "frac_gt_ridge": float("nan"),
                "eig_count_raw": float("nan"),
                "n_neg_raw": float("nan"),
                "frac_neg_raw": float("nan"),
                "n_gt_ridge_raw": float("nan"),
                "frac_gt_ridge_raw": float("nan"),
                "min_eig_raw": float("nan"),
                "neg_mass_ratio": float("nan"),
                "abs_lammin_over_ridge": float("nan"),
                "neg_mass_ratio_raw": float("nan"),
                "abs_lammin_over_ridge_raw": float("nan"),
                "diag_rel_exact": float("nan"),
                "frob_rel_exact": float("nan"),
                "cos_delta_exact": float("nan"),
                "rel_action_exact": float("nan"),
                "diag_rel_exact_raw": float("nan"),
                "frob_rel_exact_raw": float("nan"),
                "lam_min_reg": float("nan"),
                "fallback_active": float("nan"),
            }
            diag_suffix = ""

            if metric == "exact":
                F = np.array(qml.gradients.quantum_fisher(qnode_state)(theta_train), dtype=float)
                step_scale_eff = step_scale
                theta_np = qng_update(theta_np, grad_np, F, step_scale=step_scale, ridge=qng_ridge)
            elif metric == "blockdiag":
                F_full = np.array(qml.gradients.quantum_fisher(qnode_state)(theta_train), dtype=float)
                F = block_diag_from_full(F_full, blocks)
                step_scale_eff = step_scale_blockdiag_use
                if diagnose:
                    theta_np, step_vec, _, diag_info = qng_step_with_diagnostics(
                        theta_np,
                        grad_np,
                        F,
                        step_scale=step_scale_blockdiag_use,
                        ridge=qng_ridge,
                    )
                else:
                    theta_new = qng_update(
                        theta_np,
                        grad_np,
                        F,
                        step_scale=step_scale_blockdiag_use,
                        ridge=qng_ridge,
                    )
                    step_vec = theta_new - theta_np
                    theta_np = theta_new
            elif metric == "blockdiag_tensor":
                metric_dev = dev_state if blockdiag_tensor_shots is None else dev_blockdiag
                metric_qnode = qnode_state if blockdiag_tensor_shots is None else qnode_state_blockdiag
                with qml.Tracker(metric_dev):
                    F = 4.0 * np.array(
                        qml.metric_tensor(metric_qnode, approx="block-diag")(theta_train),
                        dtype=float,
                    )
               
                shot_count += _axiswise_blockdiag_shots(
                    blocks=blocks,
                    shots_per_axis=blockdiag_tensor_shots,
                )
                step_scale_eff = step_scale_blockdiag_tensor_use
                if diagnose:
                    theta_np, step_vec, _, diag_info = qng_step_with_diagnostics(
                        theta_np,
                        grad_np,
                        F,
                        step_scale=step_scale_blockdiag_tensor_use,
                        ridge=qng_ridge,
                    )
                else:
                    theta_new = qng_update(
                        theta_np,
                        grad_np,
                        F,
                        step_scale=step_scale_blockdiag_tensor_use,
                        ridge=qng_ridge,
                    )
                    step_vec = theta_new - theta_np
                    theta_np = theta_new
            elif metric == "hybrid_ridge":
                active_idx = active_indices_from_truncation(
                    np.array(theta_train, dtype=float),
                    n_wires=n_wires,
                    depth=depth,
                    entangler=entangler,
                    rotation_pattern=rotation_pattern,
                    tol_prop=shadow_tol_prop,
                    k_local=k_local,
                    prop_max_terms=shadow_prop_max_terms,
                    prop_skip_disjoint=shadow_prop_skip_disjoint,
                    prop_k_local_mode=shadow_prop_k_local_mode,
                    propagation_mode=shadow_propagation_mode,
                    support_window_mode=shadow_support_window_mode,
                    lightcone_mode=shadow_lightcone_mode,
                    use_single_pauli_cache=shadow_use_cache,
                )
                F = np.zeros((p, p), dtype=float)
                F_raw = np.array(F, copy=True) if diagnose_store_raw_F else None
                step_scale_eff = step_scale
                theta_np, step_vec, info_h = qng_update_active_sgd(
                    theta_np=theta_np,
                    grad_np=grad_np,
                    F=F,
                    active_idx=active_idx,
                    step_scale=step_scale,
                    ridge=qng_ridge,
                    lr_inactive=lr_shadow_inactive_use,
                    guard_enable=shadow_guard_enable,
                    guard_cond_max=shadow_guard_cond_max,
                    guard_min_lam_reg=shadow_guard_min_lam_reg,
                    guard_fallback_lr_active=shadow_guard_fallback_lr_active,
                )
                diag_info["min_eig"] = info_h["min_eig"]
                diag_info["med_eig"] = info_h["med_eig"]
                diag_info["max_eig"] = info_h["max_eig"]
                diag_info["cond_reg"] = info_h["cond_reg"]
                diag_info["eig_count"] = info_h["eig_count"]
                diag_info["n_neg"] = info_h["n_neg"]
                diag_info["frac_neg"] = info_h["frac_neg"]
                diag_info["n_gt_ridge"] = info_h["n_gt_ridge"]
                diag_info["frac_gt_ridge"] = info_h["frac_gt_ridge"]
                diag_info["neg_mass_ratio"] = info_h["neg_mass_ratio"]
                diag_info["abs_lammin_over_ridge"] = info_h["abs_lammin_over_ridge"]
                diag_info["lam_min_reg"] = info_h["lam_min_reg"]
                diag_info["fallback_active"] = info_h["fallback_active"]
                diag_suffix += (
                    f" active={int(info_h['active_count'])}"
                    f" inactive={int(info_h['inactive_count'])}"
                )
                if info_h.get("fallback_active", 0.0) > 0.0:
                    diag_suffix += f" fallback={info_h.get('fallback_reason', 'yes')}"
                if metric_diag is not None:
                    metric_diag["eig_frac_neg_per_iter"].append(
                        float(diag_info.get("frac_neg", float("nan")))
                    )
                    metric_diag["eig_neg_mass_ratio_per_iter"].append(
                        float(diag_info["neg_mass_ratio"])
                    )
                    metric_diag["eig_abs_lammin_over_ridge_per_iter"].append(
                        float(diag_info["abs_lammin_over_ridge"])
                    )
                    metric_diag["eig_frac_neg_raw_per_iter"].append(
                        float(diag_info.get("frac_neg_raw", float("nan")))
                    )
                    metric_diag["eig_neg_mass_ratio_raw_per_iter"].append(
                        float(diag_info.get("neg_mass_ratio_raw", float("nan")))
                    )
                    metric_diag["eig_abs_lammin_over_ridge_raw_per_iter"].append(
                        float(diag_info.get("abs_lammin_over_ridge_raw", float("nan")))
                    )
                    metric_diag["eig_min_raw_per_iter"].append(
                        float(diag_info.get("min_eig_raw", float("nan")))
                    )
                if metric_diag is not None and diagnose_layer_stats:
                    active_layer_frac = _layerwise_active_fraction(
                        active_idx=active_idx,
                        depth=depth,
                        params_per_layer=params_per_layer,
                    )
                    metric_diag["active_fraction_per_layer"].append(active_layer_frac.tolist())
                    metric_diag["active_count"].append(int(info_h["active_count"]))
                    metric_diag["inactive_count"].append(int(info_h["inactive_count"]))
            elif metric in ("shadow", "shadow_hybrid"):
                seed_step = seed + it
                shadow_mode_use = shadow_mode
                if (
                    shadow_mode_use == "native"
                    and isinstance(dev_name, str)
                    and dev_name.startswith("lightning")
                ):
                    warnings.warn(
                        "shadow_mode='native' is not supported on lightning devices "
                        "with finite shots; falling back to shadow_mode='manual'.",
                        UserWarning,
                        stacklevel=2,
                    )
                    shadow_mode_use = "manual"
                bits, recipes = collect_shadows(
                    np.array(theta_train, dtype=float),
                    dev_name=dev_name,
                    n_wires=n_wires,
                    depth=depth,
                    Nshots=shadow_shots,
                    entangler=entangler,
                    rotation_pattern=rotation_pattern,
                    seed=seed_step,
                    mode=shadow_mode_use,
                )
                shot_count += int(shadow_shots)
                if metric in ("shadow", "shadow_hybrid"):
                    collect_active_details = bool(
                        metric == "shadow_hybrid"
                        and metric_diag is not None
                        and diagnose_layer_stats
                    )
                    collect_pair_stats = bool((metric_diag is not None) or verbose)
                    pair_mask_for_call = precomputed_shadow_pair_mask
                    if shadow_use_support_pairs:
                        if int(shadow_support_pair_refresh_every) <= 1:
                            pair_mask_for_call = None
                        else:
                            if (
                                support_pair_mask_cached is None
                                or (it % int(shadow_support_pair_refresh_every) == 0)
                            ):
                                support_pair_mask_cached = _build_support_pair_mask_for_theta(
                                    theta=np.array(theta_train, dtype=float),
                                    n_wires=n_wires,
                                    depth=depth,
                                    entangler=entangler,
                                    rotation_pattern=rotation_pattern,
                                    tol_prop=shadow_tol_prop,
                                    k_local=k_local,
                                    pair_window=shadow_pair_window,
                                    use_lightcone_pairs=shadow_use_lightcone_pairs,
                                    lightcone_mode=shadow_lightcone_mode,
                                    support_window_mode=shadow_support_window_mode,
                                    prop_max_terms=shadow_prop_max_terms,
                                    prop_skip_disjoint=shadow_prop_skip_disjoint,
                                    prop_k_local_mode=shadow_prop_k_local_mode,
                                    propagation_mode=shadow_propagation_mode,
                                    use_single_pauli_cache=shadow_use_cache,
                                    prop_n_workers=shadow_prop_n_workers,
                                    use_objective_pairs=shadow_use_objective_pairs,
                                    objective_term_masks=objective_term_masks,
                                )
                            pair_mask_for_call = support_pair_mask_cached
                    est_out = estimate_qfim_exactprop_ustat(
                        np.array(theta_train, dtype=float),
                        bits,
                        recipes,
                        n_wires,
                        depth,
                        entangler=entangler,
                        rotation_pattern=rotation_pattern,
                        ridge=0.0,
                        tol_prop=shadow_tol_prop,
                        k_local=k_local,
                        k_local_sym=k_local_sym_eff,
                        use_mom=shadow_use_mom,
                        mom_blocks=shadow_mom_blocks,
                        pair_window=shadow_pair_window,
                        use_lightcone_pairs=shadow_use_lightcone_pairs,
                        use_support_pairs=shadow_use_support_pairs,
                        support_window_mode=shadow_support_window_mode,
                        lightcone_mode=shadow_lightcone_mode,
                        use_vectorized_shadow=shadow_vectorized,
                        use_vector_cache=shadow_use_vector_cache,
                        use_vector_cache_sym=shadow_use_vector_cache_sym,
                        feature_dtype=shadow_feature_dtype,
                        prop_max_terms=shadow_prop_max_terms,
                        prop_skip_disjoint=shadow_prop_skip_disjoint,
                        prop_k_local_mode=shadow_prop_k_local_mode,
                        propagation_mode=shadow_propagation_mode,
                        precomputed_pair_mask=pair_mask_for_call,
                        use_single_pauli_cache=shadow_use_cache,
                        prop_n_workers=shadow_prop_n_workers,
                        use_objective_pairs=shadow_use_objective_pairs,
                        objective_term_masks=objective_term_masks,
                        return_active_indices=(metric == "shadow_hybrid"),
                        return_active_details=collect_active_details,
                        return_pair_mask_stats=collect_pair_stats,
                        active_criterion=shadow_active_criterion_use,
                        active_threshold=shadow_active_threshold_use,
                    )
                    if metric == "shadow_hybrid":
                        if collect_active_details and collect_pair_stats:
                            F, active_idx, active_details, pair_stats = est_out
                        elif collect_active_details:
                            F, active_idx, active_details = est_out
                            pair_stats = None
                        elif collect_pair_stats:
                            F, active_idx, pair_stats = est_out
                            active_details = None
                        else:
                            F, active_idx = est_out
                            active_details = None
                            pair_stats = None
                    else:
                        if collect_pair_stats:
                            F, pair_stats = est_out
                        else:
                            F = est_out
                            pair_stats = None
                    pair_stats_it = pair_stats
                    if metric_diag is not None and pair_stats is not None:
                        metric_diag["pair_density_total_per_iter"].append(pair_stats["pair_density_total"])
                        metric_diag["pair_density_offdiag_per_iter"].append(pair_stats["pair_density_offdiag"])
                        metric_diag["pair_nnz_per_iter"].append(int(pair_stats["pair_nnz"]))
                        metric_diag["pair_nnz_offdiag_per_iter"].append(int(pair_stats["pair_nnz_offdiag"]))
                        metric_diag["pair_degree_mean_offdiag_per_iter"].append(
                            float(pair_stats["pair_degree_mean_offdiag"])
                        )
                        metric_diag["pair_degree_max_offdiag_per_iter"].append(
                            float(pair_stats["pair_degree_max_offdiag"])
                        )
                        if "pair_density_total_active" in pair_stats:
                            metric_diag["pair_density_total_active_per_iter"].append(
                                float(pair_stats["pair_density_total_active"])
                            )
                            metric_diag["pair_density_offdiag_active_per_iter"].append(
                                float(pair_stats["pair_density_offdiag_active"])
                            )
                            metric_diag["pair_nnz_active_per_iter"].append(
                                int(pair_stats["pair_nnz_active"])
                            )
                            metric_diag["pair_nnz_offdiag_active_per_iter"].append(
                                int(pair_stats["pair_nnz_offdiag_active"])
                            )
                            metric_diag["pair_degree_mean_offdiag_active_per_iter"].append(
                                float(pair_stats["pair_degree_mean_offdiag_active"])
                            )
                            metric_diag["pair_degree_max_offdiag_active_per_iter"].append(
                                float(pair_stats["pair_degree_max_offdiag_active"])
                            )
                    if (
                        diagnose_mask_retained_mass
                        and shadow_use_support_pairs
                        and (it % int(diagnose_mask_every) == 0)
                    ):
                        theta_now = np.array(theta_train, dtype=float)
                        if pair_mask_for_call is not None:
                            mask_for_mass = np.asarray(pair_mask_for_call, dtype=bool)
                        else:
                            mask_for_mass = _build_support_pair_mask_for_theta(
                                theta=theta_now,
                                n_wires=n_wires,
                                depth=depth,
                                entangler=entangler,
                                rotation_pattern=rotation_pattern,
                                tol_prop=shadow_tol_prop,
                                k_local=k_local,
                                pair_window=shadow_pair_window,
                                use_lightcone_pairs=shadow_use_lightcone_pairs,
                                lightcone_mode=shadow_lightcone_mode,
                                support_window_mode=shadow_support_window_mode,
                                prop_max_terms=shadow_prop_max_terms,
                                prop_skip_disjoint=shadow_prop_skip_disjoint,
                                prop_k_local_mode=shadow_prop_k_local_mode,
                                propagation_mode=shadow_propagation_mode,
                                use_single_pauli_cache=shadow_use_cache,
                                prop_n_workers=shadow_prop_n_workers,
                                use_objective_pairs=shadow_use_objective_pairs,
                                objective_term_masks=objective_term_masks,
                            )
                        F_dense = estimate_qfim_exactprop_ustat(
                            theta_now,
                            bits,
                            recipes,
                            n_wires,
                            depth,
                            entangler=entangler,
                            rotation_pattern=rotation_pattern,
                            ridge=0.0,
                            tol_prop=shadow_tol_prop,
                            k_local=k_local,
                            k_local_sym=k_local_sym_eff,
                            use_mom=shadow_use_mom,
                            mom_blocks=shadow_mom_blocks,
                            pair_window=None,
                            use_lightcone_pairs=False,
                            use_support_pairs=False,
                            support_window_mode=shadow_support_window_mode,
                            lightcone_mode=shadow_lightcone_mode,
                            use_vectorized_shadow=shadow_vectorized,
                            use_vector_cache=shadow_use_vector_cache,
                            use_vector_cache_sym=shadow_use_vector_cache_sym,
                            feature_dtype=shadow_feature_dtype,
                            prop_max_terms=shadow_prop_max_terms,
                            prop_skip_disjoint=shadow_prop_skip_disjoint,
                            prop_k_local_mode=shadow_prop_k_local_mode,
                            propagation_mode=shadow_propagation_mode,
                            precomputed_pair_mask=None,
                            use_single_pauli_cache=shadow_use_cache,
                            prop_n_workers=shadow_prop_n_workers,
                            use_objective_pairs=False,
                            objective_term_masks=None,
                            return_active_indices=False,
                            return_active_details=False,
                            return_pair_mask_stats=False,
                            active_criterion=shadow_active_criterion_use,
                            active_threshold=shadow_active_threshold_use,
                        )
                        Fsq = np.square(np.asarray(F_dense, dtype=float))
                        den_mass = float(np.sum(Fsq))
                        if den_mass > 0.0:
                            num_mass = float(np.sum(Fsq[mask_for_mass]))
                            mask_mass_it = float(num_mass / den_mass)
                        absF = np.abs(np.asarray(F_dense, dtype=float))
                        on_vals = absF[mask_for_mass]
                        off_vals = absF[~mask_for_mass]
                        mask_med_abs_on_it = float(np.median(on_vals)) if on_vals.size > 0 else float("nan")
                        mask_med_abs_off_it = float(np.median(off_vals)) if off_vals.size > 0 else float("nan")
                        if metric_diag is not None:
                            metric_diag["mask_retained_mass_per_iter"].append(mask_mass_it)
                            metric_diag["mask_median_abs_on_per_iter"].append(mask_med_abs_on_it)
                            metric_diag["mask_median_abs_off_per_iter"].append(mask_med_abs_off_it)
                F_raw = np.array(F, copy=True) if diagnose_store_raw_F else None
                step_scale_eff = step_scale
                if metric == "shadow_hybrid":
                    if diagnose:
                        Fa_raw = _sym(F[np.ix_(active_idx, active_idx)]) if active_idx.size > 0 else np.zeros((0, 0))
                        wa_raw = np.linalg.eigvalsh(Fa_raw) if active_idx.size > 0 else np.array([])
                        if wa_raw.size > 0:
                            min_eig_raw = float(np.min(wa_raw))
                            n_neg_raw = float(np.sum(wa_raw < 0.0))
                            n_gt1_raw = float(np.sum(wa_raw > qng_ridge))
                            abs_sum_raw = float(np.sum(np.abs(wa_raw)))
                            neg_mass_ratio_raw = (
                                float(np.sum(np.abs(wa_raw[wa_raw < 0.0])) / abs_sum_raw)
                                if abs_sum_raw > 0.0
                                else float("nan")
                            )
                            diag_info["eig_count_raw"] = float(wa_raw.size)
                            diag_info["min_eig_raw"] = min_eig_raw
                            diag_info["n_neg_raw"] = n_neg_raw
                            diag_info["frac_neg_raw"] = float(n_neg_raw / max(wa_raw.size, 1))
                            diag_info["n_gt_ridge_raw"] = n_gt1_raw
                            diag_info["frac_gt_ridge_raw"] = float(n_gt1_raw / max(wa_raw.size, 1))
                            diag_info["neg_mass_ratio_raw"] = neg_mass_ratio_raw
                            diag_info["abs_lammin_over_ridge_raw"] = (
                                float(abs(min_eig_raw) / qng_ridge) if qng_ridge > 0.0 else float("nan")
                            )
                    F_use = F
                    if shadow_psd_clip:
                        if shadow_psd_mode == "local":
                            F_use = project_psd_active_block(F_use, active_idx=active_idx, eps=shadow_psd_eps)
                        else:
                            F_use = project_psd(F_use, eps=shadow_psd_eps)
                    theta_np, step_vec, info_h = qng_update_active_sgd(
                        theta_np=theta_np,
                        grad_np=grad_np,
                        F=F_use,
                        active_idx=active_idx,
                        step_scale=step_scale,
                        ridge=qng_ridge,
                        lr_inactive=lr_shadow_inactive_use,
                        guard_enable=shadow_guard_enable,
                        guard_cond_max=shadow_guard_cond_max,
                        guard_min_lam_reg=shadow_guard_min_lam_reg,
                        guard_fallback_lr_active=shadow_guard_fallback_lr_active,
                    )
                    diag_info["min_eig"] = info_h["min_eig"]
                    diag_info["med_eig"] = info_h["med_eig"]
                    diag_info["max_eig"] = info_h["max_eig"]
                    diag_info["cond_reg"] = info_h["cond_reg"]
                    diag_info["eig_count"] = info_h["eig_count"]
                    diag_info["n_neg"] = info_h["n_neg"]
                    diag_info["frac_neg"] = info_h["frac_neg"]
                    diag_info["n_gt_ridge"] = info_h["n_gt_ridge"]
                    diag_info["frac_gt_ridge"] = info_h["frac_gt_ridge"]
                    diag_info["neg_mass_ratio"] = info_h["neg_mass_ratio"]
                    diag_info["abs_lammin_over_ridge"] = info_h["abs_lammin_over_ridge"]
                    diag_info["lam_min_reg"] = info_h["lam_min_reg"]
                    diag_info["fallback_active"] = info_h["fallback_active"]
                    diag_suffix += (
                        f" active={int(info_h['active_count'])}"
                        f" inactive={int(info_h['inactive_count'])}"
                    )
                    if info_h.get("fallback_active", 0.0) > 0.0:
                        diag_suffix += f" fallback={info_h.get('fallback_reason', 'yes')}"
                    if metric_diag is not None:
                        metric_diag["eig_frac_neg_per_iter"].append(
                            float(diag_info.get("frac_neg", float("nan")))
                        )
                        metric_diag["eig_neg_mass_ratio_per_iter"].append(
                            float(diag_info["neg_mass_ratio"])
                        )
                        metric_diag["eig_abs_lammin_over_ridge_per_iter"].append(
                            float(diag_info["abs_lammin_over_ridge"])
                        )
                        metric_diag["eig_frac_neg_raw_per_iter"].append(
                            float(diag_info.get("frac_neg_raw", float("nan")))
                        )
                        metric_diag["eig_neg_mass_ratio_raw_per_iter"].append(
                            float(diag_info.get("neg_mass_ratio_raw", float("nan")))
                        )
                        metric_diag["eig_abs_lammin_over_ridge_raw_per_iter"].append(
                            float(diag_info.get("abs_lammin_over_ridge_raw", float("nan")))
                        )
                        metric_diag["eig_min_raw_per_iter"].append(
                            float(diag_info.get("min_eig_raw", float("nan")))
                        )
                    if metric_diag is not None and diagnose_layer_stats:
                        active_layer_frac = _layerwise_active_fraction(
                            active_idx=active_idx,
                            depth=depth,
                            params_per_layer=params_per_layer,
                        )
                        metric_diag["active_fraction_per_layer"].append(active_layer_frac.tolist())
                        metric_diag["active_count"].append(int(info_h["active_count"]))
                        metric_diag["inactive_count"].append(int(info_h["inactive_count"]))
                        if active_details is not None:
                            metric_diag["active_signal_per_param"].append(
                                np.asarray(active_details["active_signal"], dtype=float).tolist()
                            )
                            metric_diag["active_mask_per_param"].append(
                                np.asarray(active_details["active_mask"], dtype=int).tolist()
                            )
                            metric_diag["term_count_per_param"].append(
                                np.asarray(active_details["term_count"], dtype=int).tolist()
                            )
                            metric_diag["support_size_per_param"].append(
                                np.asarray(active_details["support_size"], dtype=int).tolist()
                            )
                elif diagnose:
                    if shadow_psd_clip:
                        F = project_psd(F, eps=shadow_psd_eps)
                    theta_np, step_vec, delta_hat, diag_info = qng_step_with_diagnostics(
                        theta_np, grad_np, F, step_scale=step_scale, ridge=qng_ridge
                    )
                else:
                    if shadow_psd_clip:
                        F = project_psd(F, eps=shadow_psd_eps)
                    theta_new = qng_update(theta_np, grad_np, F, step_scale=step_scale, ridge=qng_ridge)
                    step_vec = theta_new - theta_np
                    theta_np = theta_new

                if diagnose_shadow_vs_exact and (it % diagnose_every == 0) and metric in (
                    "exact",
                    "blockdiag",
                    "blockdiag_tensor",
                    "shadow",
                    "shadow_hybrid",
                    "hybrid_ridge",
                    "rng",
                ):
                    F_exact_full = np.array(qml.gradients.quantum_fisher(qnode_state)(theta_train), dtype=float)
                    if metric in ("shadow_hybrid", "hybrid_ridge"):
                        if active_idx.size > 0:
                            F_cmp = _sym(F[np.ix_(active_idx, active_idx)])
                            F_exact_cmp = _sym(F_exact_full[np.ix_(active_idx, active_idx)])
                            F_exact_reg = F_exact_cmp + qng_ridge * np.eye(F_exact_cmp.shape[0])
                            delta_exact = np.linalg.solve(F_exact_reg, grad_np[active_idx])
                            
                            delta_used = -step_vec[active_idx] / max(step_scale, 1e-12)
                            drel = diag_rel_error(F_cmp, F_exact_cmp)
                            frel = frob_rel_error(F_cmp, F_exact_cmp)
                            cosd = cos_alignment(delta_used, delta_exact)
                            acterr = rel_action_error(delta_used, delta_exact)
                            diag_info["diag_rel_exact"] = float(drel)
                            diag_info["frob_rel_exact"] = float(frel)
                            diag_info["cos_delta_exact"] = float(cosd)
                            diag_info["rel_action_exact"] = float(acterr)
                            diag_suffix += (
                                f" diag_rel={_fmt(drel)} frob_rel={_fmt(frel)} "
                                f"cos_d={_fmt(cosd)} act_err={_fmt(acterr)}"
                            )
                            if diagnose_store_raw_F and F_raw is not None:
                                F_raw_cmp = _sym(F_raw[np.ix_(active_idx, active_idx)])
                                drel_raw = diag_rel_error(F_raw_cmp, F_exact_cmp)
                                frel_raw = frob_rel_error(F_raw_cmp, F_exact_cmp)
                                diag_info["diag_rel_exact_raw"] = float(drel_raw)
                                diag_info["frob_rel_exact_raw"] = float(frel_raw)
                                diag_suffix += (
                                    f" raw_diag_rel={_fmt(drel_raw)}"
                                    f" raw_frob_rel={_fmt(frel_raw)}"
                                )
                    else:
                        F_exact_reg = _sym(F_exact_full) + qng_ridge * np.eye(F_exact_full.shape[0])
                        delta_exact = np.linalg.solve(F_exact_reg, grad_np)
                        drel = diag_rel_error(F, F_exact_full)
                        frel = frob_rel_error(F, F_exact_full)
                        delta_used = delta_hat if diagnose else (-step_vec / max(step_scale, 1e-12))
                        cosd = cos_alignment(delta_used, delta_exact)
                        acterr = rel_action_error(
                            delta_used,
                            delta_exact,
                        )
                        diag_info["diag_rel_exact"] = float(drel)
                        diag_info["frob_rel_exact"] = float(frel)
                        diag_info["cos_delta_exact"] = float(cosd)
                        diag_info["rel_action_exact"] = float(acterr)
                        diag_suffix += (
                            f" diag_rel={_fmt(drel)} frob_rel={_fmt(frel)} "
                            f"cos_d={_fmt(cosd)} act_err={_fmt(acterr)}"
                        )
                        if diagnose_store_raw_F and F_raw is not None:
                            drel_raw = diag_rel_error(F_raw, F_exact_full)
                            frel_raw = frob_rel_error(F_raw, F_exact_full)
                            diag_info["diag_rel_exact_raw"] = float(drel_raw)
                            diag_info["frob_rel_exact_raw"] = float(frel_raw)
                            diag_suffix += (
                                f" raw_diag_rel={_fmt(drel_raw)}"
                                f" raw_frob_rel={_fmt(frel_raw)}"
                            )
                if metric_diag is not None and metric in (
                    "exact",
                    "blockdiag",
                    "blockdiag_tensor",
                    "shadow",
                    "shadow_hybrid",
                    "hybrid_ridge",
                    "rng",
                ):
                    metric_diag["diag_rel_exact_per_iter"].append(
                        float(diag_info.get("diag_rel_exact", float("nan")))
                    )
                    metric_diag["frob_rel_exact_per_iter"].append(
                        float(diag_info.get("frob_rel_exact", float("nan")))
                    )
                    metric_diag["cos_delta_exact_per_iter"].append(
                        float(diag_info.get("cos_delta_exact", float("nan")))
                    )
                    metric_diag["rel_action_exact_per_iter"].append(
                        float(diag_info.get("rel_action_exact", float("nan")))
                    )
                    metric_diag["diag_rel_exact_raw_per_iter"].append(
                        float(diag_info.get("diag_rel_exact_raw", float("nan")))
                    )
                    metric_diag["frob_rel_exact_raw_per_iter"].append(
                        float(diag_info.get("frob_rel_exact_raw", float("nan")))
                    )
            elif metric == "rng":
                if rng_basis == "random":
                    basis_params = rng.uniform(
                        0.0,
                        2.0 * np.pi,
                        size=(rng_basis_layers * n_wires * len(rng_single_qubit_gates),),
                    ).astype(float)
                    with qml.Tracker(dev_probs) as tr_probs:
                        probs = qnode_probs_random(theta_train, basis_params)
                        jac = jac_fn_random(theta_train, basis_params)
                    shot_count += _tracker_shots(tr_probs, rng_shots)
                else:
                    if rng_basis == "x":
                        recipes_row = np.zeros((n_wires,), dtype=np.int8)
                    elif rng_basis == "y":
                        recipes_row = np.ones((n_wires,), dtype=np.int8)
                    elif rng_basis == "z":
                        recipes_row = np.full((n_wires,), 2, dtype=np.int8)
                    elif rng_basis == "random_pauli":
                        recipes_row = rng.integers(0, 3, size=(n_wires,), dtype=np.int8)
                    else:
                        raise ValueError("rng_basis must be 'random', 'random_pauli', 'x', 'y', or 'z'.")

                    with qml.Tracker(dev_probs) as tr_probs:
                        probs = qnode_probs(theta_train, recipes_row)
                        jac = jac_fn(theta_train, recipes_row)
                    shot_count += _tracker_shots(tr_probs, rng_shots)
                probs_np = np.array(probs, dtype=float)
                jac_np = np.array(jac, dtype=float)
                F = cfim_from_probs_jac(probs_np, jac_np, eps=rng_prob_eps)
                step_scale_eff = step_scale_rng_use
                if diagnose:
                    theta_np, step_vec, _, diag_info = qng_step_with_diagnostics(
                        theta_np, grad_np, F, step_scale=step_scale_rng_use, ridge=qng_ridge
                    )
                else:
                    theta_new = qng_update(
                        theta_np,
                        grad_np,
                        F,
                        step_scale=step_scale_rng_use,
                        ridge=qng_ridge,
                    )
                    step_vec = theta_new - theta_np
                    theta_np = theta_new
            elif metric == "sgd":
                step_vec = -lr_sgd * grad_np
                theta_np = theta_np + step_vec
            elif metric == "ridge_sgd":
                assert lr_ridge_sgd_use is not None
                step_vec = -lr_ridge_sgd_use * grad_np
                theta_np = theta_np + step_vec
            else:  # adam
                m = adam_b1 * m + (1.0 - adam_b1) * grad_np
                v = adam_b2 * v + (1.0 - adam_b2) * (grad_np**2)
                t_adam = it + 1
                m_hat = m / (1.0 - (adam_b1**t_adam))
                v_hat = v / (1.0 - (adam_b2**t_adam))
                step_vec = -lr_adam * m_hat / (np.sqrt(v_hat) + adam_eps)
                theta_np = theta_np + step_vec

            if diagnose and metric in ("exact", "blockdiag", "blockdiag_tensor", "shadow", "shadow_hybrid", "hybrid_ridge", "rng"):
                step_norm = float(np.linalg.norm(step_vec))
            else:
                step_norm = float(np.linalg.norm(step_vec))

            if verbose and ((it % progress_every == 0) or (it == steps - 1)):
                if metric in ("blockdiag", "blockdiag_tensor", "shadow", "shadow_hybrid", "hybrid_ridge", "rng"):
                    rt = ridge_takeover_stats(
                        step_vec=step_vec,
                        grad_np=grad_np,
                        step_scale_eff=step_scale_eff,
                        ridge=qng_ridge,
                        max_eig=diag_info["max_eig"],
                        med_eig=diag_info["med_eig"],
                    )
                    diag_suffix += (
                        f" r={_fmt(rt['r_rel'])}"
                        f" cos_r={_fmt(rt['cos_ridge'])}"
                        f" max/r={_fmt(rt['snr_max'])}"
                        f" med/r={_fmt(rt['snr_med'])}"
                    )
                    frac_gt = diag_info.get("frac_gt_ridge", float("nan"))
                    if np.isfinite(frac_gt):
                        eig_count = int(diag_info.get("eig_count", float("nan")))
                        n_neg = int(diag_info.get("n_neg", float("nan")))
                        frac_neg = diag_info.get("frac_neg", float("nan"))
                        n_gt = int(diag_info.get("n_gt_ridge", float("nan")))
                        diag_suffix += (
                            f" neg={n_neg}/{eig_count}"
                            f" frac_neg={_fmt(frac_neg)}"
                            f" "
                            f" gt1={n_gt}/{eig_count}"
                            f" frac_gt1={_fmt(frac_gt)}"
                        )
                    neg_mass = diag_info.get("neg_mass_ratio", float("nan"))
                    lammin_over_ridge = diag_info.get("abs_lammin_over_ridge", float("nan"))
                    if np.isfinite(neg_mass):
                        diag_suffix += f" neg_mass={_fmt(neg_mass)}"
                    if np.isfinite(lammin_over_ridge):
                        diag_suffix += f" lmin/ridge={_fmt(lammin_over_ridge)}"
                    lam_min_reg_val = diag_info.get("lam_min_reg", float("nan"))
                    if np.isfinite(lam_min_reg_val):
                        diag_suffix += f" lmin_reg={_fmt(lam_min_reg_val)}"
                    frac_gt_raw = diag_info.get("frac_gt_ridge_raw", float("nan"))
                    if np.isfinite(frac_gt_raw):
                        eig_count_raw = int(diag_info.get("eig_count_raw", float("nan")))
                        n_neg_raw = int(diag_info.get("n_neg_raw", float("nan")))
                        frac_neg_raw = diag_info.get("frac_neg_raw", float("nan"))
                        n_gt_raw = int(diag_info.get("n_gt_ridge_raw", float("nan")))
                        diag_suffix += (
                            f" raw_neg={n_neg_raw}/{eig_count_raw}"
                            f" raw_frac_neg={_fmt(frac_neg_raw)}"
                            f" "
                            f" raw_gt1={n_gt_raw}/{eig_count_raw}"
                            f" raw_frac_gt1={_fmt(frac_gt_raw)}"
                        )
                    neg_mass_raw = diag_info.get("neg_mass_ratio_raw", float("nan"))
                    lammin_over_ridge_raw = diag_info.get("abs_lammin_over_ridge_raw", float("nan"))
                    if np.isfinite(neg_mass_raw):
                        diag_suffix += f" raw_neg_mass={_fmt(neg_mass_raw)}"
                    if np.isfinite(lammin_over_ridge_raw):
                        diag_suffix += f" raw_lmin/ridge={_fmt(lammin_over_ridge_raw)}"
                    if pair_stats_it is not None:
                        diag_suffix += (
                            f" pair_rho={_fmt(float(pair_stats_it['pair_density_total']))}"
                            f" pair_rho_off={_fmt(float(pair_stats_it['pair_density_offdiag']))}"
                            f" pair_nnz={int(pair_stats_it['pair_nnz'])}"
                            f" pair_deg_max={_fmt(float(pair_stats_it['pair_degree_max_offdiag']))}"
                        )
                        if "pair_density_total_active" in pair_stats_it:
                            diag_suffix += (
                                f" pair_rho_A={_fmt(float(pair_stats_it['pair_density_total_active']))}"
                                f" pair_rho_off_A={_fmt(float(pair_stats_it['pair_density_offdiag_active']))}"
                                f" pair_nnz_A={int(pair_stats_it['pair_nnz_active'])}"
                                f" pair_deg_max_A={_fmt(float(pair_stats_it['pair_degree_max_offdiag_active']))}"
                            )
                    if np.isfinite(mask_mass_it):
                        diag_suffix += (
                            f" Rmask={_fmt(mask_mass_it)}"
                            f" med|F|_on={_fmt(mask_med_abs_on_it)}"
                            f" med|F|_off={_fmt(mask_med_abs_off_it)}"
                        )
                eig_label = "F_AA" if metric in ("shadow_hybrid", "hybrid_ridge") else "F"
                print(
                    f"[{metric} it={it + 1}/{steps}] "
                    f"E={energy:.8f} ||g||={_fmt(grad_norm)} ||step||={_fmt(step_norm)} "
                    f"minEig({eig_label})={_fmt(diag_info['min_eig'])} "
                    f"medEig({eig_label})={_fmt(diag_info['med_eig'])} "
                    f"maxEig({eig_label})={_fmt(diag_info['max_eig'])} "
                    f"cond({eig_label}+ridgeI)={_fmt(diag_info['cond_reg'])}{diag_suffix}"
                )

            energies.append(energy)
            shots_hist.append(int(shot_count))

        results[metric] = energies
        shot_counts[metric] = shots_hist
        if diagnostics_payload is not None and metric_diag is not None:
            diagnostics_payload["metrics"][metric] = metric_diag

    if return_shots and return_diagnostics:
        return results, shot_counts, diagnostics_payload
    if return_shots:
        return results, shot_counts
    if return_diagnostics:
        return results, diagnostics_payload
    return results


COMPACT_RUN_PRESETS: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "entangler": "chain",
        "rotation_pattern": ("Y", "Z"),
        "hamiltonian_type": "heisenberg",
        "hamiltonian_grouping": "qwc",
        "dev_name": "default.qubit",
        "energy_shots": 1024,
        "blockdiag_tensor_shots": 2048,
        "shadow_mode": "native",
        "shadow_use_mom": False,
        "shadow_mom_blocks": 10,
        "blockdiag_mode": "commuting_axes",
        "shadow_psd_clip": True,
        "shadow_psd_mode": "local",
        "shadow_lightcone_mode": "tight",
        "shadow_vectorized": True,
        "shadow_use_vector_cache": True,
        "shadow_use_vector_cache_sym": False,
        "shadow_feature_dtype": "float32",
        "shadow_tol_prop": 0.0,
        "shadow_propagation_mode": "in_propagation",
        "shadow_prop_k_local_mode": "kill",
        "shadow_use_cache": True,
        "shadow_use_support_pairs": True,
        "shadow_use_objective_pairs": False,
        "shadow_use_lightcone_pairs": False,
        "shadow_support_window_mode": "none",
        "shadow_support_pair_refresh_every": 1,
        "rng_shots": 2048,
        "rng_basis": "random",
        "rng_basis_layers": 2,
        "rng_single_qubit_gates": ("ry",),
        "rng_entanglement_gates": ("cz",),
        "rng_entanglement": "linear",
        "lr_sgd": 0.03,
        "lr_adam": 0.02,
        "include_shadow_hybrid": True,
        "include_ridge_sgd": False,
        "lr_shadow_inactive": 0.2,
        "shadow_inactive_lr_mode": "match_ridge",
        "verbose": True,
        "progress_every": 1,
        "diagnose": True,
        "diagnose_every": 1,
        "diagnose_shadow_vs_exact": False,
        "diagnose_store_raw_F": False,
    },
}


def get_compact_run_config(
    *,
    preset: str = "balanced",
    n_wires: int = 10,
    depth: int = 3,
    steps: int = 50,
    seed: int = 0,
    step_scale: float = 0.03,
    qng_ridge: float = 1e-1,
    hamiltonian_grouping: Optional[str] = None,
    shadow_shots: int = 10000,
    k_local: Optional[int] = 2,
    step_scale_blockdiag: Optional[float] = None,
    step_scale_blockdiag_tensor: Optional[float] = None,
    step_scale_rng: Optional[float] = None,
    lr_sgd: Optional[float] = None,
    lr_adam: Optional[float] = None,
    lr_ridge_sgd: Optional[float] = None,
    lr_shadow_inactive: Optional[float] = None,
    shadow_propagation_mode: Optional[str] = None,
    shadow_prop_k_local_mode: Optional[str] = None,
    shadow_prop_n_workers: Optional[int] = None,
    shadow_use_vector_cache: Optional[bool] = None,
    shadow_use_objective_pairs: Optional[bool] = None,
    shadow_use_vector_cache_sym: Optional[bool] = None,
    shadow_feature_dtype: Optional[str] = None,
    shadow_tol_prop: Optional[float] = None,
    shadow_active_criterion: Optional[str] = None,
    shadow_active_threshold: Optional[float] = None,
    shadow_guard_enable: Optional[bool] = None,
    shadow_guard_cond_max: Optional[float] = None,
    shadow_guard_min_lam_reg: Optional[float] = None,
    shadow_guard_fallback_lr_active: Optional[float] = None,
    diagnose_layer_stats: Optional[bool] = None,
    diagnose_truncation_mass: Optional[bool] = None,
    metrics: Tuple[str, ...] = ("blockdiag_tensor", "shadow_hybrid", "sgd", "adam"),
    return_shots: bool = False,
    return_diagnostics: bool = False,
    **advanced_overrides,
) -> Dict[str, Any]:
    """Build a compact run configuration with sane defaults and optional overrides."""
    if preset not in COMPACT_RUN_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available: {sorted(COMPACT_RUN_PRESETS.keys())}")
    cfg: Dict[str, Any] = dict(COMPACT_RUN_PRESETS[preset])
    cfg.update(
        {
            "n_wires": n_wires,
            "depth": depth,
            "steps": steps,
            "seed": seed,
            "step_scale": step_scale,
            "qng_ridge": qng_ridge,
            "shadow_shots": shadow_shots,
            "k_local": k_local,
            "metrics_override": tuple(metrics),
            "return_shots": return_shots,
            "return_diagnostics": return_diagnostics,
        }
    )
    if step_scale_blockdiag is not None:
        cfg["step_scale_blockdiag"] = step_scale_blockdiag
    if step_scale_blockdiag_tensor is not None:
        cfg["step_scale_blockdiag_tensor"] = step_scale_blockdiag_tensor
    if step_scale_rng is not None:
        cfg["step_scale_rng"] = step_scale_rng
    if lr_sgd is not None:
        cfg["lr_sgd"] = lr_sgd
    if lr_adam is not None:
        cfg["lr_adam"] = lr_adam
    if lr_ridge_sgd is not None:
        cfg["lr_ridge_sgd"] = lr_ridge_sgd
    if lr_shadow_inactive is not None:
        cfg["lr_shadow_inactive"] = lr_shadow_inactive
    if shadow_propagation_mode is not None:
        cfg["shadow_propagation_mode"] = shadow_propagation_mode
    if shadow_prop_k_local_mode is not None:
        cfg["shadow_prop_k_local_mode"] = shadow_prop_k_local_mode
    if shadow_prop_n_workers is not None:
        cfg["shadow_prop_n_workers"] = int(shadow_prop_n_workers)
    if shadow_use_vector_cache is not None:
        cfg["shadow_use_vector_cache"] = bool(shadow_use_vector_cache)
    if shadow_use_objective_pairs is not None:
        cfg["shadow_use_objective_pairs"] = bool(shadow_use_objective_pairs)
    if shadow_use_vector_cache_sym is not None:
        cfg["shadow_use_vector_cache_sym"] = bool(shadow_use_vector_cache_sym)
    if shadow_feature_dtype is not None:
        cfg["shadow_feature_dtype"] = str(shadow_feature_dtype)
    if shadow_tol_prop is not None:
        cfg["shadow_tol_prop"] = float(shadow_tol_prop)
    if shadow_active_criterion is not None:
        cfg["shadow_active_criterion"] = str(shadow_active_criterion)
    if shadow_active_threshold is not None:
        cfg["shadow_active_threshold"] = float(shadow_active_threshold)
    if shadow_guard_enable is not None:
        cfg["shadow_guard_enable"] = bool(shadow_guard_enable)
    if shadow_guard_cond_max is not None:
        cfg["shadow_guard_cond_max"] = float(shadow_guard_cond_max)
    if shadow_guard_min_lam_reg is not None:
        cfg["shadow_guard_min_lam_reg"] = float(shadow_guard_min_lam_reg)
    if shadow_guard_fallback_lr_active is not None:
        cfg["shadow_guard_fallback_lr_active"] = float(shadow_guard_fallback_lr_active)
    if diagnose_layer_stats is not None:
        cfg["diagnose_layer_stats"] = bool(diagnose_layer_stats)
    if diagnose_truncation_mass is not None:
        cfg["diagnose_truncation_mass"] = bool(diagnose_truncation_mass)
    if hamiltonian_grouping is not None:
        cfg["hamiltonian_grouping"] = hamiltonian_grouping
   
    metric_set = set(metrics)
    cfg["include_shadow_hybrid"] = ("shadow_hybrid" in metric_set)
    cfg["include_ridge_sgd"] = ("ridge_sgd" in metric_set)
    cfg.update(advanced_overrides)
    return cfg


def run_vqe_qng_compare_compact(
    *,
    preset: str = "balanced",
    n_wires: int = 10,
    depth: int = 3,
    steps: int = 50,
    seed: int = 0,
    step_scale: float = 0.03,
    qng_ridge: float = 1e-1,
    hamiltonian_grouping: Optional[str] = None,
    shadow_shots: int = 10000,
    k_local: Optional[int] = 2,
    step_scale_blockdiag: Optional[float] = None,
    step_scale_blockdiag_tensor: Optional[float] = None,
    step_scale_rng: Optional[float] = None,
    lr_sgd: Optional[float] = None,
    lr_adam: Optional[float] = None,
    lr_ridge_sgd: Optional[float] = None,
    lr_shadow_inactive: Optional[float] = None,
    shadow_propagation_mode: Optional[str] = None,
    shadow_prop_k_local_mode: Optional[str] = None,
    shadow_prop_n_workers: Optional[int] = None,
    shadow_use_vector_cache: Optional[bool] = None,
    shadow_use_objective_pairs: Optional[bool] = None,
    shadow_use_vector_cache_sym: Optional[bool] = None,
    shadow_feature_dtype: Optional[str] = None,
    shadow_tol_prop: Optional[float] = None,
    shadow_active_criterion: Optional[str] = None,
    shadow_active_threshold: Optional[float] = None,
    shadow_guard_enable: Optional[bool] = None,
    shadow_guard_cond_max: Optional[float] = None,
    shadow_guard_min_lam_reg: Optional[float] = None,
    shadow_guard_fallback_lr_active: Optional[float] = None,
    diagnose_layer_stats: Optional[bool] = None,
    diagnose_truncation_mass: Optional[bool] = None,
    metrics: Tuple[str, ...] = ("blockdiag_tensor", "shadow_hybrid", "sgd", "adam"),
    return_shots: bool = False,
    return_diagnostics: bool = False,
    return_config: bool = False,
    **advanced_overrides,
):
    cfg = get_compact_run_config(
        preset=preset,
        n_wires=n_wires,
        depth=depth,
        steps=steps,
        seed=seed,
        step_scale=step_scale,
        qng_ridge=qng_ridge,
        hamiltonian_grouping=hamiltonian_grouping,
        shadow_shots=shadow_shots,
        k_local=k_local,
        step_scale_blockdiag=step_scale_blockdiag,
        step_scale_blockdiag_tensor=step_scale_blockdiag_tensor,
        step_scale_rng=step_scale_rng,
        lr_sgd=lr_sgd,
        lr_adam=lr_adam,
        lr_ridge_sgd=lr_ridge_sgd,
        lr_shadow_inactive=lr_shadow_inactive,
        shadow_propagation_mode=shadow_propagation_mode,
        shadow_prop_k_local_mode=shadow_prop_k_local_mode,
        shadow_prop_n_workers=shadow_prop_n_workers,
        shadow_use_vector_cache=shadow_use_vector_cache,
        shadow_use_objective_pairs=shadow_use_objective_pairs,
        shadow_use_vector_cache_sym=shadow_use_vector_cache_sym,
        shadow_feature_dtype=shadow_feature_dtype,
        shadow_tol_prop=shadow_tol_prop,
        shadow_active_criterion=shadow_active_criterion,
        shadow_active_threshold=shadow_active_threshold,
        shadow_guard_enable=shadow_guard_enable,
        shadow_guard_cond_max=shadow_guard_cond_max,
        shadow_guard_min_lam_reg=shadow_guard_min_lam_reg,
        shadow_guard_fallback_lr_active=shadow_guard_fallback_lr_active,
        diagnose_layer_stats=diagnose_layer_stats,
        diagnose_truncation_mass=diagnose_truncation_mass,
        metrics=metrics,
        return_shots=return_shots,
        return_diagnostics=return_diagnostics,
        **advanced_overrides,
    )
    out = run_vqe_qng_compare(**cfg)
    if return_config:
        return out, cfg
    return out
