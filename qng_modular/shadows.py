from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml

from .bitmask import PauliKey, PauliSum, key_to_word_on_wire
from .propagation import pl_apply_hea


@dataclass
class ShadowBatch:
    bits: np.ndarray
    recipes: np.ndarray
    n_wires: int


class ShadowEstimator:
    def __init__(self, batch: ShadowBatch, use_vector_cache: bool = True):
        self.bits = batch.bits.astype(np.int8)
        self.recipes = batch.recipes.astype(np.int8)
        self.n = batch.n_wires
        self.N = self.bits.shape[0]
        self.use_vector_cache = bool(use_vector_cache)
        self._vec_cache: Dict[PauliKey, np.ndarray] = {}

    def _required_basis_code(self, key: PauliKey, q: int) -> Optional[int]:
        word = key_to_word_on_wire(key, q)
        if word == "I":
            return None
        if word == "X":
            return 0
        if word == "Y":
            return 1
        return 2

    def vector_for_key(self, key: PauliKey) -> np.ndarray:
        if self.use_vector_cache and key in self._vec_cache:
            return self._vec_cache[key]

        qs = []
        bases = []
        for q in range(self.n):
            code = self._required_basis_code(key, q)
            if code is None:
                continue
            qs.append(q)
            bases.append(code)

        if len(qs) == 0:
            v = np.ones(self.N, dtype=float)
            if self.use_vector_cache:
                self._vec_cache[key] = v
            return v

        qs_arr = np.array(qs, dtype=int)
        bases_arr = np.array(bases, dtype=np.int8)

        match = np.all(self.recipes[:, qs_arr] == bases_arr[None, :], axis=1)
        eig = 1 - 2 * self.bits[:, qs_arr]
        prod = np.prod(eig, axis=1)
        w = len(qs)
        v = (3.0**w) * prod * match.astype(float)
        if self.use_vector_cache:
            self._vec_cache[key] = v
        return v

    def vector_for_paulisum(self, S: PauliSum) -> np.ndarray:
        v = np.zeros(self.N, dtype=float)
        for key, coeff in S.items():
            v += coeff * self.vector_for_key(key)
        return v

    def mean_for_paulisum(self, S: PauliSum) -> float:
        out = 0.0
        for key, coeff in S.items():
            out += coeff * float(self.vector_for_key(key).mean())
        return float(out)


class VectorizedShadowEstimator:
    def __init__(self, batch: ShadowBatch, use_vector_cache: bool = True):
        self.bits = batch.bits.astype(np.int8)
        self.recipes = batch.recipes.astype(np.int8)
        self.n = batch.n_wires
        self.N = self.bits.shape[0]
        self.use_vector_cache = bool(use_vector_cache)
        self._vec_cache: Dict[PauliKey, np.ndarray] = {}
        self._meta_cache: Dict[PauliKey, Tuple[np.ndarray, np.ndarray, float]] = {}

    def _meta_for_key(self, key: PauliKey) -> Tuple[np.ndarray, np.ndarray, float]:
        if key in self._meta_cache:
            return self._meta_cache[key]

        x_mask, z_mask = key
        qs = np.arange(self.n, dtype=np.int64)
        xb = (x_mask >> qs) & 1
        zb = (z_mask >> qs) & 1

        bases = np.full(self.n, -1, dtype=np.int8)
        bases[(xb == 1) & (zb == 0)] = 0
        bases[(xb == 1) & (zb == 1)] = 1
        bases[(xb == 0) & (zb == 1)] = 2

        mask = bases != -1
        factor = 3.0 ** int(mask.sum())
        self._meta_cache[key] = (bases, mask, factor)
        return bases, mask, factor

    def vector_for_key(self, key: PauliKey) -> np.ndarray:
        if self.use_vector_cache and key in self._vec_cache:
            return self._vec_cache[key]

        bases, mask, factor = self._meta_for_key(key)
        if not mask.any():
            v = np.ones(self.N, dtype=float)
            if self.use_vector_cache:
                self._vec_cache[key] = v
            return v

        bases_masked = bases[mask]
        match = np.all(self.recipes[:, mask] == bases_masked[None, :], axis=1)
        eig = 1 - 2 * self.bits[:, mask]
        prod = np.prod(eig, axis=1)
        v = factor * prod * match.astype(float)
        if self.use_vector_cache:
            self._vec_cache[key] = v
        return v

    def vector_for_paulisum(self, S: PauliSum) -> np.ndarray:
        v = np.zeros(self.N, dtype=float)
        for key, coeff in S.items():
            v += coeff * self.vector_for_key(key)
        return v

    def mean_for_paulisum(self, S: PauliSum) -> float:
        out = 0.0
        for key, coeff in S.items():
            out += coeff * float(self.vector_for_key(key).mean())
        return float(out)

    def batch_mean_for_keys(
        self,
        keys: List[Tuple[int, int]],
        chunk_size: int = 64,
        _mem_budget_bytes: int = 64 * 1024 * 1024,
    ) -> np.ndarray:

        K = len(keys)
        if K == 0:
            return np.empty(0, dtype=np.float64)

        bytes_per_key = 3 * self.N * self.n
        if bytes_per_key > 0:
            chunk_size = max(1, min(chunk_size, _mem_budget_bytes // bytes_per_key))

      
        qs = np.arange(self.n, dtype=np.int64)
        required_bases = np.full((K, self.n), -1, dtype=np.int8)
        factors = np.ones(K, dtype=np.float64)
        for ki, (x, z) in enumerate(keys):
            xb = (x >> qs) & 1
            zb = (z >> qs) & 1
            required_bases[ki, (xb == 1) & (zb == 0)] = 0  # X
            required_bases[ki, (xb == 1) & (zb == 1)] = 1  # Y
            required_bases[ki, (xb == 0) & (zb == 1)] = 2  # Z
            factors[ki] = 3.0 ** int(np.count_nonzero(xb | zb))

        means = np.ones(K, dtype=np.float64)  # identity keys stay 1.0
        non_id = np.flatnonzero(required_bases.max(axis=1) != -1)
        if non_id.size == 0:
            return means

        for start in range(0, non_id.size, chunk_size):
            idx = non_id[start : start + chunk_size]
            rb = required_bases[idx]   # (c, n) int8
            fa = factors[idx]          # (c,)
            active = rb != -1          # (c, n) bool — non-identity qubits

            # match[c, N]: recipe row matches the required basis at every active qubit.
            check = self.recipes[None, :, :] == rb[:, None, :]   # (c, N, n) bool
            match = (check | ~active[:, None, :]).all(axis=2)    # (c, N) bool

            # Eigenvalue product over active qubits (identity qubits contribute 1).
            eig = 1 - 2 * self.bits[None, :, :].astype(np.int8)       # (1, N, n)
            eig_masked = np.where(active[:, None, :], eig, np.int8(1)) # (c, N, n)
            prod = eig_masked.prod(axis=2).astype(np.float64)           # (c, N)

            means[idx] = (fa[:, None] * prod * match).mean(axis=1)

        return means


def apply_basis_change(recipes_row: np.ndarray, n_wires: int):
    for q in range(n_wires):
        b = int(recipes_row[q])
        if b == 0:
            qml.Hadamard(wires=q)
        elif b == 1:
            qml.adjoint(qml.S)(wires=q)
            qml.Hadamard(wires=q)


def make_probs_qnode(
    dev,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
):
    @qml.qnode(dev)
    def qnode_probs(theta, recipes_row):
        pl_apply_hea(
            theta,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        apply_basis_change(recipes_row, n_wires)
        return qml.probs(wires=list(range(n_wires)))

    return qnode_probs


def _gate_from_name(name: str):
    name = name.lower()
    if name == "rx":
        return qml.RX
    if name == "ry":
        return qml.RY
    if name == "rz":
        return qml.RZ
    if name == "cx":
        return qml.CNOT
    if name == "cz":
        return qml.CZ
    raise ValueError(f"Unsupported gate name: {name}")


def apply_random_twolocal_basis(
    n_wires: int,
    layers: int,
    single_qubit_gates: Tuple[str, ...],
    entanglement_gates: Tuple[str, ...],
    entanglement: str,
    params: np.ndarray,
):
    if layers <= 0:
        return

    idx = 0
    for _ in range(layers):
        for gate_name in single_qubit_gates:
            gate = _gate_from_name(gate_name)
            for q in range(n_wires):
                gate(params[idx], wires=q)
                idx += 1

        if entanglement == "linear":
            pairs = [(q, q + 1) for q in range(n_wires - 1)]
        elif entanglement == "ring":
            pairs = [(q, (q + 1) % n_wires) for q in range(n_wires)]
        else:
            raise ValueError("entanglement must be 'linear' or 'ring'.")

        for gate_name in entanglement_gates:
            gate = _gate_from_name(gate_name)
            for a, b in pairs:
                gate(wires=[a, b])


def make_probs_qnode_randombasis(
    dev,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    basis_layers: int = 2,
    single_qubit_gates: Tuple[str, ...] = ("ry",),
    entanglement_gates: Tuple[str, ...] = ("cz",),
    entanglement: str = "linear",
):
    @qml.qnode(dev)
    def qnode_probs(theta, basis_params):
        pl_apply_hea(
            theta,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        apply_random_twolocal_basis(
            n_wires=n_wires,
            layers=basis_layers,
            single_qubit_gates=single_qubit_gates,
            entanglement_gates=entanglement_gates,
            entanglement=entanglement,
            params=basis_params,
        )
        return qml.probs(wires=list(range(n_wires)))

    return qnode_probs


def _with_shots(qnode, shots: int):

    try:
        return qml.set_shots(qnode, shots=shots)
    except TypeError:
        return qml.set_shots(shots)(qnode)


def collect_shadows_manual(sample_qnode, theta: np.ndarray, Nshots: int, n_wires: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    recipes = rng.integers(0, 3, size=(Nshots, n_wires), dtype=np.int8)

    groups = defaultdict(int)
    for r in recipes:
        groups[tuple(r.tolist())] += 1

    bits_list = []
    recipes_list = []
    for recipe_tuple, shots_k in groups.items():
        recipe_row = np.array(recipe_tuple, dtype=np.int8)
        qnode_k = _with_shots(sample_qnode, int(shots_k))
        samp = qnode_k(theta, recipe_row)
        bits_list.append(np.array(samp, dtype=np.int8))
        recipes_list.append(np.tile(recipe_row, (shots_k, 1)))

    bits = np.vstack(bits_list)
    recipes_out = np.vstack(recipes_list)
    perm = rng.permutation(bits.shape[0])
    return bits[perm], recipes_out[perm]


def make_shadow_qnode_native(
    dev,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
):
    @qml.qnode(dev)
    def qnode_shadow(theta, seed=0):
        pl_apply_hea(
            theta,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        return qml.classical_shadow(wires=range(n_wires), seed=seed)

    return qnode_shadow


def make_sample_qnode_manual(
    dev,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
):
    @qml.qnode(dev)
    def qnode_sample(theta, recipes_row):
        pl_apply_hea(
            theta,
            n_wires=n_wires,
            depth=depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        apply_basis_change(recipes_row, n_wires)
        return qml.sample(wires=list(range(n_wires)))

    return qnode_sample


def collect_shadows(
    theta: np.ndarray,
    dev_name: str,
    n_wires: int,
    depth: int,
    Nshots: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    seed: int = 0,
    mode: str = "auto",
):
    if mode == "auto":
        if dev_name.startswith("lightning"):
            mode = "manual"
        else:
            mode = "native"

    if mode == "native":
        dev = qml.device(dev_name, wires=n_wires, seed=seed)
        qnode_shadow = make_shadow_qnode_native(
            dev,
            n_wires,
            depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        qnode_shadow_shots = _with_shots(qnode_shadow, int(Nshots))
        bits, recipes = qnode_shadow_shots(theta, seed=seed)
        return np.array(bits, dtype=np.int8), np.array(recipes, dtype=np.int8)

    if mode == "manual":
        dev = qml.device(dev_name, wires=n_wires, seed=seed)
        qnode_sample = make_sample_qnode_manual(
            dev,
            n_wires,
            depth,
            entangler=entangler,
            rotation_pattern=rotation_pattern,
        )
        bits, recipes = collect_shadows_manual(qnode_sample, theta, Nshots, n_wires, seed=seed)
        return bits.astype(np.int8), recipes.astype(np.int8)

    raise ValueError("mode must be 'auto', 'native', or 'manual'.")
