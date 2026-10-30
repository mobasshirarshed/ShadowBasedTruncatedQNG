import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pennylane as qml

from .bitmask import (
    PauliKey,
    PauliSum,
    add_term,
    key_X,
    key_Y,
    key_Z,
    pauli_commutes,
    pauli_mul,
    pauli_weight,
    truncate_paulisum_k_local,
    truncate_paulisum_max_terms,
)


@dataclass
class Gate:
    kind: str
    qubits: Tuple[int, ...]
    phi: float = 0.0
    axis: Optional[PauliKey] = None


@dataclass
class MaskedSum:
    S: PauliSum
    mask: int


def key_mask(key: PauliKey) -> int:
    return key[0] | key[1]


def conj_H(key: PauliKey, q: int) -> Tuple[PauliKey, int]:
    x, z = key
    b = 1 << q
    xb = (x >> q) & 1
    zb = (z >> q) & 1
    sign = -1 if (xb & zb) else 1
    x_new = (x & ~b) | (zb << q)
    z_new = (z & ~b) | (xb << q)
    return (x_new, z_new), sign


def conj_S(key: PauliKey, q: int) -> Tuple[PauliKey, int]:
    x, z = key
    b = 1 << q
    xb = (x >> q) & 1
    zb = (z >> q) & 1
    sign = -1 if (xb & zb) else 1
    if xb:
        z ^= b
    return (x, z), sign


def conj_Sdg(key: PauliKey, q: int) -> Tuple[PauliKey, int]:
    x, z = key
    b = 1 << q
    xb = (x >> q) & 1
    zb = (z >> q) & 1
    sign = -1 if (xb == 1 and zb == 0) else 1
    if xb:
        z ^= b
    return (x, z), sign


def conj_CX(key: PauliKey, control: int, target: int) -> Tuple[PauliKey, int]:
    x, z = key
    bc = 1 << control
    bt = 1 << target

    xc = 1 if (x & bc) else 0
    zc = 1 if (z & bc) else 0
    xt = 1 if (x & bt) else 0
    zt = 1 if (z & bt) else 0

    sign = -1 if (xc == 1 and zt == 1 and ((xt ^ zc) == 0)) else 1

    if xc:
        x ^= bt
    if zt:
        z ^= bc
    return (x, z), sign


def conjugate_maskedsum_by_gate(
    MS: MaskedSum,
    g: Gate,
    tol: float = 0.0,
    skip_disjoint: bool = True,
    max_terms: Optional[int] = None,
    max_terms_slack: float = 1.5,
    k_local: Optional[int] = None,
    k_local_mode: str = "kill",
) -> MaskedSum:
    S = MS.S
    if not S:
        return MS
    if k_local_mode not in ("kill", "freeze"):
        raise ValueError("k_local_mode must be 'kill' or 'freeze'.")

    gmask = 0
    for q in g.qubits:
        gmask |= 1 << q
    if skip_disjoint and (MS.mask & gmask) == 0:
        return MS

    S_new: PauliSum = {}
    mask_new = 0

    def add_raw(key: PauliKey, coeff: float) -> None:
        nonlocal mask_new
        if abs(coeff) <= tol:
            return
        S_new[key] = S_new.get(key, 0.0) + float(coeff)
        if abs(S_new[key]) <= tol:
            S_new.pop(key, None)
        else:
            mask_new |= key_mask(key)

    def add_if_ok(src_key: PauliKey, dst_key: PauliKey, coeff: float) -> None:
        if k_local is None or pauli_weight(dst_key) <= k_local:
            add_raw(dst_key, coeff)
            return
        if k_local_mode == "freeze":
            if pauli_weight(src_key) <= k_local:
                add_raw(src_key, coeff)
            return
        return

    if g.kind == "H":
        q = g.qubits[0]
        for key, coeff in S.items():
            key2, sgn = conj_H(key, q)
            add_if_ok(key, key2, coeff * sgn)
    elif g.kind == "S":
        q = g.qubits[0]
        for key, coeff in S.items():
            key2, sgn = conj_S(key, q)
            add_if_ok(key, key2, coeff * sgn)
    elif g.kind == "Sdg":
        q = g.qubits[0]
        for key, coeff in S.items():
            key2, sgn = conj_Sdg(key, q)
            add_if_ok(key, key2, coeff * sgn)
    elif g.kind == "CX":
        control, target = g.qubits[0], g.qubits[1]
        for key, coeff in S.items():
            key2, sgn = conj_CX(key, control, target)
            add_if_ok(key, key2, coeff * sgn)
    elif g.kind == "PROT":
        assert g.axis is not None
        axis = g.axis
        phi = g.phi
        c = float(np.cos(phi))
        s = float(np.sin(phi))
        for key, coeff in S.items():
            if pauli_commutes(axis, key):
                add_if_ok(key, key, coeff)
            else:
                add_if_ok(key, key, coeff * c)
                prod_key, prod_phase = pauli_mul(axis, key)
                coeff2 = coeff * s * (-1j) * prod_phase
                coeff2r = float(np.real_if_close(coeff2).real)
                add_if_ok(key, prod_key, coeff2r)
    else:
        raise ValueError(f"Unknown gate kind: {g.kind}")

    if max_terms is not None and len(S_new) > int(max_terms_slack * max_terms):
        S_new = truncate_paulisum_max_terms(S_new, max_terms)
        mask_new = 0
        for k in S_new.keys():
            mask_new |= key_mask(k)

    return MaskedSum(S_new, mask_new)


def propagate_exact(P0: PauliKey, gates_after: List[Gate], tol: float = 0.0) -> PauliSum:
    S: PauliSum = {P0: 1.0}

    for g in gates_after:
        S_new: PauliSum = {}

        if g.kind == "H":
            q = g.qubits[0]
            for key, coeff in S.items():
                key2, sgn = conj_H(key, q)
                add_term(S_new, key2, coeff * sgn, tol=tol)
            S = S_new
            continue

        if g.kind == "S":
            q = g.qubits[0]
            for key, coeff in S.items():
                key2, sgn = conj_S(key, q)
                add_term(S_new, key2, coeff * sgn, tol=tol)
            S = S_new
            continue

        if g.kind == "Sdg":
            q = g.qubits[0]
            for key, coeff in S.items():
                key2, sgn = conj_Sdg(key, q)
                add_term(S_new, key2, coeff * sgn, tol=tol)
            S = S_new
            continue

        if g.kind == "CX":
            control, target = g.qubits[0], g.qubits[1]
            for key, coeff in S.items():
                key2, sgn = conj_CX(key, control, target)
                add_term(S_new, key2, coeff * sgn, tol=tol)
            S = S_new
            continue

        if g.kind == "PROT":
            assert g.axis is not None
            axis = g.axis
            phi = g.phi

            c = float(np.cos(phi))
            s = float(np.sin(phi))

            for key, coeff in S.items():
                if pauli_commutes(axis, key):
                    add_term(S_new, key, coeff, tol=tol)
                else:
                    add_term(S_new, key, coeff * c, tol=tol)
                    prod_key, prod_phase = pauli_mul(axis, key)
                    coeff2 = coeff * s * (-1j) * prod_phase
                    coeff2r = float(np.real_if_close(coeff2).real)
                    add_term(S_new, prod_key, coeff2r, tol=tol)

            S = S_new
            continue

        raise ValueError(f"Unknown gate kind: {g.kind}")

    return S


def build_hea_gate_list(
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
):
    rot_count = len(rotation_pattern)
    assert theta.size == depth * n_wires * rot_count

    gates: List[Gate] = []
    param_pos: List[int] = []
    gen_axes: List[PauliKey] = []

    t = 0
    for layer in range(depth):
        for q in range(n_wires):
            for rot in rotation_pattern:
                if rot == "X":
                    axis = key_X(q)
                elif rot == "Y":
                    axis = key_Y(q)
                elif rot == "Z":
                    axis = key_Z(q)
                else:
                    raise ValueError("rotation_pattern must use X/Y/Z only.")

                pos = len(gates)
                param_pos.append(pos)
                gen_axes.append(axis)
                gates.append(Gate("PROT", (q,), phi=float(theta[t]), axis=axis))
                t += 1

        if entangler == "chain":
            for q in range(n_wires - 1):
                gates.append(Gate("CX", (q, q + 1)))
        elif entangler == "brickwork":
            if layer % 2 == 0:
                pairs = [(q, q + 1) for q in range(0, n_wires - 1, 2)]
            else:
                pairs = [(q, q + 1) for q in range(1, n_wires - 1, 2)]
            for c, r in pairs:
                gates.append(Gate("CX", (c, r)))
        else:
            raise ValueError("entangler must be 'chain' or 'brickwork'.")

    return gates, param_pos, gen_axes


def _propagate_one_param(args):

    j, pos, Pj, gates, ng, tol_prop, prop_skip_disjoint, prop_max_terms, max_terms_slack, prop_k_local, prop_k_local_mode = args
    MS = MaskedSum({Pj: 1.0}, key_mask(Pj))
    for gi in range(pos + 1, ng):
        MS = conjugate_maskedsum_by_gate(
            MS,
            gates[gi],
            tol=tol_prop,
            skip_disjoint=prop_skip_disjoint,
            max_terms=prop_max_terms,
            max_terms_slack=max_terms_slack,
            k_local=prop_k_local,
            k_local_mode=prop_k_local_mode,
        )
        if not MS.S:
            break
    return j, MS.S


def build_A_list_parallel(
    gates: List[Gate],
    param_pos: List[int],
    gen_axes: List[PauliKey],
    n_wires: int,
    tol_prop: float = 0.0,
    prop_max_terms: Optional[int] = None,
    prop_skip_disjoint: bool = True,
    prop_k_local: Optional[int] = None,
    prop_k_local_mode: str = "kill",
    max_terms_slack: float = 1.5,
    n_workers: Optional[int] = None,
) -> List[PauliSum]:

   
    del n_wires
    p = len(param_pos)
    ng = len(gates)
    if n_workers is None:
        n_workers = min(p, (os.cpu_count() or 1))

    args_list = [
        (j, param_pos[j], gen_axes[j], gates, ng,
         tol_prop, prop_skip_disjoint, prop_max_terms, max_terms_slack,
         prop_k_local, prop_k_local_mode)
        for j in range(p)
    ]
    A_list: List[PauliSum] = [{} for _ in range(p)]
    with ProcessPoolExecutor(max_workers=n_workers) as exe:
        for future in as_completed(exe.submit(_propagate_one_param, a) for a in args_list):
            j, Aj = future.result()
            A_list[j] = Aj
    return A_list


def pl_apply_hea(
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
):
    rot_count = len(rotation_pattern)
    assert theta.size == depth * n_wires * rot_count

    t = 0
    for layer in range(depth):
        for q in range(n_wires):
            for rot in rotation_pattern:
                qml.PauliRot(theta[t], rot, wires=q)
                t += 1

        if entangler == "chain":
            for q in range(n_wires - 1):
                qml.CNOT(wires=[q, q + 1])
        elif entangler == "brickwork":
            if layer % 2 == 0:
                pairs = [(q, q + 1) for q in range(0, n_wires - 1, 2)]
            else:
                pairs = [(q, q + 1) for q in range(1, n_wires - 1, 2)]
            for c, r in pairs:
                qml.CNOT(wires=[c, r])
        else:
            raise ValueError("entangler must be 'chain' or 'brickwork'.")


def build_A_list_exact(
    theta: np.ndarray,
    n_wires: int,
    depth: int,
    entangler: str = "chain",
    rotation_pattern: Tuple[str, ...] = ("Y", "Z"),
    tol_prop: float = 0.0,
    k_local: Optional[int] = None,
):
    gates, param_pos, gen_axes = build_hea_gate_list(
        theta,
        n_wires,
        depth,
        entangler=entangler,
        rotation_pattern=rotation_pattern,
    )
    A_list: List[PauliSum] = []
    for j in range(len(param_pos)):
        pos = param_pos[j]
        Pj = gen_axes[j]
        Aj = propagate_exact(Pj, gates_after=gates[pos + 1 :], tol=tol_prop)
        Aj = truncate_paulisum_k_local(Aj, k_local)
        A_list.append(Aj)
    return A_list


def build_A_list_cached(
    gates: List[Gate],
    param_pos: List[int],
    gen_axes: List[PauliKey],
    n_wires: int,
    tol_prop: float = 0.0,
    prop_max_terms: Optional[int] = None,
    prop_skip_disjoint: bool = True,
    prop_k_local: Optional[int] = None,
    prop_k_local_mode: str = "kill",
    max_terms_slack: float = 1.5,
    sweep_right_to_left: bool = False,
) -> List[PauliSum]:

    
    del n_wires
    p = len(param_pos)
    ng = len(gates)
    A_list: List[PauliSum] = [{} for _ in range(p)]
    if sweep_right_to_left:
        for j in range(p - 1, -1, -1):
            pos = param_pos[j]
            Pj = gen_axes[j]
            MS = MaskedSum({Pj: 1.0}, key_mask(Pj))
            for gi in range(pos + 1, ng):
                MS = conjugate_maskedsum_by_gate(
                    MS,
                    gates[gi],
                    tol=tol_prop,
                    skip_disjoint=prop_skip_disjoint,
                    max_terms=prop_max_terms,
                    max_terms_slack=max_terms_slack,
                    k_local=prop_k_local,
                    k_local_mode=prop_k_local_mode,
                )
                if not MS.S:
                    break
  
            A_list[j] = MS.S
    else:
        for j, (pos, Pj) in enumerate(zip(param_pos, gen_axes)):
            MS = MaskedSum({Pj: 1.0}, key_mask(Pj))
            for gi in range(pos + 1, ng):
                MS = conjugate_maskedsum_by_gate(
                    MS,
                    gates[gi],
                    tol=tol_prop,
                    skip_disjoint=prop_skip_disjoint,
                    max_terms=prop_max_terms,
                    max_terms_slack=max_terms_slack,
                    k_local=prop_k_local,
                    k_local_mode=prop_k_local_mode,
                )
                if not MS.S:
                    break
            A_list[j] = MS.S
    return A_list
