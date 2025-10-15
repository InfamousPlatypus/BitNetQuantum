"""Qutrit gate emulation utilities.

These functions provide decompositions of SU(3)-like rotations into qubit
operations using Qiskit when available. The implementation here is intentionally
minimal and focuses on API shape and tests rather than production-grade
compilation.
"""
from typing import Any, Sequence, Tuple
import numpy as np

try:
    from qiskit import QuantumCircuit
except Exception:
    QuantumCircuit = None  # type: ignore


def emulate_su3_gate(params: Sequence[float], qubits: Tuple[int, int] = (0, 1)) -> Any:
    """Return a circuit fragment representing an SU(3)-like rotation on an encoded qutrit.

    This is a shallow decomposition using single-qubit rotations on the two physical
    qubits encoding the qutrit. For gradient-based training, ensure the parameterization
    is compatible with parameter-shift rules (use sin/cos parameterizations in future).
    """
    if QuantumCircuit is None:
        return {"type": "su3_fragment", "params": list(params), "qubits": list(qubits)}

    # We'll implement a compact, parameter-shift-friendly decomposition
    # that mixes the three logical levels using rotations on the two physical
    # qubits and a single CNOT to introduce entangling mixing. This is not a
    # full SU(3) decomposition but provides richer parameterization than the
    # previous placeholder and runs on qubit hardware/simulator.
    qc = QuantumCircuit(max(qubits) + 1)
    a, b = qubits

    # Parameter layout (up to 6 params): [th_a, ph_a, th_b, ph_b, ent_th, ent_ph]
    p = list(params) + [0.0] * max(0, 6 - len(params))

    # local rotations on qubit a
    qc.ry(float(p[0]), a)
    qc.rz(float(p[1]), a)
    # local rotations on qubit b
    qc.ry(float(p[2]), b)
    qc.rz(float(p[3]), b)

    # simple entangling block: CNOT, rotation on target, CNOT
    qc.cx(a, b)
    qc.rz(float(p[4]), b)
    qc.cx(a, b)

    # optional further single-qubit phases
    qc.rz(float(p[5]), a)
    return qc


def emulate_two_qutrit_gate(params: Sequence[float], qubit_pairs: Sequence[Tuple[int, int]] = ((0, 1), (2, 3))) -> Any:
    """Return an entangling fragment between two encoded qutrits.

    We'll use controlled-not-like sequences between representative physical qubits
    to create entanglement while avoiding the |11> logical state when possible.
    """
    if QuantumCircuit is None:
        return {"type": "two_qutrit_entangle", "params": list(params), "pairs": list(qubit_pairs)}
    max_q = max(max(p) for p in qubit_pairs)
    qc = QuantumCircuit(max_q + 1)

    # For each pair, apply a controlled entangling sequence that mixes the encoded
    # logical states while remaining parameter-shift friendly.
    for (a, b) in qubit_pairs:
        qc.cx(a, b)
        if len(params) >= 1:
            qc.rz(float(params[0]), b)
        qc.cx(a, b)
        # small rotations on control/target to add tunable phases
        if len(params) >= 2:
            qc.ry(float(params[1]), a)
        if len(params) >= 3:
            qc.ry(float(params[2]), b)
    return qc

