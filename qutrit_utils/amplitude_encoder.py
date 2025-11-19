from typing import Tuple
import numpy as np
import math
from pathlib import Path

try:
    from qiskit import QuantumCircuit
except Exception:
    QuantumCircuit = None


def amplitude_encode_a8(a8_row: np.ndarray) -> Tuple[object, int]:
    """Create a circuit that amplitude-encodes the given A8 ternary row.

    Returns (qc, num_qubits). qc is a Qiskit QuantumCircuit when available,
    otherwise a dict-like placeholder.
    """
    arr = np.asarray(a8_row, dtype=float).ravel()
    # Map ternary {-1,0,1} to floats directly
    vals = arr.astype(float)
    n = vals.size
    # number of qubits needed
    m = math.ceil(math.log2(max(1, n)))
    dim = 1 << m
    # pad to length dim
    padded = np.zeros(dim, dtype=float)
    padded[:n] = vals
    norm = np.linalg.norm(padded)
    if norm == 0:
        # avoid zero state; use uniform
        state = np.ones(dim, dtype=complex) / math.sqrt(dim)
    else:
        state = padded.astype(complex) / norm

    if QuantumCircuit is None:
        return ({'type': 'amplitude_placeholder', 'state': state}, m)

    qc = QuantumCircuit(m)
    # Use initialize to prepare the state; Qiskit will decompose internally
    try:
        qc.initialize(state, qc.qubits)
    except Exception:
        # Some versions require list of amplitudes
        qc.initialize(state.tolist(), qc.qubits)

    return qc, m
