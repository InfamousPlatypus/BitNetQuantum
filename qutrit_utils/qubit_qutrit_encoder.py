"""Qutrit encoder/decoder stubs.

These functions provide lightweight, backend-agnostic interfaces that return
Qiskit circuits by default. They avoid importing heavy SDKs at module import
time where possible so they are cheap to import in tests.
"""
from typing import List, Tuple, Sequence, Any
import numpy as np

try:
    from qiskit import QuantumCircuit
except Exception:
    QuantumCircuit = None  # type: ignore


_MAP = {-1: (0, 0), 0: (0, 1), 1: (1, 0)}


def ternary_to_basis(value: int) -> Tuple[int, int]:
    """Map a ternary value (-1,0,1) to a two-qubit basis index (00,01,10)."""
    return _MAP[int(value)]


def encode_data_to_qutrits(a8_vectors: Sequence, return_circuits: bool = True) -> List[Any]:
    """Encode A8 feature vectors into a list of Qiskit circuits (one per sample) or descriptors.

    - a8_vectors: iterable of samples; each sample is an iterable of ternary values (-1,0,1)
    - return_circuits: when Qiskit is available and True, returns a list of QuantumCircuit objects.

    Encoding: one qutrit -> two qubits. Use this mapping:
      -1 -> |00>, 0 -> |01>, +1 -> |10>

    We explicitly avoid |11> by construction.
    """
    samples = np.asarray(a8_vectors)
    encoded = []
    for sample in samples:
        bits = [ternary_to_basis(int(v)) for v in np.ravel(sample)]
        encoded.append(bits)

    if return_circuits and QuantumCircuit is not None:
        circuits = []
        for bits in encoded:
            # allocate 2 qubits per ternary value
            num_q = 2 * len(bits)
            qc = QuantumCircuit(num_q)
            for i, (b0, b1) in enumerate(bits):
                q0 = 2 * i
                q1 = 2 * i + 1
                # prepare |b0 b1> using X gates as needed
                if b0 == 1:
                    qc.x(q0)
                if b1 == 1:
                    qc.x(q1)
                # ensure we never prepare |11> by construction
            circuits.append(qc)
        return circuits

    return encoded


def decode_qutrit_measurement(measurements: List[str]) -> np.ndarray:
    """Decode measured two-bit strings (like '00','01','10') into {-1,0,1}.

    measurements: sequence of bitstrings (e.g., ['00','01','10']).
    Returns numpy array of decoded ternary values.
    """
    rev = {"00": -1, "01": 0, "10": 1}
    out = np.array([rev.get(m, 0) for m in measurements])
    return out

