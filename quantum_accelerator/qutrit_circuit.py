"""PQC ansatz builder stubs.

These functions should return backend-agnostic circuit objects (Qiskit circuits by
default) and keep parameter indexing consistent for parameter-shift rules.
"""

from typing import Any, Sequence
import numpy as np

try:
    from qiskit import QuantumCircuit
except Exception:
    QuantumCircuit = None  # type: ignore


def get_param_count(num_qutrits: int, num_layers: int) -> int:
    # We'll use two rotation angles (RY, RZ) per physical qubit per layer.
    # Each qutrit uses 2 physical qubits, so params_per_layer = 2 (rot per qubit) * 2 (qubits per qutrit) * num_qutrits
    return 4 * num_qutrits * num_layers


def create_pqc_ansatz(encoded_prep_circuit: Any, num_qutrits: int, num_layers: int, params: Sequence[float]) -> Any:
    """Attach a parameterized ansatz to the encoded-prep circuit.

    The ansatz uses RY rotations on each physical qubit and fixed CX entanglers
    between neighboring qutrits. Params length must equal get_param_count(...).
    """
    param_count = get_param_count(num_qutrits, num_layers)
    if params is None:
        params = np.zeros(param_count)
    # pad or truncate params to expected length
    p = list(params)
    if len(p) < param_count:
        p = p + [0.0] * (param_count - len(p))
    elif len(p) > param_count:
        p = p[:param_count]
    params = p

    if QuantumCircuit is None:
        return {"prep": encoded_prep_circuit, "num_qutrits": num_qutrits, "num_layers": num_layers, "params": params}

    # Start from a copy of prep so we don't mutate the original
    qc = encoded_prep_circuit.copy()
    pidx = 0
    for layer in range(num_layers):
        # Local rotations: apply RY then RZ on each physical qubit
        for q in range(num_qutrits):
            q0 = 2 * q
            q1 = 2 * q + 1
            theta0 = float(params[pidx])
            qc.ry(theta0, q0)
            pidx += 1
            phi0 = float(params[pidx])
            qc.rz(phi0, q0)
            pidx += 1
            theta1 = float(params[pidx])
            qc.ry(theta1, q1)
            pidx += 1
            phi1 = float(params[pidx])
            qc.rz(phi1, q1)
            pidx += 1
        # Entangling layer (CX between representative qubits of neighboring qutrits)
        for q in range(num_qutrits - 1):
            qc.cx(2 * q, 2 * (q + 1))

    return qc


