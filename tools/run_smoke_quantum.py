"""End-to-end smoke runner: BitNet -> A8 -> encode -> PQC -> simulator.

This script is intentionally small: it demonstrates the full local path and
prints minimal metrics. It uses the repo's SimulatorBackend and qutrit helpers.
"""
import numpy as np
from classical_backbone.bitnet_loader import load_bitnet_weights
from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits
from quantum_accelerator.qutrit_circuit import create_pqc_ansatz, get_param_count
from quantum_accelerator.backends import SimulatorBackend


def run_smoke(path: str = None):
    # load weights or wrapper
    w = load_bitnet_weights(path)

    # tiny synthetic input
    x = np.array([[0.1, 0.2, 0.3]])

    a8 = None
    # prefer wrapper get_A8
    try:
        if hasattr(w, "get_A8"):
            a8 = w.get_A8(x)
    except Exception:
        a8 = None

    if a8 is None:
        # fallback deterministic projection
        a8 = load_bitnet_weights().__class__  # dummy to exercise loader
        # as a last resort create a deterministic ternary vector
        a8 = np.array([[1, 0, -1, 0, 1, 0, -1, 0]])

    # Ensure shape (N,8)
    a8 = np.atleast_2d(a8)

    # Encode into circuits (prep circuits)
    prep = encode_data_to_qutrits(a8, return_circuits=True)

    # Build PQC with zero params (just attach)
    num_qutrits = a8.shape[1]
    num_layers = 1
    param_count = get_param_count(num_qutrits, num_layers)
    params = np.zeros(param_count)

    circuits = []
    for p in prep:
        qc = create_pqc_ansatz(p, num_qutrits, num_layers, params)
        circuits.append(qc)

    backend = SimulatorBackend()
    results = backend.run_circuit(circuits)

    # Print minimal metrics
    for i, r in enumerate(results):
        try:
            print(f"circuit[{i}] statevector norm: {np.linalg.norm(r.data) if hasattr(r, 'data') else 'N/A'}")
        except Exception:
            print(f"circuit[{i}] result: {r}")

    return results


if __name__ == "__main__":
    run_smoke()
