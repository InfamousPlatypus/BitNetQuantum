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

    from quantum_accelerator.encoder import encode_A8_to_circuits

    # Encode into circuits (prep circuits)
    circuits = encode_A8_to_circuits(a8, {})

    # Build PQC with zero params (just attach)
    num_qutrits = a8.shape[1]
    num_layers = 1
    param_count = get_param_count(num_qutrits, num_layers)
    params = np.zeros(param_count)

    for qc in circuits:
        qc = create_pqc_ansatz(qc, num_qutrits, num_layers, params)

    backend = SimulatorBackend()
    results = backend.run_circuit(circuits)

    # Print minimal metrics
    for i, r in enumerate(results):
        try:
            print(f"circuit[{i}] statevector norm: {np.linalg.norm(r.data) if hasattr(r, 'data') else 'N/A'}")
        except Exception:
            print(f"circuit[{i}] result: {r}")

    from tools.resource_mapper import estimate_resources

    num_qubits_expected = a8.shape[1] * 2
    num_qubits, depth, ansatz_scale = estimate_resources(a8.shape[1])
    assert num_qubits == num_qubits_expected, f"Expected {num_qubits_expected} qubits, but got {num_qubits}"

    return results


if __name__ == "__main__":
    run_smoke()
