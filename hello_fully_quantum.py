"""Tiny fully quantum hello-world: build a single qutrit sample, run a small ansatz on Aer, and decode."""
from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits, decode_qutrit_measurement
from quantum_accelerator.qutrit_circuit import create_pqc_ansatz, get_param_count
from hybrid_framework.hybrid_model import LocalSimulatorBackend

import numpy as np

def main():
    # Create a single ternary sample
    sample = np.array([[1]])  # maps to |10>
    preps = encode_data_to_qutrits(sample, return_circuits=True)
    prep = preps[0]
    num_qutrits = 1
    num_layers = 1
    params = np.array([0.3, -0.2])
    qc = create_pqc_ansatz(prep, num_qutrits, num_layers, params)
    # ensure measurement instructions are present for all qubits
    try:
        num_q = qc.num_qubits
        qc.measure_all()
    except Exception:
        pass
    backend = LocalSimulatorBackend()
    counts_list = backend.run_circuit([qc])
    counts = counts_list[0] if isinstance(counts_list, list) and counts_list else {}
    print('Counts:', counts)
    # decode most frequent
    top = max(counts.items(), key=lambda kv: kv[1])[0]
    val = decode_qutrit_measurement([top[-2:]])[0]
    print('Decoded output (first qutrit):', val)

if __name__ == '__main__':
    main()
