"""Simple hybrid hello-world: classical A8 stub -> encode -> PQC -> simulate & decode."""
from classical_backbone.bitnet_loader import bitlinear_forward, load_bitnet_weights
from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits, decode_qutrit_measurement
from quantum_accelerator.qutrit_circuit import create_pqc_ansatz, get_param_count
from hybrid_framework.hybrid_model import LocalSimulatorBackend

import numpy as np

def main():
    # Classical stub: pretend we ran a forward pass and produced A8
    X = np.array([[0.2, -0.1, 0.7]])
    a8 = np.round(np.mean(X, axis=1, keepdims=True)).astype(int)
    print('A8 (quantized) =', a8)

    preps = encode_data_to_qutrits(a8, return_circuits=True)
    prep = preps[0]
    num_qutrits = 1
    num_layers = 1
    params = np.zeros(get_param_count(num_qutrits, num_layers))
    qc = create_pqc_ansatz(prep, num_qutrits, num_layers, params)

    # add measurements so Aer returns counts
    try:
        qc.measure_all()
    except Exception:
        pass
    backend = LocalSimulatorBackend()
    counts_list = backend.run_circuit([qc])
    counts = counts_list[0] if isinstance(counts_list, list) and counts_list else {}
    print('Counts:', counts)
    if counts:
        top = max(counts.items(), key=lambda kv: kv[1])[0]
        val = decode_qutrit_measurement([top[-2:]])[0]
    else:
        val = 0
    print('Hybrid decoded output:', val)

if __name__ == '__main__':
    main()
