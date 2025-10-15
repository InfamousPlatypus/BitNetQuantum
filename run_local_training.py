"""Small runner to perform a short VQA training loop locally on simulator.

This script uses the current skeletons to build circuits for toy A8 inputs and
run a parameter-shift based optimization for a few steps.
"""
import numpy as np
from hybrid_framework.hybrid_model import HybridBitNetQNN
from quantum_accelerator.vqa_optimizer import vqa_training_step
from quantum_accelerator.qutrit_circuit import get_param_count

def main():
    num_qutrits = 1
    num_layers = 1
    param_count = get_param_count(num_qutrits, num_layers)
    params = np.random.randn(param_count) * 0.1
    model = HybridBitNetQNN('BitNet', params)

    # tiny toy dataset: 4 samples, each with 1 feature (A8)
    X = np.array([[ -1 ], [0], [1], [1]])
    targets = np.array([ -1., 0., 1., 1.])

    def circuits_builder(p):
        # use the model to build circuits by calling forward_pass_classical->prep->attach ansatz
        preps = model.qbackend  # not used here; we directly call the encoder to get preps
        from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits
        preps = encode_data_to_qutrits(X, return_circuits=True)
        from quantum_accelerator.qutrit_circuit import create_pqc_ansatz
        circuits = []
        for prep in preps:
            qc = create_pqc_ansatz(prep, num_qutrits, num_layers, p)
            circuits.append(qc)
        return circuits

    for step in range(3):
        params, metrics = vqa_training_step(params, circuits_builder, model.qbackend, targets, lr=0.5)
        print(f"Step {step+1}, loss={metrics['loss']:.4f}")

if __name__ == '__main__':
    main()
