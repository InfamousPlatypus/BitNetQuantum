# nisq_proof_of_concept (Full QNN Proof-of-Concept)

Purpose

This folder contains a minimal, self-contained quantum-only proof-of-concept that demonstrates the ternary qutrit logic using a small parameterized quantum neural network (QNN). This is intended to run on a 4-qubit simulator or small NISQ device.

Planned files and responsibilities

- `fully_quantum_tnn.py` — Build and (optionally) train a small QNN
  - Functions to implement: `create_qnn_classifier(num_qubits, params)`, `initialize_qnn_weights(seed)`, and a `--train` mode to run a short VQA.
  - Responsibilities: Accept a tiny classical dataset, encode features into qutrits or an equivalent Gell-Mann feature map, run the QNN, and output class probabilities.

- `inference.py` — Run inference using saved parameters
  - Functions to implement: `run_qnn_inference(backend, params_path)`
  - Responsibilities: Load parameters, run the QNN on a simulator or device, and print classification results.

Design contract (minimal)

- Inputs: tiny training dataset, initial QNN params
- Outputs: trained QNN params and inference outputs
- Error modes: simulator backend not available, parameter mismatch

Edge cases to consider

- Noisy hardware: include a small noise-aware option and early stopping
- Limited qubits: provide options to run smaller subnetworks

Testing and validation

- Train a toy dataset for a few steps on a simulator and verify loss decreases.

Implementation pointers

- Keep this code self-contained and not dependent on the large BitNet weights.
- Use qutrit_utils to ensure the encoding and gate emulation matches the higher-level design.

"How to implement" checklist

1. Implement a small dataset loader inside this folder (e.g., XOR-like toy dataset).
2. Implement `create_qnn_classifier` using the emulator from `qutrit_utils`.
3. Provide a `--train` flag to run a short training loop and save params.
