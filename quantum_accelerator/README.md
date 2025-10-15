# quantum_accelerator (Hybrid QNN Logic)

Purpose

This directory contains the parameterized quantum circuit (PQC) ansatz and the small VQA utilities used to replace the final linear layer of the BitNet backbone. It relies on the qutrit_utils layer for encoding and gate emulation.

Planned files and responsibilities

- `qutrit_circuit.py` — PQC ansatz construction
  - Functions to implement: `create_pqc_ansatz(num_qutrits: int, num_layers: int, params: np.ndarray) -> Circuit`
  - Responsibilities: Build a shallow ansatz expressed in qutrit gates (SU(3) rotations) and sparse entangling layers. Use the qutrit_utils API to get the low-level gate sequences.
  - Notes: Keep parameterization compatible with parameter-shift gradient estimation where possible.

- `vqa_optimizer.py` — Optimizer and training loop utilities for the PQC
  - Functions to implement: `calculate_loss(measurements, targets) -> float`, `vqa_training_step(params, batch) -> new_params, metrics`
  - Responsibilities: Provide a VQA step that runs the circuit, estimates gradients (e.g., parameter-shift or finite-diff), updates parameters with Adam or an equivalent optimizer, and returns training stats.

Design contract (minimal)

- Inputs: A8 feature vectors, initial PQC parameters
- Outputs: Updated PQC parameters, training metrics (loss, accuracy)
- Error modes: invalid circuit depth, parameter-shift not supported by decomposition

Edge cases to consider

- Small number of qutrits causing low expressivity: include regularization strategies
- High noise on target hardware: add optional noise-aware loss functions and early stopping

Testing and validation

- Integration test that runs a short VQA loop on a simulator and checks loss decreases on a toy dataset.

Implementation pointers

- Keep the quantum circuits small — the goal is a shallow replacement for the final linear layer.
- Reuse the encoder in `qutrit_utils` for input encoding.

"How to implement" checklist

1. Define the ansatz and parameter indexing strategy.
2. Implement `create_pqc_ansatz` returning backend-agnostic circuit objects.
3. Implement a simple `vqa_optimizer` with parameter-shift gradient estimation and Adam updates.

Current status (implemented):

- `qutrit_circuit.py`: implemented a configurable shallow ansatz that places RY rotations on each physical qubit and CX entanglers between neighboring qutrits. The function `create_pqc_ansatz(prep_circuit, num_qutrits, num_layers, params)` returns a Qiskit `QuantumCircuit` when Qiskit is available.
- `vqa_optimizer.py`: implemented a batched parameter-shift estimator and a simple Adam-like optimizer state. The public function `vqa_training_step(params, circuits_builder, backend, targets, lr)` returns updated params and metrics.

How to run the included demo:

1. Create the virtual environment and install requirements using `scripts/create_venv.ps1` on Windows.
2. Run the tiny VQA training loop:

```powershell
.\.venv\Scripts\python.exe -m hybrid_framework.fine_tune --config config.json
```

This will run a short synthetic training loop on the local Aer simulator and print the loss per step.
