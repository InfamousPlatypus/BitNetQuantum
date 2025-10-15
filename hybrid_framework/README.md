# hybrid_framework (Hybrid Orchestration)

Purpose

This directory orchestrates the hybrid workflow: it connects the classical BitNet backbone to the quantum accelerator. The main responsibilities are to run a classical forward pass to extract A8 activations, encode them into qutrits, run the PQC, and compute losses for tuning.

Planned files and responsibilities

- `hybrid_model.py` — The HybridBitNetQNN model
  - Classes/Functions to implement: `class HybridBitNetQNN: __init__(self, bitnet_weights_path, pqc_params), forward_pass_classical(input_batch), forward_pass_quantum(a8_batch)`
  - Responsibilities: Load BitNet weights using `classical_backbone.bitnet_loader`, call `get_A8_activations`, call `quantum_accelerator.create_pqc_ansatz` via the qutrit encoder, and combine outputs to form final logits.
  - Notes: Isolate device placement (CPU/GPU for classical, simulator/QPU for quantum) and provide a pluggable backend interface for quantum execution.

- `fine_tune.py` — Main entry for hybrid fine-tuning
  - Functions to implement: `main_fine_tune(config_path)`
  - Responsibilities: Parse `config.json`, instantiate the hybrid model, run VQA training (with `quantum_accelerator.vqa_optimizer`), checkpoint PQC params, and log metrics.

Design contract (minimal)

- Inputs: dataset for instruction tuning, config file with bitnet_weights_path and pqc hyperparameters
- Outputs: trained PQC parameters, training logs, checkpoints
- Error modes: quantum backend not reachable, mismatched shapes between A8 and PQC input

Edge cases to consider

- Latency between classical and quantum steps: batch and queue management strategies
- Backends with run-time quotas: implement local simulator fallback

Testing and validation

- End-to-end smoke test that runs `main_fine_tune` on a tiny dataset and verifies the loop executes and checkpoints are written.

Implementation pointers

- Make the quantum execution pluggable via a `QuantumBackend` interface with methods `run_circuit` and `estimate_expectation`.
- Keep the hybrid forward passes deterministic for reproducibility where possible.

"How to implement" checklist

1. Implement `HybridBitNetQNN` with clear separation between classical and quantum submodules.
2. Implement `main_fine_tune` to run a minimal VQA loop and save checkpoints.
3. Provide a `run_smoke` script to validate the entire pipeline on CPU/simulator.

Current status (implemented):

- `hybrid_model.py`: implemented `HybridBitNetQNN` with a local Aer `LocalSimulatorBackend`, methods `forward_pass_classical`, `forward_pass_quantum`, and helper methods `_build_prep_circuit_from_a8` and `_attach_pqc_to_prep` used by the training code.
- `fine_tune.py`: implemented a tiny VQA training loop (`main_fine_tune`) that runs a few optimization steps using `vqa_training_step` and prints per-step loss.

Run the smoke test (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m hybrid_framework.fine_tune --config config.json
```

This runs a short synthetic training loop on the local Aer simulator to validate integration.
