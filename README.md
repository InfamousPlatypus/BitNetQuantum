# BitNetQuantum
Hybrid BitNet Quantum Convergence Project
Project Summary
The Hybrid BitNet Quantum Convergence Project implements a cutting-edge hybrid quantum-classical software architecture, leveraging the efficiency of the classical BitNet b1.58 model and the high expressivity of Qutrit-based Parameterized Quantum Circuits (PQCs). The goal is two-fold:

Primary Target (Hybrid): Use the 2×10 
9
  parameter BitNet as a high-speed feature extractor and accelerate the final instruction-tuning layer using a quantum processing unit (QPU).

Proof-of-Concept (Full QNN): Demonstrate the viability of the core ternary quantum logic by running a tiny, fully quantum neural network on current Noisy Intermediate-Scale Quantum (NISQ) hardware.

The entire system is designed around the highly efficient {−1,0,+1} ternary weight constraint, which is naturally mapped to three-level quantum systems (∣0⟩,∣1⟩,∣2⟩) via Qutrits.

⚙️ Architecture and Implementation Details
The project is structured into five main directories, reflecting the separation of classical, quantum, and hybrid concerns.

1. classical_backbone/
This directory handles the 2×10 
9
  parameter foundation. Its core responsibility is to manage the classical BitNet model and prepare the high-level features for quantum encoding.

File	Functions within File	External Dependencies	Implementation Notes for Developers
bitnet_loader.py	load_bitnet_weights, bitlinear_forward	N/A	Implement custom kernels/logic (e.g., using PyTorch or Jax) to handle the W1.58A8 matrix multiplication, which is a required custom operation for efficiency. The load_bitnet_weights must be able to load the 2B parameters in 1.58-bit format.
data_preprocessor.py	load_input_data, get_A8_activations	bitnet_loader.py:bitlinear_forward	This function drives the classical forward pass and extracts the 8-bit Activation (A8) vector right before the final Linear layer replacement. This vector is the raw input data for the QNN.

Export to Sheets
2. qutrit_utils/ (Qubit Emulation Layer)
This directory is critical for running the qutrit-based algorithms on current, qubit-only hardware. The functions here are the only ones permitted to use low-level qubit-gate operations (CNOT, R 
x
​
 ,R 
y
​
 , etc.).

File	Functions within File	External Dependencies	Implementation Notes for Developers
qubit_qutrit_encoder.py	encode_data_to_qutrits, decode_qutrit_measurement	N/A	Encoding: Map the ternary weight/data set ({−1,0,+1}) to the 2-qubit basis states: ∣00⟩,∣01⟩,∣10⟩. The state ∣11⟩ must be explicitly avoided. Decoding: Translate the 2-qubit measurement outcome (00, 01, 10) back to the ternary result ({−1,0,+1}).
qutrit_gate_emulator.py	emulate_su3_gate, emulate_two_qutrit_gate	N/A	This is the Qubit-Qutrit compiler. Implement standard qutrit operations (e.g., SU(3) rotations and T-CNOT/entangling gates) using a sequence of standard 2-qubit gates. This ensures the high-level quantum model code remains clean and focused on qutrits.

Export to Sheets
3. quantum_accelerator/ (Hybrid QNN Logic)
This is the design for the PQC used to replace the final linear layer in the large model.

File	Functions within File	External Dependencies	Implementation Notes for Developers
qutrit_circuit.py	create_pqc_ansatz	qubit_qutrit_encoder.py:encode_data_to_qutrits	Implement the PQC ansatz using ideal qutrit gates (defined conceptually by SU(3) matrices, implemented via qutrit_utils). The circuit must be shallow and exploit the structural sparsity inherent in the ternary weight matrix.
vqa_optimizer.py	calculate_loss, vqa_training_step	hybrid_framework/hybrid_model.py:forward_pass_quantum	Implement the VQA using a classical optimizer (e.g., Adam) and a gradient estimation technique (e.g., Parameter-Shift Rule) for the PQC parameters. The loss must be calculated from the quantum measurement outcomes.

Export to Sheets
4. hybrid_framework/ (Hybrid Orchestration)
This is the central orchestration layer that connects the classical and quantum worlds for the primary model.

File	Functions within File	External Dependencies	Implementation Notes for Developers
hybrid_model.py	HybridBitNetQNN.__init__, forward_pass_classical, forward_pass_quantum	bitnet_loader.py:load_bitnet_weights, qutrit_circuit.py:create_pqc_ansatz, qubit_qutrit_encoder.py:encode_data_to_qutrits	The main forward pass: Input→Classical→A8 Extract →Quantum (PQC)→Output. Crucially manages the data transfer and conversion latency between the A8 feature vector and the Qutrit feature map.
fine_tune.py	main_fine_tune	hybrid_model.py:HybridBitNetQNN, vqa_optimizer.py:vqa_training_step	The main entry point for hybrid training. Load a suitable instruction-tuning dataset (SFT/DPO), instantiate the HybridBitNetQNN, and run the VQA loop.

Export to Sheets
5. nisq_proof_of_concept/ (Full QNN Proof-of-Concept)
A self-contained directory to prove the ternary quantum logic is functional on current small-scale hardware.

File	Functions within File	External Dependencies	Implementation Notes for Developers
fully_quantum_tnn.py	create_qnn_classifier, initialize_qnn_weights	qutrit_gate_emulator.py:emulate_su3_gate	Build a ≈10-parameter QNN using the T-QMM ansatz. This model should accept a small classical input vector, encode it (e.g., via a small Gell-Mann feature map), process it entirely on the QPU, and output a classification result.
inference.py	run_qnn_inference	fully_quantum_tnn.py:create_qnn_classifier	Script to load the trained QNN parameters and run inference on a minimal dataset, targeting a 4-qubit simulator or actual NISQ device.

Export to Sheets
🛠️ Setup and Dependencies
Prerequisites
Python: 3.9 or higher.

Classical ML Framework: A high-performance framework like PyTorch or JAX for the 2B parameter backbone.

Quantum SDK: A quantum computing SDK that supports building and simulating circuits, ideally with modular compilation capabilities. Recommended options: Qiskit or Cirq.

Installation
Bash

# Clone the repository
git clone [YOUR_REPO_URL]
cd [REPO_NAME]

# Set up a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install core dependencies (Customize these based on your final choice of SDKs)
pip install torch  # or jax
pip install qiskit  # or cirq
pip install numpy  # for data processing and utility functions
Configuration
All run-time variables, hardware settings, and pathing are controlled by a central file:

File	Purpose	Key Parameters
config.json	Central configuration for hardware and training settings.	target_qpu_backend (e.g., 'simulator', 'ibm_q_lima', etc.), qnn_learning_rate, pqc_num_layers, bitnet_weights_path, poc_dataset_path
.env	Environment variables for local development.	`BITNET_PATH`: Path to the BitNet model directory.
`SHOW_CIRCUIT`: Set to `true` to print the quantum circuit during execution.


🚀 Execution Guide
Step 1: Initialize Classical Backbone
The classical model must be prepared first to generate the A8 feature vectors.

Bash

# 1. Ensure BitNet weights are downloaded and accessible via the path in config.json
# 2. Run the loader to verify the classical forward pass works
python3 classical_backbone/bitnet_loader.py
Step 2: Test Qutrit Emulation
Verify that the Qutrit utilities can successfully map high-level qutrit gates to low-level qubit operations.

Bash

# This script should demonstrate a simple T-Hadamard emulation on a 2-qubit register.
python3 qutrit_utils/qutrit_gate_emulator.py
Step 3: Run Full QNN Proof-of-Concept (POC)
Use the small model to validate the core quantum logic before moving to the resource-intensive hybrid model.

Bash

# 1. Train the small QNN model (VQA training is usually short for this size)
python3 nisq_proof_of_concept/fully_quantum_tnn.py --train

# 2. Run inference on a simulator or small NISQ device
python3 nisq_proof_of_concept/inference.py --backend [SIMULATOR_NAME]
Step 4: Run Hybrid Fine-Tuning
This is the main project execution, combining the classical backbone with the quantum accelerator.

Bash

# This script initiates the VQA loop, calling the classical backbone and the quantum accelerator iteratively.
On Windows (PowerShell) using the provided venv:

```powershell
.\.venv\Scripts\python.exe -m hybrid_framework.fine_tune --config config.json
```

There are also two small demo scripts you can run directly from the repo root to verify the local Aer simulator path:

```powershell
.\.venv\Scripts\python.exe hello_fully_quantum.py
.\.venv\Scripts\python.exe hello_hybrid.py
```

Smoke runner (end-to-end local proof-of-concept)
----------------------------------------------

To validate the full pipeline locally (BitNet -> A8 -> encoder -> PQC -> simulator) use the smoke runner:

PowerShell:

```powershell
# Set the BITNET_PATH in your .env file to point to the BitNet directory
# Run the smoke test with a prompt
.\.venv\Scripts\python.exe tools\run_smoke_quantum.py "hello quantum"
```

Notes:
- The script will attempt to load the BitNet model from the `BitNet` directory.
- The `BitNetConfig` in `classical_backbone/bitnet_loader.py` controls quantization behavior (method, threshold, per-row vs global). You can modify defaults or pass a config programmatically when calling `load_bitnet_weights`.
- Environment variables that influence behavior (can be set in a `.env` file):
  - `BITNET_PATH` - path to the `BitNet` model directory.
  - `SHOW_CIRCUIT` - set to `true` to print the quantum circuit.
  - `BITNET_A8_THRESHOLD` and `BITNET_A8_EPS` — numerical thresholds used in fallback projections.
  - `BITNET_LOG_LEVEL` — set to DEBUG/INFO to increase logging verbosity.

Hardware adapters and next steps
--------------------------------

The repo includes a minimal `quantum_accelerator/backends.py` with a `SimulatorBackend`. To run on real hardware you'll need a vendor adapter (e.g., QiskitRuntime, AWS Braket). The recommended next steps are:

- Implement a vendor adapter that exposes `run_circuit(circuits, shots)` to the hybrid pipeline.
- Add basic error mitigation / noise-aware compilation before running on real devices.

## Setting up IBM Quantum Credentials

To use the QiskitRuntime adapter, you need to set up your IBM Quantum credentials.

1.  **Install qiskit-ibm-runtime:**
    ```bash
    pip install qiskit-ibm-runtime
    ```

2.  **Get an IBM Quantum API token:**
    -   Go to the IBM Quantum platform ([https://quantum-computing.ibm.com/](https://quantum-computing.ibm.com/)).
    -   Log in with your IBMid.
    -   Go to "My Account" -> "API Tokens" and create a new token.

3.  **Set the environment variables:**
    -   Set the following environment variables:
        -   `IBM_API_KEY`: Your IBM Quantum API token.
        -   `IBM_INSTANCE`: Your IBM Quantum instance (e.g., "ibm-q/open/main").
        -   `IBM_BACKEND`: The name of the backend you want to use (e.g., "ibm_qasm_simulator").

    -   Example (PowerShell):
        ```powershell
        $env:IBM_API_KEY="YOUR_API_TOKEN"
        $env:IBM_INSTANCE="YOUR_INSTANCE"
        $env:IBM_BACKEND="ibm_qasm_simulator"
        ```

4.  **Uncomment the QiskitRuntimeService instantiation** in `quantum_accelerator/adapters.py` and replace `"your_instance"` with your instance.

- Add a secure credentials flow (not stored in repo) and document how to set up providers.

What is implemented in this workspace (summary):

- Repo scaffolding and README files per directory.
- Lightweight `classical_backbone` stubs and a `bitnet_loader` that can import a local `BitNet/` clone.
- Qutrit encoder/decoder in `qutrit_utils/qubit_qutrit_encoder.py` that maps {-1,0,1} to two-qubit basis states (00,01,10).
- A shallow PQC ansatz in `quantum_accelerator/qutrit_circuit.py` with configurable layers and parameter counting.
- A batched parameter-shift VQA optimizer with an Adam-like state in `quantum_accelerator/vqa_optimizer.py`.
- Hybrid orchestration in `hybrid_framework/` with a `HybridBitNetQNN` class and a Local Aer backend wrapper.
- Demo runners: `hello_fully_quantum.py`, `hello_hybrid.py`, and `hybrid_framework/fine_tune.py` (tiny training loop).

Known limitations and next steps:

- The `qutrit_gate_emulator.py` SU(3) and two-qutrit decompositions are placeholders and need a full decomposition to qubit gates.
- The classical BitNet forward (`bitlinear_forward`) is a stub; integrating the real BitNet weights and high-performance quantized kernels is outstanding.
- Observable mapping and multi-qutrit readout (for multi-output classification) require tuning; current flows use a simple most-frequent readout per sample.
- IBM runtime/device integration and CI/tests were intentionally left out per project scope.

If you want, I can now:

- Implement a richer ansatz or multi-qutrit observables to produce non-trivial loss dynamics.
- Wire in a real BitNet forward pass for A8 extraction (needs the BitNet weights or the local clone).

Proceeding work will follow your direction.

Quick setup on Windows PowerShell

Open PowerShell and run:

  .\scripts\create_venv.ps1

This will create a local `.venv` and install the packages listed in `requirements.txt`.
