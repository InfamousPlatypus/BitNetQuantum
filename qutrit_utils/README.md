# qutrit_utils (Qubit Emulation Layer)

Purpose

This directory implements the qutrit abstraction and the low-level qubit gate sequences needed to emulate ternary (3-level) systems on 2-qubit hardware. The code here is the only place allowed to use primitive qubit gates (CNOT, Rx, Ry, Rz, etc.). Higher-level modules must talk to this layer in terms of qutrit operations only.

Planned files and responsibilities

- `qubit_qutrit_encoder.py` — Data encoding and decoding between ternary values and 2-qubit states
  - Functions to implement: `encode_data_to_qutrits(a8_vectors: np.ndarray) -> QuantumCircuit/State`, `decode_qutrit_measurement(measurements) -> np.ndarray`
  - Encoding: Map ternary {-1, 0, +1} to the 2-qubit basis states |00>, |01>, |10>. Explicitly avoid the |11> state; use gate sequences that prevent amplitude leakage into |11>.
  - Decoding: Convert measured 2-qubit bitstrings (00, 01, 10) back to {-1, 0, +1} with confidence scores.

- `qutrit_gate_emulator.py` — Implementations of SU(3) and multi-qutrit gates using qubit gates
  - Functions to implement: `emulate_su3_gate(params)`, `emulate_two_qutrit_gate(params)`
  - Responsibilities: Provide a mapping from abstract SU(3) matrices to a short sequence of qubit gates (e.g., decomposition using Euler-like parameterization and controlled entangling gates).
  - Notes: Keep circuits shallow and provide parameter-shift-compatible decompositions where possible for gradient estimation.

Design contract (minimal)

- Inputs: A8 vectors or qutrit gate parameter sets
- Outputs: Qiskit/Cirq circuits or statevectors that higher-level code can execute or simulate
- Error modes: illegal basis mapping, amplitude leakage to |11>, unsupported gate parameter ranges

Edge cases to consider

- Hardware with different native gate sets: provide small adapter layer for different backends
- Noise and readout errors: include optional error mitigation helpers (readout calibration mapping between ideal and noisy counts)

Testing and validation

- Unit tests for `encode_data_to_qutrits` verifying no amplitude on |11> when encoding valid ternary data
- Tests for `decode_qutrit_measurement` to verify correct mapping across noisy samples

Implementation pointers

- Use Qiskit or Cirq primitives inside this layer only; avoid using those SDKs in higher-level code directly.
- Design the API to return backend-agnostic objects: e.g., a small domain object with `circuit` and `metadata` fields.

"How to implement" checklist

1. Define the mapping table between ternary values and 2-qubit basis states.
2. Implement `encode_data_to_qutrits` that emits a circuit (or statevector) per input sample.
3. Implement `emulate_su3_gate` decomposition into qubit gates.
4. Add tests that verify states and gate equivalence on a simulator.

Current status (implemented):

- `qubit_qutrit_encoder.py`: implemented `encode_data_to_qutrits` which maps {-1,0,1} to two-qubit basis states using X gates and returns Qiskit `QuantumCircuit` objects when Qiskit is available. `decode_qutrit_measurement` maps measured two-bit strings back to {-1,0,1}.
- `qutrit_gate_emulator.py`: currently contains stubs and placeholders for SU(3) and two-qutrit decompositions; full decompositions are TODO.

Quick demo: use the hello scripts in the repo root to validate encoding and decoding on the local Aer simulator.
