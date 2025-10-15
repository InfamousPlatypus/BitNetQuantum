# Running Guide — BitNetQuantum (quickstart)

This document explains how to run the local smoke test, what to expect, and how this repo could be wrapped into a chatbot-like service.

## Quickstart (Windows PowerShell)
1. Create and activate the venv (if not already):
   - `.\scripts\create_venv.ps1`
   - `.\.venv\Scripts\Activate.ps1`

2. Verify Aer is available:
   - `.\.venv\Scripts\python.exe -c "from qiskit.providers.aer import AerSimulator; print('Aer OK')"`

3. Optional: set environment variables (use `.env` or PowerShell session):
   - `($env:BITNET_PATH = 'path\to\ggml-model-i2_s.gguf')`
   - `($env:BITNET_GGUF_SEED = '42')`
   - `($env:BITNET_A8_THRESHOLD = '0.33')`
   - `($env:BITNET_LOG_LEVEL = 'INFO')`

4. Run the smoke script:
   - `.\.venv\Scripts\python.exe tools\run_smoke_quantum.py`

## What the smoke script does (high level)
- Loads BitNet weights or a GGUF wrapper: `load_bitnet_weights(BITNET_PATH)`
- Produces A8 (N×8) activations via `get_A8(...)` (or deterministic fallback)
- Quantizes A8 → ternary {-1,0,1} (configurable via `BitNetConfig`)
- Encodes ternary A8 into qutrit/qubit basis (two physical qubits per qutrit)
- Builds a small PQC ansatz and attaches it to the preparation circuit
- Runs circuits on local `SimulatorBackend` (Aer preferred)
- Prints a concise summary (A8 sample, circuit size, and result: counts or statevector metric)

## Expected output (example)
- Console will show something like:
  - A8 (sample): `[[ 1, 0, -1, 0, 0, 1, -1, 0 ]]`
  - Circuit info: `num_qubits=4, depth=30, parameters=12`
  - Simulation result: either counts (shots) or statevector norm:
    - `Counts: {'00...': 512, '10...': 512}`
    - or `Statevector norm check: 1.0000`
  - Decoded sample prediction (per-qutrit expectation or decoded most-frequent ternary)

## Quick troubleshooting
- If Aer import fails: ensure `qiskit-aer==0.17.2` is installed in the active venv.
- If BitNet GGUF not found: ensure `BITNET_PATH` points to the gguf file or to a local BitNet Python package.
- If outputs look trivial/constant: try increasing PQC layers, or use `BitNetConfig` to change quantization (per-column/per-row/topk).

## Can this be a chatbot?
Yes — the smoke runner or the core call chain can be wrapped into a lightweight service that accepts text or numeric input and returns decoded quantum outputs.

- Concept: HTTP endpoint (Flask/FastAPI) that:
  1. Accepts input text or features
  2. Calls `load_bitnet_weights()` / `bitlinear_forward()` → `get_A8(...)`
  3. Encodes A8 → circuits
  4. Runs on `SimulatorBackend.run_circuits(...)`
  5. Returns JSON with A8, circuit summary, and decoded prediction

- Minimal conceptual sketch (server):
  - Start a process with the venv activated.
  - Expose a POST `/infer` endpoint that runs the chain and returns results.
  - Add request throttling and job-queueing for safety (long-running sim).

- Security: do not expose hardware credentials via public endpoints. Use server-side env vars and limit access.

## Example: programmatic call (Python)
Use this pattern from your app to get a prediction (inside venv):

`python`
```python
from classical_backbone.bitnet_loader import load_bitnet_weights, bitlinear_forward, BitNetConfig
from quantum_accelerator.backends import SimulatorBackend
from quantum_accelerator.qutrit_circuit import create_pqc_ansatz
from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits
import numpy as np

cfg = BitNetConfig(proj_dim=8, quant_method='threshold', quant_threshold=0.33)
m = load_bitnet_weights('path/to/model.gguf', config=cfg)
x = np.array([[0.1, 0.2, -0.3]])  # example input
a8 = bitlinear_forward(m, x, config=cfg)
prep = encode_data_to_qutrits(a8)      # returns QuantumCircuit with prep+meas placeholders
pqc = create_pqc_ansatz(prep, num_qutrits=1, num_layers=2, params=np.random.rand(4))
backend = SimulatorBackend()
res = backend.run_circuits([pqc], shots=1024)
print(res)  # counts or statevector result
```

## Next steps (if you want more)
- I can add a small Flask/FastAPI wrapper for chatbot-like usage with one endpoint and an example Postman collection.
- I can make smoke runner return JSON and add a simple web UI.
- I can implement the Qiskit runtime adapter to prepare for hardware runs (requires credentials).

