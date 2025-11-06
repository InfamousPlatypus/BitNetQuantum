# TODO — BitNetQuantum (prioritized)

This file lists remaining work, prioritized, with exact file targets and quick commands to run/verify. Estimated effort is a rough single-person estimate.

## High priority — required for robust E2E (simulate → hardware-ready)
1. Device/backend abstraction (complete simulator + vendor adapters)
   - Files: `quantum_accelerator/backends.py`, `quantum_accelerator/adapters.py`
   - Deliverable: stable `Backend` interface (run_circuits(circuits, shots, options)) and a tested `QiskitRuntimeAdapter`.
   - Verify: run smoke runner with adapter stub replaced by adapter.
   - Est: 2–6 hours.

2. Canonical encoder (A8 → circuit parameters)
   - Files: `quantum_accelerator/encoder.py`, refine `qutrit_utils/qubit_qutrit_encoder.py`
   - Deliverable: deterministic mapping, documented API `encode_A8_to_circuits(a8_batch, config)`.
   - Verify: sample A8 → circuits; run on `SimulatorBackend` and check expected outputs.
   - Est: 2–4 hours.

3. End-to-end smoke test (small, reproducible) - IN PROGRESS
   - Files: `tools/run_smoke_quantum.py` (exists) — expand to exercise encoder + backend + measurable metric.
   - Deliverable: one-command smoke that prints A8, circuit summary, and results.
   - Verify: `tools/run_smoke_quantum.py` returns stable output.
   - Notes: Integrated tokenizer and decoding. Uses `.env` for configuration (BITNET_PATH, SHOW_CIRCUIT).
   - Est: 1–2 hours.

## Medium priority — robustness & reproducibility
4. Measurement-error mitigation and noise-aware compilation
   - Files: `quantum_accelerator/backends.py`, new `quantum_accelerator/mitigation.py`
   - Deliverable: simple calibration matrix + apply inverse to probabilities.
   - Verify: controlled test circuit with known expectation; mitigation reduces error.
   - Est: 4–8 hours.

5. Resource mapper / scaling policy
   - Files: `tools/resource_mapper.py`
   - Deliverable: function mapping A8 size → qubits, depth budget, recommended ansatz scale.
   - Verify: outputs plausible resource estimates for common sizes.
   - Est: 3–6 hours.

6. CI / simulator tests
   - Files: `.github/workflows/ci.yml`
   - Deliverable: run smoke + unit tests on push/PR using a lightweight simulator (qiskit Aer).
   - Est: 2–4 hours.

## Low priority — hardware integration & polishing
7. Full QiskitRuntime adapter with credentials & docs
   - Files: `quantum_accelerator/adapters.py` (extend), `README.md` add credential guide
   - Deliverable: adapter using `IBMQ`/`qiskit_ibm_runtime.Client`, documented env variables.
   - Est: 3–8 hours (requires credentials + test device).

8. Improved SU(3) fidelity and optimized decompositions
   - Files: `qutrit_utils/qutrit_gate_emulator.py`
   - Deliverable: higher-fidelity decompositions, unit tests comparing to ideal qutrit matrices.
   - Est: 8–24 hours (research + tuning).

9. Production BitNet forward
   - Files: `classical_backbone/bitnet_loader.py` (if integrating via local BitNet clone)
   - Deliverable: high-performance forward or wrapper to trusted runtime
   - Est: depends on approach (4–40 hours).

## Short actionable checklist (next 7 days)
- Today:
  1. Finalize canonical encoder and wire smoke runner (1–2 days).
  2. Add Backend interface and finish SimulatorBackend (same day).
- Next:
  3. Add simple mitigation module and integrate into backend (1–2 days).
  4. Add CI to run smoke and unit tests (1 day).
- Later:
  5. Implement Qiskit runtime adapter and resource mapper, iterate SU(3) (remaining days).

## Quick commands
- Run smoke:  
  - `.\.venv\Scripts\python.exe tools\run_smoke_quantum.py`
- Run tests:  
  - `.\.venv\Scripts\python.exe -m pytest -q`

## Notes / assumptions
- We simulate on Aer by default. Hardware adapters are optional; credentials must be supplied via env (`IBM_API_KEY`, `IBM_INSTANCE`, `IBM_BACKEND`) and not committed.
- BitNet wrapper provides `get_A8`; quantization strategy is configurable via `BitNetConfig`.
