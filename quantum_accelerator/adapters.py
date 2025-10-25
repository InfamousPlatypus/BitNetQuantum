"""Vendor adapter stubs for running circuits on real hardware.

These adapters are placeholders showing how to implement a production adapter for
Qiskit Runtime or other vendors. They intentionally do not include credentials.
"""
from typing import Any, List
import logging

_log = logging.getLogger(__name__)

class QiskitRuntimeAdapter:
    """Stub for Qiskit Runtime adapter.

    To implement: instantiate Qiskit Runtime client (requires IBM token in env or config)
    and provide run_circuit(circuits, shots) that returns counts or statevectors.
    """
    def __init__(self, provider=None, backend_name: str = "ibm_qasm_simulator"):
        self.provider = provider
        self.backend_name = backend_name

    def run_circuit(self, circuits: List[Any], shots: int = 1024) -> List[Any]:
        # Example pseudocode (not implemented):
        # from qiskit_ibm_runtime import QiskitRuntimeService  # Uncomment and install to use real hardware
        # service = QiskitRuntimeService(channel="ibm_quantum", instance="your_instance") # Replace with your instance
        # backend = service.get_backend(self.backend_name)
        # job = backend.run(circuits, shots=shots)
        # results = job.result()
        # return results

        from qiskit import transpile
        from qiskit import Aer
        from qiskit.quantum_info import Statevector

        results = []
        backend = Aer.get_backend(self.backend_name)

        for qc in circuits:
            try:
                tc = transpile(qc, backend)
                job = backend.run(tc, shots=shots)
                # try to get statevector if available
                try:
                    sv = job.result().get_statevector(tc)
                    results.append(sv)
                    continue
                except Exception:
                    # fallback to counts
                    counts = job.result().get_counts(tc)
                    results.append(counts)
                    continue
            except Exception as e:
                _log.debug("Aer run failed: %s", e)
                results.append(None)

        return results
