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
        # - transpile circuits for target
        # - submit to runtime/quantum backend
        # - wait for job and return results
        _log.info("QiskitRuntimeAdapter.run_circuit called — implement provider and credentials before using")
        return [None for _ in circuits]
