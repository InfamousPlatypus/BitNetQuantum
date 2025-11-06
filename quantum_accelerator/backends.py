"""Simple backend abstraction for local simulation.

Provides a SimulatorBackend with a minimal interface expected by the hybrid
pipeline: run_circuit(list_of_circuits, shots=1024) -> list of results/statevectors.
"""
import os
from typing import Any, List
import logging

_log = logging.getLogger(__name__)

try:
    from qiskit import transpile
    from qiskit_aer import Aer
    from qiskit.quantum_info import Statevector
    AER_AVAILABLE = True
except Exception as e:
    print(f"Failed to import qiskit.Aer: {e}")
    AER_AVAILABLE = False


class SimulatorBackend:
    def __init__(self, backend_name: str = "aer_simulator"):
        self.backend_name = backend_name
        self._sim = None
        if AER_AVAILABLE:
            try:
                self._sim = Aer.get_backend(backend_name)
                print("Aer simulator backend loaded successfully.")
            except Exception as e:
                print(f"Failed to get Aer backend: {e}")
                # transpile and statevector extraction can still be used
                self._sim = None

    def run_circuit(self, circuits: List[Any], shots: int = 1024) -> List[Any]:
        """Execute a list of Qiskit QuantumCircuit-like objects.

        Returns a list of counts-like results.
        """
        results = []
        if not isinstance(circuits, list):
            circuits = [circuits]

        for qc in circuits:
            if os.environ.get("SHOW_CIRCUIT", "false").lower() == "true":
                print("=========================================")
                print("Quantum Circuit:")
                print(qc)
                print("=========================================")

            if AER_AVAILABLE and self._sim is not None:
                try:
                    tc = transpile(qc, self._sim)
                    # optional noise-aware compilation could be applied here
                    job = self._sim.run(tc, shots=shots)
                    counts = job.result().get_counts(tc)
                    results.append(counts)
                except Exception as e:
                    _log.debug("Aer run failed: %s", e)
                    results.append(None)
            else:
                _log.error("Aer simulator not available. Please install qiskit-aer.")
                results.append(None)

        return results


from quantum_accelerator.mitigation import apply_calibration

def simple_error_mitigation(counts: dict) -> dict:
    """A tiny (toy) error mitigation: renormalize counts and return the most-likely assignment.

    Note: This is a placeholder. Real mitigation uses calibration matrices and shot-level postprocessing.
    """
    if not counts:
        return {}

    # Dummy calibration matrix for testing
    calibration_matrix = np.array([[0.9, 0.1], [0.1, 0.9]])
    mitigated_counts = apply_calibration(counts, calibration_matrix)
    return mitigated_counts
