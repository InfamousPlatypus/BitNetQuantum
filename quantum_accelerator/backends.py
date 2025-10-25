"""Simple backend abstraction for local simulation.

Provides a SimulatorBackend with a minimal interface expected by the hybrid
pipeline: run_circuit(list_of_circuits, shots=1024) -> list of results/statevectors.
"""
from typing import Any, List
import logging

_log = logging.getLogger(__name__)

try:
    from qiskit import transpile
    from qiskit import Aer
    from qiskit.quantum_info import Statevector
    AER_AVAILABLE = True
except Exception:
    AER_AVAILABLE = False


class SimulatorBackend:
    def __init__(self, backend_name: str = "aer_simulator_statevector"):
        self.backend_name = backend_name
        self._sim = None
        if AER_AVAILABLE:
            try:
                self._sim = Aer.get_backend(backend_name)
            except Exception:
                # transpile and statevector extraction can still be used
                self._sim = None

    def run_circuit(self, circuits: List[Any], shots: int = 1024) -> List[Any]:
        """Execute a list of Qiskit QuantumCircuit-like objects.

        Returns a list of Statevector or counts-like results depending on availability.
        """
        results = []
        if not isinstance(circuits, list):
            circuits = [circuits]

        for qc in circuits:
            if AER_AVAILABLE and self._sim is not None:
                try:
                    tc = transpile(qc, self._sim)
                    # optional noise-aware compilation could be applied here
                    job = self._sim.run(tc, shots=shots)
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

            # Fallback: if qiskit Statevector available, compute directly
            try:
                from qiskit.quantum_info import Statevector

                sv = Statevector.from_instruction(qc)
                results.append(sv)
                continue
            except Exception:
                _log.exception("Failed to simulate circuit via Statevector.from_instruction")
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
