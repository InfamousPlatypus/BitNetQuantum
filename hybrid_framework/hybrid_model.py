"""Hybrid model glue code skeleton.

This module ties the classical backbone to the quantum accelerator. The
implementation is intentionally lightweight: it defines interfaces and stubs to
be filled in during development.
"""
from typing import Any, Sequence
import numpy as np
import os
from qutrit_utils import qubit_qutrit_encoder as encoder


class QuantumBackend:
    def run_circuit(self, circuit: Any, shots: int = 1024, optimization_level: int = 1, seed: int = None):
        raise NotImplementedError()


class LocalSimulatorBackend(QuantumBackend):
    """A very small wrapper around Qiskit Aer simulator.

    This backend is used when FORCE_SIMULATOR is true or when no IBM creds
    are provided. It avoids requiring qiskit imports until used.
    """
    def __init__(self):
        # Require AerSimulator for local simulation
        try:
            # prefer qiskit_aer package entrypoint if present
            try:
                from qiskit_aer import AerSimulator
                from qiskit import transpile
            except Exception:
                from qiskit.providers.aer import AerSimulator
                from qiskit import transpile
            self._sim = AerSimulator()
            self._transpile = transpile
        except Exception as e:
            self._sim = None
            self._transpile = None
            raise RuntimeError('AerSimulator not available. Install qiskit-aer.') from e

    def run_circuit(self, circuit: Any, shots: int = 1024, optimization_level: int = 1, seed: int = None):
        if self._sim is None:
            raise RuntimeError('AerSimulator not available. Install qiskit-aer.')
        # Accept a single circuit or list
        if isinstance(circuit, list):
            # Ensure stable experiment names so result.get_counts(name) works
            for i, c in enumerate(circuit):
                try:
                    if not getattr(c, 'name', None):
                        c.name = f'exp_{i}'
                except Exception:
                    pass
            tcs = [self._transpile(c, self._sim, optimization_level=optimization_level) for c in circuit]
            job = self._sim.run(tcs, shots=shots, seed_simulator=seed)
            res = job.result()
            counts_list = []
            for i, c in enumerate(circuit):
                name = getattr(c, 'name', None)
                try:
                    if name is not None:
                        counts = res.get_counts(name)
                    else:
                        counts = res.get_counts(i)
                except Exception:
                    # Try generic get_counts() and pick first available
                    try:
                        all_counts = res.get_counts()
                        if isinstance(all_counts, dict):
                            # deterministic order: sort keys
                            first_key = sorted(all_counts.keys())[0]
                            counts = all_counts.get(first_key, {})
                        else:
                            counts = all_counts
                    except Exception:
                        counts = {}
                counts_list.append(counts)
            return counts_list
        else:
            tc = self._transpile(circuit, self._sim, optimization_level=optimization_level)
            job = self._sim.run(tc, shots=shots, seed_simulator=seed)
            res = job.result()
            return res.get_counts()

    # Fallback simulator removed — AerSimulator is required for proper operation.


class HybridBitNetQNN:
    def __init__(self, bitnet_weights_path: str, pqc_params: np.ndarray, qbackend: QuantumBackend = None, num_layers: int = 1, num_qutrits: int = 1):
        self.bitnet_weights_path = bitnet_weights_path
        self.pqc_params = pqc_params
        self.num_layers = num_layers
        self.num_qutrits = num_qutrits
        # choose a backend depending on env
        force_sim = os.environ.get('FORCE_SIMULATOR', 'true').lower() in ('1','true','yes')
        if qbackend is not None:
            self.qbackend = qbackend
        elif force_sim:
            self.qbackend = LocalSimulatorBackend()
        else:
            # Fall back to local simulator if no real backend provided
            self.qbackend = LocalSimulatorBackend()

    def forward_pass_classical(self, input_batch: np.ndarray) -> np.ndarray:
        """Run the classical forward pass and return A8 vectors (placeholder)."""
        # If a bitnet_weights wrapper was attached and provides get_A8, use it
        try:
            bw = getattr(self, 'bitnet_weights', None)
            if bw is not None and hasattr(bw, 'get_A8'):
                return bw.get_A8(input_batch)
        except Exception:
            pass

        # Fallback: return a deterministic toy A8 (e.g., quantized mean)
        a8 = np.round(np.mean(input_batch, axis=1, keepdims=True)).astype(int)
        return a8

    def forward_pass_quantum(self, a8_batch: np.ndarray) -> np.ndarray:
        """Encode A8 and run PQC to get outputs.

        Uses `qutrit_utils.qubit_qutrit_encoder` to produce a circuit or descriptor
        then executes it on the selected backend.
        """
        preps = encoder.encode_data_to_qutrits(a8_batch, return_circuits=True)

        # Build circuits by attaching PQC to each prep using helper
        circuits = []
        for prep in preps:
            qc = self._attach_pqc_to_prep(prep, self.pqc_params)
            circuits.append(qc)

        # run circuits on the backend
        try:
            results = self.qbackend.run_circuit(circuits)
        except Exception:
            # If execution fails, return zeros of appropriate shape
            return np.zeros((a8_batch.shape[0], 1))

        # results is a list of counts dicts from Aer; decode a simple measurement
        from qutrit_utils.qubit_qutrit_encoder import decode_qutrit_measurement
        outputs = []
        for counts in results:
            if not counts or not isinstance(counts, dict):
                outputs.append(0)
                continue
            top = max(counts.items(), key=lambda kv: kv[1])[0]
            bitstr = top.replace(' ', '')
            key = bitstr[-2:]
            val = decode_qutrit_measurement([key])[0]
            outputs.append(val)

        return np.array(outputs).reshape(-1, 1)

    # Helper APIs used by training scripts
    def _build_prep_circuit_from_a8(self, a8_vector: np.ndarray):
        """Build a prep QuantumCircuit for a single A8 vector."""
        circuits = encoder.encode_data_to_qutrits(np.atleast_2d(a8_vector), return_circuits=True)
        return circuits[0]

    def _attach_pqc_to_prep(self, prep_circuit, params: Sequence[float]):
        """Attach the current PQC ansatz (with params) to a prep circuit and return the full circuit."""
        try:
            from quantum_accelerator.qutrit_circuit import create_pqc_ansatz
        except Exception:
            return prep_circuit
        num_qubits = prep_circuit.num_qubits if hasattr(prep_circuit, 'num_qubits') else 0
        num_qutrits = max(1, num_qubits // 2)
        qc = create_pqc_ansatz(prep_circuit, num_qutrits, 1, params)
        return qc
