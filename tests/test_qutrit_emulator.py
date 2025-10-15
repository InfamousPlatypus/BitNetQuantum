import numpy as np
from qutrit_utils.qutrit_gate_emulator import emulate_su3_gate, emulate_two_qutrit_gate
from qutrit_utils.qubit_qutrit_encoder import ternary_to_basis
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit import transpile
try:
    from qiskit_aer import AerSimulator
except Exception:
    from qiskit.providers.aer import AerSimulator


def test_su3_emulator_preserves_subspace_and_unitarity():
    qc_frag = emulate_su3_gate([0.3, 0.5, -0.2, 0.1, 0.7, 0.2], (0, 1))
    num_q = qc_frag.num_qubits
    sim = AerSimulator(method='statevector')

    logical_states = [(0, 0), (0, 1), (1, 0)]
    M = np.zeros((3, 3), dtype=complex)
    leakage = 0.0
    for i, ls in enumerate(logical_states):
        prep = QuantumCircuit(num_q)
        if ls[0] == 1:
            prep.x(0)
        if ls[1] == 1:
            prep.x(1)
        circ = prep.compose(qc_frag)
        circ = transpile(circ, sim)
        sv = Statevector.from_instruction(circ)
        for j, target in enumerate(logical_states):
            idx = int(''.join(str(b) for b in reversed(target)), 2)
            M[j, i] = sv.data[idx]
        idx11 = int(''.join(str(b) for b in reversed((1, 1))), 2)
        leakage += abs(sv.data[idx11]) ** 2

    # allow some leakage for the pragmatic emulator
    assert leakage < 5e-2, f"Leakage too high: {leakage}"
    mtm = M.conj().T @ M
    assert np.allclose(mtm, np.eye(3), atol=5e-2), f"Mapping not unitary on encoded subspace: {mtm}"


def test_two_qutrit_emulator_no_excessive_leakage():
    qc_frag = emulate_two_qutrit_gate([0.4, -0.2, 0.1], ((0, 1), (2, 3)))
    num_q = qc_frag.num_qubits
    sim = AerSimulator(method='statevector')

    logical_pairs = []
    for a in [(0, 0), (0, 1), (1, 0)]:
        for b in [(0, 0), (0, 1), (1, 0)]:
            logical_pairs.append((a, b))

    total_leak = 0.0
    for lp in logical_pairs:
        prep = QuantumCircuit(num_q)
        if lp[0][0] == 1:
            prep.x(0)
        if lp[0][1] == 1:
            prep.x(1)
        if lp[1][0] == 1:
            prep.x(2)
        if lp[1][1] == 1:
            prep.x(3)
        circ = prep.compose(qc_frag)
        circ = transpile(circ, sim)
        sv = Statevector.from_instruction(circ)
        prob_in_subspace = 0.0
        for a in [(0, 0), (0, 1), (1, 0)]:
            for b in [(0, 0), (0, 1), (1, 0)]:
                bits = a + b
                idx = int(''.join(str(bi) for bi in reversed(bits)), 2)
                prob_in_subspace += abs(sv.data[idx]) ** 2
        total_leak += (1.0 - prob_in_subspace)

    avg_leak = total_leak / len(logical_pairs)
    assert avg_leak < 1e-1, f"Average leakage too high: {avg_leak}"


