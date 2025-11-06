"""End-to-end smoke runner: BitNet -> A8 -> encode -> PQC -> simulator.

This script is intentionally small: it demonstrates the full local path and
prints minimal metrics. It uses the repo's SimulatorBackend and qutrit helpers.
"""
import numpy as np
import os
import sys
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from classical_backbone.bitnet_loader import load_bitnet_weights
from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits, decode_qutrit_measurement
from quantum_accelerator.qutrit_circuit import create_pqc_ansatz, get_param_count
from quantum_accelerator.backends import SimulatorBackend


def get_simple_tokenizer():
    """Simple tokenizer for demo purposes."""
    # In production, you'd use transformers tokenizer
    vocab = {
        '<pad>': 0, '<unk>': 1, '<s>': 2, '</s>': 3,
        'hello': 4, 'world': 5, 'quantum': 6, 'computer': 7,
        'the': 8, 'is': 9, 'a': 10, 'using': 11,
        'backend': 12, 'simulator': 13, 'yes': 14, 'no': 15,
        'output': 16, 'result': 17, 'answer': 18, 'question': 19
    }
    id_to_token = {v: k for k, v in vocab.items()}

    def encode(text):
        tokens = text.lower().split()
        return [vocab.get(t, vocab['<unk>']) for t in tokens]

    def decode(ids):
        return ' '.join([id_to_token.get(i, '<unk>') for i in ids])

    return encode, decode, vocab


def run_smoke(prompt: str, path: str = None):
    # load weights or wrapper
    w = load_bitnet_weights(path)

    a8 = None
    # prefer wrapper get_A8
    try:
        if hasattr(w, "get_A8"):
            a8 = w.get_A8(prompt)
    except Exception:
        a8 = None

    if a8 is None:
        print("Running in fallback mode.")
        # fallback deterministic projection
        a8 = load_bitnet_weights().__class__  # dummy to exercise loader
        # as a last resort create a deterministic ternary vector
        a8 = np.array([[1, 0, -1, 0, 1, 0, -1, 0]])

    # Ensure shape (N,8)
    a8 = np.atleast_2d(a8)

    from quantum_accelerator.encoder import encode_A8_to_circuits

    # Encode into circuits (prep circuits)
    circuits = encode_A8_to_circuits(a8, {})

    # Build PQC with zero params (just attach)
    num_qutrits = a8.shape[1]
    num_layers = 1
    param_count = get_param_count(num_qutrits, num_layers)
    params = np.zeros(param_count)

    full_circuits = []
    for qc in circuits:
        full_circuits.append(create_pqc_ansatz(qc, num_qutrits, num_layers, params))

    backend = SimulatorBackend()
    results = backend.run_circuit(full_circuits)

    # Print minimal metrics
    for i, r in enumerate(results):
        try:
            print(f"circuit[{i}] statevector norm: {np.linalg.norm(r.data) if hasattr(r, 'data') else 'N/A'}")
        except Exception:
            print(f"circuit[{i}] result: {r}")

    # Decode the output
    _, decode, vocab = get_simple_tokenizer()
    if results:
        result = results[0]
        counts = {}
        if hasattr(result, 'to_counts'):
            counts = result.to_counts()
        elif isinstance(result, dict):
            counts = result

        if counts:
            top_state = max(counts.items(), key=lambda kv: kv[1])[0]
            qubit_pair = top_state.replace(' ', '')[-2:]
            quantum_output = decode_qutrit_measurement([qubit_pair])[0]
            output_token_id = abs(quantum_output) % len(vocab)
            output_text = decode([output_token_id])
            print(f"Decoded output: {output_text}")


    from tools.resource_mapper import estimate_resources

    num_qubits_expected = a8.shape[1] * 2
    num_qubits, depth, ansatz_scale = estimate_resources(a8.shape[1])
    assert num_qubits == num_qubits_expected, f"Expected {num_qubits_expected} qubits, but got {num_qubits}"

    return results


if __name__ == "__main__":
    load_dotenv()
    bitnet_path = os.environ.get("BITNET_PATH")
    if not bitnet_path or not os.path.exists(bitnet_path):
        print("BITNET_PATH environment variable not set or file not found.")
        print("Falling back to deterministic mode.")
        bitnet_path = None

    prompt = "hello world"
    if len(sys.argv) > 1:
        prompt = ' '.join(sys.argv[1:])

    run_smoke(prompt, path=bitnet_path)