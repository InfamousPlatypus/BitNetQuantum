"""Tiny fully-quantum QNN proof-of-concept (skeleton).

This script can be run with `--train` to run a tiny VQA on a toy dataset.
"""
import argparse
import numpy as np

def create_qnn_classifier(num_qubits: int, params: np.ndarray):
    # Placeholder descriptor
    return {"num_qubits": num_qubits, "params": list(params)}

def initialize_qnn_weights(seed: int = 0, param_count: int = 8) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.randn(param_count)

def train_tiny(num_steps: int = 5):
    params = initialize_qnn_weights()
    for i in range(num_steps):
        print(f"Training step {i+1}/{num_steps}")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', action='store_true')
    args = p.parse_args()
    if args.train:
        train_tiny()
