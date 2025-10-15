"""VQA optimizer utilities (skeleton).

This module contains very small helper functions to compute a loss from
measurement outcomes and perform a single optimizer step using a classical
optimizer. Detailed parameter-shift gradient estimation will be added later.
"""
from typing import Tuple, Sequence, List, Callable
import numpy as np


def calculate_loss(measurements: np.ndarray, targets: np.ndarray) -> float:
    """Compute a simple MSE loss between decoded measurements and targets."""
    measurements = np.asarray(measurements, dtype=float)
    targets = np.asarray(targets, dtype=float)
    return float(((measurements - targets) ** 2).mean())


def _expectation_from_counts(counts: dict) -> float:
    """Compute a scalar expectation for a sample by averaging qutrit expectations.

    For each observed bitstring (key), split into 2-bit chunks from the right
    (qubit-0 is rightmost in Qiskit bitstrings) and map each chunk to {-1,0,1}.
    Then compute the per-qutrit expectation by summing over counts and average
    across qutrits to return a single scalar per sample. This keeps the caller
    API unchanged (scalar per sample) while supporting multiple qutrits.
    """
    if not counts:
        return 0.0
    mapping = {"00": -1.0, "01": 0.0, "10": 1.0}
    total = sum(counts.values())
    if total == 0:
        return 0.0

    # We'll sum expectations per qutrit and then average
    qutrit_sums = None
    for bitstr, ct in counts.items():
        bs = bitstr.replace(' ', '')
        # ensure even length
        if len(bs) % 2 != 0:
            # pad left with '0'
            bs = '0' + bs
        # Partition into 2-bit chunks from the rightmost bits
        chunks = [bs[max(0, len(bs) - 2*(i+1)):len(bs) - 2*i] for i in range(len(bs)//2)]
        # chunks list is from least-significant to most-significant qutrit
        vals = [mapping.get(ch, 0.0) for ch in chunks]
        if qutrit_sums is None:
            qutrit_sums = np.zeros(len(vals))
        # accumulate weighted by count
        qutrit_sums[:len(vals)] += np.array(vals) * ct

    # convert sums to expectations per qutrit
    qutrit_exps = qutrit_sums / float(total)
    # return average across qutrits as a scalar prediction
    return float(np.mean(qutrit_exps))


# Simple optimizer state kept globally to maintain API compatibility with existing callers
_ADAM_STATE = None


class _AdamState:
    def __init__(self, size: int, lr: float = 0.05, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.m = np.zeros(size)
        self.v = np.zeros(size)
        self.t = 0
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    def step(self, params: np.ndarray, grads: np.ndarray) -> np.ndarray:
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grads
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grads ** 2)
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        step = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return params - step


def vqa_training_step(params: np.ndarray, circuits_builder: Callable[[Sequence[float]], List], backend, targets: np.ndarray, lr: float = 0.05) -> Tuple[np.ndarray, dict]:
    """Perform one VQA training step using batched parameter-shift rule.

    Keeps API (params, circuits_builder, backend, targets, lr) and returns (new_params, metrics).
    """
    global _ADAM_STATE
    params = np.asarray(params, dtype=float)
    shift = np.pi / 2.0

    # Build base circuits
    base_circuits = circuits_builder(params)
    all_shifted = []
    num_samples = len(base_circuits)

    # For each parameter build p+ batch then p- batch (each containing num_samples circuits)
    for i in range(len(params)):
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[i] += shift
        p_minus[i] -= shift
        all_shifted.extend(circuits_builder(p_plus))
        all_shifted.extend(circuits_builder(p_minus))

    # Run base + shifted in one call when possible
    all_circuits = base_circuits + all_shifted
    results = backend.run_circuit(all_circuits)

    n_base = len(base_circuits)
    base_counts = results[:n_base]
    shifted_counts = results[n_base:]

    exps = np.array([_expectation_from_counts(c) for c in base_counts])
    loss = calculate_loss(exps, targets)

    # Compute gradients
    n_params = len(params)
    grads = np.zeros(n_params)
    # shifted_counts layout: [p0_plus samples..., p0_minus samples..., p1_plus..., p1_minus..., ...]
    for i in range(n_params):
        start = i * 2 * num_samples
        plus_block = shifted_counts[start: start + num_samples]
        minus_block = shifted_counts[start + num_samples: start + 2 * num_samples]
        plus_exps = np.array([_expectation_from_counts(c) for c in plus_block])
        minus_exps = np.array([_expectation_from_counts(c) for c in minus_block])
        dfdp = 0.5 * (plus_exps - minus_exps)
        grads[i] = (2.0 * (exps - targets) * dfdp).mean()

    if _ADAM_STATE is None or _ADAM_STATE.m.shape[0] != n_params:
        _ADAM_STATE = _AdamState(n_params, lr=lr)

    new_params = _ADAM_STATE.step(params, grads)
    metrics = {"loss": float(loss)}
    return new_params, metrics

