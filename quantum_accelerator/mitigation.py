import numpy as np
from typing import Dict

def apply_calibration(counts: Dict[str, int], calibration_matrix: np.ndarray) -> Dict[str, float]:
    """Applies error mitigation using a calibration matrix.

    Args:
        counts: A dictionary of measurement counts (e.g., {'00': 100, '01': 50, '10': 30, '11': 20}).
        calibration_matrix: A 2x2 calibration matrix.

    Returns:
        A dictionary of mitigated probabilities.
    """
    # Convert counts to probabilities
    total_shots = sum(counts.values())
    probabilities = {key: count / total_shots for key, count in counts.items()}

    # Apply the inverse of the calibration matrix
    try:
        inverse_matrix = np.linalg.inv(calibration_matrix)
    except np.linalg.LinAlgError:
        # Handle the case where the matrix is not invertible
        return probabilities

    mitigated_probabilities = {}
    for outcome, prob in probabilities.items():
        # Convert bitstring to index
        index = int(outcome, 2)
        # Apply the inverse matrix
        mitigated_prob = 0
        for i in range(len(outcome)):
            mitigated_prob += inverse_matrix[index][i] * probabilities.get(bin(i)[2:].zfill(len(outcome)), 0)
        mitigated_probabilities[outcome] = mitigated_prob

    return mitigated_probabilities
