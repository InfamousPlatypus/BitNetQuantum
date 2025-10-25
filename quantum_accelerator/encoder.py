import numpy as np
from typing import List, Any

def encode_A8_to_circuits(a8_batch: np.ndarray, config: dict) -> List[Any]:
    """Encodes a batch of A8 vectors into quantum circuits.

    Args:
        a8_batch: A numpy array of shape (batch_size, 8) representing the A8 vectors.
        config: A dictionary containing configuration parameters.

    Returns:
        A list of quantum circuits.
    """
    from qutrit_utils.qubit_qutrit_encoder import encode_data_to_qutrits
    circuits = encode_data_to_qutrits(a8_batch, return_circuits=True)
    return circuits
