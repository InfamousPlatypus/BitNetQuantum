import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add classical_backbone to the python path
sys.path.insert(0, str(Path(__file__).parent.parent))

from classical_backbone.bitnet_loader import load_bitnet_weights

if __name__ == "__main__":
    from dotenv import dotenv_values
    config = dotenv_values(".env")
    bitnet_path = config.get("BITNET_PATH")
    print(f"BITNET_PATH from .env: {bitnet_path}")
    if not bitnet_path or not os.path.exists(bitnet_path):
        print("BITNET_PATH environment variable not set or file not found.")
        sys.exit(1)

    print(f"Loading model from: {bitnet_path}")
    model = load_bitnet_weights(bitnet_path)
    if isinstance(model, dict) and model.get("status") == "gguf-load-failed":
        print("Failed to load GGUF file.")
    elif hasattr(model, "tensors"):
        print("Tensors loaded successfully:")
        for name, tensor in model.tensors.items():
            print(f"  - {name}: {tensor.shape}")
    else:
        print("Loaded model has no tensors attribute.")