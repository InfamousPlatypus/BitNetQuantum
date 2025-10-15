# classical_backbone

Purpose

This directory contains the classical model backbone and data preprocessing code. Its main responsibilities are:

- Loading the huge BitNet foundation model weights (the 2B-parameter, 1.58-bit format) and providing a fast forward pass for feature extraction.
- Implementing the logic to extract the 8-bit activation (A8) vector that feeds into the quantum accelerator.
- Providing utilities to validate, preprocess, and serialize A8 vectors so the quantum encoder can consume them reliably.

Planned files and responsibilities

- `bitnet_loader.py` — Loader and lightweight inference utilities
  - Functions to implement: `load_bitnet_weights(path: str) -> BitNetWeights`, `bitlinear_forward(weights, inputs) -> activations`
  - Responsibilities: Efficiently map 1.58-bit packed weights to numeric tensors. Implement specialized kernels if necessary (PyTorch custom ops, JAX XLA primitives) to handle the W1.58A8 matrix multiplication.
  - Notes: Provide a streaming loader that lazily maps weight shards to CPU/GPU memory to avoid excessive RAM usage.

- `data_preprocessor.py` — Preprocessing pipeline and A8 extractor
  - Functions to implement: `load_input_data(path: str) -> Dataset`, `get_A8_activations(model, dataset) -> np.ndarray`
  - Responsibilities: Run a trimmed forward pass up to the final linear layer, quantize activations to 8-bit A8 vectors, perform optional normalization, and serialize to disk.
  - Notes: A8 vectors must be deterministic and include a small metadata header with source sample id, dtype, scale, and quantization params.

Design contract (minimal)

- Inputs: raw tokenized input batches (numpy arrays or PyTorch tensors), path to weight shards
- Outputs: A8 feature vectors as numpy arrays shaped (batch_size, 8) or (batch_size, feature_dim) depending on the selected mapping
- Error modes: missing weights file, corrupted shard, OOM during loading

Edge cases to consider

- Missing or partial weight shards: implement checksum and shard re-download
- Large batch sizes that exceed GPU memory: fall back to CPU streaming
- Non-deterministic activations due to mixed precision: ensure fixed seeds and deterministic kernels where possible

Testing and validation

- Provide a small unit test that runs `get_A8_activations` on a deterministic toy model and asserts reproducible outputs.
- Add a smoke script `run_loader_smoke.py` (optional) to verify weights load and a small forward pass completes.

Implementation pointers

- Prefer PyTorch for initial implementation because of wide support for custom CUDA ops; use JAX only if you need XLA compilation for extreme performance.
- Store weight metadata alongside binary shards: version, expected float ranges, checksum, and shape.

"How to implement" checklist

1. Create `BitNetWeights` data structure with lazy shard mapping.
2. Implement `load_bitnet_weights` to return `BitNetWeights`.
3. Implement `bitlinear_forward` that accepts `BitNetWeights` and inputs, computes A8 activations.
4. Add `data_preprocessor.py` to run and serialize A8 vectors.

References

- README.md (project root)
- Consider using memory-mapped files for very large weight shards.
