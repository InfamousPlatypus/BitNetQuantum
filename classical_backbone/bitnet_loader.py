"""BitNet loader skeleton.

This module contains a minimal loader that can optionally import the external
BitNet repository if present under ./BitNet.
"""
from typing import Any
import os
import importlib.util
import importlib.machinery
import sys
import hashlib
import numpy as np


def load_bitnet_weights(path: str = None) -> Any:
    """Attempt to import the BitNet package from a local clone.

    If path is None, attempt to read BITNET_PATH from environment.
    Returns the imported module object or a placeholder dict if not found.
    """
    if path is None:
        path = os.environ.get('BITNET_PATH', 'BitNet')
    # If the path points to a GGUF file, attempt to load it (or provide a fallback wrapper)
    if os.path.isfile(path) and path.lower().endswith('.gguf'):
        return _load_gguf_wrapper(path)

    if not os.path.isdir(path):
        return {'status': 'no-bitnet', 'path': path}

    # Try to import as a package by adding its parent to sys.path
    pkg_path = os.path.abspath(path)
    parent = os.path.dirname(pkg_path)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    pkg_name = os.path.basename(pkg_path)
    try:
        mod = importlib.import_module(pkg_name)
        return mod
    except Exception as e:
        # Fallback: attempt to load __init__.py directly
        init_py = os.path.join(pkg_path, '__init__.py')
        if os.path.exists(init_py):
            spec = importlib.util.spec_from_file_location(pkg_name, init_py)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
        return {'status': 'import-failed', 'path': path, 'error': str(e)}

def bitlinear_forward(weights: Any, inputs):
    """Attempt to produce A8 activations from provided weights or wrapper.

    Behavior:
    - If `weights` exposes `get_A8`, call it and return its result.
    - If `weights` is a module, attempt to call a list of common entrypoints ('get_A8','infer','forward','predict','bitlinear_forward').
    - Otherwise, fall back to a deterministic random projection seeded from the object's identity so results are reproducible.

    The returned array should have shape (N, 8) when possible. Values are integers in {-1,0,1} where appropriate.
    """
    import numpy as np
    # ensure inputs is numpy array
    x = np.asarray(inputs)
    n = x.shape[0]

    # If weights is a GGUF wrapper with get_A8
    try:
        if hasattr(weights, 'get_A8') and callable(getattr(weights, 'get_A8')):
            out = weights.get_A8(x)
            out = np.asarray(out)
            # ensure shape (N,8)
            if out.ndim == 1:
                out = out.reshape(n, -1)
            return out
    except Exception:
        pass

    # If weights is a module-like object, try common inference functions
    tried = []
    common_names = ['get_A8', 'infer', 'forward', 'predict', 'bitlinear_forward']
    for name in common_names:
        try:
            func = getattr(weights, name, None)
            if func is not None and callable(func):
                res = func(x)
                res = np.asarray(res)
                if res.ndim == 1:
                    res = res.reshape(n, -1)
                return res
        except Exception:
            tried.append(name)
            continue

    # Last resort: deterministic random projection seeded from weights identity
    try:
        # derive a seed from the repr of the weights object or its path
        repr_bytes = repr(weights).encode('utf-8')
        import hashlib
        h = hashlib.sha256(repr_bytes).digest()
        seed = int.from_bytes(h[:4], 'little')
    except Exception:
        seed = 0

    rng = np.random.RandomState(seed)
    in_dim = int(np.prod(x.shape[1:])) if x.ndim > 1 else max(1, x.size)
    proj = rng.randn(in_dim, 8)
    flat = x.reshape(n, -1)
    if flat.shape[1] != proj.shape[0]:
        if flat.shape[1] < proj.shape[0]:
            pad = np.zeros((n, proj.shape[0] - flat.shape[1]))
            flatp = np.hstack([flat, pad])
        else:
            flatp = flat[:, :proj.shape[0]]
    else:
        flatp = flat
    raw = flatp.dot(proj)
    out = np.tanh(raw / (np.std(raw, axis=1, keepdims=True) + 1e-6))
    q = np.sign(out) * (np.abs(out) > 0.33)
    return q.astype(int)


def _load_gguf_wrapper(gguf_path: str) -> Any:
    """Return a small wrapper object for a GGUF model file.

    Behavior:
    - If `llama_cpp` is available, attempt to load the GGUF model via Llama and provide a `get_A8(inputs)` method that returns embeddings (if available) or a generated vector.
    - Otherwise, use a deterministic fallback that seeds a PRNG from the GGUF file bytes and generates a reproducible A8 (8-value ternary vector per sample).

    The wrapper exposes attributes:
      - model_path: original path
      - get_A8(inputs: np.ndarray) -> np.ndarray shape (N,8)
    """
    class GGUFWrapper:
        def __init__(self, path: str):
            self.model_path = path
            self._llama = None
            # try to load llama_cpp if present
            try:
                from llama_cpp import Llama  # type: ignore
                try:
                    self._llama = Llama(model_path=path)
                except Exception:
                    # Llama exists but failed to instantiate (e.g., unsupported model) — leave _llama None
                    self._llama = None
            except Exception:
                self._llama = None
            # compute a deterministic seed from file bytes for fallback
            try:
                with open(path, 'rb') as fh:
                    data = fh.read()
                h = hashlib.sha256(data).digest()
                self._seed = int.from_bytes(h[:4], 'little')
            except Exception:
                self._seed = 0

        def get_A8(self, inputs: Any) -> np.ndarray:
            """Return an (N,8) array of ternary values (-1,0,1) representing A8 activations.

            If a Llama instance is available and supports an embedding API, it will be used.
            Otherwise a deterministic PRNG-based projection is returned so the GGUF file
            influences outputs reproducibly.
            """
            x = np.asarray(inputs)
            n = x.shape[0]
            # Try using Llama embeddings if available
            if self._llama is not None:
                try:
                    # Many llama_cpp versions provide an embeddings API; try several names
                    if hasattr(self._llama, 'embed'):
                        emb = self._llama.embed([" ".join(map(str, row.tolist())) for row in x])
                        vecs = np.array(emb)
                    elif hasattr(self._llama, 'embeddings'):
                        vecs = np.array(self._llama.embeddings([" ".join(map(str, row.tolist())) for row in x]))
                    elif hasattr(self._llama, 'create_embedding'):
                        vecs = np.array([self._llama.create_embedding(text=" ".join(map(str, row.tolist())))['data'][0]['embedding'] for row in x])
                    else:
                        vecs = None
                    if vecs is not None:
                        # reduce/normalize embedding to 8 ternary values
                        out = []
                        for v in vecs:
                            # project to 8 dims
                            if v.size >= 8:
                                proj = v[:8]
                            else:
                                # pad if needed
                                proj = np.concatenate([v, np.zeros(8 - v.size)])
                            # normalize and quantize to {-1,0,1}
                            p = np.tanh(proj / (np.std(proj) + 1e-6))
                            q = np.sign(p) * (np.abs(p) > 0.33)
                            out.append(q.astype(int))
                        return np.vstack(out)
                except Exception:
                    # Any failure falls through to deterministic fallback
                    pass

            # Deterministic fallback: seed PRNG with gguf-derived seed and produce 8 ternary values per sample
            rng = np.random.RandomState(self._seed)
            # Create a random projection matrix shaped (input_dim, 8)
            in_dim = int(np.prod(x.shape[1:])) if x.ndim > 1 else max(1, x.size)
            proj = rng.randn(in_dim, 8)
            flat = x.reshape(n, -1)
            # If input dimensionality differs from proj, tile/truncate
            if flat.shape[1] != proj.shape[0]:
                if flat.shape[1] < proj.shape[0]:
                    # pad inputs with zeros
                    pad = np.zeros((n, proj.shape[0] - flat.shape[1]))
                    flatp = np.hstack([flat, pad])
                else:
                    flatp = flat[:, :proj.shape[0]]
            else:
                flatp = flat
            raw = flatp.dot(proj)
            # normalize and quantize to {-1,0,1}
            out = np.tanh(raw / (np.std(raw, axis=1, keepdims=True) + 1e-6))
            q = np.sign(out) * (np.abs(out) > 0.33)
            return q.astype(int)

    return GGUFWrapper(gguf_path)
