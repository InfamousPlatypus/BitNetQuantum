"""BitNet loader skeleton with safer defaults, logging and deterministic behavior.

This module attempts to be robust for two modes of operation:
- Importing a local BitNet Python package (via BITNET_PATH or explicit path)
- Loading a GGUF file and exposing a lightweight `get_A8` wrapper for embeddings/fallback

Changes and safeguards implemented:
- Stable seed derivation from file metadata when possible (not repr-based)
- Chunked hashing for large GGUF files
- Uses numpy.random.default_rng for modern RNG API
- Deterministic pad/truncate/reshape behavior for 1-D outputs
- Input validation and helpful logging of failures
"""

from typing import Any, Optional, Sequence, Union, Tuple
from dataclasses import dataclass, field
import os
import importlib.util
import sys
import hashlib
from pathlib import Path
import logging
import numpy as np

_log = logging.getLogger(__name__)

# Respect an env var for quick local debugging; library code should not call basicConfig
env_level = os.environ.get("BITNET_LOG_LEVEL")
if env_level:
    try:
        _log.setLevel(getattr(logging, env_level.upper()))
    except Exception:
        _log.setLevel(logging.INFO)


@dataclass
class BitNetConfig:
    """Small configuration object for BitNet loader behaviour.

    proj_dim: projection/output dimension for A8-like features (default 8)
    seed_override: optional integer to override derived seed
    text_only_embeddings: if True, only attempt llama embeddings for textual inputs
    embedding_priority: ordered tuple of method names to try on llama instance
    """
    proj_dim: int = 8
    seed_override: Optional[int] = None
    text_only_embeddings: bool = False
    embedding_priority: Tuple[str, ...] = field(default_factory=lambda: ("embed", "embeddings", "create_embedding"))
    # quantization method for mapping floats -> ternary {-1,0,1}
    quant_method: str = "threshold"  # other options: 'topk', 'median'
    quant_threshold: float = 0.33
    quant_strategy: str = "per-row"  # 'per-row' or 'global'
    # multiplier used when computing per-column thresholds (threshold * col_std)
    quant_col_std_mult: float = 1.0


def _stable_seed_from_descriptor(desc: Any) -> int:
    """Create a stable 32-bit seed from a descriptor (path/module/name).

    For file-like descriptors prefer absolute path + mtime + size. This is
    stable across Python runs on the same file and avoids using repr() which
    can vary between interpreters.
    """
    try:
        # If desc is a path-like string to an existing file, use file metadata
        if isinstance(desc, (str, Path)) and os.path.exists(str(desc)):
            st = os.stat(str(desc))
            base = f"{os.path.abspath(desc)}:{st.st_mtime_ns}:{st.st_size}"
        # If desc is a module or object with __file__, use that
        elif hasattr(desc, "__file__") and os.path.exists(getattr(desc, "__file__")):
            p = os.path.abspath(getattr(desc, "__file__"))
            st = os.stat(p)
            base = f"{p}:{st.st_mtime_ns}:{st.st_size}"
        else:
            base = repr(desc)
        h = hashlib.sha256(base.encode("utf-8")).digest()
        return int.from_bytes(h[:4], "little")
    except Exception:
        return 0


def load_bitnet_weights(path: str = None, config: Optional[BitNetConfig] = None) -> Any:
    # backward-compatible signature; optional BitNetConfig may be passed via kwargs in future
    
    """Attempt to import the BitNet package from a local clone or return a GGUF wrapper.

    If path is None, this checks the BITNET_PATH environment variable and falls
    back to a default 'BitNet' directory. Returns either an imported module or a
    small wrapper/dict describing failure.
    """
    if path is None:
        path = os.environ.get("BITNET_PATH", "BitNet")

    # GGUF file shortcut
    if os.path.isfile(path) and str(path).lower().endswith(".gguf"):
        try:
            return _load_gguf_wrapper(path, config=config)
        except Exception:
            _log.exception("Failed to construct GGUF wrapper for %s", path)
            return {"status": "gguf-load-failed", "path": path}

    if not os.path.isdir(path):
        _log.debug("BitNet path missing: %s", path)
        return {"status": "no-bitnet", "path": path}

    pkg_path = os.path.abspath(path)
    parent = os.path.dirname(pkg_path)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    pkg_name = os.path.basename(pkg_path)
    try:
        mod = __import__(pkg_name)
        return mod
    except Exception as e:
        _log.debug("Import %s failed: %s", pkg_name, e)
        # try loading __init__.py directly
        init_py = os.path.join(pkg_path, "__init__.py")
        if os.path.exists(init_py):
            try:
                spec = importlib.util.spec_from_file_location(pkg_name, init_py)
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)  # type: ignore
                    return mod
            except Exception:
                _log.exception("Direct load of %s failed", init_py)
        return {"status": "import-failed", "path": path, "error": str(e)}


def _ensure_array_inputs(x: Any) -> np.ndarray:
    """Validate and normalize inputs to a 2-D numpy array of shape (N, features).

    Accepts scalars, 1-D arrays (treated as batch of scalars) and 2-D arrays.
    Raises TypeError for unsupported input types (e.g., arbitrary objects).
    """
    # Accept strings and sequences of strings too — they will be handled by wrappers
    if isinstance(x, (str, bytes)):
        # single textual input -> treat as single-row object array
        return np.array([[x]], dtype=object)

    arr = np.asarray(x)
    if arr.dtype == object:
        # If it's an object array, ensure contents are uniform (strings or numbers)
        kinds = {getattr(i, "__class__", type(i)).__name__ for i in arr.reshape(-1)}
        # allow simple builtins like 'str' or numeric types
        if not all(isinstance(i, (str, bytes, int, float, bool, np.generic)) for i in arr.reshape(-1)):
            raise TypeError("Unsupported object array passed to BitNet input; expected numeric or string-like values")

    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim >= 3:
        # flatten trailing dims into a single feature axis
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def _pad_or_truncate_cols(mat: np.ndarray, target_cols: int = 8) -> np.ndarray:
    n, cols = mat.shape
    if cols == target_cols:
        return mat
    if cols < target_cols:
        pad = np.zeros((n, target_cols - cols), dtype=mat.dtype)
        return np.hstack([mat, pad])
    return mat[:, :target_cols]


def _safe_reshape_to_n_by_8(arr: np.ndarray, n: int) -> np.ndarray:
    """Safely reshape/pad/truncate a 1-D or 2-D array into shape (n,8).

    Rules:
    - If 1-D and length == n*8 -> reshape(n,8)
    - If 1-D and length divisible by n -> reshape(n, -1) then pad/truncate to 8
    - Otherwise pad/truncate to exactly 8 columns deterministically
    """
    a = np.asarray(arr)
    if a.ndim == 1:
        if a.size == n * 8:
            return a.reshape(n, 8)
        if a.size % n == 0:
            mat = a.reshape(n, -1)
            return _pad_or_truncate_cols(mat, 8)
        # pad/truncate raw vector to n*8
        if a.size < n * 8:
            pad = np.zeros(n * 8 - a.size, dtype=a.dtype)
            v = np.concatenate([a, pad])
        else:
            v = a[: n * 8]
        return v.reshape(n, 8)
    if a.ndim == 2:
        return _pad_or_truncate_cols(a, 8)
    # fallback: flatten then pad
    flat = a.reshape(-1)
    if flat.size < n * 8:
        pad = np.zeros(n * 8 - flat.size)
        flat = np.concatenate([flat, pad])
    flat = flat[: n * 8]
    return flat.reshape(n, 8)


def _get_threshold_eps(threshold: Optional[float], eps: Optional[float]) -> tuple[float, float]:
    """Resolve threshold and eps from explicit args or environment defaults."""
    t = threshold if threshold is not None else float(os.environ.get("BITNET_A8_THRESHOLD", 0.33))
    e = eps if eps is not None else float(os.environ.get("BITNET_A8_EPS", 1e-6))
    return t, e


def quantize_to_ternary(arr: np.ndarray, method: str = "threshold", threshold: float = 0.33, strategy: str = "per-row") -> np.ndarray:
    """Deterministic mapping from real-valued array to {-1,0,1}.

    - method='threshold': apply sign after thresholding absolute value
    - method='median': values above median -> 1, below -1, near median -> 0
    - method='topk': for each row, set top K magnitudes to +/-1 and rest 0 (not implemented K selection here)
    """
    a = np.asarray(arr, dtype=float)
    if method == "threshold":
        out = np.zeros_like(a)
        if strategy == "per-row":
            # threshold applies per element using given threshold
            mask = np.abs(a) > threshold
            out[mask] = np.sign(a[mask])
            return out.astype(int)
        elif strategy == "per-column":
            # compute per-column threshold as multiplier * std(column)
            if a.ndim == 1:
                col = a
                col_std = np.std(col)
                t = threshold * (col_std if col_std > 0 else 1.0)
                mask = np.abs(col) > t
                out[mask] = np.sign(col[mask])
                return out.astype(int)
            else:
                col_std = np.std(a, axis=0, keepdims=True)
                # avoid zeros
                col_std = np.where(col_std > 0, col_std, 1.0)
                t = threshold * col_std * getattr(globals().get('BitNetConfig', None), 'quant_col_std_mult', 1.0)
                mask = np.abs(a) > t
                out[mask] = np.sign(a[mask])
                return out.astype(int)
        else:
            # global threshold
            mask = np.abs(a) > threshold
            out[mask] = np.sign(a[mask])
            return out.astype(int)
    elif method == "median":
        if a.ndim == 1:
            med = np.median(a)
            out = np.zeros_like(a)
            out[a > med] = 1
            out[a < med] = -1
            return out.astype(int)
        else:
            if strategy == "per-row":
                out = np.zeros_like(a)
                meds = np.median(a, axis=1, keepdims=True)
                out[a > meds] = 1
                out[a < meds] = -1
                return out.astype(int)
            else:
                med = np.median(a)
                out = np.zeros_like(a)
                out[a > med] = 1
                out[a < med] = -1
                return out.astype(int)
    else:
        # fallback to threshold
        mask = np.abs(a) > threshold
        out = np.zeros_like(a)
        out[mask] = np.sign(a[mask])
        return out.astype(int)


def bitlinear_forward(weights: Any, inputs: Any, *, threshold: Optional[float] = None, eps: Optional[float] = None, rng: Optional[np.random.Generator] = None, config: Optional[BitNetConfig] = None) -> np.ndarray:
    """Attempt to produce A8 activations from provided weights or wrapper.

    Returns an int ndarray of shape (N,8) with values in {-1,0,1}.
    """
    x = _ensure_array_inputs(inputs)
    n = x.shape[0]
    threshold, eps = _get_threshold_eps(threshold, eps)

    # Prefer explicit get_A8 on wrapper/weights
    try:
        if hasattr(weights, "get_A8") and callable(getattr(weights, "get_A8")):
            # try to pass config-aware args if supported
            try:
                out = weights.get_A8(x, threshold=threshold, eps=eps, rng=rng)
            except TypeError:
                try:
                    out = weights.get_A8(x, threshold=threshold, eps=eps)
                except TypeError:
                    out = weights.get_A8(x)
            out = np.asarray(out)
            # If values are float, quantize according to config
            cfg = config if config is not None else BitNetConfig()
            if np.issubdtype(out.dtype, np.floating):
                out = quantize_to_ternary(out, method=cfg.quant_method, threshold=cfg.quant_threshold, strategy=cfg.quant_strategy)
            out = _safe_reshape_to_n_by_8(out, n)
            return out.astype(int)
    except Exception:
        _log.exception("weights.get_A8 failed; falling back to common entrypoints")

    # Try common entrypoints
    common_names = ["get_A8", "infer", "forward", "predict", "bitlinear_forward"]
    for name in common_names:
        func = getattr(weights, name, None)
        if func is None or not callable(func):
            continue
        try:
            # try to pass threshold/eps if supported
            try:
                if "threshold" in getattr(func, "__code__", ()).co_varnames:
                    res = func(x, threshold=threshold, eps=eps)
                else:
                    res = func(x)
            except Exception:
                res = func(x)
            res = np.asarray(res)
            res = _safe_reshape_to_n_by_8(res, n)
            return res.astype(int)
        except Exception:
            _log.debug("weights.%s failed; trying next", name)
            continue

    # Deterministic fallback: stable seed and default_rng
    seed = _stable_seed_from_descriptor(weights)
    rng = rng if rng is not None else np.random.default_rng(seed)
    in_dim = int(np.prod(x.shape[1:])) if x.ndim > 1 else max(1, x.size)
    proj = rng.standard_normal((in_dim, 8))

    # Coerce inputs to numeric. If inputs contain non-numeric (e.g. text),
    # create a deterministic per-row numeric vector using a stable per-row seed
    flat = x.reshape(n, -1)
    try:
        # fast path: all numeric
        flat_num = flat.astype(float)
    except Exception:
        flat_num = np.zeros((n, in_dim), dtype=float)
        for i in range(n):
            # join row elements into a single string descriptor
            try:
                row_text = " ".join(map(str, flat[i].tolist()))
            except Exception:
                row_text = repr(flat[i])
            row_seed = _stable_seed_from_descriptor(row_text)
            combined = (int(row_seed) ^ int(seed)) & 0xFFFFFFFF
            row_rng = np.random.default_rng(combined)
            flat_num[i, :] = row_rng.standard_normal(in_dim)

    # pad/truncate to match projection input dim
    if flat_num.shape[1] != proj.shape[0]:
        if flat_num.shape[1] < proj.shape[0]:
            pad = np.zeros((n, proj.shape[0] - flat_num.shape[1]), dtype=float)
            flatp = np.hstack([flat_num, pad])
        else:
            flatp = flat_num[:, :proj.shape[0]]
    else:
        flatp = flat_num
    raw = flatp.dot(proj)
    # stable normalization: per-row with fallback to global std
    row_std = np.std(raw, axis=1, keepdims=True)
    global_std = np.std(raw) if np.std(raw) > 0 else 1.0
    row_std = np.where(row_std > eps, row_std, global_std)
    out = np.tanh(raw / (row_std + 1e-12))
    q = np.sign(out) * (np.abs(out) > threshold)
    return q.astype(int)


def _load_gguf_wrapper(gguf_path: str, config: Optional[BitNetConfig] = None) -> Any:
    """Return a small wrapper object for a GGUF model file.

    The wrapper exposes `model_path` and `get_A8(inputs)`.
    Uses chunked hashing to avoid loading entire file into memory.
    """

    class GGUFWrapper:
        def __init__(self, path: str, cfg: Optional[BitNetConfig] = None):
            self.model_path = path
            self._llama = None
            # try to instantiate llama_cpp.Llama if available
            try:
                from llama_cpp import Llama  # type: ignore

                try:
                    self._llama = Llama(model_path=path)
                except Exception:
                    _log.debug("llama_cpp present but instantiation failed for %s", path)
                    self._llama = None
            except Exception:
                self._llama = None

            # chunked hash for stable seed
            try:
                h = hashlib.sha256()
                with open(path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                digest = h.digest()
                self._seed = int.from_bytes(digest[:4], "little")
            except Exception:
                _log.exception("Failed to hash GGUF file for seed; using 0")
                self._seed = 0
            # allow runtime override from env
            so = os.environ.get("BITNET_GGUF_SEED")
            if so:
                try:
                    self._seed = int(so)
                except Exception:
                    pass
            # configuration defaults
            self._cfg = cfg if cfg is not None else BitNetConfig()

        def get_A8(self, inputs: Any, *, threshold: Optional[float] = None, eps: Optional[float] = None, rng: Optional[np.random.Generator] = None) -> np.ndarray:
            threshold, eps = _get_threshold_eps(threshold, eps)
            x = _ensure_array_inputs(inputs)
            n = x.shape[0]

            # If a Llama instance exists and inputs look like text, try embeddings
            if self._llama is not None:
                try:
                    texts = None
                    if x.dtype.kind in ("U", "S", "O"):
                        texts = [" ".join(map(str, row.tolist())) for row in x]
                    if texts is not None and (not self._cfg.text_only_embeddings or x.dtype.kind in ("U", "S", "O")):
                        vecs = None
                        for method in self._cfg.embedding_priority:
                            if hasattr(self._llama, method):
                                try:
                                    fn = getattr(self._llama, method)
                                    if method == "create_embedding":
                                        vecs = np.array([fn(text=t)["data"][0]["embedding"] for t in texts])
                                    else:
                                        vecs = np.asarray(fn(texts))
                                    break
                                except Exception:
                                    _log.debug("llama method %s failed, trying next", method)
                        if vecs is not None:
                            out = []
                            for v in vecs:
                                pd = getattr(self._cfg, 'proj_dim', 8)
                                if v.size >= pd:
                                    proj = v[:pd]
                                else:
                                    proj = np.concatenate([v, np.zeros(pd - v.size)])
                                q_raw = np.tanh(proj / (np.std(proj) + eps))
                                qm = getattr(self._cfg, 'quant_method', 'threshold')
                                qt = getattr(self._cfg, 'quant_threshold', threshold)
                                qs = getattr(self._cfg, 'quant_strategy', 'per-row')
                                out.append(quantize_to_ternary(q_raw, method=qm, threshold=qt, strategy=qs).astype(int))
                            return np.vstack(out)
                except Exception:
                    _log.exception("llama_cpp embedding attempt failed; falling back")

            # Deterministic fallback using PRNG seeded from file hash
            rng = rng if rng is not None else np.random.default_rng(self._seed if self._cfg.seed_override is None else self._cfg.seed_override)
            in_dim = int(np.prod(x.shape[1:])) if x.ndim > 1 else max(1, x.size)
            proj = rng.standard_normal((in_dim, self._cfg.proj_dim))

            flat = x.reshape(n, -1)
            try:
                flat_num = flat.astype(float)
            except Exception:
                flat_num = np.zeros((n, in_dim), dtype=float)
                for i in range(n):
                    try:
                        row_text = " ".join(map(str, flat[i].tolist()))
                    except Exception:
                        row_text = repr(flat[i])
                    row_seed = _stable_seed_from_descriptor(row_text)
                    combined = (int(row_seed) ^ int(self._seed)) & 0xFFFFFFFF
                    row_rng = np.random.default_rng(combined)
                    flat_num[i, :] = row_rng.standard_normal(in_dim)

            if flat_num.shape[1] != proj.shape[0]:
                if flat_num.shape[1] < proj.shape[0]:
                    pad = np.zeros((n, proj.shape[0] - flat_num.shape[1]))
                    flatp = np.hstack([flat_num, pad])
                else:
                    flatp = flat_num[:, :proj.shape[0]]
            else:
                flatp = flat_num
            raw = flatp.dot(proj)
            row_std = np.std(raw, axis=1, keepdims=True)
            global_std = np.std(raw) if np.std(raw) > 0 else 1.0
            row_std = np.where(row_std > eps, row_std, global_std)
            out = np.tanh(raw / (row_std + 1e-12))
            qm = getattr(self._cfg, 'quant_method', 'threshold')
            qt = getattr(self._cfg, 'quant_threshold', threshold)
            qs = getattr(self._cfg, 'quant_strategy', 'per-row')
            q = quantize_to_ternary(out, method=qm, threshold=qt, strategy=qs)
            return q.astype(int)

    return GGUFWrapper(gguf_path, cfg=config)
