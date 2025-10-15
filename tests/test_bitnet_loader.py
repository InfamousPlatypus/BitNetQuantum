import os
import tempfile
import hashlib
import numpy as np
from classical_backbone import bitnet_loader as bl


def test_safe_reshape_exact_length():
    v = np.arange(16)
    out = bl._safe_reshape_to_n_by_8(v, 2)
    assert out.shape == (2, 8)
    assert out[0, 0] == 0 and out[1, -1] == 15


def test_safe_reshape_pad_truncate():
    v = np.arange(10)
    out = bl._safe_reshape_to_n_by_8(v, 2)
    assert out.shape == (2, 8)
    # original values preserved per-row (reshape then pad per-row)
    assert out[0, :5].tolist() == [0, 1, 2, 3, 4]
    assert out[1, :5].tolist() == [5, 6, 7, 8, 9]


def test_gguf_wrapper_seed_determinism():
    # create a small temp file and compute expected seed
    with tempfile.NamedTemporaryFile(delete=False) as fh:
        fh.write(b"smallggufcontent")
        path = fh.name
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        expected_seed = int.from_bytes(h.digest()[:4], "little")
        w = bl._load_gguf_wrapper(path)
        assert hasattr(w, "_seed")
        assert w._seed == expected_seed
    finally:
        os.unlink(path)


def test_bitlinear_forward_deterministic_fallback():
    weights = object()  # descriptor-based seed
    x = np.ones((3, 4))
    out1 = bl.bitlinear_forward(weights, x)
    out2 = bl.bitlinear_forward(weights, x)
    assert np.array_equal(out1, out2)
    assert out1.shape == (3, 8)
    # values only in {-1,0,1}
    assert set(np.unique(out1)).issubset({-1, 0, 1})
