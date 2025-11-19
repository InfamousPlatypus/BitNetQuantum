import struct
import numpy as np
from tools.my_gguf_reader import MyGGUFReader, I2_S_TYPE
import math


def dequant_raw(data: bytes, num_elements: int, endian: str = 'little', scale_mul: float = 1.0,
                replace_extremes: bool = True, normalize: bool = False):
    block_size = 128
    block_bytes = 4 + (block_size // 4)
    num_blocks = (num_elements + block_size - 1) // block_size

    scales = np.empty(num_blocks, dtype=np.float64)
    for i in range(num_blocks):
        off = i * block_bytes
        fmt = '<f' if endian == 'little' else '>f'
        scales[i] = struct.unpack_from(fmt, data, off)[0] * scale_mul

    finite = np.isfinite(scales)
    candidate = scales[finite]
    good_mask = (np.abs(candidate) > 1e-8) & (np.abs(candidate) < 1e8)
    median_good = float(np.median(np.abs(candidate[good_mask]))) if np.any(good_mask) else 1e-2

    # expand
    deq = np.zeros(num_elements, dtype=np.float32)
    offset = 0
    for i in range(num_blocks):
        d = float(scales[i])
        if replace_extremes and not (np.isfinite(d) and (1e-8 < abs(d) < 1e8)):
            sign = -1.0 if d < 0 else 1.0
            d = sign * median_good

        packed = data[offset+4:offset+block_bytes]
        offset += block_bytes

        qs = np.frombuffer(packed, dtype=np.uint8)
        q0 = (qs & 0x3).astype(np.int8)
        q1 = ((qs >> 2) & 0x3).astype(np.int8)
        q2 = ((qs >> 4) & 0x3).astype(np.int8)
        q3 = ((qs >> 6) & 0x3).astype(np.int8)

        block_vals = np.empty(block_size, dtype=np.float32)
        block_vals[0::4] = d * (q0.astype(np.float32) - 1.0)
        block_vals[1::4] = d * (q1.astype(np.float32) - 1.0)
        block_vals[2::4] = d * (q2.astype(np.float32) - 1.0)
        block_vals[3::4] = d * (q3.astype(np.float32) - 1.0)

        start = i * block_size
        end = min(start + block_size, num_elements)
        deq[start:end] = block_vals[:end-start]

    if normalize:
        abs_med = float(np.median(np.abs(deq)))
        target_med = 0.1
        if abs_med > 1e2 or (abs_med > 0 and abs_med < 1e-8):
            scale_fix = target_med / max(abs_med, 1e-30)
            deq = deq * np.float32(scale_fix)

    return deq


def stats(arr: np.ndarray):
    a = arr.ravel()
    return {
        'min': float(np.min(a)),
        'max': float(np.max(a)),
        'median_abs': float(np.median(np.abs(a))),
        'mean': float(np.mean(a)),
        'std': float(np.std(a)),
        'p01': float(np.percentile(a, 1)),
        'p10': float(np.percentile(a, 10)),
        'p90': float(np.percentile(a, 90)),
        'p99': float(np.percentile(a, 99)),
    }


def try_candidates(gguf_path: str, tensor_name: str):
    reader = MyGGUFReader(gguf_path)
    if tensor_name not in reader.tensors:
        print(f"Tensor '{tensor_name}' not found. Available tensors: {list(reader.tensors.keys())[:20]}")
        return

    info = reader.tensors[tensor_name]
    if info['type'] != I2_S_TYPE:
        print(f"Tensor {tensor_name} is not i2_s type (type={info['type']}).")
        return

    num_elements = int(info['numel'])
    with open(gguf_path, 'rb') as f:
        f.seek(reader.data_offset + info['offset'])
        num_blocks = (num_elements + 127) // 128
        data_size = num_blocks * 36
        data = f.read(data_size)

    candidates = [
        ('little', 1.0, True, True),
        ('little', 1.0, True, False),
        ('little', 2.0 ** -8, True, False),
        ('little', 2.0 ** -8, False, False),
        ('big', 2.0 ** -8, False, False),
    ]

    print(f"Running dequant candidates for tensor '{tensor_name}' (elements={num_elements}, blocks={num_blocks})")
    for endian, mul, repl, norm in candidates:
        try:
            deq = dequant_raw(data, num_elements, endian=endian, scale_mul=mul,
                              replace_extremes=repl, normalize=norm)
            s = stats(deq)
            print(f"\nCandidate: endian={endian}, scale_mul={mul}, replace_extremes={repl}, normalize={norm}")
            for k, v in s.items():
                print(f"  {k}: {v:.6e}")
        except Exception as e:
            print(f"  Candidate failed: {e}")


if __name__ == '__main__':
    import sys
    gguf = 'ggml-model-i2_s.gguf'
    tensor = 'blk.0.ffn_down.weight'
    if len(sys.argv) > 1:
        tensor = sys.argv[1]
    try:
        try_candidates(gguf, tensor)
    except Exception as e:
        print(f"Error running candidates: {e}")
        raise
