import struct
import numpy as np
from pathlib import Path
from tools.my_gguf_reader import MyGGUFReader

GGUF_PATH = 'ggml-model-i2_s.gguf'
TARGET_TENSOR = 'blk.0.ffn_down.weight'
SAMPLE_BLOCKS = 64

def analyze_headers(path, tensor_name, sample_blocks=SAMPLE_BLOCKS):
    reader = MyGGUFReader(path)
    if tensor_name not in reader.tensors:
        raise KeyError(f"Tensor '{tensor_name}' not found in GGUF")
    info = reader.tensors[tensor_name]
    numel = int(info['numel'])
    num_blocks = (numel + 127) // 128
    to_read = min(num_blocks, sample_blocks)

    raw_blocks = []
    with open(path, 'rb') as f:
        f.seek(reader.data_offset + info['offset'])
        for i in range(to_read):
            block = f.read(36)
            if len(block) != 36:
                break
            hdr = block[:4]
            packed = block[4:]
            raw_blocks.append((hdr, packed))

    # Interpret headers several ways and score them
    candidates = {}

    def collect_interp(name, fn):
        vals = []
        for hdr, _ in raw_blocks:
            try:
                v = fn(hdr)
            except Exception:
                v = float('nan')
            vals.append(v)
        arr = np.array(vals, dtype=np.float64)
        finite = np.isfinite(arr)
        count_finite = int(np.sum(finite))
        if count_finite:
            med = float(np.median(np.abs(arr[finite])))
            std = float(np.std(arr[finite]))
            reasonable = np.sum((np.abs(arr[finite]) > 1e-8) & (np.abs(arr[finite]) < 1e8))
        else:
            med = float('nan'); std = float('nan'); reasonable = 0
        candidates[name] = {
            'vals': arr, 'count_finite': count_finite, 'median_abs': med,
            'std': std, 'reasonable': int(reasonable)
        }

    # Candidate interpretations
    collect_interp('float_le', lambda b: struct.unpack('<f', b)[0])
    collect_interp('float_be', lambda b: struct.unpack('>f', b)[0])
    collect_interp('int32_le', lambda b: float(struct.unpack('<i', b)[0]))
    collect_interp('uint32_le', lambda b: float(struct.unpack('<I', b)[0]))

    # Also try scaled variants of float_le by powers of two (to detect integer-shifted exponents)
    for k in range(-8, 9):
        name = f'float_le*2^{k}'
        collect_interp(name, lambda b, k=k: struct.unpack('<f', b)[0] * (2.0 ** k))

    # Collect nibble distributions across sampled blocks to report pollution/values
    nibble_counts = {0:0,1:0,2:0,3:0}
    for _, packed in raw_blocks:
        qs = np.frombuffer(packed, dtype=np.uint8)
        for q in qs:
            nibble_counts[(q & 0x3)] += 1
            nibble_counts[((q >> 2) & 0x3)] += 1
            nibble_counts[((q >> 4) & 0x3)] += 1
            nibble_counts[((q >> 6) & 0x3)] += 1

    # Score candidates: prefer higher reasonable counts and median_abs within [1e-6,1e6]
    scored = []
    for name, info_c in candidates.items():
        reasonable = info_c['reasonable']
        med = info_c['median_abs']
        score = reasonable
        # bonus if median is in a plausible magnitude range
        if np.isfinite(med) and (1e-6 < med < 1e6):
            score += 0.1
        scored.append((score, name, info_c))

    scored.sort(reverse=True, key=lambda x: x[0])

    # Print a compact report
    print('GGUF header analysis report')
    print('Tensor:', tensor_name)
    print('Sampled blocks:', len(raw_blocks))
    print('\nNibble counts (across packed-data sample):', nibble_counts)
    print('\nTop candidate header interpretations:')
    for sc, name, info_c in scored[:6]:
        print(f"- {name}: score={sc:.3f}, finite={info_c['count_finite']}, reasonable={info_c['reasonable']}, median_abs={info_c['median_abs']:.6e}, std={info_c['std']:.6e}")
        # show first 8 values
        sample_vals = np.array(info_c['vals'][:8])
        print('  sample:', [float(x) for x in sample_vals])

    # Return the scored list for programmatic consumption
    return scored, nibble_counts

if __name__ == '__main__':
    p = Path(GGUF_PATH)
    if not p.exists():
        print('GGUF file not found at', GGUF_PATH)
    else:
        scored, nibs = analyze_headers(GGUF_PATH, TARGET_TENSOR)
        # write a small JSON-like output
        out = Path('gguf_header_analysis_report.txt')
        with open(out, 'w', encoding='utf-8') as fh:
            fh.write('Header analysis for tensor: ' + TARGET_TENSOR + '\n')
            fh.write('Nibble counts: ' + str(nibs) + '\n')
            for sc, name, info_c in scored[:10]:
                fh.write(f"{name}: score={sc:.3f}, finite={info_c['count_finite']}, reasonable={info_c['reasonable']}, median_abs={info_c['median_abs']:.6e}\n")
        print('\nWROTE', out)
