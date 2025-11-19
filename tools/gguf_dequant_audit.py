import os
import numpy as np
from pathlib import Path

# ensure local tools package is importable
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tools.my_gguf_reader import MyGGUFReader

GGUF = os.environ.get('GGUF_PATH', 'ggml-model-i2_s.gguf')
OUT = Path('gguf_dequant_audit.txt')

def find_candidate_tensors(reader):
    keys = list(reader.tensors.keys())
    # heuristics: common substrings
    subs = ['emb', 'embed', 'wte', 'token', 'proj', 'ffn', 'down', 'up', 'weight']
    cand = [k for k in keys if any(s in k.lower() for s in subs)]
    # include first few tensors if none match
    if not cand:
        cand = keys[:10]
    return cand

def summarize_array(arr: np.ndarray):
    a = arr.ravel().astype(np.float64)
    finite = np.isfinite(a)
    out = {
        'shape': arr.shape,
        'dtype': str(arr.dtype),
        'count': a.size,
        'finite_count': int(np.sum(finite)),
    }
    if np.any(finite):
        af = a[finite]
        out.update({
            'min': float(np.min(af)),
            'max': float(np.max(af)),
            'mean': float(np.mean(af)),
            'median': float(np.median(af)),
            'median_abs': float(np.median(np.abs(af))),
            'std': float(np.std(af)),
            'sample0': float(af[0]) if af.size>0 else None,
        })
    return out

def main():
    if not Path(GGUF).exists():
        print('GGUF not found at', GGUF)
        return
    reader = MyGGUFReader(GGUF)
    cand = find_candidate_tensors(reader)
    lines = []
    lines.append(f'GGUF audit file: {GGUF}\n')
    lines.append(f'Found {len(reader.tensors)} tensors; {len(cand)} candidates selected:\n')
    for name in cand:
        try:
            tensor = reader.get_tensor(name)
        except Exception as e:
            lines.append(f"- {name}: ERROR reading tensor: {e}\n")
            continue
        info = summarize_array(tensor)
        lines.append(f"- {name}: shape={info['shape']} dtype={info['dtype']} count={info['count']} finite={info['finite_count']}\n")
        if 'min' in info:
            lines.append(f"    min={info['min']:.6e} max={info['max']:.6e} mean={info['mean']:.6e} median_abs={info['median_abs']:.6e} std={info['std']:.6e}\n")
            # small sample
            sample = tensor.ravel()[:16]
            lines.append('    sample[0:16] = ' + ', '.join([f'{float(x):.6e}' for x in sample]) + '\n')
    OUT.write_text('\n'.join(lines), encoding='utf-8')
    print('WROTE', OUT)

if __name__ == '__main__':
    main()
