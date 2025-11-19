import struct
import sys
from pathlib import Path
from tools.my_gguf_reader import MyGGUFReader, I2_S_TYPE


def sample_i2s_blocks(gguf_path, tensor_name, n_blocks=8):
    reader = MyGGUFReader(gguf_path)
    if tensor_name not in reader.tensors:
        print(f"Tensor {tensor_name} not found")
        return
    info = reader.tensors[tensor_name]
    numel = int(info['numel'])
    shape = info['shape']
    print(f"Tensor: {tensor_name}, shape={shape}, numel={numel}, type={info['type']}")
    if info['type'] != I2_S_TYPE:
        print("Not an i2_s tensor; skipping")
        return
    # compute block size guess
    block_size = 128
    block_bytes = 4 + (block_size // 4)
    num_blocks = numel // block_size
    n = min(n_blocks, num_blocks)
    print(f"Sampling first {n} blocks (block_size={block_size}, block_bytes={block_bytes}, total_blocks={num_blocks})")
    with open(gguf_path, 'rb') as f:
        data_offset = reader.data_offset + info['offset']
        f.seek(data_offset)
        for i in range(n):
            hdr = f.read(4)
            if len(hdr) < 4:
                print(f"Couldn't read scale for block {i}")
                break
            d = struct.unpack('<f', hdr)[0]
            qbytes = f.read(block_size // 4)
            if len(qbytes) < (block_size // 4):
                print(f"Incomplete packed bytes for block {i}")
                break
            # decode nibbles
            counts = {0:0,1:0,2:0,3:0}
            for b in qbytes:
                for l in range(4):
                    q_l = (b >> (l*2)) & 3
                    counts[q_l] += 1
            print(f"Block {i}: scale d={d:.6e}, nibble_counts={counts}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python gguf_dequant_diag.py <gguf_path> [tensor_name]")
        sys.exit(1)
    gguf_path = sys.argv[1]
    tensor = sys.argv[2] if len(sys.argv) > 2 else 'blk.0.ffn_down.weight'
    sample_i2s_blocks(gguf_path, tensor)
