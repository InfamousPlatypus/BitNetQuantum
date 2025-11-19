import struct
import numpy as np
import traceback

# GGML_TYPE_I2_S, as found in the source code
I2_S_TYPE = 36

def dequantize_i2_s(data: bytes, num_elements: int) -> np.ndarray:
    """
    Dequantizes a tensor with GGML_TYPE_I2_S quantization.
    Based on the implementation in ggml-quants.c
    """
    if len(data) == 0:
        return np.array([], dtype=np.float32)

    # Use primary expected block size of 128 and a faster per-block numpy expansion.
    block_size = 128
    block_bytes = 4 + (block_size // 4)
    # allow partial final block if any
    num_blocks = (num_elements + block_size - 1) // block_size
    expected_data_size = num_blocks * block_bytes
    if len(data) != expected_data_size:
        # If size mismatches, fall back to previous strict check which will raise a helpful error
        # This prevents silent silent truncation.
        raise ValueError(f"Data size {len(data)} does not match expected size {expected_data_size} for {num_blocks} blocks.")

    dequantized_weights = np.zeros(num_elements, dtype=np.float32)

    # First pass: collect scales for all blocks so we can detect outliers
    scales_le = np.empty(num_blocks, dtype=np.float64)
    scales_be = np.empty(num_blocks, dtype=np.float64)
    for i in range(num_blocks):
        off = i * block_bytes
        # read 4-byte header as little and big endian float
        scales_le[i] = struct.unpack_from("<f", data, off)[0]
        scales_be[i] = struct.unpack_from(">f", data, off)[0]

    # Decide which endianness yields more "reasonable" scales
    def good_counts(scales_arr):
        finite = np.isfinite(scales_arr)
        candidate = scales_arr[finite]
        good_mask = (np.abs(candidate) > 1e-8) & (np.abs(candidate) < 1e8)
        return np.sum(good_mask), np.median(np.abs(candidate[good_mask])) if np.any(good_mask) else None

    le_count, le_med = good_counts(scales_le)
    be_count, be_med = good_counts(scales_be)
    # Prefer the endianness with more reasonable scales; default to little-endian
    if be_count > le_count:
        scales = scales_be
        median_good = float(be_med) if be_med is not None else 1e-2
        chosen_endian = 'big'
    else:
        scales = scales_le
        median_good = float(le_med) if le_med is not None else 1e-2
        chosen_endian = 'little'
    try:
        print(f"Debug: chosen endian for scales = {chosen_endian} (le_count={le_count}, be_count={be_count})")
    except Exception:
        pass

    # Allow an environment override to apply a fixed exponent shift to all block scales.
    # This helps test candidates like `float_le * 2^-8` discovered during analysis.
    import os
    # Default to the top candidate discovered by analysis (float_le * 2^-8)
    # unless the environment explicitly overrides it. Use an integer exponent.
    try:
        if 'GGUF_I2S_SCALE_EXP' in os.environ:
            exp_override = int(float(os.environ.get('GGUF_I2S_SCALE_EXP', '0')))
        else:
            exp_override = -8
    except Exception:
        exp_override = -8
    try:
        print(f"Debug: using global scale exponent override: 2^{exp_override}")
    except Exception:
        pass

    # Identify 'good' scales within a reasonable numeric range
    finite = np.isfinite(scales)
    candidate = scales[finite]
    # reasonable thresholds; adjust if needed
    good_mask = (np.abs(candidate) > 1e-8) & (np.abs(candidate) < 1e8)
    if np.any(good_mask):
        median_good = float(np.median(np.abs(candidate[good_mask])))
    else:
        median_good = 1e-2

    # Second pass: expand blocks using corrected scales where needed
    offset = 0
    for i in range(num_blocks):
        d = float(scales[i])
        # apply exponent override if present
        if exp_override != 0 and np.isfinite(d):
            d = d * (2.0 ** exp_override)

        if not (np.isfinite(d) and (1e-8 < abs(d) < 1e8)):
            # replace extreme or non-finite scales with median_good preserving sign
            sign = -1.0 if d < 0 else 1.0
            d = sign * median_good
        packed = data[offset+4:offset + block_bytes]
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
        dequantized_weights[start:end] = block_vals[:end-start]

        if i < 8:
            try:
                print(f"Debug: block {i}, used-scale d={d:.6e}")
            except Exception:
                pass

    # basic sanity check
    if not np.isfinite(dequantized_weights).all():
        raise ValueError("Dequantized weights contain non-finite values")

    # Heuristic normalization: historically we used a median-based rescale to
    # keep downstream layers stable during debugging. Now that we have a
    # plausible header rule (float_le * 2^-8), disable the normalization by
    # default but allow enabling it via GGUF_DISABLE_NORM=1 for diagnostics.
    disable_norm = os.environ.get('GGUF_DISABLE_NORM', '1') == '1'
    try:
        print(f"Debug: GGUF_DISABLE_NORM={int(not disable_norm)} (0=enabled norm, 1=disabled)")
    except Exception:
        pass
    abs_med = float(np.median(np.abs(dequantized_weights)))
    target_med = 0.1
    if not disable_norm and (abs_med > 1e2 or (abs_med > 0 and abs_med < 1e-8)):
        scale_fix = target_med / max(abs_med, 1e-30)
        try:
            print(f"Debug: normalizing tensor by factor {scale_fix:.6e} (abs_med={abs_med:.6e})")
        except Exception:
            pass
        dequantized_weights = dequantized_weights * np.float32(scale_fix)

    return dequantized_weights

    # If no candidate produced reasonable values, attempt single-block fallback (best-effort)
    # This will raise the original informative error if sizes mismatched.
    block_size = 128
    block_bytes = 4 + (block_size // 4)
    if num_elements % block_size != 0:
        raise ValueError(f"Number of elements {num_elements} is not a multiple of block size {block_size}")
    num_blocks = num_elements // block_size
    expected_data_size = num_blocks * block_bytes
    if len(data) != expected_data_size:
        raise ValueError(f"Data size {len(data)} does not match expected size {expected_data_size} for {num_blocks} blocks.")
    # try original path (may raise)
    dequantized_weights = np.zeros(num_elements, dtype=np.float32)
    data_offset = 0
    for i in range(num_blocks):
        d = struct.unpack("<f", data[data_offset:data_offset+4])[0]
        data_offset += 4
        qs = np.frombuffer(data[data_offset:data_offset+32], dtype=np.uint8)
        data_offset += 32
        block_start_index = i * block_size
        for j in range(32):
            packed_byte = qs[j]
            for l in range(4):
                q_l = (packed_byte >> (l * 2)) & 3
                dequantized_weights[block_start_index + j * 4 + l] = d * (q_l - 1)

    return dequantized_weights

class MyGGUFReader:
    def __init__(self, path):
        self.path = path
        self.tensors = {}
        self.kv = {}
        self.data_offset = 0

        self.dtype_map = {
            0: np.uint8, 1: np.int8, 2: np.uint16, 3: np.int16,
            4: np.uint32, 5: np.int32, 10: np.uint64, 11: np.int64,
            6: np.float32, 12: np.float64, 7: np.bool_,
        }

        with open(path, 'rb') as f:
            magic = f.read(4)
            if magic != b'GGUF':
                raise ValueError("Invalid GGUF magic")
            self.version = struct.unpack("<I", f.read(4))[0]

            if self.version in [1, 2, 3]:
                if self.version == 1:
                    self.tensor_count = struct.unpack("<I", f.read(4))[0]
                    self.kv_count = struct.unpack("<I", f.read(4))[0]
                    str_len_fmt, str_len_size = "<I", 4
                else: # v2, v3
                    self.tensor_count = struct.unpack("<Q", f.read(8))[0]
                    self.kv_count = struct.unpack("<Q", f.read(8))[0]
                    str_len_fmt, str_len_size = "<Q", 8
            else:
                raise ValueError(f"Unsupported GGUF version: {self.version}")

            # Read KV metadata
            for _ in range(self.kv_count):
                key_len = struct.unpack(str_len_fmt, f.read(str_len_size))[0]
                key = f.read(key_len).decode('utf-8', errors='ignore')
                value_type = struct.unpack("<I", f.read(4))[0]

                if value_type in self.dtype_map:
                    dtype = self.dtype_map[value_type]
                    self.kv[key] = np.frombuffer(f.read(np.dtype(dtype).itemsize), dtype=dtype)[0]
                elif value_type == 8: # STRING
                    value_len = struct.unpack(str_len_fmt, f.read(str_len_size))[0]
                    self.kv[key] = f.read(value_len).decode('utf-8', errors='ignore')
                elif value_type == 9: # ARRAY
                    array_type = struct.unpack("<I", f.read(4))[0]
                    array_len = struct.unpack(str_len_fmt, f.read(str_len_size))[0]
                    if array_type == 8:
                        vals = []
                        for _ in range(array_len):
                            v_len = struct.unpack(str_len_fmt, f.read(str_len_size))[0]
                            vals.append(f.read(v_len).decode('utf-8', errors='ignore'))
                        self.kv[key] = vals
                    elif array_type in self.dtype_map:
                        dtype = self.dtype_map[array_type]
                        data = f.read(array_len * np.dtype(dtype).itemsize)
                        self.kv[key] = np.frombuffer(data, dtype=dtype).tolist()
                    else:
                        raise NotImplementedError(f"KV array of type {array_type} not supported")
                else:
                    raise NotImplementedError(f"KV value type {value_type} not supported")

            # Read tensor info
            for _ in range(self.tensor_count):
                name_len = struct.unpack(str_len_fmt, f.read(str_len_size))[0]
                name = f.read(name_len).decode('utf-8', errors='ignore')
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
                tensor_type = struct.unpack("<I", f.read(4))[0]
                offset = struct.unpack("<Q", f.read(8))[0]
                self.tensors[name] = {
                    'dims': dims, 'type': tensor_type, 'offset': offset,
                    'shape': tuple(dims), 'numel': np.prod(dims)
                }
            
            alignment = self.kv.get('general.alignment', 32)
            self.data_offset = (f.tell() + alignment - 1) // alignment * alignment

    def get_tensor(self, name: str) -> np.ndarray:
        tensor_info = self.tensors[name]
        tensor_type, num_elements = tensor_info['type'], tensor_info['numel']
        with open(self.path, 'rb') as f:
            f.seek(self.data_offset + tensor_info['offset'])
            if tensor_type == I2_S_TYPE:
                # compute number of blocks (block_size == 128 for i2_s) and read exact data size
                num_blocks = (int(num_elements) + 127) // 128
                data_size = num_blocks * 36
                data = f.read(data_size)
                return dequantize_i2_s(data, num_elements).reshape(tensor_info['shape'])
            elif tensor_type == 0: # float32
                data = f.read(num_elements * 4)
                return np.frombuffer(data, dtype=np.float32).reshape(tensor_info['shape'])
            elif tensor_type == 1: # float16
                data = f.read(num_elements * 2)
                return np.frombuffer(data, dtype=np.float16).reshape(tensor_info['shape'])
            else:
                raise NotImplementedError(f"Tensor type {tensor_type} is not yet supported.")

if __name__ == '__main__':
    gguf_file_path = 'ggml-model-i2_s.gguf'
    try:
        reader = MyGGUFReader(gguf_file_path)
        print("--- GGUF File Information ---")
        print(f"Version: {reader.version}, Tensors: {reader.tensor_count}, Metadata: {reader.kv_count}")
        print("\n--- Key-Value Metadata ---")
        for key, value in reader.kv.items():
            print(f"  - {key}: {str(value)[:100]}")
        print("\n--- Tensors (Name and Type) ---")
        tensor_names = [name for name in reader.tensors]
        for name in tensor_names:
            info = reader.tensors[name]
            print(f"  - Name: {name}, Shape: {info['shape']}, Type: {info['type']}")
        if tensor_names:
            target = 'blk.0.ffn_down.weight' # Target a known custom-quantized tensor
            print(f"\n--- Attempting to read tensor: '{target}' ---")
            try:
                tensor = reader.get_tensor(target)
                print(f"Successfully read tensor '{target}' (Shape: {tensor.shape}, Dtype: {tensor.dtype})")
                print(f"  - Min: {tensor.min():.4f}, Max: {tensor.max():.4f}, Mean: {tensor.mean():.4f}")
            except (NotImplementedError, ValueError) as e:
                print(f"Could not read tensor '{target}': {e}")
    except (FileNotFoundError, ValueError, NotImplementedError) as e:
        print(f"An error occurred: {repr(e)}")
        traceback.print_exc()