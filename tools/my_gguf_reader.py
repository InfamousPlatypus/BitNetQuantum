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

    block_size = 128  # QK_I2_S
    block_bytes = 4 + (block_size // 4) # 4 for scale, 32 for 128 2-bit weights

    if num_elements % block_size != 0:
        raise ValueError(f"Number of elements {num_elements} is not a multiple of block size {block_size}")

    num_blocks = num_elements // block_size
    expected_data_size = num_blocks * block_bytes
    if len(data) != expected_data_size:
        raise ValueError(f"Data size {len(data)} does not match expected size {expected_data_size} for {num_blocks} blocks.")

    dequantized_weights = np.zeros(num_elements, dtype=np.float32)
    data_offset = 0

    for i in range(num_blocks):
        d = struct.unpack("<f", data[data_offset:data_offset+4])[0]
        if i < 5:
            print(f"Debug: Block {i}, d = {d}")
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
                data_size = (num_elements // 128) * 36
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