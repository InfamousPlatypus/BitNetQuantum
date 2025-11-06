import struct

class MyGGUFReader:
    def __init__(self, path):
        self.path = path
        self.tensors = {}
        with open(path, 'rb') as f:
            # Read header
            magic = f.read(4)
            if magic != b'GGUF':
                raise ValueError("Invalid GGUF magic")
            version = struct.unpack("<I", f.read(4))[0]
            tensor_count = struct.unpack("<Q", f.read(8))[0]
            kv_count = struct.unpack("<Q", f.read(8))[0]

            # Read KV metadata
            for _ in range(kv_count):
                key_len = struct.unpack("<Q", f.read(8))[0]
                key = f.read(key_len).decode('utf-8')
                value_type = struct.unpack("<I", f.read(4))[0]
                if value_type == 8: # string
                    value_len = struct.unpack("<Q", f.read(8))[0]
                    value = f.read(value_len).decode('utf-8')
                elif value_type == 9: # array
                    # Skip arrays for now
                    array_type = struct.unpack("<I", f.read(4))[0]
                    array_len = struct.unpack("<Q", f.read(8))[0]
                    if array_type == 8:
                        for _ in range(array_len):
                            value_len = struct.unpack("<Q", f.read(8))[0]
                            f.read(value_len)
                    else:
                        f.read(array_len * struct.calcsize("<f")) # assuming float32
                elif value_type == 6: # float32
                    value = struct.unpack("<f", f.read(4))[0]
                elif value_type == 4: # uint32
                    value = struct.unpack("<I", f.read(4))[0]
                else:
                    # Skip other types for now
                    pass

            # Read tensor info
            for _ in range(tensor_count):
                name_len = struct.unpack("<Q", f.read(8))[0]
                name = f.read(name_len).decode('utf-8')
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(n_dims)]
                tensor_type = struct.unpack("<I", f.read(4))[0]
                offset = struct.unpack("<Q", f.read(8))[0]
                self.tensors[name] = {
                    'dims': dims,
                    'type': tensor_type,
                    'offset': offset,
                }

if __name__ == '__main__':
    reader = MyGGUFReader('ggml-model-i2_s.gguf')
    for name, tensor_info in reader.tensors.items():
        print(f"{name}: {tensor_info}")
