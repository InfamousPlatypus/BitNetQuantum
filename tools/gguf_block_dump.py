import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tools.my_gguf_reader import MyGGUFReader
import struct

p='ggml-model-i2_s.gguf'
reader=MyGGUFReader(p)
info=reader.tensors['blk.0.ffn_down.weight']
with open(p,'rb') as f:
    f.seek(reader.data_offset + info['offset'])
    b = f.read(36)
    print('raw hex:', b.hex())
    little = struct.unpack('<f', b[0:4])[0]
    big = struct.unpack('>f', b[0:4])[0]
    i32 = struct.unpack('<I', b[0:4])[0]
    print('scale little:', little)
    print('scale big:', big)
    print('scale int32:', i32)
    print('first 8 packed bytes:', [hex(x) for x in b[4:12]])
