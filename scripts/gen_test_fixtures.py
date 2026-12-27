#!/usr/bin/env python3
"""Generate tiny valid GGUF v3 and Safetensors test/fuzz seed fixtures."""
import json
import os
import struct
import sys

def align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)

def write_gguf_string(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b

def make_valid_gguf(path: str, version: int = 3) -> None:
    buf = bytearray()
    alignment = 32
    # Header: magic, version, tensor_count=3, metadata_kv_count=4
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, 3, 4)

    # KV 0: general.architecture (STRING = 8)
    write_gguf_string(buf, "general.architecture")
    buf += struct.pack("<I", 8)
    write_gguf_string(buf, "llama")

    # KV 1: general.alignment (UINT32 = 4)
    write_gguf_string(buf, "general.alignment")
    buf += struct.pack("<II", 4, alignment)

    # KV 2: llama.block_count (UINT32 = 4)
    write_gguf_string(buf, "llama.block_count")
    buf += struct.pack("<II", 4, 2)

    # KV 3: tokenizer.scores (ARRAY = 9 of FLOAT32 = 6, len 3)
    write_gguf_string(buf, "tokenizer.scores")
    buf += struct.pack("<IIQ", 9, 6, 3)
    buf += struct.pack("<fff", 0.5, 1.25, -0.75)

    # Tensor 0: blk.0.attn_q.weight, F32 (0), shape [8, 4] -> 32 floats = 128 bytes
    t0_data = struct.pack("<32f", *[float(i) * 0.25 for i in range(32)])
    t0_off = 0

    # Tensor 1: blk.0.ffn_down.weight, Q8_0 (8), shape [32, 2] -> 2 blocks * 34 bytes = 68 bytes
    t1_data = bytes([i & 0xFF for i in range(68)])
    t1_off = align_up(t0_off + len(t0_data), alignment)

    # Tensor 2: blk.0.ffn_up.weight, Q4_0 (2), shape [32, 2] -> 2 blocks * 18 bytes = 36 bytes
    t2_data = bytes([(i * 3) & 0xFF for i in range(36)])
    t2_off = align_up(t1_off + len(t1_data), alignment)

    # Write tensor infos
    for name, dims, gtype, off in [
        ("blk.0.attn_q.weight", [8, 4], 0, t0_off),
        ("blk.0.ffn_down.weight", [32, 2], 8, t1_off),
        ("blk.0.ffn_up.weight", [32, 2], 2, t2_off),
    ]:
        write_gguf_string(buf, name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, off)

    # Pad to alignment
    data_start = align_up(len(buf), alignment)
    buf += b"\x00" * (data_start - len(buf))

    # Write tensor payloads at their aligned offsets
    total_data = t2_off + len(t2_data)
    data_blob = bytearray(total_data)
    data_blob[t0_off : t0_off + len(t0_data)] = t0_data
    data_blob[t1_off : t1_off + len(t1_data)] = t1_data
    data_blob[t2_off : t2_off + len(t2_data)] = t2_data
    buf += data_blob

    with open(path, "wb") as f:
        f.write(buf)

def make_valid_safetensors(path: str) -> None:
    w0 = struct.pack("<16f", *[float(i) - 7.5 for i in range(16)])  # 64 bytes
    w1 = struct.pack("<8h", *[-4, -3, -2, -1, 1, 2, 3, 4])          # 16 bytes
    header = {
        "__metadata__": {"format": "pt", "model": "tiny-infer-test"},
        "layer0.weight": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, 64]},
        "layer0.bias_i16": {"dtype": "I16", "shape": [8], "data_offsets": [64, 80]},
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(w0)
        f.write(w1)

if __name__ == "__main__":
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    make_valid_gguf(os.path.join(out_dir, "tiny_v3.gguf"), version=3)
    make_valid_gguf(os.path.join(out_dir, "tiny_v2.gguf"), version=2)
    make_valid_safetensors(os.path.join(out_dir, "tiny.safetensors"))
    print(f"Generated fixtures in {out_dir}")
