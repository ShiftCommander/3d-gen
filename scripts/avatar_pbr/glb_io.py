"""GLB binary I/O, accessor reading, quaternion conversion, and seam-safe normals."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np


def read_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Not a valid GLB v2 file: {path}")
    json_len, json_type = struct.unpack_from("<I4s", raw, 12)
    if json_type != b"JSON":
        raise ValueError("Missing JSON chunk in GLB")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_off = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<I4s", raw, bin_off)
    if bin_type != b"BIN\x00":
        raise ValueError("Missing BIN chunk in GLB")
    bin_data = raw[bin_off + 8 : bin_off + 8 + bin_len]
    return gltf, bin_data


def write_glb(path: Path, gltf: dict, bin_data: bytes) -> None:
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad

    bin_pad = (4 - (len(bin_data) % 4)) % 4
    bin_padded = bin_data + (b"\x00" * bin_pad)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_padded)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    json_chunk = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
    bin_chunk = struct.pack("<I4s", len(bin_padded), b"BIN\x00") + bin_padded
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + json_chunk + bin_chunk)


def read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ctype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[
        acc["componentType"]
    ]
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    count = acc["count"]
    stride = bv.get("byteStride")
    itemsize = np.dtype(ctype).itemsize * ncomp
    if stride and stride != itemsize:
        out = np.empty((count, ncomp), dtype=ctype)
        for i in range(count):
            out[i] = np.frombuffer(bin_data, dtype=ctype, count=ncomp, offset=offset + i * stride)
    else:
        arr = np.frombuffer(bin_data, dtype=ctype, count=count * ncomp, offset=offset)
        out = arr.reshape((count, ncomp)) if ncomp > 1 else arr
    return out.copy()


def quat_to_mat3(q: list[float]) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def compute_seam_safe_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)

    q = np.round(vertices * 1e4).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    n_unique = int(inv.max()) + 1

    acc = np.zeros((n_unique, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(acc, inv[faces[:, k]], fn)

    norms = np.linalg.norm(acc, axis=1, keepdims=True)
    acc /= np.maximum(norms, 1e-12)
    return acc[inv].astype(np.float32)
