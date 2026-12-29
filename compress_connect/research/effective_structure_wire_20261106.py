"""Experimental EZI1-sized packet with shared frozen integer CDF calibration."""

import hashlib
import math
from pathlib import Path
import zlib

import numpy as np

from compress_connect.compression import conditional_rans as rans
from compress_connect.research.task_feature_wire_20261025 import BASE, HEADER

MODEL_COUNT = 64
ALPHABET = 64
RADIUS = 31
LAYOUTS = {"index": 1, "phase_index": 4, "channel_index": 128}


def model_ids(indexes, kind):
    c = np.arange(128, dtype=np.int32)
    if kind == "index":
        return indexes.astype(np.int32)
    offset = c % 4 if kind == "phase_index" else c
    return indexes.astype(np.int32) + (MODEL_COUNT * offset[:, None, None])


def calibrated_table(counts, gaussian):
    tiled = np.tile(gaussian, (len(counts) // MODEL_COUNT, 1))
    result = tiled.copy()
    prior = 512 * np.diff(tiled, axis=1) / 4096
    for i in np.flatnonzero(counts.sum(axis=1)):
        result[i] = rans._quantized_cdf(counts[i] + prior[i])
    return result


def save_asset(path, kind, cdf, gaussian):
    base = np.tile(gaussian, (LAYOUTS[kind], 1))
    changed = np.flatnonzero(np.any(base != cdf, axis=1))
    np.savez_compressed(path, kind=kind, rows=changed.astype(np.uint16),
                        cdf=cdf[changed].astype(np.uint16))


class FrozenTables:
    def __init__(self, path):
        self.digest = hashlib.sha256(Path(path).read_bytes()).digest()
        with np.load(path) as z:
            self.kind = str(z["kind"])
            gaussian = rans.gaussian_compact_cdf_bank(RADIUS, 1)[1]
            self.cdf = np.tile(gaussian, (LAYOUTS[self.kind], 1))
            rows = z["rows"]
            assert len(np.unique(rows)) == len(rows) and np.all(rows < len(self.cdf))
            self.cdf[rows] = z["cdf"]
        assert np.all(self.cdf[:, 0] == 0) and np.all(self.cdf[:, -1] == 4096)
        assert np.all(np.diff(self.cdf, axis=1) > 0)
        self.lookup = None

    def binding(self, endpoint):
        return hashlib.sha256(endpoint.asset_id + b"SZC1-v1" + self.digest).digest()[:16]

    def encode(self, endpoint, symbols, index, meta, keep):
        assert keep.any() and not np.count_nonzero(symbols[~keep])
        height, width = meta["height"], meta["width"]
        assert symbols.shape[-2:] == (math.ceil(height / 64) * 8, math.ceil(width / 64) * 8)
        ids = model_ids(index, self.kind)[keep].reshape(-1)
        payload, _ = rans._encode_compact_indexes(symbols[keep], ids, self.cdf, RADIUS)
        body = np.packbits(keep, bitorder="little").tobytes() + payload
        header = HEADER.pack(b"SZC1", 1, BASE, 8, self.binding(endpoint), meta["session"],
                             height, width, *symbols.shape[-2:], meta["q"], 16, len(payload), 0, 0)
        return header[:-4] + zlib.crc32(header[:-4] + body).to_bytes(4, "little") + body

    def decode(self, endpoint, packet, index_for):
        if len(packet) < HEADER.size + 16 + 12:
            raise ValueError("truncated calibrated stream")
        magic, version, kind, flags, binding, session, h, w, lh, lw, q, ml, yl, zl, crc = HEADER.unpack_from(packet)
        if (magic, version, kind, flags, binding) != (b"SZC1", 1, BASE, 8, self.binding(endpoint)):
            raise ValueError("calibrated stream or asset binding mismatch")
        if (ml != 16 or zl or len(packet) != HEADER.size + ml + yl or
                not 0 < h <= 65536 or not 0 < w <= 65536 or not math.isfinite(q) or q < 8 or
                (lh, lw) != (math.ceil(h / 64) * 8, math.ceil(w / 64) * 8)):
            raise ValueError("calibrated stream geometry or section mismatch")
        if zlib.crc32(packet[:HEADER.size-4] + packet[HEADER.size:]) != crc:
            raise ValueError("calibrated stream CRC mismatch")
        keep = np.unpackbits(np.frombuffer(packet[HEADER.size:HEADER.size+16], dtype=np.uint8),
                             bitorder="little").astype(bool)
        if not keep.any():
            raise ValueError("empty support mask")
        idx = model_ids(index_for(endpoint, q, (lh, lw)), self.kind)[keep].reshape(-1)
        if self.lookup is None:
            self.lookup = rans._lookup_from_cdfs(self.cdf)
        values = rans._decode_compact_indexes(packet[HEADER.size+16:], idx, self.cdf, self.lookup, RADIUS)
        if np.any(np.abs(values) > 32700):
            raise ValueError("unsafe decoded symbols")
        result = np.zeros((128, lh, lw), np.int16)
        result[keep] = values.reshape(int(keep.sum()), lh, lw)
        return result, {"q": q, "height": h, "width": w, "session": session, "keep": keep}
