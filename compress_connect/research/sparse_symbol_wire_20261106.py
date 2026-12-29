"""Frozen-symbol two-stage and 4×4 block rANS experiments for E28."""

import hashlib
import math
from pathlib import Path
import struct
import zlib

import numpy as np

from compress_connect.compression import conditional_rans as rans
from compress_connect.research.task_feature_wire_20261025 import BASE, HEADER

INNER = struct.Struct("<4sIII")
MODES = {"factor": (b"SEF1", b"ZEF1"), "block": (b"SEB1", b"ZEB1")}
ZERO = 31
ESCAPE = 62
CONTEXTS = 128 * 64


def contexts(index, keep):
    offsets = 64 * np.flatnonzero(keep).astype(np.int32)
    return (index[keep] + offsets[:, None, None]).astype(np.int16, copy=False)


def block_view(x):
    c, h, w = x.shape
    return x.reshape(c, h // 4, 4, w // 4, 4).transpose(0, 1, 3, 2, 4)


def binary_counts(ids, mask):
    return np.bincount(2 * ids.astype(np.int32).ravel() + mask.ravel(),
                       minlength=2 * CONTEXTS).reshape(CONTEXTS, 2)


def nonzero_tokens(values):
    v = values.astype(np.int32, copy=False)
    return np.where(np.abs(v) > 31, ESCAPE, v + 31 - (v > 0)).astype(np.int16)


def collect(symbols, index, keep):
    symbols = symbols[keep]
    ids = contexts(index, keep)
    nonzero = symbols != 0
    active = block_view(nonzero).any(axis=(-2, -1))
    active_values = block_view(nonzero)[active]
    active_ids = block_view(ids)[active]
    nz_ids = ids[nonzero].astype(np.int32)
    nz = np.bincount(63 * nz_ids + nonzero_tokens(symbols[nonzero]),
                     minlength=63 * CONTEXTS).reshape(CONTEXTS, 63)
    return {"flag": binary_counts(ids, nonzero),
            "block": binary_counts(ids[:, ::4, ::4], active),
            "inner": binary_counts(active_ids, active_values), "value": nz}


def fit_table(counts, binary):
    alphabet = counts.shape[1]
    pooled = counts.reshape(128, 64, alphabet).sum(axis=0)
    global_count = pooled.sum(axis=0) + 1
    global_prior = global_count / global_count.sum()
    pooled = pooled + 64 * global_prior[None, :]
    pooled_prior = pooled / pooled.sum(axis=1, keepdims=True)
    smooth = counts + 64 * pooled_prior[np.arange(CONTEXTS) % 64]
    if binary:
        f0 = np.rint(4096 * smooth[:, 0] / smooth.sum(axis=1)).clip(1, 4095)
        cdf = np.column_stack((np.zeros(CONTEXTS), f0, np.full(CONTEXTS, 4096))).astype(np.uint16)
    else:
        cdf = np.stack([rans._quantized_cdf(row) for row in smooth]).astype(np.uint16)
    unique, remap = np.unique(cdf, axis=0, return_inverse=True)
    return unique, remap.astype(np.uint16)


def save_tables(path, mode, counts):
    keys = ("flag", "value") if mode == "factor" else ("block", "inner", "value")
    data = {}
    for name in keys:
        data[name + "_cdf"], data[name + "_map"] = fit_table(counts[name], name != "value")
    np.savez_compressed(path, mode=mode, **data)


class SparseTables:
    def __init__(self, path):
        self.digest = hashlib.sha256(Path(path).read_bytes()).digest()
        with np.load(path, allow_pickle=False) as asset:
            self.mode = str(asset["mode"])
            self.magic, self.inner_magic = MODES[self.mode]
            keys = ("flag", "value") if self.mode == "factor" else ("block", "inner", "value")
            self.cdf = {k: asset[k + "_cdf"].astype(np.int32) for k in keys}
            self.maps = {k: asset[k + "_map"].astype(np.int16) for k in keys}
        for name in keys:
            cdf, remap = self.cdf[name], self.maps[name]
            alphabet = 63 if name == "value" else 2
            if (cdf.ndim != 2 or cdf.shape[1] != alphabet + 1 or not np.all(cdf[:, 0] == 0)
                    or not np.all(cdf[:, -1] == 4096) or not np.all(np.diff(cdf, axis=1) > 0)
                    or remap.shape != (CONTEXTS,) or remap.min() < 0 or remap.max() >= len(cdf)):
                raise ValueError("invalid frozen sparse CDF table")
        self.lookup = {}

    def binding(self, endpoint):
        return hashlib.sha256(endpoint.asset_id + self.magic + self.digest).digest()[:16]

    def _encode(self, name, tokens, ids):
        if not tokens.size:
            return b""
        return rans._encode_indexes(tokens.ravel(), self.maps[name][ids].ravel(), self.cdf[name])

    def _decode(self, name, data, ids):
        if not ids.size:
            if data:
                raise ValueError("unexpected nonempty stream")
            return np.zeros(ids.shape, dtype=np.int16)
        if len(data) < 4:
            raise ValueError("truncated sparse rANS stream")
        if name not in self.lookup:
            self.lookup[name] = rans._lookup_from_cdfs(self.cdf[name])
        value = rans._decode_indexes(data, self.maps[name][ids].ravel(), self.cdf[name], self.lookup[name])
        return value.reshape(ids.shape)

    def encode(self, endpoint, symbols, index, meta, keep):
        if not keep.any() or np.count_nonzero(symbols[~keep]):
            raise ValueError("support mask discards nonzero symbols")
        ids = contexts(index, keep)
        x = symbols[keep]
        nonzero = x != 0
        if self.mode == "factor":
            blocks = b""
            flags = self._encode("flag", nonzero.astype(np.int16), ids)
        else:
            tile_mask = block_view(nonzero)
            active = tile_mask.any(axis=(-2, -1))
            blocks = self._encode("block", active.astype(np.int16), ids[:, ::4, ::4])
            flags = self._encode("inner", tile_mask[active].astype(np.int16), block_view(ids)[active])
        values = x[nonzero]
        value = self._encode("value", nonzero_tokens(values), ids[nonzero])
        escapes = rans._encode_signed_varints(values[np.abs(values) > 31])
        payload = INNER.pack(self.inner_magic, len(blocks), len(flags), len(value)) + blocks + flags + value + escapes
        body = np.packbits(keep, bitorder="little").tobytes() + payload
        header = HEADER.pack(self.magic, 1, BASE, 8, self.binding(endpoint), meta["session"],
                             meta["height"], meta["width"], *symbols.shape[-2:], meta["q"],
                             16, len(payload), 0, 0)
        return header[:-4] + zlib.crc32(header[:-4] + body).to_bytes(4, "little") + body

    def decode(self, endpoint, packet, index_for):
        h, w, lh, lw, q, session, keep, streams, sections = self._parse(endpoint, packet)
        blocks, flags, value, escapes = streams
        ids = contexts(index_for(endpoint, q, (lh, lw)), keep)
        if self.mode == "factor":
            if blocks:
                raise ValueError("unexpected block stream")
            nonzero = self._decode("flag", flags, ids).astype(bool)
        else:
            active = self._decode("block", blocks, ids[:, ::4, ::4]).astype(bool)
            values = self._decode("inner", flags, block_view(ids)[active]).astype(bool)
            if len(values) and not values.any(axis=(1, 2)).all():
                raise ValueError("active block contains no nonzero value")
            b = np.zeros((*active.shape, 4, 4), dtype=bool)
            b[active] = values
            nonzero = b.transpose(0, 1, 3, 2, 4).reshape(ids.shape)
        token = self._decode("value", value, ids[nonzero]).astype(np.int32)
        escaped = token == ESCAPE
        restored = token - ZERO + (token >= ZERO)
        restored[escaped] = rans._decode_signed_varints(escapes, int(escaped.sum()))
        if (np.any(restored == 0) or np.any(np.abs(restored) > 32700)
                or np.any(np.abs(restored[escaped]) <= 31)):
            raise ValueError("invalid sparse symbol")
        active_values = np.zeros(ids.shape, np.int16)
        active_values[nonzero] = restored
        result = np.zeros((128, lh, lw), np.int16)
        result[keep] = active_values
        return result, {"q": q, "height": h, "width": w, "session": session,
                        "keep": keep, "sections": sections}

    def _parse(self, endpoint, packet):
        prefix = HEADER.size + 16
        if len(packet) < prefix + INNER.size:
            raise ValueError("truncated sparse packet")
        magic, version, kind, flags, binding, session, h, w, lh, lw, q, ml, yl, zl, crc = HEADER.unpack_from(packet)
        if (magic, version, kind, flags, binding) != (self.magic, 1, BASE, 8, self.binding(endpoint)):
            raise ValueError("sparse profile or table binding mismatch")
        if (ml != 16 or zl or len(packet) != prefix + yl or not 0 < h <= 65536 or not 0 < w <= 65536
                or not math.isfinite(q) or q < 8
                or (lh, lw) != (math.ceil(h / 64) * 8, math.ceil(w / 64) * 8)):
            raise ValueError("sparse geometry or section length")
        if zlib.crc32(packet[:HEADER.size-4] + packet[HEADER.size:]) != crc:
            raise ValueError("sparse CRC mismatch")
        inner, a, b, c = INNER.unpack_from(packet, prefix)
        start = prefix + INNER.size
        if inner != self.inner_magic or start + a + b + c > len(packet):
            raise ValueError("sparse inner section length")
        if any(0 < n < 4 for n in (a, b, c)):
            raise ValueError("sparse rANS section lacks initial state")
        keep = np.unpackbits(np.frombuffer(packet[HEADER.size:prefix], dtype=np.uint8),
                             bitorder="little").astype(bool)
        if not keep.any():
            raise ValueError("empty sparse support mask")
        streams = (packet[start:start+a], packet[start+a:start+a+b],
                   packet[start+a+b:start+a+b+c], packet[start+a+b+c:])
        sections = {"frame": HEADER.size, "support": 16, "inner_wrapper": INNER.size,
                    "block_renorm": max(0, a - 4), "zero_event_renorm": max(0, b - 4),
                    "nonzero_renorm": max(0, c - 4),
                    "escape": len(streams[-1]), "rans_initial_states": 4 * sum(v > 0 for v in (a, b, c))}
        return h, w, lh, lw, q, session, keep, streams, sections
