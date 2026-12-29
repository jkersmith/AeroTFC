"""Lightweight channel coding container for SDRF bitstreams.

The paper separates extreme source compression from standard channel coding.
For an executable local implementation we provide:

* `none`: storage-only container with CRC32 integrity check.
* `hamming12_8`: systematic Hamming(12,8) single-bit error correction per byte.

The container wraps the already entropy-coded payload, so the neural decoder
does not need channel-state information.
"""

from __future__ import annotations

from dataclasses import dataclass
import binascii
import struct
from typing import Literal

import numpy as np


MAGIC = b"SDRFCC1\0"
HEADER_STRUCT = struct.Struct("<8sBQQI")
SCHEME_TO_ID = {"none": 0, "hamming12_8": 1}
ID_TO_SCHEME = {v: k for k, v in SCHEME_TO_ID.items()}
ChannelScheme = Literal["none", "hamming12_8"]

DATA_POS = np.array([2, 4, 5, 6, 8, 9, 10, 11], dtype=np.int64)
PARITY_POS = np.array([0, 1, 3, 7], dtype=np.int64)
PARITY_MASKS = [
    np.array([((idx + 1) & (pos + 1)) != 0 for idx in range(12)])
    for pos in PARITY_POS
]


@dataclass(frozen=True)
class ChannelCodingInfo:
    scheme: str
    raw_bytes: int
    coded_bytes: int
    crc32: int

    @property
    def overhead_ratio(self) -> float:
        return self.coded_bytes / max(self.raw_bytes, 1)


def encode_payload(payload: bytes, scheme: ChannelScheme = "none") -> bytes:
    """Apply channel coding to an entropy-coded payload."""
    if scheme == "none":
        return payload
    if scheme == "hamming12_8":
        return _hamming12_8_encode(payload)
    raise ValueError(f"unknown channel coding scheme: {scheme}")


def decode_payload(
    coded_payload: bytes,
    raw_length: int,
    scheme: ChannelScheme = "none",
) -> bytes:
    """Decode channel-coded payload bytes."""
    if scheme == "none":
        return coded_payload[:raw_length]
    if scheme == "hamming12_8":
        return _hamming12_8_decode(coded_payload, raw_length)
    raise ValueError(f"unknown channel coding scheme: {scheme}")


def wrap_payload(payload: bytes, scheme: ChannelScheme = "none") -> tuple[bytes, ChannelCodingInfo]:
    """Create a self-describing storage/transmission container."""
    if scheme not in SCHEME_TO_ID:
        raise ValueError(f"unknown channel coding scheme: {scheme}")
    coded = encode_payload(payload, scheme)
    crc = binascii.crc32(payload) & 0xFFFFFFFF
    header = HEADER_STRUCT.pack(
        MAGIC, SCHEME_TO_ID[scheme], len(payload), len(coded), crc
    )
    info = ChannelCodingInfo(
        scheme=scheme,
        raw_bytes=len(payload),
        coded_bytes=len(coded),
        crc32=crc,
    )
    return header + coded, info


def unwrap_payload(container: bytes) -> tuple[bytes, ChannelCodingInfo]:
    """Read and verify an SDRF channel-coded container."""
    if len(container) < HEADER_STRUCT.size:
        raise ValueError("container is too small")
    magic, scheme_id, raw_len, coded_len, crc = HEADER_STRUCT.unpack(
        container[:HEADER_STRUCT.size]
    )
    if magic != MAGIC:
        raise ValueError("not an SDRF channel-coded container")
    if scheme_id not in ID_TO_SCHEME:
        raise ValueError(f"unsupported channel scheme id: {scheme_id}")
    scheme = ID_TO_SCHEME[scheme_id]
    start = HEADER_STRUCT.size
    end = start + int(coded_len)
    coded = container[start:end]
    if len(coded) != int(coded_len):
        raise ValueError("truncated channel-coded payload")
    payload = decode_payload(coded, int(raw_len), scheme)  # type: ignore[arg-type]
    got_crc = binascii.crc32(payload) & 0xFFFFFFFF
    if got_crc != crc:
        raise ValueError(
            f"CRC mismatch after channel decode: expected {crc:08x}, got {got_crc:08x}"
        )
    return payload, ChannelCodingInfo(
        scheme=scheme,
        raw_bytes=int(raw_len),
        coded_bytes=int(coded_len),
        crc32=crc,
    )


def estimate_goodput_payload_bytes(container_bytes: int, scheme: ChannelScheme) -> int:
    """Approximate useful entropy-coded bytes carried by a channel-coded file."""
    if scheme == "none":
        return container_bytes
    if scheme == "hamming12_8":
        return int(container_bytes * 8 / 12)
    raise ValueError(f"unknown channel coding scheme: {scheme}")


def _hamming12_8_encode(payload: bytes) -> bytes:
    if not payload:
        return b""
    data = np.frombuffer(payload, dtype=np.uint8)
    data_bits = np.unpackbits(data, bitorder="little").reshape(-1, 8)
    code = np.zeros((data.shape[0], 12), dtype=np.uint8)
    code[:, DATA_POS] = data_bits
    for pos, mask in zip(PARITY_POS, PARITY_MASKS):
        code[:, pos] = code[:, mask].sum(axis=1) & 1
    return np.packbits(code.reshape(-1), bitorder="little").tobytes()


def _hamming12_8_decode(coded_payload: bytes, raw_length: int) -> bytes:
    if raw_length == 0:
        return b""
    bit_count = raw_length * 12
    packed = np.frombuffer(coded_payload, dtype=np.uint8)
    bits = np.unpackbits(packed, bitorder="little", count=bit_count)
    if bits.size != bit_count:
        raise ValueError("truncated Hamming(12,8) payload")
    code = bits.reshape(raw_length, 12).copy()

    syndrome = np.zeros(raw_length, dtype=np.uint8)
    for pos, mask in zip(PARITY_POS, PARITY_MASKS):
        parity = code[:, mask].sum(axis=1) & 1
        syndrome |= (parity.astype(np.uint8) << int(np.log2(pos + 1)))

    for bit_pos in range(1, 13):
        rows = syndrome == bit_pos
        if rows.any():
            code[rows, bit_pos - 1] ^= 1

    data_bits = code[:, DATA_POS].reshape(-1)
    return np.packbits(data_bits, bitorder="little").tobytes()[:raw_length]
