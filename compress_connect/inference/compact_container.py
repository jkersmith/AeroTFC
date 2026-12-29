"""Decoder-only framing for V21: verbatim entropy streams, no training logs.

The existing outer SDRF container supplies lengths and CRC32. Runtime options
can be overridden by the receiver. Version 1 fixes uniform RGB rANS, stride16,
CDF precision12 and no dither, mean offsets or extra color streams.
"""
from __future__ import annotations
import math
import struct
import numpy as np

MAGIC = b"SDRFU21\0"
HEADER = struct.Struct("<8sBBB12I2d2h3I")
TILE = struct.Struct("<6I")
BACKEND = "conditional-rans-v5-uniform"


def _validate(p: dict) -> None:
    q, t = p["quantization"], p["tile"]
    if (p["version"] != 4 or p["entropy_backend"] != BACKEND
            or t["architecture_version"] != "v21"
            or p.get("color_sideinfo") is not None or p.get("split_streams")
            or p.get("model", {}).get("color_space", "rgb") != "rgb"):
        raise ValueError("compact-uniform-v1 requires V21 uniform RGB without side information")
    if (q.get("universal_dither", False) or q.get("mean_centered_quantization", False)
            or q.get("base_symbol_mode") != "entropy" or q.get("cdf_precision", 12) != 12
            or q.get("layered_streams", False)):
        raise ValueError("unsupported compact quantization profile")
    if len(p["y_streams"]) != 1 or len(p["z_streams"]) != 1:
        raise ValueError("compact format requires one y and one z stream")
    for key in ("hot_quant_step", "cold_quant_step"):
        if not math.isfinite(q[key]) or q[key] <= 0:
            raise ValueError("invalid quantization step")
    if any(not 0 < q.get(k, 1) <= 4095 for k in ("rans_y_core_radius", "rans_z_core_radius")):
        raise ValueError("invalid rANS radius")
    h, w, stride = p["image_size"]["height"], p["image_size"]["width"], t["latent_stride"]
    if stride != 16 or not (0 < h <= 65536 and 0 < w <= 65536):
        raise ValueError("invalid image geometry")
    ys, zs = list(p["latent_shape"]), list(p["hyper_shape"])
    if (len(ys) != 4 or len(zs) != 4 or ys[0] != 1 or zs[0] != 1
            or not 0 < ys[1] <= 4096 or not 0 < zs[1] <= 4096
            or ys[2:] != [(h+15)//16, (w+15)//16]
            or zs[2:] != [(ys[2]+3)//4, (ys[3]+3)//4]):
        raise ValueError("invalid latent geometry")
    if (t["size"] <= 0 or not 0 <= t["overlap"] < t["size"] or t["guard_band"] < 0
            or any(t[k] % stride for k in ("size", "overlap", "guard_band"))):
        raise ValueError("invalid tile geometry")
    if not 0 < len(p["tiles"]) <= 100000:
        raise ValueError("invalid tile count")
    if not 0 < t.get("decode_batch_size", 1) <= 255:
        raise ValueError("invalid decode batch hint")
    for a in p["tiles"]:
        if (a["y0"] % stride or a["x0"] % stride or min(a["height"],a["width"]) <= 0
                or max(a["height"],a["width"]) > t["size"]
                or a["y0"] + a["height"] > h or a["x0"] + a["width"] > w
                or a["latent_h"] != (a["height"]+15)//16
                or a["latent_w"] != (a["width"]+15)//16):
            raise ValueError("invalid tile extent")
    coverage = np.zeros((ys[2],ys[3]), dtype=bool)
    for a in p["tiles"]:
        row,col=a["y0"]//16,a["x0"]//16
        coverage[row:row+a["latent_h"],col:col+a["latent_w"]]=True
    if not coverage.all():
        raise ValueError("tile plan leaves uncovered latent positions")


def encode_compact(p: dict) -> bytes:
    _validate(p)
    q, t, ys, zs = p["quantization"], p["tile"], p["latent_shape"], p["hyper_shape"]
    y, z = p["y_streams"][0], p["z_streams"][0]
    flags = int(q.get("rans_compact_alphabet", False)) | (int(t.get("decode_use_amp", False)) << 1)
    head = HEADER.pack(MAGIC, 1, flags, t.get("decode_batch_size",1),
        p["image_size"]["height"], p["image_size"]["width"], *ys[1:], *zs[1:],
        t["size"], t["overlap"], t["guard_band"], t["latent_stride"],
        q["hot_quant_step"], q["cold_quant_step"], q.get("rans_y_core_radius",31),
        q.get("rans_z_core_radius",15), len(p["tiles"]), len(y), len(z))
    keys = ("y0","x0","height","width","latent_h","latent_w")
    return head + b"".join(TILE.pack(*(a[k] for k in keys)) for a in p["tiles"]) + y + z


def decode_compact(raw: bytes) -> dict:
    if len(raw) < HEADER.size:
        raise ValueError("truncated compact header")
    (magic,v,flags,batch,h,w,yc,yh,yw,zc,zh,zw,size,overlap,guard,stride,hq,cq,yr,zr,count,yl,zl) = HEADER.unpack_from(raw)
    if magic != MAGIC or v != 1 or flags & ~3:
        raise ValueError("unsupported compact header")
    if not 0 < count <= 100000 or not yl or not zl:
        raise ValueError("invalid compact lengths")
    start = HEADER.size + count * TILE.size
    if start + yl + zl != len(raw):
        raise ValueError("compact stream length mismatch")
    p = dict(version=4, entropy_backend=BACKEND, codec="sdrf-net/"+BACKEND,
        image_size=dict(height=h,width=w), latent_shape=[1,yc,yh,yw], hyper_shape=[1,zc,zh,zw],
        tile=dict(size=size,overlap=overlap,guard_band=guard,latent_stride=stride,
            architecture_version="v21",base_channels=yc,detail_channels=0,chroma_channels=0,
            decode_batch_size=batch,decode_use_amp=bool(flags&2)),
        tiles=[dict(zip(("y0","x0","height","width","latent_h","latent_w"),
            TILE.unpack_from(raw,HEADER.size+i*TILE.size))) for i in range(count)],
        quantization=dict(codec=BACKEND,hot_bits=8,cold_bits=8,base_symbol_mode="entropy",
            hot_quant_step=hq,cold_quant_step=cq,rans_compact_alphabet=bool(flags&1),
            rans_y_core_radius=yr,rans_z_core_radius=zr,mask_entropy_codec="zstd",
            universal_dither=False,mean_centered_quantization=False),
        model=dict(M_latent=yc,N_hyper=zc,color_space="rgb",latent_stride=stride),
        y_streams=[raw[start:start+yl]],z_streams=[raw[start+yl:]],color_sideinfo=None,split_streams=None)
    _validate(p)
    return p
