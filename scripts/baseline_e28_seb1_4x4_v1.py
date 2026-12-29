"""Run the frozen E28 reference without invoking an experiment controller."""

import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compress_connect.research.base128_wire_20261028 import load_endpoint, pad_base
from compress_connect.research.effective_tolerance_20261104 import detector_tile, merge_predictions
from compress_connect.research.instance_repair_wire_20261026 import analyze_native
from compress_connect.research.sparse_symbol_wire_20261106 import SparseTables
from compress_connect.research.task_feature_wire_20261025 import qconfig



def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def verify_asset(spec, path=None):
    path = ROOT / (path if path is not None else spec["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    if sha(path) != spec["sha256"]:
        raise ValueError(f"Asset fingerprint mismatch: {path}")
    return path


def endpoint(manifest, role, device, directory=None):
    spec = manifest["endpoints"]
    root = Path(directory) if directory else ROOT / spec["directory"]
    verify_asset(spec["manifest"], root / "manifest.json")
    return load_endpoint(root, role, device)


def canonical_q(value):
    q = float(value)
    if not math.isfinite(q) or q < 8 or q > np.finfo(np.float32).max:
        raise ValueError("q must be a finite float32 value at least 8")
    return float(qconfig(q).cold_quant_step)

def analyze_image(sender, image):
    with Image.open(image) as im:
        rgb = np.array(im.convert("RGB"), copy=True)
    h, w = rgb.shape[:2]
    if not (0 < h <= 65536 and 0 < w <= 65536):
        raise ValueError("Image dimensions outside the protocol")
    value = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.
    value = F.pad(value, (0, (-w) % 64, 0, (-h) % 64), mode="replicate")
    _, raw = analyze_native(sender, value)
    return raw, h, w

def quantize(sender, raw, q):
    steps = sender.entropy_model.cpu_steps()[:, :128] * q
    scaled = (raw / steps).round()
    if not torch.isfinite(scaled).all() or scaled.abs().max() > 32700:
        raise ValueError("Quantized symbol outside finite ±32700 range")
    return scaled[0].numpy().astype(np.int16)

def detect(receiver, value, info, image_id):
    tiles = [detector_tile(receiver, features, y, x, info)[1]
             for y, x, features in receiver._feature_tiles(value.to(receiver.device), None, info)]
    return merge_predictions(tiles, image_id)