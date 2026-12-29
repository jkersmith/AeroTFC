"""One base packet, a receiver request, and an independently coded refinement.

The byte ledger includes both directions and all headers. Sender candidates
are private sender state; the receiver accepts only decoded packets and weights.
"""
from __future__ import annotations

import hashlib
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from compress_connect.compression.conditional_rans import UniformConditionalRansCodec
from compress_connect.compression.nonuniform_quantization import NonUniformQuantizationConfig
from compress_connect.research.recovery_wire_20261025 import model_id
from compress_connect.research.spatial_task_codec_20261025 import CELL, group_shape, expand_groups, optional_groups

HEADER = struct.Struct('<4sBBH16s16s4If4I')
MAGIC = b'CTF1'
BASE, REQUEST, DETAIL = 0, 1, 2


def qconfig(q):
    q = struct.unpack('<f', struct.pack('<f', float(q)))[0]
    return NonUniformQuantizationConfig(hot_bits=8, cold_bits=8, hot_quant_step=q,
        cold_quant_step=q, base_symbol_mode='entropy', rans_compact_alphabet=True,
        rans_y_core_radius=31, rans_z_core_radius=15, entropy_codec='zstd', entropy_level=1)


def mask_bytes(groups):
    values = groups.detach().cpu().numpy().reshape(-1)
    if not np.isin(values, (0, 1)).all():
        raise ValueError('Nonbinary request mask')
    return np.packbits(values.astype(np.uint8), bitorder='little').tobytes()


def frame(kind, identifier, session, height, width, latent_shape, q, mask=b'', y=b'', z=b''):
    values = (MAGIC, 1, kind, 0, identifier, session, height, width, *latent_shape,
              float(q), len(mask), len(y), len(z), 0)
    body = mask + y + z
    header = HEADER.pack(*values)
    crc = zlib.crc32(header[:-4] + body)
    return header[:-4] + struct.pack('<I', crc) + body


def parse(packet, identifier):
    if len(packet) < HEADER.size:
        raise ValueError('Truncated task-feature header')
    magic, version, kind, flags, actual, session, h, w, lh, lw, q, ml, yl, zl, crc = HEADER.unpack_from(packet)
    if (magic, version, flags) != (MAGIC, 1, 0) or kind not in (BASE, REQUEST, DETAIL):
        raise ValueError('Unsupported task-feature packet')
    if actual != identifier:
        raise ValueError('Task-feature model mismatch')
    if not (0 < h <= 65536 and 0 < w <= 65536 and math.isfinite(q) and q > 0):
        raise ValueError('Invalid packet geometry or quantization')
    if (lh, lw) != (math.ceil(h / 64) * 4, math.ceil(w / 64) * 4):
        raise ValueError('Latent geometry mismatch')
    if len(packet) != HEADER.size + ml + yl + zl:
        raise ValueError('Task-feature payload length mismatch')
    body = packet[HEADER.size:]
    if zlib.crc32(packet[:HEADER.size - 4] + body) != crc:
        raise ValueError('Task-feature CRC mismatch')
    count = math.prod(group_shape((lh, lw)))
    if kind == BASE:
        if ml or not yl or not zl:
            raise ValueError('Invalid base stream')
    elif ml != math.ceil(count / 8) or (kind == REQUEST and (yl or zl)) or (kind == DETAIL and (not yl or not zl)):
        raise ValueError('Invalid request/refinement stream')
    groups = None
    if ml:
        bits = np.unpackbits(np.frombuffer(body[:ml], dtype=np.uint8), bitorder='little')
        if bits[count:].any() or not bits[:count].any():
            raise ValueError('Noncanonical or empty request mask')
        groups = torch.from_numpy(bits[:count].copy()).float().reshape(1, count)
    return dict(kind=kind, session=session, height=h, width=w, shape=(lh, lw), q=q,
                groups=groups, mask=body[:ml], y=body[ml:ml + yl], z=body[ml + yl:])


def same_session(a, b):
    for key in ('session', 'height', 'width', 'shape', 'q'):
        if a[key] != b[key]:
            raise ValueError('Request/refinement does not match base session')


@torch.no_grad()
def encode_stream(system, latent, q):
    ys, zs, shape, _ = UniformConditionalRansCodec.encode(system.entropy_model, latent.float(), qconfig(q))
    assert len(ys) == len(zs) == 1 and tuple(shape[-2:]) == tuple(s // 4 for s in latent.shape[-2:])
    return ys[0], zs[0]


@torch.no_grad()
def decode_stream(system, info, device):
    lh, lw = info['shape']
    return UniformConditionalRansCodec.decode(system.entropy_model, [info['y']], [info['z']],
        (1, 192, lh, lw), (1, 128, lh // 4, lw // 4), qconfig(info['q']), device)


@torch.no_grad()
def encode_base(system, candidate, height, width, q):
    base = system.base_stream(candidate)
    ys, zs = encode_stream(system, base, q)
    identifier = model_id(system)
    session = hashlib.sha256(identifier + struct.pack('<2If', height, width, q) + ys + zs).digest()[:16]
    return frame(BASE, identifier, session, height, width, candidate.shape[-2:], q, y=ys, z=zs)


@torch.no_grad()
def receive_base(system, packet, device):
    info = parse(packet, model_id(system))
    if info['kind'] != BASE:
        raise ValueError('Expected base packet')
    expected = hashlib.sha256(model_id(system) + struct.pack('<2If', info['height'], info['width'], info['q']) + info['y'] + info['z']).digest()[:16]
    if expected != info['session']:
        raise ValueError('Invalid base session binding')
    latent = decode_stream(system, info, device)
    if bool(latent[:, 128:].count_nonzero()):
        raise ValueError('Base packet contains refinement symbols')
    return latent, info


def make_request(system, base_info, groups):
    if not bool(groups.sum()):
        return b''
    if groups.numel() != math.prod(group_shape(base_info['shape'])):
        raise ValueError('Request region geometry mismatch')
    return frame(REQUEST, model_id(system), base_info['session'], base_info['height'], base_info['width'],
                 base_info['shape'], base_info['q'], mask=mask_bytes(groups))


@torch.no_grad()
def respond(system, candidate, base_packet, request):
    identifier = model_id(system)
    base, req = parse(base_packet, identifier), parse(request, identifier)
    if base['kind'] != BASE or req['kind'] != REQUEST:
        raise ValueError('Expected base and request packets')
    same_session(base, req)
    if tuple(candidate.shape[-2:]) != base['shape']:
        raise ValueError('Sender candidate geometry mismatch')
    stream = system.detail_stream(candidate, req['groups'].to(candidate.device))
    ys, zs = encode_stream(system, stream, req['q'])
    return frame(DETAIL, identifier, req['session'], req['height'], req['width'], req['shape'], req['q'], req['mask'], ys, zs)


@torch.no_grad()
def receive_detail(system, base_info, request, response, device):
    req, detail = parse(request, model_id(system)), parse(response, model_id(system))
    if req['kind'] != REQUEST or detail['kind'] != DETAIL:
        raise ValueError('Expected request and refinement packets')
    same_session(base_info, req); same_session(req, detail)
    if req['mask'] != detail['mask']:
        raise ValueError('Refinement does not answer the requested regions')
    latent = decode_stream(system, detail, device)
    allowed = expand_groups(req['groups'].to(device), req['shape'])
    if bool(latent[:, :128].count_nonzero()) or bool((latent[:, 128:] * (1 - allowed)).count_nonzero()):
        raise ValueError('Refinement contains unrequested symbols')
    return latent


def origins(length, size=80, overlap=16):
    # Latent-space tile plan; all origins also align with request cells.
    step = size - overlap
    values = list(range(0, max(1, length - overlap), step))
    return [v for v in values if v < length]


@torch.no_grad()
def analyze_original(system, path, device, tile=1024, overlap=128, guard=64):
    """Read native source once, form a global latent with aligned guarded tiles."""
    with Image.open(path) as image:
        rgb = np.asarray(image.convert('RGB')).copy()
    h, w = rgb.shape[:2]
    image = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)[None]
    ph, pw = math.ceil(h / 64) * 64, math.ceil(w / 64) * 64
    image = F.pad(image, (0, pw - w, 0, ph - h), mode='replicate')
    canvas = torch.zeros(1, 192, ph // 16, pw // 16)
    weights = torch.zeros(1, 1, ph // 16, pw // 16)
    for y0 in range(0, ph, tile - overlap):
        for x0 in range(0, pw, tile - overlap):
            y1, x1 = min(ph, y0 + tile), min(pw, x0 + tile)
            ey0, ex0, ey1, ex1 = max(0, y0 - guard), max(0, x0 - guard), min(ph, y1 + guard), min(pw, x1 + guard)
            value = system.encoder(image[..., ey0:ey1, ex0:ex1].to(device)).float().cpu()
            dy, dx = (y0 - ey0) // 16, (x0 - ex0) // 16
            value = value[..., dy:dy + (y1 - y0) // 16, dx:dx + (x1 - x0) // 16]
            # Positive weights avoid uncovered endpoints; all boundaries are explicit.
            fy = torch.hann_window(value.shape[-2] + 2, periodic=False)[1:-1].clamp_min(.05)
            fx = torch.hann_window(value.shape[-1] + 2, periodic=False)[1:-1].clamp_min(.05)
            weight = fy[:, None] * fx[None, :]
            canvas[..., y0 // 16:y1 // 16, x0 // 16:x1 // 16] += value * weight
            weights[..., y0 // 16:y1 // 16, x0 // 16:x1 // 16] += weight
    if not bool((weights > 0).all()):
        raise RuntimeError('Analysis tile plan left uncovered cells')
    return (canvas / weights).to(device), h, w


@torch.no_grad()
def receiver_plan(system, base_y, q, rate_weight, forced=False):
    h, w = base_y.shape[-2:]
    gh, gw = group_shape((h, w))
    gains, costs, weights = [torch.zeros(1, gh, gw, device=base_y.device) for _ in range(3)]
    for y0 in origins(h):
        for x0 in origins(w):
            crop = base_y[..., y0:min(h, y0 + 80), x0:min(w, x0 + 80)]
            # The decoder requires even latent dimensions for P5; source padding guarantees this.
            feature = system.synthesis.base_features(crop[:, :128], q)[0]
            gain, cost = system.selector(feature, q)
            sh, sw = group_shape(crop.shape[-2:]); gy, gx = y0 // CELL, x0 // CELL
            gains[:, gy:gy + sh, gx:gx + sw] += gain.reshape(1, sh, sw)
            costs[:, gy:gy + sh, gx:gx + sw] += cost.reshape(1, sh, sw)
            weights[:, gy:gy + sh, gx:gx + sw] += 1
    if not bool((weights > 0).all()):
        raise RuntimeError('Receiver request plan left uncovered regions')
    gain, cost = (gains / weights).flatten(1), (costs / weights).flatten(1)
    if forced:
        keep = max(1, math.ceil(gh * gw / 4))
        ids = torch.argsort(gain - rate_weight * cost, descending=True, stable=True)[:, :keep]
        groups = torch.zeros_like(gain).scatter_(1, ids, 1.)
    else:
        groups = optional_groups(gain, cost, rate_weight)
    return groups, gain, cost


@torch.no_grad()
def detect_latents(system, base_y, detail_y, q, height, width, image_id, mapping=(1, 3, 4, 6)):
    from torchvision.ops import batched_nms
    from ultralytics.utils.nms import non_max_suppression
    boxes, scores, classes = [], [], []
    lh, lw = base_y.shape[-2:]
    for y0 in origins(lh):
        for x0 in origins(lw):
            y1, x1 = min(lh, y0 + 80), min(lw, x0 + 80)
            # Keep a 64-pixel decoder halo, then crop all three detector levels.
            ey0, ex0, ey1, ex1 = max(0, y0 - 4), max(0, x0 - 4), min(lh, y1 + 4), min(lw, x1 + 4)
            base = system.synthesis.base_features(base_y[:, :128, ey0:ey1, ex0:ex1], q)
            if detail_y is not None:
                delta = system.synthesis.detail_features(detail_y[:, 128:, ey0:ey1, ex0:ex1])
                base = [a + b for a, b in zip(base, delta)]
            feats = []
            for feature, stride in zip(base, (8, 16, 32)):
                start_y, start_x = (y0 - ey0) * 16 // stride, (x0 - ex0) * 16 // stride
                th, tw = (y1 - y0) * 16 // stride, (x1 - x0) * 16 // stride
                feats.append(feature[..., start_y:start_y + th, start_x:start_x + tw])
            output = system.head(feats)
            prediction = output[0] if isinstance(output, tuple) else output
            result = non_max_suppression(prediction, conf_thres=.001, iou_thres=.6, max_det=300,
                                         nc=4, end2end=bool(system.head.end2end))[0]
            if not len(result):
                continue
            result[:, [0, 2]] += x0 * 16; result[:, [1, 3]] += y0 * 16
            result[:, [0, 2]].clamp_(0, width); result[:, [1, 3]].clamp_(0, height)
            valid = (result[:, 2] > result[:, 0]) & (result[:, 3] > result[:, 1])
            result = result[valid]
            boxes.append(result[:, :4].cpu()); scores.append(result[:, 4].cpu()); classes.append(result[:, 5].long().cpu())
    if not boxes:
        return []
    boxes, scores, classes = torch.cat(boxes), torch.cat(scores), torch.cat(classes)
    keep = batched_nms(boxes, scores, classes, .5)[:300]
    return [dict(image_id=int(image_id), category_id=int(mapping[int(classes[i])]),
                 bbox=[float(boxes[i, 0]), float(boxes[i, 1]), float(boxes[i, 2] - boxes[i, 0]), float(boxes[i, 3] - boxes[i, 1])],
                 score=float(scores[i])) for i in keep]
