"""Single-stream detail analysis and detector-guided task preservation.

The detail path is fused before quantization. There is no unencoded feature
skip, importance-map payload, or detector on the sender. Frozen raw-image
reference predictions are used only by the training objective.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from compress_connect.research.joint_codec_20261023 import (
    ContextDecoder, ContextEncoder, WARM, differentiable_codec, make_joint_codec,
)
from compress_connect.research.revision_adapters_20261022 import QuantizationConditionedCodec


class DetailEncoder(ContextEncoder):
    """Carry H/4 phase information into the existing H/16 entropy latent."""

    def __init__(self, old, detail_channels=8):
        nn.Module.__init__(self)
        self.shared, self.base_head, self.blocks = old.shared, old.base_head, old.blocks
        self.detail_reduce = nn.Conv2d(128, detail_channels, 1)
        self.detail_project = nn.Conv2d(detail_channels * 16, 192, 1)
        nn.init.normal_(self.detail_project.weight, std=1e-3)
        nn.init.zeros_(self.detail_project.bias)
        self.detail_enabled = True

    def forward(self, x, task_guidance_h8=None, compute_aux=True):
        detail = None
        for i, layer in enumerate(self.shared):
            x = layer(x)
            if i % 2:
                x = self.blocks[i // 2](x)
            if i == 3 and self.detail_enabled:
                detail = F.gelu(self.detail_reduce(x))
        y = self.base_head(x)
        if detail is not None:
            # Padding makes odd-sized callers agree with the ceil-stride main path.
            ph, pw = (-detail.shape[-2]) % 4, (-detail.shape[-1]) % 4
            if ph or pw:
                detail = F.pad(detail, (0, pw, 0, ph), mode='replicate')
            detail = F.pixel_unshuffle(detail, 4)
            if detail.shape[-2:] != y.shape[-2:]:
                raise ValueError('Detail and main latent grids must be identical')
            y = y + .2 * self.detail_project(detail)
        return y, None, None


def make_detail_codec(structure='detail', device='cpu', checkpoint=None, seed=42):
    if structure not in {'base', 'resctx', 'sfma', 'detail'}:
        raise ValueError(structure)
    model, config = make_joint_codec('resctx' if structure == 'detail' else structure,
                                     device='cpu', seed=seed)
    if structure == 'detail':
        model.adaptive_encoder = DetailEncoder(model.adaptive_encoder)
        model.__class__ = QuantizationConditionedCodec
        model.adaptive_encoder.requires_grad_(True)
        model.adaptive_decoder.requires_grad_(True)
        model.joint_structure = 'resctx'  # Existing differentiable path sets packet q.
    config['detail_structure'] = structure
    config['joint_structure'] = structure
    model.detail_structure = structure
    if checkpoint is not None:
        package = torch.load(Path(checkpoint), map_location='cpu', weights_only=False)
        if package['structure'] != structure:
            raise ValueError('Checkpoint architecture does not match')
        model.load_state_dict(package['codec_state'], strict=True)
    return model.to(device), config


def prediction_parts(output):
    """Current installed Ultralytics non-end-to-end head contract."""
    if not isinstance(output, tuple) or len(output) != 2:
        raise ValueError('Use an unfused detector in eval mode for paired supervision')
    decoded, dense = output
    if not {'boxes', 'scores', 'feats'} <= dense.keys():
        raise ValueError('Detector dense predictions are unavailable')
    return decoded, dense


def box_iou_one(boxes, target):
    lo = torch.maximum(boxes[:, :2], target[:2])
    hi = torch.minimum(boxes[:, 2:], target[2:])
    inter = (hi - lo).clamp_min(0).prod(-1)
    area = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(-1)
    target_area = (target[2:] - target[:2]).clamp_min(0).prod()
    return inter / (area + target_area - inter).clamp_min(1e-9)


def xywh_to_xyxy(box):
    return torch.cat((box[..., :2] - box[..., 2:] / 2,
                      box[..., :2] + box[..., 2:] / 2), -1)


def feature_preservation(student, teacher, batch):
    """Equal-instance ROI reduction, separate hard background, level normalization."""
    terms = []
    for sf, tf in zip(student, teacher):
        # Cosine distance removes the effect of absolute feature magnitude.
        error = (1 - (F.normalize(sf.float(), dim=1, eps=1e-6) *
                      F.normalize(tf.detach().float(), dim=1, eps=1e-6)).sum(1)).clamp_min(0)
        error = error * (tf.detach().float().norm(dim=1) > 1e-6)
        b, h, w = error.shape
        foreground = torch.zeros((b, h, w), device=sf.device, dtype=torch.bool)
        per_instance = []
        for index, box in zip(batch['batch_idx'].long(), batch['bboxes']):
            cx, cy, bw, bh = [float(v) for v in box.detach()]
            x1, y1 = max(0, math.floor((cx - bw / 2) * w)), max(0, math.floor((cy - bh / 2) * h))
            x2, y2 = min(w, max(x1 + 1, math.ceil((cx + bw / 2) * w))), min(h, max(y1 + 1, math.ceil((cy + bh / 2) * h)))
            if x1 >= w or y1 >= h or x2 <= x1 or y2 <= y1:
                continue
            foreground[index, y1:y2, x1:x2] = True
            per_instance.append(error[index, y1:y2, x1:x2].mean())
        fg = torch.stack(per_instance).mean() if per_instance else error.sum() * 0
        background = error[~foreground]
        bg = background.topk(min(128, background.numel())).values.mean() if background.numel() else error.sum() * 0
        terms.append(fg + .1 * bg)
    if len(terms) != 3:
        raise ValueError('Expected stride 8/16/32 detector features')
    return (2 * terms[0] + terms[1] + terms[2]) / 4, terms


def instance_preservation(student_output, teacher_output, batch):
    """Same-anchor class/location preservation for GT-supported reference outputs.

    GT detection supervision still applies to *all* objects, including objects
    not supported by the raw reference. This mask only controls distillation.
    """
    sp, sd = prediction_parts(student_output)
    tp, td = prediction_parts(teacher_output)
    if sp.shape != tp.shape:
        raise ValueError('Paired predictions must use the same spatial grid')
    height, width = batch['img'].shape[-2:]
    scale = sp.new_tensor([width, height, width, height])
    sb = sp[:, :4].transpose(1, 2).float() / scale
    tb = tp[:, :4].transpose(1, 2).detach().float() / scale
    txy = xywh_to_xyxy(tb)
    cls_terms, loc_terms = [], []
    with torch.no_grad():
        pairs = []
        for gi, (bi, category, gtbox) in enumerate(zip(batch['batch_idx'].long(), batch['cls'].long().flatten(), batch['bboxes'])):
            overlaps = box_iou_one(txy[bi], xywh_to_xyxy(gtbox))
            prob = td['scores'][bi, category].sigmoid()
            eligible = (overlaps >= .5) & (prob >= .1) & (td['scores'][bi].argmax(0) == category)
            if bool(eligible.any()):
                quality = (overlaps * prob).masked_fill(~eligible, -1)
                scores, indices = quality.topk(min(8, len(quality)))
                pairs.extend((float(score), int(bi), int(category), gi, int(index))
                             for score, index in zip(scores.cpu(), indices.cpu()) if score >= 0)
        # A single raw anchor cannot stand in for multiple overlapping instances.
        supported, used_gt, used_anchor = [], set(), set()
        for score, bi, category, gi, index in sorted(pairs, key=lambda v: (-v[0], v[1], v[3], v[4])):
            if gi not in used_gt and (bi, index) not in used_anchor:
                supported.append((bi, category, index))
                used_gt.add(gi); used_anchor.add((bi, index))
    for bi, category, index in supported:
        # Preserve the complete class vector, not just the largest response.
        target_logits = td['scores'][bi, :, index].detach().float()
        probability = target_logits.sigmoid()
        cls_terms.append((F.binary_cross_entropy_with_logits(
            sd['scores'][bi, :, index].float(), probability) -
            F.binary_cross_entropy_with_logits(target_logits, probability)).clamp_min(0))
        loc_terms.append(F.smooth_l1_loss(sb[bi, index], tb[bi, index], beta=.02))
    zero = sd['scores'].sum() * 0
    cls = torch.stack(cls_terms).mean() if cls_terms else zero
    loc = torch.stack(loc_terms).mean() if loc_terms else zero
    # Only penalize new responses at anchors outside expanded GT rectangles.
    centers = []
    for f, stride in zip(sd['feats'], [8, 16, 32]):
        h, w = f.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(h, device=sp.device), torch.arange(w, device=sp.device), indexing='ij')
        centers.append(torch.stack(((xx.flatten() + .5) * stride / width,
                                    (yy.flatten() + .5) * stride / height), -1))
    centers = torch.cat(centers)
    background = torch.ones((sp.shape[0], len(centers)), device=sp.device, dtype=torch.bool)
    for bi, box in zip(batch['batch_idx'].long(), batch['bboxes']):
        lo, hi = box[:2] - .625 * box[2:], box[:2] + .625 * box[2:]
        background[bi] &= ~((centers >= lo).all(-1) & (centers <= hi).all(-1))
    extra = (sd['scores'].float().sigmoid() - td['scores'].detach().float().sigmoid()).clamp_min(0).square().amax(1)
    extra = extra[background]
    bg = extra.topk(min(128, extra.numel())).values.mean() if extra.numel() else zero
    return cls, loc, bg, len(supported)


def guided_objective(codec, receiver, reference, batch, q, *, guided=True, joint=False):
    image = batch['img']
    rec, rate = differentiable_codec(codec, image, q)
    compressed = dict(batch, img=rec.clamp(0, 1))
    compressed_output = receiver(compressed['img'])
    rec_loss, rec_items = receiver.loss(compressed, preds=compressed_output)
    rec_loss = rec_loss.sum()
    zero = rec_loss * 0
    raw_loss = zero
    if joint:
        raw_output = receiver(image)
        raw_loss = receiver.loss(batch, preds=raw_output)[0].sum()
    cls, loc, bg, feat, count = zero, zero, zero, zero, 0
    if guided:
        with torch.no_grad():
            teacher_output = reference(image)
        _, dense_rec = prediction_parts(compressed_output)
        _, dense_teacher = prediction_parts(teacher_output)
        feat, levels = feature_preservation(dense_rec['feats'], dense_teacher['feats'], batch)
        cls, loc, bg, count = instance_preservation(compressed_output, teacher_output, batch)
    else:
        levels = [zero, zero, zero]
    mse = F.mse_loss(rec.float(), image.float())
    total = rec_loss + .5 * raw_loss + .05 * rate + 10 * mse + .1 * feat + .1 * cls + loc + .1 * bg
    parts = dict(detection_compressed=rec_loss, detection_raw=raw_loss, rate=rate, pixel_mse=mse,
                 box=rec_items[0], classification=rec_items[1], dfl=rec_items[2],
                 feature=feat, instance_class=cls, instance_location=loc, background=bg,
                 feature_s8=levels[0], feature_s16=levels[1], feature_s32=levels[2],
                 supported_instances=rec_loss.new_tensor(float(count)))
    return total, parts
