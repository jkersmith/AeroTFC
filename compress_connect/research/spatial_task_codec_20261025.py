"""Quantized task features with a receiver-selected spatial refinement path.

The sender only runs analysis/entropy coding. The receiver reads P3/P4/P5
features directly; no reconstructed RGB is used by the detection path.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from compress_connect.research.detail_recovery_20261025 import make_recovery_codec
from compress_connect.research.joint_codec_20261023 import ResidualContext

SCHEME = 'spatial-task-features-v1'
CELL = 8  # Eight stride-16 latent cells = one 128-pixel request region.


def local_detail_coordinates(raw, units):
    """Normalize channels at each position, with no image/tile-size statistic."""
    with torch.autocast(device_type=raw.device.type, enabled=False):
        positions = raw.float().movedim(1, -1).contiguous()
        centered = positions - positions.mean(-1, keepdim=True)
        rms = centered.square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()
        return (2 * units.float().reshape(1, 1, 1, 64) * centered / rms).movedim(-1, 1).contiguous()


def group_shape(shape):
    return tuple(math.ceil(int(s) / CELL) for s in shape)


def expand_groups(groups, shape):
    """Fixed-size regions, including partial regions along image boundaries."""
    gh, gw = group_shape(shape)
    grid = groups.reshape(groups.shape[0], 1, gh, gw)
    return grid.repeat_interleave(CELL, -2).repeat_interleave(CELL, -1)[..., :shape[0], :shape[1]]


def balanced_groups(probe, count=16, keep=4, device='cpu'):
    """Uncoupled exposure schedule: every region is visited once per block."""
    if count <= 0 or not 0 < keep <= count:
        raise ValueError('Invalid exposure geometry')
    stride = next(x for x in range(5, 5 + count) if math.gcd(x, count) == 1)
    indices = ((int(probe) * keep + torch.arange(keep, device=device)) * stride) % count
    return torch.zeros(1, count, device=device).scatter_(1, indices[None], 1.)


def optional_groups(gain, cost, rate_weight, fraction=.25):
    rank = gain.detach() - float(rate_weight) * cost.detach()
    keep = max(1, math.ceil(rank.shape[-1] * fraction))
    ids = torch.argsort(rank, descending=True, stable=True, dim=-1)[:, :keep]
    return torch.zeros_like(rank).scatter_(1, ids, (rank.gather(1, ids) > 0).float())


class SpatialAnalysis(nn.Module):
    def __init__(self, previous, units):
        super().__init__()
        self.shared = copy.deepcopy(previous.shared)
        self.blocks = copy.deepcopy(previous.blocks)
        self.base_head = copy.deepcopy(previous.base_head)
        self.detail_reduce = nn.Conv2d(192, 32, 1)
        self.detail_project = nn.Conv2d(32 * 16, 64, 1)
        self.detail_local = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, groups=64),
                                         nn.GELU(), nn.Conv2d(64, 64, 1))
        self.register_buffer('units', units.detach().clone())

    def forward(self, image):
        x = image
        for i, layer in enumerate(self.shared):
            x = layer(x)
            if i % 2:
                x = self.blocks[i // 2](x)
            if i == 3:
                # Fine-task gradients do not rewrite the base analysis path.
                source = x.detach()
        base = self.base_head(x)
        detail = F.gelu(self.detail_reduce(source))
        if detail.shape[-2] % 4 or detail.shape[-1] % 4:
            detail = F.pad(detail, (0, (-detail.shape[-1]) % 4, 0, (-detail.shape[-2]) % 4), mode='replicate')
        phase = self.detail_project(F.pixel_unshuffle(detail, 4))
        raw = phase + self.detail_local(phase)
        detail = local_detail_coordinates(raw, self.units)
        return torch.cat((base, detail), 1)


class SpatialResidual(nn.Module):
    def __init__(self, channels, hidden=200):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(hidden, channels, 3, padding=1))

    def forward(self, x):
        return x + .2 * self.net(x)


class TaskSynthesis(nn.Module):
    def __init__(self, units):
        super().__init__()
        self.base_stem = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1), nn.GELU(), SpatialResidual(256))
        self.base_context = ResidualContext(256, 64, conditioned=True)
        self.base_up = nn.Sequential(nn.Conv2d(256, 1024, 1), nn.PixelShuffle(2), nn.GELU(), SpatialResidual(256))
        self.base_p3 = nn.Conv2d(256, 384, 1)
        self.base_p4 = nn.Conv2d(256, 768, 1)
        self.base_down = nn.Sequential(nn.Conv2d(256, 384, 3, stride=2, padding=1), nn.GELU(),
                                       ResidualContext(384, 96, conditioned=True))
        self.base_p5 = nn.Conv2d(384, 768, 1)
        # Bias-free operations ensure an absent refinement has exactly zero effect.
        self.detail_phase = nn.Sequential(nn.Conv2d(64, 128, 1, bias=False), nn.PixelShuffle(2), nn.GELU(),
                                           nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.GELU())
        self.detail_p3 = nn.Conv2d(64, 384, 1, bias=False)
        self.detail_p4 = nn.Conv2d(64, 768, 3, stride=2, padding=1, bias=False)
        self.detail_p5 = nn.Conv2d(64, 768, 3, stride=4, padding=1, bias=False)
        self.register_buffer('units', units.detach().clone())

    def base_features(self, base, q):
        x = self.base_context(self.base_stem(base), q)
        down = self.base_down[1](self.base_down[0](x))
        down = self.base_down[2](down, q)
        return [self.base_p3(self.base_up(x)), self.base_p4(x), self.base_p5(down)]

    def detail_features(self, detail):
        x = self.detail_phase(detail / self.units.reshape(1, 64, 1, 1))
        return [self.detail_p3(x), self.detail_p4(x), self.detail_p5(x)]


class ReceiverSelector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(385, 64, 1), nn.GELU(), nn.Conv2d(64, 2, 1))
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad(): self.net[-1].bias[1] = -4.

    def forward(self, p3, q):
        x = p3.detach().float()
        plane = x.new_full((x.shape[0], 1, *x.shape[-2:]), math.log2(float(q)))
        with torch.autocast(device_type=x.device.type, enabled=False):
            value = self.net(torch.cat((x, plane), 1))
            value = F.avg_pool2d(value, 16, 16, ceil_mode=True, count_include_pad=False)
        return 8 * value[:, 0].flatten(1).tanh(), F.softplus(value[:, 1].flatten(1))


class SpatialTaskSystem(nn.Module):
    def __init__(self, old, detector):
        super().__init__()
        self.encoder = SpatialAnalysis(old.adaptive_encoder, old.adaptive_encoder.canonical_units)
        self.entropy_model = copy.deepcopy(old.entropy_model)
        self.entropy_model.detail_log_unit.requires_grad_(False)
        self.entropy_model.soft_quantizer_enabled = False
        self.synthesis = TaskSynthesis(self.encoder.units)
        self.selector = ReceiverSelector()
        self.head = copy.deepcopy(detector.model[-1])
        self.head.eval().requires_grad_(False)
        self.detail_recovery_scheme = SCHEME

    def train(self, mode=True):
        super().train(mode)
        self.head.eval()
        return self

    def codec_parameters(self):
        for name, parameter in self.named_parameters():
            if not name.startswith('head.'):
                yield parameter

    def quantize(self, y, q):
        """Hard lattice in the forward pass and matched continuous rate gradients."""
        entropy = self.entropy_model
        with torch.autocast(device_type=y.device.type, enabled=False):
            y = y.float()
            z = entropy.hyper_analysis(y)
            zh, zp = entropy.entropy_bottleneck(z, ste_reconstruction=True, quant_steps=entropy.z_quant_steps())
            zh = zh + (zh.clamp(-128, 127) - zh).detach()
            scales, means = entropy.decode_parameters(zh, y.shape[-2:])
            yh, yp = entropy.gaussian_conditional(y, scales, means,
                quant_steps=entropy.effective_quant_steps() * float(q), ste_reconstruction=True)
            # Rounded CDF frequencies and escape symbols match the actual coder;
            # gradients still come from its continuous probability surrogate.
            from compress_connect.compression.conditional_rans import UniformConditionalRansCodec
            from compress_connect.research.task_feature_wire_20261025 import qconfig
            bits = UniformConditionalRansCodec.rate_bits(entropy, y, yh, qconfig(q), exact_forward=True)['probability_bits']
        return yh, bits

    def base_stream(self, y):
        return torch.cat((y[:, :128], torch.zeros_like(y[:, 128:])), 1)

    def detail_stream(self, y, groups):
        mask = expand_groups(groups, y.shape[-2:])
        return torch.cat((torch.zeros_like(y[:, :128]), mask * y[:, 128:]), 1)

    def predict_features(self, base_y, detail_y, q):
        features = self.synthesis.base_features(base_y[:, :128], q)
        if detail_y is not None:
            features = [a + b for a, b in zip(features, self.synthesis.detail_features(detail_y[:, 128:]))]
        return self.head(features)


def make_system(reference, initial=None, checkpoint=None, device='cpu', seed=42):
    torch.manual_seed(seed)
    old, _ = make_recovery_codec()
    if initial:
        package = torch.load(Path(initial), map_location='cpu', weights_only=False)
        old.load_state_dict(package['codec_state'], strict=True)
    system = SpatialTaskSystem(old, reference)
    del old
    if checkpoint:
        package = torch.load(Path(checkpoint), map_location='cpu', weights_only=False)
        if package.get('scheme') != SCHEME:
            raise ValueError('Task-feature checkpoint scheme mismatch')
        system.load_state_dict(package['system_state'], strict=True)
    return system.to(device)


def teacher_forward(reference, image):
    captured = []
    handle = reference.model[-1].register_forward_pre_hook(lambda module, args: captured.extend(args[0]))
    try:
        with torch.no_grad():
            output = reference(image)
    finally:
        handle.remove()
    return output, [x.detach() for x in captured]


def task_feature_error(student, teacher, batch):
    """Equal instance weights; high-resolution foreground receives half the weight."""
    from compress_connect.research.detail_guided_codec_20261023 import feature_preservation
    cosine, levels = feature_preservation(student, teacher, batch)
    relative = []
    for s, t in zip(student, teacher):
        scale = t.float().square().mean(1, keepdim=True).sqrt().clamp_min(.1).detach()
        relative.append(F.smooth_l1_loss(s.float() / scale, t.float() / scale, beta=.5))
    return cosine + (2 * relative[0] + relative[1] + relative[2]) / 4, levels


def task_objective(system, reference, batch, q, probe, rate_weight):
    from compress_connect.research.detail_guided_codec_20261023 import instance_preservation
    y = system.encoder(batch['img'])
    base_y, base_bits = system.quantize(system.base_stream(y), q)
    base = system.synthesis.base_features(base_y[:, :128], q)
    gain, cost = system.selector(base[0], q)
    groups = balanced_groups(probe, gain.shape[1], max(1, math.ceil(gain.shape[1] / 4)), y.device)
    detail_y, detail_bits = system.quantize(system.detail_stream(y, groups), q)
    delta = system.synthesis.detail_features(detail_y[:, 128:])
    # Explicit role separation: base learns its own task; refinement learns the
    # residual task error without task gradients escaping through the base path.
    full = [a.detach() + b for a, b in zip(base, delta)]
    base_output, full_output = system.head(base), system.head(full)
    base_loss = reference.loss(dict(batch, img=batch['img']), preds=base_output)[0].sum()
    full_loss, items = reference.loss(dict(batch, img=batch['img']), preds=full_output)
    full_loss = full_loss.sum()
    teacher_output, teacher = teacher_forward(reference, batch['img'])
    base_feat, base_levels = task_feature_error(base, teacher, batch)
    full_feat, full_levels = task_feature_error(full, teacher, batch)
    cls, loc, bg, supported = instance_preservation(full_output, teacher_output, batch)
    pixels = batch['img'].shape[0] * batch['img'].shape[-2] * batch['img'].shape[-1]
    # Both independently coded streams count, including the all-zero portions.
    from compress_connect.research.task_feature_wire_20261025 import HEADER
    framing_bits = 8 * (3 * HEADER.size + 2 * math.ceil(groups.shape[1] / 8))
    rate = (base_bits + detail_bits + framing_bits) / pixels
    objective = base_loss + full_loss + base_feat + full_feat + .1 * cls + loc + .1 * bg + float(rate_weight) * rate
    group = int(probe) % gain.shape[1]
    with torch.no_grad(), torch.autocast(device_type=y.device.type, enabled=False):
        one = torch.zeros_like(groups); one[:, group] = 1
        candidate_y, candidate_bits = system.quantize(system.detail_stream(y.detach(), one), q)
        candidate_delta = system.synthesis.detail_features(candidate_y[:, 128:])
        candidate = [a.detach().float() + b for a, b in zip(base, candidate_delta)]
        # Both labels are evaluated from precisely the same decoded base features.
        baseline_output = system.head([a.detach().float() for a in base])
        candidate_output = system.head(candidate)
        before = reference.loss(batch, preds=baseline_output)[0].sum()
        after = reference.loss(batch, preds=candidate_output)[0].sum()
        observed_gain = before - after
        observed_cost = (candidate_bits + 8 * (2 * HEADER.size + 2 * math.ceil(groups.shape[1] / 8))) / pixels
    gain_loss = F.smooth_l1_loss(gain[0, group], observed_gain.clamp(-8, 8), beta=.05)
    cost_loss = F.smooth_l1_loss(cost[0, group], observed_cost.clamp(0, 2), beta=.005)
    objective = objective + .1 * gain_loss + .05 * cost_loss
    with torch.no_grad():
        steps = system.entropy_model.effective_quant_steps() * float(q)
        symbols = torch.round(y[:, 128:].float() / steps[:, 128:])
        policy = optional_groups(gain, cost, rate_weight)
        detail_rms = sum(d.float().square().mean() for d in delta).sqrt()
    parts = dict(base_detection=base_loss, full_detection=full_loss, base_feature=base_feat,
        full_feature=full_feat, feature_s8=full_levels[0], feature_s16=full_levels[1], feature_s32=full_levels[2],
        base_feature_s8=base_levels[0], rate=rate, base_rate=base_bits / pixels, detail_rate=detail_bits / pixels,
        gain_regression=gain_loss, cost_regression=cost_loss, observed_task_gain=observed_gain,
        observed_marginal_bpp=observed_cost, detail_feature_rms=detail_rms,
        candidate_nonzero_symbol_fraction=(symbols != 0).float().mean(),
        selected_groups=groups.sum(), policy_groups=policy.sum(), supported_instances=objective.new_tensor(float(supported)),
        box=items[0], classification=items[1], dfl=items[2])
    return objective, parts, dict(groups=groups.detach(), policy=policy, predicted_gain=gain.detach(),
                                  predicted_cost=cost.detach(), candidate_y=y.detach())
