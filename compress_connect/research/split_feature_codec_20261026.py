"""Early-feature transport with a pretrained, jointly trainable receiver.

This is an independent candidate. It does not alter the sealed continuous run.
The sender never executes the detector tail or its detection head.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from compress_connect.research.detail_units_codec_20261025 import DetailUnitEntropy
from compress_connect.research.spatial_task_codec_20261025 import (
    ReceiverSelector, balanced_groups, expand_groups)
from compress_connect.research.spatial_task_contrast_20261026 import make_system as make_previous

SCHEME = 'split-early-feature-conditional-v4'
SPLIT = 3
SOURCE_CHANNELS = 384


class SplitUnitEntropy(DetailUnitEntropy):
    def effective_quant_steps(self, spatial_steps=None):
        steps = super().effective_quant_steps(spatial_steps)
        base = self.base_log_unit.float().exp().clamp(1e-4, 1.)
        factor = torch.cat((base, base.new_ones(64))).reshape(1, 192, 1, 1)
        return steps * factor

    def decode_parameters(self, z_hat, target_size):
        scales,means = super().decode_parameters(z_hat,target_size)
        kind = getattr(self,'coding_kind',None)
        if kind is None:
            return scales,means
        support = torch.zeros_like(scales,dtype=torch.bool)
        if kind == 'base':
            support[:,:128] = True
        elif kind == 'detail':
            groups = getattr(self,'coding_groups',None)
            if groups is None:
                raise ValueError('Detail entropy requires the public request support')
            support[:,128:] = expand_groups(groups.to(scales.device),target_size).bool()
        else:
            raise ValueError('Unknown stream support')
        # Header-known zeros carry no uncertain source content. Both endpoints
        # derive this same support from BASE/DETAIL and the transmitted mask.
        return torch.where(support,scales,scales.new_full((),1e-9)),torch.where(support,means,means.new_zeros(()))


class PhaseProjection(nn.Module):
    """A low-rank channel map; all sixteen H/4 spatial phases remain explicit."""
    def __init__(self, coordinates, bias=True):
        super().__init__()
        self.projection = nn.Conv2d(SOURCE_CHANNELS, coordinates, 1, bias=bias)
        self.residual = nn.Sequential(nn.Conv2d(SOURCE_CHANNELS, 64, 1, bias=bias), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=bias), nn.GELU(),
            nn.Conv2d(64, coordinates, 1, bias=False))
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, source):
        value = self.projection(source) + self.residual(source)
        return F.pixel_unshuffle(value, 4)


class PhaseBridge(nn.Module):
    def __init__(self, coordinates, bias=True):
        super().__init__()
        self.projection = nn.Conv2d(coordinates, SOURCE_CHANNELS, 1, bias=bias)
        self.residual = nn.Sequential(nn.Conv2d(SOURCE_CHANNELS, 64, 1, bias=bias), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=bias), nn.GELU(),
            nn.Conv2d(64, SOURCE_CHANNELS, 1, bias=False))
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, latent):
        phase = F.pixel_shuffle(latent, 4)
        value = self.projection(phase)
        return value + self.residual(value)


class SenderAnalysis(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.prefix = copy.deepcopy(reference.model[:SPLIT])
        self.base = PhaseProjection(8)
        self.detail = PhaseProjection(4, bias=False)

    def forward(self, image):
        source = self.prefix(image)
        if source.shape[1] != SOURCE_CHANNELS or source.shape[-2] % 4 or source.shape[-1] % 4:
            raise ValueError('Expected stride-four source features on a sixteen-pixel image lattice')
        return source, self.base(source)


class PretrainedReceiver(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.tail = nn.ModuleList(copy.deepcopy(list(reference.model[SPLIT:-1])))
        self.head = copy.deepcopy(reference.model[-1])
        if list(self.head.f) != [16, 19, 22]:
            raise ValueError('This split is bound to the audited reference detector graph')

    def features(self, source):
        saved = {SPLIT - 1: source}
        current = source
        for index, layer in enumerate(self.tail, start=SPLIT):
            if layer.f == -1:
                value = current
            elif isinstance(layer.f, int):
                value = saved[layer.f]
            else:
                value = [current if key == -1 else saved[key] for key in layer.f]
            current = layer(value)
            saved[index] = current
        return [saved[key] for key in self.head.f]

    def forward(self, source):
        return self.head(self.features(source))


class SplitFeatureSystem(nn.Module):
    def __init__(self, reference, entropy):
        super().__init__()
        self.analysis = SenderAnalysis(reference)
        self.base_bridge = PhaseBridge(8)
        self.detail_bridge = PhaseBridge(4, bias=False)
        self.receiver = PretrainedReceiver(reference)
        self.selector = ReceiverSelector()
        self.entropy_model = entropy
        self.detail_recovery_scheme = SCHEME
        self.register_buffer('coordinate_calibrated', torch.tensor(False))
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        # Batch size one: train weights while preserving pretrained BN statistics.
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        self.receiver.head.eval()
        return self

    def base_stream(self, base):
        return torch.cat((base[:, :128], torch.zeros_like(base[:, :64])), 1)

    def detail_stream(self, detail, groups):
        mask = expand_groups(groups, detail.shape[-2:])
        return torch.cat((detail.new_zeros(detail.shape[0], 128, *detail.shape[-2:]),
                          detail[:, -64:] * mask), 1)

    def quantize(self, latent, q, kind=None, groups=None):
        from compress_connect.research.spatial_task_codec_20261025 import SpatialTaskSystem
        entropy = self.entropy_model
        previous = getattr(entropy,'coding_kind',None),getattr(entropy,'coding_groups',None)
        entropy.coding_kind,entropy.coding_groups = kind,groups
        try:
            return SpatialTaskSystem.quantize(self, latent, q)
        finally:
            entropy.coding_kind,entropy.coding_groups = previous

    def conditional_detail(self, source, decoded_base):
        # The source is a light, original-image observation; the condition is
        # the reconstruction of precisely the acknowledged base lattice.
        residual = source - self.base_bridge(decoded_base[:, :128])
        return self.analysis.detail(residual)

    def predict(self, base, detail=None):
        value = self.base_bridge(base[:, :128])
        if detail is not None:
            value = value + self.detail_bridge(detail[:, -64:])
        return self.receiver(value)


def make_system(reference, parent_checkpoint=None, checkpoint=None, device='cpu', seed=42):
    torch.manual_seed(seed)
    previous = make_previous(reference, checkpoint=parent_checkpoint, device='cpu')
    entropy = copy.deepcopy(previous.entropy_model)
    del previous
    entropy.__class__ = SplitUnitEntropy
    entropy.register_parameter('base_log_unit', nn.Parameter(torch.zeros(128)))
    entropy.detail_log_unit.requires_grad_(True)
    entropy.detail_prior_scale.fill_(1.)
    entropy.detail_prior_bias.zero_()
    system = SplitFeatureSystem(reference, entropy)
    # Copies of the frozen reference retain requires_grad=False unless opened
    # explicitly; the reference itself remains untouched.
    system.requires_grad_(True)
    if checkpoint:
        package = torch.load(Path(checkpoint), map_location='cpu', weights_only=False)
        if package.get('scheme') != SCHEME:
            raise ValueError('Split-feature checkpoint scheme mismatch')
        system.load_state_dict(package['system_state'], strict=True)
    return system.to(device)


@torch.no_grad()
def calibrate_coordinates(system, images):
    """Initialize channel maps from training sources, never the sealed test set.

    PCA is initialization only. The actual task and residual gradients jointly
    optimize these maps later; no claim of novelty is attached to PCA.
    """
    features = [system.analysis.prefix(image).float() for image in images]
    samples = torch.cat([x.movedim(1, -1).reshape(-1, SOURCE_CHANNELS) for x in features])
    mean = samples.mean(0)
    centered = samples - mean
    covariance = centered.T @ centered / max(1, len(samples) - 1)
    _, vectors = torch.linalg.eigh(covariance.double())
    base_basis = vectors[:, -8:].flip(1).float()
    system.analysis.base.projection.weight.copy_(base_basis.T[:, :, None, None])
    system.analysis.base.projection.bias.copy_(-base_basis.T @ mean)
    system.base_bridge.projection.weight.copy_(base_basis[:, :, None, None])
    system.base_bridge.projection.bias.copy_(mean)
    base_coordinates = centered @ base_basis
    base_units = (base_coordinates.std(0) / 4).clamp(1e-4, 1.)
    system.entropy_model.base_log_unit.copy_(base_units.repeat_interleave(16).log())
    residuals = []
    for source in features:
        base, _ = system.quantize(system.base_stream(system.analysis.base(source)), 4.5)
        residuals.append(source - system.base_bridge(base[:, :128]))
    samples = torch.cat([x.movedim(1, -1).reshape(-1, SOURCE_CHANNELS) for x in residuals])
    # No centering/bias in refinement: zero residual must remain zero evidence.
    _, vectors = torch.linalg.eigh((samples.T @ samples / len(samples)).double())
    detail_basis = vectors[:, -4:].flip(1).float()
    system.analysis.detail.projection.weight.copy_(detail_basis.T[:, :, None, None])
    system.detail_bridge.projection.weight.copy_(detail_basis[:, :, None, None])
    units = ((samples @ detail_basis).square().mean(0).sqrt() / 4).clamp(1e-4, 1.)
    system.entropy_model.detail_log_unit.copy_(units.repeat_interleave(16).log())
    system.coordinate_calibrated.fill_(True)
    return dict(training_views=len(images), source_samples=len(centered),
                base_units=base_units.tolist(), detail_units=units.tolist())


def residual_feature_loss(prediction, target, teacher, batch, mask=None):
    """Equal-instance foreground error plus a small background term."""
    scale = teacher.detach().float().square().mean(1, keepdim=True).sqrt().clamp_min(.1)
    error = F.smooth_l1_loss(prediction.float() / scale, target.detach().float() / scale,
                            beta=.5, reduction='none').mean(1)
    weights = torch.ones_like(error) if mask is None else mask[:, 0].float()
    height, width = error.shape[-2:]
    foreground = torch.zeros_like(error, dtype=torch.bool)
    instances = []
    for index, box in zip(batch['batch_idx'].long(), batch['bboxes'].detach()):
        cx, cy, bw, bh = map(float, box)
        x0, y0 = max(0, math.floor((cx-bw/2)*width)), max(0, math.floor((cy-bh/2)*height))
        x1, y1 = min(width, math.ceil((cx+bw/2)*width)), min(height, math.ceil((cy+bh/2)*height))
        if x1 <= x0 or y1 <= y0:
            continue
        selected = weights[index, y0:y1, x0:x1]
        foreground[index, y0:y1, x0:x1] = True
        if selected.sum() > 0:
            instances.append((error[index, y0:y1, x0:x1]*selected).sum()/selected.sum())
    fg = torch.stack(instances).mean() if instances else error.sum()*0
    background = weights * (~foreground)
    bg = (error*background).sum()/background.sum().clamp_min(1)
    return fg + .1*bg


def task_objective(system, reference, batch, q, probe, rate_weight):
    from compress_connect.research.task_feature_wire_20261025 import HEADER
    source, base_candidate = system.analysis(batch['img'])
    base, base_bits = system.quantize(system.base_stream(base_candidate), q,kind='base')
    base_source = system.base_bridge(base[:, :128])
    base_features = system.receiver.features(base_source)
    base_output = system.receiver.head(base_features)
    base_loss = reference.loss(batch, preds=base_output)[0].sum()
    with torch.no_grad():
        teacher_source = reference.model[:SPLIT](batch['img'])
    base_feature_loss = residual_feature_loss(base_source, teacher_source, teacher_source, batch)
    gain, cost = system.selector(base_features[0], q)
    groups = balanced_groups(probe, gain.shape[1], max(1, math.ceil(gain.shape[1]/4)), source.device)
    detail_candidate = system.analysis.detail(source.detach()-base_source.detach())
    detail, detail_bits = system.quantize(system.detail_stream(detail_candidate, groups), q,kind='detail',groups=groups)
    delta = system.detail_bridge(detail[:, -64:])
    full_output = system.receiver(base_source.detach()+delta)
    full_loss = reference.loss(batch, preds=full_output)[0].sum()
    mask = expand_groups(groups, detail.shape[-2:]).repeat_interleave(4, -2).repeat_interleave(4, -1)
    target_residual = teacher_source-base_source.detach()
    residual_loss = residual_feature_loss(delta, target_residual, teacher_source, batch, mask)
    pixels = batch['img'].shape[0]*batch['img'].shape[-2]*batch['img'].shape[-1]
    framing = 8*(3*HEADER.size+2*math.ceil(groups.shape[1]/8))
    rate = (base_bits+detail_bits+framing)/pixels
    # Avoid rewarding refinements that damage the current base prediction.
    nondegradation = (full_loss-base_loss.detach()).relu()
    objective = base_loss+full_loss+base_feature_loss+residual_loss+nondegradation+rate_weight*rate
    group = int(probe) % gain.shape[1]
    with torch.no_grad():
        one = torch.zeros_like(groups); one[:, group] = 1
        candidate, bits = system.quantize(system.detail_stream(detail_candidate.detach(), one), q,kind='detail',groups=one)
        before = reference.loss(batch, preds=system.receiver(base_source.detach()))[0].sum()
        after = reference.loss(batch, preds=system.receiver(base_source.detach()+system.detail_bridge(candidate[:, -64:])))[0].sum()
        observed_gain = before-after
        observed_cost = (bits+8*(2*HEADER.size+2*math.ceil(groups.shape[1]/8)))/pixels
    gain_loss = F.smooth_l1_loss(gain[0,group], observed_gain.clamp(-8,8), beta=.05)
    cost_loss = F.smooth_l1_loss(cost[0,group], observed_cost.clamp(0,2), beta=.005)
    objective = objective+.1*gain_loss+.05*cost_loss
    parts = dict(base_detection=base_loss, full_detection=full_loss,
                 base_feature=base_feature_loss, residual_feature=residual_loss,
                 nondegradation=nondegradation, rate=rate, base_rate=base_bits/pixels,
                 detail_rate=detail_bits/pixels, observed_task_gain=observed_gain,
                 observed_marginal_bpp=observed_cost, detail_rms=delta.square().mean().sqrt())
    return objective, parts, dict(base=base.detach(), detail=detail.detach(),
                                 detail_candidate=detail_candidate.detach(), groups=groups.detach())
