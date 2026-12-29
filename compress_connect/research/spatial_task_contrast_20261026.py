"""Remove the verified spatial-DC escape without resetting learned weights."""
import torch
from torch.nn import functional as F
from pathlib import Path
from compress_connect.research.spatial_task_codec_20261025 import (
    SpatialAnalysis, make_system as make_parent_system, local_detail_coordinates,
    task_objective as parent_objective)

SCHEME = 'spatial-task-features-contrast-v2'


def spatial_contrast(raw):
    """Eight-neighbor differences; a constant field cancels exactly."""
    with torch.autocast(device_type=raw.device.type, enabled=False):
        raw = raw.float()
        h, w = raw.shape[-2:]
        padded = F.pad(raw, (1, 1, 1, 1), mode='replicate')
        result = torch.zeros_like(raw)
        for dy in range(3):
            for dx in range(3):
                if (dy, dx) != (1, 1):
                    result = result + (raw - padded[..., dy:dy + h, dx:dx + w])
        return result / 8


class ContrastAnalysis(SpatialAnalysis):
    def forward(self, image):
        x = image
        for i, layer in enumerate(self.shared):
            x = layer(x)
            if i % 2: x = self.blocks[i // 2](x)
            if i == 3: source = x.detach()
        base = self.base_head(x)
        detail = F.gelu(self.detail_reduce(source))
        if detail.shape[-2] % 4 or detail.shape[-1] % 4:
            detail = F.pad(detail, (0, (-detail.shape[-1]) % 4, 0, (-detail.shape[-2]) % 4), mode='replicate')
        phase = self.detail_project(F.pixel_unshuffle(detail, 4))
        raw = phase + self.detail_local(phase)
        detail = local_detail_coordinates(spatial_contrast(raw), self.units)
        return torch.cat((base, detail), 1)


def make_system(reference, initial=None, checkpoint=None, device='cpu', seed=42):
    system = make_parent_system(reference, initial=initial, device='cpu', seed=seed)
    system.encoder.__class__ = ContrastAnalysis
    system.detail_recovery_scheme = SCHEME
    if checkpoint:
        state = torch.load(Path(checkpoint), map_location='cpu', weights_only=False)
        if state.get('scheme') != SCHEME: raise ValueError('Contrast checkpoint scheme mismatch')
        system.load_state_dict(state['system_state'], strict=True)
    return system.to(device)


def task_objective(system, reference, batch, q, probe, rate_weight):
    loss, parts, cache = parent_objective(system, reference, batch, q, probe, rate_weight)
    with torch.no_grad():
        units = system.entropy_model.effective_quant_steps()[:, 128:] * float(q)
        symbols = torch.round(cache['candidate_y'][:, 128:].float() / units)
        flat = symbols.flatten(2)
        median = flat.median(-1, keepdim=True).values
        # A nonzero but spatially constant vector must not pass the health check.
        variation = (flat != median).any(1).float().mean()
        channels = (flat.amax(-1) != flat.amin(-1)).float().sum(1).mean()
    parts.update(quantized_detail_variation_fraction=variation,
                 quantized_detail_varying_channels=channels,
                 training_instances=loss.new_tensor(float(len(batch['bboxes']))))
    return loss, parts, cache
