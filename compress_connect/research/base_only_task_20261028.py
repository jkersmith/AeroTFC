"""Base-only task/rate objective on inherited CTF5 coordinates.

Independent preparation version: no replies, new parameters, or wire changes.
The caller chooses rate weight; the CPU contract does not select a formal one.
"""
from __future__ import annotations

import math
import torch

from compress_connect.research.budgeted_instance_codec_20261027 import (
    make_system as inherited_system,
)
from compress_connect.research.instance_repair_codec_20261026 import branch_losses

REVISION = 'base-only-task-rate-preparation-20261028-v1'
INACTIVE_MODULES = ('analysis.detail', 'detail_bridge', 'selector',
                    'instance_increment', 'entropy_model.shared_prior')


def configure_base_only(system):
    """Preserve every state key/value; disable parameters used only for replies."""
    system.requires_grad_(True)
    for name in INACTIVE_MODULES:
        system.get_submodule(name).requires_grad_(False)
    # This unit belongs exclusively to the separate 64-channel detail stream.
    system.entropy_model.detail_log_unit.requires_grad_(False)
    system.base_only_revision = REVISION
    return system


def make_system(reference, checkpoint, device='cpu'):
    if checkpoint is None:
        raise ValueError('An explicit preserved ancestor checkpoint is required')
    return configure_base_only(inherited_system(reference, checkpoint=checkpoint, device=device))


def objective(system, reference, batch, q, rate_weight):
    """Base GT detection/calibration/hard negatives plus complete base bits.

    Quantization and hard canonical-CPU CDF forward are inherited unchanged.
    No standard/reference detector forward on source pixels is performed here.
    Ground truth is only an argument to task loss, never an endpoint condition.
    """
    q, rate_weight = float(q), float(rate_weight)
    if not math.isfinite(q) or q <= 0 or not math.isfinite(rate_weight) or rate_weight < 0:
        raise ValueError('Invalid q or rate weight')
    _, unquantized = system.analysis(batch['img'])
    base, payload_bits = system.quantize(system.base_stream(unquantized), q, kind='base')
    features, _ = system.task_features(base)
    # Readout and task losses use FP32 even inside an outer mixed-precision scope.
    with torch.autocast(device_type=base.device.type, enabled=False):
        features = [value.float() for value in features]
        detection, background, calibration, _ = branch_losses(system, reference, batch, features)
        task = detection+.25*background+.25*calibration
        pixels = batch['img'].shape[0]*batch['img'].shape[-2]*batch['img'].shape[-1]
        # payload_bits already includes the coder stream wrappers; exactly one
        # outer CTF5 base header is additionally charged, with no request/reply.
        complete_rate = (payload_bits+8*76)/pixels
        loss = task+rate_weight*complete_rate
    return loss, dict(base_detection=detection, hard_background=background,
                      quality_calibration=calibration, task=task,
                      base_payload_rate=payload_bits/pixels,
                      base_complete_rate=complete_rate), dict(base=base, unquantized=unquantized)


def gradient_norms(system):
    modules = dict(prefix=system.analysis.prefix, base_analysis=system.analysis.base,
                   base_bridge=system.base_bridge, receiver_tail=system.receiver.tail,
                   receiver_head=system.receiver.head, quality=system.receiver.qualities,
                   entropy=system.entropy_model,
                   entropy_hyper_encoder=system.entropy_model.hyper_encoder,
                   entropy_hyper_decoder=system.entropy_model.hyper_decoder,
                   entropy_bottleneck=system.entropy_model.entropy_bottleneck)
    result = {}
    for name, module in modules.items():
        values = [p.grad.detach().float() for p in module.parameters() if p.grad is not None]
        if any(not torch.isfinite(value).all() for value in values):
            raise FloatingPointError('Nonfinite gradient: '+name)
        result[name] = sum(float(value.square().sum()) for value in values)**.5
    return result
