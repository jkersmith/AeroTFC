"""INT8 Quantization-Aware Training (QAT) and Post-Training Quantization.

Strategy:
- INT8: Conv2d layers in encoder, decoder
- FP32: SaliencyNet, entropy model (numerically sensitive), any bottleneck

QAT Pipeline:
    1. Fuse Conv+BN+ReLU modules
    2. Insert fake quantization nodes
    3. Fine-tune (50K iterations at low LR)
    4. Convert to INT8 reference model

Expected: <0.15 dB PSNR drop with QAT, ~4x model size reduction.
"""

import copy

import torch
import torch.nn as nn
import torch.ao.quantization as quant
from torch.ao.quantization import QConfig, FakeQuantize
from torch.ao.quantization.observer import (
    MovingAverageMinMaxObserver,
    PerChannelMinMaxObserver,
)


def fuse_model_modules(model: nn.Module) -> nn.Module:
    """Fuse Conv2d + BatchNorm + ReLU sequences for quantization.

    Fusing merges these operations into a single layer, reducing
    quantization error at boundaries between operations.

    Args:
        model: PyTorch model
    Returns:
        model with fused modules
    """
    # Collect fusion patterns
    fusion_pairs = []
    _find_fusion_pairs(model, '', fusion_pairs)

    for parent_path, names in fusion_pairs:
        if len(names) >= 2:
            try:
                quant.fuse_modules(model, names, inplace=True)
            except Exception as e:
                pass  # Skip modules that can't be fused

    return model


def _find_fusion_pairs(module, prefix, pairs):
    """Recursively find Conv+BN+ReLU sequences for fusion."""
    children = list(module.named_children())
    for i in range(len(children)):
        name_i, child_i = children[i]
        if isinstance(child_i, nn.Conv2d):
            # Look for Conv -> BN -> ReLU pattern
            fusion = [f"{prefix}{name_i}"]
            if i + 1 < len(children):
                name_j, child_j = children[i + 1]
                if isinstance(child_j, nn.BatchNorm2d):
                    fusion.append(f"{prefix}{name_j}")
                    if i + 2 < len(children):
                        name_k, child_k = children[i + 2]
                        if isinstance(child_k, nn.ReLU):
                            fusion.append(f"{prefix}{name_k}")
            if len(fusion) >= 2:
                pairs.append((prefix.rstrip('.'), fusion))
        else:
            _find_fusion_pairs(child_i, f"{prefix}{name_i}.", pairs)


def get_default_qconfig() -> QConfig:
    """Get default quantization config for INT8 QAT.

    Weight observer: PerChannelMinMax (qint8, per_channel_symmetric)
    Activation observer: MovingAverageMinMax (quint8, reduce_range=True)
    """
    return QConfig(
        activation=FakeQuantize.with_args(
            observer=MovingAverageMinMaxObserver,
            quant_min=0,
            quant_max=127,
            dtype=torch.quint8,
            reduce_range=True,
        ),
        weight=FakeQuantize.with_args(
            observer=PerChannelMinMaxObserver,
            quant_min=-128,
            quant_max=127,
            dtype=torch.qint8,
        ),
    )


def prepare_for_qat(model: nn.Module, qconfig: QConfig = None) -> nn.Module:
    """Prepare model for Quantization-Aware Training.

    Inserts fake quantization nodes that simulate INT8 behavior
    during FP32 training.

    Args:
        model: trained FP32 model
        qconfig: quantization configuration (default: INT8)
    Returns:
        model with fake quantization nodes inserted
    """
    if qconfig is None:
        qconfig = get_default_qconfig()

    # Clone model to avoid modifying original
    model_qat = copy.deepcopy(model)

    # Fuse modules first
    model_qat = fuse_model_modules(model_qat)

    # Set QConfig
    model_qat.qconfig = qconfig

    # Modules to keep in FP32 (numerically sensitive)
    fp32_modules = {
        'saliency_net',       # Very small, quantization hurts saliency quality
        'entropy_model',      # Entropy bottleneck has custom CDF ops
    }

    for name, module in model_qat.named_modules():
        # Skip FP32-preserved modules
        if any(fp_name in name for fp_name in fp32_modules):
            continue
        # Only quantize Conv2d and Linear
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            module.qconfig = qconfig

    # Prepare for QAT
    torch.ao.quantization.prepare_qat(model_qat, inplace=True)

    return model_qat


def convert_to_int8(model_qat: nn.Module) -> nn.Module:
    """Convert QAT-prepared model to INT8 reference model.

    Args:
        model_qat: QAT-prepared model (after fine-tuning)
    Returns:
        INT8 reference model
    """
    model_int8 = copy.deepcopy(model_qat)
    torch.ao.quantization.convert(model_int8, inplace=True)
    return model_int8


def apply_ptq(model: nn.Module,
              calibration_data: torch.Tensor = None) -> nn.Module:
    """Post-Training Quantization (PTQ) without fine-tuning.

    Quick but less accurate than QAT. Good for initial testing.

    Args:
        model: trained FP32 model
        calibration_data: representative input for calibration
    Returns:
        INT8 model (PTQ)
    """
    model_ptq = copy.deepcopy(model)
    model_ptq.eval()

    # Fuse and prepare
    model_ptq = fuse_model_modules(model_ptq)

    qconfig = get_default_qconfig()
    model_ptq.qconfig = qconfig

    for name, module in model_ptq.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            module.qconfig = qconfig

    torch.ao.quantization.prepare(model_ptq, inplace=True)

    # Calibrate with representative data
    if calibration_data is not None:
        with torch.no_grad():
            model_ptq(calibration_data)

    torch.ao.quantization.convert(model_ptq, inplace=True)

    return model_ptq


def estimate_model_size(model: nn.Module) -> dict:
    """Estimate model size in bytes for FP32 vs INT8.

    Args:
        model: PyTorch model
    Returns:
        dict with fp32_size_mb, int8_size_mb, savings_percent
    """
    fp32_params = 0
    quantizable_params = 0

    for name, param in model.named_parameters():
        numel = param.numel()
        fp32_params += numel
        # Only Conv2d and Linear weights are quantized
        parent_name = '.'.join(name.split('.')[:-1])
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                quantizable_params += numel
                break

    fp32_size = fp32_params * 4  # 4 bytes per FP32 param
    int8_params = (fp32_params - quantizable_params) + quantizable_params // 4
    int8_size = int8_params + quantizable_params  # INT8 weights + FP32 biases

    return {
        'fp32_size_mb': round(fp32_size / (1024 ** 2), 2),
        'int8_size_estimated_mb': round(int8_size / (1024 ** 2), 2),
        'params_total': fp32_params,
        'params_quantizable': quantizable_params,
    }
