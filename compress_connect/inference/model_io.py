"""Checkpoint loading for compression inference."""

from __future__ import annotations

from typing import Any

import torch

from ..models import CompressionModel
from ..models.saliency_net import SaliencyNet


def load_model(ckpt_path: str, config: dict[str, Any], device: str = "cuda") -> CompressionModel:
    model_cfg = config.get("model", {})
    q_cfg = config.get("quantization", {}).get("nonuniform", {})
    ckpt = torch.load(ckpt_path, map_location=device)
    ckpt_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    ckpt_model_cfg = ckpt_cfg.get("model", {}) if isinstance(ckpt_cfg, dict) else {}
    state = ckpt.get("model_state_dict", ckpt)

    def model_value(key: str, default: Any) -> Any:
        return ckpt_model_cfg.get(key, model_cfg.get(key, default))
    # Bottleneck type: old checkpoints embed "transformer" in their config;
    # new default is "none".  Honour the checkpoint's bottleneck_type if set,
    # otherwise use config (default "none").
    ckpt_bt = ckpt_model_cfg.get("bottleneck_type", None)
    cfg_bt = model_cfg.get("bottleneck_type", "none")
    if ckpt_bt is not None and ckpt_bt != cfg_bt:
        print(
            f"Note: checkpoint was trained with bottleneck_type={ckpt_bt!r}; "
            f"config has {cfg_bt!r}. Using checkpoint value: {ckpt_bt!r}"
        )
    effective_bt = ckpt_bt if ckpt_bt is not None else cfg_bt
    ckpt_stride = int(ckpt_model_cfg.get("latent_stride", 8))
    cfg_stride = int(model_cfg.get("latent_stride", 8))
    effective_stride = ckpt_stride if "latent_stride" in ckpt_model_cfg else cfg_stride
    if ckpt_stride != cfg_stride and "latent_stride" in ckpt_model_cfg:
        print(
            f"Note: checkpoint uses latent_stride={ckpt_stride}; "
            f"config has {cfg_stride}. Using checkpoint value."
        )
    cfg_output_activation = model_cfg.get("output_activation", "identity")
    effective_output_activation = ckpt_model_cfg.get(
        "output_activation", cfg_output_activation
    )
    if "saliency_head_type" in ckpt_model_cfg:
        effective_saliency_head = str(ckpt_model_cfg["saliency_head_type"])
    elif isinstance(state, dict) and any(
        key.startswith("saliency_net.presence_") for key in state
    ):
        effective_saliency_head = "dual"
    elif ckpt_model_cfg:
        effective_saliency_head = "single"
        if model_cfg.get("saliency_head_type", "single") != "single":
            print(
                "Note: checkpoint predates dual-head saliency; using its "
                "single-head architecture."
            )
    else:
        effective_saliency_head = str(
            model_cfg.get("saliency_head_type", "single")
        )
    if (
        "output_activation" not in ckpt_model_cfg
        and cfg_output_activation != "identity"
    ):
        print(
            "Warning: checkpoint predates explicit output parameterization; "
            f"applying config value {cfg_output_activation!r}. Do not use this "
            "combination for final model comparison."
        )
    if (
        "output_activation" in ckpt_model_cfg
        and effective_output_activation != cfg_output_activation
    ):
        print(
            "Note: checkpoint uses output_activation="
            f"{effective_output_activation!r}; config has "
            f"{cfg_output_activation!r}. Using checkpoint value."
        )

    for key in (
        "M_latent", "N_hyper", "growth_rate", "dense_layers",
        "color_space", "architecture_version", "detail_channels",
        "chroma_channels", "chroma_detail_channels",
        "color_saliency_gain", "color_saliency_kernel",
        "saliency_head_type", "saliency_presence_threshold",
        "saliency_norm_type",
        "soft_quantizer", "gdn_parameterization", "hyperprior_predict_mean",
        "checkerboard_context_enabled",
        "base_channels", "task_channels_h8", "semantic_classes",
        "semantic_N_hyper", "semantic_hidden_channels",
        "semantic_feature_channels", "semantic_pyramid_channels",
        "semantic_code_channels",
        "semantic_group_entropy",
        "semantic_conditioning_detach",
        "semantic_conditioning_gradient_scale",
        "semantic_progressive_fusion",
        "semantic_fusion_gate_floor",
        "semantic_rgb_residual_scale",
        "task_bottleneck_channels",
        "task_guidance_floor",
        "task_modulation_limit",
        "task_decoder_refinement_limit",
        "allocation_context_cells", "allocation_context_weight",
        "task_enhancement_enabled", "task_enhancement_freeze_base",
    ):
        if key in ckpt_model_cfg and key in model_cfg and ckpt_model_cfg[key] != model_cfg[key]:
            print(
                f"Warning: config model.{key}={model_cfg[key]!r} differs from "
                f"checkpoint model.{key}={ckpt_model_cfg[key]!r}"
            )
    if "color_space" not in ckpt_model_cfg and model_cfg.get("color_space", "rgb") != "rgb":
        print("Warning: checkpoint has no color_space; it was likely trained in rgb space.")

    model = CompressionModel(
        M_latent=model_value("M_latent", 192),
        N_hyper=model_value("N_hyper", 64),
        growth_rate=model_value("growth_rate", 16),
        dense_layers=model_value("dense_layers", 4),
        color_space=model_value("color_space", "rgb"),
        bottleneck_type=effective_bt,
        hot_threshold=q_cfg.get("hot_threshold", 0.5),
        hot_ratio=q_cfg.get("hot_ratio", None),
        hot_quant_step=q_cfg.get("hot_quant_step", 1.0),
        cold_bits=q_cfg.get("cold_bits", 4),
        cold_quant_step=q_cfg.get("cold_quant_step", 1.0),
        latent_stride=effective_stride,
        output_activation=effective_output_activation,
        architecture_version=model_value("architecture_version", "v2"),
        detail_channels=model_value("detail_channels", 16),
        chroma_channels=model_value("chroma_channels", 8),
        chroma_detail_channels=model_value("chroma_detail_channels", 2),
        color_saliency_gain=model_value("color_saliency_gain", 0.75),
        color_saliency_kernel=model_value("color_saliency_kernel", 5),
        saliency_head_type=effective_saliency_head,
        saliency_presence_threshold=model_value(
            "saliency_presence_threshold", 0.5
        ),
        saliency_norm_type=model_value("saliency_norm_type", None),
        chroma_bits=q_cfg.get("chroma_bits", 4),
        chroma_quant_step=q_cfg.get("chroma_quant_step", 8.0),
        latent_gain_min=model_value("latent_gain_min", 0.5),
        latent_gain_max=model_value("latent_gain_max", 4.0),
        base_symbol_mode=q_cfg.get("base_symbol_mode", "bounded"),
        soft_quantizer=model_value("soft_quantizer", None),
        gdn_parameterization=model_value(
            "gdn_parameterization", "softplus"
        ),
        hyperprior_predict_mean=model_value(
            "hyperprior_predict_mean", False
        ),
        checkerboard_context_enabled=model_value(
            "checkerboard_context_enabled", True
        ),
        base_channels=model_value("base_channels", 128),
        task_channels_h8=model_value("task_channels_h8", 16),
        semantic_classes=model_value("semantic_classes", 4),
        semantic_N_hyper=model_value("semantic_N_hyper", 32),
        semantic_hidden_channels=model_value("semantic_hidden_channels", 32),
        semantic_feature_channels=model_value("semantic_feature_channels", 24),
        semantic_pyramid_channels=tuple(
            model_value("semantic_pyramid_channels", (12, 8, 4))
        ),
        semantic_code_channels=tuple(
            model_value("semantic_code_channels", (6, 4, 16))
        ),
        semantic_group_entropy=model_value(
            "semantic_group_entropy", None
        ),
        semantic_conditioning_detach=model_value(
            "semantic_conditioning_detach", False
        ),
        semantic_conditioning_gradient_scale=model_value(
            "semantic_conditioning_gradient_scale", 1.0
        ),
        semantic_progressive_fusion=model_value(
            "semantic_progressive_fusion", False
        ),
        semantic_fusion_gate_floor=model_value(
            "semantic_fusion_gate_floor", 0.05
        ),
        semantic_rgb_residual_scale=model_value(
            "semantic_rgb_residual_scale", 0.10
        ),
        task_bottleneck_channels=model_value(
            "task_bottleneck_channels", 32
        ),
        task_guidance_floor=model_value("task_guidance_floor", 0.05),
        task_modulation_limit=model_value("task_modulation_limit", 0.35),
        task_decoder_refinement_limit=model_value(
            "task_decoder_refinement_limit", 0.20
        ),
        allocation_context_cells=model_value(
            "allocation_context_cells", 1
        ),
        allocation_context_weight=model_value(
            "allocation_context_weight", 0.25
        ),
        task_enhancement_enabled=model_value(
            "task_enhancement_enabled", True
        ),
        task_enhancement_freeze_base=model_value(
            "task_enhancement_freeze_base", False
        ),
    ).to(device)

    current = model.state_dict()
    matched = {
        k: v for k, v in state.items()
        if k in current and current[k].shape == v.shape
    }
    if (
        model.architecture_version in {
            "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"
        }
        and len(matched) != len(current)
    ):
        missing = sorted(set(current) - set(matched))
        raise ValueError(
            "versioned neural checkpoint is incomplete or structurally "
            "incompatible; "
            f"missing {len(missing)} tensors (first: {missing[:5]})."
        )
    model.load_state_dict(matched, strict=False)
    model.eval()
    print(f"Loaded checkpoint tensors: {len(matched)}/{len(current)}")
    return model

def load_saliency_model(ckpt_path: str, device: str = "cuda") -> SaliencyNet:
    """Load only the deployable saliency student, not the compression model."""
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state = checkpoint.get(
        "state_dict", checkpoint.get("model_state_dict", checkpoint)
    ) if isinstance(checkpoint, dict) else checkpoint
    prefix = "saliency_net."
    selected = {
        key[len(prefix):]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if selected:
        state = selected
    base_channels = (
        int(checkpoint.get("base_channels", 32))
        if isinstance(checkpoint, dict) else 32
    )
    norm_type = (
        str(checkpoint.get("norm_type", "batch"))
        if isinstance(checkpoint, dict) else "batch"
    )
    head_type = (
        str(checkpoint.get(
            "head_type",
            checkpoint.get("distillation", {}).get("head_type", "single"),
        ))
        if isinstance(checkpoint, dict) else "single"
    )
    model = SaliencyNet(
        base_channels=base_channels,
        norm_type=norm_type,
        head_type=head_type,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise ValueError(f"saliency checkpoint is missing tensors: {missing[:5]}")
    if unexpected:
        print(f"Warning: ignored {len(unexpected)} unexpected saliency tensors")
    model = model.to(device).eval()
    print(
        "Loaded standalone saliency student: "
        f"{sum(parameter.numel() for parameter in model.parameters()):,} "
        f"parameters, head={head_type}"
    )
    return model
