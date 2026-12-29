"""SDRF-Net: task-driven lightweight image compression model.

Pipeline:
    RGB image
      -> optional RGB/YCbCr conversion
      -> SaliencyNet / external task prior
      -> dynamic receptive-field dual-branch encoder
      -> (optional) Transformer / Mamba / SE bottleneck
      -> scale-hyperprior entropy model
      -> adaptive decoder

The inference-facing `encode_latent` and `decode_latent` methods are used by
the CLI to tile only neural-network execution while entropy coding is applied
after the full latent has been assembled.

Default configuration uses NO bottleneck (bottleneck_type="none") — the
dual-branch encoder's dilated convolutions and DenseBlock already provide
multi-scale receptive fields.  This removes 1.75M params (45% of total) with
only ~0.5 dB PSNR trade-off.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_decoder import AdaptiveDecoder
from .adaptive_encoder import AdaptiveEncoder
from .entropy_model import (
    HyperpriorEntropyModel,
    ScaleGroupedSemanticHyperpriorEntropyModel,
    TaskCheckerboardEntropyModel,
    TaskHyperpriorEntropyModel,
)
from .lightweight_transformer import LightweightTransformer  # kept for old checkpoint compat
from .mamba_bottleneck import MambaBottleneck                # kept for old checkpoint compat
from .saliency_net import SaliencyNet
from .task_scalable_codec import (
    BudgetedTaskScalableDecoder,
    BudgetedTaskScalableEncoder,
    ColorStableTaskScalableDecoder,
    ColorStableTaskScalableEncoder,
    TaskScalableDecoder,
    TaskScalableEncoder,
)
from .task_color_codec import (
    TaskColorScalableDecoder,
    TaskColorScalableEncoder,
    TaskPreservingDecoder,
    TaskPreservingEncoder,
)
from .fast_hyperprior_codec import FastHyperpriorDecoder, FastHyperpriorEncoder
from .task_hyperprior_codec import TaskHyperpriorDecoder, TaskHyperpriorEncoder
from .task_split_hyperprior_codec import (
    TaskSplitHyperpriorDecoder,
    TaskSplitHyperpriorEncoder,
    packed_task_mask,
)
from .task_residual_hyperprior_codec import (
    TaskResidualHyperpriorDecoder,
    TaskResidualHyperpriorEncoder,
)
from .semantic_hyperprior_codec import (
    SemanticHyperpriorDecoder,
    SemanticHyperpriorEncoder,
)
from .semantic_pyramid_hyperprior_codec import (
    PyramidSemanticHyperpriorDecoder,
    PyramidSemanticHyperpriorEncoder,
)
from .semantic_native_pyramid_hyperprior_codec import (
    NativePyramidSemanticHyperpriorDecoder,
)
from .semantic_scale_factorized_hyperprior_codec import (
    ScaleFactorizedSemanticHyperpriorDecoder,
    ScaleFactorizedSemanticHyperpriorEncoder,
)
from .task_aware_hyperprior_codec import (
    TaskAwareHyperpriorDecoder,
    TaskAwareHyperpriorEncoder,
)
from ..compression.nonuniform_quantization import (
    NonUniformQuantizationConfig,
    build_hot_mask,
)
from ..compression.split_semantic_rans import SplitSemanticRansCodec
from ..allocation import contextual_priority_score
from ..utils.color_transform import rgb_to_ycbcr, ycbcr_to_rgb


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention — lightweight bottleneck alternative.

    ~9K params for 192 channels with reduction=8.  Global avg pool -> FC -> ReLU -> FC -> Sigmoid.
    Recovers ~0.1-0.2 dB of the ~0.5 dB lost by removing the transformer, at ~0.5% of the cost.
    """
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class CompressionModel(nn.Module):
    """End-to-end SDRF-Net compression model."""

    def __init__(
        self,
        M_latent: int = 192,
        N_hyper: int = 64,
        growth_rate: int = 16,
        dense_layers: int = 4,
        transformer_dim: int = 192,
        transformer_depth: int = 2,
        transformer_heads: int = 4,
        color_space: str = "rgb",
        bottleneck_type: str = "none",
        hot_threshold: float = 0.5,
        hot_ratio: float | None = None,
        hot_quant_step: float = 1.0,
        cold_bits: int = 4,
        cold_quant_step: float = 1.0,
        latent_stride: int = 8,
        output_activation: str = "identity",
        architecture_version: str = "v2",
        detail_channels: int = 16,
        chroma_channels: int = 8,
        chroma_detail_channels: int = 2,
        color_saliency_gain: float = 0.75,
        color_saliency_kernel: int = 5,
        saliency_head_type: str = "single",
        saliency_presence_threshold: float = 0.5,
        saliency_norm_type: str | None = None,
        chroma_bits: int = 4,
        chroma_quant_step: float = 8.0,
        latent_gain_min: float = 0.5,
        latent_gain_max: float = 4.0,
        base_symbol_mode: str = "bounded",
        soft_quantizer: dict | None = None,
        gdn_parameterization: str = "softplus",
        hyperprior_predict_mean: bool = False,
        checkerboard_context_enabled: bool = True,
        base_channels: int = 128,
        task_channels_h8: int = 16,
        semantic_classes: int = 4,
        semantic_N_hyper: int = 32,
        semantic_hidden_channels: int = 32,
        semantic_feature_channels: int = 24,
        semantic_pyramid_channels: tuple[int, int, int] = (12, 8, 4),
        semantic_code_channels: tuple[int, int, int] = (6, 4, 16),
        semantic_group_entropy: dict | None = None,
        semantic_conditioning_detach: bool = False,
        semantic_conditioning_gradient_scale: float = 1.0,
        semantic_progressive_fusion: bool = False,
        semantic_fusion_gate_floor: float = 0.05,
        semantic_rgb_residual_scale: float = 0.10,
        task_bottleneck_channels: int = 32,
        task_guidance_floor: float = 0.05,
        task_modulation_limit: float = 0.35,
        task_decoder_refinement_limit: float = 0.20,
        allocation_context_cells: int = 1,
        allocation_context_weight: float = 0.25,
        task_enhancement_enabled: bool = True,
        task_enhancement_freeze_base: bool = False,
    ):
        super().__init__()

        self.M_latent = M_latent
        self.N_hyper = N_hyper
        self.color_space = color_space
        self.bottleneck_type = bottleneck_type
        self.latent_stride = int(latent_stride)
        self.output_activation = str(output_activation).lower()
        self.architecture_version = str(architecture_version).lower()
        self.gdn_parameterization = str(gdn_parameterization).lower()
        if self.gdn_parameterization not in {"softplus", "square"}:
            raise ValueError(
                "gdn_parameterization must be 'softplus' or 'square'"
            )
        self.detail_channels = int(detail_channels)
        self.chroma_channels = (
            int(chroma_channels)
            if self.architecture_version in {"v5", "v6", "v7"} else 0
        )
        self.chroma_detail_channels = (
            int(chroma_detail_channels)
            if self.architecture_version in {"v6", "v7"} else 0
        )
        self.color_saliency_gain = float(color_saliency_gain)
        self.color_saliency_kernel = max(3, int(color_saliency_kernel) | 1)
        self.saliency_head_type = str(saliency_head_type).lower()
        self.saliency_norm_type = (
            str(saliency_norm_type).lower()
            if saliency_norm_type
            else (
                "group"
                if self.architecture_version in {
                    "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"
                }
                else "batch"
            )
        )
        self.saliency_presence_threshold = float(saliency_presence_threshold)
        self.allocation_context_cells = max(0, int(allocation_context_cells))
        self.allocation_context_weight = float(allocation_context_weight)
        self.task_enhancement_enabled = bool(task_enhancement_enabled)
        self.semantic_classes = int(semantic_classes)
        self.semantic_N_hyper = int(semantic_N_hyper)
        self.semantic_hidden_channels = int(semantic_hidden_channels)
        self.semantic_feature_channels = int(
            semantic_feature_channels
            if self.architecture_version == "v14" else task_channels_h8
        )
        self.semantic_pyramid_channels = tuple(
            int(value) for value in semantic_pyramid_channels
        )
        self.semantic_code_channels = tuple(
            int(value) for value in semantic_code_channels
        )
        self.semantic_group_entropy = dict(semantic_group_entropy or {})
        self.semantic_conditioning_detach = bool(
            semantic_conditioning_detach
        )
        self.semantic_conditioning_gradient_scale = float(
            semantic_conditioning_gradient_scale
        )
        self.semantic_progressive_fusion = bool(
            semantic_progressive_fusion
        )
        self.semantic_fusion_gate_floor = float(
            semantic_fusion_gate_floor
        )
        self.semantic_rgb_residual_scale = float(
            semantic_rgb_residual_scale
        )
        self.task_bottleneck_channels = int(task_bottleneck_channels)
        self.task_guidance_floor = float(task_guidance_floor)
        self.task_modulation_limit = float(task_modulation_limit)
        self.task_decoder_refinement_limit = float(
            task_decoder_refinement_limit
        )
        if not 0.0 <= self.semantic_conditioning_gradient_scale <= 1.0:
            raise ValueError(
                "semantic_conditioning_gradient_scale must be in [0, 1]"
            )
        if self.semantic_progressive_fusion and self.architecture_version != "v16":
            raise ValueError(
                "semantic_progressive_fusion currently requires V16"
            )
        if len(self.semantic_pyramid_channels) != 3:
            raise ValueError("semantic_pyramid_channels must contain P3/P4/P5")
        if (
            self.semantic_conditioning_detach
            and self.architecture_version not in {"v15", "v16"}
        ):
            raise ValueError(
                "semantic_conditioning_detach currently requires V15 or V16"
            )
        if self.architecture_version in {"v15", "v16"}:
            self.semantic_feature_channels = sum(self.semantic_pyramid_channels)
        if self.semantic_N_hyper <= 0:
            raise ValueError("semantic_N_hyper must be positive")
        if (
            min(self.semantic_hidden_channels, self.semantic_feature_channels) <= 0
            or min(self.semantic_pyramid_channels) <= 0
        ):
            raise ValueError("semantic hidden and feature channels must be positive")
        self.task_enhancement_freeze_base = bool(
            task_enhancement_freeze_base
        )
        self.checkerboard_context_enabled = bool(
            checkerboard_context_enabled
        )
        if not 0.0 <= self.allocation_context_weight <= 1.0:
            raise ValueError("allocation_context_weight must be in [0, 1]")
        if not 0.0 <= self.saliency_presence_threshold <= 1.0:
            raise ValueError("saliency_presence_threshold must be in [0, 1]")
        self.latent_gain_min = float(latent_gain_min)
        self.latent_gain_max = float(latent_gain_max)
        if not 0 < self.latent_gain_min <= self.latent_gain_max:
            raise ValueError("latent gain bounds must satisfy 0 < min <= max")
        if self.output_activation not in {"identity", "sigmoid", "ycbcr-tanh"}:
            raise ValueError(
                "output_activation must be 'identity', 'sigmoid', or 'ycbcr-tanh'"
            )
        self.hot_threshold = hot_threshold
        self.hot_ratio = hot_ratio

        if self.architecture_version not in {
            "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"
        }:
            raise ValueError(
                "architecture_version must be one of 'v2' through 'v16' or 'v21'"
            )
        if (
            self.architecture_version in {
                "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"
            }
            and self.latent_stride != 16
        ):
            raise ValueError("V3-V16 and V21 require latent_stride=16")
        if (
            self.architecture_version in {"v4", "v5", "v6", "v7", "v8"}
            and self.bottleneck_type not in {"none", "se"}
        ):
            raise ValueError(
                "V4-V8 require bottleneck_type='none' or 'se' so sparse detail "
                "support is preserved after analysis"
            )
        if (
            self.architecture_version in {"v5", "v6", "v7"}
            and self.color_space != "ycbcr"
        ):
            raise ValueError("V5-V7 require color_space='ycbcr'")
        if self.output_activation == "ycbcr-tanh" and self.color_space != "ycbcr":
            raise ValueError("ycbcr-tanh output requires color_space='ycbcr'")
        if self.architecture_version == "v8" and self.color_space != "rgb":
            raise ValueError("V8 requires color_space='rgb'")
        if self.architecture_version == "v8" and self.output_activation != "sigmoid":
            raise ValueError("V8 requires output_activation='sigmoid'")
        if self.architecture_version == "v9" and self.color_space != "rgb":
            raise ValueError("V9 requires color_space='rgb'")
        if self.architecture_version == "v9" and self.output_activation != "identity":
            raise ValueError("V9 requires output_activation='identity'")
        if self.architecture_version == "v9" and self.bottleneck_type != "none":
            raise ValueError("V9 requires bottleneck_type='none'")
        if self.architecture_version == "v10" and self.color_space != "rgb":
            raise ValueError("V10 requires color_space='rgb'")
        if self.architecture_version == "v10" and self.output_activation != "identity":
            raise ValueError("V10 requires output_activation='identity'")
        if self.architecture_version == "v10" and self.bottleneck_type != "none":
            raise ValueError("V10 requires bottleneck_type='none'")
        if self.architecture_version == "v11" and self.color_space != "rgb":
            raise ValueError("V11 requires color_space='rgb'")
        if self.architecture_version == "v11" and self.output_activation != "identity":
            raise ValueError("V11 requires output_activation='identity'")
        if self.architecture_version == "v11" and self.bottleneck_type != "none":
            raise ValueError("V11 requires bottleneck_type='none'")
        if self.architecture_version == "v12" and self.color_space != "rgb":
            raise ValueError("V12 requires color_space='rgb'")
        if self.architecture_version == "v12" and self.output_activation != "identity":
            raise ValueError("V12 requires output_activation='identity'")
        if self.architecture_version == "v12" and self.bottleneck_type != "none":
            raise ValueError("V12 requires bottleneck_type='none'")
        if self.architecture_version in {"v13", "v14", "v15", "v16"} and self.color_space != "rgb":
            raise ValueError("V13-V16 require color_space='rgb'")
        if self.architecture_version in {"v13", "v14", "v15", "v16"} and self.output_activation != "identity":
            raise ValueError("V13-V16 require output_activation='identity'")
        if self.architecture_version in {"v13", "v14", "v15", "v16"} and self.bottleneck_type != "none":
            raise ValueError("V13-V16 require bottleneck_type='none'")
        if self.architecture_version == "v21" and self.color_space != "rgb":
            raise ValueError("V21 requires color_space='rgb'")
        if self.architecture_version == "v21" and self.output_activation != "identity":
            raise ValueError("V21 requires output_activation='identity'")
        if self.architecture_version == "v21" and self.bottleneck_type != "none":
            raise ValueError("V21 requires bottleneck_type='none'")
        self.saliency_stride = (
            8 if self.architecture_version in {
                "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"
            }
            else self.latent_stride
        )
        self.saliency_net = SaliencyNet(
            norm_type=self.saliency_norm_type,
            head_type=self.saliency_head_type,
        )
        if self.architecture_version == "v21":
            self.adaptive_encoder = TaskAwareHyperpriorEncoder(
                latent_channels=M_latent,
                feature_channels=N_hyper,
                task_hidden_channels=self.task_bottleneck_channels,
                semantic_classes=self.semantic_classes,
                guidance_floor=self.task_guidance_floor,
                modulation_limit=self.task_modulation_limit,
                gdn_parameterization=self.gdn_parameterization,
            )
            self.base_channels = M_latent
            self.task_channels_h8 = 0
            self.detail_channels = 0
            self.chroma_channels = 0
            self.chroma_detail_channels = 0
            self.register_parameter("latent_gain_log", None)
        elif self.architecture_version == "v16":
            self.adaptive_encoder = ScaleFactorizedSemanticHyperpriorEncoder(
                base_channels=base_channels,
                semantic_channels_h8=task_channels_h8,
                feature_channels=N_hyper,
                semantic_hidden_channels=self.semantic_hidden_channels,
                semantic_code_channels=self.semantic_code_channels,
                semantic_classes=self.semantic_classes,
                gdn_parameterization=self.gdn_parameterization,
            )
            if self.adaptive_encoder.latent_channels != M_latent:
                raise ValueError(
                    "V16 requires M_latent = base_channels + 4 * "
                    "task_channels_h8"
                )
            self.base_channels = int(base_channels)
            self.task_channels_h8 = int(task_channels_h8)
            self.detail_channels = M_latent - self.base_channels
            self.chroma_channels = 0
            self.chroma_detail_channels = 0
            self.register_parameter("latent_gain_log", None)
        elif self.architecture_version in {"v14", "v15"}:
            self.adaptive_encoder = PyramidSemanticHyperpriorEncoder(
                base_channels=base_channels,
                semantic_channels_h8=task_channels_h8,
                feature_channels=N_hyper,
                semantic_hidden_channels=self.semantic_hidden_channels,
                semantic_classes=self.semantic_classes,
                gdn_parameterization=self.gdn_parameterization,
            )
            if self.adaptive_encoder.latent_channels != M_latent:
                raise ValueError(
                    f"{self.architecture_version.upper()} requires M_latent = "
                    "base_channels + 4 * "
                    "task_channels_h8"
                )
            self.base_channels = int(base_channels)
            self.task_channels_h8 = int(task_channels_h8)
            self.detail_channels = M_latent - self.base_channels
            self.chroma_channels = 0
            self.chroma_detail_channels = 0
            self.register_parameter("latent_gain_log", None)
        elif self.architecture_version in {"v12", "v13"}:
            self.adaptive_encoder = SemanticHyperpriorEncoder(
                base_channels=base_channels,
                semantic_channels_h8=task_channels_h8,
                feature_channels=N_hyper,
                semantic_classes=self.semantic_classes,
                gdn_parameterization=self.gdn_parameterization,
            )
            if self.adaptive_encoder.latent_channels != M_latent:
                raise ValueError(
                    f"{self.architecture_version.upper()} requires M_latent = "
                    "base_channels + 4 * "
                    "task_channels_h8"
                )
            self.base_channels = int(base_channels)
            self.task_channels_h8 = int(task_channels_h8)
            self.detail_channels = M_latent - self.base_channels
            self.chroma_channels = 0
            self.chroma_detail_channels = 0
            self.register_parameter("latent_gain_log", None)
        elif self.architecture_version == "v11":
            self.adaptive_encoder = TaskResidualHyperpriorEncoder(
                base_channels=base_channels,
                task_channels_h8=task_channels_h8,
                feature_channels=N_hyper,
                gdn_parameterization=self.gdn_parameterization,
            )
            if self.adaptive_encoder.latent_channels != M_latent:
                raise ValueError(
                    "V11 requires M_latent = base_channels + 4 * "
                    "task_channels_h8"
                )
            self.base_channels = int(base_channels)
            self.task_channels_h8 = int(task_channels_h8)
            self.detail_channels = M_latent - self.base_channels
            self.chroma_channels = 0
            self.chroma_detail_channels = 0
            self.register_parameter("latent_gain_log", None)
        elif self.architecture_version == "v10":
            self.adaptive_encoder = TaskSplitHyperpriorEncoder(
                base_channels=base_channels,
                task_channels_h8=task_channels_h8,
                feature_channels=N_hyper,
                gdn_parameterization=self.gdn_parameterization,
            )
            if self.adaptive_encoder.latent_channels != M_latent:
                raise ValueError(
                    "V10 requires M_latent = base_channels + 4 * "
                    "task_channels_h8"
                )
            self.base_channels = int(base_channels)
            self.task_channels_h8 = int(task_channels_h8)
            self.detail_channels = M_latent - self.base_channels
            self.chroma_channels = 0
            self.chroma_detail_channels = 0
            self.register_parameter("latent_gain_log", None)
        elif self.architecture_version == "v9":
            self.adaptive_encoder = TaskHyperpriorEncoder(
                latent_channels=M_latent,
                feature_channels=N_hyper,
                gdn_parameterization=self.gdn_parameterization,
            )
            self.base_channels = M_latent
            self.detail_channels = 0
            self.chroma_channels = 0
            self.chroma_detail_channels = 0
            self.register_parameter("latent_gain_log", None)
        elif self.architecture_version == "v8":
            self.adaptive_encoder = FastHyperpriorEncoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
            )
            self.base_channels = self.adaptive_encoder.base_channels
            self.chroma_channels = 0
            self.chroma_detail_channels = 0
            self.latent_gain_log = nn.Parameter(
                torch.zeros(1, M_latent, 1, 1)
            )
        elif self.architecture_version == "v7":
            self.adaptive_encoder = TaskPreservingEncoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
                chroma_channels=self.chroma_channels,
                chroma_detail_channels=self.chroma_detail_channels,
            )
            self.base_channels = self.adaptive_encoder.base_channels
            self.latent_gain_log = nn.Parameter(
                torch.zeros(1, M_latent, 1, 1)
            )
        elif self.architecture_version == "v6":
            self.adaptive_encoder = TaskColorScalableEncoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
                chroma_channels=self.chroma_channels,
                chroma_detail_channels=self.chroma_detail_channels,
            )
            self.base_channels = self.adaptive_encoder.base_channels
            self.latent_gain_log = nn.Parameter(
                torch.zeros(1, M_latent, 1, 1)
            )
        elif self.architecture_version == "v5":
            self.adaptive_encoder = ColorStableTaskScalableEncoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
                chroma_channels=self.chroma_channels,
            )
            self.base_channels = self.adaptive_encoder.base_channels
            self.latent_gain_log = nn.Parameter(
                torch.zeros(1, M_latent, 1, 1)
            )
        elif self.architecture_version == "v4":
            self.adaptive_encoder = BudgetedTaskScalableEncoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
            )
            self.base_channels = self.adaptive_encoder.base_channels
            self.latent_gain_log = nn.Parameter(
                torch.zeros(1, M_latent, 1, 1)
            )
        elif self.architecture_version == "v3":
            self.adaptive_encoder = TaskScalableEncoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
            )
            self.base_channels = self.adaptive_encoder.base_channels
            # Learned companding turns a shared integer step into an effective
            # per-channel quantizer without adding another entropy stream.
            self.latent_gain_log = nn.Parameter(
                torch.zeros(1, M_latent, 1, 1)
            )
        else:
            self.adaptive_encoder = AdaptiveEncoder(
                in_channels=3,
                stem_channels=64,
                hot_out=128,
                cold_out=128,
                M_latent=M_latent,
                growth_rate=growth_rate,
                dense_layers=dense_layers,
                latent_stride=self.latent_stride,
            )
            self.base_channels = M_latent
            self.register_parameter("latent_gain_log", None)

        if bottleneck_type == "none":
            self.transformer = nn.Identity()
        elif bottleneck_type == "se":
            self.transformer = SEBlock(channels=M_latent, reduction=8)
        elif bottleneck_type == "mamba":
            self.transformer = MambaBottleneck(
                dim=transformer_dim,
                depth=transformer_depth,
                d_state=16,
            )
        else:
            self.transformer = LightweightTransformer(
                dim=transformer_dim,
                depth=transformer_depth,
                num_heads=transformer_heads,
            )

        qconfig = NonUniformQuantizationConfig(
            hot_threshold=hot_threshold,
            hot_ratio=hot_ratio,
            cold_bits=cold_bits,
            chroma_bits=chroma_bits,
            hot_quant_step=hot_quant_step,
            cold_quant_step=cold_quant_step,
            chroma_quant_step=chroma_quant_step,
            base_symbol_mode=base_symbol_mode,
        )
        if self.architecture_version in {"v13", "v14", "v15", "v16"}:
            # The base probability model is permanently independent from the
            # semantic add-on, so task-capacity changes cannot invalidate a
            # trained base checkpoint.
            self.entropy_model = TaskHyperpriorEntropyModel(
                M=self.base_channels,
                N=N_hyper,
                qconfig=qconfig,
                soft_quantizer=soft_quantizer,
                predict_mean=False,
            )
            if (
                self.architecture_version == "v16"
                and self.semantic_group_entropy.get("enabled", True)
            ):
                p3_code, p4_code, p5_code = self.semantic_code_channels
                self.semantic_entropy_model = (
                    ScaleGroupedSemanticHyperpriorEntropyModel(
                        M=self.detail_channels,
                        N=self.semantic_N_hyper,
                        group_channels=(
                            4 * p3_code,
                            p4_code,
                            p5_code // 4,
                        ),
                        qconfig=qconfig,
                        soft_quantizer=soft_quantizer,
                        predict_mean=True,
                        group_config=self.semantic_group_entropy,
                    )
                )
            else:
                self.semantic_entropy_model = TaskHyperpriorEntropyModel(
                    M=self.detail_channels,
                    N=self.semantic_N_hyper,
                    qconfig=qconfig,
                    soft_quantizer=soft_quantizer,
                    predict_mean=True,
                )
        elif self.architecture_version in {"v10", "v11", "v12"}:
            self.entropy_model = TaskCheckerboardEntropyModel(
                M=M_latent,
                N=N_hyper,
                base_channels=self.base_channels,
                qconfig=qconfig,
                soft_quantizer=soft_quantizer,
                predict_mean=(
                    bool(hyperprior_predict_mean)
                    if self.architecture_version in {"v11", "v12"} else True
                ),
                context_enabled=(
                    self.checkerboard_context_enabled
                    if self.architecture_version in {"v11", "v12"} else True
                ),
            )
        elif self.architecture_version in {"v9", "v21"}:
            self.entropy_model = TaskHyperpriorEntropyModel(
                M=M_latent,
                N=N_hyper,
                qconfig=qconfig,
                soft_quantizer=soft_quantizer,
                predict_mean=hyperprior_predict_mean,
            )
        else:
            self.entropy_model = HyperpriorEntropyModel(
                M=M_latent,
                N=N_hyper,
                stable_parameters=self.architecture_version == "v8",
                qconfig=qconfig,
            )
        if self.architecture_version not in {"v13", "v14", "v15", "v16"}:
            self.semantic_entropy_model = None
        if self.architecture_version == "v21":
            self.adaptive_decoder = TaskAwareHyperpriorDecoder(
                latent_channels=M_latent,
                feature_channels=N_hyper,
                task_hidden_channels=self.task_bottleneck_channels,
                semantic_pyramid_channels=self.semantic_pyramid_channels,
                semantic_classes=self.semantic_classes,
                refinement_limit=self.task_decoder_refinement_limit,
                gdn_parameterization=self.gdn_parameterization,
            )
            self.semantic_feature_channels = sum(
                self.semantic_pyramid_channels
            )
        elif self.architecture_version == "v16":
            self.adaptive_decoder = ScaleFactorizedSemanticHyperpriorDecoder(
                base_channels=self.base_channels,
                semantic_channels_h8=self.task_channels_h8,
                feature_channels=N_hyper,
                semantic_hidden_channels=self.semantic_hidden_channels,
                semantic_code_channels=self.semantic_code_channels,
                semantic_pyramid_channels=self.semantic_pyramid_channels,
                semantic_classes=self.semantic_classes,
                conditioning_detach=self.semantic_conditioning_detach,
                conditioning_gradient_scale=(
                    self.semantic_conditioning_gradient_scale
                ),
                progressive_fusion=self.semantic_progressive_fusion,
                fusion_gate_floor=self.semantic_fusion_gate_floor,
                rgb_residual_scale=self.semantic_rgb_residual_scale,
                gdn_parameterization=self.gdn_parameterization,
            )
        elif self.architecture_version == "v15":
            self.adaptive_decoder = NativePyramidSemanticHyperpriorDecoder(
                base_channels=self.base_channels,
                semantic_channels_h8=self.task_channels_h8,
                feature_channels=N_hyper,
                semantic_hidden_channels=self.semantic_hidden_channels,
                semantic_pyramid_channels=self.semantic_pyramid_channels,
                semantic_classes=self.semantic_classes,
                conditioning_detach=self.semantic_conditioning_detach,
                gdn_parameterization=self.gdn_parameterization,
            )
        elif self.architecture_version == "v14":
            self.adaptive_decoder = PyramidSemanticHyperpriorDecoder(
                base_channels=self.base_channels,
                semantic_channels_h8=self.task_channels_h8,
                feature_channels=N_hyper,
                semantic_hidden_channels=self.semantic_hidden_channels,
                semantic_feature_channels=self.semantic_feature_channels,
                semantic_classes=self.semantic_classes,
                gdn_parameterization=self.gdn_parameterization,
            )
        elif self.architecture_version in {"v12", "v13"}:
            self.adaptive_decoder = SemanticHyperpriorDecoder(
                base_channels=self.base_channels,
                semantic_channels_h8=self.task_channels_h8,
                feature_channels=N_hyper,
                semantic_classes=self.semantic_classes,
                gdn_parameterization=self.gdn_parameterization,
            )
        elif self.architecture_version == "v11":
            self.adaptive_decoder = TaskResidualHyperpriorDecoder(
                base_channels=self.base_channels,
                task_channels_h8=self.task_channels_h8,
                feature_channels=N_hyper,
                gdn_parameterization=self.gdn_parameterization,
            )
        elif self.architecture_version == "v10":
            self.adaptive_decoder = TaskSplitHyperpriorDecoder(
                base_channels=self.base_channels,
                task_channels_h8=self.task_channels_h8,
                feature_channels=N_hyper,
                gdn_parameterization=self.gdn_parameterization,
            )
        elif self.architecture_version == "v9":
            self.adaptive_decoder = TaskHyperpriorDecoder(
                latent_channels=M_latent,
                feature_channels=N_hyper,
                gdn_parameterization=self.gdn_parameterization,
            )
        elif self.architecture_version == "v8":
            self.adaptive_decoder = FastHyperpriorDecoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
            )
        elif self.architecture_version == "v7":
            self.adaptive_decoder = TaskPreservingDecoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
                chroma_channels=self.chroma_channels,
                chroma_detail_channels=self.chroma_detail_channels,
            )
        elif self.architecture_version == "v6":
            self.adaptive_decoder = TaskColorScalableDecoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
                chroma_channels=self.chroma_channels,
                chroma_detail_channels=self.chroma_detail_channels,
            )
        elif self.architecture_version == "v5":
            self.adaptive_decoder = ColorStableTaskScalableDecoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
                chroma_channels=self.chroma_channels,
            )
        elif self.architecture_version == "v4":
            self.adaptive_decoder = BudgetedTaskScalableDecoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
            )
        elif self.architecture_version == "v3":
            self.adaptive_decoder = TaskScalableDecoder(
                latent_channels=M_latent,
                detail_channels=self.detail_channels,
            )
        else:
            self.adaptive_decoder = AdaptiveDecoder(
                M_latent=M_latent, latent_stride=self.latent_stride
            )

        if self.architecture_version == "v11":
            self._configure_v11_trainability()
        elif self.architecture_version == "v12":
            self._configure_v12_trainability()
        elif self.architecture_version in {"v13", "v14", "v15", "v16"}:
            self._configure_v13_trainability()

    def _configure_v11_trainability(self) -> None:
        """Freeze branches that must remain fixed in a V11 training stage."""
        if not self.task_enhancement_enabled:
            for module in (
                self.saliency_net,
                self.adaptive_encoder.task_refine,
                self.adaptive_encoder.task_aux_head,
                self.adaptive_decoder.task_synthesis,
            ):
                module.requires_grad_(False)
            self.adaptive_decoder.task_residual_gain.requires_grad_(False)
        if self.task_enhancement_freeze_base:
            for module in (
                self.adaptive_encoder.shared,
                self.adaptive_encoder.base_head,
                self.adaptive_decoder.base_synthesis,
            ):
                module.requires_grad_(False)

    def _configure_v12_trainability(self) -> None:
        """Apply the optional base freeze while learning semantic conditioning."""
        self.saliency_net.requires_grad_(False)
        if self.task_enhancement_freeze_base:
            for module in (
                self.adaptive_encoder.shared,
                self.adaptive_encoder.base_head,
                self.adaptive_decoder.base_synthesis,
            ):
                module.requires_grad_(False)

    def _configure_v13_trainability(self) -> None:
        """Keep base and semantic optimization ownership strictly separated."""
        self.saliency_net.requires_grad_(False)
        if self.architecture_version == "v16":
            semantic_modules = (
                self.adaptive_encoder.semantic_lateral_h8,
                self.adaptive_encoder.semantic_lateral_h16,
                self.adaptive_encoder.semantic_context_h32,
                self.adaptive_encoder.semantic_fuse_h16,
                self.adaptive_encoder.semantic_fuse_h8,
                self.adaptive_encoder.semantic_code_p3_head,
                self.adaptive_encoder.semantic_code_p4_head,
                self.adaptive_encoder.semantic_code_p5_head,
                self.adaptive_encoder.semantic_class_heads,
                self.adaptive_decoder.semantic_p3_stem,
                self.adaptive_decoder.semantic_p4_stem,
                self.adaptive_decoder.semantic_p5_stem,
                self.adaptive_decoder.semantic_p3_head,
                self.adaptive_decoder.semantic_p4_head,
                self.adaptive_decoder.semantic_p5_head,
                self.adaptive_decoder.semantic_p5_to_p4,
                self.adaptive_decoder.semantic_p4_to_p3,
                self.adaptive_decoder.semantic_to_film,
                self.adaptive_decoder.semantic_to_h8,
                self.adaptive_decoder.semantic_class_heads,
                self.semantic_entropy_model,
            )
            if self.adaptive_decoder.progressive_fusion:
                semantic_modules += (
                    self.adaptive_decoder.semantic_multiscale_fusion,
                    self.adaptive_decoder.semantic_to_h8_progressive,
                    self.adaptive_decoder.semantic_to_h4,
                    self.adaptive_decoder.semantic_to_h2,
                    self.adaptive_decoder.semantic_to_rgb,
                )
        elif self.architecture_version == "v15":
            semantic_modules = (
                self.adaptive_encoder.semantic_lateral_h8,
                self.adaptive_encoder.semantic_lateral_h16,
                self.adaptive_encoder.semantic_context_h32,
                self.adaptive_encoder.semantic_fuse_h16,
                self.adaptive_encoder.semantic_fuse_h8,
                self.adaptive_encoder.semantic_code_head,
                self.adaptive_encoder.semantic_class_head,
                self.adaptive_decoder.semantic_stem_h8,
                self.adaptive_decoder.semantic_down_h16,
                self.adaptive_decoder.semantic_down_h32,
                self.adaptive_decoder.semantic_topdown_h16,
                self.adaptive_decoder.semantic_topdown_h8,
                self.adaptive_decoder.semantic_p3_head,
                self.adaptive_decoder.semantic_p4_head,
                self.adaptive_decoder.semantic_p5_head,
                self.adaptive_decoder.semantic_to_film,
                self.adaptive_decoder.semantic_to_h8,
                self.adaptive_decoder.semantic_class_heads,
                self.semantic_entropy_model,
            )
        elif self.architecture_version == "v14":
            semantic_modules = (
                self.adaptive_encoder.semantic_lateral_h8,
                self.adaptive_encoder.semantic_lateral_h16,
                self.adaptive_encoder.semantic_context_h32,
                self.adaptive_encoder.semantic_fuse_h16,
                self.adaptive_encoder.semantic_fuse_h8,
                self.adaptive_encoder.semantic_code_head,
                self.adaptive_encoder.semantic_class_head,
                self.adaptive_decoder.semantic_synthesis,
                self.adaptive_decoder.semantic_to_film,
                self.adaptive_decoder.semantic_to_h8,
                self.adaptive_decoder.semantic_class_head,
                self.semantic_entropy_model,
            )
        else:
            semantic_modules = (
                self.adaptive_encoder.semantic_refine,
                self.adaptive_encoder.semantic_class_head,
                self.adaptive_decoder.semantic_to_film,
                self.adaptive_decoder.semantic_to_h8,
                self.adaptive_decoder.semantic_class_head,
                self.semantic_entropy_model,
            )
        base_modules = (
            self.adaptive_encoder.shared,
            self.adaptive_encoder.base_head,
            self.adaptive_decoder.base_synthesis,
            self.entropy_model,
        )
        if not self.task_enhancement_enabled:
            for module in semantic_modules:
                module.requires_grad_(False)
            self.adaptive_decoder.conditioning_gain.requires_grad_(False)
        if self.task_enhancement_freeze_base:
            for module in base_modules:
                module.requires_grad_(False)

    @property
    def bottleneck(self) -> nn.Module:
        """Alias kept for newer code while preserving old checkpoint keys."""
        return self.transformer

    def effective_latent_gain(self) -> torch.Tensor | None:
        if self.latent_gain_log is None:
            return None
        return self.latent_gain_log.exp().clamp(
            self.latent_gain_min, self.latent_gain_max
        )

    def latent_gain_regularization(self) -> torch.Tensor:
        if self.latent_gain_log is None:
            return next(self.parameters()).new_zeros(())
        gain = self.latent_gain_log.exp()
        return (gain - 1.0).pow(2).mean()

    @torch.no_grad()
    def project_latent_gain_(self) -> None:
        if self.latent_gain_log is None:
            return
        self.latent_gain_log.clamp_(
            math.log(self.latent_gain_min), math.log(self.latent_gain_max)
        )

    def _to_internal(self, x: torch.Tensor) -> torch.Tensor:
        if self.color_space == "ycbcr":
            return rgb_to_ycbcr(x)
        return x

    def _to_output(self, x: torch.Tensor) -> torch.Tensor:
        if self.color_space == "ycbcr":
            return ycbcr_to_rgb(x)
        return x

    def _prepare_saliency(
        self,
        x_internal: torch.Tensor,
        external_saliency: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        if external_saliency is None:
            components = self.saliency_net.forward_components(x_internal)
            saliency = components["saliency"]
            importance = components["importance"]
            presence = (
                components["presence"]
                if self.saliency_net.head_type == "dual" else None
            )
        else:
            saliency = external_saliency.to(
                device=x_internal.device, dtype=x_internal.dtype
            )
            importance = saliency
            presence = None
        if saliency.dim() == 3:
            saliency = saliency.unsqueeze(1)
        if importance.dim() == 3:
            importance = importance.unsqueeze(1)
        if presence is not None and presence.dim() == 3:
            presence = presence.unsqueeze(1)
        target_size = (
            x_internal.shape[-2] // self.saliency_stride,
            x_internal.shape[-1] // self.saliency_stride,
        )
        if saliency.shape[-2:] != target_size:
            saliency = F.interpolate(
                saliency, size=target_size, mode="bilinear", align_corners=False
            )
        if importance.shape[-2:] != target_size:
            importance = F.interpolate(
                importance, size=target_size, mode="bilinear", align_corners=False
            )
        if presence is not None and presence.shape[-2:] != target_size:
            presence = F.interpolate(
                presence, size=target_size, mode="bilinear", align_corners=False
            )
        return (
            saliency.clamp(0.0, 1.0),
            None if presence is None else presence.clamp(0.0, 1.0),
            importance.clamp(0.0, 1.0),
        )

    def _task_color_saliency(
        self,
        x_internal: torch.Tensor,
        task_saliency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refine task ranking with local chroma contrast inside task evidence."""
        chroma = F.adaptive_avg_pool2d(
            x_internal[:, 1:3], task_saliency.shape[-2:]
        )
        local = F.avg_pool2d(
            chroma,
            self.color_saliency_kernel,
            stride=1,
            padding=self.color_saliency_kernel // 2,
            count_include_pad=False,
        )
        contrast = torch.sqrt(
            (chroma - local).pow(2).sum(dim=1, keepdim=True) + 1e-8
        ).sub(1e-4).clamp_min(0.0)
        normalizer = (
            4.0 * contrast.mean(dim=(2, 3), keepdim=True)
        ).clamp_min(1e-4)
        contrast = (contrast / normalizer).clamp(0.0, 1.0)
        gain = max(0.0, self.color_saliency_gain)
        ranked = task_saliency + gain * task_saliency * (1.0 - task_saliency) * contrast
        return ranked.clamp(0.0, 1.0), contrast

    def predict_allocation_saliency(
        self,
        x: torch.Tensor,
        external_saliency: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict task and allocation maps without running the image encoder."""
        x_internal = self._to_internal(x)
        saliency_detail, presence_detail, importance_detail = (
            self._prepare_saliency(x, external_saliency)
        )
        allocation_saliency = saliency_detail
        if self.architecture_version in {"v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"}:
            allocation_saliency = contextual_priority_score(
                saliency_detail,
                context_cells=self.allocation_context_cells,
                context_weight=self.allocation_context_weight,
            )
        color_contrast = None
        if self.architecture_version in {"v6", "v7"}:
            allocation_saliency, color_contrast = self._task_color_saliency(
                x_internal, saliency_detail
            )
        result = {
            "saliency_detail": saliency_detail,
            "saliency_importance": importance_detail,
            "allocation_saliency_detail": allocation_saliency,
        }
        if presence_detail is not None:
            result["saliency_presence"] = presence_detail
        if color_contrast is not None:
            result["color_contrast"] = color_contrast
        return result

    @staticmethod
    def _rate_condition(
        qconfig: NonUniformQuantizationConfig,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Map a quantization profile to bounded transform-conditioning values."""
        ratio = (
            float(qconfig.hot_ratio)
            if qconfig.hot_ratio is not None else 0.5
        )
        values = torch.tensor(
            [
                min(max(-math.log2(max(ratio, 1e-4)) / 16.0, 0.0), 1.0),
                min(math.log2(1.0 + qconfig.hot_quant_step) / 8.0, 1.0),
                min(math.log2(1.0 + qconfig.cold_quant_step) / 8.0, 1.0),
            ],
            device=device,
            dtype=dtype,
        )
        return values.unsqueeze(0).expand(batch_size, -1)

    def _v4_budget_gate(
        self,
        saliency_detail: torch.Tensor,
        qconfig: NonUniformQuantizationConfig,
        hot_mask: torch.Tensor | None,
        presence_detail: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create one hard resource mask and an STE gate for the detail branch."""
        latent_size = (
            max(1, saliency_detail.shape[-2] // 2),
            max(1, saliency_detail.shape[-1] // 2),
        )
        saliency_latent = F.adaptive_max_pool2d(saliency_detail, latent_size)
        if hot_mask is None:
            eligible = None
            if presence_detail is not None:
                presence_latent = F.adaptive_max_pool2d(
                    presence_detail, latent_size
                )
                eligible = presence_latent >= self.saliency_presence_threshold
            hard_mask = build_hot_mask(
                saliency_latent, qconfig, eligible_mask=eligible
            )
        else:
            if hot_mask.dim() == 3:
                hot_mask = hot_mask.unsqueeze(1)
            hard_mask = F.interpolate(
                hot_mask.float(), size=latent_size, mode="nearest"
            ) >= 0.5
        hard_h8 = F.interpolate(
            hard_mask.float(), size=saliency_detail.shape[-2:], mode="nearest"
        )
        # Forward is exactly budgeted; backward retains a useful gradient for
        # ranking the saliency response that determines the hard top-k set.
        detail_gate = saliency_detail + (hard_h8 - saliency_detail).detach()
        return hard_mask, detail_gate

    def _v10_budget_gate(
        self,
        saliency_detail: torch.Tensor,
        qconfig: NonUniformQuantizationConfig,
        hot_mask: torch.Tensor | None,
        presence_detail: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Allocate V10 task symbols directly on their native H/8 grid."""
        if hot_mask is None:
            eligible = None
            if presence_detail is not None:
                eligible = F.interpolate(
                    presence_detail.float(),
                    size=saliency_detail.shape[-2:],
                    mode="nearest",
                ) >= self.saliency_presence_threshold
            hard_mask = build_hot_mask(
                saliency_detail, qconfig, eligible_mask=eligible
            )
        else:
            if hot_mask.dim() == 3:
                hot_mask = hot_mask.unsqueeze(1)
            hard_mask = F.interpolate(
                hot_mask.float(),
                size=saliency_detail.shape[-2:],
                mode="nearest",
            ) >= 0.5
        hard_h8 = hard_mask.float()
        detail_gate = saliency_detail + (hard_h8 - saliency_detail).detach()
        return hard_mask, detail_gate

    def encode_latent(
        self,
        x: torch.Tensor,
        external_saliency: torch.Tensor | None = None,
        compute_hyper: bool = True,
        qconfig: NonUniformQuantizationConfig | None = None,
        hot_mask: torch.Tensor | None = None,
        defer_hot_mask: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Encode an image tensor into SDRF latent tensors."""
        x_internal = self._to_internal(x)
        if defer_hot_mask and self.architecture_version not in {"v6", "v7"}:
            raise ValueError(
                "deferred hot-mask allocation currently requires V6/V7"
            )
        # V12-V16 derive their task map from the transmitted semantic stream. They
        # therefore has no deployment-time detector or saliency pre-pass.
        if self.architecture_version in {"v12", "v13", "v14", "v15", "v16"}:
            h8 = (x.shape[-2] + 7) // 8
            w8 = (x.shape[-1] + 7) // 8
            placeholder = x.new_zeros(x.shape[0], 1, h8, w8)
            saliency_outputs = {
                "saliency_detail": placeholder,
                "saliency_importance": placeholder,
                "allocation_saliency_detail": placeholder,
            }
        else:
            # The student is trained in RGB space; YCbCr would shift its input.
            saliency_outputs = self.predict_allocation_saliency(
                x, external_saliency
            )
        saliency_detail = saliency_outputs["saliency_detail"]
        importance_detail = saliency_outputs["saliency_importance"]
        presence_detail = saliency_outputs.get("saliency_presence")
        allocation_saliency = saliency_outputs[
            "allocation_saliency_detail"
        ]
        color_contrast = saliency_outputs.get("color_contrast")
        if self.architecture_version in {
            "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"
        }:
            active_qconfig = qconfig or self.entropy_model.qconfig
            if defer_hot_mask:
                selected_mask = None
                detail_gate = torch.ones_like(allocation_saliency)
            elif self.architecture_version == "v21":
                # Guidance changes the analysis transform but never changes the
                # quantization lattice or creates a transmitted allocation map.
                selected_mask = torch.zeros_like(
                    allocation_saliency, dtype=torch.bool
                )
                detail_gate = (
                    allocation_saliency
                    if self.task_enhancement_enabled
                    else torch.zeros_like(allocation_saliency)
                )
            elif self.architecture_version in {"v12", "v13", "v14", "v15", "v16"}:
                semantic_active = (
                    self.task_enhancement_enabled
                    or self.architecture_version == "v12"
                )
                selected_mask = torch.full_like(
                    allocation_saliency,
                    semantic_active,
                    dtype=torch.bool,
                )
                detail_gate = selected_mask.float()
            elif self.architecture_version in {"v10", "v11"}:
                if (
                    self.architecture_version == "v11"
                    and not self.task_enhancement_enabled
                ):
                    selected_mask = torch.zeros_like(
                        allocation_saliency, dtype=torch.bool
                    )
                    detail_gate = torch.zeros_like(allocation_saliency)
                else:
                    selected_mask, detail_gate = self._v10_budget_gate(
                        allocation_saliency,
                        active_qconfig,
                        hot_mask,
                        presence_detail=presence_detail,
                    )
            else:
                selected_mask, detail_gate = self._v4_budget_gate(
                    allocation_saliency,
                    active_qconfig,
                    hot_mask,
                    presence_detail=presence_detail,
                )
            task_aux = None
            semantic_logits = None
            if self.architecture_version == "v21":
                rate_condition = None
                y, task_aux, semantic_logits = self.adaptive_encoder(
                    x_internal,
                    detail_gate,
                    compute_aux=self.training,
                )
                if task_aux is not None:
                    saliency_detail = task_aux
                    importance_detail = task_aux
                    allocation_saliency = task_aux
            elif self.architecture_version in {"v12", "v13", "v14", "v15", "v16"}:
                rate_condition = None
                y, task_aux, semantic_logits = self.adaptive_encoder(
                    x_internal, detail_gate, compute_aux=True
                )
                if task_aux is not None:
                    saliency_detail = task_aux
                    importance_detail = task_aux
                    allocation_saliency = task_aux
            elif self.architecture_version in {"v10", "v11"}:
                rate_condition = None
                y, task_aux = self.adaptive_encoder(
                    x_internal, detail_gate, compute_aux=self.training
                )
            elif self.architecture_version == "v9":
                rate_condition = None
                y = self.adaptive_encoder(x_internal)
            else:
                rate_condition = self._rate_condition(
                    active_qconfig, x.shape[0], x.device, x.dtype
                )
                encoder_gate = (
                    torch.ones_like(detail_gate)
                    if self.architecture_version in {"v6", "v7"}
                    else detail_gate
                )
                y = self.adaptive_encoder(
                    x_internal, encoder_gate, rate_condition=rate_condition
                )
        else:
            selected_mask = None
            rate_condition = None
            y = self.adaptive_encoder(x_internal, saliency_detail)
        y = self.transformer(y)
        if self.latent_gain_log is not None:
            y = y * self.effective_latent_gain()
        if (
            self.architecture_version in {"v6", "v7"}
            and selected_mask is not None
        ):
            latent_gate = F.adaptive_max_pool2d(
                detail_gate, y.shape[-2:]
            )
            y = torch.cat(
                (
                    y[:, :self.base_channels],
                    y[:, self.base_channels:] * latent_gate,
                ),
                dim=1,
            )
        saliency = allocation_saliency
        if saliency.shape[-2:] != y.shape[-2:]:
            saliency = F.max_pool2d(
                saliency,
                kernel_size=max(1, self.latent_stride // self.saliency_stride),
                stride=max(1, self.latent_stride // self.saliency_stride),
            )
        encoded = {
            "y": y,
            "saliency": saliency,
            "saliency_detail": saliency_detail,
            "saliency_importance": importance_detail,
        }
        if self.architecture_version in {"v10", "v11", "v12", "v13", "v14", "v15", "v16"}:
            if selected_mask is None:
                raise RuntimeError("V10-V16 require a task allocation mask")
            packed_mask = packed_task_mask(
                selected_mask,
                self.task_channels_h8,
                target_size=y.shape[-2:],
            ).to(device=y.device)
            base_mask = torch.ones(
                y.shape[0], self.base_channels, *y.shape[-2:],
                device=y.device, dtype=torch.bool,
            )
            encoded["task_mask_h8"] = selected_mask
            encoded["channel_hot_mask"] = torch.cat(
                (base_mask, packed_mask), dim=1
            )
            if task_aux is not None:
                encoded["task_aux"] = task_aux
            if semantic_logits is not None:
                encoded["semantic_encoder_logits"] = semantic_logits
        elif self.architecture_version == "v21":
            if task_aux is not None:
                encoded["task_aux"] = task_aux
            if semantic_logits is not None:
                encoded["semantic_encoder_logits"] = semantic_logits
        if presence_detail is not None:
            encoded["saliency_presence"] = presence_detail
            encoded["saliency_presence_latent"] = F.adaptive_max_pool2d(
                presence_detail, y.shape[-2:]
            )
        if selected_mask is not None:
            encoded["hot_mask"] = selected_mask
            encoded["rate_condition"] = rate_condition
        if color_contrast is not None:
            encoded["allocation_saliency_detail"] = allocation_saliency
            encoded["color_contrast"] = color_contrast
        if compute_hyper:
            hyper_input = (
                y[:, :self.base_channels]
                if self.architecture_version in {"v13", "v14", "v15", "v16"}
                else y
            )
            encoded["z"] = self.entropy_model.hyper_analysis(hyper_input)
        return encoded

    def decode_latent(
        self,
        y_hat: torch.Tensor,
        qconfig: NonUniformQuantizationConfig | None = None,
    ) -> torch.Tensor:
        """Decode an SDRF latent tensor back to RGB image space."""
        if self.latent_gain_log is not None:
            y_hat = y_hat / self.effective_latent_gain()
        if self.architecture_version in {"v4", "v5", "v6", "v7", "v8"}:
            active_qconfig = qconfig or self.entropy_model.qconfig
            rate_condition = self._rate_condition(
                active_qconfig, y_hat.shape[0], y_hat.device, y_hat.dtype
            )
            x_hat_internal = self.adaptive_decoder(
                y_hat, rate_condition=rate_condition
            )
        else:
            x_hat_internal = self.adaptive_decoder(y_hat)
        if self.output_activation == "sigmoid":
            # A zero-centred raw decoder otherwise initializes Cb/Cr at an
            # extreme value. RGB conversion then clips red/blue and removes
            # their gradients before the model can learn useful colour.
            x_hat_internal = torch.sigmoid(x_hat_internal)
        elif self.output_activation == "ycbcr-tanh":
            luma = torch.sigmoid(x_hat_internal[:, :1])
            chroma = 0.5 + 0.5 * torch.tanh(x_hat_internal[:, 1:3])
            x_hat_internal = torch.cat((luma, chroma), dim=1)
        x_hat = self._to_output(x_hat_internal)
        if (
            self.output_activation == "identity"
            and self.training
            and torch.is_grad_enabled()
        ):
            # A hard clamp has zero gradient outside [0, 1].  With the linear
            # synthesis head used by Hyperprior models, clamping during
            # optimization can permanently strand randomly initialized RGB
            # outputs below zero and cause the observed constant-image
            # solution.  Deployment and validation remain bounded below.
            return x_hat
        return torch.clamp(x_hat, 0.0, 1.0)

    def forward(
        self,
        x: torch.Tensor,
        external_saliency: torch.Tensor | None = None,
        qconfig: NonUniformQuantizationConfig | None = None,
    ) -> dict:
        encoded = self.encode_latent(
            x, external_saliency=external_saliency, qconfig=qconfig
        )
        if self.architecture_version in {"v13", "v14", "v15", "v16"}:
            base_y = encoded["y"][:, :self.base_channels]
            semantic_y = encoded["y"][:, self.base_channels:]
            base_hat, base_y_likelihoods, base_z_likelihoods = (
                self.entropy_model(base_y)
            )
            likelihoods = {
                "base_y": base_y_likelihoods,
                "base_z": base_z_likelihoods,
            }
            if self.task_enhancement_enabled:
                semantic_hat, semantic_y_likelihoods, semantic_z_likelihoods = (
                    self.semantic_entropy_model(semantic_y)
                )
                likelihoods.update({
                    "semantic_y": semantic_y_likelihoods,
                    "semantic_z": semantic_z_likelihoods,
                })
            else:
                semantic_hat = torch.zeros_like(semantic_y)
            y_hat = torch.cat((base_hat, semantic_hat), dim=1)
        elif self.architecture_version in {"v10", "v11", "v12"}:
            active_mask = encoded["channel_hot_mask"]
            y_hat, y_likelihoods, z_likelihoods = self.entropy_model(
                encoded["y"], active_mask=active_mask
            )
            likelihoods = {"y": y_likelihoods, "z": z_likelihoods}
        else:
            y_hat, y_likelihoods, z_likelihoods = self.entropy_model(encoded["y"])
            likelihoods = {"y": y_likelihoods, "z": z_likelihoods}
        x_hat = self.decode_latent(y_hat, qconfig=qconfig)
        bpp = self._compute_likelihood_bpp(likelihoods, x.shape)
        if self.architecture_version in {"v10", "v11", "v12"}:
            probability = encoded["task_mask_h8"].float().mean().clamp(
                1e-6, 1.0 - 1e-6
            )
            mask_bits = -(
                probability * torch.log2(probability)
                + (1.0 - probability) * torch.log2(1.0 - probability)
            ) * encoded["task_mask_h8"].numel()
            bpp = bpp + mask_bits / float(
                x.shape[0] * x.shape[-2] * x.shape[-1]
            )
        output = {
            "x_hat": x_hat,
            "saliency": encoded["saliency"],
            "saliency_detail": encoded["saliency_detail"],
            "saliency_importance": encoded["saliency_importance"],
            "bpp": bpp,
            "y": encoded["y"],
            "likelihoods": likelihoods,
        }
        if (
            self.architecture_version == "v16"
            and hasattr(self.semantic_entropy_model, "group_slices")
            and "semantic_y" in likelihoods
        ):
            image_pixels = float(
                x.shape[0] * x.shape[-2] * x.shape[-1]
            )
            group_steps = (
                self.semantic_entropy_model.group_quant_multipliers()
            )
            for index, (name, group_slice) in enumerate(zip(
                self.semantic_entropy_model.group_names,
                self.semantic_entropy_model.group_slices(),
            )):
                output[f"semantic_{name}_y_bpp"] = -torch.log2(
                    likelihoods["semantic_y"][:, group_slice].clamp_min(1e-9)
                ).sum() / image_pixels
                output[f"semantic_{name}_quant_multiplier"] = group_steps[
                    index
                ]
        if "hot_mask" in encoded:
            output["hot_mask"] = encoded["hot_mask"].float()
        if "channel_hot_mask" in encoded:
            output["channel_hot_mask"] = encoded["channel_hot_mask"]
        if "task_aux" in encoded:
            output["task_aux"] = encoded["task_aux"]
        if self.architecture_version == "v21":
            semantic_features, semantic_logits = (
                self.adaptive_decoder.semantic_outputs(y_hat)
            )
            output["semantic_logits"] = semantic_logits
            output["semantic_features"] = semantic_features
        elif self.architecture_version in {"v12", "v13", "v14", "v15", "v16"}:
            output["semantic_logits"] = (
                self.adaptive_decoder.semantic_logits(y_hat)
            )
            output["semantic_features"] = (
                self.adaptive_decoder.semantic_features(y_hat)
            )
        if "semantic_encoder_logits" in encoded:
            output["semantic_encoder_logits"] = encoded[
                "semantic_encoder_logits"
            ]
        if "saliency_presence" in encoded:
            output["saliency_presence"] = encoded["saliency_presence"]
        if self.architecture_version in {"v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v21"}:
            quant_steps = self.entropy_model.channel_quant_steps()
            z_quant_steps = self.entropy_model.z_quant_steps()
            output["quant_step_mean"] = quant_steps.mean()
            output["quant_step_min"] = quant_steps.min()
            output["quant_step_max"] = quant_steps.max()
            output["z_quant_step_mean"] = z_quant_steps.mean()
            output["z_quant_step_min"] = z_quant_steps.min()
            output["z_quant_step_max"] = z_quant_steps.max()
            if self.architecture_version in {"v13", "v14", "v15", "v16"}:
                semantic_quant_steps = (
                    self.semantic_entropy_model.channel_quant_steps()
                )
                semantic_z_steps = self.semantic_entropy_model.z_quant_steps()
                output["semantic_quant_step_mean"] = semantic_quant_steps.mean()
                output["semantic_z_quant_step_mean"] = semantic_z_steps.mean()
        return output

    def set_quantization_noise_amplitude(self, value: float) -> None:
        setter = getattr(self.entropy_model, "set_noise_amplitude", None)
        if setter is not None:
            setter(value)
        semantic_setter = getattr(
            self.semantic_entropy_model, "set_noise_amplitude", None
        )
        if semantic_setter is not None:
            semantic_setter(value)

    def set_deployment_quantization_mix(self, value: float) -> None:
        setter = getattr(self.entropy_model, "set_deployment_mix", None)
        if setter is not None:
            setter(value)
        semantic_setter = getattr(
            self.semantic_entropy_model, "set_deployment_mix", None
        )
        if semantic_setter is not None:
            semantic_setter(value)

    @torch.no_grad()
    def compress(
        self,
        x: torch.Tensor,
        external_saliency: torch.Tensor | None = None,
    ) -> dict:
        encoded = self.encode_latent(x, external_saliency=external_saliency)
        if self.architecture_version in {"v13", "v14", "v15", "v16"}:
            streams, stats = SplitSemanticRansCodec.encode(
                self.entropy_model,
                self.semantic_entropy_model,
                encoded["y"],
                self.entropy_model.qconfig,
                base_channels=self.base_channels,
                semantic_enabled=self.task_enhancement_enabled,
            )
            return {
                "strings": streams,
                "shape": tuple(int(value) for value in encoded["y"].shape),
                "codec": SplitSemanticRansCodec.codec_name,
                "stats": stats,
            }
        return self.entropy_model.compress(encoded["y"], saliency=encoded["saliency"])

    @torch.no_grad()
    def decompress(
        self,
        strings: list | dict,
        shape: tuple[int, ...],
    ) -> torch.Tensor:
        if self.architecture_version in {"v13", "v14", "v15", "v16"}:
            if not isinstance(strings, dict) or len(shape) != 4:
                raise ValueError(
                    "V13 decompress requires split streams and a BCHW latent shape"
                )
            y_hat = SplitSemanticRansCodec.decode(
                self.entropy_model,
                self.semantic_entropy_model,
                strings,
                shape,
                self.entropy_model.qconfig,
                base_channels=self.base_channels,
                device=next(self.parameters()).device,
            )
            return self.decode_latent(y_hat)
        y_hat = self.entropy_model.decompress(strings, shape)
        return self.decode_latent(y_hat)

    def update(self, force: bool = True) -> None:
        self.entropy_model.update(force=force)
        if self.semantic_entropy_model is not None:
            self.semantic_entropy_model.update(force=force)

    def aux_loss(self) -> torch.Tensor:
        loss = self.entropy_model.aux_loss()
        if self.semantic_entropy_model is not None:
            loss = loss + self.semantic_entropy_model.aux_loss()
        return loss

    @staticmethod
    def _compute_likelihood_bpp(
        likelihoods: dict[str, torch.Tensor],
        img_shape: torch.Size,
    ) -> torch.Tensor:
        batch, _, height, width = img_shape
        bits = sum(-torch.log2(value).sum() for value in likelihoods.values())
        return bits / float(batch * height * width)

    @staticmethod
    def _compute_bpp(
        y_likelihoods: torch.Tensor,
        z_likelihoods: torch.Tensor,
        img_shape: torch.Size,
    ) -> torch.Tensor:
        batch, _, h, w = img_shape
        y_bits = -torch.log2(y_likelihoods).sum()
        z_bits = -torch.log2(z_likelihoods).sum()
        return (y_bits + z_bits) / (batch * h * w)

    def get_saliency_net(self) -> SaliencyNet:
        return self.saliency_net


SDRFNet = CompressionModel
