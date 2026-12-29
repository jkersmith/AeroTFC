"""Scale-factorized semantic transforms for the V16 split Hyperprior codec.

The transmitted semantic payload retains the V13-V15 tensor shape, but its
elements are assigned to native P3/P4/P5 grids before entropy coding.  This
prevents coarse P5 context from being reconstructed exclusively by repeatedly
downsampling a high-resolution P3 code.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .semantic_pyramid_hyperprior_codec import _SemanticResidualBlock
from .task_hyperprior_codec import GDN, _analysis_conv, _synthesis_conv


def _validate_code_layout(
    equivalent_h8_channels: int,
    code_channels: Sequence[int],
) -> tuple[int, int, int]:
    if len(code_channels) != 3:
        raise ValueError("semantic_code_channels must contain P3/P4/P5")
    p3_channels, p4_channels, p5_channels = (
        int(value) for value in code_channels
    )
    if min(p3_channels, p4_channels, p5_channels) <= 0:
        raise ValueError("semantic code channel counts must be positive")
    if p5_channels % 4:
        raise ValueError("P5 semantic code channels must be divisible by four")
    packed_channels = 4 * p3_channels + p4_channels + p5_channels // 4
    expected_channels = 4 * int(equivalent_h8_channels)
    if packed_channels != expected_channels:
        raise ValueError(
            "native semantic code layout must preserve the packed payload: "
            f"got {packed_channels}, expected {expected_channels} channels"
        )
    return p3_channels, p4_channels, p5_channels


class ScaleFactorizedSemanticHyperpriorEncoder(nn.Module):
    """Encode P3/P4/P5 information directly on each native spatial grid."""

    def __init__(
        self,
        base_channels: int = 192,
        semantic_channels_h8: int = 8,
        feature_channels: int = 128,
        semantic_hidden_channels: int = 32,
        semantic_code_channels: Sequence[int] = (6, 4, 16),
        semantic_classes: int = 4,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        hidden = int(semantic_hidden_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(semantic_channels_h8)
        self.semantic_code_channels = _validate_code_layout(
            self.task_channels_h8, semantic_code_channels
        )
        self.semantic_classes = int(semantic_classes)
        self.packed_task_channels = 4 * self.task_channels_h8

        # Preserve V13-V15 base names and shapes for checkpoint initialization.
        self.shared = nn.Sequential(
            _analysis_conv(3, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
        )
        self.base_head = _analysis_conv(n, self.base_channels)

        self.semantic_lateral_h8 = nn.Conv2d(n, hidden, 1)
        self.semantic_lateral_h16 = nn.Conv2d(self.base_channels, hidden, 1)
        self.semantic_context_h32 = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, groups=hidden),
            nn.Conv2d(hidden, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_fuse_h16 = _SemanticResidualBlock(hidden)
        self.semantic_fuse_h8 = nn.Sequential(
            _SemanticResidualBlock(hidden),
            _SemanticResidualBlock(hidden),
        )
        p3_channels, p4_channels, p5_channels = self.semantic_code_channels
        self.semantic_code_p3_head = nn.Conv2d(hidden, p3_channels, 1)
        self.semantic_code_p4_head = nn.Conv2d(hidden, p4_channels, 1)
        self.semantic_code_p5_head = nn.Conv2d(hidden, p5_channels, 1)
        self.semantic_class_heads = nn.ModuleList(
            nn.Conv2d(channels, self.semantic_classes, 1)
            for channels in self.semantic_code_channels
        )

    @property
    def latent_channels(self) -> int:
        return self.base_channels + self.packed_task_channels

    def semantic_codes(
        self, features_h8: torch.Tensor, base_h16: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lateral_h8 = self.semantic_lateral_h8(features_h8)
        lateral_h16 = self.semantic_lateral_h16(base_h16)
        native_h32 = self.semantic_context_h32(lateral_h16)
        native_h16 = self.semantic_fuse_h16(
            lateral_h16
            + F.interpolate(
                native_h32,
                size=lateral_h16.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        native_h8 = self.semantic_fuse_h8(
            lateral_h8
            + F.interpolate(
                native_h16,
                size=lateral_h8.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        return (
            self.semantic_code_p3_head(native_h8),
            self.semantic_code_p4_head(native_h16),
            self.semantic_code_p5_head(native_h32),
        )

    @staticmethod
    def pack_semantic_codes(
        p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor
    ) -> torch.Tensor:
        if p3.shape[0] != p4.shape[0] or p3.shape[0] != p5.shape[0]:
            raise ValueError("semantic pyramid batch sizes must match")
        packed_p3 = F.pixel_unshuffle(p3, 2)
        packed_p5 = F.pixel_shuffle(p5, 2)
        if packed_p3.shape[-2:] != p4.shape[-2:]:
            raise ValueError("P3 and P4 semantic grids are not scale-aligned")
        if packed_p5.shape[-2:] != p4.shape[-2:]:
            raise ValueError("P5 and P4 semantic grids are not scale-aligned")
        return torch.cat((packed_p3, p4, packed_p5), dim=1)

    def forward(
        self,
        x: torch.Tensor,
        task_gate_h8: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        value = x
        for layer in self.shared:
            value = layer(value)
        features_h8 = value
        base_h16 = self.base_head(features_h8)
        codes = list(self.semantic_codes(features_h8, base_h16))
        if task_gate_h8 is not None:
            for index, code in enumerate(codes):
                target_size = tuple(int(value) for value in code.shape[-2:])
                source_size = task_gate_h8.shape[-2:]
                if all(
                    target <= source
                    for target, source in zip(target_size, source_size)
                ):
                    gate = F.adaptive_max_pool2d(
                        task_gate_h8.float(), target_size
                    )
                else:
                    gate = F.interpolate(
                        task_gate_h8.float(),
                        size=target_size,
                        mode="nearest",
                    )
                codes[index] = code * gate

        class_logits = None
        if compute_aux:
            logits = []
            output_size = codes[0].shape[-2:]
            for head, code in zip(self.semantic_class_heads, codes):
                level = head(code)
                if level.shape[-2:] != output_size:
                    level = F.interpolate(
                        level,
                        size=output_size,
                        mode="bilinear",
                        align_corners=False,
                    )
                logits.append(level)
            class_logits = sum(logits) / len(logits)
        foreground = (
            torch.sigmoid(class_logits).amax(dim=1, keepdim=True)
            if class_logits is not None else None
        )
        packed = self.pack_semantic_codes(*codes)
        return torch.cat((base_h16, packed), dim=1), foreground, class_logits


class ScaleFactorizedSemanticHyperpriorDecoder(nn.Module):
    """Decode independently transmitted native-scale semantic symbols."""

    def __init__(
        self,
        base_channels: int = 192,
        semantic_channels_h8: int = 8,
        feature_channels: int = 128,
        semantic_hidden_channels: int = 32,
        semantic_code_channels: Sequence[int] = (6, 4, 16),
        semantic_pyramid_channels: Sequence[int] = (12, 8, 4),
        conditioning_channels: int = 32,
        semantic_classes: int = 4,
        conditioning_detach: bool = True,
        conditioning_gradient_scale: float = 1.0,
        progressive_fusion: bool = False,
        fusion_gate_floor: float = 0.05,
        rgb_residual_scale: float = 0.10,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        if len(semantic_pyramid_channels) != 3:
            raise ValueError("semantic_pyramid_channels must contain P3/P4/P5")
        p3_out, p4_out, p5_out = (
            int(value) for value in semantic_pyramid_channels
        )
        if min(p3_out, p4_out, p5_out) <= 0:
            raise ValueError("semantic pyramid channels must be positive")

        n = int(feature_channels)
        hidden = int(semantic_hidden_channels)
        c = int(conditioning_channels)
        self.base_channels = int(base_channels)
        self.task_channels_h8 = int(semantic_channels_h8)
        self.semantic_code_channels = _validate_code_layout(
            self.task_channels_h8, semantic_code_channels
        )
        self.semantic_pyramid_channels = (p3_out, p4_out, p5_out)
        self.semantic_feature_channels = sum(self.semantic_pyramid_channels)
        self.semantic_classes = int(semantic_classes)
        self.conditioning_detach = bool(conditioning_detach)
        self.conditioning_gradient_scale = float(conditioning_gradient_scale)
        if not 0.0 <= self.conditioning_gradient_scale <= 1.0:
            raise ValueError(
                "semantic conditioning_gradient_scale must be in [0, 1]"
            )
        self.progressive_fusion = bool(progressive_fusion)
        self.fusion_gate_floor = float(fusion_gate_floor)
        self.rgb_residual_scale = float(rgb_residual_scale)
        if not 0.0 <= self.fusion_gate_floor < 1.0:
            raise ValueError("semantic fusion_gate_floor must be in [0, 1)")
        if not 0.0 <= self.rgb_residual_scale <= 1.0:
            raise ValueError("semantic rgb_residual_scale must be in [0, 1]")

        self.base_synthesis = nn.Sequential(
            _synthesis_conv(self.base_channels, n),
            GDN(
                n, inverse=True, parameterization=gdn_parameterization
            ),
            _synthesis_conv(n, n),
            GDN(
                n, inverse=True, parameterization=gdn_parameterization
            ),
            _synthesis_conv(n, n),
            GDN(
                n, inverse=True, parameterization=gdn_parameterization
            ),
            _synthesis_conv(n, 3),
        )

        p3_code, p4_code, p5_code = self.semantic_code_channels
        self.semantic_p3_stem = nn.Sequential(
            nn.Conv2d(p3_code, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_p4_stem = nn.Sequential(
            nn.Conv2d(p4_code, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_p5_stem = nn.Sequential(
            nn.Conv2d(p5_code, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
            _SemanticResidualBlock(hidden),
        )
        self.semantic_p3_head = nn.Conv2d(hidden, p3_out, 1)
        self.semantic_p4_head = nn.Conv2d(hidden, p4_out, 1)
        self.semantic_p5_head = nn.Conv2d(hidden, p5_out, 1)

        # Keep the final V15 conditioning interfaces compatible.  New lateral
        # projections let the independently decoded P5 code affect both H/16
        # and H/8 reconstruction without contaminating supervised features.
        self.semantic_p5_to_p4 = nn.Conv2d(p5_out, p4_out, 1)
        self.semantic_p4_to_p3 = nn.Conv2d(p4_out, p3_out, 1)
        self.semantic_to_film = nn.Sequential(
            nn.Conv2d(p4_out, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, 2 * self.base_channels, 1),
        )
        self.semantic_to_h8 = nn.Sequential(
            nn.Conv2d(p3_out, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, n, 1),
        )
        self.semantic_class_heads = nn.ModuleList(
            nn.Conv2d(channels, self.semantic_classes, 1)
            for channels in self.semantic_pyramid_channels
        )
        self.conditioning_gain = nn.Parameter(torch.tensor(0.1))

        if self.progressive_fusion:
            fusion_channels = p3_out + p4_out + p5_out
            self.semantic_multiscale_fusion = nn.Sequential(
                nn.Conv2d(fusion_channels, hidden, 1),
                nn.GELU(),
                _SemanticResidualBlock(hidden),
            )
            self.semantic_to_h8_progressive = nn.Sequential(
                nn.Conv2d(hidden, n, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(n, n, 1),
            )
            self.semantic_to_h4 = nn.Sequential(
                nn.Conv2d(hidden, n, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(n, n, 1),
            )
            self.semantic_to_h2 = nn.Sequential(
                nn.Conv2d(hidden, n, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(n, n, 1),
            )
            self.semantic_to_rgb = nn.Sequential(
                nn.Conv2d(hidden, hidden, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(hidden, 3, 3, padding=1),
            )

        nn.init.zeros_(self.semantic_p5_to_p4.weight)
        nn.init.zeros_(self.semantic_p5_to_p4.bias)
        nn.init.zeros_(self.semantic_p4_to_p3.weight)
        nn.init.zeros_(self.semantic_p4_to_p3.bias)
        nn.init.zeros_(self.semantic_to_film[-1].weight)
        nn.init.zeros_(self.semantic_to_film[-1].bias)
        nn.init.zeros_(self.semantic_to_h8[-1].weight)
        nn.init.zeros_(self.semantic_to_h8[-1].bias)
        if self.progressive_fusion:
            for adapter in (
                self.semantic_to_h8_progressive,
                self.semantic_to_h4,
                self.semantic_to_h2,
                self.semantic_to_rgb,
            ):
                nn.init.zeros_(adapter[-1].weight)
                nn.init.zeros_(adapter[-1].bias)

    def split_latent(
        self, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base = y_hat[:, :self.base_channels]
        packed = y_hat[:, self.base_channels:]
        expected = 4 * self.task_channels_h8
        if packed.shape[1] != expected:
            raise ValueError(
                f"expected {expected} packed semantic channels, got "
                f"{packed.shape[1]}"
            )
        return base, packed

    def semantic_codes(
        self, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, packed = self.split_latent(y_hat)
        p3_channels, p4_channels, p5_channels = self.semantic_code_channels
        p3_packed_channels = 4 * p3_channels
        p5_packed_channels = p5_channels // 4
        p3_packed = packed[:, :p3_packed_channels]
        p4_start = p3_packed_channels
        p4 = packed[:, p4_start:p4_start + p4_channels]
        p5_packed = packed[:, p4_start + p4_channels:]
        if p5_packed.shape[1] != p5_packed_channels:
            raise RuntimeError("packed P5 semantic channel count is inconsistent")
        return F.pixel_shuffle(p3_packed, 2), p4, F.pixel_unshuffle(
            p5_packed, 2
        )

    def semantic_features(
        self, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p3_code, p4_code, p5_code = self.semantic_codes(y_hat)
        return (
            self.semantic_p3_head(self.semantic_p3_stem(p3_code)),
            self.semantic_p4_head(self.semantic_p4_stem(p4_code)),
            self.semantic_p5_head(self.semantic_p5_stem(p5_code)),
        )

    def semantic_logits(self, y_hat: torch.Tensor) -> torch.Tensor:
        pyramid = self.semantic_features(y_hat)
        output_size = pyramid[0].shape[-2:]
        logits = []
        for head, feature in zip(self.semantic_class_heads, pyramid):
            value = head(feature)
            if value.shape[-2:] != output_size:
                value = F.interpolate(
                    value,
                    size=output_size,
                    mode="bilinear",
                    align_corners=False,
                )
            logits.append(value)
        return sum(logits) / len(logits)

    def _condition_base(
        self, base: torch.Tensor, p4: torch.Tensor
    ) -> torch.Tensor:
        scale, bias = self.semantic_to_film(p4).chunk(2, dim=1)
        gain = self.conditioning_gain.clamp(0.0, 1.0)
        return base * (1.0 + gain * torch.tanh(scale)) + gain * bias

    def decode_base(self, y_hat: torch.Tensor) -> torch.Tensor:
        return self.base_synthesis(y_hat[:, :self.base_channels])

    def _progressive_semantic_feature(
        self,
        p3: torch.Tensor,
        p4: torch.Tensor,
        p5: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse native semantic scales and suppress background injection."""
        output_size = p3.shape[-2:]
        aligned = torch.cat(
            (
                p3,
                F.interpolate(
                    p4, size=output_size, mode="bilinear", align_corners=False
                ),
                F.interpolate(
                    p5, size=output_size, mode="bilinear", align_corners=False
                ),
            ),
            dim=1,
        )
        fused = self.semantic_multiscale_fusion(aligned)
        logits = []
        for head, feature in zip(self.semantic_class_heads, (p3, p4, p5)):
            value = head(feature)
            if value.shape[-2:] != output_size:
                value = F.interpolate(
                    value,
                    size=output_size,
                    mode="bilinear",
                    align_corners=False,
                )
            logits.append(value)
        confidence = torch.sigmoid(torch.stack(logits).mean(0)).amax(
            dim=1, keepdim=True
        )
        gate = self.fusion_gate_floor + (
            1.0 - self.fusion_gate_floor
        ) * confidence
        return fused * gate

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        base, _ = self.split_latent(y_hat)
        p3, p4, p5 = self.semantic_features(y_hat)
        gradient_scale = (
            0.0 if self.conditioning_detach
            else self.conditioning_gradient_scale
        )
        if gradient_scale < 1.0:
            p3, p4, p5 = (
                value.detach() + gradient_scale * (value - value.detach())
                for value in (p3, p4, p5)
            )
        p4_condition = p4 + self.semantic_p5_to_p4(
            F.interpolate(
                p5, size=p4.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        p3_condition = p3 + self.semantic_p4_to_p3(
            F.interpolate(
                p4_condition,
                size=p3.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        )
        features_h8 = self.base_synthesis[1](
            self.base_synthesis[0](self._condition_base(base, p4_condition))
        )
        gain = self.conditioning_gain.clamp(0.0, 1.0)
        features_h8 = features_h8 + gain * self.semantic_to_h8(p3_condition)
        if not self.progressive_fusion:
            value = features_h8
            for layer in self.base_synthesis[2:]:
                value = layer(value)
            return value

        semantic_h8 = self._progressive_semantic_feature(p3, p4, p5)
        features_h8 = features_h8 + gain * self.semantic_to_h8_progressive(
            semantic_h8
        )

        value = self.base_synthesis[2](features_h8)
        value = self.base_synthesis[3](value)
        semantic_h4 = F.interpolate(
            semantic_h8, size=value.shape[-2:], mode="bilinear", align_corners=False
        )
        value = value + gain * self.semantic_to_h4(semantic_h4)

        value = self.base_synthesis[4](value)
        value = self.base_synthesis[5](value)
        semantic_h2 = F.interpolate(
            semantic_h8, size=value.shape[-2:], mode="bilinear", align_corners=False
        )
        value = value + gain * self.semantic_to_h2(semantic_h2)

        value = self.base_synthesis[6](value)
        semantic_rgb = F.interpolate(
            semantic_h8, size=value.shape[-2:], mode="bilinear", align_corners=False
        )
        rgb_residual = torch.tanh(self.semantic_to_rgb(semantic_rgb))
        return value + gain * self.rgb_residual_scale * rgb_residual
