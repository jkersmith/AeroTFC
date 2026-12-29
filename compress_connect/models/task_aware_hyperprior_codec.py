"""Single-stream task-aware Hyperprior transforms.

The task path in this codec never creates a second entropy stream.  A frozen
lightweight saliency student supplies encoder-only guidance, while learned
zero-initialized adapters redistribute information inside the ordinary image
latent.  Decoder task heads are training auxiliaries derived from that same
latent; they add no deployment payload.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .semantic_pyramid_hyperprior_codec import _SemanticResidualBlock
from .task_hyperprior_codec import GDN, _analysis_conv, _synthesis_conv


class TaskAwareHyperpriorEncoder(nn.Module):
    """Q1-compatible analysis transform with encoder-side task modulation."""

    def __init__(
        self,
        latent_channels: int = 192,
        feature_channels: int = 128,
        task_hidden_channels: int = 32,
        semantic_classes: int = 4,
        guidance_floor: float = 0.05,
        modulation_limit: float = 0.35,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        n = int(feature_channels)
        hidden = int(task_hidden_channels)
        self.latent_channels = int(latent_channels)
        self.base_channels = self.latent_channels
        self.semantic_classes = int(semantic_classes)
        self.guidance_floor = float(guidance_floor)
        self.modulation_limit = float(modulation_limit)
        if min(n, hidden, self.latent_channels, self.semantic_classes) <= 0:
            raise ValueError("task-aware encoder channel counts must be positive")
        if not 0.0 <= self.guidance_floor < 1.0:
            raise ValueError("guidance_floor must be in [0, 1)")
        if not 0.0 < self.modulation_limit <= 1.0:
            raise ValueError("modulation_limit must be in (0, 1]")

        # Names and shapes intentionally match the repaired V13 Q1 base model.
        self.shared = nn.Sequential(
            _analysis_conv(3, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
            _analysis_conv(n, n),
            GDN(n, parameterization=gdn_parameterization),
        )
        self.base_head = _analysis_conv(n, self.latent_channels)

        self.task_bottleneck = nn.Sequential(
            nn.Conv2d(n, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
        )
        self.task_class_head = nn.Conv2d(
            hidden, self.semantic_classes, kernel_size=1
        )
        self.task_modulator = nn.Sequential(
            nn.Conv2d(hidden + 1, hidden, 3, padding=1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
            nn.Conv2d(hidden, 2 * n, 1),
        )
        nn.init.zeros_(self.task_modulator[-1].weight)
        nn.init.zeros_(self.task_modulator[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        task_guidance_h8: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        features_h8 = self.shared(x)
        task_features = self.task_bottleneck(features_h8)
        class_logits = None
        predicted_guidance = None
        if task_guidance_h8 is None or compute_aux:
            class_logits = self.task_class_head(task_features)
            predicted_guidance = torch.sigmoid(class_logits).amax(
                dim=1, keepdim=True
            )

        if task_guidance_h8 is None:
            if predicted_guidance is None:
                raise RuntimeError("internal task guidance was not computed")
            guidance = predicted_guidance
        else:
            guidance = task_guidance_h8.to(
                device=features_h8.device, dtype=features_h8.dtype
            )
            if guidance.dim() == 3:
                guidance = guidance.unsqueeze(1)
            if guidance.shape[-2:] != features_h8.shape[-2:]:
                guidance = F.interpolate(
                    guidance,
                    size=features_h8.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            # The reviewed distilled student is authoritative for spatial
            # support. The internal class head is an auxiliary target, not a
            # second proposal source that could broaden false-positive areas.
            guidance = guidance.clamp(0.0, 1.0)
        guidance = self.guidance_floor + (
            1.0 - self.guidance_floor
        ) * guidance

        scale, bias = self.task_modulator(
            torch.cat((task_features, guidance), dim=1)
        ).chunk(2, dim=1)
        limit = self.modulation_limit
        # Both affine terms are explicitly gated. This prevents an auxiliary
        # task head from spending main-latent capacity across the background.
        modulated = features_h8 * (
            1.0 + limit * guidance * torch.tanh(scale)
        )
        modulated = modulated + limit * guidance * torch.tanh(bias)
        latent = self.base_head(modulated)

        if not compute_aux:
            return latent, None, None
        return latent, predicted_guidance, class_logits


class TaskAwareHyperpriorDecoder(nn.Module):
    """Q1-compatible synthesis with auxiliary task heads on the main latent."""

    def __init__(
        self,
        latent_channels: int = 192,
        feature_channels: int = 128,
        task_hidden_channels: int = 32,
        semantic_pyramid_channels: Sequence[int] = (12, 8, 4),
        semantic_classes: int = 4,
        refinement_limit: float = 0.20,
        gdn_parameterization: str = "softplus",
    ) -> None:
        super().__init__()
        if len(semantic_pyramid_channels) != 3:
            raise ValueError("semantic_pyramid_channels must contain P3/P4/P5")
        p3_out, p4_out, p5_out = (
            int(value) for value in semantic_pyramid_channels
        )
        n = int(feature_channels)
        hidden = int(task_hidden_channels)
        m = int(latent_channels)
        if min(m, n, hidden, p3_out, p4_out, p5_out) <= 0:
            raise ValueError("task-aware decoder channel counts must be positive")
        if not 0.0 < refinement_limit <= 1.0:
            raise ValueError("refinement_limit must be in (0, 1]")
        self.base_channels = m
        self.semantic_pyramid_channels = (p3_out, p4_out, p5_out)
        self.semantic_feature_channels = sum(self.semantic_pyramid_channels)
        self.semantic_classes = int(semantic_classes)
        self.refinement_limit = float(refinement_limit)

        # This path is byte-for-byte shape compatible with the V13 Q1 decoder.
        self.base_synthesis = nn.Sequential(
            _synthesis_conv(m, n),
            GDN(n, inverse=True, parameterization=gdn_parameterization),
            _synthesis_conv(n, n),
            GDN(n, inverse=True, parameterization=gdn_parameterization),
            _synthesis_conv(n, n),
            GDN(n, inverse=True, parameterization=gdn_parameterization),
            _synthesis_conv(n, 3),
        )

        self.task_latent_stem = nn.Sequential(
            nn.Conv2d(m, hidden, 1),
            nn.GELU(),
            _SemanticResidualBlock(hidden),
        )
        self.task_latent_refiner = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 2 * m, 1),
        )
        self.task_p3_head = nn.Sequential(
            nn.ConvTranspose2d(
                hidden, hidden, 4, stride=2, padding=1
            ),
            nn.GELU(),
            nn.Conv2d(hidden, p3_out, 1),
        )
        self.task_p4_head = nn.Conv2d(hidden, p4_out, 1)
        self.task_p5_head = nn.Sequential(
            nn.Conv2d(
                hidden, hidden, 3, stride=2, padding=1, groups=hidden
            ),
            nn.GELU(),
            nn.Conv2d(hidden, p5_out, 1),
        )
        self.task_class_heads = nn.ModuleList(
            nn.Conv2d(channels, self.semantic_classes, 1)
            for channels in self.semantic_pyramid_channels
        )
        nn.init.zeros_(self.task_latent_refiner[-1].weight)
        nn.init.zeros_(self.task_latent_refiner[-1].bias)

    def _task_context(
        self, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.task_latent_stem(y_hat)
        scale, bias = self.task_latent_refiner(context).chunk(2, dim=1)
        limit = self.refinement_limit
        refined = y_hat * (1.0 + limit * torch.tanh(scale))
        refined = refined + limit * torch.tanh(bias)
        return refined, context

    def semantic_features(
        self, y_hat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, context = self._task_context(y_hat)
        return (
            self.task_p3_head(context),
            self.task_p4_head(context),
            self.task_p5_head(context),
        )

    def semantic_logits(self, y_hat: torch.Tensor) -> torch.Tensor:
        _, logits = self.semantic_outputs(y_hat)
        return logits

    def semantic_outputs(
        self, y_hat: torch.Tensor
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor
    ]:
        """Return all training auxiliaries with one latent feature pass."""
        pyramid = self.semantic_features(y_hat)
        output_size = pyramid[0].shape[-2:]
        logits = []
        for head, feature in zip(self.task_class_heads, pyramid):
            value = head(feature)
            if value.shape[-2:] != output_size:
                value = F.interpolate(
                    value,
                    size=output_size,
                    mode="bilinear",
                    align_corners=False,
                )
            logits.append(value)
        return pyramid, torch.stack(logits).mean(dim=0)

    def forward(self, y_hat: torch.Tensor) -> torch.Tensor:
        refined, _ = self._task_context(y_hat)
        return self.base_synthesis(refined)
