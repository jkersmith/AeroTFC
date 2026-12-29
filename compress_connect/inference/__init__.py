"""Inference-time compression pipeline for SDRF-Net.

SDRF-Net provides two backend configurations:
- fast:   AV1 base layer + SDRF-Net saliency-guided JPEG ROI enhancement
          (production deployment, used for paper experiments)
- neural: Full SDRF-Net latent-codec with dual-branch encoder, scale hyperprior,
          and non-uniform quantization (no bottleneck by default)
          (ablation and continued training)
"""

from .model_io import load_model, load_saliency_model
from .pipeline import compress_tiled, decompress_tiled, decompress_tiled_rgb
from .fast_codec import compress_fast, decompress_fast, is_fast_container

__all__ = [
    "load_model",
    "load_saliency_model",
    "compress_tiled",
    "decompress_tiled",
    "decompress_tiled_rgb",
    "compress_fast",
    "decompress_fast",
    "is_fast_container",
]
