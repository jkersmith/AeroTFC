"""Independent base and semantic Hyperprior streams for the V13 codec."""

from __future__ import annotations

from dataclasses import replace
import time
from typing import Any, Sequence

import numpy as np
import torch

from .conditional_rans import ConditionalRansCodec
from .nonuniform_quantization import (
    NonUniformQuantizationConfig,
    _compress_stream,
)


def uniform_stream_config(
    config: NonUniformQuantizationConfig, step: float
) -> NonUniformQuantizationConfig:
    """Return a uniform, unbounded entropy profile for one latent stream."""
    return replace(
        config,
        hot_ratio=1.0,
        hot_quant_step=float(step),
        cold_quant_step=float(step),
        base_symbol_mode="entropy",
    )


def _ones_mask(y: torch.Tensor) -> torch.Tensor:
    return torch.ones(
        y.shape[0], 1, y.shape[-2], y.shape[-1],
        device=y.device, dtype=torch.float32,
    )


def _synthetic_mask_stream(
    y_shape: Sequence[int], config: NonUniformQuantizationConfig
) -> bytes:
    count = int(y_shape[0]) * int(y_shape[-2]) * int(y_shape[-1])
    packed = np.packbits(np.ones(count, dtype=np.uint8), bitorder="little")
    return _compress_stream(packed.tobytes(), config)


class DenseConditionalRansCodec:
    """Uniform-step conditional rANS without transmitting a redundant mask."""

    codec_name = "dense-conditional-rans-v1"

    @staticmethod
    def rate_bits(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        config: NonUniformQuantizationConfig,
        step: float,
        exact_forward: bool = True,
    ) -> dict[str, torch.Tensor]:
        stream_config = uniform_stream_config(config, step)
        return ConditionalRansCodec.rate_bits(
            entropy_model,
            y,
            y_hat,
            stream_config,
            hot_mask=_ones_mask(y),
            exact_forward=exact_forward,
        )

    @staticmethod
    @torch.no_grad()
    def encode(
        entropy_model: torch.nn.Module,
        y: torch.Tensor,
        config: NonUniformQuantizationConfig,
        step: float,
    ) -> tuple[list[bytes], list[bytes], tuple[int, ...], dict[str, Any]]:
        stream_config = uniform_stream_config(config, step)
        y_streams, z_streams, z_shape, stats = ConditionalRansCodec.encode(
            entropy_model,
            y,
            _ones_mask(y),
            stream_config,
            hot_mask=_ones_mask(y),
        )
        mask_bytes = len(y_streams[0])
        dense_streams = [y_streams[1]]
        stats = dict(stats)
        stats.update(
            codec=DenseConditionalRansCodec.codec_name,
            entropy_codec=DenseConditionalRansCodec.codec_name,
            coded_bytes=int(stats["coded_bytes"]) - mask_bytes,
            mask_stream_bytes=0,
            model_stream_bytes=len(dense_streams[0]) + len(z_streams[0]),
            uniform_quant_step=float(step),
        )
        return dense_streams, z_streams, z_shape, stats

    @staticmethod
    @torch.no_grad()
    def decode(
        entropy_model: torch.nn.Module,
        y_streams: Sequence[bytes],
        z_streams: Sequence[bytes],
        y_shape: Sequence[int],
        z_shape: Sequence[int],
        config: NonUniformQuantizationConfig,
        step: float,
        device: torch.device | str,
    ) -> torch.Tensor:
        if len(y_streams) != 1:
            raise ValueError("dense conditional rANS requires one y stream")
        stream_config = uniform_stream_config(config, step)
        mask_stream = _synthetic_mask_stream(y_shape, stream_config)
        return ConditionalRansCodec.decode(
            entropy_model,
            [mask_stream, y_streams[0]],
            z_streams,
            y_shape,
            z_shape,
            stream_config,
            device=device,
        )


class SplitSemanticRansCodec:
    """Code a stable base representation and a separately trained semantic add-on."""

    codec_name = "conditional-rans-v4-split-semantic"

    @staticmethod
    def rate_bits(
        base_entropy_model: torch.nn.Module,
        semantic_entropy_model: torch.nn.Module,
        y: torch.Tensor,
        y_hat: torch.Tensor,
        config: NonUniformQuantizationConfig,
        base_channels: int,
        semantic_enabled: bool = True,
        exact_forward: bool = True,
    ) -> dict[str, torch.Tensor]:
        base = DenseConditionalRansCodec.rate_bits(
            base_entropy_model,
            y[:, :base_channels],
            y_hat[:, :base_channels],
            config,
            step=config.cold_quant_step,
            exact_forward=exact_forward,
        )
        zero = base["probability_bits"].new_zeros(())
        semantic = None
        if semantic_enabled:
            semantic = DenseConditionalRansCodec.rate_bits(
                semantic_entropy_model,
                y[:, base_channels:],
                y_hat[:, base_channels:],
                config,
                step=config.hot_quant_step,
                exact_forward=exact_forward,
            )
        semantic_bits = semantic["probability_bits"] if semantic else zero
        semantic_exact = semantic["exact_probability_bits"] if semantic else zero
        result = {
            "base_probability_bits": base["probability_bits"],
            "semantic_probability_bits": semantic_bits,
            "probability_bits": base["probability_bits"] + semantic_bits,
            "exact_base_bits": base["exact_probability_bits"],
            "exact_semantic_bits": semantic_exact,
            "exact_probability_bits": base["exact_probability_bits"] + semantic_exact,
            "base_nonzero_symbol_ratio": base["nonzero_symbol_ratio"],
            "semantic_nonzero_symbol_ratio": (
                semantic["nonzero_symbol_ratio"] if semantic else zero
            ),
        }
        if semantic is not None and hasattr(semantic_entropy_model, "group_slices"):
            channel_bits = semantic["y_channel_bits"]
            exact_channel_bits = semantic["exact_y_channel_bits"]
            channel_activity = semantic["nonzero_symbol_channel_ratio"]
            for name, group_slice in zip(
                semantic_entropy_model.group_names,
                semantic_entropy_model.group_slices(),
            ):
                result[f"semantic_{name}_y_bits"] = channel_bits[
                    group_slice
                ].sum()
                result[f"exact_semantic_{name}_y_bits"] = (
                    exact_channel_bits[group_slice].sum()
                )
                result[f"semantic_{name}_nonzero_symbol_ratio"] = (
                    channel_activity[group_slice].mean()
                )
        return result

    @staticmethod
    @torch.no_grad()
    def encode(
        base_entropy_model: torch.nn.Module,
        semantic_entropy_model: torch.nn.Module,
        y: torch.Tensor,
        config: NonUniformQuantizationConfig,
        base_channels: int,
        semantic_enabled: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        started = time.perf_counter()
        base_y, base_z, base_hyper_shape, base_stats = (
            DenseConditionalRansCodec.encode(
                base_entropy_model,
                y[:, :base_channels],
                config,
                step=config.cold_quant_step,
            )
        )
        semantic_payload = None
        semantic_stats = None
        if semantic_enabled:
            semantic_y, semantic_z, semantic_hyper_shape, semantic_stats = (
                DenseConditionalRansCodec.encode(
                    semantic_entropy_model,
                    y[:, base_channels:],
                    config,
                    step=config.hot_quant_step,
                )
            )
            semantic_payload = {
                "y_streams": semantic_y,
                "z_streams": semantic_z,
                "hyper_shape": list(semantic_hyper_shape),
            }
        payload = {
            "base": {
                "y_streams": base_y,
                "z_streams": base_z,
                "hyper_shape": list(base_hyper_shape),
            },
            "semantic": semantic_payload,
        }
        semantic_bytes = int(semantic_stats["coded_bytes"]) if semantic_stats else 0
        semantic_probability = (
            float(semantic_stats["probability_bits"]) if semantic_stats else 0.0
        )
        stats = {
            "codec": SplitSemanticRansCodec.codec_name,
            "entropy_codec": SplitSemanticRansCodec.codec_name,
            "mask_entropy_codec": config.entropy_codec,
            "entropy_level": config.entropy_level,
            "zlib_level": config.zlib_level,
            "rans_compact_alphabet": config.rans_compact_alphabet,
            "rans_y_core_radius": config.rans_y_core_radius,
            "rans_z_core_radius": config.rans_z_core_radius,
            "coded_bytes": int(base_stats["coded_bytes"]) + semantic_bytes,
            "base_stream_bytes": int(base_stats["coded_bytes"]),
            "semantic_stream_bytes": semantic_bytes,
            "probability_bits": (
                float(base_stats["probability_bits"]) + semantic_probability
            ),
            "base_probability_bits": float(base_stats["probability_bits"]),
            "semantic_probability_bits": semantic_probability,
            "semantic_enabled": bool(semantic_enabled),
            "hot_ratio": 1.0 if semantic_enabled else 0.0,
            "hot_bits": config.hot_bits,
            "cold_bits": config.cold_bits,
            "base_symbol_mode": "entropy",
            "hot_quant_step": config.hot_quant_step,
            "cold_quant_step": config.cold_quant_step,
            "universal_dither": False,
            "base_mean_centered_quantization": bool(
                getattr(
                    base_entropy_model,
                    "mean_centered_quantization",
                    False,
                )
            ),
            "semantic_mean_centered_quantization": bool(
                semantic_enabled
                and getattr(
                    semantic_entropy_model,
                    "mean_centered_quantization",
                    False,
                )
            ),
            "entropy_encode_seconds": time.perf_counter() - started,
        }
        if (
            semantic_stats is not None
            and hasattr(semantic_entropy_model, "group_slices")
        ):
            channel_bits = semantic_stats.get(
                "y_channel_probability_bits", []
            )
            if len(channel_bits) != semantic_entropy_model.M:
                raise RuntimeError(
                    "semantic entropy coder did not return per-channel bits"
                )
            for name, group_slice in zip(
                semantic_entropy_model.group_names,
                semantic_entropy_model.group_slices(),
            ):
                stats[f"semantic_{name}_y_probability_bits"] = float(
                    sum(channel_bits[group_slice])
                )
            stats["semantic_group_quant_multipliers"] = [
                float(value)
                for value in semantic_entropy_model.group_quant_multipliers()
                .detach().cpu()
            ]
            scale_gain, mean_gain, mean_bias = (
                semantic_entropy_model.group_probability_parameters()
            )
            stats["semantic_group_scale_gains"] = [
                float(value) for value in scale_gain.detach().cpu()
            ]
            stats["semantic_group_mean_gains"] = [
                float(value) for value in mean_gain.detach().cpu()
            ]
            stats["semantic_group_mean_biases"] = [
                float(value) for value in mean_bias.detach().cpu()
            ]
        return payload, stats

    @staticmethod
    @torch.no_grad()
    def decode(
        base_entropy_model: torch.nn.Module,
        semantic_entropy_model: torch.nn.Module,
        streams: dict[str, Any],
        y_shape: Sequence[int],
        config: NonUniformQuantizationConfig,
        base_channels: int,
        device: torch.device | str,
    ) -> torch.Tensor:
        base_shape = (
            int(y_shape[0]), int(base_channels),
            int(y_shape[-2]), int(y_shape[-1]),
        )
        base_payload = streams["base"]
        base = DenseConditionalRansCodec.decode(
            base_entropy_model,
            base_payload["y_streams"],
            base_payload["z_streams"],
            base_shape,
            base_payload["hyper_shape"],
            config,
            step=config.cold_quant_step,
            device=device,
        )
        semantic_payload = streams.get("semantic")
        semantic_channels = int(y_shape[1]) - int(base_channels)
        if semantic_channels <= 0:
            raise ValueError("split semantic latent must contain semantic channels")
        if semantic_payload is None:
            semantic = base.new_zeros(
                int(y_shape[0]), semantic_channels,
                int(y_shape[-2]), int(y_shape[-1]),
            )
        else:
            semantic_shape = (
                int(y_shape[0]), semantic_channels,
                int(y_shape[-2]), int(y_shape[-1]),
            )
            semantic = DenseConditionalRansCodec.decode(
                semantic_entropy_model,
                semantic_payload["y_streams"],
                semantic_payload["z_streams"],
                semantic_shape,
                semantic_payload["hyper_shape"],
                config,
                step=config.hot_quant_step,
                device=device,
            )
        return torch.cat((base, semantic), dim=1)
