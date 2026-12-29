"""Quantization profile generation and rate-control helpers."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..compression.nonuniform_quantization import NonUniformQuantizationConfig


RATE_CONTROL_MODES = {"single_pass", "strict"}


def rate_control_mode(
    config: dict[str, Any],
    disabled: bool = False,
) -> str:
    """Resolve whether encoding is single-pass or strict byte-budget search."""
    if disabled:
        return "single_pass"
    mode = str(config.get("rate_control", {}).get("mode", "strict")).lower()
    if mode not in RATE_CONTROL_MODES:
        raise ValueError(
            "rate_control.mode must be 'single_pass' or 'strict'"
        )
    return mode


def make_qconfig(config: dict[str, Any]) -> NonUniformQuantizationConfig:
    q_cfg = config.get("quantization", {}).get("nonuniform", {})
    return NonUniformQuantizationConfig(
        hot_bits=q_cfg.get("hot_bits", 8),
        cold_bits=q_cfg.get("cold_bits", 4),
        chroma_bits=q_cfg.get("chroma_bits", 4),
        hot_threshold=q_cfg.get("hot_threshold", 0.5),
        hot_ratio=q_cfg.get("hot_ratio", None),
        hot_quant_step=q_cfg.get("hot_quant_step", 1.0),
        cold_quant_step=q_cfg.get("cold_quant_step", 1.0),
        chroma_quant_step=q_cfg.get("chroma_quant_step", 8.0),
        entropy_codec=q_cfg.get("entropy_codec", "zlib"),
        entropy_level=q_cfg.get("entropy_level", 1),
        zlib_level=q_cfg.get("zlib_level", 6),
        layered_streams=q_cfg.get("layered_streams", False),
        base_symbol_mode=q_cfg.get("base_symbol_mode", "bounded"),
        rans_compact_alphabet=q_cfg.get("rans_compact_alphabet", False),
        rans_y_core_radius=q_cfg.get("rans_y_core_radius", 31),
        rans_z_core_radius=q_cfg.get("rans_z_core_radius", 15),
    )


def qconfig_from_stats(stats: dict[str, Any]) -> NonUniformQuantizationConfig:
    entropy_codec = stats.get(
        "mask_entropy_codec", stats.get("entropy_codec", "zlib")
    )
    return NonUniformQuantizationConfig(
        hot_bits=stats.get("hot_bits", 8),
        cold_bits=stats.get("cold_bits", 4),
        chroma_bits=stats.get("chroma_bits", 4),
        hot_threshold=stats.get("hot_threshold", 0.5),
        hot_ratio=stats.get("hot_ratio_target", None),
        hot_quant_step=stats.get("hot_quant_step", 1.0),
        cold_quant_step=stats.get("cold_quant_step", 1.0),
        chroma_quant_step=stats.get("chroma_quant_step", 8.0),
        entropy_codec=entropy_codec,
        entropy_level=stats.get("entropy_level", 1),
        zlib_level=stats.get("zlib_level", 6),
        layered_streams=stats.get("layered_streams", False),
        base_symbol_mode=stats.get("base_symbol_mode", "bounded"),
        rans_compact_alphabet=stats.get("rans_compact_alphabet", False),
        rans_y_core_radius=stats.get("rans_y_core_radius", 31),
        rans_z_core_radius=stats.get("rans_z_core_radius", 15),
    )


def single_pass_qconfig(
    base: NonUniformQuantizationConfig,
    config: dict[str, Any],
) -> NonUniformQuantizationConfig:
    """Return the fixed latent profile used when byte-exact search is disabled."""
    profile = config.get("rate_control", {}).get("single_pass_profile", {})
    if not isinstance(profile, dict):
        raise ValueError("rate_control.single_pass_profile must be a mapping")
    candidate = replace(base, **profile)
    candidate.validate()
    return candidate


def rate_control_candidates(
    base: NonUniformQuantizationConfig,
    config: dict[str, Any],
) -> list[NonUniformQuantizationConfig]:
    rate_cfg = config.get("rate_control", {})
    profiles = rate_cfg.get("profiles")
    if profiles is None:
        profiles = [
            {"hot_ratio": 0.20, "hot_quant_step": 1.0, "cold_bits": 4, "cold_quant_step": 2.0},
            {"hot_ratio": 0.15, "hot_quant_step": 1.0, "cold_bits": 4, "cold_quant_step": 3.0},
            {"hot_ratio": 0.10, "hot_quant_step": 1.5, "cold_bits": 4, "cold_quant_step": 4.0},
            {"hot_ratio": 0.07, "hot_quant_step": 2.0, "cold_bits": 4, "cold_quant_step": 6.0},
            {"hot_ratio": 0.06, "hot_quant_step": 2.0, "cold_bits": 4, "cold_quant_step": 7.0},
            {"hot_ratio": 0.05, "hot_quant_step": 2.0, "cold_bits": 2, "cold_quant_step": 8.0},
            {"hot_ratio": 0.045, "hot_quant_step": 2.5, "cold_bits": 2, "cold_quant_step": 9.0},
            {"hot_ratio": 0.04, "hot_quant_step": 2.5, "cold_bits": 2, "cold_quant_step": 10.0},
            {"hot_ratio": 0.035, "hot_quant_step": 3.0, "cold_bits": 2, "cold_quant_step": 11.0},
            {"hot_ratio": 0.03, "hot_quant_step": 3.0, "cold_bits": 2, "cold_quant_step": 12.0},
        ]

    profiles = list(profiles)
    if rate_cfg.get("fine_search", True):
        profiles.extend([
            {"hot_ratio": 0.055, "hot_quant_step": 2.0, "cold_bits": 4, "cold_quant_step": 7.5},
            {"hot_ratio": 0.050, "hot_quant_step": 2.0, "cold_bits": 4, "cold_quant_step": 8.5},
            {"hot_ratio": 0.045, "hot_quant_step": 2.25, "cold_bits": 4, "cold_quant_step": 9.5},
            {"hot_ratio": 0.040, "hot_quant_step": 2.5, "cold_bits": 4, "cold_quant_step": 10.5},
            {"hot_ratio": 0.035, "hot_quant_step": 2.75, "cold_bits": 4, "cold_quant_step": 11.5},
            {"hot_ratio": 0.030, "hot_quant_step": 3.0, "cold_bits": 4, "cold_quant_step": 12.5},
        ])
        for i in range(50, 34, -1):
            hot_ratio = i / 1000.0
            t = (0.050 - hot_ratio) / (0.050 - 0.035)
            cold_step = 8.0 + 3.0 * max(0.0, min(1.0, t))
            if hot_ratio >= 0.046:
                hot_step = 2.0
            elif hot_ratio >= 0.040:
                hot_step = 2.5
            else:
                hot_step = 3.0
            profiles.append({
                "hot_ratio": round(hot_ratio, 3),
                "hot_quant_step": hot_step,
                "cold_bits": 2,
                "cold_quant_step": round(cold_step, 2),
            })

    candidates = [base]
    for profile in profiles:
        candidates.append(replace(base, **profile))
    unique = []
    seen = set()
    for item in candidates:
        key = (
            item.hot_bits,
            item.cold_bits,
            item.chroma_bits,
            item.hot_threshold,
            item.hot_ratio,
            item.hot_quant_step,
            item.cold_quant_step,
            item.chroma_quant_step,
            item.entropy_codec,
            item.entropy_level,
            item.zlib_level,
            item.layered_streams,
            item.base_symbol_mode,
        )
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def channel_scheme(config: dict[str, Any], override: str | None) -> str:
    if override is not None:
        return override
    ch_cfg = config.get("channel_coding", {})
    if not ch_cfg.get("enabled", True):
        return "none"
    return ch_cfg.get("scheme", "hamming12_8")
