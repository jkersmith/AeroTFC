"""Versioned coder-aligned rate: exact hard Z forward and identity Z derivative.\n\nThe reference module is imported unchanged; only this local rate function differs.\n"""
from compress_connect.compression import conditional_rans as _reference
# Preserve all reference CDF helpers and constants without mutating their module.
globals().update({key:value for key,value in vars(_reference).items() if not key.startswith("__")})

def rate_bits(
    entropy_model: torch.nn.Module,
    y: torch.Tensor,
    y_hat: torch.Tensor,
    config: NonUniformQuantizationConfig,
    hot_mask: torch.Tensor,
    exact_forward: bool = True,
) -> dict[str, torch.Tensor]:
    """Coder-aligned differentiable rate for unified task quantization."""
    config.validate()
    b, channels, h, w = y.shape
    if hot_mask.dim() == 3:
        hot_mask = hot_mask.unsqueeze(1)
    if hot_mask.shape[-2:] != (h, w):
        hot_mask = torch.nn.functional.interpolate(
            hot_mask.float(), size=(h, w), mode="nearest"
        )
    if hot_mask.shape != (b, 1, h, w):
        raise ValueError("hot mask must have shape [B, 1, H, W]")
    mask = (hot_mask >= 0.5).expand(b, channels, h, w)
    spatial_steps = torch.where(
        mask,
        y.new_tensor(float(config.hot_quant_step)),
        y.new_tensor(float(config.cold_quant_step)),
    )
    steps = _channel_quant_steps(entropy_model, spatial_steps)

    dither_enabled, dither_phases, dither_seed = _dither_parameters(
        entropy_model
    )
    mean_centered = _mean_centered_quantization(entropy_model)
    z_dither_seed = int(
        getattr(entropy_model, "z_dither_seed", dither_seed + 104_729)
    )
    z = _hyper_analysis(entropy_model, y)
    z_steps = _z_quant_steps(entropy_model, z)
    implicit = int(getattr(entropy_model, 'side_mode', 1)) in (2, 4)
    if implicit:
        z_hat = z
    else:
        z_phase_indexes = None
        if dither_enabled:
            z_integer, _, z_phase_indexes = dithered_symbols(
                z.float(),
                z_steps,
                phases=dither_phases,
                seed=z_dither_seed,
            )
            z_integer = z_integer.clamp(Z_MIN, Z_MAX)
            z_offsets, _ = deterministic_dither(
                z.shape,
                phases=dither_phases,
                seed=z_dither_seed,
                device=z.device,
                dtype=torch.float32,
            )
            z_deployment_hat = (z_integer.float() + z_offsets) * z_steps
        else:
            z_integer = torch.round(z / z_steps).clamp(Z_MIN, Z_MAX)
            z_deployment_hat = z_integer.float() * z_steps
        if (
            entropy_model.training
            and torch.is_grad_enabled()
            and bool(getattr(entropy_model, "soft_quantizer_enabled", False))
        ):
            amplitude = float(
                getattr(entropy_model, "noise_amplitude", z.new_tensor(1.0)).item()
            )
            z_hat = (
                z
                + torch.empty_like(z).uniform_(-0.5, 0.5)
                * z_steps
                * amplitude
            )
        else:
            z_hat = z_deployment_hat + (z - z.detach())
    scales, means = _hyper_parameters(entropy_model, z_hat, (h, w))

    phase_indexes = None
    if dither_enabled:
        symbols, _, phase_indexes = dithered_symbols(
            y.float() - means if mean_centered else y.float(),
            steps,
            phases=dither_phases,
            seed=dither_seed,
        )
        centers = torch.zeros_like(symbols) if mean_centered else torch.round(
            means / steps
        )
    else:
        symbols = torch.round(
            (y.float() - means if mean_centered else y.float()) / steps
        )
        centers = torch.zeros_like(symbols) if mean_centered else torch.round(
            means / steps
        )
    if config.base_symbol_mode == "bounded":
        hot_lo, hot_hi = _signed_bounds(config.hot_bits)
        cold_lo, cold_hi = _signed_bounds(config.cold_bits)
        lows = torch.where(mask, hot_lo, cold_lo)
        highs = torch.where(mask, hot_hi, cold_hi)
        symbols = symbols.clamp(lows, highs)
        centers = centers.clamp(hot_lo, hot_hi)
    residual_values = symbols.to(torch.long) - centers.to(torch.long)
    model_indexes = _scale_indexes_torch(scales / steps)
    phase_count = dither_phases if dither_enabled else 1
    if dither_enabled:
        assert phase_indexes is not None
        model_indexes = model_indexes * dither_phases + phase_indexes
    if config.rans_compact_alphabet:
        residual_indexes = _compact_symbol_indexes_torch(
            residual_values, config.rans_y_core_radius
        )
        frequency_bank = _gaussian_compact_frequencies_torch(
            y.device, config.rans_y_core_radius, phase_count
        )
        with torch.no_grad():
            escaped = residual_values[
                residual_values.abs() > config.rans_y_core_radius
            ].detach().cpu().numpy()
            y_escape_bits = y.new_tensor(
                8.0 * len(_encode_signed_varints(escaped))
            )
    else:
        residual_indexes = residual_values - Y_RESIDUAL_MIN
        if (
            residual_indexes.min() < 0
            or residual_indexes.max() >= Y_SYMBOLS
        ):
            raise ValueError(
                "conditional residual is outside the rANS alphabet; increase "
                "the quantization step or constrain the latent transform"
            )
        frequency_bank = (
            _gaussian_dither_frequencies_torch(y.device, dither_phases)
            if dither_enabled
            else _gaussian_frequencies_torch(y.device)
        )
        y_escape_bits = y.new_zeros(())
    exact_y_frequencies = frequency_bank[
        model_indexes.reshape(-1), residual_indexes.reshape(-1)
    ].double()
    exact_y_bit_map = -torch.log2(
        exact_y_frequencies / RANS_TOTAL
    ).reshape(b, channels, h, w)
    exact_y_channel_bits = exact_y_bit_map.sum(dim=(0, 2, 3)).float()
    exact_y_bits = exact_y_channel_bits.sum() + y_escape_bits

    with torch.autocast(device_type=y.device.type, enabled=False):
        half_step = 0.5 * steps.float()
        upper = (y_hat.float() + half_step - means) / scales
        lower = (y_hat.float() - half_step - means) / scales
        probability = 0.5 * (
            torch.erf(upper / math.sqrt(2.0))
            - torch.erf(lower / math.sqrt(2.0))
        )
        y_proxy_bit_map = -torch.log2(probability.clamp_min(1e-9))
        y_proxy_channel_bits = y_proxy_bit_map.sum(dim=(0, 2, 3))
        y_proxy_bits = y_proxy_channel_bits.sum()
    y_bits = (
        y_proxy_bits + (exact_y_bits - y_proxy_bits.detach())
        if exact_forward else y_proxy_bits
    )
    y_channel_bits = (
        y_proxy_channel_bits
        + (exact_y_channel_bits - y_proxy_channel_bits.detach())
        if exact_forward else y_proxy_channel_bits
    )

    if implicit:
        zero = y.new_zeros(())
        return dict(y_bits=y_bits, z_bits=zero, probability_bits=y_bits,
                    exact_y_bits=exact_y_bits.detach(), y_channel_bits=y_channel_bits,
                    exact_y_channel_bits=exact_y_channel_bits.detach(), exact_z_bits=zero,
                    exact_probability_bits=exact_y_bits.detach(),
                    nonzero_symbol_ratio=residual_values.ne(0).float().mean().detach(),
                    nonzero_symbol_channel_ratio=residual_values.ne(0).float().mean((0,2,3)).detach())

    z_proxy_bits = -torch.log2(
        entropy_model.entropy_bottleneck._likelihood(
            z_hat, quant_steps=z_steps
        )
    ).sum()
    with torch.no_grad():
        if config.rans_compact_alphabet:
            z_phase_count = dither_phases if dither_enabled else 1
            z_frequencies = _factorized_z_dither_frequencies_torch(
                entropy_model.entropy_bottleneck,
                z_phase_count,
                quant_steps=z_steps,
                core_radius=config.rans_z_core_radius,
            )
            base_model_count = z_frequencies.shape[0] // z_phase_count
            if dither_enabled:
                assert z_phase_indexes is not None
                z_models = _z_dither_model_indexes_torch(
                    z_integer.shape,
                    base_model_count,
                    dither_phases,
                    z_phase_indexes,
                    y.device,
                )
            else:
                z_models = _z_model_indexes_torch(
                    z_integer.shape, base_model_count, y.device
                )
            z_symbols = _compact_symbol_indexes_torch(
                z_integer, config.rans_z_core_radius
            ).reshape(-1)
            escaped = z_integer[
                z_integer.abs() > config.rans_z_core_radius
            ].detach().cpu().numpy()
            z_escape_bits = z.new_tensor(
                8.0 * len(_encode_signed_varints(escaped))
            )
        elif dither_enabled:
            assert z_phase_indexes is not None
            z_frequencies = _factorized_z_dither_frequencies_torch(
                entropy_model.entropy_bottleneck,
                dither_phases,
                quant_steps=z_steps,
            )
            base_model_count = z_frequencies.shape[0] // dither_phases
            z_models = _z_dither_model_indexes_torch(
                z_integer.shape,
                base_model_count,
                dither_phases,
                z_phase_indexes,
                y.device,
            )
        else:
            z_frequencies = _factorized_z_frequencies_torch(
                entropy_model.entropy_bottleneck
            )
            z_models = _z_model_indexes_torch(
                z_integer.shape, z_frequencies.shape[0], y.device
            )
        if not config.rans_compact_alphabet:
            z_symbols = (z_integer.to(torch.long) - Z_MIN).reshape(-1)
            z_escape_bits = z.new_zeros(())
        exact_z_bits = -torch.log2(
            z_frequencies[z_models, z_symbols].double() / RANS_TOTAL
        ).sum().float() + z_escape_bits
    z_bits = (
        z_proxy_bits + (exact_z_bits - z_proxy_bits.detach())
        if exact_forward else z_proxy_bits
    )
    return {
        "y_bits": y_bits,
        "z_bits": z_bits,
        "probability_bits": y_bits + z_bits,
        "exact_y_bits": exact_y_bits.detach(),
        "y_channel_bits": y_channel_bits,
        "exact_y_channel_bits": exact_y_channel_bits.detach(),
        "exact_z_bits": exact_z_bits,
        "exact_probability_bits": exact_y_bits.detach() + exact_z_bits,
        "nonzero_symbol_ratio": (
            residual_values.ne(0).float().mean().detach()
        ),
        "nonzero_symbol_channel_ratio": (
            residual_values.ne(0).float().mean(dim=(0, 2, 3)).detach()
        ),
    }

class BudgetedUniformRate:
    @staticmethod
    def rate_bits(entropy_model, y, y_hat, config, exact_forward=True):
        cold_mask = torch.zeros(y.shape[0], 1, *y.shape[-2:], device=y.device, dtype=torch.bool)
        return rate_bits(entropy_model, y, y_hat, config, cold_mask, exact_forward)
