"""System model for task-driven image compression over impaired links.

This module implements the Chapter 3 abstractions used by the paper:

    goodput = B_w * (1 - PER)
    T_E2E = T_comp + S_comp / goodput + T_decomp

The channel is intentionally represented by two macroscopic quantities
instead of exact CSI: effective bandwidth and packet error rate.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChannelState:
    """Black-box wireless channel state.

    Args:
        bandwidth_bps: Effective physical/link bandwidth B_w in bit/s.
        packet_error_rate: Packet error rate PER in [0, 1).
    """

    bandwidth_bps: float
    packet_error_rate: float

    def __post_init__(self) -> None:
        if self.bandwidth_bps <= 0:
            raise ValueError("bandwidth_bps must be positive")
        if not 0.0 <= self.packet_error_rate < 1.0:
            raise ValueError("packet_error_rate must be in [0, 1)")

    @property
    def goodput_bps(self) -> float:
        """Effective payload throughput after packet errors."""
        return self.bandwidth_bps * (1.0 - self.packet_error_rate)


@dataclass(frozen=True)
class TransmissionProfile:
    """End-to-end timing profile for one compressed image."""

    compressed_bytes: int
    compression_time_s: float
    decompression_time_s: float
    channel: ChannelState

    @property
    def payload_bits(self) -> int:
        return int(self.compressed_bytes) * 8

    @property
    def transmission_time_s(self) -> float:
        return self.payload_bits / self.channel.goodput_bps

    @property
    def end_to_end_time_s(self) -> float:
        return (
            self.compression_time_s
            + self.transmission_time_s
            + self.decompression_time_s
        )


def estimate_end_to_end_delay(
    compressed_bytes: int,
    bandwidth_bps: float,
    packet_error_rate: float,
    compression_time_s: float = 0.0,
    decompression_time_s: float = 0.0,
) -> float:
    """Compute the paper's end-to-end latency objective."""
    profile = TransmissionProfile(
        compressed_bytes=compressed_bytes,
        compression_time_s=compression_time_s,
        decompression_time_s=decompression_time_s,
        channel=ChannelState(
            bandwidth_bps=bandwidth_bps,
            packet_error_rate=packet_error_rate,
        ),
    )
    return profile.end_to_end_time_s


def task_utility(
    task_score: float,
    e2e_delay_s: float,
    max_delay_s: float,
    compute_gops: float,
    max_compute_gops: float,
) -> float:
    """Constrained visual-task utility used for experiment ranking.

    The visual task score can be mAP, mIoU, or any [0, 1]-normalized metric.
    Infeasible points receive a zero utility; feasible points keep the task
    score, matching the paper's constrained maximization formulation.
    """
    if e2e_delay_s > max_delay_s:
        return 0.0
    if compute_gops > max_compute_gops:
        return 0.0
    return float(task_score)
