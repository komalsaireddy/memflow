"""Isolated analytical memory-fabric simulator. Outputs are estimates, never measurements."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Link:
    bandwidth_bytes_per_second: float
    latency_seconds: float
    capacity_bytes: int

    def __post_init__(self):
        if self.bandwidth_bytes_per_second <= 0 or self.latency_seconds < 0 or self.capacity_bytes < 0:
            raise ValueError("Link bandwidth must be positive and latency/capacity non-negative")


def transfer_estimate(bytes_moved: int, link: Link, concurrent_transfers: int = 1) -> dict:
    if bytes_moved < 0 or concurrent_transfers < 1:
        raise ValueError("bytes_moved must be >= 0 and concurrent_transfers >= 1")
    seconds = link.latency_seconds + bytes_moved * concurrent_transfers / link.bandwidth_bytes_per_second
    return {"label": "SIMULATED", "bytes": bytes_moved, "concurrent_transfers": concurrent_transfers,
            "estimated_seconds": seconds, "fits_capacity": bytes_moved <= link.capacity_bytes,
            "assumptions": "fixed bandwidth and latency; contention is modeled as equal bandwidth sharing"}
