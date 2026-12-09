"""Public contracts for multi-mode numerical parity auditing and scaling probes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


class ParityCheckError(AssertionError):
    """Raised when strict numerical parity verification fails."""


@dataclass(frozen=True)
class ParityModeDelta:
    """Measured discrepancy between a test execution mode and full-batch reference."""

    mode_name: str
    max_abs_diff: float
    max_rel_diff: float
    digest_matched: bool
    param_vector_diff: float
    passed: bool


@dataclass(frozen=True)
class ParityAuditReport:
    """Aggregate report across single-item, micro-batch, shuffled, and padded parity runs."""

    passed: bool
    reference_digest: str
    total_active: int
    total_masked: int
    max_abs_diff: float
    max_rel_diff: float
    mode_results: Tuple[ParityModeDelta, ...]
    mismatch_details: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class BenchSamplePoint:
    """Single throughput and memory measurement for O(N) scaling verification."""

    item_count: int
    elapsed_ms: float
    items_per_sec: float
    peak_memory_kb: float
    active_count: int


@dataclass(frozen=True)
class ScalingBenchReport:
    """Multi-scale runtime and memory profile across increasing strip telemetry sizes."""

    points: Tuple[BenchSamplePoint, ...]
    elapsed_ratio_last_to_first: float
    size_ratio_last_to_first: float
    linear_scaling_ok: bool
    peak_memory_kb: float


@dataclass(frozen=True)
class QuadrupleLoadGateReport:
    """Resource adjudication when the measurement-point count grows 4x.

    Both elapsed wall-time and tracemalloc peak memory must stay within the configured budget
    (default 5x) even though input size quadruples.
    """

    base_item_count: int
    scaled_item_count: int
    load_multiplier: int
    time_budget_multiplier: float
    memory_budget_multiplier: float
    base_elapsed_ms: float
    scaled_elapsed_ms: float
    elapsed_ratio: float
    base_peak_memory_kb: float
    scaled_peak_memory_kb: float
    memory_ratio: float
    time_within_budget: bool
    memory_within_budget: bool
    passed: bool
