"""Public contracts for SQLite WAL coil snapshot storage and optimistic locking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from anneal_zone_batch.tension_accum_loop.contracts import TensionParameterState
from anneal_zone_batch.zone_heat_reducer.contracts import ShardReductionEnvelope


class WalStoreError(RuntimeError):
    """Base error for SQLite WAL annealing snapshot operations."""


class OptimisticLockConflict(WalStoreError):
    """Raised when expected_lock_rev does not match current persisted lock_rev."""


class RecipeNotFoundError(WalStoreError):
    """Raised when a target annealing recipe revision does not exist."""


@dataclass(frozen=True)
class AnnealRecipeRecord:
    """Versioned continuous annealing furnace thermal & tension recipe."""

    recipe_rev: int
    heating_target_c: float
    soaking_target_c: float
    slow_cool_target_c: float
    nominal_tension_mpa: float
    status: str
    created_at_ms: int


@dataclass(frozen=True)
class CoilSnapshotRecord:
    """Persisted steady-state coil parameter snapshot with optimistic lock revision."""

    coil_id: str
    recipe_rev: int
    lock_rev: int
    param_state: TensionParameterState
    reduction_digest: str
    updated_at_ms: int


@dataclass(frozen=True)
class WalCommitReceipt:
    """Receipt returned after an atomic or deduplicated WAL shard commit.

    On a deduplicated retry the receipt is rebuilt from the original journal row, so
    ``recorded_state`` / ``recorded_digest`` always reflect the original booking and
    never the recomputed values of the retry attempt.
    """

    coil_id: str
    shard_id: str
    idempotency_key: str
    recipe_rev: int
    lock_rev: int
    deduplicated: bool
    status: str
    recorded_state: Optional[TensionParameterState] = None
    recorded_digest: str = ""


@dataclass(frozen=True)
class JournaledShard:
    """One COMMITTED shard row with its associative reduction envelope for deterministic rebuild."""

    seq_id: int
    idempotency_key: str
    coil_id: str
    shard_id: str
    recipe_rev: int
    lock_rev_after: int
    status: str
    envelope: Optional[ShardReductionEnvelope]
    param_state: TensionParameterState
    reduction_digest: str


@dataclass(frozen=True)
class WalRetractReceipt:
    """Receipt returned after retracting a committed shard and rebuilding snapshot."""

    coil_id: str
    shard_id: str
    retracted_keys: Tuple[str, ...]
    new_lock_rev: int
    restored_state: TensionParameterState


@dataclass(frozen=True)
class RecipeRollbackReceipt:
    """Receipt describing cross-coil WAL state isolation during recipe rollback."""

    target_recipe_rev: int
    rolled_back_revs: Tuple[int, ...]
    retracted_commits: int
    affected_coils: Tuple[str, ...]
