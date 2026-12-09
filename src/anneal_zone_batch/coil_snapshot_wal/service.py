"""SQLite WAL snapshot store with BEGIN IMMEDIATE locking, idempotency, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from anneal_zone_batch.strip_bias_fence.contracts import StaleRecipeFenceError
from anneal_zone_batch.tension_accum_loop.contracts import TensionParameterState
from anneal_zone_batch.zone_heat_reducer.contracts import (
    ShardReductionEnvelope,
    ZoneAccumulatorState,
)

from .contracts import (
    AnnealRecipeRecord,
    CoilSnapshotRecord,
    JournaledShard,
    OptimisticLockConflict,
    RecipeNotFoundError,
    RecipeRollbackReceipt,
    WalCommitReceipt,
    WalRetractReceipt,
    WalStoreError,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _serialize_state(state: TensionParameterState) -> str:
    payload = {
        "recipe_rev": state.recipe_rev,
        "heating_gain": state.heating_gain,
        "soaking_trim": state.soaking_trim,
        "slow_cool_tension": state.slow_cool_tension,
        "residual_stress_bias": state.residual_stress_bias,
        "step_count": state.step_count,
        "last_grad_norm": state.last_grad_norm,
        "clipped_steps": state.clipped_steps,
    }
    return json.dumps(payload, sort_keys=True)


def _deserialize_state(payload: str) -> TensionParameterState:
    raw = json.loads(payload)
    return TensionParameterState(
        recipe_rev=int(raw["recipe_rev"]),
        heating_gain=float(raw["heating_gain"]),
        soaking_trim=float(raw["soaking_trim"]),
        slow_cool_tension=float(raw["slow_cool_tension"]),
        residual_stress_bias=float(raw["residual_stress_bias"]),
        step_count=int(raw["step_count"]),
        last_grad_norm=float(raw.get("last_grad_norm", 0.0)),
        clipped_steps=int(raw.get("clipped_steps", 0)),
    )


def _serialize_zone_state(state: ZoneAccumulatorState) -> dict:
    return {
        "zone_code": state.zone_code,
        "active_count": state.active_count,
        "masked_count": state.masked_count,
        "weight_sum": str(state.weight_sum),
        "anchor_temp_c": str(state.anchor_temp_c),
        "temp_m1": str(state.temp_m1),
        "temp_m2": str(state.temp_m2),
        "flux_sum": str(state.flux_sum),
        "flux_sq_sum": str(state.flux_sq_sum),
        "tension_sum": str(state.tension_sum),
        "stress_sum": str(state.stress_sum),
        "has_anchor": bool(state.has_anchor),
    }


def _deserialize_zone_state(raw: dict) -> ZoneAccumulatorState:
    return ZoneAccumulatorState(
        zone_code=str(raw["zone_code"]),
        active_count=int(raw["active_count"]),
        masked_count=int(raw["masked_count"]),
        weight_sum=Decimal(raw["weight_sum"]),
        anchor_temp_c=Decimal(raw["anchor_temp_c"]),
        temp_m1=Decimal(raw["temp_m1"]),
        temp_m2=Decimal(raw["temp_m2"]),
        flux_sum=Decimal(raw["flux_sum"]),
        flux_sq_sum=Decimal(raw["flux_sq_sum"]),
        tension_sum=Decimal(raw["tension_sum"]),
        stress_sum=Decimal(raw["stress_sum"]),
        has_anchor=bool(raw["has_anchor"]),
    )


def serialize_envelope(envelope: ShardReductionEnvelope) -> str:
    """Serialize an associative reduction envelope (Decimal accumulators) to JSON text."""
    payload = {
        "shard_ids": list(envelope.shard_ids),
        "recipe_rev": envelope.recipe_rev,
        "total_active": envelope.total_active,
        "total_masked": envelope.total_masked,
        "reduction_digest": envelope.reduction_digest,
        "zone_states": {
            zone: _serialize_zone_state(state) for zone, state in envelope.zone_states.items()
        },
    }
    return json.dumps(payload, sort_keys=True)


def deserialize_envelope(payload: str) -> ShardReductionEnvelope:
    """Rebuild a reduction envelope from its serialized accumulator snapshot."""
    raw = json.loads(payload)
    zone_states = {
        zone: _deserialize_zone_state(state_raw)
        for zone, state_raw in raw["zone_states"].items()
    }
    return ShardReductionEnvelope(
        shard_ids=tuple(raw["shard_ids"]),
        recipe_rev=int(raw["recipe_rev"]),
        zone_states=zone_states,
        zone_stats={},
        total_active=int(raw.get("total_active", 0)),
        total_masked=int(raw.get("total_masked", 0)),
        reduction_digest=str(raw.get("reduction_digest", "")),
    )


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS anneal_recipes (
    recipe_rev INTEGER PRIMARY KEY,
    heating_target_c REAL NOT NULL,
    soaking_target_c REAL NOT NULL,
    slow_cool_target_c REAL NOT NULL,
    nominal_tension_mpa REAL NOT NULL,
    status TEXT NOT NULL,
    created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS coil_accum_snapshots (
    coil_id TEXT PRIMARY KEY,
    recipe_rev INTEGER NOT NULL,
    lock_rev INTEGER NOT NULL,
    heating_gain REAL NOT NULL,
    soaking_trim REAL NOT NULL,
    slow_cool_tension REAL NOT NULL,
    residual_stress_bias REAL NOT NULL,
    step_count INTEGER NOT NULL,
    reduction_digest TEXT NOT NULL,
    updated_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS commit_journal (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    coil_id TEXT NOT NULL,
    shard_id TEXT NOT NULL,
    recipe_rev INTEGER NOT NULL,
    lock_rev_after INTEGER NOT NULL,
    status TEXT NOT NULL,
    param_json TEXT NOT NULL,
    reduction_digest TEXT NOT NULL,
    envelope_json TEXT NOT NULL DEFAULT '',
    created_at_ms INTEGER NOT NULL
);
"""


def _column_names(cur: sqlite3.Cursor, table: str) -> set[str]:
    return {str(row[1]) for row in cur.execute(f"PRAGMA table_info({table})").fetchall()}


class CoilSnapshotWalStore:
    """Thread-safe SQLite WAL repository for annealing recipes and coil snapshots."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> str:
        with self._lock:
            cur = self._conn.cursor()
            mode_row = cur.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(mode_row[0]).lower() if mode_row else "unknown"
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.executescript(_SCHEMA_SQL)
            # Forward migration for journals created before envelope persistence existed.
            if "envelope_json" not in _column_names(cur, "commit_journal"):
                cur.execute("ALTER TABLE commit_journal ADD COLUMN envelope_json TEXT NOT NULL DEFAULT ''")
            if cur.execute("SELECT COUNT(*) FROM anneal_recipes").fetchone()[0] == 0:
                cur.execute(
                    "INSERT INTO anneal_recipes VALUES (1, 820.0, 850.0, 610.0, 24.0, 'ACTIVE', ?)",
                    (_now_ms(),),
                )
            return mode

    def _active_rev_unlocked(self) -> int:
        row = self._conn.execute(
            "SELECT recipe_rev FROM anneal_recipes WHERE status = 'ACTIVE' ORDER BY recipe_rev DESC LIMIT 1"
        ).fetchone()
        return int(row["recipe_rev"]) if row else 1

    def _upsert_snapshot_unlocked(
        self, coil_id: str, lock_rev: int, state: TensionParameterState, digest: str, now_ms: int
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO coil_accum_snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(coil_id) DO UPDATE SET
                recipe_rev=excluded.recipe_rev, lock_rev=excluded.lock_rev,
                heating_gain=excluded.heating_gain, soaking_trim=excluded.soaking_trim,
                slow_cool_tension=excluded.slow_cool_tension,
                residual_stress_bias=excluded.residual_stress_bias,
                step_count=excluded.step_count, reduction_digest=excluded.reduction_digest,
                updated_at_ms=excluded.updated_at_ms
            """,
            (
                coil_id, state.recipe_rev, lock_rev, state.heating_gain, state.soaking_trim,
                state.slow_cool_tension, state.residual_stress_bias, state.step_count, digest, now_ms,
            ),
        )

    def _restore_from_journal_unlocked(self, coil_id: str, max_recipe_rev: int) -> tuple[TensionParameterState, str]:
        row = self._conn.execute(
            "SELECT param_json, reduction_digest FROM commit_journal "
            "WHERE coil_id = ? AND status = 'COMMITTED' AND recipe_rev <= ? ORDER BY seq_id DESC LIMIT 1",
            (coil_id, max_recipe_rev),
        ).fetchone()
        if row is not None:
            return _deserialize_state(str(row["param_json"])), str(row["reduction_digest"])
        return TensionParameterState(recipe_rev=max_recipe_rev), ""

    def _row_to_journaled_shard(self, row: sqlite3.Row) -> JournaledShard:
        envelope_text = str(row["envelope_json"] or "")
        envelope = deserialize_envelope(envelope_text) if envelope_text else None
        return JournaledShard(
            seq_id=int(row["seq_id"]),
            idempotency_key=str(row["idempotency_key"]),
            coil_id=str(row["coil_id"]),
            shard_id=str(row["shard_id"]),
            recipe_rev=int(row["recipe_rev"]),
            lock_rev_after=int(row["lock_rev_after"]),
            status=str(row["status"]),
            envelope=envelope,
            param_state=_deserialize_state(str(row["param_json"])),
            reduction_digest=str(row["reduction_digest"]),
        )

    def load_committed_shards(
        self,
        coil_id: str,
        max_recipe_rev: Optional[int] = None,
    ) -> Tuple[JournaledShard, ...]:
        """Replay the committed journal for one coil in deterministic append order."""
        with self._lock:
            if max_recipe_rev is None:
                rows = self._conn.execute(
                    "SELECT * FROM commit_journal WHERE coil_id = ? AND status = 'COMMITTED' ORDER BY seq_id ASC",
                    (coil_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM commit_journal WHERE coil_id = ? AND status = 'COMMITTED' "
                    "AND recipe_rev <= ? ORDER BY seq_id ASC",
                    (coil_id, max_recipe_rev),
                ).fetchall()
            return tuple(self._row_to_journaled_shard(row) for row in rows)

    def load_committed_envelopes(
        self,
        coil_id: str,
        max_recipe_rev: Optional[int] = None,
    ) -> Tuple[ShardReductionEnvelope, ...]:
        """Return only the stored reduction envelopes for deterministic full-coil rebuild."""
        shards = self.load_committed_shards(coil_id, max_recipe_rev=max_recipe_rev)
        return tuple(sh.envelope for sh in shards if sh.envelope is not None)

    def get_active_recipe(self) -> AnnealRecipeRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM anneal_recipes WHERE status = 'ACTIVE' ORDER BY recipe_rev DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise WalStoreError("no ACTIVE annealing recipe found")
            return AnnealRecipeRecord(
                recipe_rev=int(row["recipe_rev"]),
                heating_target_c=float(row["heating_target_c"]),
                soaking_target_c=float(row["soaking_target_c"]),
                slow_cool_target_c=float(row["slow_cool_target_c"]),
                nominal_tension_mpa=float(row["nominal_tension_mpa"]),
                status=str(row["status"]),
                created_at_ms=int(row["created_at_ms"]),
            )

    def register_recipe(
        self,
        recipe_rev: int,
        heating_target_c: float = 820.0,
        soaking_target_c: float = 850.0,
        slow_cool_target_c: float = 610.0,
        nominal_tension_mpa: float = 24.0,
    ) -> AnnealRecipeRecord:
        if recipe_rev < 1:
            raise WalStoreError("recipe_rev must be >= 1")
        now = _now_ms()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE anneal_recipes SET status = 'SUPERSEDED' WHERE status = 'ACTIVE' AND recipe_rev < ?",
                    (recipe_rev,),
                )
                self._conn.execute(
                    "INSERT INTO anneal_recipes VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?) "
                    "ON CONFLICT(recipe_rev) DO UPDATE SET heating_target_c=excluded.heating_target_c, "
                    "soaking_target_c=excluded.soaking_target_c, slow_cool_target_c=excluded.slow_cool_target_c, "
                    "nominal_tension_mpa=excluded.nominal_tension_mpa, status='ACTIVE'",
                    (recipe_rev, heating_target_c, soaking_target_c, slow_cool_target_c, nominal_tension_mpa, now),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self.get_active_recipe()

    def get_coil_snapshot(self, coil_id: str) -> Optional[CoilSnapshotRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM coil_accum_snapshots WHERE coil_id = ?", (coil_id,)).fetchone()
            if row is None:
                return None
            state = TensionParameterState(
                recipe_rev=int(row["recipe_rev"]),
                heating_gain=float(row["heating_gain"]),
                soaking_trim=float(row["soaking_trim"]),
                slow_cool_tension=float(row["slow_cool_tension"]),
                residual_stress_bias=float(row["residual_stress_bias"]),
                step_count=int(row["step_count"]),
            )
            return CoilSnapshotRecord(
                coil_id=str(row["coil_id"]),
                recipe_rev=int(row["recipe_rev"]),
                lock_rev=int(row["lock_rev"]),
                param_state=state,
                reduction_digest=str(row["reduction_digest"]),
                updated_at_ms=int(row["updated_at_ms"]),
            )

    def commit_coil_shard(
        self,
        coil_id: str,
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        param_state: TensionParameterState,
        reduction_digest: str,
        envelope: Optional[ShardReductionEnvelope] = None,
    ) -> WalCommitReceipt:
        """Persist coil state atomically under BEGIN IMMEDIATE, idempotency, and optimistic locking."""
        if not idempotency_key.strip():
            raise WalStoreError("idempotency_key must be non-empty")
        now = _now_ms()
        envelope_json = serialize_envelope(envelope) if envelope is not None else ""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM commit_journal WHERE idempotency_key = ?", (idempotency_key,)
                ).fetchone()
                if existing is not None:
                    # Idempotent retry: echo the original booking verbatim, never the retry's values.
                    self._conn.execute("COMMIT")
                    return WalCommitReceipt(
                        coil_id=str(existing["coil_id"]),
                        shard_id=str(existing["shard_id"]),
                        idempotency_key=idempotency_key,
                        recipe_rev=int(existing["recipe_rev"]),
                        lock_rev=int(existing["lock_rev_after"]),
                        deduplicated=True,
                        status=str(existing["status"]),
                        recorded_state=_deserialize_state(str(existing["param_json"])),
                        recorded_digest=str(existing["reduction_digest"]),
                    )

                active_rev = self._active_rev_unlocked()
                if param_state.recipe_rev != active_rev:
                    raise StaleRecipeFenceError(
                        f"WAL commit rejected: recipe_rev={param_state.recipe_rev} != active_rev={active_rev}"
                    )
                snap = self._conn.execute(
                    "SELECT lock_rev FROM coil_accum_snapshots WHERE coil_id = ?", (coil_id,)
                ).fetchone()
                current_lock = int(snap["lock_rev"]) if snap is not None else 0
                if expected_lock_rev != current_lock:
                    raise OptimisticLockConflict(
                        f"coil={coil_id} expected_lock_rev={expected_lock_rev} != current={current_lock}"
                    )

                next_lock = current_lock + 1
                self._upsert_snapshot_unlocked(coil_id, next_lock, param_state, reduction_digest, now)
                self._conn.execute(
                    "INSERT INTO commit_journal (idempotency_key, coil_id, shard_id, recipe_rev, "
                    "lock_rev_after, status, param_json, reduction_digest, envelope_json, created_at_ms) "
                    "VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?)",
                    (
                        idempotency_key, coil_id, shard_id, param_state.recipe_rev,
                        next_lock, _serialize_state(param_state), reduction_digest, envelope_json, now,
                    ),
                )
                self._conn.execute("COMMIT")
                return WalCommitReceipt(
                    coil_id=coil_id, shard_id=shard_id, idempotency_key=idempotency_key,
                    recipe_rev=param_state.recipe_rev, lock_rev=next_lock,
                    deduplicated=False, status="COMMITTED",
                    recorded_state=param_state, recorded_digest=reduction_digest,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_coil_shard(
        self,
        coil_id: str,
        shard_id: str,
        expected_lock_rev: int,
        restored_state_override: Optional[TensionParameterState] = None,
        restored_digest_override: Optional[str] = None,
    ) -> WalRetractReceipt:
        """Retract a late/corrupted shard commit and restore coil snapshot from remaining history."""
        now = _now_ms()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                snap = self._conn.execute(
                    "SELECT lock_rev FROM coil_accum_snapshots WHERE coil_id = ?", (coil_id,)
                ).fetchone()
                if snap is None:
                    raise WalStoreError(f"cannot retract unknown coil_id={coil_id}")
                current_lock = int(snap["lock_rev"])
                if expected_lock_rev != current_lock:
                    raise OptimisticLockConflict(
                        f"retract conflict for {coil_id}: expected={expected_lock_rev}, current={current_lock}"
                    )

                rows = self._conn.execute(
                    "SELECT idempotency_key FROM commit_journal "
                    "WHERE coil_id = ? AND shard_id = ? AND status = 'COMMITTED'",
                    (coil_id, shard_id),
                ).fetchall()
                retracted_keys = tuple(str(r["idempotency_key"]) for r in rows)
                if not retracted_keys:
                    raise WalStoreError(f"no COMMITTED journal rows found for {coil_id}/{shard_id}")

                self._conn.execute(
                    "UPDATE commit_journal SET status = 'RETRACTED' "
                    "WHERE coil_id = ? AND shard_id = ? AND status = 'COMMITTED'",
                    (coil_id, shard_id),
                )
                if restored_state_override is not None and restored_digest_override is not None:
                    restored, digest = restored_state_override, restored_digest_override
                else:
                    restored, digest = self._restore_from_journal_unlocked(
                        coil_id, self._active_rev_unlocked()
                    )
                next_lock = current_lock + 1
                self._upsert_snapshot_unlocked(coil_id, next_lock, restored, digest, now)
                self._conn.execute("COMMIT")
                return WalRetractReceipt(
                    coil_id=coil_id, shard_id=shard_id, retracted_keys=retracted_keys,
                    new_lock_rev=next_lock, restored_state=restored,
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_recipe(self, target_recipe_rev: int) -> RecipeRollbackReceipt:
        """Roll back active recipe revision and isolate invalidated snapshots/commits."""
        now = _now_ms()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if self._conn.execute(
                    "SELECT 1 FROM anneal_recipes WHERE recipe_rev = ?", (target_recipe_rev,)
                ).fetchone() is None:
                    raise RecipeNotFoundError(f"target_recipe_rev={target_recipe_rev} does not exist")

                newer = self._conn.execute(
                    "SELECT recipe_rev FROM anneal_recipes WHERE recipe_rev > ? ORDER BY recipe_rev ASC",
                    (target_recipe_rev,),
                ).fetchall()
                rolled_back_revs = tuple(int(r["recipe_rev"]) for r in newer)

                self._conn.execute("UPDATE anneal_recipes SET status = 'ROLLED_BACK' WHERE recipe_rev > ?", (target_recipe_rev,))
                self._conn.execute("UPDATE anneal_recipes SET status = 'ACTIVE' WHERE recipe_rev = ?", (target_recipe_rev,))
                cur = self._conn.execute(
                    "UPDATE commit_journal SET status = 'RETRACTED' WHERE recipe_rev > ? AND status = 'COMMITTED'",
                    (target_recipe_rev,),
                )
                retracted_count = int(cur.rowcount or 0)

                stale_snaps = self._conn.execute(
                    "SELECT coil_id, lock_rev FROM coil_accum_snapshots WHERE recipe_rev > ?", (target_recipe_rev,)
                ).fetchall()
                affected_coils: List[str] = []
                for snap in stale_snaps:
                    cid = str(snap["coil_id"])
                    affected_coils.append(cid)
                    restored, digest = self._restore_from_journal_unlocked(cid, target_recipe_rev)
                    self._upsert_snapshot_unlocked(cid, int(snap["lock_rev"]) + 1, restored, digest, now)

                self._conn.execute("COMMIT")
                return RecipeRollbackReceipt(
                    target_recipe_rev=target_recipe_rev,
                    rolled_back_revs=rolled_back_revs,
                    retracted_commits=retracted_count,
                    affected_coils=tuple(sorted(affected_coils)),
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
