"""End-to-end pipeline coordinator wiring M1-M7 and cross-module recipe rollbacks."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from anneal_zone_batch.anneal_parity_check.service import (
    AnnealParityCheckService,
    generate_coil_telemetry,
)
from anneal_zone_batch.coil_snapshot_wal.contracts import OptimisticLockConflict
from anneal_zone_batch.coil_snapshot_wal.service import CoilSnapshotWalStore
from anneal_zone_batch.furnace_strip_feed.contracts import IntakePolicy, StripTelemetrySample, VALID_ZONES
from anneal_zone_batch.furnace_strip_feed.service import FurnaceStripFeedService
from anneal_zone_batch.strip_bias_fence.contracts import BiasFencePolicy, StaleRecipeFenceError
from anneal_zone_batch.strip_bias_fence.service import StripBiasFenceService
from anneal_zone_batch.tension_accum_loop.contracts import TensionLoopConfig, TensionParameterState
from anneal_zone_batch.tension_accum_loop.service import TensionAccumLoopService
from anneal_zone_batch.thermal_pad_filter.contracts import ThermalScalePolicy
from anneal_zone_batch.thermal_pad_filter.service import ThermalPadFilterService
from anneal_zone_batch.zone_heat_reducer.contracts import ShardReductionEnvelope
from anneal_zone_batch.zone_heat_reducer.service import ZoneHeatReducerService


def load_default_settings(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load default furnace parameters from config/defaults.json when available."""
    candidate = Path(config_path) if config_path else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if candidate.is_file():
        return json.loads(candidate.read_text(encoding="utf-8"))
    return {
        "default_micro_batch_size": 8,
        "dummy_gap_sentinel": -9999.0,
        "min_active_weight": 1e-12,
        "max_gradient_norm": 2.5,
        "thermal_decay_rate": 0.94,
        "step_learning_rate": 0.04,
        "spike_z_limit": 4.5,
        "cross_coil_drift_limit": 18.0,
        "parity_abs_tol": 1e-11,
        "parity_rel_tol": 1e-10,
        "default_recipe_rev": 1,
    }


def _envelope_to_dict(envelope: ShardReductionEnvelope) -> Dict[str, Any]:
    zones: Dict[str, Any] = {}
    for zone in VALID_ZONES:
        st = envelope.zone_stats.get(zone)
        if st is not None:
            zones[zone] = asdict(st)
    return {
        "shard_ids": list(envelope.shard_ids),
        "recipe_rev": envelope.recipe_rev,
        "total_active": envelope.total_active,
        "total_masked": envelope.total_masked,
        "reduction_digest": envelope.reduction_digest,
        "zones": zones,
    }


class AnnealBatchCoordinator:
    """Unified runtime orchestrator for annealing telemetry reduction, commits, and rollbacks."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_path: str | Path | None = None,
    ) -> None:
        self.settings = load_default_settings(config_path)
        self.wal_store = CoilSnapshotWalStore(db_path=db_path)
        active_recipe = self.wal_store.get_active_recipe()
        active_rev = active_recipe.recipe_rev

        self.feed = FurnaceStripFeedService(
            IntakePolicy(
                dummy_sentinel_c=float(self.settings.get("dummy_gap_sentinel", -9999.0)),
                micro_batch_size=int(self.settings.get("default_micro_batch_size", 8)),
            )
        )
        self.pad_filter = ThermalPadFilterService(ThermalScalePolicy.default())
        self.reducer = ZoneHeatReducerService()
        self.tension_loop = TensionAccumLoopService(
            config=TensionLoopConfig(
                learning_rate=float(self.settings.get("step_learning_rate", 0.04)),
                thermal_decay_rate=float(self.settings.get("thermal_decay_rate", 0.94)),
                max_gradient_norm=float(self.settings.get("max_gradient_norm", 2.5)),
            ),
            active_recipe_rev=active_rev,
        )
        self.bias_fence = StripBiasFenceService(
            policy=BiasFencePolicy(
                spike_z_limit=float(self.settings.get("spike_z_limit", 4.5)),
                cross_coil_drift_limit_c=float(self.settings.get("cross_coil_drift_limit", 18.0)),
            ),
            active_recipe_rev=active_rev,
        )
        self.parity = AnnealParityCheckService(self.feed, self.pad_filter, self.reducer)

    def close(self) -> None:
        self.wal_store.close()

    def status_summary(self) -> Dict[str, Any]:
        active = self.wal_store.get_active_recipe()
        param_state = self.tension_loop.get_state(active.recipe_rev)
        return {
            "status": "ok",
            "wal_journal_mode": self.wal_store.journal_mode,
            "active_recipe_rev": active.recipe_rev,
            "retired_revs": list(self.bias_fence.retired_revs),
            "param_step_count": param_state.step_count,
        }

    def reduce_records(
        self,
        records: Iterable[StripTelemetrySample | Mapping[str, object]],
        micro_batch_size: int | None = None,
        cutoff_epoch_ms: int | None = None,
        use_spike_fence: bool = True,
        check_recipe_rev: bool = False,
    ) -> Dict[str, Any]:
        """Ingest, mask, reduce, and summarize telemetry records into steady-state zone stats."""
        batch_sz = micro_batch_size or int(self.settings.get("default_micro_batch_size", 8))
        policy = IntakePolicy(
            cutoff_epoch_ms=cutoff_epoch_ms,
            dummy_sentinel_c=float(self.settings.get("dummy_gap_sentinel", -9999.0)),
            micro_batch_size=batch_sz,
        )
        intake = self.feed.ingest_and_slice(records, policy=policy)
        envelopes: List[ShardReductionEnvelope] = []
        isolated_total = 0
        for sl in intake.slices:
            samples_for_slice = sl.samples
            if use_spike_fence:
                spike_rep = self.bias_fence.isolate_thermocouple_spikes(
                    sl.samples, check_recipe_rev=check_recipe_rev
                )
                samples_for_slice = spike_rep.cleaned_samples
                isolated_total += len(spike_rep.isolated_samples)
            conditioned, _ = self.pad_filter.condition_batch(samples_for_slice)
            envelopes.append(
                self.reducer.reduce_samples(conditioned, shard_id=sl.shard_id, recipe_rev=sl.recipe_rev)
            )
        merged = self.reducer.merge_envelopes(envelopes)
        result = _envelope_to_dict(merged)
        result["slice_count"] = len(intake.slices)
        result["rejected_future_count"] = intake.rejected_future_count
        result["isolated_spike_count"] = isolated_total
        return result

    def _intake_policy(self, cutoff_epoch_ms: int | None = None) -> IntakePolicy:
        return IntakePolicy(
            cutoff_epoch_ms=cutoff_epoch_ms,
            dummy_sentinel_c=float(self.settings.get("dummy_gap_sentinel", -9999.0)),
            micro_batch_size=int(self.settings.get("default_micro_batch_size", 8)),
        )

    def _reduce_shard_to_envelope(
        self,
        records: Iterable[StripTelemetrySample | Mapping[str, object]],
        shard_id: str,
        check_recipe_rev: bool = True,
    ) -> tuple[ShardReductionEnvelope, int]:
        """Run one shard through the spike fence, mask filter, and deterministic reducer."""
        policy = self._intake_policy()
        intake = self.feed.ingest_and_slice(records, policy=policy, shard_prefix=shard_id)
        if not intake.slices:
            raise ValueError("no admitted telemetry slices to commit")

        envelopes: List[ShardReductionEnvelope] = []
        isolated_count = 0
        for sl in intake.slices:
            self.bias_fence.assert_active_recipe(sl.recipe_rev)
            spike_rep = self.bias_fence.isolate_thermocouple_spikes(
                sl.samples, check_recipe_rev=check_recipe_rev
            )
            isolated_count += len(spike_rep.isolated_samples)
            conditioned, _ = self.pad_filter.condition_batch(spike_rep.cleaned_samples)
            envelopes.append(
                self.reducer.reduce_samples(conditioned, shard_id=sl.shard_id, recipe_rev=sl.recipe_rev)
            )
        return self.reducer.merge_envelopes(envelopes), isolated_count

    def _rebuild_coil_state(
        self,
        coil_id: str,
        recipe_rev: int,
        extra_envelopes: Sequence[ShardReductionEnvelope] = (),
        exclude_shard_ids: Sequence[str] = (),
    ) -> tuple[ShardReductionEnvelope, TensionParameterState]:
        """Deterministically rebuild a coil's full-coil envelope and a single tension step.

        All committed shard envelopes are replayed from the WAL and merged associatively with any
        in-flight envelopes, then exactly one gradient step is applied from a clean base state.
        This makes single-coil booking identical to a full-coil trial regardless of how the
        telemetry was split, reordered, or resumed across retries/restarts.
        """
        excluded = set(exclude_shard_ids)
        stored = [
            env
            for env in self.wal_store.load_committed_envelopes(coil_id, max_recipe_rev=recipe_rev)
            if not (env.shard_ids and all(sid in excluded for sid in env.shard_ids))
        ]
        envelopes = stored + [env for env in extra_envelopes if env is not None]
        merged = self.reducer.merge_envelopes(envelopes) if envelopes else ShardReductionEnvelope.empty(recipe_rev)

        loop = TensionAccumLoopService(config=self.tension_loop.config, active_recipe_rev=recipe_rev)
        if envelopes:
            param_state = loop.step_envelopes([merged])
        else:
            param_state = loop.get_state(recipe_rev)
        return merged, param_state

    def commit_coil_batch(
        self,
        coil_id: str,
        shard_id: str,
        idempotency_key: str,
        expected_lock_rev: int,
        records: Iterable[StripTelemetrySample | Mapping[str, object]],
        cutoff_epoch_ms: int | None = None,
    ) -> Dict[str, Any]:
        """Book one coil shard so the resulting coil state equals the full-coil trial."""
        shard_envelope, isolated_count = self._reduce_shard_to_envelope(records, shard_id)

        # Deterministic full-coil rebuild over every committed shard plus this one.
        merged, next_param = self._rebuild_coil_state(
            coil_id, shard_envelope.recipe_rev, extra_envelopes=[shard_envelope]
        )
        prev_param = self.tension_loop.get_state(merged.recipe_rev)
        drift = self.bias_fence.evaluate_drift(
            merged, prev_param_state=prev_param, next_param_state=next_param, coil_id=coil_id
        )
        if not drift.admitted:
            return {
                "committed": False,
                "coil_id": coil_id,
                "shard_id": shard_id,
                "drift_rejected": True,
                "reasons": list(drift.reasons),
            }

        receipt = self.wal_store.commit_coil_shard(
            coil_id=coil_id,
            shard_id=shard_id,
            idempotency_key=idempotency_key,
            expected_lock_rev=expected_lock_rev,
            param_state=next_param,
            reduction_digest=merged.reduction_digest,
            envelope=shard_envelope,
        )
        if receipt.deduplicated:
            # A retry is applied at most once: the receipt mirrors the original journal booking.
            recorded = receipt.recorded_state or next_param
            effective_vector = list(recorded.as_vector())
            effective_digest = receipt.recorded_digest or merged.reduction_digest
        else:
            self.tension_loop.set_state(next_param)
            self.bias_fence.register_baseline(coil_id, merged)
            effective_vector = list(next_param.as_vector())
            effective_digest = merged.reduction_digest
        return {
            "committed": True,
            "coil_id": receipt.coil_id,
            "shard_id": receipt.shard_id,
            "idempotency_key": receipt.idempotency_key,
            "recipe_rev": receipt.recipe_rev,
            "lock_rev": receipt.lock_rev,
            "deduplicated": receipt.deduplicated,
            "isolated_spike_count": isolated_count,
            "reduction_digest": effective_digest,
            "param_vector": effective_vector,
        }

    def retract_coil_shard(self, coil_id: str, shard_id: str, expected_lock_rev: int) -> Dict[str, Any]:
        """Retract a committed shard and rebuild the coil snapshot from the remaining shards."""
        # Rebuild the authoritative state *without* the retracted shard before touching the WAL,
        # so the post-retraction snapshot still equals a full-coil trial over the remaining data.
        active_rev = self.wal_store.get_active_recipe().recipe_rev
        merged, restored_state = self._rebuild_coil_state(
            coil_id, active_rev, exclude_shard_ids=[shard_id]
        )
        receipt = self.wal_store.retract_coil_shard(
            coil_id,
            shard_id,
            expected_lock_rev,
            restored_state_override=restored_state,
            restored_digest_override=merged.reduction_digest,
        )
        self.tension_loop.set_state(receipt.restored_state)
        return {
            "retracted": True,
            "coil_id": receipt.coil_id,
            "shard_id": receipt.shard_id,
            "retracted_keys": list(receipt.retracted_keys),
            "new_lock_rev": receipt.new_lock_rev,
            "restored_param_vector": list(receipt.restored_state.as_vector()),
        }

    def co_compute_furnace_batch(
        self,
        jobs: Sequence[Mapping[str, object]],
    ) -> Dict[str, Any]:
        """Jointly reduce many coils sharing one furnace, then let the system adjudicate each coil.

        Each job is a mapping carrying ``coil_id``, ``shard_id``, ``idempotency_key``,
        ``expected_lock_rev`` and ``records``. The reduction is computed in one joint pass (so it
        keeps up with out-of-furnace booking), but the steady-state gate and the WAL booking are
        strictly per coil: readings from other coils never enter a coil's drift check, and only
        coils that pass their own single-coil parity/gate are booked. A booked coil's value always
        equals its own full-coil trial, and a retried idempotency key is applied at most once.
        """
        if not jobs:
            raise ValueError("co_compute_furnace_batch requires at least one job")

        # Phase 1: joint reduction of every shard, keeping each coil's envelope isolated.
        shard_plans: List[Dict[str, object]] = []
        for job in jobs:
            coil_id = str(job["coil_id"])
            shard_id = str(job["shard_id"])
            envelope, isolated = self._reduce_shard_to_envelope(job["records"], shard_id)
            shard_plans.append(
                {
                    "coil_id": coil_id,
                    "shard_id": shard_id,
                    "idempotency_key": str(job["idempotency_key"]),
                    "expected_lock_rev": int(job.get("expected_lock_rev", 0)),
                    "envelope": envelope,
                    "isolated_spike_count": isolated,
                }
            )

        # Phase 2: per-coil deterministic rebuild + single-coil steady-state adjudication.
        admitted_coils: List[str] = []
        rejected_coils: List[Dict[str, Any]] = []
        bookings: List[Dict[str, Any]] = []
        for plan in shard_plans:
            coil_id = str(plan["coil_id"])
            envelope = plan["envelope"]  # type: ignore[assignment]
            merged, next_param = self._rebuild_coil_state(
                coil_id, envelope.recipe_rev, extra_envelopes=[envelope]
            )
            prev_param = self.tension_loop.get_state(merged.recipe_rev)
            decision = self.bias_fence.evaluate_drift(
                merged,
                prev_param_state=prev_param,
                next_param_state=next_param,
                coil_id=coil_id,
            )
            if not decision.admitted:
                rejected_coils.append(
                    {
                        "coil_id": coil_id,
                        "shard_id": str(plan["shard_id"]),
                        "reasons": list(decision.reasons),
                        "max_temp_drift_c": decision.max_temp_drift_c,
                        "max_stress_drift_mpa": decision.max_stress_drift_mpa,
                    }
                )
                continue
            admitted_coils.append(coil_id)
            bookings.append((plan, merged, next_param))  # type: ignore[arg-type]

        # Phase 3: book only the admitted coils; each WAL commit stays atomic and idempotent.
        booked_results: List[Dict[str, Any]] = []
        for plan, merged, next_param in bookings:
            coil_id = str(plan["coil_id"])
            receipt = self.wal_store.commit_coil_shard(
                coil_id=coil_id,
                shard_id=str(plan["shard_id"]),
                idempotency_key=str(plan["idempotency_key"]),
                expected_lock_rev=int(plan["expected_lock_rev"]),
                param_state=next_param,
                reduction_digest=merged.reduction_digest,
                envelope=plan["envelope"],
            )
            if not receipt.deduplicated:
                self.tension_loop.set_state(next_param)
                self.bias_fence.register_baseline(coil_id, merged)
                recorded_state = next_param
                recorded_digest = merged.reduction_digest
            else:
                recorded_state = receipt.recorded_state or next_param
                recorded_digest = receipt.recorded_digest or merged.reduction_digest
            booked_results.append(
                {
                    "committed": True,
                    "coil_id": receipt.coil_id,
                    "shard_id": receipt.shard_id,
                    "idempotency_key": receipt.idempotency_key,
                    "lock_rev": receipt.lock_rev,
                    "deduplicated": receipt.deduplicated,
                    "isolated_spike_count": int(plan["isolated_spike_count"]),
                    "reduction_digest": recorded_digest,
                    "param_vector": list(recorded_state.as_vector()),
                }
            )

        return {
            "joint_reduction_count": len(shard_plans),
            "admitted_coil_count": len(admitted_coils),
            "rejected_coil_count": len(rejected_coils),
            "admitted_coil_ids": admitted_coils,
            "rejected_coils": rejected_coils,
            "bookings": booked_results,
        }

    def activate_recipe(
        self,
        recipe_rev: int,
        heating_target_c: float = 820.0,
        soaking_target_c: float = 850.0,
        slow_cool_target_c: float = 610.0,
        nominal_tension_mpa: float = 24.0,
    ) -> Dict[str, Any]:
        """Promote a new furnace annealing recipe revision across WAL, fence, and accumulator."""
        rec = self.wal_store.register_recipe(
            recipe_rev=recipe_rev,
            heating_target_c=heating_target_c,
            soaking_target_c=soaking_target_c,
            slow_cool_target_c=slow_cool_target_c,
            nominal_tension_mpa=nominal_tension_mpa,
        )
        self.bias_fence.activate_recipe_rev(recipe_rev)
        self.tension_loop.get_state(recipe_rev)
        return asdict(rec)

    def rollback_recipe(self, target_recipe_rev: int) -> Dict[str, Any]:
        """Roll back recipe revision across WAL store, bias fence, and tension accumulator."""
        wal_receipt = self.wal_store.rollback_recipe(target_recipe_rev)
        fence_rev, retired = self.bias_fence.rollback_fence(target_recipe_rev)
        loop_rev, purged = self.tension_loop.rollback_to_recipe(target_recipe_rev)
        return {
            "target_recipe_rev": target_recipe_rev,
            "wal_rolled_back_revs": list(wal_receipt.rolled_back_revs),
            "retracted_commits": wal_receipt.retracted_commits,
            "affected_coils": list(wal_receipt.affected_coils),
            "fence_active_rev": fence_rev,
            "fence_retired_revs": list(retired),
            "loop_active_rev": loop_rev,
            "loop_purged_revs": list(purged),
        }

    def run_parity_check(self, num_items: int = 36) -> Dict[str, Any]:
        """Execute single/micro/full/shuffled/padded numerical parity verification."""
        samples = generate_coil_telemetry(num_items=num_items, seed=42, recipe_rev=1)
        rep = self.parity.verify_multi_mode_parity(
            samples,
            abs_tol=float(self.settings.get("parity_abs_tol", 1e-11)),
            rel_tol=float(self.settings.get("parity_rel_tol", 1e-10)),
        )
        return {
            "passed": rep.passed,
            "reference_digest": rep.reference_digest,
            "total_active": rep.total_active,
            "total_masked": rep.total_masked,
            "max_abs_diff": rep.max_abs_diff,
            "max_rel_diff": rep.max_rel_diff,
            "modes": [asdict(m) for m in rep.mode_results],
            "mismatch_details": list(rep.mismatch_details),
        }

    def run_resource_gate(self, base_count: int = 300) -> Dict[str, Any]:
        """Adjudicate the 4x measurement-point load against the 5x time/memory budget."""
        report = self.parity.run_quadruple_load_gate(base_count=base_count)
        return asdict(report)

    def verify_coil_booking_parity(
        self,
        coil_id: str,
        full_coil_records: Iterable[StripTelemetrySample | Mapping[str, object]],
    ) -> Dict[str, Any]:
        """Adjudicate whether a coil's journaled booking equals its full-coil trial."""
        abs_tol = float(self.settings.get("parity_abs_tol", 1e-11))

        # Reference: full-coil trial reduced and stepped exactly once from a clean base.
        ref_envelope, _ = self._reduce_shard_to_envelope(full_coil_records, "trial-full")
        recipe_rev = ref_envelope.recipe_rev
        trial_loop = TensionAccumLoopService(config=self.tension_loop.config, active_recipe_rev=recipe_rev)
        trial_state = trial_loop.step_envelopes([ref_envelope])

        # Journaled booking rebuilt deterministically from every committed shard.
        stored_envelopes = self.wal_store.load_committed_envelopes(coil_id, max_recipe_rev=recipe_rev)
        if not stored_envelopes:
            return {
                "coil_id": coil_id,
                "passed": False,
                "reason": "no_committed_shards",
                "reference_digest": ref_envelope.reduction_digest,
                "journal_digest": "",
            }
        journal_envelope = self.reducer.merge_envelopes(stored_envelopes)
        journal_loop = TensionAccumLoopService(config=self.tension_loop.config, active_recipe_rev=recipe_rev)
        journal_state = journal_loop.step_envelopes([journal_envelope])

        ref_vec = trial_state.as_vector()
        journal_vec = journal_state.as_vector()
        max_param_diff = max((abs(a - b) for a, b in zip(ref_vec, journal_vec)), default=0.0)
        digest_matched = ref_envelope.reduction_digest == journal_envelope.reduction_digest
        passed = digest_matched and max_param_diff <= abs_tol
        return {
            "coil_id": coil_id,
            "passed": passed,
            "reference_digest": ref_envelope.reduction_digest,
            "journal_digest": journal_envelope.reduction_digest,
            "digest_matched": digest_matched,
            "max_param_vector_diff": max_param_diff,
            "journal_shard_ids": list(journal_envelope.shard_ids),
            "active_count": journal_envelope.total_active,
        }

    def run_fault_replay(self) -> Dict[str, Any]:
        """Replay deterministic edge/fault scenarios and verify recovery invariants."""
        checks: Dict[str, bool] = {}

        # 1. Parity across modes + large offset 1e9 cancellation guard
        offset_samples = generate_coil_telemetry(24, seed=7, recipe_rev=1, temp_offset_c=1e9)
        offset_parity = self.parity.verify_multi_mode_parity(offset_samples, micro_batch_sizes=(1, 4))
        checks["large_offset_parity"] = offset_parity.passed

        # 2. Optimistic lock conflict + idempotency + late-shard retraction
        coil_data = generate_coil_telemetry(12, seed=11, recipe_rev=1, dummy_ratio=0.0)
        c1 = self.commit_coil_batch("COIL-REPLAY-1", "sh-a", "idem-1", 0, coil_data)
        c1_dup = self.commit_coil_batch("COIL-REPLAY-1", "sh-a", "idem-1", 0, coil_data)
        checks["idempotency_dedup"] = bool(c1_dup["deduplicated"] and c1_dup["lock_rev"] == c1["lock_rev"])

        conflict_caught = False
        try:
            self.commit_coil_batch("COIL-REPLAY-1", "sh-b", "idem-2", 0, coil_data)
        except OptimisticLockConflict:
            conflict_caught = True
        checks["optimistic_lock_conflict"] = conflict_caught

        ret = self.retract_coil_shard("COIL-REPLAY-1", "sh-a", expected_lock_rev=1)
        checks["late_shard_retraction"] = ret["new_lock_rev"] == 2

        # 3. Cross-module recipe promotion + rollback + stale rejection
        self.activate_recipe(2, heating_target_c=830.0)
        coil_v2 = generate_coil_telemetry(9, seed=19, recipe_rev=2, dummy_ratio=0.0)
        self.commit_coil_batch("COIL-REPLAY-2", "sh-v2", "idem-v2", 0, coil_v2)
        rb = self.rollback_recipe(1)
        stale_blocked = False
        try:
            self.commit_coil_batch("COIL-REPLAY-2", "sh-v2-late", "idem-v2-late", 2, coil_v2)
        except StaleRecipeFenceError:
            stale_blocked = True
        checks["cross_module_rollback_and_stale_block"] = (
            rb["target_recipe_rev"] == 1 and 2 in rb["loop_purged_revs"] and stale_blocked
        )

        # 4. Future-window leakage rejection
        future_res = self.reduce_records(
            coil_data,
            cutoff_epoch_ms=1_700_000_000_500,
        )
        checks["future_window_guard"] = future_res["rejected_future_count"] > 0

        # 5. Interrupted/resumed sharded booking must equal the full-coil trial (single-coil parity)
        resume_records = [
            StripTelemetrySample(**{**s.__dict__, "coil_id": "COIL-RESUME"})
            for s in generate_coil_telemetry(20, seed=23, recipe_rev=1, dummy_ratio=0.05)
        ]
        half = len(resume_records) // 2
        part_a, part_b = resume_records[:half], resume_records[half:]
        shuffled_b = list(reversed(part_b))
        self.commit_coil_batch("COIL-RESUME", "resume-a", "resume-k1", 0, part_a)
        self.commit_coil_batch("COIL-RESUME", "resume-b", "resume-k2", 1, shuffled_b)
        resume_verdict = self.verify_coil_booking_parity("COIL-RESUME", resume_records)
        checks["resume_equals_full_coil_trial"] = bool(
            resume_verdict["passed"] and resume_verdict["digest_matched"]
        )

        # 6. A retried booking is applied once and its receipt mirrors the original journal entry
        retry = self.commit_coil_batch("COIL-RESUME", "resume-b", "resume-k2", 1, shuffled_b)
        prior = self.wal_store.get_coil_snapshot("COIL-RESUME")
        checks["retry_receipt_matches_original_booking"] = bool(
            retry["deduplicated"]
            and prior is not None
            and all(abs(a - b) <= 1e-12 for a, b in zip(retry["param_vector"], prior.param_state.as_vector()))
            and retry["reduction_digest"] == prior.reduction_digest
        )

        # 7. Joint furnace co-compute adjudicates each coil independently; a drifting coil is
        #    rejected while a healthy coil passes, and other coils never contaminate the gate.
        healthy = [
            StripTelemetrySample(**{**s.__dict__, "coil_id": "COIL-JOINT-OK"})
            for s in generate_coil_telemetry(12, seed=31, recipe_rev=1, dummy_ratio=0.0)
        ]
        self.commit_coil_batch("COIL-JOINT-OK", "base-ok", "joint-base-ok", 0, healthy)
        # Establish a normal baseline for a second coil, then push an over-temperature shard.
        normal_b = [
            StripTelemetrySample(**{**s.__dict__, "coil_id": "COIL-JOINT-HOT"})
            for s in generate_coil_telemetry(12, seed=37, recipe_rev=1, dummy_ratio=0.0)
        ]
        self.commit_coil_batch("COIL-JOINT-HOT", "base-hot", "joint-base-hot", 0, normal_b)
        hot_b = [
            StripTelemetrySample(
                **{
                    **s.__dict__,
                    "coil_id": "COIL-JOINT-HOT",
                    "strip_temp_c": s.strip_temp_c + 60.0,
                    "meter_pos_mm": s.meter_pos_mm + 5_000_000,
                }
            )
            for s in normal_b
        ]
        joint = self.co_compute_furnace_batch(
            [
                {
                    "coil_id": "COIL-JOINT-OK",
                    "shard_id": "joint-ok-2",
                    "idempotency_key": "joint-ok-k2",
                    "expected_lock_rev": 1,
                    "records": healthy,
                },
                {
                    "coil_id": "COIL-JOINT-HOT",
                    "shard_id": "joint-hot-2",
                    "idempotency_key": "joint-hot-k2",
                    "expected_lock_rev": 1,
                    "records": hot_b,
                },
            ]
        )
        admitted = set(joint["admitted_coil_ids"])
        rejected_ids = {item["coil_id"] for item in joint["rejected_coils"]}
        checks["co_compute_adjudicates_per_coil"] = (
            "COIL-JOINT-OK" in admitted
            and "COIL-JOINT-HOT" in rejected_ids
            and joint["admitted_coil_count"] == 1
            and joint["rejected_coil_count"] == 1
        )

        # 8. The 4x-point load stays inside the 5x elapsed-time and peak-memory budget.
        gate = self.run_resource_gate(base_count=240)
        checks["quadruple_load_within_five_x_budget"] = bool(
            gate["passed"] and gate["time_within_budget"] and gate["memory_within_budget"]
        )

        return {
            "all_passed": all(checks.values()),
            "checks": checks,
        }
