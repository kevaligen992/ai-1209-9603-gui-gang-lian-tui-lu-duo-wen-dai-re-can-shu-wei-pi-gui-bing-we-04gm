"""Unit tests for per-shard envelope persistence and deterministic journal replay in M6."""

import tempfile
import unittest
from pathlib import Path

from anneal_zone_batch.coil_snapshot_wal import CoilSnapshotWalStore
from anneal_zone_batch.furnace_strip_feed import StripTelemetrySample
from anneal_zone_batch.thermal_pad_filter import ThermalPadFilterService
from anneal_zone_batch.zone_heat_reducer import ZoneHeatReducerService


def _samples(coil_id: str, count: int = 9) -> list[StripTelemetrySample]:
    zones = ("heating", "soaking", "slow_cool")
    return [
        StripTelemetrySample(
            coil_id=coil_id,
            pass_seq=0,
            zone_code=zones[i % 3],
            meter_pos_mm=(i + 1) * 100,
            sample_epoch_ms=1000 + i * 10,
            strip_temp_c=830.0 + i,
            heat_flux_kw_m2=40.0 + i,
            strip_tension_mpa=25.0 + 0.3 * i,
            residual_stress_mpa=2.0 + 0.2 * i,
            sample_weight=1.0,
            is_dummy_gap=False,
            recipe_rev=1,
        )
        for i in range(count)
    ]


class TestEnvelopeJournalReplay(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "envelope_journal.sqlite3"
        self.store = CoilSnapshotWalStore(db_path=self.db_path)
        self.pad = ThermalPadFilterService()
        self.reducer = ZoneHeatReducerService()

    def tearDown(self) -> None:
        self.store.close()
        self.tmp_dir.cleanup()

    def _envelope(self, coil_id: str, samples, shard_id: str):
        conditioned, _ = self.pad.condition_batch(samples)
        return self.reducer.reduce_samples(conditioned, shard_id=shard_id, recipe_rev=1)

    def test_envelope_round_trip_and_merged_replay_matches_full(self) -> None:
        full = _samples("SC-ENV", 12)
        env_full = self._envelope("SC-ENV", full, "full")

        env_a = self._envelope("SC-ENV", full[:6], "a")
        env_b = self._envelope("SC-ENV", full[6:], "b")
        from anneal_zone_batch.tension_accum_loop import TensionParameterState

        st = TensionParameterState(recipe_rev=1, step_count=1)
        self.store.commit_coil_shard("SC-ENV", "a", "k-a", 0, st, env_a.reduction_digest, envelope=env_a)
        self.store.commit_coil_shard("SC-ENV", "b", "k-b", 1, st, env_b.reduction_digest, envelope=env_b)

        replayed = self.store.load_committed_envelopes("SC-ENV")
        self.assertEqual(len(replayed), 2)
        rebuilt = self.reducer.merge_envelopes(replayed)
        self.assertEqual(rebuilt.reduction_digest, env_full.reduction_digest)
        self.assertEqual(rebuilt.total_active, env_full.total_active)
        self.assertEqual(sorted(rebuilt.shard_ids), ["a", "b"])
    def test_dedup_receipt_carries_original_recorded_state(self) -> None:
        from anneal_zone_batch.tension_accum_loop import TensionParameterState

        original = TensionParameterState(recipe_rev=1, heating_gain=1.23456, step_count=1)
        r1 = self.store.commit_coil_shard(
            "SC-RCP", "sh", "idem", 0, original, "dig-original",
            envelope=self._envelope("SC-RCP", _samples("SC-RCP", 6), "sh"),
        )
        different = TensionParameterState(recipe_rev=1, heating_gain=9.99, step_count=7)
        r2 = self.store.commit_coil_shard("SC-RCP", "sh", "idem", 0, different, "dig-retry")

        self.assertTrue(r2.deduplicated)
        self.assertIsNotNone(r2.recorded_state)
        self.assertAlmostEqual(r2.recorded_state.heating_gain, 1.23456, places=12)
        self.assertEqual(r2.recorded_digest, "dig-original")
        self.assertEqual(r1.lock_rev, r2.lock_rev)

    def test_load_committed_shards_returns_journaled_detail(self) -> None:
        from anneal_zone_batch.tension_accum_loop import TensionParameterState

        env = self._envelope("SC-JNL", _samples("SC-JNL", 6), "sh")
        self.store.commit_coil_shard(
            "SC-JNL", "sh", "k", 0, TensionParameterState(recipe_rev=1), env.reduction_digest, envelope=env
        )
        shards = self.store.load_committed_shards("SC-JNL")
        self.assertEqual(len(shards), 1)
        self.assertEqual(shards[0].coil_id, "SC-JNL")
        self.assertIsNotNone(shards[0].envelope)
        self.assertEqual(shards[0].envelope.reduction_digest, env.reduction_digest)


if __name__ == "__main__":
    unittest.main()
