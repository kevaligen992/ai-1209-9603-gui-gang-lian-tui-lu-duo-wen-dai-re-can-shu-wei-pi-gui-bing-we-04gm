"""End-to-end acceptance tests for the seven production reporting requirements.

Covers interrupted/resumed shard booking parity, idempotent retry receipts, per-coil
steady-state adjudication under joint furnace co-compute, cross-coil isolation, and the
4x-point / 5x-time-and-memory resource gate.
"""

import unittest

from anneal_zone_batch.anneal_parity_check import generate_coil_telemetry
from anneal_zone_batch.coordinator import AnnealBatchCoordinator
from anneal_zone_batch.furnace_strip_feed.contracts import StripTelemetrySample
from anneal_zone_batch.http_api import AnnealHttpRouter


def _recoil(samples, coil_id, **overrides):
    out = []
    for s in samples:
        payload = {**s.__dict__, "coil_id": coil_id, **overrides}
        out.append(StripTelemetrySample(**payload))
    return out


class TestCoordinatorAcceptance(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = AnnealBatchCoordinator(db_path=":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_resumed_shards_book_identically_to_full_coil_trial(self) -> None:
        records = _recoil(
            generate_coil_telemetry(24, seed=51, recipe_rev=1, dummy_ratio=0.08),
            "COIL-PARITY",
        )
        # Reference: full coil booked in a single transaction.
        ref = AnnealBatchCoordinator(":memory:")
        full = ref.commit_coil_batch("COIL-PARITY", "full", "k-full", 0, records)
        ref.close()

        # Resume scenario: three out-of-order shards committed independently.
        third = len(records) // 3
        chunks = [records[:third], records[third : 2 * third], records[2 * third :]]
        for idx, chunk in enumerate(chunks):
            shuffled = list(reversed(chunk))
            self.coord.commit_coil_batch(
                "COIL-PARITY", f"sh-{idx}", f"k-sh-{idx}", idx, shuffled
            )

        verdict = self.coord.verify_coil_booking_parity("COIL-PARITY", records)
        self.assertTrue(verdict["passed"], msg=verdict)
        self.assertTrue(verdict["digest_matched"])
        self.assertEqual(verdict["journal_digest"], full["reduction_digest"])
        snap = self.coord.wal_store.get_coil_snapshot("COIL-PARITY")
        self.assertIsNotNone(snap)
        for booked, trial in zip(snap.param_state.as_vector(), full["param_vector"]):
            self.assertAlmostEqual(booked, trial, places=12)

    def test_retry_is_applied_once_and_receipt_mirrors_original_booking(self) -> None:
        records = _recoil(
            generate_coil_telemetry(12, seed=53, recipe_rev=1, dummy_ratio=0.0),
            "COIL-IDEM",
        )
        first = self.coord.commit_coil_batch("COIL-IDEM", "sh-1", "idem-only", 0, records)
        snap_after_first = self.coord.wal_store.get_coil_snapshot("COIL-IDEM")

        # A retry with a deliberately different payload must not move the ledger.
        mutated = [
            StripTelemetrySample(**{**s.__dict__, "strip_temp_c": s.strip_temp_c + 25.0})
            for s in records
        ]
        retry = self.coord.commit_coil_batch("COIL-IDEM", "sh-1", "idem-only", 0, mutated)
        snap_after_retry = self.coord.wal_store.get_coil_snapshot("COIL-IDEM")

        self.assertTrue(retry["deduplicated"])
        self.assertEqual(retry["lock_rev"], first["lock_rev"])
        self.assertEqual(snap_after_first.lock_rev, snap_after_retry.lock_rev)
        self.assertEqual(
            retry["reduction_digest"], snap_after_first.reduction_digest
        )
        for a, b in zip(retry["param_vector"], snap_after_first.param_state.as_vector()):
            self.assertAlmostEqual(a, b, places=14)
        # The ledger digest must be the original, not the mutated retry's digest.
        self.assertEqual(snap_after_retry.reduction_digest, snap_after_first.reduction_digest)

    def test_other_coils_cannot_contaminate_steady_state_gate(self) -> None:
        normal = _recoil(
            generate_coil_telemetry(12, seed=61, recipe_rev=1, dummy_ratio=0.0),
            "COIL-NEIGHBOR-A",
        )
        self.coord.commit_coil_batch("COIL-NEIGHBOR-A", "base-a", "ka", 0, normal)

        other = _recoil(
            generate_coil_telemetry(12, seed=67, recipe_rev=1, dummy_ratio=0.0),
            "COIL-NEIGHBOR-B",
        )
        # A hot neighbor coil establishes its own anchor without touching coil A's.
        hot = [
            StripTelemetrySample(**{**s.__dict__, "strip_temp_c": s.strip_temp_c + 80.0})
            for s in other
        ]
        self.coord.commit_coil_batch("COIL-NEIGHBOR-B", "base-b", "kb", 0, hot)

        followup = self.coord.commit_coil_batch(
            "COIL-NEIGHBOR-A", "follow-a", "ka2", 1, normal
        )
        self.assertTrue(followup["committed"])
        self.assertNotIn("drift_rejected", followup)

    def test_co_compute_adjudicates_each_coil_and_only_books_admitted(self) -> None:
        healthy = _recoil(
            generate_coil_telemetry(12, seed=71, recipe_rev=1, dummy_ratio=0.0),
            "COIL-CC-OK",
        )
        normal_hot_coil = _recoil(
            generate_coil_telemetry(12, seed=73, recipe_rev=1, dummy_ratio=0.0),
            "COIL-CC-HOT",
        )
        self.coord.commit_coil_batch("COIL-CC-HOT", "base", "hot-base", 0, normal_hot_coil)
        over_temp = [
            StripTelemetrySample(
                **{
                    **s.__dict__,
                    "strip_temp_c": s.strip_temp_c + 65.0,
                    "meter_pos_mm": s.meter_pos_mm + 9_000_000,
                }
            )
            for s in normal_hot_coil
        ]

        report = self.coord.co_compute_furnace_batch(
            [
                {
                    "coil_id": "COIL-CC-OK",
                    "shard_id": "cc-ok",
                    "idempotency_key": "cc-ok-k",
                    "expected_lock_rev": 0,
                    "records": healthy,
                },
                {
                    "coil_id": "COIL-CC-HOT",
                    "shard_id": "cc-hot",
                    "idempotency_key": "cc-hot-k",
                    "expected_lock_rev": 1,
                    "records": over_temp,
                },
            ]
        )

        self.assertEqual(report["joint_reduction_count"], 2)
        self.assertEqual(report["admitted_coil_ids"], ["COIL-CC-OK"])
        self.assertEqual(report["rejected_coil_count"], 1)
        self.assertEqual(report["rejected_coils"][0]["coil_id"], "COIL-CC-HOT")
        # Rejected coil must not have been booked at all.
        hot_snap = self.coord.wal_store.get_coil_snapshot("COIL-CC-HOT")
        self.assertEqual(hot_snap.lock_rev, 1)
        # The admitted coil's booking still matches its own full-coil trial.
        verdict = self.coord.verify_coil_booking_parity("COIL-CC-OK", healthy)
        self.assertTrue(verdict["passed"])

    def test_co_compute_idempotent_retry_inside_joint_batch(self) -> None:
        records = _recoil(
            generate_coil_telemetry(9, seed=79, recipe_rev=1, dummy_ratio=0.0),
            "COIL-CC-IDEM",
        )
        first = self.coord.co_compute_furnace_batch(
            [
                {
                    "coil_id": "COIL-CC-IDEM",
                    "shard_id": "sh",
                    "idempotency_key": "joint-idem",
                    "expected_lock_rev": 0,
                    "records": records,
                }
            ]
        )
        retry = self.coord.co_compute_furnace_batch(
            [
                {
                    "coil_id": "COIL-CC-IDEM",
                    "shard_id": "sh",
                    "idempotency_key": "joint-idem",
                    "expected_lock_rev": 0,
                    "records": records,
                }
            ]
        )
        self.assertTrue(first["bookings"][0]["committed"])
        self.assertTrue(retry["bookings"][0]["deduplicated"])
        self.assertEqual(
            first["bookings"][0]["lock_rev"], retry["bookings"][0]["lock_rev"]
        )
        self.assertEqual(
            first["bookings"][0]["param_vector"], retry["bookings"][0]["param_vector"]
        )

    def test_quadruple_load_gate_enforces_five_x_budget(self) -> None:
        gate = self.coord.run_resource_gate(base_count=160)
        self.assertEqual(gate["scaled_item_count"], 640)
        self.assertEqual(gate["load_multiplier"], 4)
        self.assertTrue(gate["time_within_budget"])
        self.assertTrue(gate["memory_within_budget"])
        self.assertLessEqual(gate["elapsed_ratio"], 5.0)
        self.assertLessEqual(gate["memory_ratio"], 5.0)
        self.assertTrue(gate["passed"])

    def test_http_routes_expose_co_compute_verify_and_resource_gate(self) -> None:
        router = AnnealHttpRouter(self.coord)
        paths = {item["path"] for item in router.routes_inventory()}
        self.assertIn("/api/v1/furnace/co-compute", paths)
        self.assertIn("/api/v1/coils/verify-parity", paths)
        self.assertIn("/api/v1/resource-gate", paths)

        code, gate = router.dispatch("GET", "/api/v1/resource-gate", {"base_count": 120})
        self.assertEqual(code, 200)
        self.assertTrue(gate["passed"])


if __name__ == "__main__":
    unittest.main()
