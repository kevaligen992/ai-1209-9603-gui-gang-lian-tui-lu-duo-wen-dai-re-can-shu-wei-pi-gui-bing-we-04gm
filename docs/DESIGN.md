# Architecture & Design: `anneal_zone_batch`

## 1. Directed Acyclic Module Graph

The codebase is organized into 7 physically isolated subpackages under `src/anneal_zone_batch/` plus a thin top-level coordinator, HTTP server, and CLI entrypoint. Cross-module imports strictly obey a cycle-free DAG and enter only through subpackage `__init__.py`, `contracts.py`, or `service.py`:

```
furnace_strip_feed  (M1: intake, future-window gate, padding tags, micro-batch slicing)
        ^
        |
thermal_pad_filter  (M2: dummy zero-masking, shifted centralization, extreme-scale conditioning)
        ^
        |  (also uses M1 contracts)
zone_heat_reducer   (M3: canonical ordering, associative multi-shard reduction, retraction)
        ^
        |
tension_accum_loop  (M4: gradient norm cap, thermal decay, recipe-isolated parameter state)
        ^
        |  (also uses M1, M3 contracts)
strip_bias_fence    (M5: MAD spike isolation, cross-coil drift gate, stale recipe blocking)
        ^
        |  (also uses M4 contracts)
coil_snapshot_wal   (M6: SQLite WAL persistence, optimistic lock, idempotency, rollback)

anneal_parity_check (M7: depends on M1..M5 services for equivalence & O(N) bench probes)
```

`coordinator.py` wires `M1..M7` into an end-to-end pipeline, orchestrates cross-module recipe rollbacks (`M6 -> M5 -> M4`), and exposes unified domain operations to `http_api.py` and `cli.py`.

## 2. Key Design Choices

### 2.1 Zero-Contribution Dummy-Strip Masking

Weld seams and dummy leader strips carry arbitrary placeholder sensor values (or `-9999.0` sentinels). Rather than filtering rows out before alignment—which would break fixed-stride micro-batch indexing—`thermal_pad_filter` attaches an explicit `ConditionedSample` with `mask_flag=0` and zeroes all masked values prior to arithmetic. `zone_heat_reducer` skips `mask_flag == 0` entries in weight sums, moment sums, and active counts, guaranteeing bit-identical outputs regardless of how many dummy slots are padded.

### 2.2 Associative Sharded Reduction & Precision Conditioning

To eliminate batch-size and shard-order drift:
1. Each shard sorts its active samples by `(coil_id, pass_seq, zone_code, meter_pos_mm)`.
2. Within a shard, `Decimal` fixed-precision accumulators (50 significant digits) compute exact weighted sums for heat flux, strip tension, residual stress, and shifted temperature residuals (`T - anchor_c`).
3. Merging two shard summaries shifts second-moment terms via parallel-axis combination around the combined weighted centroid using scaled norms, ensuring shard partition boundaries never alter the final statistics.

### 2.3 Thermocouple Spike Isolation & Gradient Norm Cap

Sudden thermocouple open-circuit glitches produce transient temperature/flux spikes. `strip_bias_fence` computes median and scaled median absolute deviation (MAD) per zone over active samples; samples exceeding `spike_z_limit` are quarantined before gradient accumulation. Subsequently, `tension_accum_loop` caps parameter gradient vectors using max-abs scaled L2 norms so extreme transients cannot destabilize tension trims.

### 2.4 SQLite WAL Optimistic Locking & Rollback Isolation

`coil_snapshot_wal` maintains three normalized tables:
- `anneal_recipes`: revision metadata (`recipe_rev`, `status` in `ACTIVE`/`SUPERSEDED`/`ROLLED_BACK`).
- `coil_accum_snapshots`: current per-coil tension parameters, reduction digest, `recipe_rev`, and monotonic `lock_rev`.
- `commit_journal`: append-only shard commit log keyed by unique `idempotency_key` with `COMMITTED`/`RETRACTED` status. Each row additionally stores `envelope_json`, the serialized associative `ShardReductionEnvelope` (Decimal per-zone accumulators) of that shard. Legacy journals without this column are migrated in place via `ALTER TABLE`.

Every write enters `BEGIN IMMEDIATE`, validates `expected_lock_rev`, checks `idempotency_key`, and verifies `recipe_rev` against the active revision. A rollback transitions target revisions cleanly and triggers `coordinator` to purge/isolate invalidated parameter states in `tension_accum_loop` and tighten the version fence in `strip_bias_fence`.

### 2.5 Deterministic Full-Coil Rebuild (Resume/Reorder Parity)

A sharded commit must book the same value as a single full-coil trial, even across process restarts. Rather than applying one tension step per shard (which compounds thermal decay and breaks parity), the coordinator:
1. Reduces the incoming shard to an associative envelope and persists it on the journal row.
2. Loads every `COMMITTED` envelope for the coil (`load_committed_envelopes`) and merges them with the in-flight envelope through the order-insensitive `merge_envelopes`.
3. Applies exactly one gradient step on the merged full-coil envelope from a clean `TensionAccumLoopService`, so `step_count` and the parameter vector match a one-shot trial regardless of shard count, ordering, or restart.
Retraction rebuilds the same way while excluding the retracted shard, and `verify_coil_booking_parity` compares the rebuilt journal state against an independently computed full-coil trial (digest equality plus parameter-vector tolerance).

### 2.6 Idempotent Receipts Echo the Original Booking

On a duplicate `idempotency_key`, `commit_coil_shard` short-circuits before any accumulator or `lock_rev` mutation and returns a `WalCommitReceipt` whose `recorded_state`/`recorded_digest` are deserialized from the original journal row. A retry therefore executes its side effects at most once and its receipt can never reflect the retry's recomputed values.

### 2.7 Per-Coil Drift Anchors & Joint Co-Compute Adjudication

`strip_bias_fence` stores steady-state anchors in a `(recipe_rev, coil_id)` map instead of one slot per revision, so a hot neighbor coil can never overwrite another coil's baseline and inflate its drift. `coordinator.co_compute_furnace_batch` performs the joint reduction of all coils sharing a furnace in one pass for timeliness, then runs the drift gate and WAL booking per coil; only admitted coils are booked, and the per-coil rebuild of 2.5 guarantees each booked value still equals its own full-coil trial.

### 2.8 4x/5x Resource Gate

`anneal_parity_check.run_quadruple_load_gate` measures the pipeline at `N` and `4N` after warmup, taking the minimum elapsed time and median `tracemalloc` peak across repeats. The single-pass, fixed-memory accumulator design keeps both ratios under the 5x budget; the gate returns explicit `time_within_budget` / `memory_within_budget` flags rather than a loose linearity heuristic.
