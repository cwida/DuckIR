# AGENTS.md

DuckIR is a DuckDB extension. DuckIR builds against the `duckdb` Git submodule. The submodule's pinned commit (tag) determines the DuckDB version (e.g., v2.0.1) that the extension supports. As an example, in this AGENTS.md file, we assume we're targeting v2.0.1.

`CREATE INDEX … USING DUCKIR_VSS (<FLOAT[d] col>)` builds a PDX IVF index
(`f32`, `u8`, or `u4` = SAQ 4-bit); the optimizer answers `ORDER BY array_distance|array_cosine_distance(col, q)
LIMIT k` with it.

- Changing user-visible behaviour: README.md and docs/.
- Machine setup, first builds (`DUCKDB_VERSION=v2.0.1`), releases: DEVELOPMENT.md.
- Changing how DuckIR calls PDX: build/release/_deps/pdx-src/AGENTS.md.
- Code: src/index/vss/. `vss_index.cpp` is the index (commit, sync, checkpoint), `vss_wrapper.hpp` the mirrors,
  `vss_storage.cpp` chains and the cluster cache, `vss_index_options.cpp` `WITH (...)` options, `vss_settings.cpp`
  `duckir_vss_*` settings; `create/` and `search/` are the entry points.

## Commands

Run from the repo root (tests open assets by relative path).

```sh
cmake --build build/release --parallel                     # incremental build, ~1 min (debug: build/debug)
build/release/test/unittest test/sql/<dir>/<name>.test     # one test
build/release/test/unittest "test/sql/*"                   # all tests, ~30 s; a pattern includes .test_slow
build/debug/test/unittest "test/sql/<dir>/*" "~[.]"        # a dir on debug; "~[.]" skips .test_slow
make format-fix && make format-check                       # needs clang-format 11.0.1 exactly, black, cmake-format
PATH="$(brew --prefix llvm@18)/bin:$PATH" make tidy-check  # clang-tidy 18 only (Linux: TIDY_BINARY=...-18)
uv run --no-project --with duckdb==2.0.1 python3 <script>  # scratch Python (wheel must be 2.0.1)
build/release/duckdb                                       # shell with DuckIR linked in
```

## Done when (each run in the foreground)

1. `make format-check` is clean.
2. The release build has no new warnings.
3. All tests pass. New behaviour has a sqllogictest. A bug fix has a regression test, run before the fix: it fails on
   the unfixed code and passes with the fix. Refactors and perf tuning rely on the existing suite. Before creating a new test, ask yourself: does an existing unit test already verify this behavior?
4. Optimizer, operator, or plan changes: the affected test dirs also pass on debug (debug verifies plans).
5. `make tidy-check` is clean: once, at the end; skip it when no C++ changed.
6. This file still matches the code.

## Working agreements

- The user commits and pushes: leave changes in the working tree.
- Before editing, say what changes in which files. New names (symbols, files, settings, EXPLAIN labels): propose 2-3,
  the user picks.
- Minimal, additive changes; no whole-class rewrites unless asked.
- For large or complex changes, suggest how the change can be (optionally) decomposed into multiple commits or PRs, to improve readability for reviewers.
- Debug in scratch Python outside the repo (`allow_unsigned_extensions`, then `LOAD` the built `.duckdb_extension`);
  edit src/ only for the change. Test error paths with unittest: the wheel can't catch a Homebrew-libc++ build's throws.
- `duckdb/`, `extension-ci-tools/`, and `build/*/_deps/` are read-only. PDX changes land in the PDX repo, then a
  `GIT_TAG` bump in CMakeLists.txt; until then, build with `EXT_FLAGS="-DFETCHCONTENT_SOURCE_DIR_PDX=<path>"`.
- A new .cpp goes into `EXTENSION_SOURCES` in src/index/CMakeLists.txt.
- Do it the DuckDB way. Its guidelines: duckdb/CONTRIBUTING.md (C++ Guidelines, Error Handling, Naming Conventions),
  `template <class UPPER_CASE>`. Its machinery before anything hand-rolled: the buffer manager for memory, the task
  scheduler for parallelism (`DuckDBParallelExecutor`), Sink/Source operators and the sync's `TableRangeScanner` and
  `VSSIndex::Sink` for row flows, its exceptions and settings. Deviate only where PDX's interfaces force it.
- Comments: only where a name or the logic isn't self-explanatory; then a short sentence or paragraph (what and/or why). Explanation of the mechanism goes in the PR description or this file.
- Performance: report each number once, naming the bottleneck.
- Benchmarks: how a query vector is sent sets the per-statement overhead (see OPTIMIZATION_GUIDE.md; ARRAY literal ~580 µs, BLOB variable
  ~140 µs). Prefer BLOBs: `duckir_vss_encode_query()` into a `SET VARIABLE` outside the timed part, read with
  `getvariable`, or raw float32 bytes bound to `?`. A scalar subquery as the query vector skips the index.
- DuckDB bumps, only to a version the user names: `scripts/bump-duckdb.py vX.Y.Z --no-commit` (it commits otherwise);
  move the extension-ci-tools pins and revisit `vcpkg_commit` by hand. Then recheck every line of this file against the
  new version: many rules are facts about DuckDB's internals.
- When making changes that affect / are visible to users, document this in the CHANGELOG.md file (probably under the "Unreleased" section) as part of the commit and/or PR. Keep it short and focused; refer to the PR. See that file for additional guidance. Releases are handled manually.
- Keep index options, DuckIR functions, and DuckIR settings up to date (e.g.,
  name, description, validation) when you change their behavior.

## Vocabulary (use it in code, comments, and messages)

- **mirror**: the PDX index of one row group (`PDXRowGroup`). Flat below 2048 rows, IVF after.
- **open / closed row group**: closed once DuckDB appends no more rows to it (`IsClosedRowGroup`); the open one is last.
- **chain**: bytes in segments of the index's `FixedSizeAllocator`: each mirror, the rotation, the u4 SAQ model, and the
  **directory** listing them. A mirror's **home**: its persisted chain, or its temporary chain before a checkpoint.
- **paged**: a mirror with only its resident data (centroids, id maps) on the heap; clusters come via its cluster cache.
- **staged**: committed rows and deletes in the commit inbox. A **sync** (`SyncWithTable`) indexes them; a
  **reconcile** (`ReconcileWithTable`) checks the whole index against the table.
- **retained**: deletes a sync took from the inbox but did not apply, as an active transaction can still see their rows.
- **search lock** (`rwlock`): shared through a **search guard** (`VSSSearchGuard`), exclusive for maintenance.
- **u4 fit**: the SAQ model and rotation that all u4 mirrors share.

## Rules by area

Read an area's rules before changing it: each prevents a crash, a deadlock, or undoing a measured choice. Suggest adjustments if information here or comments have become stale.

### Never invalidate the database

- `Insert` and `Delete` never throw (an exception at commit invalidates the database). Catch, set
  `needs_reconciliation`, and return. Their deletes are logical only and allocate nothing from DuckDB.
- A persisted index's constructor never throws: errors go to `bind_error`, raised by `SyncWithTable`. A throw would fail
  every statement that binds the table. Keep new fallible constructor work inside its `try`.
- Checkpoints handle OOM only on their fallback paths (`PersistDirtyRowGroups`); any other OOM there is fatal.
- A scalar function that throws at run time calls `SetFallible()`; otherwise DuckDB 2.0 reports an INTERNAL error.

### Commits, syncs, and row ids

- The index holds the committed rows, and the deleted ones an active transaction can still see. Search operators fetch
  results with the caller's transaction, which drops rows it can't see: keep that fetch, even for rowid-only queries.
- DML commits never wait for `rwlock` (CREATE and DROP INDEX commits do). Under `commit_staging_lock`, `Insert` stages
  row-id ranges and `Delete` row ids. Both stay idempotent (WAL replays).
- A delete is applied once its commit is below DuckDB's `LowestVisibilityBound` (`ApplyRetainedDeletes`). Until then
  its row stays indexed, and searches of its mirror filter by visibility (`GetVisibleRowIds`), which costs time.
- Sync order: rebuild stale mirrors → reconcile → take the inbox (`TakeStagedChanges`) → apply deletes → index ranges.
  An insert that reuses a row id cancels the older delete of that id.
- Syncs read inserts at the last commit's visibility, deleted rows included. A stale mirror's rebuild reads every row an
  active transaction can see, plus in-flight inserts: `DeleteStaleRowIds` then evicts the staged ids the mirror holds.
- CREATE INDEX joins the table's index list after its scan, so `Finalize` requires a reconcile for concurrent commits.
- Row ids never change, but checkpoints merge delete-free row groups (mirrors go stale and are rebuilt) and drop
  all-deleted ones anywhere (gap kept). Only a dropped trailing row group's ids are reused: `DeleteStaleRowIds` and
  `first_reused_row_id` keep its old mirror's rows from shadowing new ones.
- Non-finite embeddings (`IsFiniteEmbedding`) never reach PDX (k-means crashes). CREATE INDEX rejects them; syncs skip.

### Search lock

- The plan holds only `VSSIndexPlanInfo`, never the index. `ParamsToString` takes no lock.
- One `VSSSearchGuard` per index per query, shared by its operators (`AcquireSearchGuard`); it pins the index, so DROP
  INDEX waits. Take it at the search's first `GetData`/`Sink`/`Execute`, drop it once the row ids are known, and
  declare it first in its state so it is destroyed last.
- Never nest the lock in a query (`HasSearchGuard`), and never take it inside an `IndexEntries()` loop (pin there, lock
  after): a sync holds it and waits for the row group lock; a commit holds that and waits for the index list lock.
- Checkpoints serialize under the index list lock, which a scan with a pushed filter also takes at init. So
  `SerializeToDisk` only tries `rwlock`; if busy, it keeps the persisted directory and chains (mirrors stay dirty).
  That is what lets the filtered LATERAL join hold its guard across scan inits.

### Mirrors and u4

- One rotation and one pruner (`VSSWrapper::pruner`) rotate every query and fetched row (`PreprocessEmbeddings`), so
  swapping them reaches every reader. Add no other copies.
- PDX owns the rotation: `ADSamplingPruner(d, seed)` picks FHT or a dense matrix (platform-dependent).
- u4 needs d >= 64. Mirrors stay Flat until the u4 fit: at CREATE INDEX for >= 2048 rows, else at the first sync that
  builds an IVF mirror. The fit rebuilds the Flats before it swaps, so a throw changes nothing. Only one fit runs at a
  time, never inside CREATE INDEX's concurrent builds.
- `SAQ_PRUNING_SIGNIFICANCE` is 0.01 (PDX's default): the mirrors share one heap; 0.1 lost up to 0.08 recall@10.
- A search encodes its SAQ query once for every mirror.
- PDX's parallel loops run on `DuckDBParallelExecutor` (DuckDB's scheduler); SuperKMeans is serial. Start no threads.

### Row groups and clusters

- Open row groups split clusters above `duckir_vss_max_cluster_size`. Closed ones are built with no limit,
  where PDX splits every full cluster, so `AppendRows` calls `SetMaxClusterSize` before every append.
- Closed is not final: DuckDB appends to it again after a checkpoint drops later row groups, or after a re-ATTACH with
  a larger `ROW_GROUP_SIZE`.
- Clamp n_probe to the largest row group's cluster count (`GetMaxNumClusters`), not to 480: splits grow row groups.
- Cluster sketches are on all IVF mirrors of an index or none (never Flat). `SetClusterSketchCheck` after every build,
  promotion, page, and full load (PDX resets it), never per query (cursors share it).

### Persistence

- A format change bumps `VSS_STORAGE_VERSION`; so does a PDX bump that changes `PDX_SERIALIZATION_VERSION`.
- Segment size = (`GetBlockSize()` − 8) / 2. Block size is 16-256 KiB: never hard-code it.
- `SegmentHandle` never sets dirty: `MarkModified()` on every write and before every `Free`. `UpdateBlockPointers` after
  each flush: a checkpoint can move live segments.
- Read chains through short-lived pins (`VSSBlockChainReader`): DuckDB keeps loaded buffers pinned for the session.
  Register persisted blocks with plain `RegisterBlock(block_id)` (newer DuckDB: tag `BASE_TABLE`, cwida/DuckIR#103).
- Stream chains with `VSSChainOutputStream`/`VSSChainInputStream`: plain std streams turn an OOM into a truncated chain.
- Deletes don't dirty a mirror below `MAX_UNWRITTEN_DELETES_RATIO` (10%): every load reconciles with the table.
- CREATE INDEX writes only an empty directory to the WAL (a full image doubles memory); after a crash, the first sync
  rebuilds.
- `storage_reader` and each `cluster_cache` outlive the indexes pointing to them (declaration order).

### Paging and memory

- PDX and SuperKMeans allocate through `DuckDBMemoryAllocator`; the index reserves the rest it holds. Keep PDX's
  `GetAllocatedSizeInBytes` and `GetSelfManagedMemorySizeInBytes` exact: `memory_limit` sees nothing else.
- Deletes on a paged mirror only tombstone. An append first materializes it, with one `CheckClustersHealth` pass for
  all tombstones (merging per delete was slower).
- The open row group stays on the heap once built or fully loaded; closed ones are paged from their home.
- Eviction order: cold clusters (no queue), hot clusters (3), sketches (2), hot sketches (1), temporary chains (0, last:
  evicting one is a `.tmp` write).
- On OOM, a sync rolls back (rows stay staged, no half-built mirror), except mid-split during an append (known gap).

### Optimizer and operators

- The optimizer runs after DuckDB's built-ins (filter pushdown, RemoveUnusedColumns). Never re-run RemoveUnusedColumns
  after the rewrite: it prunes INDEX_JOIN's rowid child and leaves projection maps stale.
- One static helper per plan-walk step.
- Operators emit explicit `column_bindings`; parents resolve by binding.
- Compressed materialization wraps `col = col` join keys in `__internal_compress_*`/`__internal_decompress_*` or
  `__internal_compressed_materialization_cast` pairs (release: from 1,048,576 build rows; debug: always).
  `TryTraceToTableScan` follows only matched pairs.
- Filtered searches stop at K rows, so their first round scales n_probe by the inverse selectivity, up to 4x
  (`ScaleNProbeBySelectivity`). Unscaled, a 1% filter got SIFT recall@100 0.61.
- INDEX_FILT_SCAN can get a row group's rows in several runs (spilled hash joins, `verify_parallelism`): later runs are
  searched at Finalize.
- The filtered INDEX_JOIN never builds on-the-fly indexes for u4: ADSampling needs a random rotation.
- Hot loops: read `DataChunk::size()` once (a call in v2.0) and keep running state in locals (2-3 ns per row each).
- Keep `VSSIndex::GetStats` and the `duckir_vss_index_info` columns in sync.
- Query BLOBs are raw little-endian float32, size checked exactly. Static builds load `core_functions` before duckir
  (extension_config.cmake order): our BLOB overloads extend `array_distance`.

## Tests

- Header: `# name: <path>`, `# description:` on one line (the formatter mangles more), `# group: [<dir>]`,
  `require parquet` (if reading the asset), `require duckir`.
- Setup: test/assets/sift-128-euclidean-245760.parquet (`id`, `emb`);
  `ATTACH '{TEST_DIR}/<name>.db' AS <name> (ROW_GROUP_SIZE 8192)`, `USE <name>`, `SET checkpoint_threshold = '10GB'`.
- Compare against an unindexed copy (`CREATE TABLE t_bf AS FROM t`) in paired `query … nosort <label>` blocks. u4 also
  varies with thread timing.
- LATERAL: compare with single-query searches (`SET VARIABLE` + `getvariable`), two-way `EXCEPT ALL` count 0.
- Plans: `physical_plan<TAB><REGEX>:.*DUCKIR_VSS_INDEX_SCAN.*` (`.` matches newlines; `<!REGEX>:` negates). For
  parameters, `EXPLAIN (FORMAT json)` anchored on `"DuckIR VSS Index": "<idx>",\s*"Projections": …`.
- `restart` drops `USE`: qualify `db.t`, `CHECKPOINT db`. WAL replay binds no index; DML does. Assert `used_blocks`, not
  `total_blocks`.
- Paging tests compare paged with fully loaded results on the same index state, never across a checkpoint.
- Memory tests: a realistic `memory_limit` (index_build_memory.test: 2 × 122,880 SIFT rows at 256 MB); measure in a
  separate `SET VARIABLE` (DuckDB charges ALLOCATOR for its own operators mid-query).
- Tests that count `cluster_acquires` set `duckir_vss_cluster_sketch_check_mode = 'never'` (skipped clusters aren't
  acquired).
- `.test_slow`: what debug can't afford (tables over 1M rows, dimensions in the thousands).
- Benchmarks (benchmark/vss/, `benchmark_runner` format) need `require core_functions` before `require duckir`.
