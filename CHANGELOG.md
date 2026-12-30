## Changelog

All notable changes to this project will be documented in this file.

The format is inspired by [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). See the [Publishing](DEVELOPMENT.md#publishing) section for more details.

<!--

We document changes that affect the user (e.g., no refactors, no tests, no CI).

Types of changes:
- Added for new features.
- Changed for changes in existing functionality.
- Deprecated for soon-to-be removed features.
- Removed for now removed features.
- Fixed for any bug fixes.
- Security in case of vulnerabilities.

-->

### [Unreleased](https://github.com/cwida/DuckIR/compare/v0.4.0...HEAD)

- Added `sort_rows` to cluster incoming vectors for disk locality during INSERT.
- Incorporated a faster FHT rotation for preprocessing. Storage version bump: 9 -> 10 [(#116)](https://github.com/cwida/DuckIR/pull/116).
- Improved clarity of the incompatible index storage version error [(#117)](https://github.com/cwida/DuckIR/pull/117).
- Faster filtered searches: the filter of a row group is prepared up to 4x faster. Storage version bump: 10 -> 11 [(#120)](https://github.com/cwida/DuckIR/pull/120).
- Fixed vector searches returning too few neighbors when a closer row was invisible to the reader [(#122)](https://github.com/cwida/DuckIR/pull/122).
- Improved function documentation and made it accessible via `FROM
  duckdb_functions();` [(#119)](https://github.com/cwida/DuckIR/pull/119).
- [BREAKING CHANGE] Renamed DuckIR settings and hid internal-only settings (see available settings with: `SELECT name,
  value, description FROM duckdb_settings() WHERE name LIKE 'duckir_%';`).
  [(#124)](https://github.com/cwida/DuckIR/pull/124).
- [BREAKING CHANGE] Renamed (`WITH ...`) index option `cluster_sketches` to `enable_cluster_sketches` [(#124)](https://github.com/cwida/DuckIR/pull/124).
- Improved index option and settings validation, improved scope handling (SESSION, GLOBAL) of settings, and polished
  setting documentation. Storage version bump: 11 -> 12. [(#124)](https://github.com/cwida/DuckIR/pull/124).
- u4 indexes rank clusters more accurately and lose less recall to pruning. Storage version bump: 12 -> 13. [(#125)](https://github.com/cwida/DuckIR/pull/125).
- u4 indexes are much more accurate on closed row groups via per-leaf residual encoding.
- u4 searches keep their recall on row groups with many deleted rows.
- Added the `QVEC8(N)` type, which stores embeddings in 1 byte per dimension as a BLOB of its PDX LVQ8 parameters and codes, in columns DuckIR stores uncompressed, with casts from and to `FLOAT[N]`, distance functions that compute on the codes with PDX's kernels, and `DUCKIR_VSS` indexes on `QVEC8(N)` columns. For N a multiple of 32 from 64, vectors are rotated before quantizing, which keeps outlier dimensions from coarsening the codes.
- Added the prototype quantization `'u2'` (on a `QVEC8(N)` column, with cluster paging): a 2-bit SAQ index without cluster sketches that codes a prefix of the dimensions (4 bits on the first quarter of the 64-dimension chunks, 2 on the middle and none on the last quarter) and ranks the rows that survive it on their `QVEC8` values (their records fetched from the table), at about 45% of a u4 index's size. Storage version bump: 13 -> 14.

### [v0.4.0](https://github.com/cwida/DuckIR/compare/v0.3.0...v0.4.0)

> 2026-12-09

- Improved filtered search performance (range predicates benefit most) [(#114)](https://github.com/cwida/DuckIR/pull/114).
- Improved performance of loading a persisted index from remote storage [(#107)](https://github.com/cwida/DuckIR/pull/107).
- Removed `Index Size` from the `EXPLAIN` output of DuckIR's index scans. Use `CALL duckir_vss_index_info();` and `FROM duckdb_memory();` to print (memory-related) index metadata [(#108)](https://github.com/cwida/DuckIR/pull/108).

### [v0.3.0](https://github.com/cwida/DuckIR/compare/v0.2.0...v0.3.0)

> 2026-11-22

- Added support for DuckDB v2.0.1.
- Fixed performance regression introduced by DuckDB v2.0.1's `FLOAT[]` handling [(#104)](https://github.com/cwida/DuckIR/pull/104).
- Changed index seed range to `[-2147483647, 2147483647]` [(#104)](https://github.com/cwida/DuckIR/pull/104).

### [v0.2.0](https://github.com/cwida/DuckIR/compare/v0.1.0...v0.2.0)

> 2026-11-17

- Fixed VSS index creation progress tracking [(#98)](https://github.com/cwida/DuckIR/pull/98).
- Improved filtered search and LATERAL JOIN performance [(#101)](https://github.com/cwida/DuckIR/pull/101).

### [v0.1.0](https://github.com/cwida/DuckIR/releases/tag/v0.1.0)

> 2026-11-11

- Added support for DuckDB v2.0.0.
- Added Alpha version code.
