# Lean mode: design plan

Status: proposal, not implemented.

## Summary

Lean mode keeps no vectors in the index. When a search probes a cluster, PDX asks for the cluster's data through its existing `IClusterSource::Acquire`, as it does today for out-of-core indexes, and DuckIR answers from the table's QVEC8 column instead of from index storage. This removes the copy of the vectors that the index holds today, with no change to PDX.

It works only when each cluster's rows are contiguous in the table, so row groups are written in cluster order at ingest. A cluster of about 256 rows is then about one 256 KB block of codes. Fetching only the rows that survive pruning would save no I/O: survivors are spread over the cluster, so every block of a probed cluster is read either way.

The recommended design has three parts:

- **Search:** PDX's search unchanged. Acquire reads the cluster's row range from the table, converts the QVEC8 rows to the index's u8 encoding and PDX layout, and the existing cluster cache keeps the result.
- **Ingest:** a DuckIR operator buffers a row group's worth of rows, clusters them, and emits them in cluster order. The index clusters each row group again with the same order-independent clustering and derives each cluster's row range.
- **Per row group:** a row group is lean only if it was written sorted. Other row groups keep full index storage, so trickle inserts and updates degrade gracefully.

Lean mode is opt-in per index, allows one lean index per table, and works alongside ART indexes.

## Search in lean mode

1. **Rank clusters** by centroid distance, as today.
2. **Acquire** a probed cluster. On a cache hit, the cluster cache returns its bytes, as today. On a miss, DuckIR reads the cluster's row range of the QVEC8 column with a range scan, so deleted and uncommitted rows are filtered as in a normal scan, and writes the rows in the u8 layout that `SaveClusterData` would have written: the row ids, the 192 vertical dimensions in 4-byte groups, then the horizontal dimensions in 64-byte blocks.
3. **Search** the cluster with PDX's pruning and u8 distances, exactly as today.

**Same rotation.** The index must use QVEC8's rotation. Then a QVEC8 code maps to the index's code with one affine map per row, `round((base + step * c - index_base) * index_scale)`, with no float vector in between. With a different rotation, every row must be decoded, un-rotated, rotated again and quantized. PDX can already take a rotation as packed FHT signs (the `ADSamplingPruner` constructor that `ReadRotation` uses), so DuckIR can give the index QVEC8's signs. This holds where both rotate with FHT: on Apple, PDX uses a dense rotation below 384 dimensions, so smaller indexes would keep full storage.

**Index size.** Per row group: centroids (480 × 768 floats, 1.5 MB, or less quantized), each cluster's row range and the u8 base and scale. Today's u8 index holds 772 bytes per row (codes and row id), 95 MB per full row group at 768 dimensions.

### Measurement: Acquire from a sorted QVEC8 table

Cohere 768-d, 245,760 rows (two row groups, 480 clusters each, about 256 rows per cluster), 100 queries, top-10 recall against exact float. Standalone C++ with PDX's quantizers and SuperKMeans' FHT rotator, and DuckDB 2.0.1 for the table reads.

| u8 index built from | Brute force | n_probe 24 | n_probe 48 |
| --- | --- | --- | --- |
| the floats (today) | 0.987 | 0.932 | 0.969 |
| the QVEC8 rows (lean) | 0.989 | 0.934 | 0.970 |

- **Second rounding:** no recall loss. QVEC8's rotated per-row step (0.9e-3 on average) is finer than the index's global step (1.4e-3 to 1.5e-3).
- **Conversion on a cache miss,** per cluster of 256 rows already in memory: 30 µs to write the PDX layout (mostly reading the 200 KB of codes), plus 7 µs for the affine code map with the same rotation, or plus 680 µs with a different rotation. At n_probe 24 / 48 over two row groups that is 1.8 / 3.6 ms per query with the same rotation, against 0.4 to 0.7 ms for a search on today's u8 index in memory. **On a hit** in the cluster cache, the converted bytes are reused and the search costs what it costs today.
- **Reading the table:** a full single-threaded scan computing distances on all 245,760 QVEC8 rows takes 23 ms (0.09 µs per row, about 24 µs per cluster's worth of rows). 48 range scans of 256 rows through SQL take 40 ms, 0.8 ms each, because each scan of the codes column starts work far before its range. Acquire therefore needs a direct row-range read of the column (DuckDB's `ColumnData` scan from a row offset), not a SQL range scan. This is the main open cost.
- **Unsorted table, or rows appended later:** a cluster's 256 rows then fall in most of the row group's ~360 blocks of codes, so a probe reads nearly the whole row group (the 23 ms scan above for two row groups, on every miss). Such row groups must keep full index storage, which is the per-row-group rule above.
- **Cold reads** (from disk, with an empty buffer pool) are not measured: macOS needs root to drop the page cache.

### Prototype in DuckIR

The `lean` index option (`WITH (lean = true)`, u8 on a rotated QVEC8 column, with `duckir_vss_enable_cluster_paging`) is a prototype of this design:

- The index rotates with QVEC8's FHT signs (`ADSamplingPruner` from packed signs).
- On a cluster cache miss, `VSSClusterCache` reads the cluster's row ids from the index's own storage and fills the codes from the table (`VSSLeanSource::FillCluster`): a committed-snapshot range scan of the QVEC8 column (`TableRangeScanner`), the affine code map, and PDX's compact u8 layout. The u8 base and scale are recomputed per row group from the QVEC8 rows' base and step. Deleted rows are left as zeros: the index already holds them as tombstones.
- The build sees each row group's rows in an order set by their values, so its clustering does not depend on row order. `duckir_lean_cluster_order('idx')` gives each row's position in the index's cluster storage order (PDX's nearest-centroid chain), to sort a table by.
- Storage: when a closed row group's clusters are row ranges of the table (on average at most two ranges per cluster), the index writes it without the clusters' codes: resident data, each cluster's row ids, the sketches, and the u8 base and scale (computed from the rows the index holds, so later deletes cannot change them). A miss then reads only the row ids from the home. Other row groups (unsorted, open, or appended to) keep full storage and read misses from it. A lean row group takes deletes as tombstones and keeps them across checkpoints in its unwritten-delete chain; an append materializes it from the table into a full index.
- Row moves: an UPDATE of the QVEC8 column is a delete and an insert in DuckDB (an indexed column, and a type with an array), so the row gets a new row id in an open row group and its old id is a tombstone; a QVEC8 value never changes in place. An UPDATE of another column is in place and keeps row ids. A checkpoint's vacuum keeps row ids while the table has an index that is not an ART (`VacuumIndexStrategy::KEEP_ROW_IDS`). Fills read with `DeletedScanType::INCLUDE_ALL_DELETED`, so a row deleted after a fill's reader started still gets its codes.
- Not yet: the build does not sort the table itself. The hidden setting `duckir_vss_lean_drop_clusters` makes every paged index drop each cluster on release, to measure misses.

Measured on Cohere 768-d, 245,760 rows (two row groups, 960 clusters), cosine, n_probe 24 (48 clusters probed per query, of which the sketches let about 17.5 be loaded), 100 queries through the index join, one thread, the table and the index in memory. Cold means a fresh process: DuckDB's buffer pool is empty, the OS page cache is not. Per query, best of five runs on a shared machine:

| | Recall | Cold | Warm (cluster cache hits) | Every probe misses |
| --- | --- | --- | --- | --- |
| Today's u8 index on the FLOAT column, paged | 0.907 | 1.2 ms | 0.32 to 0.36 ms | 0.43 to 0.48 ms |
| Lean, table sorted by `duckir_lean_cluster_order` | 0.910 | 1.6 ms | 0.35 to 0.40 ms | 1.83 to 1.95 ms |
| Lean, table in id order (unsorted) | 0.910 | - | - | 98 ms (before the faster fill) |

Index size on disk (DuckDB blocks used by the index):

| | With cluster sketches (default) | Without |
| --- | --- | --- |
| Today's u8 index | 210 MB | 182 MB |
| Lean, sorted table | 30 MB | 2.8 MB |

- Sorting works: rebuilding the lean index on the sorted table gives exactly one row range per cluster (960 ranges for 960 clusters); in id order, 245,150.
- The sketches (14 MB per row group) are most of what a lean index keeps; the resident data is 0.9 MB and the row ids 0.5 MB per row group.
- A fill costs about 80 µs per cluster against about 6 µs to copy a cluster from DuckDB's buffer pool. Converting straight into PDX's layout (no intermediate row-major buffer or 4-byte copies) and not building the QVEC8 rotation for every scanned chunk cut it from about 300 µs.
- Without sketches, recall and warm latency do not change (0.907 and 0.910; 0.33 and 0.35 ms), but every probed cluster is loaded (48 instead of about 17.5 per query): every probe missing costs 0.52 ms for today's u8 index and 4.1 ms for lean. The sketches are worth their 14 MB per row group for lean. What is left is DuckDB's range scan of the struct column (the codes, plus three ALP-RD and one bit-packed field) and the conversion.
- Unsorted row groups cost about 5.6 ms per cluster, since every cluster spans most of the row group: they keep full index storage.

### Earlier variant: keep the vertical part and re-rank survivors

The first prototype kept the u8 index's vertical 25% (192 bytes per row) in the index, pruned with it, and re-ranked survivors from the table. It pruned well (5 to 7% of probed rows survived, with no recall loss against re-ranking every probed row), but it needs a PDX change to stop the search at the switchpoint, and it saves no I/O against fetching whole clusters from a sorted table. The measurements below are from that variant.

### Measurement of the earlier variant

Cohere wikipedia 768-d, the first 245,760 rows (two row groups of 122,880, 480 clusters each), 100 test queries, cosine (normalized, L2), top-10 recall against exact float. A standalone prototype in C++ (not DuckIR): k-means per row group, the vertical part quantized to 8 bits per dimension, survivors re-ranked from QVEC8 rows stored in cluster order.

| Vertical part kept | Pruning | n_probe | Recall | Rows probed | Survivors re-ranked |
| --- | --- | --- | --- | --- | --- |
| none: exact float on all probed rows | - | 24 | 0.941 | 18,891 | - |
| u8, first 25% (192 dims, random rotation) | ADSampling | 24 | 0.931 | 18,891 | 1,373 (7%) |
| SAQ head (64 PCA dims, 51% of the variance) | variance-scaled | 24 | 0.931 | 18,891 | 8,607 (46%) |
| none: exact float on all probed rows | - | 48 | 0.980 | 36,682 | - |
| u8, first 25% | ADSampling | 48 | 0.965 | 36,682 | 1,737 (5%) |
| SAQ head | variance-scaled | 48 | 0.965 | 36,682 | 13,003 (35%) |

- Pruning on the u8 vertical part loses no recall against re-ranking every probed row; the remaining loss against float is QVEC8's own (next point).
- **QVEC8's error on Cohere:** brute-force top-10 recall is 0.980 with a FLOAT query and 0.978 with a QVEC8 query. Cohere rows have outlier dimensions: their 10 extreme values span 77% of a row's range, so the per-row step is about four times coarser than the rest needs. LVQ8 after a random rotation reaches 0.994 (FLOAT query) and 0.996 (LVQ8 query), and per-dimension 8-bit 0.995. A rotated QVEC8 is an open design choice.
- Today's DuckIR indexes on the same data (index join, 100 queries, one thread): u8 0.907 / 0.951 and u4 0.916 / 0.963 recall at n_probe 24 / 48, about 0.4 to 0.7 ms per query. Their clustering differs from the prototype's, so recall compares only loosely.
- Latency of lean search is not measured: the prototype's loops are scalar. A survivor costs about 150 ns to re-rank in memory, so 1,400 to 1,700 survivors add about 0.2 to 0.3 ms per query. Out of core is not measured.

## Distances on QVEC8 (done in the QVEC8 PR)

QVEC8 is PDX's LVQ8 encoding: each row has its own base b (its minimum) and step s (its range / 255), its dequantized squared norm ‖x‖², and the sum of its codes Σc. The QVEC8 distance functions already compute on the codes with PDX's kernels, and lean mode re-ranks with the same code:

```
‖q − x‖² = ‖q‖² + ‖x‖² − 2·q·x
q·x (FLOAT query)                   = b·Σq + s·Σ q_i·c_i                                 PDX float × u8 dot
q·x (QVEC8 query, q_i = b_q + s_q·d_i) = N·b·b_q + b·s_q·Σd + b_q·s·Σc + s·s_q·Σ d_i·c_i   PDX int8 × u8 dot
```

- **Per query:** prepare it once. A QVEC8 query's codes are shifted to d_i − 128 for PDX's int8 kernel, and 128·Σc is added back.
- **Per row:** one SIMD dot product over the codes, then a few scalar operations with b, s, ‖x‖² and Σc, all read from the row.
- **Precision:** with a QVEC8 query the distance is exact on the dequantized query and row, up to float cancellation when the distance is tiny compared with the norms. The only extra error is the query's own 8-bit quantization (top-10 overlap 0.94 with the float query's on hard synthetic data); a FLOAT query avoids it at about 1.5× the cost.
- **Speed** (200k rows × 768 dims, one thread, M2): 16 ms with a QVEC8 query, 23 ms with a FLOAT query, against 170 ms for DuckDB's `array_distance` on FLOAT[768].

## Sorting on ingest

Recommendation: a DuckIR physical operator, `DUCKIR_CLUSTER_SORT`, sits between the INSERT's source and DuckDB's batch insert. It emits each row group's worth of rows as one batch, in cluster order. The index later clusters each row group itself with the same deterministic, order-independent clustering, so it reproduces the operator's clusters without any handoff.

### How the operator works

- It is a sink and source operator like DuckDB's ORDER BY. The sink buffers rows until it holds `row_group_size` rows (122,880 by default).
- For each full buffer it clusters the embedding column, then stably sorts the rows by cluster. Rows within a cluster keep their input order.
- The source emits each sorted buffer under its own batch index. The last, partial buffer is sorted the same way.
- Parallelism: each thread fills and sorts its own buffers, so throughput scales with threads. Batch indexes keep each buffer in one piece.

### Why row groups line up

DuckDB's `PhysicalBatchInsert` collects each batch in its own collection. A batch of 90 to 100% of `row_group_size` rows is "ready to merge" on its own and is written as its own row group (`ReadyToMerge` in `physical_batch_insert.cpp`). A bulk insert also starts new row groups instead of filling the table's last partial one. So one emitted buffer becomes exactly one row group, and its clusters are contiguous.

This needs DuckDB to pick the batch insert: `preserve_insertion_order` on (the default), no `RETURNING`, and no `ON CONFLICT`. Otherwise rows still land sorted, but row group boundaries can cut clusters. The index handles that with exceptions (next section).

### How the index recovers the clusters

- **Recommended, no schema change:** the operator and the index call the same clustering function. Its seeding depends on the vectors, not their order (for example, initial centroids are the rows with the smallest hash of their codes). Run on the sorted row group at sync, it reproduces the operator's assignment. Since QVEC8 codes depend only on their own row (no parameters shared across rows), the operator can cluster on the codes and the index sees the same codes. Float summation order can move a few borderline rows; those become exceptions.
- **Alternative, exact:** the operator also fills a cluster-id column (`USMALLINT`), named in the index options. Sorted, it compresses to a few bytes per cluster with RLE. The index reads its runs and takes each cluster's mean as its centroid. This is simpler and exact, but adds a visible column the user must declare.

### How users get it

1. **Explicit:** `INSERT INTO t SELECT * FROM duckir_cluster_sort((SELECT ...), 'emb')`. The first prototype; no optimizer work.
2. **Automatic:** an optimizer rule puts the operator under any INSERT into a table with a lean index. Same operator, no SQL change for users.
3. **Existing data:** `CALL duckir_vss_reorganize('t')` rewrites the table in cluster order inside one transaction. This changes row ids and row order, so it is an explicit user action. ART indexes are maintained by the delete and insert.

## Index metadata per row group

Each row group records whether it is lean, and a lean row group stores row ranges per cluster plus full storage for its exceptions.

| Item | Per | Size at 768 dims, 122,880 rows, ~120 clusters |
| --- | --- | --- |
| Lean flag and storage version | row group | a few bytes |
| Centroids (rotated, f32) | cluster | ~370 KB |
| Row range [start, end) of the main run | cluster | 16 bytes |
| Vertical 25% of dims, u8, in PDX layout | row | 192 bytes per row, ~23.6 MB |
| Exceptions: row id and full index storage | stray row | as today, per row |

- **Exceptions:** rows of a cluster outside its main run, from boundary cuts or mismatched assignments. They are searched as today, from the index, and merged into the same heap.
- **Lean or not:** at sync, a row group becomes lean if exceptions stay under a threshold (for example 5% of rows). Otherwise it keeps today's full storage. So the index never depends on the sort being perfect.
- **Persistence:** stored with the index's existing per-row-group data. Row ranges are positions within the row group, so they stay valid while DuckDB keeps the row group's rows in place.

## Maintenance

Row ids in a row group never move once written, so lean metadata only has to follow inserts, deletes and updates, all of which DuckIR already tracks.

- **Bulk inserts** through the operator create new sorted row groups, which become lean at their first sync.
- **Small inserts** append to the last row group unsorted. That row group keeps full storage. Once full, it could be rewritten in cluster order by `duckir_vss_reorganize` on that row group only.
- **Deletes** only set version info. Range scans skip deleted rows, and the index's existing delete handling stays as it is.
- **Updates** of the embedding column: DuckDB executes an update of an indexed column as a delete plus an insert, so the new version lands at the end of the table, unsorted. The old row's slot in the range is skipped as deleted.
- **Checkpoints** rewrite segments but keep row positions, so cluster ranges stay valid. Lean mode stores no block ids or offsets.
- **Vacuum:** if DuckDB merges row groups after many deletes, row ids change. Lean mode must either know DuckDB never does this for tables with indexes, or detect the change and rebuild that row group's index. This needs checking in v2.0.1 (see Risks).

## Constraints and opt-in

Lean mode is an index option, `WITH (storage = 'lean')`, and is refused where it cannot hold.

- **One lean index per table.** A table has one row order, so a second lean index (another embedding column) is refused. Other DuckIR indexes on the same table use full storage.
- **Other indexes are allowed.** ART stores row ids, and sorting happens before rows get their ids, so ART indexes rows at their final positions. Only `duckir_vss_reorganize` moves rows, and it does so with deletes and inserts, which maintain ART.
- **Column type:** QVEC8(N) is the intended column (N + 16 bytes per row). FLOAT[N] would also work, with 4× the bytes fetched per survivor and a float kernel.
- **Row order changes on ingest.** Users opt in to a table whose insertion order is cluster order within each row group. The docs must say this plainly.
- **Recall:** final distances come from QVEC8 codes (one base and step per row, over all its dimensions), not the index's per-dimension u8. On embeddings with uneven dimension ranges, this can be coarser than today's u8 re-rank.

## Phases

Each phase ends with a measurement that decides whether the next one is worth building.

1. **QVEC8.** Done in the QVEC8 PR: PDX's LVQ8 encoding after a fixed FHT rotation, with distances on the codes. Brute-force recall on Cohere 0.997 (FLOAT query) and 0.994 (QVEC8 query).
2. **Lean search on a hand-sorted table.** Sort a table by a helper that returns each row's cluster (`ORDER BY` within row groups), build the index in lean mode with QVEC8's rotation, and answer Acquire from the table with a direct row-range read of the QVEC8 column. Gate: recall, and warm and cold latency, within agreed margins of today's u8 index.
3. **Ingest operator.** `duckir_cluster_sort` with order-independent clustering shared with the index, plus row-group alignment through the batch insert. Gate: over 95% of rows in their cluster's main run on bulk loads.
4. **Automatic ingest and maintenance.** The optimizer rule, `duckir_vss_reorganize`, the lean/full decision per row group, and tests for inserts, deletes, updates, restart and checkpoints.

## Risks and open questions

- **Vacuum and row ids:** does DuckDB v2.0.1 ever merge or rewrite row groups of a table with indexes, changing row ids? If yes, lean mode needs to detect it per row group.
- **Order-independent clustering:** float summation order may move borderline rows between clusters. How many exceptions this causes decides between it and the cluster-id column.
- **Survivor count:** lean pays per survivor fetched. On Cohere, u8 pruning on 25% of dimensions leaves 5 to 7% of probed rows (see Measurement); out of core is still to measure.
- **Out of core:** today PDX reads index pages; lean reads table blocks instead. Both go through the buffer manager, but the cache now competes with ordinary table scans.
- **Batch insert conditions:** inserts with `RETURNING`, `ON CONFLICT` or `preserve_insertion_order = false` lose row-group alignment and fall back to exceptions or full storage.
- **Memory on ingest:** each thread buffers one row group (about 96 MB at 768 dims for QVEC8, 4× for FLOAT input) before it can emit.
- **Query quantization error:** a QVEC8 query adds its own 8-bit error. If recall needs it, the re-rank can take the FLOAT query at about 1.5× the kernel cost.
