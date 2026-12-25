# Lean mode: design plan

Status: proposal, not implemented.

## Summary

Lean mode keeps only the vertical 25% of each vector in the index (SAQ u4) and re-ranks survivors from the table's QVEC8 column. This removes the horizontal 75% that today duplicates the table. It works well only when each cluster's rows are contiguous in the table, so row groups are written in cluster order at ingest.

The recommended design has three parts:

- **Search:** prune with the index's partial u4 distance, then compute the full distance of survivors from the table with an 8-bit integer kernel. One distance source fills the top-k heap.
- **Ingest:** a DuckIR operator buffers a row group's worth of rows, clusters them, and emits them in cluster order. The index clusters each row group again with the same order-independent clustering and derives each cluster's row range.
- **Per row group:** a row group is lean only if it was written sorted. Other row groups keep full index storage, so trickle inserts and updates degrade gracefully.

Lean mode is opt-in per index, allows one lean index per table, and works alongside ART indexes.

## Search in lean mode

A lean row group answers a query in four steps, and the top-k heap only ever holds full distances computed from the table.

1. **Rank clusters** by centroid distance, as today.
2. **Prune** each probed cluster with the index's u4 partial distance on the first 25% of rotated dimensions, using PDX's existing bound against the current k-th distance.
3. **Fetch survivors** from the table. A cluster is one contiguous row range, so survivors are read with one range scan of the QVEC8 column (about one 256 KB block per cluster at 768 dims), not with per-row fetches.
4. **Re-rank** survivors with the full distance from their QVEC8 codes, and update the heap and threshold.

The index's partial distance and the table's distance are never added together. The table stores unrotated vectors, and the rotation preserves L2 and inner product, so the table's full distance is directly comparable with the query. Cosine needs the query and rows normalized, as today.

Range scans go through DuckDB's scan, so deleted and uncommitted rows are filtered as in a normal scan. This reuses DuckIR's existing handling of rows invisible to the reader.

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
| Vertical 25% of dims, SAQ u4, in PDX layout | row | 96 bytes per row, ~11.8 MB |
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

1. **8-bit QVEC8 kernel.** Done in the QVEC8 PR, with PDX's LVQ8 kernels. Still to measure: recall on SIFT and Cohere against the float re-rank.
2. **Lean search on a hand-sorted table.** Sort a table by a helper that returns each row's cluster (`ORDER BY` within row groups), build the index in lean mode, and search with table re-ranking. Gate: recall and latency within agreed margins of today's u4 and u8 indexes, in memory and out of core.
3. **Ingest operator.** `duckir_cluster_sort` with order-independent clustering shared with the index, plus row-group alignment through the batch insert. Gate: over 95% of rows in their cluster's main run on bulk loads.
4. **Automatic ingest and maintenance.** The optimizer rule, `duckir_vss_reorganize`, the lean/full decision per row group, and tests for inserts, deletes, updates, restart and checkpoints.

## Risks and open questions

- **Vacuum and row ids:** does DuckDB v2.0.1 ever merge or rewrite row groups of a table with indexes, changing row ids? If yes, lean mode needs to detect it per row group.
- **Order-independent clustering:** float summation order may move borderline rows between clusters. How many exceptions this causes decides between it and the cluster-id column.
- **Survivor count:** lean pays per survivor fetched. If u4 pruning on 25% of dimensions leaves too many survivors, fetch cost dominates. Phase 2 measures this.
- **Out of core:** today PDX reads index pages; lean reads table blocks instead. Both go through the buffer manager, but the cache now competes with ordinary table scans.
- **Batch insert conditions:** inserts with `RETURNING`, `ON CONFLICT` or `preserve_insertion_order = false` lose row-group alignment and fall back to exceptions or full storage.
- **Memory on ingest:** each thread buffers one row group (about 96 MB at 768 dims for QVEC8, 4× for FLOAT input) before it can emit.
- **Query quantization error:** a QVEC8 query adds its own 8-bit error. If recall needs it, the re-rank can take the FLOAT query at about 1.5× the kernel cost.
