# Lean mode

Status: prototype (`WITH (lean = true)`). It needs an unpublished PDX change (below).

## Summary

A lean index is an SAQ (u4) index on a QVEC8(N) column that keeps only the first quarter of the dimensions, in whole SAQ chunks of 64 dimensions: 3 of 12 chunks at 768 dimensions, 4 of 16 at 1024. PDX prunes with them after each chunk, as it does today. The rows that survive the kept chunks are fetched from the table's QVEC8 column, and PDX computes their distances on the QVEC8 codes with its LVQ8 kernel. DuckIR does the fetching and PDX does the distances.

The table does not have to be sorted. Sorting it by cluster makes the survivors of a probe share pages (fewer distinct 256 KB blocks per query), which matters for cold reads.

## Search

1. **Rank clusters** by centroid distance, as today.
2. **Prune** a probed cluster with the stored chunks, in SAQ's own chunk loop with its own bounds (`SAQPrune`). The loop stops at the last stored chunk.
3. **Fetch the survivors** through `IClusterSource::FetchRows(cluster_id, row_ids, count, LVQ8Rows&)`. PDX computes each survivor's distance with `LVQQuantizer<8>::ComputeL2SQ`, the kernel the QVEC8 distance functions use, and merges it into the heap with the merge every other path uses.
4. **Heap not yet full:** every row survives the +inf threshold. PDX then fetches the k rows with the best estimates first, which fills the heap, and keeps only the others below its k-th distance plus the last stored chunk's margin. This halves the rows fetched per query.

The query for the fetched rows is the query in QVEC8's rotation, normalized for cosine. It lives on PDX's shared `SAQQuery` (`SetFetchedRowsQuery`), which DuckIR builds once per query for every row group (`VSSIndex::CreateSAQQuery`), so its sum and squared norm are computed once.

## Reading rows from the table (`VSSLeanSource`)

- **Codes:** DuckDB's `RowGroupCollection::Fetch` of only the struct's codes field (a pushdown extract), with `FORCE_FETCH` as of all committed transactions: deleted rows included, in the order asked. When all rows come back in one fetch of at most 2,048 rows, PDX reads the codes in place.
- **Base, step and squared norm:** fetching them per row decodes a whole ALP-RD vector of each field per row, which was most of the fetch's cost. They are read instead by one scan of the three fields per 2,048 rows (`TableRangeScanner`, deleted rows included), kept in memory (12 bytes per row read), and read again if the table grew past a block's end since.
- **Why this is safe:** a QVEC8 value never changes in place. An UPDATE of it is a delete and an insert, since the type holds an array, and a checkpoint keeps row ids while the table has an index that is not an ART (`VacuumIndexStrategy::KEEP_ROW_IDS`). The index serves every transaction, also those that still see a row another one deleted, and searches apply each reader's snapshot before ranking.

## Storage and maintenance

- A closed row group is written with only its stored chunks (`IPDXIndex::SetSavedSAQChunks`). Open row groups keep full storage.
- A lean row group takes deletes as tombstones and keeps them across checkpoints in its unwritten-delete chain.
- An append to a lean row group rebuilds its index from the table's rows (`RebuildFromTable`), since its home cannot be loaded fully.
- `duckir_lean_cluster_order('idx')` returns each row's position in the index's cluster order, to sort a table by: `CREATE TABLE sorted AS SELECT t.* FROM t JOIN duckir_lean_cluster_order('idx') o ON t.rowid = o.row_id ORDER BY o.sort_key`. The index built on the sorted table clusters differently (the clustering is not deterministic across builds), but the rows of a cluster stay close.
- The hidden setting `duckir_vss_lean_drop_clusters` makes every paged index drop each cluster on release, to measure misses.

## Measurements

Cohere 768-d, 245,760 rows (two row groups, 960 clusters), cosine, n_probe 24, 100 queries through the index join, one thread, table and index in memory. Cold is a fresh process (empty buffer pool, warm OS cache). Default sketch mode.

| | Index size | Recall | Cold | Warm | Every probe misses |
| --- | --- | --- | --- | --- | --- |
| u8 on FLOAT[768] | 210 MB | 0.907 | 1.2 ms | 0.32 ms | 0.42 ms |
| u4 on FLOAT[768] | 127 MB | 0.907 | 1.1 ms | 0.32 ms | 0.39 ms |
| Lean on QVEC8(768) | 78 MB | 0.906 | 1.2 ms | 0.64 ms | 0.66 ms |
| Lean, table sorted by cluster | 78 MB | 0.932 | 1.3 ms | 0.70 ms | 0.70 ms |
| Earlier lean (whole clusters from a sorted table) | 30 MB | 0.910 | 1.6 ms | 0.37 ms | 1.9 ms |

- **Rows fetched:** about 320 per query in 24 fetches. Without the step for a heap that is not yet full, about 500.
- **Distinct 256 KB blocks of codes per query:** 232 on the unsorted table (of its 720), 59 on the sorted one.
- **Steps:** reading whole rows through `Fetch` cost 2.4 ms warm. Filling the heap from the best estimates brought it to 1.34 ms; reading the factors by scan and only the codes by fetch, to 0.55 ms (before the PDX update to 236f02c, which changed the pruning bounds). An in-memory copy of every row, as a lower bound, gave 0.40 ms.
- **What is left** against u4 is the fetch of the codes: a `ColumnScanState` and a buffer pin per row in DuckDB's `ArrayColumnData::FetchRows`.
- **Index size:** the stored chunks are 196 bytes per row with the row id (49 MB); the cluster sketches are most of the rest.

## The PDX change

On a local branch on PDX 236f02c (the pin of DuckIR main), not published:

- `IClusterSource::FetchRows`, with a default that throws, and `LVQ8Rows` (base, step, squared norm and codes per row, an optional present flag, and a keep-alive).
- `IVF::saved_saq_chunks` and `stored_saq_chunks`, with `SetSavedSAQChunks` and `GetStoredSAQChunks` on `IPDXIndex`. `SAQModel::GetEncodedEmbeddingSize`, `GetAdditiveFactorOffset`, `GetRescalesOffset` and `GetNumSegments` take the number of stored chunks; `Cluster::SavePDXData` and `ClusterFormat::ForEachFactorSection` save a prefix.
- In `SAQPrune`: the chunk loop up to the stored chunks, `FetchSurvivorDistances` and the step for a heap that is not yet full, then the shared merge. `ProbeClusterData` starts with the pruning kernels for a prefix.
- `SAQQuery::SetFetchedRowsQuery`.

## Distances on QVEC8 (done in the QVEC8 PR)

QVEC8 is PDX's LVQ8 encoding: each row has its own base b (its minimum) and step s (its range / 255), its dequantized squared norm ‖x‖², and the sum of its codes Σc. The QVEC8 distance functions compute on the codes with PDX's kernels, and lean mode ranks survivors with the same code:

```
‖q − x‖² = ‖q‖² + ‖x‖² − 2·q·x
q·x (FLOAT query)                   = b·Σq + s·Σ q_i·c_i                                 PDX float × u8 dot
q·x (QVEC8 query, q_i = b_q + s_q·d_i) = N·b·b_q + b·s_q·Σd + b_q·s·Σc + s·s_q·Σ d_i·c_i   PDX int8 × u8 dot
```

## Open questions

- **Fetching codes:** a batched fetch in DuckDB that pins each segment once per call would close most of the gap to u4. It needs a DuckDB change; reading DuckDB's segments from DuckIR would need its private members.
- **Factors on disk:** they are read per 2,048 rows on first use and kept in memory. Storing them with the stored chunks (12 bytes per row) would make cold reads cheaper, and needs PDX to take them at build.
- **Cold reads from disk** are not measured: macOS needs root to drop the page cache. The distinct blocks per query stand in for them.
