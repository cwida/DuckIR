# Lean mode

Status: prototype (`WITH (lean = true)`). It needs PDX's stored SAQ prefix (cwida/PDX#56), on PDX's LVQ8 record (cwida/PDX#57).

## Summary

A lean index is an SAQ (u4) index on a QVEC8(N) column at a budget of 2 bits per dimension, without cluster sketches. At 2 bits, PDX's SAQ plan codes a prefix of the dimensions: 6, 4, 2 and 1 bits on a sixth of them each, in chunks of 64 (the first three shares rounded down, the last up), and stores none of the rest. The codes then take about 2.17 bits per dimension. On Cohere's 768 dimensions the plan is 6, 4, 2 and 1 bits on 128 dimensions each and nothing on the last 256. SAQ concentrates the variance in the first dimensions, so the 6-bit head prunes most rows. PDX prunes with the prefix after each chunk, as it does today. The rows that survive it are fetched from the table's QVEC8 column, which holds PDX's LVQ8 record of each row, and PDX computes their distances on the records with its LVQ8 kernel. DuckIR does the fetching and PDX does the distances.

The index stores only the prefix: no sketches, no full codes and no QVEC8 factors, which come with each fetched record. Every row group, open or closed, is stored the same way, and every search fetches its survivors.

## Search

1. **Rank clusters** by centroid distance, as today.
2. **Prune** a probed cluster with the coded prefix, in SAQ's own chunk loop with its own bounds (`SAQPrune`). The loop stops at the last stored chunk.
3. **Fetch the survivors** through `PDX::IRowSource::FetchRows(row_ids, count, LVQ8Rows&)`, which `VSSLeanSource` implements. DuckIR sets it on each row group's index after a build or a load (`PrepareForSearches`). PDX computes each survivor's distance with `LVQQuantizer<8>::ComputeL2SQ`, the kernel the QVEC8 distance functions use, and merges it into the heap with the merge every other path uses.
4. **Heap not yet full:** every row survives the +inf threshold. PDX then fetches the k rows with the best estimates first, which fills the heap, and keeps only the others below its k-th distance plus the last stored chunk's margin.

The query for the fetched rows is the query in QVEC8's rotation, normalized for cosine. It lives on PDX's shared `SAQQuery` (`SetFetchedRowsQuery`), which DuckIR builds once per query for every row group (`VSSIndex::CreateSAQQuery`).

## Reading rows (`VSSLeanSource`)

- **Records:** DuckDB's `RowGroupCollection::Fetch` of the QVEC8 column, with `FORCE_FETCH` as of all committed transactions: deleted rows included, in the order asked. PDX reads each record in place, through the pointers `LVQ8Rows` holds.
- **Uncompressed:** DuckIR stores QVEC8 columns uncompressed (see the QVEC8 type), so a fetched row is a copy of its record. Fetching a row of the earlier STRUCT layout decoded a whole ALP-RD vector of each float field per row; a microbenchmark fetched an uncompressed 784-byte BLOB in 340 to 610 ns per row, against 820 to 990 ns for the STRUCT's codes alone and 790 to 840 ns for a BLOB under DuckDB's default DICT_FSST.
- **Row fetch, not range scan:** on Cohere a fetch of 320 rows costs 0.16 ms, about 0.5 µs per row. A range scan of the vectors that hold them costs 25 to 30 µs per touched vector of 2,048 rows: 3.5 ms on the unsorted table, 0.5 ms on one sorted by cluster.
- **Why this is safe:** an indexed QVEC8 value never changes in place. DuckDB makes an UPDATE of an indexed column a delete and an insert, and a checkpoint keeps row ids while the table has an index that is not an ART (`VacuumIndexStrategy::KEEP_ROW_IDS`). The index serves every transaction, also those that still see a row another one deleted, and searches apply each reader's snapshot before ranking.

## Storage and maintenance

- A row group's chain holds PDX's stream. PDX writes only the coded prefix of each cluster. The uncoded tail exists only in memory, to calibrate the last stored chunk's pruning margin.
- A paged lean row group takes deletes as tombstones and keeps them across checkpoints in its unwritten-delete chain.
- An append to a paged lean row group rebuilds its index from the table's rows (`RebuildFromTable`), since its home cannot be loaded fully.
- Below 384 dimensions (one chunk per sixth) PDX plans no prefix: the index is a plain 2-bit SAQ index and fetches nothing.

## Measurements

Cohere 768-d, 245,760 rows (two row groups, 960 clusters), cosine, n_probe 24, 100 queries through the index join, one thread, table and index in memory. The index size is the database's used blocks minus those of the table alone. The machine was loaded (load average 3 to 11), so times are within about 15%.

| | Index size | Recall | Cold | Warm | Rows fetched per query |
| --- | --- | --- | --- | --- | --- |
| u4 on FLOAT[768] | 127 MB | 0.907 | 1.1 ms | 0.32 ms | none |
| Earlier lean (8, 6 and 6 bits on the first 192 dimensions, with sketches) | 78 MB | 0.906 | 1.2 ms | 0.64 ms | about 320 |
| Lean (4 bits on the first 384 dimensions), factors from the table | 52 MB | 0.923 | 1.0 ms | 0.42 ms | about 41 |
| Lean, factors in the index | 54.75 MB | 0.923 | 0.88 ms | 0.36 ms | about 41 |
| Lean, 6/4/2/1 bits on 128 dimensions each | 59.75 MB | 0.919 (0.904 to 0.928 over seeds) | not measured | 0.36 ms | about 37 |
| Lean, 6/4/2/1, QVEC8 as an uncompressed LVQ8 record | 57 MB | 0.914 | not measured | see below | about 37 |

On the record layout, 6,000 queries (the table above's 100, 60 times, one process each run, best of three) took per query:

| | Instructions | Cycles | Recall |
| --- | --- | --- | --- |
| u8 on FLOAT[768] | 3.77 M | 1.16 M | 0.907 |
| u4 on FLOAT[768] | 3.30 M | 1.10 M | 0.907 |
| Lean on the STRUCT layout (earlier run) | 4.49 M | 1.32 M | 0.919 |
| Lean on the LVQ8 record | 3.47 M | 1.02 M | 0.914 |

Instruction counts repeat within 1% across runs; cycles move with the machine's load (u8 took 1.25 M cycles in the earlier run), so compare cycles only within one run.

Other plans, measured on the way to this one:

| Plan | Index size | Recall | Warm | Rows fetched per query |
| --- | --- | --- | --- | --- |
| 1 bit: 4 bits on the first 192 dimensions | 29.5 MB | 0.913 | 0.59 ms | 279 |
| 1.5 bits: 4 bits on the first 256, then 2 bits on 64 | 41 MB | 0.918 | 0.40 ms | 54 |
| 2 bits, forced: 8 bits on 64, 4 on 128, 2 on 256 | 52.75 MB | 0.916 | 0.43 ms | 37 |
| 2 bits, forced: 6 bits on 128, 3 on 256 | 52.25 MB | 0.908 | 0.39 ms | 41 |
| 2 bits, forced: 6, 4 and 2 bits on 128 each | 55.75 MB | 0.922 | 0.36 ms | 40 |

Over seeds 0 to 2, 4 bits on 384 dimensions reached 0.921 recall at 0.38 ms. Its 4-bit head leaves about 10,600 of the 12,800 scanned rows after the second chunk; 6, 4 and 2 bits leave about 1,400, which is why they scan faster. With the table sorted by cluster, the fetched rows of every plan span about 10 to 11 blocks of 256 KB per query; unsorted, nearly one block per row.

The exact distances on the fetched rows take about 2.5 µs per query (60 ns per row), against about 110 µs for the table fetches (about 10 calls of 4 rows per query): pruning them in steps of dimensions would save little.

At 6/4/2/1 bits on 768 dimensions the codes are 208 bytes per row; SAQ's factors and the row ids are the rest.

## Distances on QVEC8 (done in the QVEC8 PR)

QVEC8 is PDX's LVQ8 encoding: each row has its own base b (its minimum) and step s (its range / 255), its dequantized squared norm ‖x‖², and the sum of its codes Σc. The QVEC8 distance functions compute on the codes with PDX's kernels, and lean mode ranks survivors with the same code:

```
‖q − x‖² = ‖q‖² + ‖x‖² − 2·q·x
q·x (FLOAT query)                   = b·Σq + s·Σ q_i·c_i                                 PDX float × u8 dot
q·x (QVEC8 query, q_i = b_q + s_q·d_i) = N·b·b_q + b·s_q·Σd + b_q·s·Σc + s·s_q·Σ d_i·c_i   PDX int8 × u8 dot
```

## Open questions

- **Rebuilding from the table:** the uncoded tail is coded in memory only to calibrate the last stored chunk's margin. Calibrating that margin on the exact rows instead would let PDX drop the tail; a paged row group could then be loaded and appended to without `RebuildFromTable`.
- **Cold reads from disk** are not measured: macOS needs root to drop the page cache.
