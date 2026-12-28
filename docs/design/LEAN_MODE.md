# Lean mode

Status: prototype (`WITH (quantization = 'u2')`). It needs PDX's stored SAQ prefix (cwida/PDX#56).

## Summary

A lean index is an SAQ index on a QVEC8(N) column at a budget of 2 bits per dimension, without cluster sketches. At 2 bits, PDX's SAQ plan stretches the widths 6, 4, 2, 1, 0, 0 over the chunks of 64 dimensions, each chunk taking the width at its middle, and stores no chunk of width 0: over half of the dimensions, at least 256, at 2 to 2.5 bits per dimension. On Cohere's 768 dimensions that is 128 dimensions at each width and nothing on the last 256 (2.17 bits per dimension). Below 384 dimensions it stretches 4, 4, 2, 1, 1 instead and stores every chunk; the survivors are still fetched and ranked on their QVEC8 values. SAQ concentrates the variance in the first dimensions, so the 6-bit head prunes most rows. The rows that survive the prefix are fetched from the table's QVEC8 column, which holds each row's LVQ8 parameters and codes, and PDX computes their distances with its LVQ8 kernel for an int8 query: every calculation is 8-bit. DuckIR does the fetching and PDX does the distances.

## Search

1. **Rank clusters** by centroid distance, as today.
2. **Prune** a probed cluster with the coded prefix in SAQ's chunk loop (`SAQPrune`), which stops at the last stored chunk.
3. **Fetch the survivors** through `PDX::IRowSource::FetchRows`, which `VSSLeanSource` implements and DuckIR sets on each row group's index after a build or a load (`PrepareForSearches`). It hands PDX each row's LVQ8 parameters and codes; PDX computes the distance with `LVQQuantizer<8>::ComputeL2SQWithInt8Query` and merges it into the heap.
4. **Heap not yet full:** every row survives the +inf threshold, so PDX fetches the k rows with the best estimates first, which fills the heap, and keeps only the others below its k-th distance plus the last stored chunk's margin.

The query for the fetched rows is the query in QVEC8's rotation, normalized for cosine, which PDX's shared `SAQQuery` quantizes to int8 once per query (`SetFetchedRowsQuery`, from `VSSIndex::CreateSAQQuery`).

## Reading rows (`VSSLeanSource`)

- **Records:** DuckDB's `RowGroupCollection::Fetch` of the QVEC8 column, with `FORCE_FETCH` as of all committed transactions: deleted rows included, in the order asked. QVEC8 columns are stored uncompressed, so a fetched row is a copy of its value (340 to 610 ns per row in a microbenchmark, against 790 to 840 ns under DuckDB's default DICT_FSST).
- **Row fetch, not range scan:** on Cohere a fetch costs about 0.5 µs per row; a range scan of the vectors that hold the rows costs 25 to 30 µs per touched vector of 2,048 rows.
- **Why this is safe:** an indexed QVEC8 value never changes in place. DuckDB makes an UPDATE of an indexed column a delete and an insert, and a checkpoint keeps row ids while the table has an index that is not an ART (`VacuumIndexStrategy::KEEP_ROW_IDS`). Searches apply each reader's snapshot before ranking.

## Storage and maintenance

- A row group's chain holds PDX's stream, which has only the coded prefix of each cluster. The uncoded tail exists only in memory, to calibrate the last stored chunk's pruning margin.
- A paged lean row group takes deletes as tombstones and keeps them across checkpoints in its unwritten-delete chain.
- An append to a paged lean row group rebuilds its index from the table's rows (`RebuildFromTable`), since its home cannot be loaded fully.

## Measurements

Cohere 768-d, 245,760 rows (two row groups, 960 clusters), cosine, n_probe 24, through the index join, one thread, table and index in memory. The index size is the database's used blocks minus those of the table alone. Per query over 6,000 queries, best of three runs (the machine was loaded, so compare cycles only within one run):

| | Index size | Recall | Instructions | Cycles | Rows fetched |
| --- | --- | --- | --- | --- | --- |
| u8 on FLOAT[768] | | 0.907 | 3.77 M | 1.16 M | none |
| u4 on FLOAT[768] | 127 MB | 0.907 | 3.30 M | 1.10 M | none |
| u2 (lean) | 57 MB | 0.914 (0.904 to 0.928 over seeds) | 3.47 M | 1.02 M | about 37 |

The exact distances on the fetched rows take about 2.5 µs per query (60 ns per row), against about 110 µs for the table fetches.

## Open questions

- **Rebuilding from the table:** the tail is coded in memory only to calibrate the last stored chunk's margin, and to recalibrate after appends. Calibrating on the exact rows would let PDX drop it, and with it `RebuildFromTable`, but PDX cannot read the fetched rows in its own rotation.
- **Cold reads from disk** are not measured: macOS needs root to drop the page cache.
