# Lean mode

`WITH (quantization = 'u2')` requires a `QVEC8(N)` column and cluster paging. Cluster sketches are off by default.

## Search

Each local IVF index uses SAQ to prune vectors. DuckIR fetches the remaining QVEC8 records from the table. PDX ranks them using the LVQ8 codes and an int8 query prepared once per search.

PDX divides the PCA components into chunks of 64 in order of decreasing variance. It counts a partial final chunk as a full one. Vectors with one or two chunks use four bits per component throughout.

For three or more chunks, the codes average two bits per component. The first quarter of the chunks gets four bits per component and the last quarter gets none. PDX rounds both quarters up and gives the remaining chunks two bits per component. Each row also stores an additive factor and a scale per coded segment.

IVF computes only the coded components. For 768 dimensions, the first 192 components get 4 bits each, the next 384 get 2 bits and the last 192 get none. The projection matrix is 768 × 576.

At fit time PDX scales the projection by the square root of the ratio of total to retained sample variance. This preserves the total variance of the sample. The same matrix transforms rows and queries. Flat mirrors and final ranking use all input dimensions.

## Storage and maintenance

A search can fetch a few rows scattered across many segments. To avoid decompressing a segment for each lookup, DuckIR stores new `QVEC8` columns uncompressed by default, even before an index exists. An explicit `USING COMPRESSION` setting takes precedence.

DuckIR fetches the indexed column and row IDs with `RowGroupCollection::Fetch`. Indexed embeddings never change in place. DuckDB implements an update as a delete followed by an insert.

To append to a paged mirror, DuckIR rebuilds it from the table. A delete only marks a tombstone. At checkpoint DuckIR keeps the chain and reconciles the mirror with the table on reload.
