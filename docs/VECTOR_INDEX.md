# Vector Index

DuckIR creates one local index per DuckDB row group, allowing for lightweight maintenance, morsel-driven parallelism, and pushing down SQL predicates onto the vector search.

Our local indexes are `PDX-IVF` indexes, maintained with the [LIRE protocol](https://dl.acm.org/doi/pdf/10.1145/3600006.3613166).

## Query vectors from text

Pass a bracketed string as a single SQL literal or bind a `VARCHAR` parameter as `?::QVEC8(3)`.

```sql
SELECT id FROM t
ORDER BY embedding <-> '[0, 2.6, 255]'::QVEC8(3)
LIMIT 10;
```

The cast parses exactly three finite, non-NULL floats in this example. It quantizes them inside the cast,
so constant folding produces a single QVEC8 record. Casting to `VARCHAR` formats the decoded values
as a float array. Use `BLOB` to preserve the exact quantized record.

## PDX-IVF

PDX-IVF is an IVF index whose vectors within each cluster are stored in the PDX layout. The [PDX layout](https://dl.acm.org/doi/pdf/10.1145/3725333) is a data layout for vector embeddings specialized for dimension pruning.

Dimension pruning is useful when clusters are hot in memory, reducing the time to probe a cluster by 2-10×, depending on the embeddings' dimensionality.

One of the main advantages of PDX is that distance kernels are fully intertwined with filtered queries depending on their selectivity, resulting in highly efficient probing of clusters, even at mid-range selectivities.

PDX codebase: https://github.com/cwida/PDX

## Insertion order

With `sort_rows = true`, each INSERT worker buffers up to one row group at a time. It clusters any batch
with at least 2,048 indexable vectors, including its last partial batch. This extra pass places nearby
vectors together so a search can fetch them from fewer disk blocks. Workers can combine several scan batches,
so rows can move between physical row groups and the order can vary between runs.

DuckIR uses half the memory limit to estimate how many workers can buffer rows and their decoded vectors.
It checks the size of each worker's buffer after appending a chunk. A worker that exceeds its budget emits
the buffered rows in input order and passes the rest through. Wide rows can exceed the estimate during buffering.

Sorting applies to ordinary INSERTs after DuckDB resolves the target columns. It skips `RETURNING` and conflict
handling. If several indexes enable sorting, the last one in DuckDB's index list determines the order.
Existing rows stay in place. DuckDB determines the physical row groups at commit.

Sync still reads the committed rows. It can skip k-means when a full row group matches a saved batch from
INSERT by row count and an order-sensitive fingerprint of its vectors. Partial or changed groups use the
usual build. For u4 and u2, INSERT uses the index's SAQ projection when available. Otherwise, a full batch
can supply a provisional fit. Sync adopts it only if the same batch forms the entire row group it would
use to fit SAQ. A partial batch never supplies a fit.

## Quantization

**Centroids**: In PDX-IVF, centroids are quantized to 8 bits using [LVQ](https://arxiv.org/pdf/2304.04759).

DuckIR supports four storage options for embeddings.

### `'f32'`: No compression

`'f32'`, short for `float32`, means no compression. Embeddings are stored as-is in the [PDX layout](https://github.com/cwida/PDX#float32).

### `'u8'`: ×4 compression

`'u8'` stores 1 byte per dimension, resulting in a small quality loss (measured at around 1% on modern embedding datasets). `'u8'` uses the simplest form of scalar quantization: each local index maps its values between the minimum and maximum of its embeddings.

Embeddings are stored in the [PDX layout for 8-bit values](https://github.com/cwida/PDX#8-bits).

### `'u4'`: ×8 compression

`'u4'` stores 4 bits per dimension. Remarkably, the quality loss is measured at 0.5-3% relative to `'u8'` in embedding datasets (Cohere, MXBAI, OpenAI, Jina). `'u4'` is an implementation of [SAQ](https://dl.acm.org/doi/pdf/10.1145/3769824).

SAQ allocates more bits to more important dimensions. Vectors are PCA-rotated, and then a DP algorithm on a sample chooses how many bits to allocate to each segment.

A [recent survey](https://www.researchgate.net/profile/Mingyu-Yang-26/publication/414393985_A_Survey_of_Vector_Quantization_for_Approximate_Nearest_Neighbor_Search/links/6aab62ad7ea1f607bf9269b3/A-Survey-of-Vector-Quantization-for-Approximate-Nearest-Neighbor-Search.pdf) shows SAQ is SOTA in terms of recall vs. size. However, it loses in speed.

We have made SAQ's speed competitive:

- [**PDX 8-bit layout**](https://github.com/cwida/PDX#8-bits) in the first SAQ chunk (64 dimensions) for fast distance calculations.
- **PDX-like pruning**: For every chunk of 64 dimensions, we try to prune vectors in a vectorized fashion.
- Since vectors are PCA-rotated, we can't use our existing ADSampling-based pruning. We incorporate [DADE-based](https://arxiv.org/pdf/2411.17229) pruning. This is faster and more efficient than the pruning strategy presented in SAQ's paper.

**Our PDX scan is 1.5-3.0× faster** than SAQ's own kernels with AVX-512 across 6 vector embedding datasets (OpenAI/1536, MXBAI/1024, arXiv/768, GIST/960, CLIP/512, and Yandex/200).

Additionally, we opt out of SAQ's dynamic bit allocation at lower dimensionalities ($d < 256$), where we observe SAQ brings no benefit over plain 4-bit RaBitQ.

### `'u2'` (lean mode)

Lean mode requires a `QVEC8(N)` column, at least 64 dimensions and cluster paging. Cluster sketches default to off.
The IVF mirrors share one SAQ fit. They prune candidates using only the leading PCA components.
For a 768-dimensional vector, PDX projects 576 components, codes the first 192 with four bits each and the next
384 with two bits each. At fit time it scales the projection to preserve the sample's total variance.

The budget counts 64-dimensional chunks, rounding up a partial chunk. The first and last quarters of the chunks
(both rounded up) use four and zero bits per component, respectively. The middle uses two. Vectors up to 128
dimensions use four bits throughout. Each row also stores an additive factor and a scale per coded segment.

DuckIR fetches the survivors by row ID. PDX ranks their LVQ8 codes across all dimensions with an int8 query
prepared once per search. Flat mirrors also use all dimensions. New QVEC8 columns default to uncompressed
storage to avoid decompressing a segment for each lookup.

Updating an indexed vector deletes a row and inserts a new one. Deletes leave tombstones in paged mirrors.
A checkpoint keeps their chains and DuckIR reconciles them on reload. Appending to a paged lean mirror requires
rebuilding it from the table.

## Cluster Order

Clusters are stored in **nearest-neighbor order**, so that a single fetch from storage brings clusters that are potentially needed together for a query. This design was inspired by RemoteANN: https://arxiv.org/abs/2610.25172

## Cluster Sketches

To accelerate out-of-core execution, we prune entire clusters via 1-bit RaBitQ sketches. Read more in our [out-of-core](/docs/OUT_OF_CORE.md#pruning-via-1-bit-rabitq-sketches) doc.

## Small Row Groups

When a row group has fewer than 2,048 rows, searches run without an index. This means that all vectors in a row group are always searched (unless the pushed-down predicate skips the row group). Once a row group reaches 2,048 rows, we create an index for it.

## Indexing via Clustering

We use hierarchical $k$-means with SuperKMeans. SuperKMeans uses the PDX layout and dimension pruning ([ADSampling](https://dl.acm.org/doi/pdf/10.1145/3589282)) to accelerate the assignment phase of $k$-means by orders of magnitude.

Our clustering algorithm is very fast. A row group can be indexed in a few seconds, mostly slowed down by materializing the clusters.

Local indexes are created in parallel, as concurrently as `memory_limit` allows, with one local index build per DuckDB worker.

In fact, our clustering is so fast that it prompted an experimental feature for LATERAL JOIN queries with a filter.

## On-the-fly Index Creation

*[EXPERIMENTAL]* Mid-range selectivities are known to be hard for vector search. To tackle this on LATERAL JOINs, we build a temporary index at query time with only the passing tuples. You can enable this feature with `SET duckir_vss_join_on_the_fly_indexing_mode = 'auto';`. It is not available for `'u4'` indexes.

In the future, we would like this feature to be enabled by default, driven by a cost model.
