#!/usr/bin/env python3
# /// script
# dependencies = ["numpy", "pyarrow"]
# ///
"""Computes the exact nearest neighbours that measure_recall.py compares DuckIR's searches with.

    uv run .github/regression/make_ground_truth.py <vectors.bin> <dimensions> <ground-truth.parquet>

The vectors are float32 without a header. The last 1,000 are the queries, the 9,000 before them are the rows that the
recall run inserts, and all others are the rows that it builds the index on.

Writes one row per search:
- search: unfiltered, after_insert, random_<percent> (a random sample passes the filter) or range_<percent> (the last
  rows pass).
- n_rows: the number of rows in the table.
- passing: the ids that pass the filter, NULL without a filter.
- neighbors: per query, the ids of its 100 nearest passing rows, nearest first (all of them if fewer pass).
"""

import argparse

import numpy as np
import pyarrow
import pyarrow.parquet

N_INSERT = 9_000
N_QUERIES = 1_000
K = 100
# The seed and the order of the random filters are those of PDX's benchmarks/regression/make_ground_truth.py, so both
# projects use the same filters.
SEED = 42
RANDOM_PERCENTAGES = [0.1, 1, 10, 50, 90, 99]
RANGE_PERCENTAGES = [0.1, 1, 50, 90]
QUERY_CHUNK = 100


def exact_knn(points, queries, k):
    """The indexes of each query's k nearest points by Euclidean distance; ties go to the lower index."""
    points = points.astype(np.float64)
    queries = queries.astype(np.float64)
    points_norms = np.einsum('ij,ij->i', points, points)
    k = min(k, len(points))
    neighbors = np.empty((len(queries), k), dtype=np.uint32)
    for begin in range(0, len(queries), QUERY_CHUNK):
        chunk = queries[begin : begin + QUERY_CHUNK]
        distances = np.einsum('ij,ij->i', chunk, chunk)[:, None] + points_norms - 2 * chunk @ points.T
        kth_distances = np.partition(distances, k - 1, axis=1)[:, k - 1]
        for row, kth_distance in enumerate(kth_distances):
            # All points tied at the k-th distance, by index: the stable sort keeps the lower ones.
            candidates = np.flatnonzero(distances[row] <= kth_distance)
            neighbors[begin + row] = candidates[np.argsort(distances[row, candidates], kind='stable')[:k]]
    return neighbors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('vectors')
    parser.add_argument('dimensions', type=int)
    parser.add_argument('ground_truth')
    args = parser.parse_args()

    vectors = np.fromfile(args.vectors, dtype='<f4').reshape(-1, args.dimensions)
    queries = vectors[-N_QUERIES:]
    n_base = len(vectors) - N_QUERIES - N_INSERT

    rows = []

    def add(search, n_rows, passing=None):
        ids = np.arange(n_rows, dtype=np.uint32) if passing is None else passing.astype(np.uint32)
        neighbors = ids[exact_knn(vectors[ids], queries, K)]
        rows.append({'search': search, 'n_rows': n_rows, 'passing': passing, 'neighbors': list(neighbors)})
        print(f'{search}: {len(ids)} of {n_rows} rows')

    add('unfiltered', n_base)
    add('after_insert', n_base + N_INSERT)
    rng = np.random.default_rng(SEED)
    for percentage in RANDOM_PERCENTAGES:
        n_passing = round(percentage / 100 * n_base)
        add(f'random_{percentage}', n_base, np.sort(rng.choice(n_base, n_passing, replace=False)))
    for percentage in RANGE_PERCENTAGES:
        n_passing = round(percentage / 100 * n_base)
        add(f'range_{percentage}', n_base, np.arange(n_base - n_passing, n_base))

    ids = pyarrow.list_(pyarrow.uint32())
    schema = pyarrow.schema(
        {'search': pyarrow.string(), 'n_rows': pyarrow.int64(), 'passing': ids, 'neighbors': pyarrow.list_(ids)}
    )
    pyarrow.parquet.write_table(pyarrow.Table.from_pylist(rows, schema), args.ground_truth, compression='zstd')


if __name__ == '__main__':
    main()
