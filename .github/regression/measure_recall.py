#!/usr/bin/env python3
"""Measures the recall@10 of a DuckIR extension on a regression dataset, against its exact ground truth.

    python3 measure_recall.py <dataset> <side> <duckir.duckdb_extension>

Needs the dataset's database of prepare_datasets.py, and the duckdb package of the extension's DuckDB version. Prints a
CSV row "benchmark,side,recall" per search and quantization, named like the .benchmark files.
"""

import sys
import tempfile

import duckdb

K = 10


def main():
    dataset, side, extension = sys.argv[1:]
    # Recall depends slightly on the number of threads that build the index, so it is fixed.
    db = duckdb.connect(config={'allow_unsigned_extensions': 'true', 'threads': 4})
    db.execute(f"LOAD '{extension}'")
    db.execute(f"ATTACH 'duckdb_benchmark_data/{dataset}.duckdb' AS dataset (READ_ONLY)")
    truth = {}
    for search, n_rows, first_passing, neighbors in db.execute(
        'SELECT search, n_rows, list_min(passing), neighbors FROM dataset.ground_truth'
    ).fetchall():
        truth[search] = (n_rows, first_passing, [set(ids[:K]) for ids in neighbors])
    n_base, n_all = truth['unfiltered'][0], truth['after_insert'][0]
    queries = db.execute(
        'SELECT duckir_vss_encode_query(embedding::VARCHAR) FROM dataset.base WHERE id >= ? ORDER BY id LIMIT ?',
        [n_all, len(truth['unfiltered'][2])],
    ).fetchall()

    # Each random filter is a BOOLEAN column of the table; a range filter compares the id.
    random = [search for search in truth if search.startswith('random_')]
    columns = ', '.join(
        f"id IN (SELECT unnest(passing) FROM dataset.ground_truth WHERE search = '{search}') AS \"{search}\""
        for search in random
    )
    filters = {search: f'"{search}"' for search in random}
    filters |= {search: f'id >= {truth[search][1]}' for search in truth if search.startswith('range_')}

    def report(folder, quantization, search, results):
        """results: the ids that DuckIR found for each query."""
        expected = truth[search][2]
        found = sum(len(ids & set(result)) for ids, result in zip(expected, results, strict=True))
        recall = found / sum(map(len, expected))
        print(f'benchmark/vss/{dataset}/{folder}/{quantization}.benchmark,{side},{recall:.4f}', flush=True)

    def search_all(where='true'):
        sql = f'SELECT id FROM vectors WHERE {where} ORDER BY array_distance(embedding, ?::BLOB) LIMIT {K}'
        return [[id for (id,) in db.execute(sql, query).fetchall()] for query in queries]

    with tempfile.TemporaryDirectory() as directory:
        db.execute(f"ATTACH '{directory}/recall.db' AS vss (ROW_GROUP_SIZE 16384)")
        db.execute('USE vss')
        db.execute("SET checkpoint_threshold = '10GB'")
        for quantization in ('f32', 'u8', 'u4'):
            db.execute(
                f'CREATE OR REPLACE TABLE vectors AS SELECT *, {columns} FROM dataset.base WHERE id < {n_base} ORDER BY id'
            )
            db.execute(
                'CREATE INDEX vectors_index ON vectors USING DUCKIR_VSS (embedding) '
                f"WITH (quantization = '{quantization}', seed = 0)"
            )
            db.execute("CALL duckir_vss_sync_index('vectors_index')")
            report('search/sequential/unfiltered', quantization, 'unfiltered', search_all())
            batch = db.execute(f"""SELECT list(neighbors.id) FROM dataset.base AS queries, LATERAL (
                    SELECT id FROM vectors ORDER BY array_distance(vectors.embedding, queries.embedding) LIMIT {K}
                ) neighbors WHERE queries.id >= {n_all} AND queries.id < {n_all + len(queries)}
                GROUP BY queries.id ORDER BY queries.id""").fetchall()
            report('search/batch', quantization, 'unfiltered', [ids for (ids,) in batch])
            for search, where in filters.items():
                report(f'search/sequential/filtered/{search}', quantization, search, search_all(where))
            db.execute(
                f'INSERT INTO vectors BY NAME SELECT id, embedding FROM dataset.base WHERE id >= {n_base} AND id < {n_all}'
            )
            db.execute("CALL duckir_vss_sync_index('vectors_index')")
            report('insert', quantization, 'after_insert', search_all())
        db.execute('USE memory')
        db.execute('DETACH vss')


if __name__ == '__main__':
    main()
