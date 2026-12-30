#!/usr/bin/env python3
"""Measures DuckIR searches while another connection writes, and searches of a transaction that has written.

    python3 measure_concurrency.py <dataset> <base|pr> <duckir.duckdb_extension>

Needs the dataset's database of prepare_datasets.py, and the duckdb package of the extension's DuckDB version. Prints the
median latency of each workload like a run of test_runner.py --verbose, and appends every latency to latencies.csv.
"""

import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Event

import duckdb

# report_template.html describes these workloads to its readers: change both.
N_ROWS, N_READERS, SECONDS, COMMITS_PER_SECOND = 90000, 3, 5, 50
# The statement of the i-th commit. 'search_after_own_write' has no writer: its one reader wrote to another table first.
WORKLOADS = {
    'search_only': None,
    'search_during_inserts': lambda i: f'INSERT INTO vectors FROM dataset.base WHERE id >= {N_ROWS + i * 10} AND id < {N_ROWS + i * 10 + 10}',
    'search_during_updates': lambda i: f'UPDATE vectors SET embedding = embedding WHERE id % 1024 = {i % 1024}',
    'search_after_own_write': None,
}


def main():
    dataset, side, extension = sys.argv[1:]
    db = duckdb.connect(config={'allow_unsigned_extensions': 'true', 'threads': 4})
    db.execute(f"LOAD '{extension}'")
    db.execute(f"ATTACH 'duckdb_benchmark_data/{dataset}.duckdb' AS dataset (READ_ONLY)")
    queries = db.execute('SELECT duckir_vss_encode_query(embedding::VARCHAR) FROM dataset.queries ORDER BY id').fetchall()

    def connect():
        connection = db.cursor()
        connection.execute('USE vss')
        return connection

    def read(own_write, latencies, stop):
        connection = connect()
        if own_write:
            connection.execute('BEGIN')
            connection.execute('INSERT INTO other VALUES (1)')
        while not stop.is_set():
            start = time.perf_counter()
            connection.execute(
                'SELECT id FROM vectors ORDER BY array_distance(embedding, ?::BLOB) LIMIT 10',
                queries[len(latencies) % len(queries)],
            ).fetchall()
            latencies.append(time.perf_counter() - start)

    def write(statement, stop):
        connection, start, commits = connect(), time.perf_counter(), 0
        while not stop.is_set():
            connection.execute(statement(commits))
            commits += 1
            # A fixed rate: a faster commit must not slow the searches down.
            time.sleep(max(0, start + commits / COMMITS_PER_SECOND - time.perf_counter()))
        # Fewer commits would make the searches look fast.
        assert commits > 0.9 * COMMITS_PER_SECOND * SECONDS, f'only {commits} commits in {SECONDS} seconds'

    with tempfile.TemporaryDirectory() as directory, open('latencies.csv', 'a') as trace:
        db.execute(f"ATTACH '{directory}/concurrency.db' AS vss (ROW_GROUP_SIZE 16384)")
        db.execute('USE vss')
        db.execute("SET checkpoint_threshold = '10GB'")
        db.execute('CREATE TABLE other (i INTEGER)')
        for workload, statement in WORKLOADS.items():
            db.execute(f'CREATE OR REPLACE TABLE vectors AS FROM dataset.base WHERE id < {N_ROWS}')
            db.execute("CREATE INDEX vectors_index ON vectors USING DUCKIR_VSS (embedding) WITH (quantization = 'u8', seed = 0)")
            # A committed delete, as in any table that is not brand new.
            db.execute('DELETE FROM vectors WHERE id % 1000 = 0')
            db.execute("CALL duckir_vss_sync_index('vectors_index')")
            own_write = workload == 'search_after_own_write'
            latencies, stop = [[] for _ in range(1 if own_write else N_READERS)], Event()
            with ThreadPoolExecutor(N_READERS + 1) as pool:
                clients = [pool.submit(read, own_write, reader, stop) for reader in latencies]
                if statement:
                    clients.append(pool.submit(write, statement, stop))
                time.sleep(SECONDS)
                stop.set()
            for client in clients:
                client.result()  # Raises the client's error, if any.
            name = f'benchmark/vss/{dataset}/concurrent/{workload}.benchmark'
            values = sum(latencies, [])
            trace.writelines(f'{workload},{side},{latency:.6f}\n' for latency in values)
            label = 'Base' if side == 'base' else 'PR'
            print(f'::group::raw output: {label} {name}\n{name}\t1\t{median(values):.6f}\n::endgroup::', flush=True)
        db.execute('USE memory')
        db.execute('DETACH vss')


if __name__ == '__main__':
    main()
