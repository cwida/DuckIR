#!/usr/bin/env python3
# /// script
# dependencies = ["duckdb==2.0.1", "pyarrow==27.0.0"]
# ///
"""Downloads the regression datasets from Hugging Face and writes each one into a DuckDB database for the benchmarks.

    uv run .github/regression/prepare_datasets.py [<dataset> ...]

Writes duckdb_benchmark_data/<dataset>.duckdb, for all datasets by default, with the tables base(id, embedding), the
vectors to index, and queries(id, embedding), 1,000 query vectors. The files come from pinned revisions, so this
script's hash identifies the databases: it is the key of the CI's cache.
"""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import duckdb
import pyarrow

DATA_DIRECTORY = Path('duckdb_benchmark_data')


def download(directory, repository, revision, file, sha256):
    path = Path(directory) / Path(file).name
    url = f'https://huggingface.co/datasets/{repository}/resolve/{revision}/{file}'
    # 9 retries wait 8.5 minutes in all, longer than the 5-minute window of Hugging Face's rate limit.
    subprocess.run(['curl', '-fsSL', '--retry', '9', '--retry-all-errors', '-o', path, url], check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        sys.exit(f'{url} does not have the expected SHA-256 {sha256}')
    return path


def prepare_sift(db, directory):
    source = (directory, 'open-vdb/sift-128-euclidean', 'b60d3c1acf4b9012a0251b9152988a187caeb713')
    train = download(
        *source,
        'train/train-00001-of-00001.parquet',
        'e43380126ef4d038558a2518c1c2a6c194d46ee44a8dd333d14e7d3aa1798213',
    )
    test = download(
        *source,
        'test/test-00001-of-00001.parquet',
        '51d7f320eb8a47ab27fc63613266d1f6e5967eb76884b74456f949a2f2a46489',
    )
    db.execute(f"CREATE TABLE base AS SELECT idx AS id, emb::FLOAT[128] AS embedding FROM '{train}'")
    db.execute(f"CREATE TABLE queries AS SELECT idx AS id, emb::FLOAT[128] AS embedding FROM '{test}' WHERE idx < 1000")


def load_vectors(db, path, dimensions):
    """Loads a file of float32 vectors without a header: its last 1,000 rows are the queries."""
    values = pyarrow.Array.from_buffers(
        pyarrow.float32(), path.stat().st_size // 4, [None, pyarrow.py_buffer(path.read_bytes())]
    )
    embedding = pyarrow.FixedSizeListArray.from_arrays(values, dimensions)
    db.register('vectors', pyarrow.table({'id': pyarrow.array(range(len(embedding))), 'embedding': embedding}))
    n_base = len(embedding) - 1000
    db.execute(f'CREATE TABLE base AS FROM vectors WHERE id < {n_base}')
    db.execute(f'CREATE TABLE queries AS SELECT id - {n_base} AS id, embedding FROM vectors WHERE id >= {n_base}')


def prepare_mxbai(db, directory):
    path = download(
        directory,
        'lkuffo/mxbai-1024-100k',
        '26d27c951218fd767f98806c8798c773bc28a9bf',
        'mxbai-1024-100k.bin',
        'd5553c4a04d769fe423739c63fd8e89f041c02f71c0e1665f5f00bb58b1ac274',
    )
    load_vectors(db, path, 1024)


PREPARE = {'sift': prepare_sift, 'mxbai': prepare_mxbai}


def main():
    DATA_DIRECTORY.mkdir(exist_ok=True)
    for dataset in sys.argv[1:] or PREPARE:
        with tempfile.TemporaryDirectory(dir=DATA_DIRECTORY) as directory:
            unfinished = Path(directory) / 'dataset.duckdb'
            with duckdb.connect(unfinished) as db:
                PREPARE[dataset](db, directory)
            unfinished.replace(DATA_DIRECTORY / f'{dataset}.duckdb')


if __name__ == '__main__':
    main()
