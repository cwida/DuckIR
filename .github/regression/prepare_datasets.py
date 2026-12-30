#!/usr/bin/env python3
# /// script
# dependencies = ["duckdb==2.0.1", "pyarrow==27.0.0"]
# ///
"""Downloads the regression datasets from Hugging Face and writes each one into a DuckDB database for the benchmarks.

    uv run .github/regression/prepare_datasets.py [<dataset> ...]

Writes duckdb_benchmark_data/<dataset>.duckdb, for all datasets by default, with the tables:
- base(id, embedding): the vectors to index.
- queries(id, embedding): 1,000 query vectors for the benchmarks.
- ground_truth: the output of make_ground_truth.py on the first 100,000 rows of base, for measure_recall.py.

The files come from pinned revisions, so this script's hash identifies the databases: it is the key of the CI's cache.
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
    # sift-128-100k holds the first 100,000 rows of base.
    ground_truth = download(
        directory,
        'lkuffo/sift-128-100k',
        '9a5fd72d912840bb680a1d794d8a3a10b5eb090d',
        'ground-truth.parquet',
        'e25ad38366d24b55ac3c3f2b152bdad48dcfe5ce36a97d85749136191fc51248',
    )
    db.execute(f"CREATE TABLE ground_truth AS FROM '{ground_truth}'")


def load_vectors(db, path, dimensions):
    """Loads a file of float32 vectors without a header. Its last 1,000 rows are the queries; base has them too."""
    values = pyarrow.Array.from_buffers(
        pyarrow.float32(), path.stat().st_size // 4, [None, pyarrow.py_buffer(path.read_bytes())]
    )
    embedding = pyarrow.FixedSizeListArray.from_arrays(values, dimensions)
    db.register('vectors', pyarrow.table({'id': pyarrow.array(range(len(embedding))), 'embedding': embedding}))
    first_query = len(embedding) - 1000
    db.execute('CREATE TABLE base AS FROM vectors')
    db.execute(
        f'CREATE TABLE queries AS SELECT id - {first_query} AS id, embedding FROM base WHERE id >= {first_query}'
    )


def prepare_mxbai(db, directory):
    source = (directory, 'lkuffo/mxbai-1024-100k', 'd106ae79d7487e888dfd8403bad4f1688d5394d7')
    vectors = download(
        *source, 'mxbai-1024-100k.bin', 'd5553c4a04d769fe423739c63fd8e89f041c02f71c0e1665f5f00bb58b1ac274'
    )
    load_vectors(db, vectors, 1024)
    ground_truth = download(
        *source, 'ground-truth.parquet', 'b6973d53feee5018e6bc12c3f5645c79571e528ad4b5b8f430043285964a6d10'
    )
    db.execute(f"CREATE TABLE ground_truth AS FROM '{ground_truth}'")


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
