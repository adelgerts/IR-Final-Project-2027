"""
Prepares the per-article data that Assignment 3 did not save. Run once, before
starting the server:

    python prepare_data.py gs://BUCKET_NAME

Expects the Assignment 3 index in ~/data/postings_gcp and writes into ~/data:
    doc_ids.npy                     ids of all articles, sorted
    titles.bin, title_offsets.npy   the title of every article
    doc_norms.npy                   length of the article's tf-idf vector (cosine)
    doc_lengths.npy                 number of indexed words in the article (BM25)
Row i in every file describes the same article.
"""
import sys
from pathlib import Path
from time import time

import numpy as np
import pyarrow.parquet as pq
from pyarrow import fs

from inverted_index_gcp import InvertedIndex
from posting_reader import read_posting_list

DATA_DIR = Path.home() / 'data'
# Stop if more than this part of the postings is missing from the index files.
MAX_MISSING = 0.001


def prepare_titles(corpus_uri, data_dir):
    """ Reads only the id and title columns, so the article text (most of the
        corpus) is not downloaded. """
    filesystem, root = fs.FileSystem.from_uri(corpus_uri)
    paths = sorted(info.path for info in filesystem.get_file_info(fs.FileSelector(root))
                   if info.base_name.startswith('multistream'))
    if not paths:
        raise FileNotFoundError(f'No multistream* files in {corpus_uri}')

    titles = {}
    for i, path in enumerate(paths, 1):
        table = pq.read_table(path, columns=['id', 'title'], filesystem=filesystem)
        titles.update(zip(table['id'].to_pylist(), table['title'].to_pylist()))
        print(f'titles: file {i}/{len(paths)}, {len(titles):,} articles', flush=True)

    doc_ids = np.array(sorted(titles), dtype=np.int64)
    encoded = [(titles[doc_id] or '').encode('utf8') for doc_id in doc_ids.tolist()]
    offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
    np.cumsum([len(title) for title in encoded], out=offsets[1:])

    np.save(data_dir / 'doc_ids.npy', doc_ids)
    np.save(data_dir / 'title_offsets.npy', offsets)
    (data_dir / 'titles.bin').write_bytes(b''.join(encoded))


def prepare_norms_and_lengths(data_dir):
    """ Goes over the whole index once and sums, for every article,
        (tf * idf)^2 and tf over all of its words. """
    doc_ids = np.load(data_dir / 'doc_ids.npy')
    index = InvertedIndex.read_index(data_dir / 'postings_gcp', 'index')
    n_docs = len(doc_ids)
    squared_norms = np.zeros(n_docs)
    lengths = np.zeros(n_docs)
    cut_words = missing = 0

    # Go in the order the lists are stored on disk, to read the files in sequence.
    words = sorted(index.posting_locs, key=lambda word: index.posting_locs[word][0])
    start = time()
    for i, word in enumerate(words, 1):
        df = index.df[word]
        ids, tfs = read_posting_list(data_dir / 'postings_gcp', index.posting_locs[word], df)
        if len(ids) < df:
            cut_words += 1
            missing += df - len(ids)
        rows = np.searchsorted(doc_ids, ids)
        if np.any(rows >= n_docs) or not np.array_equal(doc_ids[rows], ids):
            raise ValueError(f'The list of {word!r} has articles that are not in the corpus')
        squared_norms[rows] += (tfs * np.log10(n_docs / df)) ** 2
        lengths[rows] += tfs
        if i % 50000 == 0 or i == len(words):
            print(f'norms: {i:,}/{len(words):,} words, {time() - start:.0f} seconds', flush=True)

    total = sum(index.df.values())
    print(f'cut lists: {cut_words:,} words, {missing:,} of {total:,} postings are missing')
    if missing > MAX_MISSING * total:
        raise ValueError('Too much of the index is missing')

    np.save(data_dir / 'doc_norms.npy', np.sqrt(squared_norms))
    np.save(data_dir / 'doc_lengths.npy', lengths)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Usage: python prepare_data.py gs://BUCKET_NAME')
    if (DATA_DIR / 'doc_ids.npy').exists() and (DATA_DIR / 'titles.bin').exists():
        print('titles: already prepared, skipping')
    else:
        prepare_titles(sys.argv[1], DATA_DIR)
    prepare_norms_and_lengths(DATA_DIR)
    print('Done')
