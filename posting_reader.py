"""
Reads posting lists of the Assignment 3 index from the local disk.

This does what InvertedIndex.read_a_posting_list does, but decodes the bytes
with numpy instead of a Python loop, which is much faster on long lists.
"""
from pathlib import Path

import numpy as np

from inverted_index_gcp import BLOCK_SIZE, TUPLE_SIZE

# One posting is 6 bytes: 4 bytes of doc_id and then 2 bytes of tf.
POSTING = np.dtype([('doc_id', '>u4'), ('tf', '>u2')])


def read_posting_list(postings_dir, locs, df):
    """ Returns (doc_ids, tfs) for one word.
    Parameters:
    -----------
      postings_dir: directory that holds the .bin files
      locs: the word's list of (file_name, offset), from index.posting_locs
      df: in how many documents the word appears

    In our Assignment 3 index the last few KB of most buckets were never
    written, so a few rare words have a partial or empty list. We return what is
    there. prepare_data.py checks that only a negligible part is missing.
    """
    bytes_left = df * TUPLE_SIZE
    chunks = []
    for file_name, offset in locs:
        # The index stores the path inside the bucket. Only the name matters here.
        path = Path(postings_dir) / Path(file_name).name
        if not path.exists():
            break
        with open(path, 'rb') as f:
            f.seek(offset)
            chunk = f.read(min(bytes_left, BLOCK_SIZE - offset))
        chunks.append(chunk)
        bytes_left -= len(chunk)
    data = b''.join(chunks)
    postings = np.frombuffer(data, dtype=POSTING, count=len(data) // TUPLE_SIZE)
    return postings['doc_id'].astype(np.int64), postings['tf'].astype(np.float64)
