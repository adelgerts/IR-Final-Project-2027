"""
Prepares the data that only the main search needs. Run once, after
prepare_data.py:

    python prepare_search.py

Writes into ~/data:
    title_lengths.npy, anchor_lengths.npy   number of words of every article in
                                            the title and in the anchor text
    stem_groups.pkl                         stem -> all body words that have it
"""
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from nltk.stem.porter import PorterStemmer

from inverted_index_gcp import InvertedIndex
from posting_reader import POSTING

DATA_DIR = Path.home() / 'data'


def field_lengths(index_dir, doc_ids):
    """ Sums the tfs of every article. The .bin files hold nothing but postings,
        so they can be read whole, without going word by word. """
    lengths = np.zeros(len(doc_ids))
    for path in index_dir.glob('*.bin'):
        postings = np.fromfile(path, dtype=POSTING)
        rows = np.searchsorted(doc_ids, postings['doc_id'].astype(np.int64))
        lengths += np.bincount(rows, weights=postings['tf'], minlength=len(doc_ids))
    return lengths


if __name__ == '__main__':
    doc_ids = np.load(DATA_DIR / 'doc_ids.npy')
    for name in ('title', 'anchor'):
        lengths = field_lengths(DATA_DIR / f'{name}_index', doc_ids)
        np.save(DATA_DIR / f'{name}_lengths.npy', lengths)
        print(f'{name}: {lengths.mean():.1f} words on average', flush=True)

    stem = PorterStemmer().stem
    groups = defaultdict(list)
    for word in InvertedIndex.read_index(DATA_DIR / 'body_index', 'index').df:
        groups[stem(word)].append(word)
    with open(DATA_DIR / 'stem_groups.pkl', 'wb') as f:
        pickle.dump(dict(groups), f)
    print(f'{len(groups):,} stems')
