"""
Prepares PageRank and page views for every article. Run once, after
prepare_data.py:

    python prepare_ranks.py PAGERANK_CSV_GZ PAGEVIEWS_PKL

PAGERANK_CSV_GZ is the PageRank file from Assignment 3 (lines of "id,pagerank").
PAGEVIEWS_PKL is the August 2021 page views file made by the Assignment 1 code:
a pickled dictionary of article id -> total views.

Writes pageranks.npy and pageviews.npy into ~/data. Row i in both is the
article in row i of doc_ids.npy. Articles with no data get 0.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path.home() / 'data'


def align(doc_ids, values):
    """ values: Series of article id -> value. Returns an array in doc_ids order. """
    aligned = values.reindex(doc_ids, fill_value=0).to_numpy()
    print(f'{np.count_nonzero(aligned):,} of {len(doc_ids):,} articles have a value')
    return aligned


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python prepare_ranks.py PAGERANK_CSV_GZ PAGEVIEWS_PKL')
    doc_ids = np.load(DATA_DIR / 'doc_ids.npy')

    print('PageRank:', end=' ')
    pagerank = pd.read_csv(sys.argv[1], names=['id', 'pagerank'], index_col='id')['pagerank']
    np.save(DATA_DIR / 'pageranks.npy', align(doc_ids, pagerank))

    print('Page views:', end=' ')
    with open(sys.argv[2], 'rb') as f:
        views = pd.Series(pickle.load(f), dtype=np.int64)
    np.save(DATA_DIR / 'pageviews.npy', align(doc_ids, views))
