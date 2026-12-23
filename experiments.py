"""
Compares settings of the main search on the training queries. Stop the server
first, because both need a lot of memory:

    python experiments.py

Goes over the experiments one by one. Each one changes a single thing, picks
the value with the best quality on the tuning queries, and passes it on to the
next experiment. Every third query is held out: it never affects the choice,
and shows whether the improvement is real. Results go to results/experiments.csv.
"""
import json
from pathlib import Path
from time import time

import pandas as pd

from evaluate import f1_at_k, precision_at_k, results_quality
from search_backend import SETTINGS, SearchEngine

HERE = Path(__file__).parent

EXPERIMENTS = [
    ('BM25 length (b)', [{'b': b} for b in (0, 0.25, 0.5, 0.75, 1)]),
    ('BM25 repetition (k1)', [{'k1': k1} for k1 in (0.5, 1, 1.5, 2, 3)]),
    ('title weight', [{'title': w} for w in (0, 0.25, 0.5, 1, 2, 4)]),
    ('anchor weight', [{'anchor': w} for w in (0, 0.25, 0.5, 1, 2, 4)]),
    ('PageRank weight', [{'pagerank': w} for w in (0, 0.5, 1, 2, 4)]),
    ('page views weight', [{'pageview': w} for w in (0, 0.5, 1, 2, 4)]),
    ('stemming', [{'stem': stem} for stem in (False, True)]),
]


def evaluate(engine, queries, settings):
    """ Returns a table with the results of every query. """
    rows = []
    for i, (query, true_ids) in enumerate(queries.items()):
        start = time()
        found = [wiki_id for wiki_id, title in engine.search(query, **settings)]
        rows.append({'query': query,
                     'held_out': i % 3 == 2,
                     'quality': results_quality(true_ids, found),
                     'P@5': precision_at_k(true_ids, found, 5),
                     'P@10': precision_at_k(true_ids, found, 10),
                     'F1@30': f1_at_k(true_ids, found, 30),
                     'seconds': time() - start})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    queries = json.loads((HERE / 'queries_train.json').read_text(encoding='utf8'))
    engine = SearchEngine(Path.home() / 'data')
    best = dict(SETTINGS)
    summary = []
    for name, options in EXPERIMENTS:
        rows = []
        for change in options:
            table = evaluate(engine, queries, {**best, **change})
            quality = table.groupby('held_out')['quality'].mean()
            rows.append({'experiment': name,
                         'value': list(change.values())[0],
                         'tuning quality': quality[False],
                         'held-out quality': quality[True],
                         **table[['quality', 'P@5', 'P@10', 'F1@30', 'seconds']].mean(),
                         'zero queries': (table['quality'] == 0).sum()})
        rows = pd.DataFrame(rows).round(3)
        chosen = rows['tuning quality'].idxmax()
        best.update(options[chosen])
        rows['chosen'] = ['<--' if i == chosen else '' for i in rows.index]
        print(f'\n{name}')
        print(rows.drop(columns='experiment').to_string(index=False), flush=True)
        summary.append(rows)

    (HERE / 'results').mkdir(exist_ok=True)
    pd.concat(summary).to_csv(HERE / 'results' / 'experiments.csv', index=False)
    print('\nBest settings:', best)
