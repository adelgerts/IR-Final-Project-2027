"""
Describes the articles the staff marked as relevant to the training queries, to
learn what the engine should be good at. Run on the machine that has ~/data:

    python analyze_queries.py

Prints a table of all the queries and writes relevant_titles.txt, with the title
of every relevant article.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer

from posting_reader import read_posting_list
from search_backend import SearchEngine
from tokenizer import tokenize

HERE = Path(__file__).parent
DATA_DIR = Path.home() / 'data'

stem = PorterStemmer().stem
engine = SearchEngine(DATA_DIR)
doc_lengths = np.load(DATA_DIR / 'doc_lengths.npy')
queries = json.loads((HERE / 'queries_train.json').read_text(encoding='utf8'))

table = []
lines = []
for query, wiki_ids in queries.items():
    ids = np.array(wiki_ids, dtype=np.int64)
    ids = ids[np.isin(ids, engine.doc_ids)]
    rows = engine.row_of[ids]
    query_words = set(tokenize(query))
    query_stems = {stem(word) for word in query_words}

    lines.append(f'\n=== {query}  ({len(wiki_ids)} relevant, {len(ids)} in the corpus)')
    exact = stemmed = 0
    for rank, row in enumerate(rows, 1):
        title = engine.title(row)
        title_words = set(tokenize(title))
        in_title = query_words & title_words
        exact += bool(in_title)
        stemmed += bool(query_stems & {stem(word) for word in title_words})
        lines.append(f'{rank:3}. {title}   [words: {int(doc_lengths[row]):,}, '
                     f'in title: {", ".join(sorted(in_title)) or "-"}]')

    # For each query word, how many of the relevant articles have it in the body.
    lines.append('Relevant articles that contain each query word:')
    for word in sorted(query_words):
        locs = engine.index.posting_locs.get(word)
        if locs is None:
            lines.append(f'    {word}: not in the index')
            continue
        df = engine.index.df[word]
        with_word, _ = read_posting_list(engine.postings_dir, locs, df)
        share = np.isin(ids, with_word).mean()
        lines.append(f'    {word}: {share:.0%}   (in {df:,} articles of the corpus)')

    table.append({'query': query,
                  'relevant': len(ids),
                  'word in title': round(exact / len(ids), 2),
                  'stem in title': round(stemmed / len(ids), 2),
                  'median words': int(np.median(doc_lengths[rows]))})

(HERE / 'relevant_titles.txt').write_text('\n'.join(lines), encoding='utf8')
table = pd.DataFrame(table)
print(table.to_string(index=False))
print('\nAverage over the queries:')
print(table.drop(columns='query').mean().round(2).to_string())
print(f'median words in all articles: {int(np.median(doc_lengths))}')
print('Titles of the relevant articles: relevant_titles.txt')
