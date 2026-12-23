"""
Measures the running engine on the staff's 30 training queries.

    python evaluate.py VERSION_NAME [ENDPOINT] [URL]

For example: python evaluate.py v1_body_cosine
Prints the results of every query and saves them to results/VERSION_NAME.csv,
to compare the versions of the engine in the report.
"""
import json
import sys
from pathlib import Path
from time import time

import pandas as pd
import requests


# The four quality functions are from the staff's run_frontend_in_colab.ipynb.
def precision_at_k(true_list, predicted_list, k):
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(predicted_list) == 0:
        return 0.0
    return round(len([1 for doc_id in predicted_list if doc_id in true_set]) / len(predicted_list), 3)

def recall_at_k(true_list, predicted_list, k):
    true_set = frozenset(true_list)
    predicted_list = predicted_list[:k]
    if len(true_set) < 1:
        return 1.0
    return round(len([1 for doc_id in predicted_list if doc_id in true_set]) / len(true_set), 3)

def f1_at_k(true_list, predicted_list, k):
    p = precision_at_k(true_list, predicted_list, k)
    r = recall_at_k(true_list, predicted_list, k)
    if p == 0.0 or r == 0.0:
        return 0.0
    return round(2.0 / (1.0/p + 1.0/r), 3)

def results_quality(true_list, predicted_list):
    p5 = precision_at_k(true_list, predicted_list, 5)
    f1_30 = f1_at_k(true_list, predicted_list, 30)
    if p5 == 0.0 or f1_30 == 0.0:
        return 0.0
    return round(2.0 / (1.0/p5 + 1.0/f1_30), 3)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        sys.exit('Usage: python evaluate.py VERSION_NAME [ENDPOINT] [URL]')
    version = sys.argv[1]
    endpoint = sys.argv[2] if len(sys.argv) > 2 else 'search'
    url = sys.argv[3] if len(sys.argv) > 3 else 'http://127.0.0.1:8080'
    here = Path(__file__).parent
    queries = json.loads((here / 'queries_train.json').read_text(encoding='utf8'))

    rows = []
    for query, true_ids in queries.items():
        start = time()
        response = requests.get(f'{url}/{endpoint}', {'query': query}, timeout=35)
        seconds = time() - start
        response.raise_for_status()
        found = [wiki_id for wiki_id, title in response.json()]
        rows.append({'query': query,
                     'quality': results_quality(true_ids, found),
                     'P@5': precision_at_k(true_ids, found, 5),
                     'P@10': precision_at_k(true_ids, found, 10),
                     'F1@30': f1_at_k(true_ids, found, 30),
                     'seconds': round(seconds, 3)})

    table = pd.DataFrame(rows)
    (here / 'results').mkdir(exist_ok=True)
    table.to_csv(here / 'results' / f'{version}.csv', index=False)
    print(table.sort_values('quality', ascending=False).to_string(index=False))
    print(f'\n{version}, average over {len(table)} queries:')
    print(table.drop(columns='query').mean().round(3).to_string())
    print(f"slowest query: {table['seconds'].max()} seconds")
