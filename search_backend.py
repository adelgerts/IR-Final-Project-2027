""" The search engine itself. search_frontend.py calls it to answer queries. """
from collections import Counter
from pathlib import Path

import numpy as np

from inverted_index_gcp import InvertedIndex
from posting_reader import read_posting_list
from tokenizer import tokenize


class SearchEngine:
    def __init__(self, data_dir):
        """ Loads everything that does not depend on the query.
            The posting lists stay on disk and are read for each query. """
        data_dir = Path(data_dir)
        self.postings_dir = data_dir / 'postings_gcp'
        self.index = InvertedIndex.read_index(self.postings_dir, 'index')
        self.doc_ids = np.load(data_dir / 'doc_ids.npy')
        self.doc_norms = np.load(data_dir / 'doc_norms.npy')
        self.title_offsets = np.load(data_dir / 'title_offsets.npy')
        self.titles = (data_dir / 'titles.bin').read_bytes()
        self.n_docs = len(self.doc_ids)
        # row_of[doc_id] is the article's row in the arrays above.
        self.row_of = np.zeros(self.doc_ids[-1] + 1, dtype=np.int32)
        self.row_of[self.doc_ids] = np.arange(self.n_docs, dtype=np.int32)

    def title(self, row):
        start, end = self.title_offsets[row], self.title_offsets[row + 1]
        return self.titles[start:end].decode('utf8')

    def search_body(self, query, n=100):
        """ Ranks articles by the cosine similarity between the tf-idf vector of
            the query and the tf-idf vector of the article body.
        Returns:
        --------
          list of up to n (wiki_id, title), from best to worst.
        """
        tokens = tokenize(query)
        words = {word: count for word, count in Counter(tokens).items()
                 if word in self.index.posting_locs}
        if not words:
            return []

        scores = np.zeros(self.n_docs)
        query_squared_norm = 0
        for word, count in words.items():
            df = self.index.df[word]
            idf = np.log10(self.n_docs / df)
            query_weight = count / len(tokens) * idf
            query_squared_norm += query_weight ** 2
            ids, tfs = read_posting_list(self.postings_dir, self.index.posting_locs[word], df)
            # Add this word's part of the dot product to every article that has it.
            scores[self.row_of[ids]] += query_weight * tfs * idf

        found = np.flatnonzero(scores)
        if len(found) == 0:
            return []
        cosine = scores[found] / (self.doc_norms[found] * np.sqrt(query_squared_norm))
        if len(found) > n:
            # Pick the n best without sorting millions of scores.
            best = np.argpartition(-cosine, n)[:n]
            found, cosine = found[best], cosine[best]
        order = np.argsort(-cosine, kind='stable')
        return [(str(self.doc_ids[row]), self.title(row)) for row in found[order]]
