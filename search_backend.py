""" The search engine itself. search_frontend.py calls it to answer queries. """
from collections import Counter
from pathlib import Path

import numpy as np

from inverted_index_gcp import InvertedIndex
from posting_reader import read_posting_list
from tokenizer import tokenize

# BM25 parameters, the defaults from Assignment 4.
K1 = 1.5
B = 0.75


class SearchEngine:
    def __init__(self, data_dir):
        """ Loads everything that does not depend on the query.
            The posting lists stay on disk and are read for each query. """
        data_dir = Path(data_dir)
        self.dirs = {name: data_dir / f'{name}_index' for name in ('title', 'anchor', 'body')}
        self.indices = {name: InvertedIndex.read_index(path, 'index')
                        for name, path in self.dirs.items()}
        self.doc_ids = np.load(data_dir / 'doc_ids.npy')
        self.doc_norms = np.load(data_dir / 'doc_norms.npy')
        doc_lengths = np.load(data_dir / 'doc_lengths.npy')
        # The part of the BM25 denominator that depends only on the article.
        self.bm25_length_norms = K1 * (1 - B + B * doc_lengths / doc_lengths.mean())
        self.title_offsets = np.load(data_dir / 'title_offsets.npy')
        self.titles = (data_dir / 'titles.bin').read_bytes()
        self.pageranks = np.load(data_dir / 'pageranks.npy')
        self.pageviews = np.load(data_dir / 'pageviews.npy')
        self.n_docs = len(self.doc_ids)
        # row_of[doc_id] is the article's row in the arrays above.
        self.row_of = np.zeros(self.doc_ids[-1] + 1, dtype=np.int32)
        self.row_of[self.doc_ids] = np.arange(self.n_docs, dtype=np.int32)

    def title(self, row):
        start, end = self.title_offsets[row], self.title_offsets[row + 1]
        return self.titles[start:end].decode('utf8')

    def postings(self, name, word):
        """ Reads the posting list of a word from one of the indices.
        Parameters:
        -----------
          name: title, anchor or body
        Returns:
        --------
          rows of the articles that have the word, and its tf in each of them.
          Both are empty if the word is not in the index.
        """
        index = self.indices[name]
        ids, tfs = read_posting_list(self.dirs[name], index.posting_locs.get(word, []),
                                     index.df.get(word, 0))
        return self.row_of[ids], tfs

    def search_body(self, query, n=100):
        """ Ranks articles by the cosine similarity between the tf-idf vector of
            the query and the tf-idf vector of the article body.
        Returns:
        --------
          list of up to n (wiki_id, title), from best to worst.
        """
        tokens = tokenize(query)
        words = {word: count for word, count in Counter(tokens).items()
                 if word in self.indices['body'].df}
        if not words:
            return []

        scores = np.zeros(self.n_docs)
        query_squared_norm = 0
        for word, count in words.items():
            idf = np.log10(self.n_docs / self.indices['body'].df[word])
            query_weight = count / len(tokens) * idf
            query_squared_norm += query_weight ** 2
            rows, tfs = self.postings('body', word)
            # Add this word's part of the dot product to every article that has it.
            scores[rows] += query_weight * tfs * idf

        found = np.flatnonzero(scores)
        cosine = scores[found] / (self.doc_norms[found] * np.sqrt(query_squared_norm))
        return self._best(found, cosine, n)

    def search_title(self, query):
        """ Ranks articles by how many distinct query words their title has. """
        return self._count_words('title', query)

    def search_anchor(self, query):
        """ Ranks articles by how many distinct query words appear in the text of
            the links that lead to them. """
        return self._count_words('anchor', query)

    def _count_words(self, name, query):
        """ Returns ALL the articles that have a query word, as (wiki_id, title),
            from the most distinct query words to the least. """
        counts = np.zeros(self.n_docs, dtype=np.int32)
        for word in set(tokenize(query)):
            rows, _ = self.postings(name, word)
            counts[rows] += 1
        found = np.flatnonzero(counts)
        return self._best(found, counts[found], len(found))

    def search(self, query, n=100):
        """ The main search. Ranks articles by the BM25 score of their body.
        Returns:
        --------
          list of up to n (wiki_id, title), from best to worst.
        """
        scores = self._bm25_body(tokenize(query))
        found = np.flatnonzero(scores)
        return self._best(found, scores[found], n)

    def _bm25_body(self, tokens):
        """ Returns an array with the BM25 score of every article. """
        scores = np.zeros(self.n_docs)
        for word in tokens:
            rows, tfs = self.postings('body', word)
            df = len(rows)
            idf = np.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
            scores[rows] += idf * tfs * (K1 + 1) / (tfs + self.bm25_length_norms[rows])
        return scores

    def _best(self, rows, scores, n):
        """ Returns the n articles with the highest scores as (wiki_id, title). """
        if len(rows) > n:
            # Pick the n best without sorting millions of scores.
            best = np.argpartition(-scores, n)[:n]
            rows, scores = rows[best], scores[best]
        order = np.argsort(-scores, kind='stable')
        return [(str(self.doc_ids[row]), self.title(row)) for row in rows[order]]

    def get_pagerank(self, wiki_ids):
        """ Returns a list with the PageRank of each article. """
        return self._values_of(wiki_ids, self.pageranks)

    def get_pageview(self, wiki_ids):
        """ Returns a list with the August 2021 page views of each article. """
        return self._values_of(wiki_ids, self.pageviews)

    def _values_of(self, wiki_ids, values):
        """ Looks up articles by id. An id that is not in the corpus gets 0. """
        ids = np.array(wiki_ids, dtype=np.int64)
        rows = np.minimum(np.searchsorted(self.doc_ids, ids), self.n_docs - 1)
        return np.where(self.doc_ids[rows] == ids, values[rows], 0).tolist()
