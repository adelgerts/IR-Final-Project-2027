""" The search engine itself. search_frontend.py calls it to answer queries. """
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from nltk.stem.porter import PorterStemmer

from inverted_index_gcp import InvertedIndex
from posting_reader import read_posting_list
from tokenizer import tokenize

# The settings of search(), chosen by experiments.py on the training queries.
SETTINGS = {
    'k1': 1.5, 'b': 0.25,           # BM25 parameters for the body
    'title': 0.6, 'anchor': 0,      # weights of the BM25 scores of title and anchor text
    'pagerank': 2, 'pageview': 2,   # weights of log10(1 + value)
    'stem': True,                   # also match other forms of the query words
    'coverage': 0.5,                # how much to prefer bodies that have more of the query words
    'title_match': 1,               # bonus for every query word in the title after the first
}
# BM25 parameters for title and anchor text, the defaults from Assignment 4.
FIELD_K1 = 1.5
FIELD_B = 0.75
# Up to this many postings, sorting them is faster than going over all articles.
MAX_POSTINGS_TO_SORT = 1_000_000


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
        # Number of words of every article in each index, relative to the average.
        self.relative_lengths = {}
        for name, file_name in (('title', 'title_lengths.npy'), ('anchor', 'anchor_lengths.npy'),
                                ('body', 'doc_lengths.npy')):
            lengths = np.load(data_dir / file_name)
            self.relative_lengths[name] = lengths / lengths.mean()
        # stem -> all the words in the body index that have it
        with open(data_dir / 'stem_groups.pkl', 'rb') as f:
            self.stem_groups = pickle.load(f)
        self.stem = PorterStemmer().stem
        self.title_offsets = np.load(data_dir / 'title_offsets.npy')
        self.titles = (data_dir / 'titles.bin').read_bytes()
        self.pageranks = np.load(data_dir / 'pageranks.npy')
        self.pageviews = np.load(data_dir / 'pageviews.npy')
        self.log_pageranks = np.log10(1 + self.pageranks)
        self.log_pageviews = np.log10(1 + self.pageviews)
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

    def search(self, query, n=100, **changes):
        """ The main search. The score of an article is the BM25 score of its body
            plus the weighted scores of its title, anchor text, PageRank and page
            views (see SETTINGS). Only articles that match a query word are returned.
        Parameters:
        -----------
          changes: values to use instead of the ones in SETTINGS
        Returns:
        --------
          list of up to n (wiki_id, title), from best to worst.
        """
        settings = {**SETTINGS, **changes}
        tokens = tokenize(query)
        # Every query word becomes a list of the words that count as a match for it.
        if settings['stem']:
            groups = [self.stem_groups.get(self.stem(word), [word]) for word in tokens]
        else:
            groups = [[word] for word in tokens]

        scores = np.zeros(self.n_docs)
        body_matches = self._add_bm25(scores, 'body', groups, settings['k1'], settings['b'])
        if settings['coverage'] and groups:
            scores *= (body_matches / len(groups)) ** settings['coverage']
        if settings['title'] or settings['title_match']:
            title_matches = self._add_bm25(scores, 'title', groups, FIELD_K1, FIELD_B,
                                           settings['title'])
            scores += settings['title_match'] * np.maximum(title_matches - 1, 0)
        if settings['anchor']:
            self._add_bm25(scores, 'anchor', groups, FIELD_K1, FIELD_B, settings['anchor'])
        found = np.flatnonzero(scores)
        scores = (scores[found] + settings['pagerank'] * self.log_pageranks[found]
                  + settings['pageview'] * self.log_pageviews[found])
        return self._best(found, scores, n)

    def _add_bm25(self, scores, name, groups, k1, b, weight=1):
        """ Adds to scores the BM25 score of every article in one of the indices.
        Returns:
        --------
          array with the number of query words that every article has in this index
        """
        matches = np.zeros(self.n_docs, dtype=np.float32)
        for group in groups:
            rows, tfs = self._merged_postings(name, group)
            df = len(rows)
            idf = np.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)
            length_norms = k1 * (1 - b + b * self.relative_lengths[name][rows])
            scores[rows] += weight * idf * tfs * (k1 + 1) / (tfs + length_norms)
            matches[rows] += 1
        return matches

    def _merged_postings(self, name, words):
        """ Like postings, for several words that are treated as the same word. """
        lists = [self.postings(name, word) for word in words if word in self.indices[name].df]
        if len(lists) == 0:
            return self.postings(name, words[0])
        if len(lists) == 1:
            return lists[0]
        rows = np.concatenate([rows for rows, _ in lists])
        tfs = np.concatenate([tfs for _, tfs in lists])
        if len(rows) <= MAX_POSTINGS_TO_SORT:
            rows, positions = np.unique(rows, return_inverse=True)
            return rows, np.bincount(positions, weights=tfs)
        total_tfs = np.bincount(rows, weights=tfs, minlength=self.n_docs)
        rows = np.flatnonzero(total_tfs)
        return rows, total_tfs[rows]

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
