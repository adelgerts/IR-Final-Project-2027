"""
Builds the title, anchor text and body indices of the whole corpus on a
Dataproc cluster and writes them to the bucket:

    gcloud dataproc jobs submit pyspark build_indices.py \
        --cluster CLUSTER --region REGION \
        --py-files tokenizer.py,inverted_index_gcp.py -- BUCKET_NAME [INDEX ...]

INDEX is any of title, anchor, body. The default is all three, shortest first.
Each index goes to its own folder (title_index, anchor_index, body_index), with
the posting lists in .bin files and everything else in index.pkl. index.pkl is
written last, only after checking that every .bin file arrived in full.
"""
import hashlib
import pickle
import sys
import tempfile
from array import array
from bisect import bisect_left
from collections import Counter
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from time import time

from google.cloud import storage
from pyspark.sql import SparkSession

from inverted_index_gcp import TF_MASK, TUPLE_SIZE, InvertedIndex
from tokenizer import tokenize

NUM_BUCKETS = 124
# As in Assignment 3, body words that appear in 50 articles or less are dropped.
# Titles and anchor text are short, so there every word is kept.
MIN_DF = {'title': 1, 'anchor': 1, 'body': 51}


def token2bucket_id(token):
    digest = hashlib.blake2b(token.encode('utf8'), digest_size=5).hexdigest()
    return int(digest, 16) % NUM_BUCKETS


def text_counts(doc_id, text):
    """ Returns [(word, (doc_id, tf)), ...] for one title or body. """
    return [(word, (doc_id, tf)) for word, tf in Counter(tokenize(text or '')).items()]


def anchor_counts(links, doc_ids):
    """ Returns [(word, (target_id, tf)), ...] for the links of one article.
        Anchor text describes the article it links to, so it is counted for the
        target. Links to pages that are not in the corpus are skipped.
    Parameters:
    -----------
      links: the anchor_text column of the article, a list of (id, text)
      doc_ids: sorted array with the ids of all articles
    """
    counts = Counter()
    for link in links or []:
        i = bisect_left(doc_ids, link.id)
        if i < len(doc_ids) and doc_ids[i] == link.id:
            counts.update((word, link.id) for word in tokenize(link.text or ''))
    return [(word, (target_id, tf)) for (word, target_id), tf in counts.items()]


def merge_postings(postings):
    """ Sorts a posting list by doc_id and adds up the tfs of the same doc_id.
        A tf has 2 bytes in the index, so higher values are cut to the maximum. """
    return [(doc_id, min(sum(tf for _, tf in group), TF_MASK))
            for doc_id, group in groupby(sorted(postings), key=itemgetter(0))]


def write_bucket(bucket_id, grouped, min_df, bucket_name, folder):
    """ Writes the posting lists of one bucket of words. Runs on the workers.
        The files are written to the local disk, closed, and only then uploaded,
        so the end of the last file is never left behind in a buffer.
    Returns:
    --------
      df: dict of word -> number of articles
      locs: dict of word -> [(file_name, offset), ...]
      sizes: dict of file_name -> bytes
    """
    df = {}

    def posting_lists():
        for word, postings in grouped:
            postings = merge_postings(postings)
            if len(postings) >= min_df:
                df[word] = len(postings)
                yield word, postings

    with tempfile.TemporaryDirectory() as tmp:
        InvertedIndex.write_a_posting_list((bucket_id, posting_lists()), tmp)
        with open(Path(tmp) / f'{bucket_id}_posting_locs.pickle', 'rb') as f:
            locs = {word: [(Path(path).name, offset) for path, offset in word_locs]
                    for word, word_locs in pickle.load(f).items()}
        sizes = {}
        bucket = storage.Client().bucket(bucket_name)
        for path in sorted(Path(tmp).glob('*.bin')):
            bucket.blob(f'{folder}/{path.name}').upload_from_filename(str(path))
            sizes[path.name] = path.stat().st_size
    return df, locs, sizes


def build_index(name, counts, bucket_name):
    """ Builds one index and writes it to the bucket.
    Parameters:
    -----------
      name: title, anchor or body
      counts: RDD of (word, (doc_id, tf))
    """
    start = time()
    folder = f'{name}_index'
    min_df = MIN_DF[name]
    # Partition i holds exactly the words of bucket i, so each task writes one bucket.
    results = (counts.groupByKey(NUM_BUCKETS, token2bucket_id)
               .mapPartitionsWithIndex(lambda bucket_id, grouped: [
                   write_bucket(bucket_id, grouped, min_df, bucket_name, folder)])
               .collect())

    index = InvertedIndex()
    sizes = {}
    for df, locs, bucket_sizes in results:
        index.df.update(df)
        # Many words share a file. Keeping one copy of its name saves memory.
        names = {file_name: file_name for file_name in bucket_sizes}
        for word, word_locs in locs.items():
            index.posting_locs[word] = [(names[file_name], offset)
                                        for file_name, offset in word_locs]
        sizes.update(bucket_sizes)

    n_postings = sum(index.df.values())
    bucket = storage.Client().bucket(bucket_name)
    uploaded = {Path(blob.name).name: blob.size
                for blob in bucket.client.list_blobs(bucket_name, prefix=f'{folder}/')}
    bad_files = [file_name for file_name, size in sizes.items()
                 if uploaded.get(file_name) != size]
    if bad_files or sum(sizes.values()) != n_postings * TUPLE_SIZE:
        raise RuntimeError(f'{name} index is incomplete. Bad files: {bad_files[:5]}')

    with tempfile.TemporaryDirectory() as tmp:
        index.write_index(tmp, 'index')
        bucket.blob(f'{folder}/index.pkl').upload_from_filename(f'{tmp}/index.pkl')
    print(f'{name} index OK: {len(index.df):,} words, {n_postings:,} postings, '
          f'{len(sizes):,} files, {(time() - start) / 60:.1f} minutes', flush=True)


def main(corpus, bucket_name, names):
    """ corpus: DataFrame with the columns id, title, text and anchor_text. """
    for name in names:
        if name == 'anchor':
            ids = corpus.select('id').rdd.map(itemgetter(0)).collect()
            doc_ids = corpus.sparkSession.sparkContext.broadcast(array('q', sorted(ids)))
            counts = corpus.select('anchor_text').rdd.flatMap(
                lambda page: anchor_counts(page.anchor_text, doc_ids.value))
        else:
            column = {'title': 'title', 'body': 'text'}[name]
            counts = corpus.select('id', column).rdd.flatMap(lambda page: text_counts(*page))
        build_index(name, counts, bucket_name)


if __name__ == '__main__':
    if len(sys.argv) < 2 or not set(sys.argv[2:]) <= set(MIN_DF):
        sys.exit('Usage: build_indices.py BUCKET_NAME [title] [anchor] [body]')
    spark = SparkSession.builder.appName('build indices').getOrCreate()
    main(spark.read.parquet(f'gs://{sys.argv[1]}/multistream*'), sys.argv[1],
         sys.argv[2:] or list(MIN_DF))
