"""
processing.py — RACE Dataset Preprocessing
==========================================
Instead of blindly taking article[:500], we extract the TOP-3 most relevant
sentences from the full article for each (question + option) pair using Jaccard
word overlap.

inference.py builds its rows with the same helpers, so a question asked in the
UI gets exactly the features the models were trained on.
"""
import os
import re
import sys

import pandas as pd

# Make dataLoader importable regardless of CWD.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataLoader import load_data, BASE_DIR

OPTION_LABELS = ['A', 'B', 'C', 'D']
FALLBACK_CHARS = 600  # context length when an article has too few sentences


# ── Text Cleaning ──────────────────────────────────────────────────────────────
def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ── Smart Sentence Extraction ──────────────────────────────────────────────────
def split_sentences(article):
    """
    Split a RAW article into sentences. This has to happen before clean(),
    which removes the punctuation that marks where sentences end.
    """
    sentences = re.split(r'(?<=[.!?])["\'”’]?\s+', str(article).strip())
    return [s.strip() for s in sentences if len(s.strip()) > 8]


def select_context(sentences, query_clean, top_k=3):
    """Join the top_k cleaned sentences with the highest Jaccard overlap to the query."""
    if len(sentences) <= top_k:
        return ' '.join(sentences)

    query_words = set(query_clean.split())
    if not query_words:
        return ' '.join(sentences[:top_k])

    scores = []
    for sent in sentences:
        sent_words = set(sent.split())
        scores.append(len(query_words & sent_words) / (len(query_words | sent_words) + 1e-9))

    # Take top_k indices, preserve original order for readability
    top_idx = sorted(
        sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    )
    return ' '.join(sentences[i] for i in top_idx)


def get_relevant_sentences(article, query, top_k=3):
    """Cleaned text of the top_k sentences of a RAW article for this query."""
    sentences = [clean(s) for s in split_sentences(article)]
    context = select_context(sentences, clean(query), top_k)
    return context or clean(article)[:FALLBACK_CHARS]


# ── Option Expansion ───────────────────────────────────────────────────────────
def combine(context, question_clean, option_clean):
    """
    context + question x3 + option x3.
    Repeating question/option gives TF-IDF more signal on the important tokens.
    """
    return ' '.join([context] + [question_clean] * 3 + [option_clean] * 3)


def expand_question(article, question, options):
    """One row (dict) per option for a single question."""
    article_clean = clean(article)
    question_clean = clean(question)
    sentences = [clean(s) for s in split_sentences(article)]

    rows = []
    for label, option in options.items():
        option_clean = clean(option)
        context = select_context(sentences, question_clean + ' ' + option_clean)
        rows.append({
            'article':      article_clean,
            'question':     question_clean,
            'option_text':  option_clean,
            'option_label': label,
            'combined':     combine(context or article_clean[:FALLBACK_CHARS],
                                    question_clean, option_clean),
        })
    return rows


def expand_options(df):
    """Creates 4 rows per question (one per option A/B/C/D) with a 0/1 label."""
    rows = []
    for record in df.to_dict('records'):
        options = {label: record[label] for label in OPTION_LABELS}
        for row in expand_question(record['article'], record['question'], options):
            row['label'] = int(record['answer'] == row['option_label'])
            rows.append(row)
    return pd.DataFrame(rows)


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    out_dir = os.path.join(BASE_DIR, 'data', 'processed')
    os.makedirs(out_dir, exist_ok=True)

    splits = dict(zip(['train', 'val', 'test'], load_data()))

    print("\nExpanding options (takes a few minutes due to sentence extraction)...")
    for name, split in splits.items():
        expanded = expand_options(split)
        expanded.to_csv(os.path.join(out_dir, f'{name}_expanded.csv'), index=False)
        print(f"  {name:<5} expanded: {len(expanded):,} rows  "
              f"(label mean {expanded['label'].mean():.3f}, should be ~0.25)")

    print(f"\nDone! Files saved to {out_dir}")
