<<<<<<< HEAD
"""
processing.py — RACE Dataset Preprocessing
==========================================
Key improvement over v1: instead of blindly taking article[:500],
we extract the TOP-3 most relevant sentences from the full article
for each (question + option) pair using Jaccard word overlap.
This is the single biggest accuracy driver for classical ML on RACE.
"""
=======
import re
import os
import sys
import pandas as pd

# Make dataLoader importable regardless of CWD.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataLoader import load_data, BASE_DIR

ARTICLE_TRUNC = 500  # chars kept from article when building `combined`

>>>>>>> 8c0ffb2b31a2d9cc814a1ec130107c39e5c5f6b2

import re
import os
import pandas as pd
import numpy as np
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataLoader import load_data, BASE_DIR


# ── Text Cleaning ──────────────────────────────────────────────────────────────
def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)  # remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    return text


<<<<<<< HEAD
# ── Smart Sentence Extraction ──────────────────────────────────────────────────
def get_relevant_sentences(article_clean, query_clean, top_k=3):
    """
    Split article into sentences, score each by Jaccard overlap with the
    query (question + option), return top-k joined as a string.
    Falls back to first 600 chars if article is too short.
    """
    # Split on period / exclamation / question mark
    sentences = re.split(r'(?<=[.!?])\s+', article_clean)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 8]

    if len(sentences) <= top_k:
        return article_clean[:600]

    query_words = set(query_clean.split())
    if not query_words:
        return ' '.join(sentences[:top_k])

    scores = []
    for sent in sentences:
        sent_words = set(sent.split())
        overlap = len(query_words & sent_words)
        union   = len(query_words | sent_words)
        scores.append(overlap / (union + 1e-9))

    # Take top_k indices, preserve original order for readability
    top_idx = sorted(
        sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    )
    return ' '.join(sentences[i] for i in top_idx)


# ── Option Expansion ───────────────────────────────────────────────────────────
def expand_options(df):
    """
    Creates 4 rows per question (one per option A/B/C/D).
    combined = top relevant sentences + question (x3) + option (x3)
    Repeating question/option gives TF-IDF more signal on the important tokens.
    """
=======
def expand_options(df):
    article_clean  = df['article'].apply(clean).reset_index(drop=True)
    question_clean = df['question'].apply(clean).reset_index(drop=True)
    answer_series  = df['answer'].reset_index(drop=True)

>>>>>>> 8c0ffb2b31a2d9cc814a1ec130107c39e5c5f6b2
    dfs = []

    # Pre-clean columns once (avoid repeating .apply per option)
    art_clean = df['article'].apply(clean)
    q_clean   = df['question'].apply(clean)
    A_clean   = df['A'].apply(clean)
    B_clean   = df['B'].apply(clean)
    C_clean   = df['C'].apply(clean)
    D_clean   = df['D'].apply(clean)
    opt_map   = {'A': A_clean, 'B': B_clean, 'C': C_clean, 'D': D_clean}

    for option in ['A', 'B', 'C', 'D']:
<<<<<<< HEAD
        opt_clean = opt_map[option]

        # Build query = question + option for sentence scoring
        query = q_clean + ' ' + opt_clean

        # Extract relevant sentences row-by-row
        context = pd.Series([
            get_relevant_sentences(art_clean.iloc[i], query.iloc[i], top_k=3)
            for i in range(len(df))
        ], index=df.index)

        # combined: context + question repeated 3x + option repeated 3x
        combined = (
            context + ' ' +
            q_clean + ' ' + q_clean + ' ' + q_clean + ' ' +
            opt_clean + ' ' + opt_clean + ' ' + opt_clean
        )

        temp = pd.DataFrame({
            'article':      art_clean,
            'question':     q_clean,
            'option_text':  opt_clean,
            'option_label': option,
            'combined':     combined,
            'label':        (df['answer'] == option).astype(int)
        }, index=df.index)

        dfs.append(temp)

    return pd.concat(dfs, ignore_index=True)
=======
        option_clean = df[option].apply(clean).reset_index(drop=True)
        temp = pd.DataFrame({
            'article':      article_clean,
            'question':     question_clean,
            'option_text':  option_clean,
            'option_label': option,
            'combined':     article_clean.str[:ARTICLE_TRUNC] + ' ' + question_clean + ' ' + option_clean,
            'label':        (answer_series == option).astype(int),
        })
        dfs.append(temp)

    return (
        pd.concat(dfs, ignore_index=True)
          .sample(frac=1, random_state=42)
          .reset_index(drop=True)
    )

>>>>>>> 8c0ffb2b31a2d9cc814a1ec130107c39e5c5f6b2


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    out_dir = os.path.join(BASE_DIR, 'data', 'processed')
    os.makedirs(out_dir, exist_ok=True)

    train, val, test = load_data()

    print("\nExpanding options (this takes ~2-3 min due to sentence extraction)...")
    train_exp = expand_options(train)
    print(f"  Train expanded: {len(train_exp):,} rows")
    val_exp = expand_options(val)
    print(f"  Val expanded  : {len(val_exp):,} rows")
    test_exp = expand_options(test)
    print(f"  Test expanded : {len(test_exp):,} rows")

<<<<<<< HEAD
    print(f"\nLabel balance (should be ~0.25): {train_exp['label'].mean():.3f}")

    out_dir = os.path.join(BASE_DIR, 'data', 'processed')
    os.makedirs(out_dir, exist_ok=True)

    train_exp.to_csv(os.path.join(out_dir, 'train_expanded.csv'), index=False)
    val_exp.to_csv(  os.path.join(out_dir, 'val_expanded.csv'),   index=False)
    test_exp.to_csv( os.path.join(out_dir, 'test_expanded.csv'),  index=False)

    print(f"\nDone! Files saved to {out_dir}")
=======
    print("\nLabel balance (should be ~0.25):", round(train_exp['label'].mean(), 4))
    print("Train shape:", train_exp.shape)
    print("Val   shape:", val_exp.shape)
    print("Test  shape:", test_exp.shape)

    train_exp.to_csv(os.path.join(out_dir, 'train_expanded.csv'), index=False)
    val_exp.to_csv  (os.path.join(out_dir, 'val_expanded.csv'),   index=False)
    test_exp.to_csv (os.path.join(out_dir, 'test_expanded.csv'),  index=False)

    print(f"\nDone! Files saved to {out_dir}")
>>>>>>> 8c0ffb2b31a2d9cc814a1ec130107c39e5c5f6b2
