"""
model_b_train.py  —  Model B: Distractor & Hint Generator
==========================================================
NUCES AL2002 Spring 2026

WHAT THIS FILE DOES
--------------------
Part 1 — Distractor Generation
  - Extracts candidate words/phrases from each article
  - Labels: actual RACE wrong options = positive (good distractor)
             unrelated passage phrases = negative (bad distractor)
  - Features per candidate: TF-IDF cosine sim to answer, character
    overlap, token coverage, passage frequency, length, answer sim
  - Trains Logistic Regression + Random Forest ranker
  - Evaluates: Precision, Recall, F1, Confusion Matrix, Accuracy

Part 2 — Hint Generation
  - Splits article into sentences
  - Features per sentence: keyword overlap, cosine sim, position,
    length, whether it contains answer tokens
  - Labels: sentence containing answer = positive hint
  - Trains Logistic Regression scorer
  - At inference: top sentence = Hint 3, middle = Hint 2, lowest = Hint 1
  - Evaluates: Precision@K, R² for regression scorer

Run:
    python src/model_b_train.py
"""

import os, sys, re, time, joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report,
                             confusion_matrix, r2_score)
from sklearn.utils.class_weight import compute_class_weight

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataLoader import BASE_DIR, load_data
from processing import clean, split_sentences

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR  = os.path.join(BASE_DIR, "data",   "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "model_b")
os.makedirs(MODEL_DIR, exist_ok=True)

STOPWORDS = {
    "a","an","the","is","it","in","on","at","to","of","and","or","but",
    "was","were","are","be","been","being","have","has","had","do","does",
    "did","will","would","could","should","may","might","shall","that",
    "this","these","those","with","for","from","by","as","not","no","so",
    "if","then","than","its","their","there","they","we","you","he","she",
    "i","my","your","his","her","our","which","who","what","when","where",
    "how","all","each","every","both","more","also","just","about","up",
    "out","into","over","after","before","between","through","during","s"
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def jaccard(a, b):
    sa, sb = set(str(a).split()), set(str(b).split())
    return len(sa & sb) / (len(sa | sb) + 1e-9)


def char_overlap(a, b):
    """Character-level bigram overlap."""
    def bigrams(s):
        return set(s[i:i+2] for i in range(len(s)-1))
    ba, bb = bigrams(a), bigrams(b)
    return len(ba & bb) / (len(ba | bb) + 1e-9)


def token_coverage(source, target):
    """Fraction of target tokens that appear in source."""
    t_words = set(target.split()) - STOPWORDS
    if not t_words:
        return 0.0
    return len(t_words & set(source.split())) / len(t_words)


def extract_candidates(article, answer):
    """
    Words and short phrases from the passage that could stand in for the answer.
    They have about as many words as the answer, never cross a sentence end and
    never start or end with a stopword.
    """
    ans_words = set(clean(answer).split())
    size      = min(max(len(ans_words), 1), 5)
    banned    = ans_words - STOPWORDS or ans_words

    found = {}
    for sentence in split_sentences(article):
        words = clean(sentence).split()
        for n in range(max(1, size - 1), size + 2):
            for i in range(len(words) - n + 1):
                gram = words[i:i + n]
                if gram[0] in STOPWORDS or gram[-1] in STOPWORDS:
                    continue
                if len(gram[0]) < 3 or len(gram[-1]) < 3 or banned & set(gram):
                    continue
                found[' '.join(gram)] = None
    return list(found)


# ─────────────────────────────────────────────────────────────────────────────
# DISTRACTORS
# ─────────────────────────────────────────────────────────────────────────────

def build_distractor_dataset(df, n_neg_per_pos=2, sample_size=None):
    """RACE wrong options are positives, unrelated passage phrases negatives."""
    if sample_size:
        df = df.sample(min(sample_size, len(df)), random_state=RANDOM_STATE)

    rng, rows = np.random.RandomState(RANDOM_STATE), []
    for _, row in df.iterrows():
        opts  = {o: clean(row[o]) for o in ['A', 'B', 'C', 'D']}
        ans   = opts[row['answer']]
        wrong = [v for k, v in opts.items() if k != row['answer'] and v]
        base  = {'article': clean(row['article']), 'question': clean(row['question']),
                 'answer_text': ans}

        rows += [{**base, 'candidate': dist, 'label': 1} for dist in wrong]

        option_words = set(' '.join(opts.values()).split()) - STOPWORDS
        negatives = [c for c in extract_candidates(row['article'], ans)
                     if not option_words & set(c.split())]
        rng.shuffle(negatives)
        rows += [{**base, 'candidate': cand, 'label': 0}
                 for cand in negatives[:len(wrong) * n_neg_per_pos]]

    return pd.DataFrame(rows)


def distractor_features(df):
    """8 features per candidate; the README lists them in this order."""
    rows = []
    for r in df.itertuples(index=False):
        ans_jaccard = jaccard(r.candidate, r.answer_text)
        rows.append([
            ans_jaccard,
            char_overlap(r.candidate, r.answer_text),
            token_coverage(r.article, r.candidate),
            token_coverage(r.question, r.candidate),
            len(r.candidate) / 50.0,
            len(r.candidate.split()) / 10.0,
            jaccard(r.candidate, r.question),
            1.0 - ans_jaccard,
        ])
    return np.array(rows, dtype=float).reshape(-1, 8)


def generate_distractors(article, question, answer, ranker, top_k=3):
    """
    Up to top_k passage phrases, best ranked first, with no word in common.
    Returns fewer when the passage is too short to supply them.
    """
    candidates = extract_candidates(article, answer)
    if not candidates:
        return []

    probs = ranker.predict_proba(distractor_features(pd.DataFrame({
        'article':     clean(article),
        'question':    clean(question),
        'answer_text': clean(answer),
        'candidate':   candidates,
    })))[:, 1]

    chosen, used = [], set()
    for idx in np.argsort(-probs, kind='stable'):
        words = set(candidates[idx].split()) - STOPWORDS
        if words & used:
            continue
        chosen.append(candidates[idx])
        used |= words
        if len(chosen) == top_k:
            break
    return chosen


# ─────────────────────────────────────────────────────────────────────────────
# HINTS
# ─────────────────────────────────────────────────────────────────────────────

def hint_features(sentences, question, answer):
    """8 features per cleaned sentence; the README lists them in this order."""
    n, ans_words = len(sentences), set(answer.split()) - STOPWORDS
    return np.array([[
        jaccard(sent, question),
        token_coverage(sent, question),
        i / (n - 1 + 1e-9),
        len(sent) / 50.0,
        len(ans_words & set(sent.split())) / (len(ans_words) + 1e-9),
        len(question.split()) / 10.0,
        len(sent.split()) / 20.0,
        jaccard(sent, answer),
    ] for i, sent in enumerate(sentences)], dtype=float).reshape(-1, 8)


def build_hint_dataset(df, sample_size=None):
    """One row per sentence; label 1 when it holds over 30% of the answer's words."""
    if sample_size:
        df = df.sample(min(sample_size, len(df)), random_state=RANDOM_STATE)

    blocks = []
    for _, row in df.iterrows():
        sents = [clean(s) for s in split_sentences(row['article'])]
        if sents:
            blocks.append(hint_features(sents, clean(row['question']),
                                        clean(row[row['answer']])))
    data = pd.DataFrame(np.vstack(blocks), columns=[f'f{i}' for i in range(1, 9)])
    data['label'] = (data['f5'] > 0.3).astype(int)
    return data


def generate_hints(article, question, answer, scorer, n_hints=3):
    """Sentences from the passage, least revealing first."""
    sents = split_sentences(article)
    if not sents:
        return ["Read the passage carefully."] * n_hints

    feats = hint_features([clean(s) for s in sents], clean(question), clean(answer))
    probs = scorer.predict_proba(feats)[:, 1]

    hints = list(dict.fromkeys(sents[i] for i in np.argsort(-probs, kind='stable')))[:n_hints]
    hints += ["Read the passage carefully."] * (n_hints - len(hints))
    return hints[::-1]


def precision_at_k(y_true, y_probs, k=3):
    idx = np.argsort(y_probs)[::-1][:k]
    return y_true[idx].mean()


# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE HELPERS  (used by inference.py)
# ─────────────────────────────────────────────────────────────────────────────

def load_model_b(ranker: str = "rf") -> dict:
    """Load the trained distractor ranker ('rf' or 'lr') and the hint scorer."""
    return {
        "ranker": joblib.load(os.path.join(MODEL_DIR, f"distractor_{ranker}.pkl")),
        "scorer": joblib.load(os.path.join(MODEL_DIR, "hint_scorer_lr.pkl")),
    }


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING  (only runs when executed directly)
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ─────────────────────────────────────────────────────────────────────────────
    # 1. LOAD DATA
    # ─────────────────────────────────────────────────────────────────────────────
    print("=" * 60)
    print("  Model B Training — Distractor & Hint Generator")
    print("=" * 60)
    print("\n[1] Loading data...")

    train_raw, val_raw, test_raw = load_data()

    for df in (train_raw, val_raw, test_raw):
        for col in ['article', 'question', 'A', 'B', 'C', 'D', 'answer']:
            df[col] = df[col].fillna("").astype(str)

    print(f"  Train : {len(train_raw):,} questions")
    print(f"  Val   : {len(val_raw):,} questions")


    # ─────────────────────────────────────────────────────────────────────────────
    # 2. BUILD DISTRACTOR TRAINING DATA
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n[2] Building distractor training dataset...")


    t0 = time.time()
    dist_train = build_distractor_dataset(train_raw, sample_size=15000)
    dist_val   = build_distractor_dataset(val_raw,   sample_size=2000)
    print(f"  Train samples : {len(dist_train):,}  |  label mean: {dist_train['label'].mean():.3f}")
    print(f"  Val   samples : {len(dist_val):,}  ({time.time()-t0:.1f}s)")


    # ─────────────────────────────────────────────────────────────────────────────
    # 3. DISTRACTOR FEATURES
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n[3] Engineering distractor features...")


    t0 = time.time()
    Xd_train = distractor_features(dist_train)
    Xd_val   = distractor_features(dist_val)
    yd_train = dist_train['label'].values
    yd_val   = dist_val['label'].values
    print(f"  Feature matrix : {Xd_train.shape}  ({time.time()-t0:.1f}s)")

    cw_arr = compute_class_weight("balanced", classes=np.array([0,1]), y=yd_train)
    cw_d   = {0: cw_arr[0], 1: cw_arr[1]}
    print(f"  Class weights  : {cw_d}")


    # ─────────────────────────────────────────────────────────────────────────────
    # 4. TRAIN DISTRACTOR RANKER
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n[4] Training distractor rankers...")

    # 4a. Logistic Regression
    print("  [LR] Distractor ranker...")
    t0 = time.time()
    dist_lr = LogisticRegression(C=1.0, class_weight=cw_d,
                                 max_iter=500, random_state=RANDOM_STATE)
    dist_lr.fit(Xd_train, yd_train)
    dlr_preds = dist_lr.predict(Xd_val)
    dlr_probs = dist_lr.predict_proba(Xd_val)[:, 1]

    dlr_acc  = accuracy_score(yd_val, dlr_preds)
    dlr_f1   = f1_score(yd_val, dlr_preds, average="macro")
    dlr_prec = precision_score(yd_val, dlr_preds, zero_division=0)
    dlr_rec  = recall_score(yd_val, dlr_preds, zero_division=0)
    print(f"  Done ({time.time()-t0:.1f}s) | Acc:{dlr_acc:.4f} P:{dlr_prec:.4f} R:{dlr_rec:.4f} F1:{dlr_f1:.4f}")
    print(classification_report(yd_val, dlr_preds,
          target_names=["bad_distractor","good_distractor"], zero_division=0))
    print("  Confusion Matrix:\n", confusion_matrix(yd_val, dlr_preds))

    # 4b. Random Forest
    print("  [RF] Distractor ranker...")
    t0 = time.time()
    dist_rf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                      class_weight=cw_d,
                                      random_state=RANDOM_STATE, n_jobs=1)
    dist_rf.fit(Xd_train, yd_train)
    drf_preds = dist_rf.predict(Xd_val)
    drf_probs = dist_rf.predict_proba(Xd_val)[:, 1]

    drf_acc  = accuracy_score(yd_val, drf_preds)
    drf_f1   = f1_score(yd_val, drf_preds, average="macro")
    drf_prec = precision_score(yd_val, drf_preds, zero_division=0)
    drf_rec  = recall_score(yd_val, drf_preds, zero_division=0)
    print(f"  Done ({time.time()-t0:.1f}s) | Acc:{drf_acc:.4f} P:{drf_prec:.4f} R:{drf_rec:.4f} F1:{drf_f1:.4f}")
    print(classification_report(yd_val, drf_preds,
          target_names=["bad_distractor","good_distractor"], zero_division=0))
    print("  Confusion Matrix:\n", confusion_matrix(yd_val, drf_preds))

    print("\n  RF Feature importances (distractor features):")
    feat_names = ["jaccard_ans","char_overlap","art_coverage","q_coverage",
                  "cand_len","cand_words","jaccard_q","ans_diff"]
    for name, imp in sorted(zip(feat_names, dist_rf.feature_importances_),
                            key=lambda x: x[1], reverse=True):
        print(f"    {name:<20} {imp:.4f}")


    # ─────────────────────────────────────────────────────────────────────────────
    # 5. DISTRACTOR GENERATION EVALUATION
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n[5] Distractor generation evaluation on val set (20 samples)...")


    sample_val = val_raw.sample(min(20, len(val_raw)), random_state=RANDOM_STATE)
    hits, total_dist = 0, 0

    print(f"\n  {'Question':<45} {'Correct Answer':<20} {'Generated Distractors'}")
    print(f"  {'-'*100}")

    for _, row in sample_val.iterrows():
        art   = row['article']
        q     = row['question']
        ans   = row[row['answer']]
        wrong = [row[o] for o in ['A','B','C','D'] if o != row['answer']]

        gen = generate_distractors(art, q, ans, dist_rf, top_k=3)

        for g in gen:
            for w in wrong:
                if jaccard(clean(g), clean(w)) > 0.1:
                    hits += 1
                    break
        total_dist += len(gen)

        q_short   = q[:44]
        ans_short = ans[:19]
        print(f"  {q_short:<45} {ans_short:<20} {gen}")

    distractor_precision = hits / max(total_dist, 1)
    print(f"\n  Distractor overlap precision (Jaccard>0.1): {distractor_precision:.4f}")
    print(f"  (Measures how often generated distractors resemble real RACE distractors)")


    # ─────────────────────────────────────────────────────────────────────────────
    # 6. BUILD HINT TRAINING DATA
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n[6] Building hint training dataset...")


    t0 = time.time()
    hint_train = build_hint_dataset(train_raw, sample_size=10000)
    hint_val   = build_hint_dataset(val_raw,   sample_size=1500)
    print(f"  Train sentences : {len(hint_train):,}  |  label mean: {hint_train['label'].mean():.3f}")
    print(f"  Val   sentences : {len(hint_val):,}  ({time.time()-t0:.1f}s)")

    FEAT_COLS = ['f1','f2','f3','f4','f5','f6','f7','f8']
    Xh_train = hint_train[FEAT_COLS].values
    Xh_val   = hint_val[FEAT_COLS].values
    yh_train = hint_train['label'].values
    yh_val   = hint_val['label'].values

    cw_h_arr = compute_class_weight("balanced", classes=np.array([0,1]), y=yh_train)
    cw_h     = {0: cw_h_arr[0], 1: cw_h_arr[1]}


    # ─────────────────────────────────────────────────────────────────────────────
    # 7. TRAIN HINT SCORER
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n[7] Training hint scorer (Logistic Regression)...")
    t0 = time.time()
    hint_lr = LogisticRegression(C=1.0, class_weight=cw_h,
                                 max_iter=500, random_state=RANDOM_STATE)
    hint_lr.fit(Xh_train, yh_train)
    hlr_preds = hint_lr.predict(Xh_val)
    hlr_probs = hint_lr.predict_proba(Xh_val)[:, 1]

    hlr_acc  = accuracy_score(yh_val, hlr_preds)
    hlr_f1   = f1_score(yh_val, hlr_preds, average="macro")
    hlr_prec = precision_score(yh_val, hlr_preds, zero_division=0)
    hlr_rec  = recall_score(yh_val, hlr_preds, zero_division=0)
    r2       = r2_score(yh_val, hlr_probs)

    print(f"  Done ({time.time()-t0:.1f}s)")
    print(f"  Acc:{hlr_acc:.4f}  P:{hlr_prec:.4f}  R:{hlr_rec:.4f}  F1:{hlr_f1:.4f}  R²:{r2:.4f}")
    print(classification_report(yh_val, hlr_preds,
          target_names=["weak_hint","strong_hint"], zero_division=0))


    pak = precision_at_k(yh_val, hlr_probs, k=3)
    print(f"  Precision@3 (top-3 hint sentences): {pak:.4f}")


    # ─────────────────────────────────────────────────────────────────────────────
    # 8. HINT GENERATION DEMO
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n[8] Hint generation demo (5 samples)...")


    sample5 = val_raw.sample(min(5, len(val_raw)), random_state=RANDOM_STATE)
    for _, row in sample5.iterrows():
        art   = row['article']
        q     = row['question']
        ans   = row[row['answer']]
        hints = generate_hints(art, q, ans, hint_lr)
        print(f"\n  Q : {q[:80]}")
        print(f"  A : {ans[:60]}")
        print(f"  Hint 1 (vague)   : {hints[0][:100]}")
        print(f"  Hint 2 (medium)  : {hints[1][:100]}")
        print(f"  Hint 3 (explicit): {hints[2][:100]}")


    # ─────────────────────────────────────────────────────────────────────────────
    # 9. SUMMARY
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  SUMMARY — Model B Evaluation")
    print("=" * 60)
    print("\n  DISTRACTOR RANKER")
    print(f"  {'Model':<8} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"  {'-'*50}")
    print(f"  {'LR':<8} {dlr_acc:>10.4f} {dlr_prec:>10.4f} {dlr_rec:>10.4f} {dlr_f1:>10.4f}")
    print(f"  {'RF':<8} {drf_acc:>10.4f} {drf_prec:>10.4f} {drf_rec:>10.4f} {drf_f1:>10.4f}")
    print(f"\n  Distractor overlap precision : {distractor_precision:.4f}")
    print(f"\n  HINT SCORER (Logistic Regression)")
    print(f"  Accuracy   : {hlr_acc:.4f}")
    print(f"  Precision  : {hlr_prec:.4f}")
    print(f"  Recall     : {hlr_rec:.4f}")
    print(f"  F1         : {hlr_f1:.4f}")
    print(f"  R² Score   : {r2:.4f}")
    print(f"  Precision@3: {pak:.4f}")


    # ─────────────────────────────────────────────────────────────────────────────
    # 10. SAVE ARTIFACTS
    # ─────────────────────────────────────────────────────────────────────────────
    print("\n[10] Saving artifacts...")
    joblib.dump(dist_lr,  os.path.join(MODEL_DIR, "distractor_lr.pkl"))
    joblib.dump(dist_rf,  os.path.join(MODEL_DIR, "distractor_rf.pkl"))
    joblib.dump(hint_lr,  os.path.join(MODEL_DIR, "hint_scorer_lr.pkl"))

    eval_df = pd.DataFrame([
        {"component": "Distractor LR", "accuracy": dlr_acc, "precision": dlr_prec,
         "recall": dlr_rec, "f1": dlr_f1, "r2": None, "precision_at_3": None},
        {"component": "Distractor RF", "accuracy": drf_acc, "precision": drf_prec,
         "recall": drf_rec, "f1": drf_f1, "r2": None, "precision_at_3": None},
        {"component": "Hint Scorer LR", "accuracy": hlr_acc, "precision": hlr_prec,
         "recall": hlr_rec, "f1": hlr_f1, "r2": r2, "precision_at_3": pak},
    ])
    eval_df.to_csv(os.path.join(MODEL_DIR, "model_b_eval.csv"), index=False)

    print(f"  Saved to {MODEL_DIR}")
    print("\nDone! Next step: build the Streamlit UI (ui/app.py)")


if __name__ == "__main__":
    main()
