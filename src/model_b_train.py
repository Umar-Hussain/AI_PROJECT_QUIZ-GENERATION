"""
model_b_train.py  —  Model B: Distractor & Hint Generator
==========================================================
NUCES AL2002 Spring 2026

WHAT THIS FILE DOES
--------------------
Part 1 — Distractor Generation
  - Extracts candidate words/phrases from each article
  - Labels: actual RACE wrong options = positive (good distractor)
             random article words      = negative (bad distractor)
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
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report,
                             confusion_matrix, r2_score)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import cross_val_score
from scipy.sparse import csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataLoader import BASE_DIR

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

def clean(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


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


def split_sentences(text):
    sents = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sents if len(s.strip()) > 10]


def extract_content_words(text, min_len=3):
    """Extract non-stopword tokens of at least min_len characters."""
    words = re.findall(r'\b[a-z]{%d,}\b' % min_len, text.lower())
    return [w for w in words if w not in STOPWORDS]


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  Model B Training — Distractor & Hint Generator")
print("=" * 60)
print("\n[1] Loading data...")

# Load original (non-expanded) splits via dataLoader
from dataLoader import load_data
train_raw, val_raw, test_raw = load_data()

# We need the original RACE options as ground-truth distractors
for df in (train_raw, val_raw, test_raw):
    for col in ['article', 'question', 'A', 'B', 'C', 'D', 'answer']:
        df[col] = df[col].fillna("").astype(str)

print(f"  Train : {len(train_raw):,} questions")
print(f"  Val   : {len(val_raw):,} questions")


# ─────────────────────────────────────────────────────────────────────────────
# 2. BUILD DISTRACTOR TRAINING DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2] Building distractor training dataset...")

def build_distractor_dataset(df, n_neg_per_pos=2, sample_size=None):
    """
    For each question:
      correct  = the answer option text
      positives = the 3 wrong RACE options  (label=1, good distractor)
      negatives = random content words from article NOT matching any option
                  (label=0, bad distractor)

    Returns DataFrame with columns:
      article, question, answer_text, candidate, label, + feature cols
    """
    if sample_size:
        df = df.sample(min(sample_size, len(df)), random_state=RANDOM_STATE)

    rows = []
    for _, row in df.iterrows():
        art    = clean(row['article'])
        q      = clean(row['question'])
        ans    = clean(row[row['answer']])          # correct option text
        opts   = {o: clean(row[o]) for o in ['A','B','C','D']}
        wrong  = [v for k, v in opts.items() if k != row['answer']]

        # ── positive examples: actual RACE distractors ──
        for dist in wrong:
            if dist.strip():
                rows.append({
                    'article': art, 'question': q,
                    'answer_text': ans, 'candidate': dist, 'label': 1
                })

        # ── negative examples: random article content words ──
        content_words = extract_content_words(art)
        freq = Counter(content_words)
        # exclude words that appear in any option
        all_opt_words = set(' '.join(opts.values()).split())
        candidates_neg = [w for w in set(content_words)
                          if w not in all_opt_words and len(w) > 4]
        # sample negatives
        np.random.shuffle(candidates_neg)
        for cand in candidates_neg[:len(wrong) * n_neg_per_pos]:
            rows.append({
                'article': art, 'question': q,
                'answer_text': ans, 'candidate': cand, 'label': 0
            })

    return pd.DataFrame(rows)


t0 = time.time()
dist_train = build_distractor_dataset(train_raw, sample_size=15000)
dist_val   = build_distractor_dataset(val_raw,   sample_size=2000)
print(f"  Train samples : {len(dist_train):,}  |  label mean: {dist_train['label'].mean():.3f}")
print(f"  Val   samples : {len(dist_val):,}  ({time.time()-t0:.1f}s)")


# ─────────────────────────────────────────────────────────────────────────────
# 3. DISTRACTOR FEATURES
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3] Engineering distractor features...")

def distractor_features(df):
    """
    8 features per candidate:
      f1  Jaccard(candidate, answer)          — similarity to answer
      f2  char_overlap(candidate, answer)     — character-level sim
      f3  token_coverage(article, candidate)  — is it from the article?
      f4  token_coverage(question, candidate) — related to question?
      f5  candidate length / 50
      f6  candidate word count / 10
      f7  Jaccard(candidate, question)        — question relevance
      f8  answer similarity inverse           — how DIFFERENT from answer
    """
    f1 = df.apply(lambda r: jaccard(r['candidate'], r['answer_text']), axis=1)
    f2 = df.apply(lambda r: char_overlap(r['candidate'], r['answer_text']), axis=1)
    f3 = df.apply(lambda r: token_coverage(r['article'], r['candidate']), axis=1)
    f4 = df.apply(lambda r: token_coverage(r['question'], r['candidate']), axis=1)
    f5 = df['candidate'].str.len() / 50.0
    f6 = df['candidate'].str.split().str.len() / 10.0
    f7 = df.apply(lambda r: jaccard(r['candidate'], r['question']), axis=1)
    f8 = 1.0 - f1   # inverse of answer similarity

    return np.column_stack([f1, f2, f3, f4, f5, f6, f7, f8])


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
                                  random_state=RANDOM_STATE, n_jobs=-1)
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

# Feature importance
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

def generate_distractors(article, question, answer, ranker, top_k=3):
    """
    Given article+question+answer, extract candidate words from article,
    rank them with the trained ranker, return top_k as distractors.
    """
    art_c = clean(article)
    ans_c = clean(answer)
    q_c   = clean(question)

    content = extract_content_words(art_c)
    ans_words = set(ans_c.split())
    candidates = list(set(w for w in content
                          if w not in ans_words and len(w) > 3))

    if not candidates:
        return ["[no candidate]"] * top_k

    rows = pd.DataFrame({
        'article':     [art_c] * len(candidates),
        'question':    [q_c]   * len(candidates),
        'answer_text': [ans_c] * len(candidates),
        'candidate':   candidates,
    })
    feats = distractor_features(rows)
    probs = ranker.predict_proba(feats)[:, 1]

    # rank by probability, pick top_k diverse candidates
    ranked_idx = np.argsort(probs)[::-1]
    chosen, chosen_words = [], set()
    for idx in ranked_idx:
        cand = candidates[idx]
        cand_set = set(cand.split())
        if not cand_set & chosen_words:   # diversity filter
            chosen.append(cand)
            chosen_words |= cand_set
        if len(chosen) == top_k:
            break

    while len(chosen) < top_k:
        chosen.append("[no candidate]")
    return chosen


# Evaluate: how often is the correct RACE distractor in top-3?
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

    # hit: any generated distractor overlaps with a real RACE distractor
    for g in gen:
        for w in wrong:
            if jaccard(clean(g), clean(w)) > 0.1:
                hits += 1
                break
    total_dist += 3

    q_short = q[:44]
    ans_short = ans[:19]
    print(f"  {q_short:<45} {ans_short:<20} {gen}")

distractor_precision = hits / total_dist
print(f"\n  Distractor overlap precision (Jaccard>0.1): {distractor_precision:.4f}")
print(f"  (Measures how often generated distractors resemble real RACE distractors)")


# ─────────────────────────────────────────────────────────────────────────────
# 6. BUILD HINT TRAINING DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[6] Building hint training dataset...")

def build_hint_dataset(df, sample_size=None):
    """
    For each question:
      sentences from article that CONTAIN answer tokens → label=1 (good hint)
      sentences that do NOT contain answer tokens       → label=0 (bad hint)

    Features per sentence:
      f1  Jaccard(sentence, question)
      f2  token_coverage(question, sentence)
      f3  sentence position (0=first, 1=last)
      f4  sentence length / 50
      f5  answer token overlap ratio
      f6  question word count / 10
      f7  sentence word count / 20
      f8  Jaccard(sentence, answer)
    """
    if sample_size:
        df = df.sample(min(sample_size, len(df)), random_state=RANDOM_STATE)

    rows = []
    for _, row in df.iterrows():
        art  = clean(row['article'])
        q    = clean(row['question'])
        ans  = clean(row[row['answer']])
        sents = split_sentences(art)
        if not sents:
            continue

        ans_words = set(ans.split()) - STOPWORDS
        n = len(sents)

        for i, sent in enumerate(sents):
            sent_words = set(sent.split()) - STOPWORDS
            ans_overlap = len(ans_words & sent_words) / (len(ans_words) + 1e-9)
            label = 1 if ans_overlap > 0.3 else 0

            rows.append({
                'sentence':  sent,
                'question':  q,
                'answer':    ans,
                'label':     label,
                'f1': jaccard(sent, q),
                'f2': token_coverage(q, sent),
                'f3': i / (n - 1 + 1e-9),
                'f4': len(sent) / 50.0,
                'f5': ans_overlap,
                'f6': len(q.split()) / 10.0,
                'f7': len(sent.split()) / 20.0,
                'f8': jaccard(sent, ans),
            })

    return pd.DataFrame(rows)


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

# R² score: how well predicted probabilities correlate with true labels
r2 = r2_score(yh_val, hlr_probs)

print(f"  Done ({time.time()-t0:.1f}s)")
print(f"  Acc:{hlr_acc:.4f}  P:{hlr_prec:.4f}  R:{hlr_rec:.4f}  F1:{hlr_f1:.4f}  R²:{r2:.4f}")
print(classification_report(yh_val, hlr_preds,
      target_names=["weak_hint","strong_hint"], zero_division=0))

# Precision@K: among top-K ranked sentences, how many are true hints?
def precision_at_k(y_true, y_probs, k=3):
    idx = np.argsort(y_probs)[::-1][:k]
    return y_true[idx].mean()

pak = precision_at_k(yh_val, hlr_probs, k=3)
print(f"  Precision@3 (top-3 hint sentences): {pak:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. HINT GENERATION DEMO
# ─────────────────────────────────────────────────────────────────────────────
print("\n[8] Hint generation demo (5 samples)...")

def generate_hints(article, question, answer, scorer, n_hints=3):
    """
    Returns [hint1, hint2, hint3]:
      hint1 = least explicit (low score, general context)
      hint2 = medium
      hint3 = most explicit (highest score, closest to answer)
    """
    art_c = clean(article)
    q_c   = clean(question)
    ans_c = clean(answer)
    sents = split_sentences(art_c)
    if not sents:
        return ["No hints available."] * n_hints

    n = len(sents)
    ans_words = set(ans_c.split()) - STOPWORDS

    feat_rows = []
    for i, sent in enumerate(sents):
        sent_words = set(sent.split()) - STOPWORDS
        ans_overlap = len(ans_words & sent_words) / (len(ans_words) + 1e-9)
        feat_rows.append([
            jaccard(sent, q_c),
            token_coverage(q_c, sent),
            i / (n - 1 + 1e-9),
            len(sent) / 50.0,
            ans_overlap,
            len(q_c.split()) / 10.0,
            len(sent.split()) / 20.0,
            jaccard(sent, ans_c),
        ])

    probs  = scorer.predict_proba(np.array(feat_rows))[:, 1]
    ranked = np.argsort(probs)[::-1]

    # pick top-n_hints unique sentences
    hints_raw = []
    for idx in ranked:
        if sents[idx] not in hints_raw:
            hints_raw.append(sents[idx])
        if len(hints_raw) == n_hints:
            break
    while len(hints_raw) < n_hints:
        hints_raw.append("Read the passage carefully.")

    # hint1=least explicit, hint3=most explicit
    return list(reversed(hints_raw))


sample5 = val_raw.sample(5, random_state=RANDOM_STATE)
for _, row in sample5.iterrows():
    art  = row['article']
    q    = row['question']
    ans  = row[row['answer']]
    hints = generate_hints(art, q, ans, hint_lr)
    print(f"\n  Q : {q[:80]}")
    print(f"  A : {ans[:60]}")
    print(f"  Hint 1 (vague)   : {hints[0][:100]}")
    print(f"  Hint 2 (medium)  : {hints[1][:100]}")
    print(f"  Hint 3 (explicit): {hints[2][:100]}")


<<<<<<< HEAD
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
=======

    return {
        "distractors": select_distractors(article, question, correct_answer, n=n_distractors, clf=models["dist_rf"]),
        "hints": generate_hints(article, question, correct_answer, clf=models["hint_gb"]),
    }
>>>>>>> 17535284aa44486355914373d2425efba19ff115


# ─────────────────────────────────────────────────────────────────────────────
# 10. SAVE ARTIFACTS
# ─────────────────────────────────────────────────────────────────────────────
print("\n[10] Saving artifacts...")
joblib.dump(dist_lr,  os.path.join(MODEL_DIR, "distractor_lr.pkl"))
joblib.dump(dist_rf,  os.path.join(MODEL_DIR, "distractor_rf.pkl"))
joblib.dump(hint_lr,  os.path.join(MODEL_DIR, "hint_scorer_lr.pkl"))

# Save evaluation results for report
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


# ─────────────────────────────────────────────────────────────────────────────
# 11. INFERENCE HELPERS  (imported by the UI)
# ─────────────────────────────────────────────────────────────────────────────

def get_distractors(article: str, question: str, answer: str,
                    model: str = "rf", top_k: int = 3) -> list[str]:
    """
    Returns top_k distractor strings for the given article+question+answer.
    model = 'rf' or 'lr'
    """
    ranker = joblib.load(os.path.join(MODEL_DIR, f"distractor_{model}.pkl"))
    return generate_distractors(article, question, answer, ranker, top_k=top_k)


def get_hints(article: str, question: str, answer: str) -> list[str]:
    """
    Returns [hint1, hint2, hint3] where hint1 is vague, hint3 is explicit.
    """
    scorer = joblib.load(os.path.join(MODEL_DIR, "hint_scorer_lr.pkl"))
    return generate_hints(article, question, answer, scorer, n_hints=3)