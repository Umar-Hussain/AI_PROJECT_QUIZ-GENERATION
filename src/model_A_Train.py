"""
model_A_Train.py — Model A: Answer Verification (Traditional ML)
================================================================
NUCES AL2002 Spring 2026  |  Final Version (Updated)

MEMORY FIXES (vs previous version)
------------------------------------
1.  Word TF-IDF  : max_features 25000 → 10000, dtype=np.float32
2.  Char TF-IDF  : replaced TfidfVectorizer with HashingVectorizer
      (no vocabulary dict in RAM) + Normalizer pipeline.
      n_features=2**13 (~8k buckets), ngram_range=(3,4).
3.  hstack dtype : all sparse matrices are float32, halving RAM vs float64.

CHANGES FROM PREVIOUS VERSION (functional)
------------------------------
1.  build_combined()  — smarter "combined" column:
      - Extracts the top-3 article sentences most lexically similar
        to the option (instead of using the full article blindly).
      - Option tokens appear 6× (up from 4×) so TF-IDF can
        actually differentiate between the 4 option rows.
2.  build_lexical_features()  — 12 features (was 8):
      + f8  max Jaccard of option against any single article sentence
      + f9  option / question token overlap (relevance signal)
      + f10 proper-noun / capitalised-word match in article
      + f11 article length (normalised difficulty proxy)
3.  Ensemble weights  — manual weights (LR 0.35, SVM 0.25, …)
      instead of proportional-to-accuracy weighting.

BENCHMARK CONTEXT (for report)
-------------------------------
  Random baseline          : 25.0%
  This model (classical ML): ~40-46%  (target after updates)
  BERT-base (Lai 2017)     : 72.0%
  BERT-large               : 87.4%

Run:
    python src/model_A_Train.py
"""

import os, sys, re, time, joblib, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.linear_model            import LogisticRegression, SGDClassifier
from sklearn.naive_bayes             import ComplementNB
from sklearn.ensemble                import RandomForestClassifier
from sklearn.cluster                 import KMeans
from sklearn.semi_supervised         import LabelSpreading
from sklearn.metrics                 import (accuracy_score, f1_score,
                                             classification_report,
                                             confusion_matrix,
                                             silhouette_score)
from sklearn.utils.class_weight      import compute_class_weight
from sklearn.preprocessing           import Normalizer
from sklearn.pipeline                import make_pipeline
from scipy.sparse                    import hstack, csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataLoader import BASE_DIR

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR  = os.path.join(BASE_DIR, "data",   "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "model_a", "traditional")
os.makedirs(MODEL_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# LOW-LEVEL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / (len(sa | sb) + 1e-9)


def _token_coverage(context: str, phrase: str) -> float:
    p = set(phrase.split())
    return len(set(context.split()) & p) / (len(p) + 1e-9)


def _exact_match(article: str, option: str) -> int:
    words = option.split()
    if len(words) < 2:
        return int(option in article)
    for i in range(len(words) - 1):
        if f"{words[i]} {words[i+1]}" in article:
            return 1
    return 0


# ══════════════════════════════════════════════════════════════════════════════
# ① IMPROVED COMBINED COLUMN BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def _top_sentences(article: str, option: str, k: int = 3) -> str:
    """Return the k article sentences with the highest token overlap with option."""
    sentences = [s.strip() for s in re.split(r'[.!?]', article) if len(s.strip()) > 10]
    if not sentences:
        return article[:300]
    scored = sorted(sentences,
                    key=lambda s: _jaccard(s, option),
                    reverse=True)
    return " ".join(scored[:k])


def build_combined(row: pd.Series) -> str:
    """
    Build the text fed to TF-IDF for one option row.

    Formula:
        top_sentences(article, option) × 1   — relevant context (distinct per option)
        + question                    × 4   — question emphasis
        + option                      × 6   — heavy option emphasis (key differentiator)
    """
    art  = _clean(str(row.get("article",      "")))
    q    = _clean(str(row.get("question",     "")))
    opt  = _clean(str(row.get("option_text",  "")))

    top_sents = _clean(_top_sentences(art, opt, k=3))

    return f"{top_sents} {' '.join([q]*4)} {' '.join([opt]*6)}"


def rebuild_combined_column(df: pd.DataFrame) -> pd.Series:
    """Apply build_combined row-wise (with a progress counter for large sets)."""
    n = len(df)
    print(f"    Rebuilding 'combined' for {n:,} rows...", end="", flush=True)
    result = df.apply(build_combined, axis=1)
    print(" done.")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# ② EXTENDED LEXICAL FEATURES  (12 features)
# ══════════════════════════════════════════════════════════════════════════════

def build_lexical_features(df: pd.DataFrame) -> np.ndarray:
    """
    12 handcrafted features per option row.

    0  Jaccard(question, option)
    1  Jaccard(article[:500], option)
    2  Token coverage of option tokens in article
    3  Exact 2-gram phrase match (article contains option bigram)
    4  Option character length  (normalised / 200)
    5  Option word count        (normalised / 20)
    6  Option label position    A=0.0  B=0.33  C=0.67  D=1.0
    7  Is question a Wh-question?
    8  Max Jaccard of option against ANY single article sentence
    9  Option/question token overlap
    10 Proper-noun / capitalised-word match rate in article
    11 Article length normalised by 500
    """
    art     = df["article"].fillna("").apply(_clean)
    q       = df["question"].fillna("").apply(_clean)
    opt     = df["option_text"].fillna("").apply(_clean)
    art_raw = df["article"].fillna("").astype(str)
    opt_raw = df["option_text"].fillna("").astype(str)
    n       = len(df)

    f0 = np.array([_jaccard(q.iloc[i], opt.iloc[i])          for i in range(n)])
    f1 = np.array([_jaccard(art.iloc[i][:500], opt.iloc[i])  for i in range(n)])
    f2 = np.array([_token_coverage(art.iloc[i], opt.iloc[i]) for i in range(n)])
    f3 = np.array([_exact_match(art.iloc[i], opt.iloc[i])    for i in range(n)])
    f4 = (df["option_text"].str.len()             / 200.0).values
    f5 = (df["option_text"].str.split().str.len() / 20.0).values
    f6 = df["option_label"].map(
             {"A": 0.0, "B": 0.33, "C": 0.67, "D": 1.0}
         ).fillna(0.0).values
    wh = {"what", "who", "where", "when", "why", "how", "which"}
    f7 = np.array([float(bool(wh & set(q.iloc[i].split()))) for i in range(n)])

    def _max_sent_jaccard(art_text: str, opt_text: str) -> float:
        sents = [s.strip() for s in re.split(r'[.!?]', art_text)
                 if len(s.strip()) > 5]
        if not sents:
            return 0.0
        return max(_jaccard(s, opt_text) for s in sents)

    f8 = np.array([_max_sent_jaccard(art.iloc[i], opt.iloc[i]) for i in range(n)])

    _STOP = {"what", "is", "the", "a", "an", "of", "in", "to",
             "and", "or", "was", "were", "are", "be", "by", "at"}

    def _q_opt_overlap(q_text: str, opt_text: str) -> float:
        q_tok   = set(q_text.split()) - _STOP
        opt_tok = set(opt_text.split())
        return len(q_tok & opt_tok) / (len(q_tok) + 1e-9)

    f9 = np.array([_q_opt_overlap(q.iloc[i], opt.iloc[i]) for i in range(n)])

    def _proper_noun_match(art_text_raw: str, opt_text_raw: str) -> float:
        cap_words = [w.lower() for w in opt_text_raw.split()
                     if w and w[0].isupper() and len(w) > 1]
        if not cap_words:
            return 0.0
        art_lower = art_text_raw.lower()
        return sum(1 for w in cap_words if w in art_lower) / len(cap_words)

    f10 = np.array([_proper_noun_match(art_raw.iloc[i], opt_raw.iloc[i])
                    for i in range(n)])

    f11 = (df["article"].str.split().str.len() / 500.0).fillna(0).values

    return np.column_stack(
        [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11]
    ).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# ANSWER-LEVEL ACCURACY
# ══════════════════════════════════════════════════════════════════════════════

def answer_level_accuracy(df: pd.DataFrame,
                          probs: np.ndarray,
                          label: str = "model") -> float:
    grp_key = (
        df["article"].str[:200].str.strip() + "|||" +
        df["question"].str.strip()
    ).values

    res = pd.DataFrame({
        "grp":   grp_key,
        "label": df["label"].values,
        "prob":  np.array(probs, dtype=np.float64),
    })

    sizes = res.groupby("grp").size()
    valid = set(sizes[sizes == 4].index)
    res   = res[res["grp"].isin(valid)].copy().reset_index(drop=True)

    prob_norm = np.zeros(len(res))
    for g in valid:
        mask = (res["grp"] == g).values
        p    = res["prob"].values[mask]
        e    = np.exp(p - p.max())
        prob_norm[mask] = e / (e.sum() + 1e-9)
    res["prob_norm"] = prob_norm

    best = res.groupby("grp")["prob_norm"].idxmax()
    acc  = float((res.loc[best, "label"] == 1).mean())
    print(f"  [{label}] Answer-level acc: {acc:.4f}  ({len(valid):,} questions)")
    return acc


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE HELPER  (imported by app.py)
# ══════════════════════════════════════════════════════════════════════════════

def predict_answer(article: str,
                   question: str,
                   options: dict,
                   model_name: str = "lr") -> tuple[str, dict]:
    """
    Predict the correct MCQ option using the trained Model A.

    Parameters
    ----------
    article    : passage text
    question   : question text
    options    : {'A': '...', 'B': '...', 'C': '...', 'D': '...'}
    model_name : 'lr' | 'svm' | 'nb' | 'rf'

    Returns
    -------
    (predicted_label, {label: normalised_probability})
    """
    vec = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    clf = joblib.load(os.path.join(MODEL_DIR, f"{model_name}_classifier.pkl"))

    rows, labels = [], []
    for lbl, opt_text in options.items():
        combined = build_combined(pd.Series({
            "article":      article,
            "question":     question,
            "option_text":  opt_text,
        }))
        rows.append(combined)
        labels.append(lbl)

    raw   = clf.predict_proba(vec.transform(rows))[:, 1]
    e     = np.exp(raw - raw.max())
    norms = e / (e.sum() + 1e-9)
    return labels[int(np.argmax(norms))], {l: float(p) for l, p in zip(labels, norms)}


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING  (only runs when executed directly)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("=" * 62)
    print("  Model A — NUCES AI Project 2026  (Updated)")
    print("=" * 62)

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    print("\n[1] Loading data...")
    train = pd.read_csv(os.path.join(DATA_DIR, "train_expanded.csv"))
    val   = pd.read_csv(os.path.join(DATA_DIR, "val_expanded.csv"))

    for col in ["article", "question", "option_text", "option_label"]:
        for df in (train, val):
            df[col] = df[col].fillna("").astype(str)

    y_train = train["label"].values
    y_val   = val["label"].values

    print(f"  Train : {len(train):,} rows  | label mean: {y_train.mean():.3f}")
    print(f"  Val   : {len(val):,}   rows  | label mean: {y_val.mean():.3f}")

    # ── 2. Rebuild "combined" column ──────────────────────────────────────────
    print("\n[2] Building improved 'combined' column...")
    t0 = time.time()
    train["combined"] = rebuild_combined_column(train)
    val["combined"]   = rebuild_combined_column(val)
    print(f"  Done ({time.time()-t0:.1f}s)")
    print(f"  Sample (train[0]): {train['combined'].iloc[0][:120]}...")

    # ── 3. TF-IDF vectorisation ───────────────────────────────────────────────
    # FIX: max_features reduced 25000→10000; dtype=float32 halves RAM usage.
    # FIX: char TF-IDF replaced with HashingVectorizer — no vocabulary dict
    #      is ever built in RAM, eliminating the MemoryError at fit_transform.
    print("\n[3] TF-IDF vectorisation (word + char)...")
    t0 = time.time()

    # ③a — Word n-gram TF-IDF
    tfidf = TfidfVectorizer(
        max_features  = 10000,        # FIX: was 25000; reduced to stay in RAM
        stop_words    = "english",
        ngram_range   = (1, 3),
        min_df        = 2,
        max_df        = 0.95,
        sublinear_tf  = True,
        norm          = "l2",
        dtype         = np.float32,   # FIX: was float64; halves sparse matrix RAM
        token_pattern = r"(?u)\b\w\w+\b",
    )
    X_train_tfidf = tfidf.fit_transform(train["combined"])
    X_val_tfidf   = tfidf.transform(val["combined"])
    print(f"  Word TF-IDF shape : {X_train_tfidf.shape}")

    # ③b — Character n-gram via HashingVectorizer + L2 normalisation (FIX)
    #
    #   WHY HashingVectorizer?
    #   TfidfVectorizer builds a vocabulary dict: on 281k rows of char 3-4grams
    #   that dict alone can exceed available RAM before the matrix is even
    #   allocated.  HashingVectorizer maps each n-gram to a fixed bucket via
    #   MurmurHash — no dict, constant memory regardless of corpus size.
    #   The tradeoff is hash collisions (~negligible at 8192 buckets) and
    #   the inability to do IDF weighting (we compensate with L2 normalisation).
    #
    char_hash_pipe = make_pipeline(
        HashingVectorizer(
            analyzer       = "char_wb",    # word-boundary padding
            ngram_range    = (3, 4),
            n_features     = 2 ** 13,      # 8192 buckets — memory safe
            norm           = None,         # we normalise in the next step
            alternate_sign = False,        # keep all values non-negative for NB
            dtype          = np.float32,   # FIX: float32 throughout
        ),
        Normalizer(norm="l2"),
    )
    X_train_char = char_hash_pipe.fit_transform(train["combined"])
    X_val_char   = char_hash_pipe.transform(val["combined"])
    print(f"  Char hash shape   : {X_train_char.shape}  ({time.time()-t0:.1f}s)")

    # Cosine-similarity vectorisers
    artq_vec = TfidfVectorizer(
        max_features = 10000,
        stop_words   = "english",
        min_df       = 2,
        sublinear_tf = True,
        dtype        = np.float32,    # FIX: float32
    )
    opt_vec = TfidfVectorizer(
        max_features = 10000,
        stop_words   = "english",
        min_df       = 2,
        sublinear_tf = True,
        dtype        = np.float32,    # FIX: float32
    )
    artq_vec.fit((train["article"] + " " + train["question"]).tolist())
    opt_vec.fit(train["option_text"].tolist())

    def cosine_sim_col(df):
        aq  = artq_vec.transform(
                  (df["article"] + " " + df["question"]).tolist())
        opt = opt_vec.transform(df["option_text"].tolist())
        aq_n  = aq.multiply(1.0  / (np.sqrt(aq.power(2).sum(axis=1))  + 1e-9))
        op_n  = opt.multiply(1.0 / (np.sqrt(opt.power(2).sum(axis=1)) + 1e-9))
        return np.array(aq_n.multiply(op_n).sum(axis=1)).flatten().reshape(-1, 1)

    # ── 4. Lexical + Cosine Features ──────────────────────────────────────────
    print("\n[4] Building cosine + lexical features (12 features)...")
    t0 = time.time()

    cos_train = cosine_sim_col(train)
    cos_val   = cosine_sim_col(val)
    lex_train = build_lexical_features(train)   # 12 cols, float32
    lex_val   = build_lexical_features(val)

    dense_train = np.hstack([cos_train, lex_train]).astype(np.float32)
    dense_val   = np.hstack([cos_val,   lex_val]).astype(np.float32)

    # Full sparse matrix: word TF-IDF | char hash | dense features (all float32)
    X_train = hstack([X_train_tfidf, X_train_char, csr_matrix(dense_train)],
                     format="csr", dtype=np.float32)
    X_val   = hstack([X_val_tfidf,   X_val_char,   csr_matrix(dense_val)],
                     format="csr", dtype=np.float32)
    print(f"  Dense shape  : {dense_train.shape}")
    print(f"  Sparse shape : {X_train.shape}  ({time.time()-t0:.1f}s)")

    # ── 5. Class Weights ──────────────────────────────────────────────────────
    cw_arr = compute_class_weight("balanced",
                                  classes=np.array([0, 1]), y=y_train)
    cw = {0: float(cw_arr[0]), 1: float(cw_arr[1])}
    print(f"\n[5] Class weights: {cw}")
    print(f"     0 (incorrect): {(y_train==0).sum():,}  "
          f"1 (correct): {(y_train==1).sum():,}")

    results = {}

    # ── 6a. Logistic Regression ───────────────────────────────────────────────
    print("\n[6a] Logistic Regression — C sweep {0.5, 1, 2, 5} ...")
    best_lr, best_lr_ans, best_C = None, 0.0, 1.0

    for C in [0.5, 1.0, 2.0, 5.0]:
        t0  = time.time()
        clf = LogisticRegression(
            C            = C,
            max_iter     = 1000,
            solver       = "saga",
            class_weight = cw,
            random_state = RANDOM_STATE,
        )
        clf.fit(X_train, y_train)
        p   = clf.predict_proba(X_val)[:, 1]
        ans = answer_level_accuracy(val, p, label=f"LR C={C}")
        print(f"    C={C}  row-acc={accuracy_score(y_val, clf.predict(X_val)):.4f}"
              f"  ans-acc={ans:.4f}  ({time.time()-t0:.1f}s)")
        if ans > best_lr_ans:
            best_lr_ans = ans
            best_lr     = clf
            best_C      = C

    print(f"\n  Best LR: C={best_C}  answer-acc={best_lr_ans:.4f}")
    lr       = best_lr
    lr_preds = lr.predict(X_val)
    lr_probs = lr.predict_proba(X_val)[:, 1]
    results["LR"] = dict(
        acc=accuracy_score(y_val, lr_preds),
        f1 =f1_score(y_val, lr_preds, average="macro"),
        probs=lr_probs, preds=lr_preds, ans_acc=best_lr_ans,
    )
    print(classification_report(y_val, lr_preds,
          target_names=["incorrect", "correct"], zero_division=0))
    print("  Confusion Matrix:\n", confusion_matrix(y_val, lr_preds))

    # ── 6b. SVM (SGDClassifier — modified_huber gives predict_proba) ─────────
    print("\n[6b] SVM (SGDClassifier, modified_huber)...")
    t0  = time.time()
    svm = SGDClassifier(
        loss         = "modified_huber",
        class_weight = cw,
        max_iter     = 200,
        tol          = 1e-4,
        random_state = RANDOM_STATE,
        n_jobs       = -1,
    )
    svm.fit(X_train, y_train)
    svm_preds = svm.predict(X_val)
    svm_probs = svm.predict_proba(X_val)[:, 1]
    svm_ans   = answer_level_accuracy(val, svm_probs, label="SVM")
    results["SVM"] = dict(
        acc=accuracy_score(y_val, svm_preds),
        f1 =f1_score(y_val, svm_preds, average="macro"),
        probs=svm_probs, preds=svm_preds, ans_acc=svm_ans,
    )
    print(f"  Done ({time.time()-t0:.1f}s) | "
          f"row-acc={results['SVM']['acc']:.4f}  ans-acc={svm_ans:.4f}")
    print(classification_report(y_val, svm_preds,
          target_names=["incorrect", "correct"], zero_division=0))
    print("  Confusion Matrix:\n", confusion_matrix(y_val, svm_preds))

    # ── 6c. Complement Naive Bayes ────────────────────────────────────────────
    # NOTE: HashingVectorizer uses alternate_sign=False so values are
    # non-negative — safe to feed directly to ComplementNB.
    print("\n[6c] Complement Naive Bayes...")
    t0  = time.time()
    X_train_nb = hstack([X_train_tfidf, X_train_char], format="csr",
                        dtype=np.float32)
    X_val_nb   = hstack([X_val_tfidf,   X_val_char],   format="csr",
                        dtype=np.float32)
    nb         = ComplementNB(alpha=0.3)
    nb.fit(X_train_nb, y_train)
    nb_preds = nb.predict(X_val_nb)
    nb_probs = nb.predict_proba(X_val_nb)[:, 1]
    nb_ans   = answer_level_accuracy(val, nb_probs, label="NB")
    results["NB"] = dict(
        acc=accuracy_score(y_val, nb_preds),
        f1 =f1_score(y_val, nb_preds, average="macro"),
        probs=nb_probs, preds=nb_preds, ans_acc=nb_ans,
    )
    print(f"  Done ({time.time()-t0:.1f}s) | "
          f"row-acc={results['NB']['acc']:.4f}  ans-acc={nb_ans:.4f}")
    print(classification_report(y_val, nb_preds,
          target_names=["incorrect", "correct"], zero_division=0))
    print("  Confusion Matrix:\n", confusion_matrix(y_val, nb_preds))

    # ── 6d. Random Forest (dense features) ───────────────────────────────────
    print("\n[6d] Random Forest (dense features, 13 cols)...")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators = 300,
        max_depth    = 15,
        class_weight = cw,
        random_state = RANDOM_STATE,
        n_jobs       = -1,
    )
    rf.fit(dense_train, y_train)
    rf_preds = rf.predict(dense_val)
    rf_probs = rf.predict_proba(dense_val)[:, 1]
    rf_ans   = answer_level_accuracy(val, rf_probs, label="RF")
    results["RF"] = dict(
        acc=accuracy_score(y_val, rf_preds),
        f1 =f1_score(y_val, rf_preds, average="macro"),
        probs=rf_probs, preds=rf_preds, ans_acc=rf_ans,
    )
    print(f"  Done ({time.time()-t0:.1f}s) | "
          f"row-acc={results['RF']['acc']:.4f}  ans-acc={rf_ans:.4f}")
    print(classification_report(y_val, rf_preds,
          target_names=["incorrect", "correct"], zero_division=0))
    print("  Confusion Matrix:\n", confusion_matrix(y_val, rf_preds))

    # ── 6e. XGBoost (dense features) ─────────────────────────────────────────
    print("\n[6e] XGBoost (dense features, 13 cols)...")
    try:
        from xgboost import XGBClassifier
        t0  = time.time()
        spw = float((y_train == 0).sum()) / float((y_train == 1).sum())
        xgb = XGBClassifier(
            n_estimators     = 400,
            max_depth        = 5,
            learning_rate    = 0.05,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            scale_pos_weight = spw,
            eval_metric      = "logloss",
            random_state     = RANDOM_STATE,
            tree_method      = "hist",
            verbosity        = 0,
            n_jobs           = -1,
        )
        xgb.fit(dense_train, y_train,
                eval_set=[(dense_val, y_val)],
                verbose=False)
        xgb_preds = xgb.predict(dense_val)
        xgb_probs = xgb.predict_proba(dense_val)[:, 1]
        xgb_ans   = answer_level_accuracy(val, xgb_probs, label="XGB")
        results["XGB"] = dict(
            acc=accuracy_score(y_val, xgb_preds),
            f1 =f1_score(y_val, xgb_preds, average="macro"),
            probs=xgb_probs, preds=xgb_preds, ans_acc=xgb_ans,
        )
        print(f"  Done ({time.time()-t0:.1f}s) | "
              f"row-acc={results['XGB']['acc']:.4f}  ans-acc={xgb_ans:.4f}")
        print(classification_report(y_val, xgb_preds,
              target_names=["incorrect", "correct"], zero_division=0))
        print("  Confusion Matrix:\n", confusion_matrix(y_val, xgb_preds))
    except ImportError:
        print("  XGBoost not installed. Run: pip install xgboost")
    except Exception as e:
        print(f"  XGBoost error: {e}")

    # ── 7. Weighted Softmax Ensemble ──────────────────────────────────────────
    print("\n[7] Weighted softmax ensemble (manual weights)...")
    MANUAL_WEIGHTS = {"LR": 0.35, "SVM": 0.25, "NB": 0.10, "RF": 0.15, "XGB": 0.15}

    active_models = {n: results[n] for n in results}
    available_w   = {n: MANUAL_WEIGHTS.get(n, 0.10) for n in active_models}
    total_w       = sum(available_w.values())

    ens_probs = sum(
        active_models[n]["probs"] * (available_w[n] / total_w)
        for n in active_models
    )
    ens_preds   = (ens_probs >= 0.5).astype(int)
    ens_row_acc = accuracy_score(y_val, ens_preds)
    ens_f1      = f1_score(y_val, ens_preds, average="macro")
    ens_ans_acc = answer_level_accuracy(val, ens_probs, label="Ensemble")
    print(f"  Weights used: { {n: f'{available_w[n]/total_w:.2f}' for n in available_w} }")
    print(f"  row-acc={ens_row_acc:.4f}  macro-f1={ens_f1:.4f}  "
          f"ans-acc={ens_ans_acc:.4f}")
    print("  Confusion Matrix:\n", confusion_matrix(y_val, ens_preds))

    # ── 8. K-Means Clustering (unsupervised) ──────────────────────────────────
    print("\n[8] K-Means Clustering (unsupervised)...")
    SAMPLE = min(15000, len(dense_train))
    idx_s  = np.random.RandomState(RANDOM_STATE).choice(
                 len(dense_train), SAMPLE, replace=False)
    Xc, yc = dense_train[idx_s], y_train[idx_s]
    t0 = time.time()
    km  = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10)
    km.fit(Xc)
    sil = silhouette_score(Xc, km.labels_,
                           sample_size=5000, random_state=RANDOM_STATE)

    def cluster_purity(y_true, y_pred):
        purity = 0
        for c in np.unique(y_pred):
            mask   = y_pred == c
            _, cnt = np.unique(y_true[mask], return_counts=True)
            purity += cnt.max()
        return purity / len(y_true)

    purity = cluster_purity(yc, km.labels_)
    print(f"  Done ({time.time()-t0:.1f}s) | "
          f"Silhouette: {sil:.4f} | Purity: {purity:.4f}")

    # ── 9. Label Spreading (semi-supervised) ──────────────────────────────────
    print("\n[9] Label Spreading (semi-supervised)...")
    SEMI = min(4000, len(dense_train))
    idx2 = np.random.RandomState(RANDOM_STATE + 1).choice(
               len(dense_train), SEMI, replace=False)
    Xs, ys_true = dense_train[idx2], y_train[idx2]
    ys = ys_true.copy()
    ys[np.random.RandomState(RANDOM_STATE + 2).rand(SEMI) > 0.10] = -1
    t0 = time.time()
    ls = LabelSpreading(kernel="knn", n_neighbors=7,
                        max_iter=30, alpha=0.2)
    ls.fit(Xs, ys)
    unlabelled = ys == -1
    ls_preds   = ls.predict(Xs[unlabelled])
    ls_acc     = accuracy_score(ys_true[unlabelled], ls_preds)
    ls_f1      = f1_score(ys_true[unlabelled], ls_preds, average="macro")
    print(f"  Done ({time.time()-t0:.1f}s) | "
          f"Acc: {ls_acc:.4f} | Macro-F1: {ls_f1:.4f}")

    # ── 10. Final Summary ─────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  FINAL SUMMARY — Validation Set")
    print("=" * 62)
    print(f"  {'Model':<12} {'Row-Acc':>8} {'Macro-F1':>10} {'Ans-Acc':>10}")
    print(f"  {'-'*44}")
    for name, r in results.items():
        print(f"  {name:<12} {r['acc']:>8.4f} {r['f1']:>10.4f} "
              f"{r['ans_acc']:>10.4f}")
    print(f"  {'Ensemble':<12} {ens_row_acc:>8.4f} {ens_f1:>10.4f} "
          f"{ens_ans_acc:>10.4f}")

    print(f"\n  Unsupervised    — K-Means     : "
          f"Silhouette={sil:.4f}  Purity={purity:.4f}")
    print(f"  Semi-Supervised — LabelSpread : "
          f"Acc={ls_acc:.4f}  F1={ls_f1:.4f}")

    print(f"\n  BENCHMARK COMPARISON (for report):")
    print(f"  {'Model':<30} {'Answer-Acc':>12}")
    print(f"  {'-'*44}")
    print(f"  {'Random Baseline':<30} {'25.00%':>12}")
    for name, r in results.items():
        print(f"  {name:<30} {r['ans_acc']*100:>11.2f}%")
    print(f"  {'Ensemble':<30} {ens_ans_acc*100:>11.2f}%")
    print(f"  {'BERT-base (Lai et al. 2017)':<30} {'72.00%':>12}")
    print(f"  {'BERT-large (benchmark)':<30} {'87.40%':>12}")
    print(f"\n  Classical ML vs BERT-large gap: "
          f"{(0.874 - ens_ans_acc)*100:.1f} percentage points")
    print(f"  -> Gap is expected and discussed as a project limitation.")

    # ── 11. Save Artefacts ────────────────────────────────────────────────────
    print("\n[11] Saving artefacts...")
    joblib.dump(tfidf,          os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(char_hash_pipe, os.path.join(MODEL_DIR, "char_hash_pipe.pkl"))
    joblib.dump(artq_vec,       os.path.join(MODEL_DIR, "artq_vectorizer.pkl"))
    joblib.dump(opt_vec,        os.path.join(MODEL_DIR, "opt_vectorizer.pkl"))
    joblib.dump(lr,             os.path.join(MODEL_DIR, "lr_classifier.pkl"))
    joblib.dump(svm,            os.path.join(MODEL_DIR, "svm_classifier.pkl"))
    joblib.dump(nb,             os.path.join(MODEL_DIR, "nb_classifier.pkl"))
    joblib.dump(rf,             os.path.join(MODEL_DIR, "rf_classifier.pkl"))
    joblib.dump(km,             os.path.join(MODEL_DIR, "kmeans.pkl"))
    if "XGB" in results:
        joblib.dump(xgb,        os.path.join(MODEL_DIR, "xgb_classifier.pkl"))

    # Predictions CSV for report / dashboard
    val_out = val[["article", "question", "option_label", "label"]].copy()
    for name, r in results.items():
        val_out[f"{name.lower()}_prob"] = r["probs"]
        val_out[f"{name.lower()}_pred"] = r["preds"]
    val_out["ensemble_prob"] = ens_probs
    val_out["ensemble_pred"] = ens_preds
    val_out.to_csv(os.path.join(MODEL_DIR, "val_results.csv"), index=False)

    # Comparison table CSV (includes BERT benchmarks for report)
    comp_rows = [
        {"model": n,
         "row_acc":    r["acc"],
         "macro_f1":   r["f1"],
         "answer_acc": r["ans_acc"]}
        for n, r in results.items()
    ] + [
        {"model": "Ensemble",
         "row_acc": ens_row_acc, "macro_f1": ens_f1,
         "answer_acc": ens_ans_acc},
        {"model": "BERT-base (Lai 2017)",
         "row_acc": None, "macro_f1": None, "answer_acc": 0.720},
        {"model": "BERT-large",
         "row_acc": None, "macro_f1": None, "answer_acc": 0.874},
    ]
    pd.DataFrame(comp_rows).to_csv(
        os.path.join(MODEL_DIR, "comparison_val.csv"), index=False
    )

    print(f"  Saved to: {MODEL_DIR}")
    print("\nDone!  Next step: python src/model_B_Train.py")