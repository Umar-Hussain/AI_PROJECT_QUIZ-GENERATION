"""
model_A_Train.py — Model A: Answer Verification (Traditional ML)
NUCES AL2002 Spring 2026 — v4 (Accuracy-Improved)

Fixes applied:
  Fix 1 — Sentence-level context extraction (top-3 relevant sentences)
  Fix 2 — Softmax reranking at answer level (matches evaluation objective)
  Fix 3 — Richer lexical features (bigrams, token coverage, exact match, etc.)
  Fix 4 — C-parameter sweep to find best LR regularisation
  Fix 5 — answer_level_accuracy rewritten with pure-numpy softmax (no groupby.apply)
  Fix 6 — XGBoost trained on dense features only (avoids OOM on full sparse matrix)
"""

import os, sys, re, time, joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.cluster import KMeans
from sklearn.semi_supervised import LabelSpreading
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix,
                             silhouette_score)
from sklearn.utils.class_weight import compute_class_weight
from scipy.sparse import hstack, csr_matrix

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
# SHARED UTILITIES  (used by both training and inference)
# ══════════════════════════════════════════════════════════════════════════════

def _clean(text: str) -> str:
    """Lowercase + strip punctuation + collapse whitespace."""
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def _extract_context(article: str, query: str, k: int = 3) -> str:
    """
    FIX 1 — Return the k article sentences most relevant to (question + option).
    Relevance = Jaccard similarity between sentence tokens and query tokens.
    Keeps sentence ORDER so the context reads naturally.
    """
    sents = re.split(r'(?<=[.!?])\s+', article.strip())
    sents = [s for s in sents if len(s.split()) > 4]
    if len(sents) <= k:
        return article[:800]

    q_words = set(query.split())
    scores  = []
    for s in sents:
        s_words = set(s.split())
        scores.append(len(s_words & q_words) / (len(s_words | q_words) + 1e-9))

    top_idx = sorted(
        sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    )
    return ' '.join(sents[i] for i in top_idx)


def _build_combined(article: str, question: str, option: str) -> str:
    """
    FIX 1 — Weighted combined field.
    Context (top-3 sentences) + question x3 + option x4
    Repeating question/option up-weights them in TF-IDF space.
    """
    art_c = _clean(article)
    q_c   = _clean(question)
    opt_c = _clean(option)
    ctx   = _extract_context(art_c, q_c + ' ' + opt_c, k=3)
    return (
        ctx + ' ' +
        (q_c   + ' ') * 3 +
        (opt_c + ' ') * 4
    )


def _ngram_overlap(a: str, b: str, n: int = 2) -> float:
    """Jaccard overlap of n-grams between two strings."""
    def ngrams(text, n):
        words = text.split()
        return set(zip(*[words[i:] for i in range(n)])) if len(words) >= n else set()
    na, nb = ngrams(a, n), ngrams(b, n)
    if not na and not nb:
        return 0.0
    return len(na & nb) / (len(na | nb) + 1e-9)


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / (len(sa | sb) + 1e-9)


def _token_coverage(context: str, phrase: str) -> float:
    """Fraction of phrase tokens found in context."""
    p_toks = set(phrase.split())
    if not p_toks:
        return 0.0
    return len(set(context.split()) & p_toks) / len(p_toks)


def _exact_phrase_match(article: str, option: str) -> int:
    """1 if any 2-word window from option appears in article."""
    words = option.split()
    if len(words) <= 1:
        return int(option in article)
    for i in range(len(words) - 1):
        if f"{words[i]} {words[i+1]}" in article:
            return 1
    return 0


# ══════════════════════════════════════════════════════════════════════════════
# FIX 3 — RICH LEXICAL FEATURES
# ══════════════════════════════════════════════════════════════════════════════

def build_lexical_features(df: pd.DataFrame) -> np.ndarray:
    """
    11 handcrafted features that signal answer correctness:
    1.  Jaccard(question, option)
    2.  Jaccard(article[:500], option)
    3.  Bigram overlap(question, option)
    4.  Bigram overlap(article[:500], option)
    5.  Token coverage of option in article
    6.  Exact 2-gram phrase match of option in article
    7.  Option length (normalised)
    8.  Option word count (normalised)
    9.  Question length (normalised)
    10. Option label position (A=0, B=0.33, C=0.67, D=1.0)
    11. Is question a Wh-question?
    """
    art  = df["article"].fillna("").apply(_clean)
    q    = df["question"].fillna("").apply(_clean)
    opt  = df["option_text"].fillna("").apply(_clean)

    f1  = [_jaccard(q.iloc[i], opt.iloc[i])                    for i in range(len(df))]
    f2  = [_jaccard(art.iloc[i][:500], opt.iloc[i])             for i in range(len(df))]
    f3  = [_ngram_overlap(q.iloc[i], opt.iloc[i], n=2)          for i in range(len(df))]
    f4  = [_ngram_overlap(art.iloc[i][:500], opt.iloc[i], n=2)  for i in range(len(df))]
    f5  = [_token_coverage(art.iloc[i], opt.iloc[i])            for i in range(len(df))]
    f6  = [_exact_phrase_match(art.iloc[i], opt.iloc[i])        for i in range(len(df))]
    f7  = (df["option_text"].str.len() / 200.0).tolist()
    f8  = (df["option_text"].str.split().str.len() / 20.0).tolist()
    f9  = (df["question"].str.len() / 100.0).tolist()
    f10 = df["option_label"].map({"A": 0.0, "B": 0.33, "C": 0.67, "D": 1.0}).fillna(0.0).tolist()
    wh  = {"what","who","where","when","why","how","which"}
    f11 = [float(bool(wh & set(q.iloc[i].split()))) for i in range(len(df))]

    return np.column_stack([f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11]).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# FIX 2 + FIX 5 — SOFTMAX ANSWER-LEVEL RERANKING  (pure-numpy, no apply())
# ══════════════════════════════════════════════════════════════════════════════

def answer_level_accuracy(df: pd.DataFrame, probs: np.ndarray,
                          label: str = "model") -> float:
    """
    Compute answer-level accuracy using softmax reranking.

    FIX 5: Replaces groupby().apply(softmax_group) with a plain Python loop
    over group keys.  pandas 2.x promotes the group key to the index during
    apply(), making _group disappear as a column — this approach avoids that
    entirely and works on all pandas versions.
    """
    if "_group" not in df.columns:
        grp = (
            df["article"].str[:200].str.strip() + "|||" +
            df["question"].str.strip()
        )
    else:
        grp = df["_group"]

    res = pd.DataFrame({
        "_group"   : grp.values,
        "opt_label": df["option_label"].values,
        "label"    : df["label"].values,
        "raw_prob" : np.array(probs),
    })

    # Keep only complete 4-option groups
    group_sizes  = res.groupby("_group").size()
    valid_groups = set(group_sizes[group_sizes == 4].index)
    res = res[res["_group"].isin(valid_groups)].reset_index(drop=True)

    # Softmax per group — pure numpy, no groupby.apply
    groups_arr = res["_group"].values
    raw_arr    = res["raw_prob"].values
    norm_arr   = np.zeros(len(res), dtype=np.float64)

    for g in valid_groups:
        mask = groups_arr == g
        e = np.exp(raw_arr[mask] - raw_arr[mask].max())
        norm_arr[mask] = e / (e.sum() + 1e-9)

    res["prob_norm"] = norm_arr

    # Pick the highest-prob option per group and check if it is correct
    best_idx = res.groupby("_group")["prob_norm"].idxmax()
    acc = (res.loc[best_idx, "label"] == 1).mean()

    print(f"  [{label}] Answer-level accuracy: {acc:.4f}  "
          f"(over {len(valid_groups):,} valid groups)")
    return float(acc)


# ══════════════════════════════════════════════════════════════════════════════
# INFERENCE HELPER  (safe to import from app.py)
# ══════════════════════════════════════════════════════════════════════════════

def predict_answer(article: str, question: str,
                   options: dict,
                   model_name: str = "lr") -> tuple[str, dict]:
    """
    Predict the correct MCQ option.
    options = {'A': '...', 'B': '...', 'C': '...', 'D': '...'}
    Returns (predicted_label, {label: probability, ...})
    """
    clf = joblib.load(os.path.join(MODEL_DIR, f"{model_name}_classifier.pkl"))
    vec = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))

    rows, labels = [], []
    for lbl, opt_text in options.items():
        combined = _build_combined(article, question, opt_text)
        rows.append(combined)
        labels.append(lbl)

    raw_probs = clf.predict_proba(vec.transform(rows))[:, 1]

    e     = np.exp(raw_probs - raw_probs.max())
    norms = e / (e.sum() + 1e-9)

    best_label = labels[int(np.argmax(norms))]
    prob_dict  = {l: float(p) for l, p in zip(labels, norms)}
    return best_label, prob_dict


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 65)
    print("  Model A Training v4 (Accuracy-Improved) — NUCES AI 2026")
    print("=" * 65)

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    print("\n[1] Loading data...")
    train = pd.read_csv(os.path.join(DATA_DIR, "train_expanded.csv"))
    val   = pd.read_csv(os.path.join(DATA_DIR, "val_expanded.csv"))

    for col in ["article", "question", "option_text", "option_label", "combined"]:
        for df in (train, val):
            df[col] = df[col].fillna("").astype(str)

    def add_group_key(df):
        df = df.copy()
        df["_group"] = (
            df["article"].str[:200].str.strip() + "|||" +
            df["question"].str.strip()
        )
        return df

    train = add_group_key(train)
    val   = add_group_key(val)

    group_sizes = val.groupby("_group").size()
    bad = (group_sizes != 4).sum()
    if bad > 0:
        print(f"  WARNING: {bad} groups without exactly 4 rows.")
    else:
        print(f"  Group key OK — all {len(group_sizes):,} val groups have 4 rows.")

    print(f"  Train : {len(train):,} rows  |  label mean: {train['label'].mean():.3f}")
    print(f"  Val   : {len(val):,}   rows  |  label mean: {val['label'].mean():.3f}")

    y_train = train["label"].values
    y_val   = val["label"].values

    # ── 2. FIX 1 — Build improved combined field ───────────────────────────────
    print("\n[2] Building improved combined field (FIX 1)...")
    print("    Extracting top-3 relevant sentences per row...")
    t0 = time.time()

    train["combined_v4"] = [
        _build_combined(
            train["article"].iloc[i],
            train["question"].iloc[i],
            train["option_text"].iloc[i],
        )
        for i in range(len(train))
    ]
    val["combined_v4"] = [
        _build_combined(
            val["article"].iloc[i],
            val["question"].iloc[i],
            val["option_text"].iloc[i],
        )
        for i in range(len(val))
    ]
    print(f"    Done in {time.time()-t0:.1f}s")

    # ── 3. TF-IDF Vectorization ────────────────────────────────────────────────
    print("\n[3] Fitting TF-IDF on improved combined field...")
    t0 = time.time()

    tfidf = TfidfVectorizer(
        max_features  = 30000,
        stop_words    = "english",
        ngram_range   = (1, 3),
        min_df        = 2,
        max_df        = 0.95,
        sublinear_tf  = True,
        norm          = "l2",
        token_pattern = r"(?u)\b\w\w+\b",
    )

    X_train_tfidf = tfidf.fit_transform(train["combined_v4"])
    X_val_tfidf   = tfidf.transform(val["combined_v4"])
    print(f"    TF-IDF shape : {X_train_tfidf.shape}  ({time.time()-t0:.1f}s)")

    # Cosine similarity vectorizers (article+question vs option)
    artq_vec = TfidfVectorizer(
        max_features=12000, stop_words="english", min_df=2, sublinear_tf=True
    )
    opt_vec = TfidfVectorizer(
        max_features=12000, stop_words="english", min_df=2, sublinear_tf=True
    )
    artq_vec.fit((train["article"] + " " + train["question"]).tolist())
    opt_vec.fit(train["option_text"].tolist())

    def cosine_sim_col(df):
        aq  = artq_vec.transform(
            (df["article"] + " " + df["question"]).tolist()
        )
        opt = opt_vec.transform(df["option_text"].tolist())
        aq_n  = aq.multiply(1.0 / (np.sqrt(aq.power(2).sum(axis=1))   + 1e-9))
        op_n  = opt.multiply(1.0 / (np.sqrt(opt.power(2).sum(axis=1)) + 1e-9))
        return np.array(aq_n.multiply(op_n).sum(axis=1)).flatten().reshape(-1, 1)

    # ── 4. FIX 3 — Rich Lexical Features ──────────────────────────────────────
    print("\n[4] Building rich lexical features (FIX 3)...")
    t0 = time.time()

    cos_train  = cosine_sim_col(train)
    cos_val    = cosine_sim_col(val)
    lex_train  = build_lexical_features(train)
    lex_val    = build_lexical_features(val)

    print(f"    Lexical features shape : {lex_train.shape}  ({time.time()-t0:.1f}s)")

    # dense_train/val = cosine sim (1 col) + lexical features (11 cols) = 12 cols
    # Used by XGBoost (memory-safe) and unsupervised/semi-supervised steps
    dense_train = np.hstack([cos_train, lex_train])
    dense_val   = np.hstack([cos_val,   lex_val])

    # Full matrix = TF-IDF sparse + dense  (used by LR, SVM, NB)
    X_train = hstack([X_train_tfidf, csr_matrix(dense_train)])
    X_val   = hstack([X_val_tfidf,   csr_matrix(dense_val)])
    print(f"    Final feature matrix   : {X_train.shape}")

    cw_arr = compute_class_weight("balanced",
                                   classes=np.array([0, 1]), y=y_train)
    cw = {0: cw_arr[0], 1: cw_arr[1]}
    print(f"\n    Class weights: {cw}")

    results = {}

    # ── 5a. FIX 4 — LR with C sweep ───────────────────────────────────────────
    print("\n[5a] Logistic Regression — C sweep (FIX 4)...")
    best_lr, best_lr_ans_acc, best_C = None, 0.0, 1.0

    for C in [0.1, 0.5, 1.0, 2.0, 5.0]:
        t0 = time.time()
        lr_candidate = LogisticRegression(
            C            = C,
            max_iter     = 1000,
            solver       = "saga",
            class_weight = cw,
            random_state = RANDOM_STATE,
        )
        lr_candidate.fit(X_train, y_train)
        probs_c = lr_candidate.predict_proba(X_val)[:, 1]
        ans_acc = answer_level_accuracy(val, probs_c, label=f"LR C={C}")
        print(f"    C={C:<5} row-acc={accuracy_score(y_val, lr_candidate.predict(X_val)):.4f} "
              f"f1={f1_score(y_val, lr_candidate.predict(X_val), average='macro'):.4f} "
              f"ans-acc={ans_acc:.4f}  ({time.time()-t0:.1f}s)")
        if ans_acc > best_lr_ans_acc:
            best_lr_ans_acc = ans_acc
            best_lr         = lr_candidate
            best_C          = C

    print(f"\n    Best C = {best_C}  ->  answer-level acc = {best_lr_ans_acc:.4f}")
    lr = best_lr

    lr_preds = lr.predict(X_val)
    lr_probs = lr.predict_proba(X_val)[:, 1]
    results["LR"] = dict(
        acc     = accuracy_score(y_val, lr_preds),
        f1      = f1_score(y_val, lr_preds, average="macro"),
        probs   = lr_probs,
        preds   = lr_preds,
        ans_acc = best_lr_ans_acc,
    )
    print(classification_report(y_val, lr_preds,
                                 target_names=["incorrect", "correct"]))
    print("  Confusion Matrix:")
    print(confusion_matrix(y_val, lr_preds))

    # ── 5b. SVM (SGDClassifier) ────────────────────────────────────────────────
    print("\n[5b] SVM (SGDClassifier)...")
    t0 = time.time()
    svm = SGDClassifier(
        loss         = "modified_huber",
        class_weight = cw,
        max_iter     = 200,
        tol          = 1e-4,
        random_state = RANDOM_STATE,
    )
    svm.fit(X_train, y_train)
    svm_preds = svm.predict(X_val)
    svm_probs = svm.predict_proba(X_val)[:, 1]
    svm_ans   = answer_level_accuracy(val, svm_probs, label="SVM")
    results["SVM"] = dict(
        acc     = accuracy_score(y_val, svm_preds),
        f1      = f1_score(y_val, svm_preds, average="macro"),
        probs   = svm_probs,
        preds   = svm_preds,
        ans_acc = svm_ans,
    )
    print(f"    Done ({time.time()-t0:.1f}s) | "
          f"row-acc={results['SVM']['acc']:.4f}  ans-acc={svm_ans:.4f}")
    print(classification_report(y_val, svm_preds,
                                 target_names=["incorrect", "correct"]))
    print("  Confusion Matrix:")
    print(confusion_matrix(y_val, svm_preds))

    # ── 5c. Complement Naive Bayes ─────────────────────────────────────────────
    print("\n[5c] Complement Naive Bayes...")
    t0 = time.time()
    nb = ComplementNB(alpha=0.3)
    nb.fit(X_train_tfidf, y_train)          # NB only on TF-IDF (non-negative)
    nb_preds = nb.predict(X_val_tfidf)
    nb_probs = nb.predict_proba(X_val_tfidf)[:, 1]
    nb_ans   = answer_level_accuracy(val, nb_probs, label="NB")
    results["NB"] = dict(
        acc     = accuracy_score(y_val, nb_preds),
        f1      = f1_score(y_val, nb_preds, average="macro"),
        probs   = nb_probs,
        preds   = nb_preds,
        ans_acc = nb_ans,
    )
    print(f"    Done ({time.time()-t0:.1f}s) | "
          f"row-acc={results['NB']['acc']:.4f}  ans-acc={nb_ans:.4f}")
    print(classification_report(y_val, nb_preds,
                                 target_names=["incorrect", "correct"]))
    print("  Confusion Matrix:")
    print(confusion_matrix(y_val, nb_preds))

    # ── 5d. XGBoost — FIX 6: dense features only (avoids OOM) ────────────────
    print("\n[5d] XGBoost (dense features only — FIX 6)...")
    try:
        from xgboost import XGBClassifier
        t0  = time.time()
        spw = float((y_train == 0).sum()) / max(float((y_train == 1).sum()), 1.0)

        xgb = XGBClassifier(
            n_estimators          = 300,
            max_depth             = 5,
            learning_rate         = 0.05,
            subsample             = 0.8,
            colsample_bytree      = 0.8,
            scale_pos_weight      = spw,
            eval_metric           = "logloss",
            random_state          = RANDOM_STATE,
            tree_method           = "hist",
            early_stopping_rounds = 20,
            verbosity             = 0,
        )

        # Train on the 12-column dense matrix only — tiny memory footprint
        print(f"    Dense feature shape: {dense_train.shape}")
        xgb.fit(
            dense_train, y_train,
            eval_set=[(dense_val, y_val)],
            verbose=50,
        )

        xgb_preds = xgb.predict(dense_val)
        xgb_probs = xgb.predict_proba(dense_val)[:, 1]
        xgb_ans   = answer_level_accuracy(val, xgb_probs, label="XGB")
        results["XGB"] = dict(
            acc     = accuracy_score(y_val, xgb_preds),
            f1      = f1_score(y_val, xgb_preds, average="macro"),
            probs   = xgb_probs,
            preds   = xgb_preds,
            ans_acc = xgb_ans,
        )
        print(f"    Done ({time.time()-t0:.1f}s) | "
              f"row-acc={results['XGB']['acc']:.4f}  ans-acc={xgb_ans:.4f}")
        print(classification_report(y_val, xgb_preds,
                                     target_names=["incorrect", "correct"]))
        print("  Confusion Matrix:")
        print(confusion_matrix(y_val, xgb_preds))

    except ImportError:
        print("    XGBoost not installed — skipping.")
        print("    Install with: pip install xgboost")
    except Exception as e:
        print(f"    XGBoost failed: {e} — skipping.")

    # ── 6. FIX 2 — Weighted Softmax Ensemble ──────────────────────────────────
    print("\n[6] Weighted softmax ensemble (FIX 2)...")
    total_w   = sum(r["ans_acc"] for r in results.values())
    ens_probs = sum(
        results[n]["probs"] * (results[n]["ans_acc"] / total_w)
        for n in results
    )
    ens_preds   = (ens_probs >= 0.5).astype(int)
    ens_acc     = accuracy_score(y_val, ens_preds)
    ens_f1      = f1_score(y_val, ens_preds, average="macro")
    ens_ans_acc = answer_level_accuracy(val, ens_probs, label="Ensemble")
    print(f"    [Ensemble] row-acc={ens_acc:.4f}  f1={ens_f1:.4f}  "
          f"ans-acc={ens_ans_acc:.4f}")
    print("  Confusion Matrix:")
    print(confusion_matrix(y_val, ens_preds))

    # ── 7. Unsupervised — K-Means (required by rubric) ─────────────────────────
    print("\n[7] K-Means Clustering (unsupervised — rubric §4.2.2)...")
    SAMPLE = min(15000, len(dense_train))
    idx_s  = np.random.RandomState(RANDOM_STATE).choice(
        len(dense_train), SAMPLE, replace=False
    )
    Xc, yc = dense_train[idx_s], y_train[idx_s]
    t0 = time.time()
    km  = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10).fit(Xc)
    sil = silhouette_score(Xc, km.labels_,
                           sample_size=5000, random_state=RANDOM_STATE)

    def cluster_purity(y_true, y_pred):
        purity = 0
        for c in np.unique(y_pred):
            mask = y_pred == c
            _, counts = np.unique(y_true[mask], return_counts=True)
            purity += counts.max()
        return purity / len(y_true)

    purity = cluster_purity(yc, km.labels_)
    print(f"    Silhouette: {sil:.4f} | Purity: {purity:.4f}  "
          f"({time.time()-t0:.1f}s)")

    # ── 8. Semi-Supervised — Label Spreading (required by rubric) ──────────────
    print("\n[8] Label Spreading (semi-supervised — rubric §4.2.2)...")
    SEMI = min(4000, len(dense_train))
    idx2 = np.random.RandomState(RANDOM_STATE + 1).choice(
        len(dense_train), SEMI, replace=False
    )
    Xs, ys_true = dense_train[idx2], y_train[idx2]
    ys = ys_true.copy()
    ys[np.random.RandomState(RANDOM_STATE + 2).rand(SEMI) > 0.10] = -1
    t0 = time.time()
    ls = LabelSpreading(
        kernel="knn", n_neighbors=7, max_iter=30, alpha=0.2
    ).fit(Xs, ys)
    unlabelled  = ys == -1
    ls_preds    = ls.predict(Xs[unlabelled])
    ls_acc      = accuracy_score(ys_true[unlabelled], ls_preds)
    ls_f1       = f1_score(ys_true[unlabelled], ls_preds, average="macro")
    print(f"    Acc: {ls_acc:.4f} | Macro-F1: {ls_f1:.4f}  ({time.time()-t0:.1f}s)")

    # ── 9. Summary Table ───────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  FINAL SUMMARY — Validation Set")
    print("=" * 65)
    print(f"  {'Model':<12} {'Row-Acc':>8} {'Macro-F1':>10} {'Ans-Acc':>10}")
    print(f"  {'-' * 44}")
    for name, r in results.items():
        print(f"  {name:<12} {r['acc']:>8.4f} {r['f1']:>10.4f} {r['ans_acc']:>10.4f}")
    print(f"  {'Ensemble':<12} {ens_acc:>8.4f} {ens_f1:>10.4f} {ens_ans_acc:>10.4f}")
    print(f"\n  Unsupervised  — K-Means   : Silhouette={sil:.4f}  Purity={purity:.4f}")
    print(f"  Semi-Supervised — LabelSpr: Acc={ls_acc:.4f}  F1={ls_f1:.4f}")

    # ── 10. Save Artifacts ─────────────────────────────────────────────────────
    print("\n[10] Saving artifacts...")
    joblib.dump(tfidf,    os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(artq_vec, os.path.join(MODEL_DIR, "artq_vectorizer.pkl"))
    joblib.dump(opt_vec,  os.path.join(MODEL_DIR, "opt_vectorizer.pkl"))
    joblib.dump(lr,       os.path.join(MODEL_DIR, "lr_classifier.pkl"))
    joblib.dump(svm,      os.path.join(MODEL_DIR, "svm_classifier.pkl"))
    joblib.dump(nb,       os.path.join(MODEL_DIR, "nb_classifier.pkl"))
    joblib.dump(km,       os.path.join(MODEL_DIR, "kmeans.pkl"))
    if "XGB" in results:
        joblib.dump(xgb, os.path.join(MODEL_DIR, "xgb_classifier.pkl"))

    meta = {
        "best_C"       : best_C,
        "lr_ans_acc"   : best_lr_ans_acc,
        "svm_ans_acc"  : results["SVM"]["ans_acc"],
        "nb_ans_acc"   : results["NB"]["ans_acc"],
        "ens_ans_acc"  : ens_ans_acc,
        "km_silhouette": sil,
        "km_purity"    : purity,
        "ls_acc"       : ls_acc,
        "ls_f1"        : ls_f1,
    }
    joblib.dump(meta, os.path.join(MODEL_DIR, "training_meta.pkl"))

    val_out = val[["_group", "option_label", "label"]].copy()
    val_out["lr_prob"]  = lr_probs
    val_out["svm_prob"] = svm_probs
    val_out["nb_prob"]  = nb_probs
    val_out["ens_prob"] = ens_probs
    val_out["lr_pred"]  = lr_preds
    val_out["svm_pred"] = svm_preds
    val_out["nb_pred"]  = nb_preds
    val_out["ens_pred"] = ens_preds
    val_out.to_csv(os.path.join(MODEL_DIR, "val_results_v4.csv"), index=False)

    print(f"    Saved to: {MODEL_DIR}")
    print("\nDone! Run: streamlit run ui/app.py")