"""
model_A_Train.py — Model A: Answer Verification (Traditional ML)
================================================================
NUCES AL2002 Spring 2026  |  Final Version

WHAT THIS FILE DOES
-------------------
1.  Loads option-level expanded RACE CSVs (4 rows per question)
2.  Vectorises with TF-IDF (25k features, trigrams) on the
    pre-built "combined" column from processing.py
3.  Adds cosine-similarity + 8 rich lexical features (dense)
4.  Trains: Logistic Regression, SVM, Complement Naive Bayes,
            Random Forest, XGBoost (all with class balancing)
5.  Weighted softmax ensemble
6.  K-Means (unsupervised) + Label Spreading (semi-supervised)
7.  Reports row-level AND answer-level accuracy per model
8.  Saves all artefacts to models/model_a/traditional/

ANSWER-LEVEL ACCURACY EXPLAINED
---------------------------------
  The dataset has 4 option rows per question (A/B/C/D).
  Answer-level = the model picks the option with the highest
  probability score — correct if that option has label=1.
  Random baseline = 25.0% (1 in 4 chance).

BENCHMARK CONTEXT (for report)
-------------------------------
  Random baseline          : 25.0%
  This model (classical ML): ~38-45%
  BERT-base (Lai 2017)     : 72.0%
  BERT-large               : 87.4%
  Gap is discussed as a limitation of classical ML.

Run:
    python src/model_A_Train.py
"""

import os, sys, re, time, joblib, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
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
from scipy.sparse                    import hstack, csr_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataLoader import BASE_DIR
from processing import expand_question

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR  = os.path.join(BASE_DIR, "data",   "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "model_a", "traditional")
os.makedirs(MODEL_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES  (also used by inference / UI)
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


def build_lexical_features(df: pd.DataFrame) -> np.ndarray:
    """
    8 handcrafted features per option row:
      0  Jaccard(question, option)
      1  Jaccard(article[:500], option)
      2  Token coverage of option tokens in article
      3  Exact 2-gram phrase match (article contains option bigram)
      4  Option character length  (normalised)
      5  Option word count        (normalised)
      6  Option label position    A=0.0  B=0.33  C=0.67  D=1.0
      7  Is question a Wh-question?
    """
    art = df["article"].fillna("").apply(_clean)
    q   = df["question"].fillna("").apply(_clean)
    opt = df["option_text"].fillna("").apply(_clean)
    n   = len(df)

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

    return np.column_stack([f0,f1,f2,f3,f4,f5,f6,f7]).astype(np.float32)


def cosine_feature(df: pd.DataFrame, artq_vec, opt_vec) -> np.ndarray:
    """Cosine similarity between (article + question) and option, one column."""
    aq  = artq_vec.transform((df["article"] + " " + df["question"]).tolist())
    opt = opt_vec.transform(df["option_text"].tolist())
    # Both vectorisers have their own vocabulary, so the option is projected
    # onto the article vocabulary before the two are compared.
    shared = [(artq_vec.vocabulary_[t], j) for t, j in opt_vec.vocabulary_.items()
              if t in artq_vec.vocabulary_]
    if not shared:
        return np.zeros((len(df), 1))
    cols_aq, cols_opt = map(list, zip(*shared))
    dot   = np.asarray(aq[:, cols_aq].multiply(opt[:, cols_opt]).sum(axis=1)).ravel()
    norms = np.sqrt(np.asarray(aq.power(2).sum(axis=1)).ravel()
                    * np.asarray(opt.power(2).sum(axis=1)).ravel())
    return (dot / (norms + 1e-9)).reshape(-1, 1)


def build_feature_sets(df: pd.DataFrame, tfidf, artq_vec, opt_vec) -> dict:
    """
    The three inputs the classifiers use, for training and inference alike:
      tfidf : TF-IDF of `combined`                    (NB)
      dense : cosine (1) + lexical (8)                (RF, XGB)
      full  : tfidf + dense                           (LR, SVM)
    """
    X_tfidf = tfidf.transform(df["combined"])
    dense   = np.hstack([cosine_feature(df, artq_vec, opt_vec),
                         build_lexical_features(df)])
    return {
        "tfidf": X_tfidf,
        "dense": dense,
        "full":  hstack([X_tfidf, csr_matrix(dense)]).tocsr(),
    }


FEATURE_SET = {"lr": "full", "svm": "full", "nb": "tfidf", "rf": "dense", "xgb": "dense"}


def answer_level_accuracy(df: pd.DataFrame,
                          probs: np.ndarray,
                          label: str = "model") -> float:
    """
    Groups rows by (article[:200] + question) — the unique question key.
    Applies softmax normalisation within each group, then picks the option
    with the highest normalised probability.
    Returns the fraction of questions where the picked option has label=1.
    """
    grp_key = (
        df["article"].str[:200].str.strip() + "|||" +
        df["question"].str.strip()
    ).values

    res = pd.DataFrame({
        "grp":   grp_key,
        "label": df["label"].values,
        "prob":  np.array(probs, dtype=np.float64),
    })

    # Keep only complete 4-option groups
    sizes = res.groupby("grp").size()
    valid = set(sizes[sizes == 4].index)
    res   = res[res["grp"].isin(valid)].copy().reset_index(drop=True)

    # Softmax per group so probabilities sum to 1 within each question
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

def load_model_a(model_name: str = "lr") -> dict:
    """Load one trained classifier and the vectorisers it needs."""
    def load(name):
        return joblib.load(os.path.join(MODEL_DIR, name))
    return {
        "name":     model_name,
        "clf":      load(f"{model_name}_classifier.pkl"),
        "tfidf":    load("tfidf_vectorizer.pkl"),
        "artq_vec": load("artq_vectorizer.pkl"),
        "opt_vec":  load("opt_vectorizer.pkl"),
    }


def predict_answer(article: str,
                   question: str,
                   options: dict,
                   model_name: str = "lr",
                   model: dict | None = None) -> tuple[str, dict]:
    """
    Predict the correct MCQ option using the trained Model A.

    Parameters
    ----------
    article    : passage text
    question   : question text
    options    : {'A': '...', 'B': '...', 'C': '...', 'D': '...'}
    model_name : 'lr' | 'svm' | 'nb' | 'rf' | 'xgb'
    model      : result of load_model_a(), to avoid reloading it every call

    Returns
    -------
    (predicted_label, {label: normalised_probability})
    """
    model = model or load_model_a(model_name)
    rows  = pd.DataFrame(expand_question(article, question, options))
    X     = build_feature_sets(rows, model["tfidf"], model["artq_vec"],
                               model["opt_vec"])[FEATURE_SET[model["name"]]]

    raw    = model["clf"].predict_proba(X)[:, 1]
    e      = np.exp(raw - raw.max())
    norms  = e / e.sum()
    labels = rows["option_label"].tolist()
    return labels[int(np.argmax(norms))], {l: float(p) for l, p in zip(labels, norms)}


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING  (only runs when executed directly)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("=" * 62)
    print("  Model A — NUCES AI Project 2026  (Final)")
    print("=" * 62)

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    print("\n[1] Loading data...")
    train = pd.read_csv(os.path.join(DATA_DIR, "train_expanded.csv"))
    val   = pd.read_csv(os.path.join(DATA_DIR, "val_expanded.csv"))

    for col in ["combined", "article", "question", "option_text", "option_label"]:
        for df in (train, val):
            df[col] = df[col].fillna("").astype(str)

    y_train = train["label"].values
    y_val   = val["label"].values

    print(f"  Train : {len(train):,} rows  | label mean: {y_train.mean():.3f}")
    print(f"  Val   : {len(val):,}   rows  | label mean: {y_val.mean():.3f}")

    # ── 2. TF-IDF on the pre-built combined column ────────────────────────────
    # processing.py already built: context_top3 + question*3 + option*3
    # We just vectorise it here — no need to rebuild.
    print("\n[2] TF-IDF vectorisation...")
    t0 = time.time()

    tfidf = TfidfVectorizer(
        max_features  = 25000,
        stop_words    = "english",
        ngram_range   = (1, 3),       # unigrams + bigrams + trigrams
        min_df        = 2,
        max_df        = 0.95,
        sublinear_tf  = True,          # log(1 + tf) dampens very frequent terms
        norm          = "l2",
        token_pattern = r"(?u)\b\w\w+\b",
    )
    tfidf.fit(train["combined"])
    print(f"  Vocabulary: {len(tfidf.vocabulary_):,}  ({time.time()-t0:.1f}s)")

    # Separate vectorisers for cosine similarity feature
    artq_vec = TfidfVectorizer(max_features=10000, stop_words="english",
                               min_df=2, sublinear_tf=True)
    opt_vec  = TfidfVectorizer(max_features=10000, stop_words="english",
                               min_df=2, sublinear_tf=True)
    artq_vec.fit((train["article"] + " " + train["question"]).tolist())
    opt_vec.fit(train["option_text"].tolist())

    # ── 3. Lexical + Cosine Features ─────────────────────────────────────────
    print("\n[3] Building cosine + lexical features...")
    t0 = time.time()

    feats_train = build_feature_sets(train, tfidf, artq_vec, opt_vec)
    feats_val   = build_feature_sets(val,   tfidf, artq_vec, opt_vec)

    X_train_tfidf, X_val_tfidf = feats_train["tfidf"], feats_val["tfidf"]
    dense_train,   dense_val   = feats_train["dense"], feats_val["dense"]
    X_train,       X_val       = feats_train["full"],  feats_val["full"]
    print(f"  Dense shape  : {dense_train.shape}")
    print(f"  Sparse shape : {X_train.shape}  ({time.time()-t0:.1f}s)")

    # ── 4. Class Weights ──────────────────────────────────────────────────────
    cw_arr = compute_class_weight("balanced",
                                  classes=np.array([0, 1]), y=y_train)
    cw = {0: float(cw_arr[0]), 1: float(cw_arr[1])}
    print(f"\n[4] Class weights: {cw}")
    print(f"     0 (incorrect): {(y_train==0).sum():,}  "
          f"1 (correct): {(y_train==1).sum():,}")

    results = {}

    # ── 5a. Logistic Regression ───────────────────────────────────────────────
    # C-sweep: pick the C value that maximises answer-level accuracy on val.
    print("\n[5a] Logistic Regression — C sweep {0.5, 1, 2, 5} ...")
    best_lr, best_lr_ans, best_C = None, -1.0, 1.0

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

    # ── 5b. SVM (SGDClassifier — modified_huber gives predict_proba) ─────────
    print("\n[5b] SVM (SGDClassifier, modified_huber)...")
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

    # ── 5c. Complement Naive Bayes (TF-IDF only — NB needs non-negative) ─────
    print("\n[5c] Complement Naive Bayes...")
    t0    = time.time()
    nb    = ComplementNB(alpha=0.3)
    nb.fit(X_train_tfidf, y_train)
    nb_preds = nb.predict(X_val_tfidf)
    nb_probs = nb.predict_proba(X_val_tfidf)[:, 1]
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

    # ── 5d. Random Forest (dense features only — RF is slow on 25k sparse) ───
    print("\n[5d] Random Forest (dense features, 9 cols)...")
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

    # ── 5e. XGBoost (dense features — fast, ~1 min) ───────────────────────────
    print("\n[5e] XGBoost (dense features, 9 cols)...")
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

    # ── 6. Weighted Softmax Ensemble ──────────────────────────────────────────
    # Weight each model by its answer-level accuracy so better models
    # contribute more to the final probability.
    print("\n[6] Weighted softmax ensemble...")
    total_w   = sum(r["ans_acc"] for r in results.values())
    ens_probs = sum(
        results[n]["probs"] * (results[n]["ans_acc"] / total_w)
        for n in results
    )
    ens_preds   = (ens_probs >= 0.5).astype(int)
    ens_row_acc = accuracy_score(y_val, ens_preds)
    ens_f1      = f1_score(y_val, ens_preds, average="macro")
    ens_ans_acc = answer_level_accuracy(val, ens_probs, label="Ensemble")
    print(f"  row-acc={ens_row_acc:.4f}  macro-f1={ens_f1:.4f}  "
          f"ans-acc={ens_ans_acc:.4f}")
    print("  Confusion Matrix:\n", confusion_matrix(y_val, ens_preds))

    # ── 7. K-Means Clustering (unsupervised — rubric §4.2.2) ─────────────────
    print("\n[7] K-Means Clustering (unsupervised)...")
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
            mask = y_pred == c
            _, counts = np.unique(y_true[mask], return_counts=True)
            purity += counts.max()
        return purity / len(y_true)

    purity = cluster_purity(yc, km.labels_)
    print(f"  Done ({time.time()-t0:.1f}s) | "
          f"Silhouette: {sil:.4f} | Purity: {purity:.4f}")

    # ── 8. Label Spreading (semi-supervised — rubric §4.2.2) ─────────────────
    print("\n[8] Label Spreading (semi-supervised)...")
    SEMI = min(4000, len(dense_train))
    idx2 = np.random.RandomState(RANDOM_STATE + 1).choice(
               len(dense_train), SEMI, replace=False)
    Xs, ys_true = dense_train[idx2], y_train[idx2]
    ys = ys_true.copy()
    # Mask 90% of labels as unknown (-1); propagate from 10% known labels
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

    # ── 9. Final Summary ──────────────────────────────────────────────────────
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

    print(f"\n  Unsupervised   — K-Means      : "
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

    # ── 10. Save Artefacts ────────────────────────────────────────────────────
    print("\n[10] Saving artefacts...")
    joblib.dump(tfidf,    os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(artq_vec, os.path.join(MODEL_DIR, "artq_vectorizer.pkl"))
    joblib.dump(opt_vec,  os.path.join(MODEL_DIR, "opt_vectorizer.pkl"))
    joblib.dump(lr,       os.path.join(MODEL_DIR, "lr_classifier.pkl"))
    joblib.dump(svm,      os.path.join(MODEL_DIR, "svm_classifier.pkl"))
    joblib.dump(nb,       os.path.join(MODEL_DIR, "nb_classifier.pkl"))
    joblib.dump(rf,       os.path.join(MODEL_DIR, "rf_classifier.pkl"))
    joblib.dump(km,       os.path.join(MODEL_DIR, "kmeans.pkl"))
    if "XGB" in results:
        joblib.dump(xgb,  os.path.join(MODEL_DIR, "xgb_classifier.pkl"))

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
    print("\nDone!  Next step: python src/model_b_train.py")