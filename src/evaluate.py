"""
evaluate.py — Metric Computation for Model A and Model B
=========================================================
NUCES AL2002 Spring 2026

FIX: evaluate_model_a() now dynamically builds multiple feature variations 
and automatically selects the correct input matrix based on the saved 
classifier's expected input dimensions (n_features_in_).

Run after training:
    python src/evaluate.py
"""

import os, sys, time, joblib, warnings
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report,
                             confusion_matrix)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataLoader import BASE_DIR

DATA_DIR    = os.path.join(BASE_DIR, "data",   "processed")
MODEL_A_DIR = os.path.join(BASE_DIR, "models", "model_A")
MODEL_B_DIR = os.path.join(BASE_DIR, "models", "model_b", "traditional")


# ══════════════════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _clean(text: str) -> str:
    import re
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.lower()).strip()

def jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / (len(sa | sb) + 1e-9)

def token_coverage(context: str, phrase: str) -> float:
    p = set(phrase.split())
    return len(set(context.split()) & p) / (len(p) + 1e-9)

def answer_level_accuracy(df: pd.DataFrame,
                          probs: np.ndarray,
                          label: str = "model") -> float:
    """Pick highest-prob option per (article, question) group."""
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

    if res.empty:
        print(f"  [{label}] Answer-level accuracy: N/A (no complete 4-option groups)")
        return 0.0

    best = res.groupby("grp")["prob"].idxmax()
    acc  = float((res.loc[best, "label"] == 1).mean())
    print(f"  [{label}] Answer-level accuracy: {acc:.4f}  "
          f"({len(valid):,} questions)")
    return acc


# ══════════════════════════════════════════════════════════════════════════════
# FEATURE BUILDER
# ══════════════════════════════════════════════════════════════════════════════

def build_lexical_features(df: pd.DataFrame) -> np.ndarray:
    """12 lexical features — must match training script exactly."""
    def jac(a, b):
        sa, sb = set(str(a).split()), set(str(b).split())
        return len(sa & sb) / (len(sa | sb) + 1e-9)

    def char_bg(a, b):
        bg_a = set(a[i:i+2] for i in range(len(a)-1))
        bg_b = set(b[i:i+2] for i in range(len(b)-1))
        return len(bg_a & bg_b) / (len(bg_a | bg_b) + 1e-9)

    art = df["article"].str[:500].fillna("")
    q   = df["question"].fillna("")
    opt = df["option_text"].fillna("")

    f1  = df.apply(lambda r: jac(r["question"], r["option_text"]), axis=1)
    f2  = df.apply(lambda r: jac(r["article"][:500], r["option_text"]), axis=1)
    f3  = opt.str.len() / 200.0
    f4  = q.str.len() / 100.0
    f5  = opt.str.split().str.len() / 20.0
    f6  = df.apply(lambda r: len(
            set(r["option_text"].split()) & set(r["article"].split())
          ) / (len(set(r["option_text"].split())) + 1e-9), axis=1)
    f7  = df.apply(lambda r: len(
            set(r["question"].split()) & set(r["article"].split())
          ) / (len(set(r["question"].split())) + 1e-9), axis=1)
    f8  = df.apply(lambda r: len(
            set(r["option_text"].split()) & set(r["question"].split())
          ) / (len(set(r["option_text"].split())) + 1e-9), axis=1)
    f9  = df.apply(lambda r: float(r["option_text"] in r["article"]), axis=1)
    f10 = df.apply(lambda r: char_bg(r["option_text"], r["article"][:500]), axis=1)
    f11 = df.apply(lambda r: jac(r["article"][:200], r["option_text"]), axis=1)
    f12 = np.log1p(opt.str.split().str.len()) / 3.0

    return np.column_stack([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12])


def build_cosine_features(df: pd.DataFrame, aq_vec, op_vec) -> np.ndarray:
    """Row-wise cosine similarity between (article+question) and option."""
    aq_texts  = (df["article"].str[:600] + " " + df["question"]).tolist()
    opt_texts = df["option_text"].tolist()
    aq_mat    = normalize(aq_vec.transform(aq_texts),  norm="l2")
    op_mat    = normalize(op_vec.transform(opt_texts), norm="l2")
    sim = np.asarray(aq_mat.multiply(op_mat).sum(axis=1)).flatten()
    return sim.reshape(-1, 1)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL A EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model_a(test: pd.DataFrame) -> dict:
    print("\n" + "=" * 60)
    print("  MODEL A EVALUATION — Test Set")
    print("=" * 60)

    # Load all saved vectorizers
    def load(name):
        path = os.path.join(MODEL_A_DIR, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing: {path}")
        return joblib.load(path)

    ohe_vec   = load("ohe_vectorizer.pkl")
    tfidf_vec = load("tfidf_vectorizer.pkl")
    aq_vec    = load("artq_vectorizer.pkl")
    op_vec    = load("opt_vectorizer.pkl")

    print("  Building feature matrix combinations...")
    t0 = time.time()
    
    combined = test["combined"].fillna("").str.lower().str.strip().tolist()
    X_ohe    = ohe_vec.transform(combined)
    X_tfidf  = tfidf_vec.transform(combined)
    cos      = build_cosine_features(test, aq_vec, op_vec)
    lex      = build_lexical_features(test)

    X_dense_arr = np.hstack([cos, lex])
    X_dense_sp  = csr_matrix(X_dense_arr)

    # Pre-build all logical combinations models might have been trained on
    X_full        = hstack([X_ohe, X_tfidf, X_dense_sp])
    X_ohe_dense   = hstack([X_ohe, X_dense_sp])
    X_tfidf_dense = hstack([X_tfidf, X_dense_sp])

    # Store mapping to match dynamically against clf.n_features_in_
    feature_matrices = [
        ("Full (OHE + TF-IDF + Dense)", X_full),
        ("OHE + Dense", X_ohe_dense),
        ("TF-IDF + Dense", X_tfidf_dense),
        ("OHE Only", X_ohe),
        ("TF-IDF Only", X_tfidf),
        ("Dense Only", X_dense_arr)
    ]

    print(f"  Done ({time.time()-t0:.1f}s). Available matrices:")
    for name, mat in feature_matrices:
        print(f"    - {name}: {mat.shape[1]:,} features")

    y_test = test["label"].values
    model_metrics = {}

    model_configs = {
        "lr":  "lr_classifier.pkl",
        "svm": "svm_classifier.pkl",
        "nb":  "nb_classifier.pkl",
        "rf":  "rf_classifier.pkl",
        "xgb": "xgb_classifier.pkl",
    }

    probs_for_ensemble = {}

    for name, pkl_name in model_configs.items():
        pkl = os.path.join(MODEL_A_DIR, pkl_name)
        if not os.path.exists(pkl):
            print(f"\n  [{name.upper()}] not found — skipping.")
            continue

        clf = joblib.load(pkl)
        expected_f = getattr(clf, "n_features_in_", None)
        
        # Determine the right matrix dynamically
        X_eval = None
        matrix_name = None
        
        if expected_f is None:
            print(f"\n  [{name.upper()}] Warning: No n_features_in_ attribute found. Attempting Full matrix...")
            X_eval = X_full
            matrix_name = "Full (Fallback)"
        else:
            for m_name, mat in feature_matrices:
                if mat.shape[1] == expected_f:
                    X_eval = mat
                    matrix_name = m_name
                    break
                    
            if X_eval is None:
                print(f"\n  [{name.upper()}] ERROR: Model expects {expected_f} features. "
                      "No matrix combination matches this shape. You likely need to retrain this model. Skipping.")
                continue

        print(f"\n  [{name.upper()}] Auto-Selected Matrix: {matrix_name} ({X_eval.shape[1]:,} features)")

        t0 = time.time()
        preds = clf.predict(X_eval)
        probs = clf.predict_proba(X_eval)[:, 1]
        elapsed = time.time() - t0

        acc  = accuracy_score(y_test, preds)
        f1   = f1_score(y_test, preds, average="macro")
        prec = precision_score(y_test, preds, average="macro", zero_division=0)
        rec  = recall_score(y_test, preds, average="macro", zero_division=0)
        ans  = answer_level_accuracy(test, probs, label=name.upper())
        cm   = confusion_matrix(y_test, preds)

        print(f"  elapsed={elapsed:.1f}s")
        print(f"  Row-Acc={acc:.4f}  Macro-F1={f1:.4f}  "
              f"Precision={prec:.4f}  Recall={rec:.4f}")
        print(classification_report(y_test, preds,
              target_names=["incorrect", "correct"], zero_division=0))
        print("  Confusion Matrix:\n", cm)

        model_metrics[name.upper()] = {
            "row_acc": acc, "macro_f1": f1,
            "precision": prec, "recall": rec,
            "answer_acc": ans, "elapsed_s": elapsed,
        }
        probs_for_ensemble[name.upper()] = probs

    # Weighted soft-vote ensemble
    if len(probs_for_ensemble) >= 2:
        print("\n  [ENSEMBLE] Weighted soft-vote...")
        weights   = {k: model_metrics[k]["answer_acc"] for k in probs_for_ensemble}
        total_w   = sum(weights.values()) + 1e-9

        def norm(p):
            mn, mx = p.min(), p.max()
            return (p - mn) / (mx - mn + 1e-9)

        ens_probs = sum(
            norm(p) * (weights[k] / total_w)
            for k, p in probs_for_ensemble.items()
        )
        ens_preds = (ens_probs >= 0.5).astype(int)
        ens_ans   = answer_level_accuracy(test, ens_probs, label="Ensemble")
        ens_acc   = accuracy_score(y_test, ens_preds)
        ens_f1    = f1_score(y_test, ens_preds, average="macro")
        ens_prec  = precision_score(y_test, ens_preds, average="macro", zero_division=0)
        ens_rec   = recall_score(y_test, ens_preds, average="macro", zero_division=0)
        ens_cm    = confusion_matrix(y_test, ens_preds)

        print(f"  Row-Acc={ens_acc:.4f}  Macro-F1={ens_f1:.4f}  "
              f"Precision={ens_prec:.4f}  Recall={ens_rec:.4f}")
        print("  Confusion Matrix:\n", ens_cm)

        model_metrics["Ensemble"] = {
            "row_acc": ens_acc, "macro_f1": ens_f1,
            "precision": ens_prec, "recall": ens_rec,
            "answer_acc": ens_ans, "elapsed_s": 0.0,
        }

    # Save
    os.makedirs(MODEL_A_DIR, exist_ok=True)
    df_out = pd.DataFrame(model_metrics).T
    out_path = os.path.join(MODEL_A_DIR, "test_metrics.csv")
    df_out.to_csv(out_path)
    print(f"\n  Saved → {out_path}")
    return model_metrics


# ══════════════════════════════════════════════════════════════════════════════
# MODEL B EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model_b(val: pd.DataFrame, n_samples: int = 300) -> dict:
    print("\n" + "=" * 60)
    print("  MODEL B EVALUATION — Distractor & Hint Quality")
    print("=" * 60)

    try:
        from model_b_train import (load_model_b, select_distractors,
                                   generate_hints, _clean as mb_clean)
        models = load_model_b(MODEL_B_DIR)
        use_b  = True
    except Exception as e:
        print(f"  Could not load Model B: {e}")
        return {}

    import model_b_train as _mb
    _mb.sent_vec = models["sent_vec"]
    _mb.opt_vec  = models["opt_vec"]
    _mb.FREQ_MAP = models["freq_map"]

    val_g = val.copy()
    val_g["_group"] = (
        val_g["article"].str[:200].str.strip() + "|||" +
        val_g["question"].str.strip()
    )
    grouped = val_g.groupby("_group")
    samples = list(grouped)[:n_samples]

    dist_prec, dist_rec, dist_f1_list, rank_acc = [], [], [], []
    hint1_prec, hint2_prec, hint3_prec = [], [], []

    t0 = time.time()
    for grp_key, grp in samples:
        correct_rows = grp[grp["label"] == 1]
        wrong_rows   = grp[grp["label"] == 0]
        if correct_rows.empty or wrong_rows.empty:
            continue

        article  = correct_rows.iloc[0]["article"]
        question = correct_rows.iloc[0]["question"]
        correct  = correct_rows.iloc[0]["option_text"]
        real_dis = wrong_rows["option_text"].tolist()

        try:
            gen_dis = select_distractors(
                article, question, correct, n=3, clf=models["dist_rf"]
            )
        except Exception:
            gen_dis = []

        tp   = sum(1 for g in gen_dis
                   if any(jaccard(_clean(g), _clean(r)) > 0.3 for r in real_dis))
        prec = tp / (len(gen_dis) + 1e-9)
        rec  = tp / (len(real_dis) + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        dist_prec.append(prec)
        dist_rec.append(rec)
        dist_f1_list.append(f1)
        rank_acc.append(
            float(_clean(correct) not in [_clean(g) for g in gen_dis])
        )

        try:
            hints = generate_hints(article, question, correct, clf=models["hint_gb"])
        except Exception:
            hints = {"hint_1": "", "hint_2": "", "hint_3": ""}

        for k, key in enumerate(["hint_1", "hint_2", "hint_3"], start=1):
            hit = token_coverage(_clean(hints.get(key, "")), _clean(correct)) > 0.3
            if k == 1: hint1_prec.append(float(hit))
            if k == 2: hint2_prec.append(float(hit))
            if k == 3: hint3_prec.append(float(hit))

    elapsed = time.time() - t0

    metrics = {
        "distractor_precision": float(np.mean(dist_prec))  if dist_prec  else 0.0,
        "distractor_recall":    float(np.mean(dist_rec))   if dist_rec   else 0.0,
        "distractor_f1":        float(np.mean(dist_f1_list)) if dist_f1_list else 0.0,
        "distractor_rank_acc":  float(np.mean(rank_acc))   if rank_acc   else 0.0,
        "hint1_precision":      float(np.mean(hint1_prec)) if hint1_prec else 0.0,
        "hint2_precision":      float(np.mean(hint2_prec)) if hint2_prec else 0.0,
        "hint3_precision":      float(np.mean(hint3_prec)) if hint3_prec else 0.0,
        "n_samples":            len(samples),
        "elapsed_s":            elapsed,
    }

    print(f"\n  Evaluated {len(samples)} val samples  ({elapsed:.1f}s)")
    print(f"\n  ── Distractor Generation ──")
    print(f"  Precision  : {metrics['distractor_precision']:.4f}")
    print(f"  Recall     : {metrics['distractor_recall']:.4f}")
    print(f"  F1         : {metrics['distractor_f1']:.4f}")
    print(f"  Rank Acc   : {metrics['distractor_rank_acc']:.4f}")
    print(f"\n  ── Hint Generation ──")
    print(f"  Hint-1 precision : {metrics['hint1_precision']:.4f}  (general)")
    print(f"  Hint-2 precision : {metrics['hint2_precision']:.4f}")
    print(f"  Hint-3 precision : {metrics['hint3_precision']:.4f}  (near-explicit)")

    os.makedirs(MODEL_B_DIR, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(
        os.path.join(MODEL_B_DIR, "test_metrics.csv"), index=False
    )
    print(f"\n  Saved → {MODEL_B_DIR}/test_metrics.csv")
    return metrics


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading data...")
    test = pd.read_csv(os.path.join(DATA_DIR, "test_expanded.csv"))
    val  = pd.read_csv(os.path.join(DATA_DIR, "val_expanded.csv"))

    for col in ["combined", "article", "question", "option_text",
                "option_label", "label"]:
        for df in (test, val):
            if col in df.columns:
                df[col] = df[col].fillna("").astype(str)
    val["label"]  = val["label"].astype(int)
    test["label"] = test["label"].astype(int)

    print(f"  Test : {len(test):,} rows")
    print(f"  Val  : {len(val):,}  rows")

    # Model A
    a_metrics = evaluate_model_a(test)

    # Model B
    b_metrics = evaluate_model_b(val, n_samples=300)

    # Summary table
    print("\n" + "=" * 62)
    print("  BENCHMARK SUMMARY (for final report)")
    print("=" * 62)
    print(f"  {'Model':<30} {'Row-Acc':>9} {'Macro-F1':>10} {'Ans-Acc':>9}")
    print(f"  {'-'*60}")
    print(f"  {'Random Baseline':<30} {'—':>9} {'—':>10} {'25.00%':>9}")
    for name, m in a_metrics.items():
        print(f"  {name:<30} {m['row_acc']*100:>8.2f}% "
              f"{m['macro_f1']*100:>9.2f}% "
              f"{m['answer_acc']*100:>8.2f}%")
    print(f"  {'BERT-base (Lai et al. 2017)':<30} {'—':>9} {'—':>10} {'72.00%':>9}")
    print(f"  {'BERT-large (benchmark)':<30} {'—':>9} {'—':>10} {'87.40%':>9}")
    print("\nEvaluation complete.")