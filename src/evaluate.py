"""
evaluate.py — Metric Computation for Model A and Model B
=========================================================
NUCES AL2002 Spring 2026

Features come from model_A_Train.build_feature_sets(), the same function used
for training and inference.

Run after training:
    python src/evaluate.py
"""

import os, sys, time, joblib, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, classification_report,
                             confusion_matrix)

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataLoader import load_data
from model_A_Train import (DATA_DIR, FEATURE_SET, MODEL_DIR as MODEL_A_DIR,
                           answer_level_accuracy, build_feature_sets)
from model_b_train import (MODEL_DIR as MODEL_B_DIR, generate_distractors,
                           generate_hints, jaccard, load_model_b, token_coverage)
from processing import clean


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

    print("  Building features...")
    t0 = time.time()
    features = build_feature_sets(test, load("tfidf_vectorizer.pkl"),
                                  load("artq_vectorizer.pkl"),
                                  load("opt_vectorizer.pkl"))
    print(f"  Done ({time.time()-t0:.1f}s)")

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
        X_eval = features[FEATURE_SET[name]]
        print(f"\n  [{name.upper()}] {FEATURE_SET[name]} features ({X_eval.shape[1]:,})")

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
        models = load_model_b()
    except FileNotFoundError as e:
        print(f"  Model B is not trained yet: {e}")
        return {}

    samples = val.head(n_samples).to_dict("records")

    dist_prec, dist_rec, dist_f1_list, rank_acc = [], [], [], []
    hint1_prec, hint2_prec, hint3_prec = [], [], []

    t0 = time.time()
    for row in samples:
        article, question = row["article"], row["question"]
        correct  = row[row["answer"]]
        real_dis = [row[o] for o in "ABCD" if o != row["answer"]]

        gen_dis = generate_distractors(article, question, correct, models["ranker"])

        tp   = sum(1 for g in gen_dis
                   if any(jaccard(clean(g), clean(r)) > 0.3 for r in real_dis))
        prec = tp / (len(gen_dis) + 1e-9)
        rec  = tp / (len(real_dis) + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)
        dist_prec.append(prec)
        dist_rec.append(rec)
        dist_f1_list.append(f1)
        rank_acc.append(
            float(clean(correct) not in [clean(g) for g in gen_dis])
        )

        hints = generate_hints(article, question, correct, models["scorer"])
        for hint, scores in zip(hints, (hint1_prec, hint2_prec, hint3_prec)):
            scores.append(float(token_coverage(clean(hint), clean(correct)) > 0.3))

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
    # Model B needs the original passages: sentence ends are lost in the CSVs.
    _, val, _ = load_data()

    for col in ["combined", "article", "question", "option_text", "option_label"]:
        test[col] = test[col].fillna("").astype(str)

    print(f"  Test : {len(test):,} rows")
    print(f"  Val  : {len(val):,} questions")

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
