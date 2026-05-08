"""Model A — Question & Answer Verification (Traditional ML).

NUCES AL2002 Spring 2026.

Trains four supervised classifiers (Logistic Regression, Linear SVM,
Naive Bayes, Random Forest) on the option-level expanded RACE dataset
using TF-IDF features combined with cosine-similarity and handcrafted
lexical features. Also runs K-Means (unsupervised) and Label Propagation
(semi-supervised) for the rubric §4.2.2 component, plus a soft-vote
ensemble.

Reports accuracy, macro-F1, per-class precision/recall/F1, confusion
matrices, and answer-level accuracy on the validation set. Saves all
vectorizers + classifiers for later inference.

Test set is intentionally NOT touched here — reserved for the final
Day-3 evaluation.

Run from anywhere:
    python src/model_A_Train.py
"""

import os
import sys
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix,
                             silhouette_score)
from sklearn.semi_supervised import LabelPropagation
from sklearn.utils.class_weight import compute_class_weight
from scipy.sparse import hstack, csr_matrix

# ── Make dataLoader importable regardless of CWD ──────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataLoader import BASE_DIR

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ── Paths (anchored to BASE_DIR — independent of CWD) ─────────────────────────
DATA_DIR  = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "model_a", "traditional")
os.makedirs(MODEL_DIR, exist_ok=True)


# ── 1. Load Data ───────────────────────────────────────────────────────────────
print("=" * 60)
print("  Model A Training — NUCES AI Project 2026")
print("=" * 60)
print("\n[1] Loading processed data...")

train = pd.read_csv(os.path.join(DATA_DIR, "train_expanded.csv"))
val   = pd.read_csv(os.path.join(DATA_DIR, "val_expanded.csv"))

# Ensure string dtypes (NaN-safe).
for col in ["combined", "article", "question", "option_text"]:
    for df in (train, val):
        df[col] = df[col].fillna("").astype(str)

print(f"  Train rows : {len(train):,}  |  label mean: {train['label'].mean():.3f}")
print(f"  Val rows   : {len(val):,}    |  label mean: {val['label'].mean():.3f}")

y_train = train["label"].values
y_val   = val["label"].values


# ── 2. Feature Engineering ─────────────────────────────────────────────────────
print("\n[2] Building features...")

# 2a. TF-IDF (primary text representation; binary=True/One-Hot is NOT used)
print("  Building TF-IDF features (replaces One-Hot/binary BoW)...")
t0 = time.time()
tfidf_vectorizer = TfidfVectorizer(
    max_features  = 15000,
    stop_words    = "english",
    ngram_range   = (1, 2),
    min_df        = 2,
    max_df        = 0.95,
    sublinear_tf  = True,
    token_pattern = r"(?u)\b\w\w+\b",
)
X_train_tfidf = tfidf_vectorizer.fit_transform(train["combined"])
X_val_tfidf   = tfidf_vectorizer.transform(val["combined"])
print(f"  TF-IDF matrix : {X_train_tfidf.shape}  ({time.time()-t0:.1f}s)")

# 2b. Cosine similarity feature (article+question vs. option)
print("  Computing cosine similarity feature...")
t0 = time.time()
art_q_vectorizer = TfidfVectorizer(
    max_features = 10000, stop_words = "english", min_df = 2,
)
opt_vectorizer = TfidfVectorizer(
    max_features = 10000, stop_words = "english", min_df = 2,
)
art_q_vectorizer.fit(
    (train["article"].str[:400] + " " + train["question"]).tolist()
)
opt_vectorizer.fit(train["option_text"].tolist())


def cosine_sim_features(df):
    """Row-wise cosine sim between (article[:400] + question) and option."""
    artq = (df["article"].str[:400] + " " + df["question"]).tolist()
    aq_mat  = art_q_vectorizer.transform(artq)
    opt_mat = opt_vectorizer.transform(df["option_text"].tolist())
    aq_norm  = aq_mat.multiply(1.0 / (np.sqrt(aq_mat.power(2).sum(axis=1)) + 1e-9))
    opt_norm = opt_mat.multiply(1.0 / (np.sqrt(opt_mat.power(2).sum(axis=1)) + 1e-9))
    sim = np.array(aq_norm.multiply(opt_norm).sum(axis=1)).flatten()
    return sim.reshape(-1, 1)


cos_train = cosine_sim_features(train)
cos_val   = cosine_sim_features(val)
print(f"  Cosine sim done ({time.time()-t0:.1f}s)")

# 2c. Handcrafted lexical features (6 features per row)
print("  Building lexical features...")


def lexical_features(df):
    def jaccard(a, b):
        sa, sb = set(a.split()), set(b.split())
        return len(sa & sb) / (len(sa | sb) + 1e-9)

    f1 = df.apply(lambda r: jaccard(r["question"], r["option_text"]), axis=1)
    f2 = df.apply(lambda r: jaccard(r["article"][:400], r["option_text"]), axis=1)
    f3 = df["option_text"].str.len() / 200.0
    f4 = df["question"].str.len() / 100.0
    f5 = df["option_text"].str.split().str.len() / 20.0
    f6 = df.apply(lambda r: len(
        set(r["option_text"].split()) & set(r["article"].split())
    ) / (len(set(r["option_text"].split())) + 1e-9), axis=1)

    return np.column_stack([f1, f2, f3, f4, f5, f6])


lex_train = lexical_features(train)
lex_val   = lexical_features(val)

# 2d. Combine all features
X_train = hstack([X_train_tfidf, csr_matrix(cos_train), csr_matrix(lex_train)])
X_val   = hstack([X_val_tfidf,   csr_matrix(cos_val),   csr_matrix(lex_val)])
print(f"  Final feature matrix : {X_train.shape}")


# ── 3. Compute explicit class weights (to push minority-class accuracy) ───────
classes = np.unique(y_train)
cw = compute_class_weight("balanced", classes=classes, y=y_train)
class_weights = dict(zip(classes.tolist(), cw.tolist()))
print(f"\n[3] Class weights for imbalance compensation: {class_weights}")
print("    (formula: N / (n_classes * bincount(y)) — minority gets ~3x boost)")


# ── 4. Supervised Models ───────────────────────────────────────────────────────
print("\n[4] Training supervised models...")
results = {}

# 4a. Logistic Regression
print("\n  [LR] Logistic Regression...")
t0 = time.time()
lr = LogisticRegression(
    C=1.0, max_iter=1000, solver="lbfgs",
    class_weight=class_weights, random_state=RANDOM_STATE, n_jobs=-1,
)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_val)
lr_probs = lr.predict_proba(X_val)[:, 1]
results["LR"] = {
    "acc": accuracy_score(y_val, lr_preds),
    "f1":  f1_score(y_val, lr_preds, average="macro"),
    "probs": lr_probs, "preds": lr_preds,
}
print(f"  Done ({time.time()-t0:.1f}s) | Acc: {results['LR']['acc']:.4f} | Macro-F1: {results['LR']['f1']:.4f}")
print(classification_report(y_val, lr_preds, target_names=["incorrect", "correct"], zero_division=0))
print("  Confusion Matrix:")
print(confusion_matrix(y_val, lr_preds))

# 4b. SVM (calibrated for predict_proba)
print("\n  [SVM] Linear SVM (calibrated)...")
t0 = time.time()
svm = CalibratedClassifierCV(
    LinearSVC(C=1.0, max_iter=1000, class_weight=class_weights, random_state=RANDOM_STATE),
    cv=3,
)
svm.fit(X_train, y_train)
svm_preds = svm.predict(X_val)
svm_probs = svm.predict_proba(X_val)[:, 1]
results["SVM"] = {
    "acc": accuracy_score(y_val, svm_preds),
    "f1":  f1_score(y_val, svm_preds, average="macro"),
    "probs": svm_probs, "preds": svm_preds,
}
print(f"  Done ({time.time()-t0:.1f}s) | Acc: {results['SVM']['acc']:.4f} | Macro-F1: {results['SVM']['f1']:.4f}")
print(classification_report(y_val, svm_preds, target_names=["incorrect", "correct"], zero_division=0))
print("  Confusion Matrix:")
print(confusion_matrix(y_val, svm_preds))

# 4c. Naive Bayes (trained on TF-IDF only — needs non-negative input)
print("\n  [NB] Naive Bayes (on TF-IDF only)...")
t0 = time.time()
nb = MultinomialNB(alpha=1.0)
nb.fit(X_train_tfidf, y_train)
nb_preds = nb.predict(X_val_tfidf)
nb_probs = nb.predict_proba(X_val_tfidf)[:, 1]
results["NB"] = {
    "acc": accuracy_score(y_val, nb_preds),
    "f1":  f1_score(y_val, nb_preds, average="macro"),
    "probs": nb_probs, "preds": nb_preds,
}
print(f"  Done ({time.time()-t0:.1f}s) | Acc: {results['NB']['acc']:.4f} | Macro-F1: {results['NB']['f1']:.4f}")
print(classification_report(y_val, nb_preds, target_names=["incorrect", "correct"], zero_division=0))
print("  Confusion Matrix:")
print(confusion_matrix(y_val, nb_preds))

# 4d. Random Forest (on dense cosine + lexical features only — RF on 15K sparse is too slow)
print("\n  [RF] Random Forest (cosine + lexical features)...")
t0 = time.time()
X_train_dense = np.hstack([cos_train, lex_train])
X_val_dense   = np.hstack([cos_val,   lex_val])
rf = RandomForestClassifier(
    n_estimators=200, class_weight=class_weights,
    random_state=RANDOM_STATE, n_jobs=-1,
)
rf.fit(X_train_dense, y_train)
rf_preds = rf.predict(X_val_dense)
rf_probs = rf.predict_proba(X_val_dense)[:, 1]
results["RF"] = {
    "acc": accuracy_score(y_val, rf_preds),
    "f1":  f1_score(y_val, rf_preds, average="macro"),
    "probs": rf_probs, "preds": rf_preds,
}
print(f"  Done ({time.time()-t0:.1f}s) | Acc: {results['RF']['acc']:.4f} | Macro-F1: {results['RF']['f1']:.4f}")
print(classification_report(y_val, rf_preds, target_names=["incorrect", "correct"], zero_division=0))
print("  Confusion Matrix:")
print(confusion_matrix(y_val, rf_preds))


# ── 5. Answer-level accuracy (correct metric for 4-way MCQ) ───────────────────
def answer_level_accuracy(df, probs, label="model"):
    """For each (article, question) group, pick the option with the highest
    predicted probability and check whether it matches the gold label."""
    res = df[["article", "question", "option_label", "label"]].copy()
    res["prob"] = probs
    idx = res.groupby(["article", "question"])["prob"].idxmax()
    top = res.loc[idx]
    acc = (top["label"] == 1).mean()
    print(f"  [{label}] Answer-level accuracy: {acc:.4f}")
    return acc


print("\n[5] Answer-level evaluation (val set):")
for name, r in results.items():
    r["ans_acc"] = answer_level_accuracy(val, r["probs"], label=name)


# ── 6. Soft-Vote Ensemble ──────────────────────────────────────────────────────
print("\n[6] Soft-vote ensemble (LR + SVM + NB)...")
ens_probs = (results["LR"]["probs"] + results["SVM"]["probs"] + results["NB"]["probs"]) / 3.0
ens_preds = (ens_probs >= 0.5).astype(int)
ens_acc = accuracy_score(y_val, ens_preds)
ens_f1  = f1_score(y_val, ens_preds, average="macro")
ens_ans_acc = answer_level_accuracy(val, ens_probs, label="Ensemble")
print(f"  [Ensemble] Val Accuracy : {ens_acc:.4f}")
print(f"  [Ensemble] Val Macro-F1 : {ens_f1:.4f}")
print("  Confusion Matrix:")
print(confusion_matrix(y_val, ens_preds))


# ── 7. K-Means Clustering (rubric §4.2.2 unsupervised) ────────────────────────
print("\n[7] K-Means clustering (unsupervised)...")
CLUSTER_SAMPLE = min(20000, len(X_train_dense))
rng = np.random.RandomState(RANDOM_STATE)
idx_sample = rng.choice(len(X_train_dense), CLUSTER_SAMPLE, replace=False)
X_cluster = X_train_dense[idx_sample]
y_cluster = y_train[idx_sample]

t0 = time.time()
kmeans = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10)
kmeans.fit(X_cluster)
km_labels = kmeans.labels_
sil = silhouette_score(X_cluster, km_labels, sample_size=5000, random_state=RANDOM_STATE)
print(f"  K-Means done ({time.time()-t0:.1f}s)")
print(f"  Silhouette Score : {sil:.4f}  (closer to 1 = better separation)")


def cluster_purity(y_true, y_pred):
    """Cluster purity — works on any SciPy/NumPy version (no scipy.stats.mode)."""
    purity = 0.0
    for c in np.unique(y_pred):
        mask = y_pred == c
        vals, counts = np.unique(y_true[mask], return_counts=True)
        majority = vals[np.argmax(counts)]
        purity += int(np.sum(y_true[mask] == majority))
    return purity / len(y_true)


purity = cluster_purity(y_cluster, km_labels)
print(f"  Cluster Purity   : {purity:.4f}")


# ── 8. Label Propagation (semi-supervised) ────────────────────────────────────
print("\n[8] Label Propagation (semi-supervised)...")
SEMI_SAMPLE = min(5000, len(X_train_dense))
rng = np.random.RandomState(RANDOM_STATE + 1)
idx_semi = rng.choice(len(X_train_dense), SEMI_SAMPLE, replace=False)
X_semi = X_train_dense[idx_semi]
y_semi_true = y_train[idx_semi]

y_semi = y_semi_true.copy()
mask_rng = np.random.RandomState(RANDOM_STATE + 2)
unlabelled_mask = mask_rng.rand(SEMI_SAMPLE) > 0.10   # 90% unlabelled
y_semi[unlabelled_mask] = -1

t0 = time.time()
lp = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=1000)
lp.fit(X_semi, y_semi)
lp_preds = lp.predict(X_semi[unlabelled_mask])
lp_true  = y_semi_true[unlabelled_mask]
lp_acc = accuracy_score(lp_true, lp_preds)
lp_f1  = f1_score(lp_true, lp_preds, average="macro")
print(f"  Done ({time.time()-t0:.1f}s)")
print(f"  Label Propagation — Accuracy: {lp_acc:.4f} | Macro-F1: {lp_f1:.4f}")


# ── 9. Summary Table ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SUMMARY — Validation Set Performance")
print("=" * 60)
print(f"  {'Model':<12} {'Row-Acc':>8} {'Macro-F1':>10} {'Ans-Acc':>10}")
print(f"  {'-'*44}")
for name, r in results.items():
    print(f"  {name:<12} {r['acc']:>8.4f} {r['f1']:>10.4f} {r['ans_acc']:>10.4f}")
print(f"  {'Ensemble':<12} {ens_acc:>8.4f} {ens_f1:>10.4f} {ens_ans_acc:>10.4f}")
print(f"\n  Unsupervised   (K-Means)         : Silhouette={sil:.4f}, Purity={purity:.4f}")
print(f"  Semi-Supervised (Label Propagation): Accuracy={lp_acc:.4f}, Macro-F1={lp_f1:.4f}")


# ── 10. Save artifacts ─────────────────────────────────────────────────────────
print("\n[10] Saving artifacts...")
joblib.dump(tfidf_vectorizer,  os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
joblib.dump(art_q_vectorizer,  os.path.join(MODEL_DIR, "artq_vectorizer.pkl"))
joblib.dump(opt_vectorizer,    os.path.join(MODEL_DIR, "opt_vectorizer.pkl"))
joblib.dump(lr,                os.path.join(MODEL_DIR, "lr_classifier.pkl"))
joblib.dump(svm,               os.path.join(MODEL_DIR, "svm_classifier.pkl"))
joblib.dump(nb,                os.path.join(MODEL_DIR, "nb_classifier.pkl"))
joblib.dump(rf,                os.path.join(MODEL_DIR, "rf_classifier.pkl"))
joblib.dump(kmeans,            os.path.join(MODEL_DIR, "kmeans.pkl"))

# Save val predictions
val_results = val.copy()
for name, r in results.items():
    val_results[f"{name.lower()}_prob"] = r["probs"]
    val_results[f"{name.lower()}_pred"] = r["preds"]
val_results["ensemble_prob"] = ens_probs
val_results["ensemble_pred"] = ens_preds
val_results.to_csv(os.path.join(MODEL_DIR, "val_results.csv"), index=False)

# Comparison table for the final report
comparison = pd.DataFrame(
    [{"model": n, "row_acc": r["acc"], "macro_f1": r["f1"], "answer_acc": r["ans_acc"]}
     for n, r in results.items()]
    + [{"model": "Ensemble", "row_acc": ens_acc, "macro_f1": ens_f1, "answer_acc": ens_ans_acc}]
)
comparison.to_csv(os.path.join(MODEL_DIR, "comparison_val.csv"), index=False)

print(f"  All artifacts saved to {MODEL_DIR}")
print("\nDone! (Test set untouched — reserved for Day-3 final eval.)")
