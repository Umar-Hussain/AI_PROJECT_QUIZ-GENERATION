

import os, time, joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import OneHotEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix,
                             silhouette_score)
from sklearn.semi_supervised import LabelPropagation
from scipy.sparse import hstack, csr_matrix

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR  = "data/processed"
MODEL_DIR = "models/model_A"
os.makedirs(MODEL_DIR, exist_ok=True)

# ── 1. Load Data ───────────────────────────────────────────────────────────────
print("=" * 60)
print("  Model A Training — NUCES AI Project 2026")
print("=" * 60)
print("\n[1] Loading processed data...")

train = pd.read_csv(os.path.join(DATA_DIR, "train_expanded.csv"))
val   = pd.read_csv(os.path.join(DATA_DIR, "val_expanded.csv"))
test  = pd.read_csv(os.path.join(DATA_DIR, "test_expanded.csv"))

for col in ["combined", "article", "question", "option_text"]:
    for df in [train, val, test]:
        df[col] = df[col].fillna("").str.lower().str.strip()

print(f"  Train rows : {len(train):,}  |  label mean: {train['label'].mean():.3f}")
print(f"  Val rows   : {len(val):,}")
print(f"  Test rows  : {len(test):,}")

y_train = train["label"].values
y_val   = val["label"].values
y_test  = test["label"].values

# ── 2. Feature Engineering ─────────────────────────────────────────────────────
print("\n[2] Building features...")

# ── 2a. One-Hot Encoding (PRIMARY — required by project docs) ──────────────────
# Use CountVectorizer as bag-of-words (binary=True = One-Hot style per word)
# We use max_features to avoid memory crash on full RACE vocabulary (100K+ terms)
print("  Building One-Hot bag-of-words (primary feature)...")
t0 = time.time()

ohe_vectorizer = CountVectorizer(
    max_features  = 15000,
    stop_words    = "english",
    binary        = True,          # One-Hot: 1 if word present, 0 if not
    ngram_range   = (1, 2),
    min_df        = 2,
    max_df        = 0.95,
    token_pattern = r"(?u)\b\w\w+\b",
)

X_train_ohe = ohe_vectorizer.fit_transform(train["combined"])
X_val_ohe   = ohe_vectorizer.transform(val["combined"])
X_test_ohe  = ohe_vectorizer.transform(test["combined"])

print(f"  OHE matrix shape : {X_train_ohe.shape}  ({time.time()-t0:.1f}s)")

# ── 2b. Cosine Similarity Features ────────────────────────────────────────────
# Rank which option is most similar to article+question (key signal for MCQ)
print("  Computing cosine similarity features...")
t0 = time.time()

# Separate vectorizers for article/question vs option (for cosine computation)
art_q_vectorizer = CountVectorizer(
    max_features = 10000,
    stop_words   = "english",
    binary       = True,
    min_df       = 2,
)
opt_vectorizer = CountVectorizer(
    max_features = 10000,
    stop_words   = "english",
    binary       = True,
    min_df       = 2,
)

# Fit on training data only (no leakage)
train_artq = (train["article"].str[:400] + " " + train["question"]).tolist()
train_opt  = train["option_text"].tolist()

art_q_vec = art_q_vectorizer.fit_transform(train_artq)
opt_vec   = opt_vectorizer.fit_transform(train_opt)

def cosine_sim_features(df, artq_vect, opt_vect):
    """Row-wise cosine similarity between (article+question) and option."""
    artq = (df["article"].str[:400] + " " + df["question"]).tolist()
    opts = df["option_text"].tolist()
    aq_mat  = artq_vect.transform(artq)
    opt_mat = opt_vect.transform(opts)
    # Row-wise dot product (both L2-normalised)
    aq_norm  = aq_mat.multiply(1.0 / (np.sqrt(aq_mat.power(2).sum(axis=1)) + 1e-9))
    opt_norm = opt_mat.multiply(1.0 / (np.sqrt(opt_mat.power(2).sum(axis=1)) + 1e-9))
    sim = np.array(aq_norm.multiply(opt_norm).sum(axis=1)).flatten()
    return sim.reshape(-1, 1)

cos_train = cosine_sim_features(train, art_q_vectorizer, opt_vectorizer)
cos_val   = cosine_sim_features(val,   art_q_vectorizer, opt_vectorizer)
cos_test  = cosine_sim_features(test,  art_q_vectorizer, opt_vectorizer)
print(f"  Cosine sim done ({time.time()-t0:.1f}s)")

# ── 2c. Handcrafted Lexical Features ──────────────────────────────────────────
print("  Building lexical features...")

def lexical_features(df):
    def jaccard(a, b):
        sa, sb = set(a.split()), set(b.split())
        return len(sa & sb) / (len(sa | sb) + 1e-9)

    # Feature 1: Jaccard(question, option)
    f1 = df.apply(lambda r: jaccard(r["question"], r["option_text"]), axis=1)
    # Feature 2: Jaccard(article[:400], option)
    f2 = df.apply(lambda r: jaccard(r["article"][:400], r["option_text"]), axis=1)
    # Feature 3: option length (normalised)
    f3 = df["option_text"].str.len() / 200.0
    # Feature 4: question length
    f4 = df["question"].str.len() / 100.0
    # Feature 5: option word count
    f5 = df["option_text"].str.split().str.len() / 20.0
    # Feature 6: exact match of any option word in article (recall-like)
    f6 = df.apply(lambda r: len(
        set(r["option_text"].split()) & set(r["article"].split())
    ) / (len(set(r["option_text"].split())) + 1e-9), axis=1)

    return np.column_stack([f1, f2, f3, f4, f5, f6])

lex_train = lexical_features(train)
lex_val   = lexical_features(val)
lex_test  = lexical_features(test)

# ── 2d. Combine All Features ───────────────────────────────────────────────────
X_train = hstack([X_train_ohe, csr_matrix(cos_train), csr_matrix(lex_train)])
X_val   = hstack([X_val_ohe,   csr_matrix(cos_val),   csr_matrix(lex_val)])
X_test  = hstack([X_test_ohe,  csr_matrix(cos_test),  csr_matrix(lex_test)])

print(f"  Final feature matrix : {X_train.shape}")

# ── 3. Supervised Models ───────────────────────────────────────────────────────
print("\n[3] Training supervised models...")

results = {}

# ── 3a. Logistic Regression ────────────────────────────────────────────────────
print("\n  [LR] Logistic Regression...")
t0 = time.time()
lr = LogisticRegression(
    C            = 1.0,
    max_iter     = 1000,
    solver       = "lbfgs",
    class_weight = "balanced",
    random_state = 42,
)
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_val)
lr_probs = lr.predict_proba(X_val)[:, 1]
results["LR"] = {
    "acc"  : accuracy_score(y_val, lr_preds),
    "f1"   : f1_score(y_val, lr_preds, average="macro"),
    "probs": lr_probs,
    "preds": lr_preds,
}
print(f"  Done ({time.time()-t0:.1f}s) | Acc: {results['LR']['acc']:.4f} | F1: {results['LR']['f1']:.4f}")
print(classification_report(y_val, lr_preds, target_names=["incorrect", "correct"]))
print("  Confusion Matrix:")
print(confusion_matrix(y_val, lr_preds))

# ── 3b. SVM (LinearSVC with calibration for probabilities) ────────────────────
print("\n  [SVM] Support Vector Machine...")
t0 = time.time()
svm_base = LinearSVC(
    C            = 1.0,
    max_iter     = 1000,
    class_weight = "balanced",
    random_state = 42,
)
svm = CalibratedClassifierCV(svm_base, cv=3)   # wraps for predict_proba
svm.fit(X_train, y_train)
svm_preds = svm.predict(X_val)
svm_probs = svm.predict_proba(X_val)[:, 1]
results["SVM"] = {
    "acc"  : accuracy_score(y_val, svm_preds),
    "f1"   : f1_score(y_val, svm_preds, average="macro"),
    "probs": svm_probs,
    "preds": svm_preds,
}
print(f"  Done ({time.time()-t0:.1f}s) | Acc: {results['SVM']['acc']:.4f} | F1: {results['SVM']['f1']:.4f}")
print(classification_report(y_val, svm_preds, target_names=["incorrect", "correct"]))
print("  Confusion Matrix:")
print(confusion_matrix(y_val, svm_preds))

# ── 3c. Naive Bayes ────────────────────────────────────────────────────────────
# NB requires non-negative inputs — OHE binary (0/1) is perfect
print("\n  [NB] Naive Bayes...")
t0 = time.time()
nb = MultinomialNB(alpha=1.0)
nb.fit(X_train, y_train)
nb_preds = nb.predict(X_val)
nb_probs = nb.predict_proba(X_val)[:, 1]
results["NB"] = {
    "acc"  : accuracy_score(y_val, nb_preds),
    "f1"   : f1_score(y_val, nb_preds, average="macro"),
    "probs": nb_probs,
    "preds": nb_preds,
}
print(f"  Done ({time.time()-t0:.1f}s) | Acc: {results['NB']['acc']:.4f} | F1: {results['NB']['f1']:.4f}")
print(classification_report(y_val, nb_preds, target_names=["incorrect", "correct"]))
print("  Confusion Matrix:")
print(confusion_matrix(y_val, nb_preds))

# ── 3d. Random Forest (on lexical + cosine features only — dense) ─────────────
# RF on 15K sparse OHE matrix is very slow; we use the compact feature subset
print("\n  [RF] Random Forest (on cosine + lexical features)...")
t0 = time.time()
X_train_dense = np.hstack([cos_train, lex_train])
X_val_dense   = np.hstack([cos_val,   lex_val])
X_test_dense  = np.hstack([cos_test,  lex_test])

rf = RandomForestClassifier(
    n_estimators = 200,
    class_weight = "balanced",
    random_state = 42,
    n_jobs       = -1,
)
rf.fit(X_train_dense, y_train)
rf_preds = rf.predict(X_val_dense)
rf_probs = rf.predict_proba(X_val_dense)[:, 1]
results["RF"] = {
    "acc"  : accuracy_score(y_val, rf_preds),
    "f1"   : f1_score(y_val, rf_preds, average="macro"),
    "probs": rf_probs,
    "preds": rf_preds,
}
print(f"  Done ({time.time()-t0:.1f}s) | Acc: {results['RF']['acc']:.4f} | F1: {results['RF']['f1']:.4f}")
print(classification_report(y_val, rf_preds, target_names=["incorrect", "correct"]))
print("  Confusion Matrix:")
print(confusion_matrix(y_val, rf_preds))

# ── 4. Answer-Level Accuracy ───────────────────────────────────────────────────
def answer_level_accuracy(df, probs, label="model"):
    """Pick highest-prob option per (article, question) group."""
    res = df[["article", "question", "option_label", "label"]].copy()
    res["prob"] = probs
    idx = res.groupby(["article", "question"])["prob"].idxmax()
    top = res.loc[idx]
    acc = (top["label"] == 1).mean()
    print(f"  [{label}] Answer-level accuracy: {acc:.4f}")
    return acc

print("\n[4] Answer-level evaluation (val set):")
for name, r in results.items():
    r["ans_acc"] = answer_level_accuracy(val, r["probs"], label=name)

# ── 5. Soft-Vote Ensemble ──────────────────────────────────────────────────────
print("\n[5] Soft-vote ensemble (LR + SVM + NB)...")
ens_probs = (results["LR"]["probs"] +
             results["SVM"]["probs"] +
             results["NB"]["probs"]) / 3.0
ens_preds = (ens_probs >= 0.5).astype(int)

ens_acc     = accuracy_score(y_val, ens_preds)
ens_f1      = f1_score(y_val, ens_preds, average="macro")
ens_ans_acc = answer_level_accuracy(val, ens_probs, label="Ensemble")

print(f"  [Ensemble] Val Accuracy : {ens_acc:.4f}")
print(f"  [Ensemble] Val Macro-F1 : {ens_f1:.4f}")
print("  Confusion Matrix:")
print(confusion_matrix(y_val, ens_preds))

# ── 6. Unsupervised — K-Means Clustering (REQUIRED by rubric §4.2.2) ──────────
print("\n[6] K-Means Clustering (unsupervised — required by rubric)...")
# Use compact dense features (cosine + lexical) for clustering
# We use a subset of training data to keep it fast
CLUSTER_SAMPLE = min(20000, len(X_train_dense))
idx_sample     = np.random.choice(len(X_train_dense), CLUSTER_SAMPLE, replace=False)
X_cluster      = X_train_dense[idx_sample]
y_cluster      = y_train[idx_sample]

t0 = time.time()
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_cluster)
km_labels = kmeans.labels_

# Compute silhouette score (clustering quality metric)
sil = silhouette_score(X_cluster, km_labels, sample_size=5000, random_state=42)
print(f"  K-Means done ({time.time()-t0:.1f}s)")
print(f"  Silhouette Score : {sil:.4f}  (closer to 1 = better separation)")

# Cluster purity: match cluster assignment to true label
def cluster_purity(y_true, y_pred):
    from scipy.stats import mode
    purity = 0.0
    for c in np.unique(y_pred):
        mask = y_pred == c
        majority = mode(y_true[mask], keepdims=True).mode[0]
        purity  += np.sum(y_true[mask] == majority)
    return purity / len(y_true)

purity = cluster_purity(y_cluster, km_labels)
print(f"  Cluster Purity   : {purity:.4f}")

# ── 7. Semi-Supervised — Label Propagation (bonus §4.2.2) ─────────────────────
print("\n[7] Label Propagation (semi-supervised)...")
# Use 10% labelled, 90% unlabelled (-1 means unlabelled in scikit-learn)
SEMI_SAMPLE  = min(5000, len(X_train_dense))
idx_semi     = np.random.choice(len(X_train_dense), SEMI_SAMPLE, replace=False)
X_semi       = X_train_dense[idx_semi]
y_semi_true  = y_train[idx_semi]

y_semi = y_semi_true.copy()
unlabelled_mask = np.random.rand(SEMI_SAMPLE) > 0.10   # 90% unlabelled
y_semi[unlabelled_mask] = -1

t0 = time.time()
lp = LabelPropagation(kernel="knn", n_neighbors=7, max_iter=1000)
lp.fit(X_semi, y_semi)
lp_preds = lp.predict(X_semi[unlabelled_mask])
lp_true  = y_semi_true[unlabelled_mask]
lp_acc   = accuracy_score(lp_true, lp_preds)
lp_f1    = f1_score(lp_true, lp_preds, average="macro")
print(f"  Done ({time.time()-t0:.1f}s)")
print(f"  Label Propagation — Accuracy: {lp_acc:.4f} | Macro-F1: {lp_f1:.4f}")

# ── 8. Summary Table ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  SUMMARY — Val Set Performance")
print("=" * 60)
print(f"  {'Model':<12} {'Row-Acc':>8} {'Macro-F1':>10} {'Ans-Acc':>10}")
print(f"  {'-'*44}")
for name, r in results.items():
    print(f"  {name:<12} {r['acc']:>8.4f} {r['f1']:>10.4f} {r['ans_acc']:>10.4f}")
print(f"  {'Ensemble':<12} {ens_acc:>8.4f} {ens_f1:>10.4f} {ens_ans_acc:>10.4f}")
print(f"\n  Unsupervised (K-Means):")
print(f"    Silhouette: {sil:.4f}  |  Purity: {purity:.4f}")
print(f"  Semi-Supervised (Label Propagation):")
print(f"    Accuracy: {lp_acc:.4f}  |  Macro-F1: {lp_f1:.4f}")

# ── 9. Save Models & Results ───────────────────────────────────────────────────
print("\n[9] Saving models and results...")

joblib.dump(ohe_vectorizer,   os.path.join(MODEL_DIR, "ohe_vectorizer.pkl"))
joblib.dump(art_q_vectorizer, os.path.join(MODEL_DIR, "artq_vectorizer.pkl"))
joblib.dump(opt_vectorizer,   os.path.join(MODEL_DIR, "opt_vectorizer.pkl"))
joblib.dump(lr,               os.path.join(MODEL_DIR, "lr_classifier.pkl"))
joblib.dump(svm,              os.path.join(MODEL_DIR, "svm_classifier.pkl"))
joblib.dump(nb,               os.path.join(MODEL_DIR, "nb_classifier.pkl"))
joblib.dump(rf,               os.path.join(MODEL_DIR, "rf_classifier.pkl"))
joblib.dump(kmeans,           os.path.join(MODEL_DIR, "kmeans.pkl"))

# Save val results with all model predictions
val_results = val.copy()
for name, r in results.items():
    val_results[f"{name.lower()}_prob"] = r["probs"]
    val_results[f"{name.lower()}_pred"] = r["preds"]
val_results["ensemble_prob"] = ens_probs
val_results["ensemble_pred"] = ens_preds
val_results.to_csv(os.path.join(MODEL_DIR, "val_results.csv"), index=False)

print(f"\n  All files saved to '{MODEL_DIR}/'")
print("\nDone! Next step: run model_B_train.py")

# ── 10. Inference Helper ───────────────────────────────────────────────────────
def predict_answer(article: str, question: str, options: dict,
                   model_name: str = "ensemble") -> tuple:
    """
    Predict the correct answer option.
    options = {"A": "text...", "B": "text...", "C": "text...", "D": "text..."}
    """
    ohe_vec  = joblib.load(os.path.join(MODEL_DIR, "ohe_vectorizer.pkl"))
    aq_vec   = joblib.load(os.path.join(MODEL_DIR, "artq_vectorizer.pkl"))
    opt_vec  = joblib.load(os.path.join(MODEL_DIR, "opt_vectorizer.pkl"))
    lr_clf   = joblib.load(os.path.join(MODEL_DIR, "lr_classifier.pkl"))
    svm_clf  = joblib.load(os.path.join(MODEL_DIR, "svm_classifier.pkl"))
    nb_clf   = joblib.load(os.path.join(MODEL_DIR, "nb_classifier.pkl"))

    rows, labels = [], []
    for lbl, opt_text in options.items():
        combined = f"{article.lower()} {question.lower()} {opt_text.lower()}"
        rows.append(combined)
        labels.append(lbl)

    X_ohe  = ohe_vec.transform(rows)
    # cosine similarity for each option
    aq_str = [(article[:400] + " " + question).lower()] * len(rows)
    aq_mat = aq_vec.transform(aq_str)
    op_mat = opt_vec.transform([o.lower() for o in options.values()])
    aq_n   = aq_mat.multiply(1.0 / (np.sqrt(aq_mat.power(2).sum(axis=1)) + 1e-9))
    op_n   = op_mat.multiply(1.0 / (np.sqrt(op_mat.power(2).sum(axis=1)) + 1e-9))
    cos    = np.array(aq_n.multiply(op_n).sum(axis=1)).flatten().reshape(-1, 1)

    # lexical features
    def jac(a, b):
        sa, sb = set(a.split()), set(b.split())
        return len(sa & sb) / (len(sa | sb) + 1e-9)
    lex = np.array([[
        jac(question.lower(), opt.lower()),
        jac(article[:400].lower(), opt.lower()),
        len(opt) / 200.0,
        len(question) / 100.0,
        len(opt.split()) / 20.0,
        len(set(opt.lower().split()) & set(article.lower().split())) /
        (len(set(opt.lower().split())) + 1e-9),
    ] for opt in options.values()])

    from scipy.sparse import hstack, csr_matrix
    X = hstack([X_ohe, csr_matrix(cos), csr_matrix(lex)])

    lr_p  = lr_clf.predict_proba(X)[:, 1]
    svm_p = svm_clf.predict_proba(X)[:, 1]
    nb_p  = nb_clf.predict_proba(X)[:, 1]
    probs = (lr_p + svm_p + nb_p) / 3.0

    best  = labels[int(np.argmax(probs))]
    return best, {l: float(p) for l, p in zip(labels, probs)}