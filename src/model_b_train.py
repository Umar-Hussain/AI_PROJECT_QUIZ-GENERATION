"""
model_b_train.py — Model B: Distractor & Hint Generator (FAST version)
"""

import os, sys, re, time, joblib, warnings
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataLoader import BASE_DIR

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

DATA_DIR  = os.path.join(BASE_DIR, "data",   "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "model_b", "traditional")
os.makedirs(MODEL_DIR, exist_ok=True)

# --- Global Variables for Inference ---
sent_vec = None
opt_vec = None
FREQ_MAP = {}

# ══════════════════════════════════════════════════════════════════════════════
# 0.  Helpers & Inference Functions (Safe to Import)
# ══════════════════════════════════════════════════════════════════════════════

STOPWORDS = {
    "a","an","the","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could",
    "should","may","might","shall","can","to","of","in","on",
    "at","by","for","with","about","as","from","into","through",
    "and","or","but","if","not","no","so","yet","both","either",
    "i","me","my","we","our","you","your","he","his","she","her",
    "it","its","they","their","them","this","that","these","those",
    "what","which","who","whom","when","where","why","how",
}

def clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text: str) -> list:
    return [w for w in clean(text).split()
            if w and w not in STOPWORDS and len(w) > 1]

def split_sentences(text: str) -> list:
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    sents = [s.strip() for s in sents if len(s.strip()) > 8]
    if len(sents) < 2 and len(text.split()) > 15:
        words = text.split()
        sents = [" ".join(words[i:i+15]) for i in range(0, len(words), 15)]
    return sents

def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa and not sb: return 0.0
    return len(sa & sb) / (len(sa | sb) + 1e-9)

def token_coverage(context: str, phrase: str) -> float:
    t_phrase = set(tokenize(phrase))
    if not t_phrase: return 0.0
    return len(set(tokenize(context)) & t_phrase) / len(t_phrase)

def extract_candidates(article: str, correct_answer: str, max_cands: int = 25) -> list:
    art_clean  = clean(article)
    ans_clean  = clean(correct_answer)
    ans_tokens = set(tokenize(correct_answer))
    words      = art_clean.split()
    candidates = set()

    for n in range(1, 4):
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i+n])
            phrase_tokens = set(tokenize(phrase))
            if not phrase_tokens: continue
            overlap = len(phrase_tokens & ans_tokens) / (len(phrase_tokens) + 1e-9)
            if overlap < 0.6 and len(phrase) > 2:
                candidates.add(phrase)

    for word in list(ans_tokens)[:3]:
        ans_freq = FREQ_MAP.get(word, 1)
        substitutes = [
            w for w, f in FREQ_MAP.items()
            if abs(f - ans_freq) / (ans_freq + 1) < 0.5
            and w != word and w not in ans_tokens and len(w) > 2
        ][:5]
        for sub in substitutes:
            cand = ans_clean.replace(word, sub)
            if cand != ans_clean:
                candidates.add(cand)

    candidates.discard(ans_clean)
    candidates = [c for c in candidates if c.strip()]
    if not candidates: return []

    cands_list = list(candidates)
    try:
        all_texts  = cands_list + [ans_clean]
        mat        = normalize(opt_vec.transform(all_texts), norm="l2")
        cos_scores = cosine_similarity(mat[:-1], mat[-1:]).flatten()
        plaus      = cos_scores * (1 - cos_scores)
        freq_sc    = np.array([np.mean([FREQ_MAP.get(t, 0) for t in tokenize(c)] or [0]) for c in cands_list])
        order      = np.argsort(freq_sc * plaus)[::-1]
        cands_list = [cands_list[i] for i in order[:max_cands]]
    except Exception:
        cands_list = cands_list[:max_cands]
    return cands_list

def distractor_features_batch(candidates: list, correct_answer: str, article: str, question: str) -> np.ndarray:
    n = len(candidates)
    if n == 0: return np.zeros((0, 12), dtype=np.float32)

    ans_clean = clean(correct_answer) or "unknown"
    art_clean = clean(article[:500])  or "unknown"
    q_clean   = clean(question)       or "unknown"

    try:
        all_texts = candidates + [ans_clean, art_clean, q_clean]
        mat = normalize(opt_vec.transform(all_texts), norm="l2")
    except Exception:
        return np.zeros((n, 12), dtype=np.float32)

    cand_mat = mat[:n]          
    ans_vec  = mat[n:n+1]
    art_vec  = mat[n+1:n+2]
    q_vec    = mat[n+2:n+3]

    f0 = cosine_similarity(cand_mat, ans_vec).flatten()
    f1 = cosine_similarity(cand_mat, art_vec).flatten()
    f2 = cosine_similarity(cand_mat, q_vec).flatten()
    f3 = np.array([jaccard(c, ans_clean) for c in candidates], dtype=np.float32)
    f4 = np.array([jaccard(art_clean[:300], c) for c in candidates], dtype=np.float32)
    f5 = np.array([token_coverage(art_clean, c) for c in candidates], dtype=np.float32)
    f6 = np.array([float(c in art_clean) for c in candidates], dtype=np.float32)
    f7 = np.array([len(c)/(len(ans_clean)+1) for c in candidates], dtype=np.float32)
    f8 = np.array([abs(len(c.split())-len(ans_clean.split()))/5. for c in candidates], dtype=np.float32)

    ans_freq = np.mean([FREQ_MAP.get(t,0) for t in tokenize(ans_clean)] or [0])
    f9  = np.array([np.mean([FREQ_MAP.get(t,0) for t in tokenize(c)] or [0])/1000. for c in candidates], dtype=np.float32)
    f10 = np.full(n, ans_freq / 1000., dtype=np.float32)
    f11 = f9 * 1000. / (ans_freq + 1.)

    return np.column_stack([f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11]).astype(np.float32)

def select_distractors(article, question, correct_answer, n=3, clf=None, diversity_thresh=0.3):
    candidates = extract_candidates(article, correct_answer, max_cands=40)
    if not candidates: return [s[:80] for s in split_sentences(clean(article))[:n]]

    feats = distractor_features_batch(candidates, correct_answer, article, question)
    if feats.shape[0] == 0: return [s[:80] for s in split_sentences(clean(article))[:n]]

    probs = clf.predict_proba(feats)[:, 1]
    order = np.argsort(probs)[::-1]

    try: cand_mat = normalize(opt_vec.transform(candidates), norm="l2")
    except Exception: cand_mat = None

    chosen, chosen_idxs = [], []
    for idx in order:
        if chosen and cand_mat is not None:
            sims = cosine_similarity(cand_mat[chosen_idxs], cand_mat[int(idx):int(idx)+1]).flatten()
            if np.any(sims > (1 - diversity_thresh)): continue
        chosen.append(candidates[idx])
        chosen_idxs.append(int(idx))
        if len(chosen) == n: break

    while len(chosen) < n:
        for s in split_sentences(clean(article)):
            if len(chosen) >= n: break
            if s not in chosen and clean(correct_answer) not in s: chosen.append(s[:80])
        break

    return chosen[:n]

def generate_hints(article, question, correct_answer, clf=None):
    sents = split_sentences(article)
    if not sents:
        return {"hint_1": "Read the passage.", "hint_2": "Look for key phrases.", "hint_3": f"Relates to: {question}"}

    q_clean, c_clean = clean(question), clean(correct_answer)
    ans_toks = set(tokenize(c_clean))
    texts = [clean(s) for s in sents] + [q_clean, c_clean]
    
    try: mat = normalize(sent_vec.transform(texts), norm="l2")
    except Exception:
        top3 = (sents + ["Refer to passage."] * 3)[:3]
        return {"hint_1": top3[2], "hint_2": top3[1], "hint_3": top3[0]}

    sent_mat = mat[:len(sents)]
    q_vec, ans_vec = mat[len(sents):len(sents)+1], mat[len(sents)+1:len(sents)+2]
    cos_q, cos_ans = cosine_similarity(sent_mat, q_vec).flatten(), cosine_similarity(sent_mat, ans_vec).flatten()

    feat_batch = np.array([
        [cos_q[p], cos_ans[p], jaccard(q_clean, clean(s)), token_coverage(clean(s), c_clean),
         float(any(t in clean(s) for t in ans_toks)), p / (len(sents)+1e-9),
         len(s.split())/30., float(len(s.split())>5)]
        for p, s in enumerate(sents)
    ], dtype=np.float32)

    probs = clf.predict_proba(feat_batch)[:, 1]
    order = np.argsort(probs)[::-1]
    top3  = [sents[i] for i in order[:3]]
    while len(top3) < 3: top3.append("Refer to the passage.")

    return {"hint_1": top3[2], "hint_2": top3[1], "hint_3": top3[0]}

def load_model_b(model_dir: str = MODEL_DIR) -> dict:
    return {
        "sent_vec": joblib.load(os.path.join(model_dir, "sent_vectorizer.pkl")),
        "opt_vec" : joblib.load(os.path.join(model_dir, "opt_vectorizer.pkl")),
        "dist_rf" : joblib.load(os.path.join(model_dir, "distractor_rf.pkl")),
        "hint_gb" : joblib.load(os.path.join(model_dir, "hint_gb.pkl")),
        "freq_map": joblib.load(os.path.join(model_dir, "freq_map.pkl")),
    }

def generate(article: str, question: str, correct_answer: str, models: dict = None, n_distractors: int = 3) -> dict:
    if models is None:
        models = load_model_b()

    global sent_vec, opt_vec, FREQ_MAP
    sent_vec = models["sent_vec"]
    opt_vec  = models["opt_vec"]
    FREQ_MAP = models["freq_map"]

    return {
        "distractors": select_distractors(article, question, correct_answer, n=n_distractors, clf=models["dist_rf"]),
        "hints": generate_hints(article, question, correct_answer, clf=models["hint_gb"]),
    }

# ══════════════════════════════════════════════════════════════════════════════
# 1.  TRAINING PIPELINE (Protected from Import)
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Model B Training (FAST) — NUCES AI Project 2026")
    print("=" * 60)
    print("\n[1] Loading data...")

    train_exp = pd.read_csv(os.path.join(DATA_DIR, "train_expanded.csv"))
    val_exp   = pd.read_csv(os.path.join(DATA_DIR, "val_expanded.csv"))

    for col in ["article", "question", "option_text", "option_label", "combined"]:
        for df in (train_exp, val_exp):
            df[col] = df[col].fillna("").astype(str)

    train_raw = (train_exp[train_exp["label"] == 1]
                 [["article", "question", "option_text", "option_label"]]
                 .copy().reset_index(drop=True)
                 .rename(columns={"option_text": "correct_answer", "option_label": "answer"}))

    print("\n[2] Fitting TF-IDF vectorizers...")
    all_articles = train_exp["article"].unique().tolist()
    sent_vec = TfidfVectorizer(max_features=10000, stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=2, norm="l2")
    sent_vec.fit(all_articles)
    opt_vec = TfidfVectorizer(max_features=8000, stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=1, norm="l2")
    opt_vec.fit(train_exp["option_text"].tolist())

    print("\n[3] Building corpus frequency map...")
    freq_counter = Counter()
    for art in all_articles: freq_counter.update(tokenize(art))
    FREQ_MAP = dict(freq_counter.most_common(50000))

    print("\n[4] Building distractor ranker training data...")
    def add_group_key(df):
        df = df.copy()
        if "id" in df.columns: df["_group"] = df["id"].astype(str) + "||" + df["question"].astype(str)
        else: df["_group"] = (np.arange(len(df)) // 4).astype(str)
        return df

    train_exp, val_exp = add_group_key(train_exp), add_group_key(val_exp)
    group_list = list(train_exp.groupby("_group"))
    SAMPLE_SIZE = min(8000, len(group_list))
    dist_X_rows, dist_y_rows = [], []

    for grp_key, grp in group_list[:SAMPLE_SIZE]:
        correct_rows, wrong_rows = grp[grp["label"] == 1], grp[grp["label"] == 0]
        if correct_rows.empty: continue
        article, question, correct = correct_rows.iloc[0]["article"], correct_rows.iloc[0]["question"], correct_rows.iloc[0]["option_text"]
        real_dis = wrong_rows["option_text"].tolist()
        candidates = extract_candidates(article, correct, max_cands=20)
        if not candidates: continue
        feats = distractor_features_batch(candidates, correct, article, question)
        for i, cand in enumerate(candidates):
            dist_X_rows.append(feats[i])
            dist_y_rows.append(int(any(jaccard(cand, rd) > 0.4 for rd in real_dis)))

    dist_X, dist_y = np.array(dist_X_rows, dtype=np.float32), np.array(dist_y_rows, dtype=np.int32)

    print("\n[5] Training distractor ranker...")
    cw = {0: float(compute_class_weight("balanced", classes=np.array([0,1]), y=dist_y)[0]), 1: float(compute_class_weight("balanced", classes=np.array([0,1]), y=dist_y)[1])}
    dist_lr = LogisticRegression(C=2.0, max_iter=500, solver="saga", class_weight=cw, random_state=RANDOM_STATE).fit(dist_X, dist_y)
    dist_rf = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight=cw, random_state=RANDOM_STATE, n_jobs=-1).fit(dist_X, dist_y)

    print("\n[6] Evaluating distractor pipeline on val set...")
    val_list, EVAL_LIMIT = list(val_exp.groupby("_group")), min(300, len(list(val_exp.groupby("_group"))))
    dist_evals = {"precision": [], "recall": [], "f1": [], "rank_correct": []}

    for grp_key, grp in val_list[:EVAL_LIMIT]:
        correct_rows, wrong_rows = grp[grp["label"] == 1], grp[grp["label"] == 0]
        if correct_rows.empty or wrong_rows.empty: continue
        article, question, correct = correct_rows.iloc[0]["article"], correct_rows.iloc[0]["question"], correct_rows.iloc[0]["option_text"]
        real_dis = wrong_rows["option_text"].tolist()
        gen_dis = select_distractors(article, question, correct, n=3, clf=dist_rf)
        tp = sum(1 for g in gen_dis if any(jaccard(g, r) > 0.3 for r in real_dis))
        prec, recall = tp / (len(gen_dis) + 1e-9), tp / (len(real_dis) + 1e-9)
        dist_evals["precision"].append(prec)
        dist_evals["recall"].append(recall)
        dist_evals["f1"].append(2 * prec * recall / (prec + recall + 1e-9))
        dist_evals["rank_correct"].append(float(clean(correct) not in [clean(g) for g in gen_dis]))

    print("\n[7] Building hint scorer training data (batch)...")
    HINT_SAMPLE = min(6000, len(train_raw))
    hint_idx = np.random.RandomState(RANDOM_STATE+1).choice(len(train_raw), HINT_SAMPLE, replace=False)
    hint_X_rows, hint_y_rows = [], []

    for i in hint_idx:
        row = train_raw.iloc[i]
        sents = split_sentences(row["article"])
        if len(sents) < 2 or len(sents) > 60: continue
        q_clean, c_clean = clean(row["question"]), clean(row["correct_answer"])
        ans_toks = set(tokenize(c_clean))
        try: mat = normalize(sent_vec.transform([clean(s) for s in sents] + [q_clean, c_clean]), norm="l2")
        except Exception: continue
        sent_mat, q_vec, ans_vec = mat[:len(sents)], mat[len(sents):len(sents)+1], mat[len(sents)+1:len(sents)+2]
        cos_q, cos_ans = cosine_similarity(sent_mat, q_vec).flatten(), cosine_similarity(sent_mat, ans_vec).flatten()
        for pos, sent in enumerate(sents):
            s_clean = clean(sent)
            hint_X_rows.append(np.array([cos_q[pos], cos_ans[pos], jaccard(q_clean, s_clean), token_coverage(s_clean, c_clean), float(any(t in s_clean for t in ans_toks)), pos / (len(sents) + 1e-9), len(sent.split()) / 30.0, float(len(sent.split()) > 5)], dtype=np.float32))
            hint_y_rows.append(int(token_coverage(s_clean, c_clean) > 0.4))

    hint_X, hint_y = np.array(hint_X_rows, dtype=np.float32), np.array(hint_y_rows, dtype=np.int32)

    print("\n[8] Training hint scorer...")
    cw_h = {0: float(compute_class_weight("balanced", classes=np.array([0,1]), y=hint_y)[0]), 1: float(compute_class_weight("balanced", classes=np.array([0,1]), y=hint_y)[1])}
    hint_lr = LogisticRegression(C=1.0, max_iter=300, solver="saga", class_weight=cw_h, random_state=RANDOM_STATE).fit(hint_X, hint_y)
    hint_gb = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE).fit(hint_X, hint_y)

    print("\n[9] Evaluating hint pipeline on val set...")
    hit_at_1, hit_at_2, hit_at_3 = [], [], []
    for grp_key, grp in val_list[:EVAL_LIMIT]:
        correct_rows = grp[grp["label"] == 1]
        if correct_rows.empty: continue
        article, question, correct = correct_rows.iloc[0]["article"], correct_rows.iloc[0]["question"], correct_rows.iloc[0]["option_text"]
        hints = generate_hints(article, question, correct, clf=hint_gb)
        for k, key in enumerate(["hint_1","hint_2","hint_3"], start=1):
            hit = token_coverage(clean(hints[key]), clean(correct)) > 0.3
            if k == 1: hit_at_1.append(float(hit))
            if k == 2: hit_at_2.append(float(hit))
            if k == 3: hit_at_3.append(float(hit))

    print("\n[10] Saving artefacts...")
    joblib.dump(sent_vec, os.path.join(MODEL_DIR, "sent_vectorizer.pkl"))
    joblib.dump(opt_vec,  os.path.join(MODEL_DIR, "opt_vectorizer.pkl"))
    joblib.dump(dist_lr,  os.path.join(MODEL_DIR, "distractor_lr.pkl"))
    joblib.dump(dist_rf,  os.path.join(MODEL_DIR, "distractor_rf.pkl"))
    joblib.dump(hint_lr,  os.path.join(MODEL_DIR, "hint_lr.pkl"))
    joblib.dump(hint_gb,  os.path.join(MODEL_DIR, "hint_gb.pkl"))
    joblib.dump(FREQ_MAP, os.path.join(MODEL_DIR, "freq_map.pkl"))
    print(f"Saved to {MODEL_DIR}")