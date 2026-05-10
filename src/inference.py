"""
inference.py — Unified Inference API
=====================================
NUCES AL2002 Spring 2026

Single entry point for both Model A and Model B at inference time.
Import this file in app.py — do NOT import model_A_Train.py or
model_B_Train.py directly in the UI (those are training scripts).

Usage
-----
    from inference import load_models, predict

    models = load_models()           # call once at app startup
    result = predict(models, article, question, options)

    # result = {
    #   "predicted_label": "B",
    #   "probabilities":   {"A": 0.12, "B": 0.61, "C": 0.18, "D": 0.09},
    #   "distractors":     ["...", "...", "..."],
    #   "hints": {
    #       "hint_1": "...",   # general clue
    #       "hint_2": "...",   # more specific
    #       "hint_3": "...",   # near-explicit
    #   },
    #   "inference_ms": 142,
    # }
"""

import os, sys, re, time, joblib, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataLoader import BASE_DIR

MODEL_A_DIR = os.path.join(BASE_DIR, "models", "model_a", "traditional")
MODEL_B_DIR = os.path.join(BASE_DIR, "models", "model_b", "traditional")


# ══════════════════════════════════════════════════════════════════════════════
# TEXT UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def _clean(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_context(article: str, query: str, k: int = 3) -> str:
    """Return the k article sentences most relevant to query (Jaccard)."""
    sents = re.split(r"(?<=[.!?])\s+", article.strip())
    sents = [s for s in sents if len(s.split()) > 4]
    if len(sents) <= k:
        return article[:800]
    q_words = set(query.split())
    scores  = [
        len(set(s.split()) & q_words) / (len(set(s.split()) | q_words) + 1e-9)
        for s in sents
    ]
    top_idx = sorted(
        sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    )
    return " ".join(sents[i] for i in top_idx)


def _build_combined(article: str, question: str, option: str) -> str:
    art_c = _clean(article)
    q_c   = _clean(question)
    opt_c = _clean(option)
    ctx   = _extract_context(art_c, q_c + " " + opt_c, k=3)
    return ctx + " " + (q_c + " ") * 3 + (opt_c + " ") * 4


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING  (cache-friendly — call once, pass dict everywhere)
# ══════════════════════════════════════════════════════════════════════════════

def load_models(model_a_name: str = "lr") -> dict:
    """
    Load all artefacts for Model A and Model B.

    Parameters
    ----------
    model_a_name : which Model A classifier to use for verification
                   options: 'lr' | 'svm' | 'nb' | 'rf' | 'xgb'

    Returns
    -------
    dict with keys: tfidf, clf_a, sent_vec, opt_vec,
                    dist_rf, hint_gb, freq_map
    """
    print(f"[inference] Loading Model A ({model_a_name}) ...")
    tfidf = joblib.load(os.path.join(MODEL_A_DIR, "tfidf_vectorizer.pkl"))
    clf_a = joblib.load(os.path.join(MODEL_A_DIR, f"{model_a_name}_classifier.pkl"))

    print("[inference] Loading Model B ...")
    sent_vec = joblib.load(os.path.join(MODEL_B_DIR, "sent_vectorizer.pkl"))
    opt_vec  = joblib.load(os.path.join(MODEL_B_DIR, "opt_vectorizer.pkl"))
    dist_rf  = joblib.load(os.path.join(MODEL_B_DIR, "distractor_rf.pkl"))
    hint_gb  = joblib.load(os.path.join(MODEL_B_DIR, "hint_gb.pkl"))
    freq_map = joblib.load(os.path.join(MODEL_B_DIR, "freq_map.pkl"))

    print("[inference] All models loaded.")
    return dict(
        tfidf    = tfidf,
        clf_a    = clf_a,
        sent_vec = sent_vec,
        opt_vec  = opt_vec,
        dist_rf  = dist_rf,
        hint_gb  = hint_gb,
        freq_map = freq_map,
    )


# ══════════════════════════════════════════════════════════════════════════════
# MODEL A — ANSWER VERIFICATION
# ══════════════════════════════════════════════════════════════════════════════

def verify_answer(models: dict,
                  article: str,
                  question: str,
                  options: dict) -> tuple[str, dict]:
    """
    Predict the most likely correct option using Model A.

    Parameters
    ----------
    models  : dict from load_models()
    article : passage text
    question: question text
    options : {'A': '...', 'B': '...', 'C': '...', 'D': '...'}

    Returns
    -------
    (predicted_label, normalised_probability_dict)
    e.g. ('B', {'A': 0.12, 'B': 0.61, 'C': 0.18, 'D': 0.09})
    """
    tfidf = models["tfidf"]
    clf_a = models["clf_a"]

    rows, labels = [], []
    for lbl, opt_text in options.items():
        rows.append(_build_combined(article, question, opt_text))
        labels.append(lbl)

    raw   = clf_a.predict_proba(tfidf.transform(rows))[:, 1]
    e     = np.exp(raw - raw.max())
    norms = e / (e.sum() + 1e-9)

    pred  = labels[int(np.argmax(norms))]
    probs = {l: float(p) for l, p in zip(labels, norms)}
    return pred, probs


# ══════════════════════════════════════════════════════════════════════════════
# MODEL B — DISTRACTOR GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def _cosine(vec, a: str, b: str) -> float:
    va = vec.transform([a])
    vb = vec.transform([b])
    num = va.multiply(vb).sum()
    den = (np.sqrt(va.power(2).sum()) * np.sqrt(vb.power(2).sum())) + 1e-9
    return float(num / den)


def generate_distractors(models: dict,
                         article: str,
                         question: str,
                         correct_answer: str,
                         n: int = 3) -> list[str]:
    """
    Generate n plausible but incorrect distractor options.
    Uses the trained distractor RF ranker from Model B.
    """
    opt_vec  = models["opt_vec"]
    dist_rf  = models["dist_rf"]
    freq_map = models["freq_map"]

    art_c  = _clean(article)
    ans_c  = _clean(correct_answer)
    ans_toks = set(ans_c.split())

    # ── Candidate extraction ──────────────────────────────────────────────────
    words = art_c.split()
    candidates = set()

    for n_gram in range(1, 5):
        for i in range(len(words) - n_gram + 1):
            phrase = " ".join(words[i:i+n_gram])
            phrase_toks = set(phrase.split())
            if not phrase_toks:
                continue
            overlap = len(phrase_toks & ans_toks) / (len(phrase_toks) + 1e-9)
            if overlap < 0.6 and len(phrase) > 2:
                candidates.add(phrase)

    # Frequency-based substitution
    for word in list(ans_toks)[:5]:
        ans_freq = freq_map.get(word, 1)
        subs = [
            w for w, f in freq_map.items()
            if abs(f - ans_freq) / (ans_freq + 1) < 0.5
            and w != word and w not in ans_toks and len(w) > 2
        ][:8]
        for sub in subs:
            cand = ans_c.replace(word, sub)
            if cand != ans_c:
                candidates.add(cand)

    candidates.discard(ans_c)
    candidates = [c for c in candidates if c.strip()]

    if not candidates:
        sents = re.split(r"(?<=[.!?])\s+", article.strip())
        return [s[:60] for s in sents[:n] if len(s) > 8]

    # ── Feature engineering ───────────────────────────────────────────────────
    def feat(cand):
        cc = _clean(cand)
        c0 = _cosine(opt_vec, cc, ans_c)
        c1 = _cosine(opt_vec, cc, art_c[:400])
        sa, sb = set(cc.split()), set(ans_c.split())
        j3 = len(sa & sb) / (len(sa | sb) + 1e-9)
        cov = len(set(cc.split()) & set(art_c.split())) / (len(set(cc.split())) + 1e-9)
        ex  = float(cc in art_c)
        lr  = len(cc) / (len(ans_c) + 1)
        cf  = np.mean([freq_map.get(t, 0) for t in cc.split()] or [0]) / 1000.0
        af  = np.mean([freq_map.get(t, 0) for t in ans_c.split()] or [0]) / 1000.0
        return np.array([c0, c1, 0.0, j3, cov, ex, lr,
                         abs(len(cc.split()) - len(ans_c.split())) / 5.0,
                         cf, af, cf / (af + 1e-9), 0.0], dtype=np.float32)

    feats = np.array([feat(c) for c in candidates])
    probs = dist_rf.predict_proba(feats)[:, 1]
    order = np.argsort(probs)[::-1]

    # ── Diversity filter ──────────────────────────────────────────────────────
    chosen = []
    for idx in order:
        cand = candidates[idx]
        if chosen:
            too_sim = any(
                _cosine(opt_vec, _clean(cand), _clean(c)) > 0.7
                for c in chosen
            )
            if too_sim:
                continue
        chosen.append(cand)
        if len(chosen) == n:
            break

    # Pad if needed
    if len(chosen) < n:
        sents = re.split(r"(?<=[.!?])\s+", article.strip())
        for s in sents:
            if len(chosen) >= n:
                break
            if s not in chosen:
                chosen.append(s[:60])

    return chosen[:n]


# ══════════════════════════════════════════════════════════════════════════════
# MODEL B — HINT GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_hints(models: dict,
                   article: str,
                   question: str,
                   correct_answer: str) -> dict[str, str]:
    """
    Generate 3 graduated hints (hint_1 = general, hint_3 = near-explicit).

    Returns
    -------
    {'hint_1': '...', 'hint_2': '...', 'hint_3': '...'}
    """
    sent_vec = models["sent_vec"]
    hint_gb  = models["hint_gb"]

    sents = re.split(r"(?<=[.!?])\s+", article.strip())
    sents = [s.strip() for s in sents if len(s.split()) > 4]

    if not sents:
        return {
            "hint_1": "Read the passage carefully.",
            "hint_2": "Look for key phrases related to the question.",
            "hint_3": f"Focus on the part of the passage that answers: {question}",
        }

    q_vec    = sent_vec.transform([_clean(question)])
    ans_toks = set(_clean(correct_answer).split())

    scored = []
    for pos, sent in enumerate(sents):
        s_clean = _clean(sent)
        s_vec   = sent_vec.transform([s_clean])

        cos_q = float(q_vec.multiply(s_vec).sum() /
                      (np.sqrt(q_vec.power(2).sum()) *
                       np.sqrt(s_vec.power(2).sum()) + 1e-9))

        ans_vec = sent_vec.transform([_clean(correct_answer)])
        cos_a   = float(ans_vec.multiply(s_vec).sum() /
                        (np.sqrt(ans_vec.power(2).sum()) *
                         np.sqrt(s_vec.power(2).sum()) + 1e-9))

        sa, sb = set(s_clean.split()), set(_clean(question).split())
        jacc   = len(sa & sb) / (len(sa | sb) + 1e-9)

        ans_toks_in_sent = set(s_clean.split()) & ans_toks
        cov    = len(ans_toks_in_sent) / (len(ans_toks) + 1e-9)
        hit    = float(bool(ans_toks_in_sent))

        feat = np.array([[
            cos_q, cos_a, jacc, cov, hit,
            pos / (len(sents) + 1e-9),
            len(sent.split()) / 30.0,
            float(len(sent.split()) > 5),
        ]], dtype=np.float32)

        prob = float(hint_gb.predict_proba(feat)[0, 1])
        scored.append((prob, sent))

    scored.sort(key=lambda x: x[0], reverse=True)
    top3 = [s for _, s in scored[:3]]

    while len(top3) < 3:
        top3.append("Refer to the passage for more context.")

    return {
        "hint_1": top3[2],   # least revealing
        "hint_2": top3[1],
        "hint_3": top3[0],   # most revealing
    }


# ══════════════════════════════════════════════════════════════════════════════
# UNIFIED PREDICT  (main entry point for app.py)
# ══════════════════════════════════════════════════════════════════════════════

def predict(models: dict,
            article: str,
            question: str,
            options: dict,
            correct_answer: str | None = None) -> dict:
    """
    Run the full inference pipeline: Model A verification + Model B generation.

    Parameters
    ----------
    models         : dict from load_models()
    article        : passage text
    question       : question text
    options        : {'A': '...', 'B': '...', 'C': '...', 'D': '...'}
    correct_answer : if provided, used for distractor/hint generation;
                     if None, the Model A prediction is used instead

    Returns
    -------
    {
      "predicted_label": "B",
      "probabilities":   {"A": 0.12, "B": 0.61, "C": 0.18, "D": 0.09},
      "is_correct":      True | False | None  (None if gold unknown),
      "distractors":     ["...", "...", "..."],
      "hints": {
          "hint_1": "...",
          "hint_2": "...",
          "hint_3": "...",
      },
      "inference_ms": 142,
    }
    """
    t_start = time.time()

    # Model A
    pred_label, probs = verify_answer(models, article, question, options)

    # For distractor/hint generation use the gold answer if provided,
    # else fall back to the model's prediction
    answer_text = (
        options.get(correct_answer, options.get(pred_label, ""))
        if correct_answer
        else options.get(pred_label, "")
    )

    # Model B
    distractors = generate_distractors(models, article, question, answer_text)
    hints       = generate_hints(models, article, question, answer_text)

    is_correct = (
        (pred_label == correct_answer)
        if correct_answer is not None
        else None
    )

    elapsed_ms = int((time.time() - t_start) * 1000)

    return {
        "predicted_label": pred_label,
        "probabilities":   probs,
        "is_correct":      is_correct,
        "distractors":     distractors,
        "hints":           hints,
        "inference_ms":    elapsed_ms,
    }
