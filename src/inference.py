"""
inference.py — Unified Inference API
=====================================
NUCES AL2002 Spring 2026

Single entry point for Model A and Model B at inference time; the UI and the
tests import this file. Features come from the training modules, so what a
model sees here always matches what it was trained on.

Usage
-----
    from inference import load_models, predict

    models = load_models()           # call once at app startup
    result = predict(models, article, question, options)

    # result = {
    #   "predicted_label": "B",
    #   "probabilities":   {"A": 0.12, "B": 0.61, "C": 0.18, "D": 0.09},
    #   "is_correct":      None,
    #   "distractors":     ["...", "...", "..."],
    #   "hints": {
    #       "hint_1": "...",   # general clue
    #       "hint_2": "...",   # more specific
    #       "hint_3": "...",   # near-explicit
    #   },
    #   "inference_ms": 142,
    # }
"""

import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import model_A_Train as model_a
import model_b_train as model_b
from model_A_Train import _clean
from processing import expand_question, get_relevant_sentences


def _extract_context(article: str, query: str, k: int = 3) -> str:
    """Return the k article sentences most relevant to query (Jaccard)."""
    return get_relevant_sentences(article, query, top_k=k)


def _build_combined(article: str, question: str, option: str) -> str:
    return expand_question(article, question, {"A": option})[0]["combined"]


def load_models(model_a_name: str = "lr") -> dict:
    """
    Load all artefacts for Model A and Model B.
    model_a_name: 'lr' | 'svm' | 'nb' | 'rf' | 'xgb'
    """
    return {"a": model_a.load_model_a(model_a_name), "b": model_b.load_model_b()}


def verify_answer(models: dict, article: str, question: str,
                  options: dict) -> tuple[str, dict]:
    """
    Predict the most likely correct option using Model A.
    Returns (predicted_label, {label: normalised_probability}).
    """
    return model_a.predict_answer(article, question, options, model=models["a"])


def generate_distractors(models: dict, article: str, question: str,
                         correct_answer: str, n: int = 3) -> list[str]:
    """Up to n plausible but incorrect options taken from the passage."""
    return model_b.generate_distractors(article, question, correct_answer,
                                        models["b"]["ranker"], top_k=n)


def generate_hints(models: dict, article: str, question: str,
                   correct_answer: str) -> dict[str, str]:
    """Three graduated hints: hint_1 is general, hint_3 near-explicit."""
    hints = model_b.generate_hints(article, question, correct_answer,
                                   models["b"]["scorer"], n_hints=3)
    return {f"hint_{i}": hint for i, hint in enumerate(hints, start=1)}


def predict(models: dict, article: str, question: str, options: dict,
            correct_answer: str | None = None) -> dict:
    """
    Run the full pipeline: Model A verification + Model B generation.

    correct_answer is the gold label ('A'..'D') when known. Hints and
    distractors are built around it, or around Model A's prediction otherwise.
    The module docstring shows the returned dict.
    """
    t_start = time.time()

    pred_label, probs = verify_answer(models, article, question, options)
    answer_text = options[correct_answer if correct_answer in options else pred_label]

    return {
        "predicted_label": pred_label,
        "probabilities":   probs,
        "is_correct":      None if correct_answer is None else pred_label == correct_answer,
        "distractors":     generate_distractors(models, article, question, answer_text),
        "hints":           generate_hints(models, article, question, answer_text),
        "inference_ms":    int((time.time() - t_start) * 1000),
    }
