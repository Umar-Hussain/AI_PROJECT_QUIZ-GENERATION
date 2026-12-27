"""
test_pipeline.py — preprocessing, features and Model A/B helpers

Fits tiny models on made-up stories, so it needs neither RACE nor trained
artefacts:
    pytest tests/test_pipeline.py -v
"""

import os, sys
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import model_A_Train as model_a
import model_b_train as model_b      # must not start a training run
from inference import predict
from processing import expand_options, get_relevant_sentences, split_sentences

PLACES = ["the old museum", "a small bakery", "the river park", "the central library"]
NAMES  = ["Anna", "Ben", "Carla", "David", "Emma", "Farid"]


def story(name, place):
    return (f"The weather had been strange all week. {name} went to {place} on Monday. "
            "Many people walked around that morning. The streets were full of loud music. "
            "Everyone laughed about it later at dinner.")


@pytest.fixture(scope="module")
def questions():
    rows = []
    for i, name in enumerate(NAMES * 4):
        answer = i % 4
        rows.append({"article": story(name, PLACES[answer]),
                     "question": f"Where did {name} go on Monday?",
                     **dict(zip("ABCD", PLACES)), "answer": "ABCD"[answer]})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def models(questions):
    rows = expand_options(questions)
    vecs = {"tfidf":    TfidfVectorizer().fit(rows["combined"]),
            "artq_vec": TfidfVectorizer().fit(rows["article"] + " " + rows["question"]),
            "opt_vec":  TfidfVectorizer().fit(rows["option_text"])}
    X = model_a.build_feature_sets(rows, **vecs)["full"]

    dist = model_b.build_distractor_dataset(questions)
    hint = model_b.build_hint_dataset(questions)
    return {
        "a": {"name": "lr", "clf": LogisticRegression(max_iter=1000).fit(X, rows["label"]), **vecs},
        "b": {"ranker": LogisticRegression().fit(model_b.distractor_features(dist), dist["label"]),
              "scorer": LogisticRegression().fit(hint.drop(columns="label"), hint["label"])},
    }


def test_context_is_the_relevant_part_of_a_long_article():
    filler  = "Nothing about that topic appears here. " * 30
    context = get_relevant_sentences(filler + "Brazil holds most of the rainforest.",
                                     "which country holds the rainforest", top_k=1)
    assert context == "brazil holds most of the rainforest"


def test_expand_options_labels_only_the_answer(questions):
    rows = expand_options(questions)
    assert len(rows) == 4 * len(questions)
    assert rows["label"].mean() == 0.25
    first = rows.iloc[0]
    assert first["combined"].count(first["question"]) == 3


def test_cosine_feature_compares_words_not_column_numbers(questions, models):
    rows = expand_options(questions)
    cos  = model_a.cosine_feature(rows, models["a"]["artq_vec"], models["a"]["opt_vec"]).ravel()
    is_answer = rows["label"].values == 1
    assert cos[is_answer].min() > cos[~is_answer].max()


def test_hint_training_sees_every_sentence(questions):
    hints = model_b.build_hint_dataset(questions)
    assert len(hints) == 5 * len(questions)
    assert 0 < hints["label"].mean() < 1


def test_distractors_match_the_answer_length_and_never_reuse_it(questions, models):
    row  = questions.iloc[0]
    made = model_b.generate_distractors(row["article"], row["question"], row["A"],
                                        models["b"]["ranker"])
    assert len(set(made)) == 3
    for text in made:
        assert 2 <= len(text.split()) <= 4
        assert not {"old", "museum"} & set(text.split())


def test_no_placeholder_distractors_for_a_tiny_passage(models):
    assert model_b.generate_distractors("It is.", "What is it?", "It", models["b"]["ranker"]) == []


def test_predict_end_to_end(models):
    result = predict(models, story("Grace", "the river park"), "Where did Grace go on Monday?",
                     dict(zip("ABCD", PLACES)), correct_answer="C")
    assert result["predicted_label"] == "C" and result["is_correct"] is True
    assert np.isclose(sum(result["probabilities"].values()), 1.0)
    assert result["hints"]["hint_3"] == "Grace went to the river park on Monday."
    assert len(result["distractors"]) == 3
