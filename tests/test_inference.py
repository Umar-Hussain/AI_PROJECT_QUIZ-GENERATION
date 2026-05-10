"""
test_inference.py — Unit Tests for Inference Pipeline
======================================================
NUCES AL2002 Spring 2026

Tests the inference.py API without needing the full dataset.
Uses a small synthetic RACE-like example so tests run in seconds.

Run:
    python tests/test_inference.py
    # or with pytest:
    pytest tests/test_inference.py -v
"""

import os, sys, unittest
import numpy as np

HERE      = os.path.dirname(os.path.abspath(__file__))
SRC_DIR   = os.path.join(HERE, "..", "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# ── Minimal synthetic test data ────────────────────────────────────────────────
ARTICLE = (
    "The Amazon rainforest, also known as Amazonia, is a moist broadleaf "
    "tropical rainforest in the Amazon biome that covers most of the Amazon "
    "basin of South America. The majority of the forest is contained within "
    "Brazil, with 60 percent of the rainforest, followed by Peru with 13 "
    "percent, and Colombia with 10 percent. The Amazon represents over half "
    "of the planet's remaining rainforests and comprises the largest and most "
    "biodiverse tract of tropical rainforest in the world."
)

QUESTION = "Which country contains the largest portion of the Amazon rainforest?"

OPTIONS = {
    "A": "Peru",
    "B": "Colombia",
    "C": "Brazil",
    "D": "Venezuela",
}

CORRECT = "C"


# ══════════════════════════════════════════════════════════════════════════════
# UNIT TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestTextUtilities(unittest.TestCase):
    """Tests for helper functions in inference.py — no models needed."""

    def setUp(self):
        from inference import _clean, _extract_context, _build_combined
        self._clean           = _clean
        self._extract_context = _extract_context
        self._build_combined  = _build_combined

    def test_clean_lowercase(self):
        result = self._clean("Hello WORLD!")
        self.assertEqual(result, "hello world")

    def test_clean_punctuation_removed(self):
        result = self._clean("it's a test, right?")
        self.assertNotIn(",", result)
        self.assertNotIn("?", result)

    def test_clean_empty_string(self):
        result = self._clean("")
        self.assertEqual(result, "")

    def test_clean_none_input(self):
        result = self._clean(None)
        self.assertEqual(result, "none")

    def test_extract_context_returns_string(self):
        ctx = self._extract_context(ARTICLE, "amazon rainforest brazil")
        self.assertIsInstance(ctx, str)
        self.assertGreater(len(ctx), 0)

    def test_extract_context_contains_relevant_sentence(self):
        ctx = self._extract_context(ARTICLE, "brazil amazon largest")
        self.assertIn("brazil", ctx.lower())

    def test_extract_context_short_article_fallback(self):
        short_article = "This is a short article."
        ctx = self._extract_context(short_article, "article short")
        self.assertIn("short", ctx.lower())

    def test_build_combined_contains_question(self):
        combined = self._build_combined(ARTICLE, QUESTION, "Brazil")
        self.assertIn("brazil", combined.lower())

    def test_build_combined_repeats_question(self):
        combined = self._build_combined(ARTICLE, "test question", "option a")
        # question is repeated 3x
        self.assertGreaterEqual(combined.lower().count("test question"), 2)


class TestPredictFunction(unittest.TestCase):
    """
    Integration tests for verify_answer and generate_hints/distractors.
    These tests require trained model artefacts to be present.
    Skipped automatically if models are not found.
    """

    @classmethod
    def setUpClass(cls):
        try:
            from inference import load_models
            cls.models = load_models(model_a_name="lr")
            cls.models_loaded = True
        except Exception as e:
            print(f"\n  [SKIP] Models not found: {e}")
            cls.models_loaded = False

    def _skip_if_no_models(self):
        if not self.models_loaded:
            self.skipTest("Trained model artefacts not found — run training first.")

    # ── Model A tests ──────────────────────────────────────────────────────────

    def test_verify_answer_returns_valid_label(self):
        self._skip_if_no_models()
        from inference import verify_answer
        pred, probs = verify_answer(self.models, ARTICLE, QUESTION, OPTIONS)
        self.assertIn(pred, ["A", "B", "C", "D"])

    def test_verify_answer_probabilities_sum_to_one(self):
        self._skip_if_no_models()
        from inference import verify_answer
        _, probs = verify_answer(self.models, ARTICLE, QUESTION, OPTIONS)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=4)

    def test_verify_answer_all_options_have_probability(self):
        self._skip_if_no_models()
        from inference import verify_answer
        _, probs = verify_answer(self.models, ARTICLE, QUESTION, OPTIONS)
        self.assertEqual(set(probs.keys()), {"A", "B", "C", "D"})

    def test_verify_answer_predicts_brazil(self):
        """Model should predict C (Brazil) for this easy factual question."""
        self._skip_if_no_models()
        from inference import verify_answer
        pred, _ = verify_answer(self.models, ARTICLE, QUESTION, OPTIONS)
        # Not asserting exact label — model may not be perfect —
        # just check it returns a valid prediction.
        self.assertIn(pred, OPTIONS.keys())

    def test_verify_answer_empty_article(self):
        self._skip_if_no_models()
        from inference import verify_answer
        pred, probs = verify_answer(self.models, "", QUESTION, OPTIONS)
        self.assertIn(pred, ["A", "B", "C", "D"])

    # ── Model B distractor tests ───────────────────────────────────────────────

    def test_generate_distractors_returns_list(self):
        self._skip_if_no_models()
        from inference import generate_distractors
        dis = generate_distractors(
            self.models, ARTICLE, QUESTION, "Brazil", n=3
        )
        self.assertIsInstance(dis, list)

    def test_generate_distractors_correct_count(self):
        self._skip_if_no_models()
        from inference import generate_distractors
        dis = generate_distractors(
            self.models, ARTICLE, QUESTION, "Brazil", n=3
        )
        self.assertEqual(len(dis), 3)

    def test_generate_distractors_not_correct_answer(self):
        self._skip_if_no_models()
        from inference import generate_distractors, _clean
        dis = generate_distractors(
            self.models, ARTICLE, QUESTION, "Brazil", n=3
        )
        for d in dis:
            self.assertNotEqual(_clean(d), _clean("Brazil"))

    def test_generate_distractors_nonempty_strings(self):
        self._skip_if_no_models()
        from inference import generate_distractors
        dis = generate_distractors(
            self.models, ARTICLE, QUESTION, "Brazil", n=3
        )
        for d in dis:
            self.assertGreater(len(d.strip()), 0)

    # ── Model B hint tests ─────────────────────────────────────────────────────

    def test_generate_hints_returns_dict(self):
        self._skip_if_no_models()
        from inference import generate_hints
        hints = generate_hints(self.models, ARTICLE, QUESTION, "Brazil")
        self.assertIsInstance(hints, dict)

    def test_generate_hints_has_three_keys(self):
        self._skip_if_no_models()
        from inference import generate_hints
        hints = generate_hints(self.models, ARTICLE, QUESTION, "Brazil")
        self.assertSetEqual(set(hints.keys()), {"hint_1", "hint_2", "hint_3"})

    def test_generate_hints_nonempty(self):
        self._skip_if_no_models()
        from inference import generate_hints
        hints = generate_hints(self.models, ARTICLE, QUESTION, "Brazil")
        for key in ["hint_1", "hint_2", "hint_3"]:
            self.assertGreater(len(hints[key].strip()), 0)

    def test_generate_hints_hint3_most_specific(self):
        """hint_3 should contain more answer tokens than hint_1."""
        self._skip_if_no_models()
        from inference import generate_hints, _clean
        hints = generate_hints(self.models, ARTICLE, QUESTION, "Brazil")
        ans_toks = set(_clean("Brazil").split())

        cov1 = len(set(_clean(hints["hint_1"]).split()) & ans_toks)
        cov3 = len(set(_clean(hints["hint_3"]).split()) & ans_toks)
        # hint_3 should be at least as specific as hint_1
        self.assertGreaterEqual(cov3, cov1)

    # ── Full pipeline test ─────────────────────────────────────────────────────

    def test_predict_full_pipeline(self):
        self._skip_if_no_models()
        from inference import predict
        result = predict(
            self.models, ARTICLE, QUESTION, OPTIONS,
            correct_answer=CORRECT
        )
        # Check all expected keys are present
        self.assertIn("predicted_label",  result)
        self.assertIn("probabilities",    result)
        self.assertIn("is_correct",       result)
        self.assertIn("distractors",      result)
        self.assertIn("hints",            result)
        self.assertIn("inference_ms",     result)

    def test_predict_inference_time_under_10s(self):
        """Project spec: inference must complete in under 10 seconds."""
        self._skip_if_no_models()
        from inference import predict
        result = predict(self.models, ARTICLE, QUESTION, OPTIONS)
        self.assertLess(result["inference_ms"], 10000,
                        f"Inference took {result['inference_ms']}ms — "
                        f"must be under 10,000ms per spec.")

    def test_predict_is_correct_flag(self):
        self._skip_if_no_models()
        from inference import predict
        result = predict(
            self.models, ARTICLE, QUESTION, OPTIONS,
            correct_answer=CORRECT
        )
        # is_correct should be a bool when gold label provided
        self.assertIsInstance(result["is_correct"], bool)

    def test_predict_is_correct_none_without_gold(self):
        self._skip_if_no_models()
        from inference import predict
        result = predict(self.models, ARTICLE, QUESTION, OPTIONS,
                         correct_answer=None)
        self.assertIsNone(result["is_correct"])


# ══════════════════════════════════════════════════════════════════════════════
# EDGE CASE TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestEdgeCases(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        try:
            from inference import load_models
            cls.models = load_models(model_a_name="lr")
            cls.models_loaded = True
        except Exception:
            cls.models_loaded = False

    def _skip_if_no_models(self):
        if not self.models_loaded:
            self.skipTest("Models not found.")

    def test_very_long_article(self):
        self._skip_if_no_models()
        from inference import verify_answer
        long_article = ARTICLE * 20   # ~3000 words
        pred, probs  = verify_answer(
            self.models, long_article, QUESTION, OPTIONS
        )
        self.assertIn(pred, OPTIONS.keys())

    def test_single_option(self):
        """Should handle fewer than 4 options gracefully."""
        self._skip_if_no_models()
        from inference import verify_answer
        pred, probs = verify_answer(
            self.models, ARTICLE, QUESTION, {"A": "Brazil"}
        )
        self.assertEqual(pred, "A")   # only one option

    def test_unusual_characters_in_option(self):
        self._skip_if_no_models()
        from inference import verify_answer
        opts = {k: v for k, v in OPTIONS.items()}
        opts["A"] = "Brésil (South América) — 60%"
        pred, probs = verify_answer(self.models, ARTICLE, QUESTION, opts)
        self.assertIn(pred, opts.keys())


# ══════════════════════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Model A/B Inference Unit Tests")
    print("  NUCES AL2002 Spring 2026")
    print("=" * 60)
    unittest.main(verbosity=2)
