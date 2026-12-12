"""Offline checks of evolutionary search, fitted statistics, and inference."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from . import llm_fe as implementation
    from .llm_fe import LLMFEClassifier, LLMFERegressor, make_openai_llm, llm_fe_transform
    from .population import FeatureProgram, IslandMemory
    from .program_runner import run_program, validate_program
else:
    import llm_fe as implementation
    from llm_fe import LLMFEClassifier, LLMFERegressor, make_openai_llm, llm_fe_transform
    from population import FeatureProgram, IslandMemory
    from program_runner import run_program, validate_program

PRODUCT = '''def modify_features(df):
    """The product expresses sign agreement."""
    out = df.copy()
    out['interaction'] = df['a'] * df['b']
    return out
'''
SECOND_PRODUCT = PRODUCT.replace("'interaction'", "'second_interaction'")
INVALID = '''def modify_features(df):
    out = df.copy()
    out['bad'] = df['missing']
    return out
'''
SQUARE = '''def modify_features(df):
    out = df.copy()
    out['squared'] = df['x'] ** 2
    return out
'''


def response(*programs):
    return json.dumps({"programs": [{"code": code, "explanation": "Domain interaction."} for code in programs]})


class LLMFETests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"a": [-1, -1, 1, 1] * 20, "b": [-1, 1, -1, 1] * 20})
        self.y = pd.Series((self.X.a * self.X.b > 0).astype(int), name="class")

    def test_evolution_clusters_crossover_cache_and_inference(self):
        prompts = []
        replies = iter([response(INVALID, PRODUCT, SECOND_PRODUCT),
                        response(PRODUCT, SECOND_PRODUCT, PRODUCT)])
        def llm(text):
            prompts.append(json.loads(text))
            return next(replies)
        original = self.X.copy(deep=True)
        with patch.object(implementation, "run_program", wraps=run_program) as execute:
            model = LLMFEClassifier(llm, iterations=2, batch_size=3, n_islands=1, n_splits=2,
                estimator=DecisionTreeClassifier(max_depth=1, random_state=0), timeout=20).fit(
                    self.X, self.y, task_description="Predict whether signs agree")
            # One worker per novel candidate: no workers for repeats or identity.
            self.assertEqual(execute.call_count, 3)
        self.assertEqual(model.best_score_, 1.0)
        self.assertEqual(len(model.best_program_.fold_scores), 2)
        self.assertGreater(model.best_score_, model.baseline_score_)
        self.assertIn("error", model.history_[0])
        self.assertEqual(len(model.islands_[0].clusters()[1.0]), 2)
        self.assertEqual(prompts[1]["operation"], "crossover_and_mutation")
        self.assertGreater(len(prompts[1]["parents"]), 1)
        self.assertTrue(all(h["cached"] for h in model.history_[3:]))
        self.assertTrue(any("error" in h for h in prompts[1]["recent_feedback"]))
        model.llm = lambda text: self.fail("inference must not call the LLM")
        unseen = self.X.iloc[:4].set_axis([101, 102, 103, 104])
        self.assertEqual(model.predict(unseen).tolist(), self.y.iloc[:4].tolist())
        np.testing.assert_allclose(model.predict_proba(unseen).sum(axis=1), 1)
        transformed = model.transform(unseen)
        self.assertEqual(transformed.index.tolist(), unseen.index.tolist())
        self.assertEqual(transformed.columns.tolist(), model.get_feature_names_out().tolist())
        pd.testing.assert_frame_equal(self.X, original)
        self.assertEqual(clone(model).iterations, 2)

    def test_regression_and_explicit_validation(self):
        X = pd.DataFrame({"x": np.linspace(-3, 3, 60)})
        y = pd.Series(X.x ** 2, name="target")
        prompts = []
        def llm(text):
            prompts.append(json.loads(text))
            return response(SQUARE)
        model = LLMFERegressor(llm, iterations=1, batch_size=1, estimator=LinearRegression(), timeout=20).fit(
            X.iloc[:40], y.iloc[:40], task_description="Quadratic response",
            X_valid=X.iloc[40:], y_valid=y.iloc[40:])
        self.assertGreater(model.best_score_, model.baseline_score_)
        np.testing.assert_allclose(model.predict(X.iloc[40:]), y.iloc[40:], atol=1e-9)
        self.assertEqual(model.scoring_, "neg_root_mean_squared_error")
        shown = [example["predictors"]["x"] for example in prompts[0]["training_examples"]]
        self.assertLessEqual(max(shown), X.iloc[39].x + 1e-8)

    def test_fitted_group_and_frequency_statistics(self):
        code = '''def modify_features(df):
    out = df.copy()
    out['frequency'] = fe.frequency(df['group'], key='frequency')
    out['group_mean'] = fe.group_stat(df['group'], df['value'], key='mean')
    return out
'''
        train = pd.DataFrame({"group": ["a", "a", "b"], "value": [1., 3., 10.]})
        valid = pd.DataFrame({"group": ["a", "b", "new"], "value": [100., 100., 100.]}, index=[9, 8, 7])
        output, transformed, state = run_program(code, [(train, valid)], timeout=20)[0]
        np.testing.assert_allclose(transformed.group_mean[:2], [2, 10])
        self.assertTrue(np.isnan(transformed.group_mean.iloc[2]))
        np.testing.assert_allclose(transformed.frequency, [2/3, 1/3, 0])
        # Changing inference batch membership must not change fitted statistics.
        alone = run_program(code, [(valid.iloc[:1], None)], timeout=20, fitted_statistics=state)[0][0]
        self.assertEqual(alone.group_mean.iloc[0], transformed.group_mean.iloc[0])
        self.assertEqual(alone.frequency.iloc[0], transformed.frequency.iloc[0])
        self.assertEqual(output.index.tolist(), train.index.tolist())

    def test_best_artifact_preserves_full_training_statistics(self):
        X = self.X.assign(group="known")
        code = PRODUCT.replace("    return out", "    out['frequency'] = fe.frequency(df['group'], key='freq')\n    return out")
        model = LLMFEClassifier(lambda text: response(code), iterations=1, batch_size=1,
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), timeout=20).fit(
                X, self.y, task_description="Sign agreement with a group frequency")
        self.assertIn("freq", model.result_.statistics)
        unseen = X.iloc[:2].copy()
        unseen['group'] = ["known", "unknown"]
        features = model.result_.transform(unseen)
        np.testing.assert_allclose(features.frequency, [1., 0.])
        with self.assertRaises(ValueError):
            model.transform(unseen.drop(columns='group'))

    def test_invalid_programs_timeout_and_row_changes(self):
        for code in ('import os', 'def modify_features(df):\n    return df.__class__',
                     'def modify_features(df):\n    df.to_csv("output")\n    return df',
                     'def modify_features(df):\n    return df.transform("to_csv")'):
            with self.subTest(code=code), self.assertRaises(ValueError):
                validate_program(code)
        with self.assertRaises(ValueError):
            run_program('def modify_features(df):\n    return df.iloc[:1]', [(self.X, None)], timeout=20)
        with self.assertRaises(TimeoutError):
            run_program(PRODUCT, [(self.X, None)], timeout=0.001)

    def test_fallback_to_identity_and_bounded_errors(self):
        model = LLMFEClassifier(lambda text: "malformed", iterations=2, batch_size=1,
                                sample_rows=0).fit(self.X, self.y, task_description="Sign")
        self.assertEqual(len(model.history_), 2)
        self.assertEqual(model.best_score_, model.baseline_score_)
        pd.testing.assert_frame_equal(model.transform(self.X), self.X)
        self.assertEqual(model.result_.statistics, {})

    def test_population_temperature_and_capacity(self):
        def program(score, fingerprint):
            return FeatureProgram("code", "reason", score, (score,), ("x",), fingerprint)
        island = IslandMemory(capacity=3)
        for score, fingerprint in [(0., "a"), (1., "b"), (1., "c")]:
            island.add(program(score, fingerprint))
        self.assertEqual(len(island.clusters()[1.]), 2)
        rng = np.random.default_rng(0)
        picks = [island.sample(1, rng, temperature=0.001)[0].score for _ in range(20)]
        self.assertTrue(all(score == 1 for score in picks))
        self.assertEqual(len(island.sample(10, rng)), 3)
        island.add(program(2., "d"))
        self.assertEqual(len(island.programs), 3)
        self.assertEqual(island.best_score, 2.)
        self.assertFalse(island.add(program(2., "d")))

    def test_adapters_validation_and_convenience_function(self):
        create = Mock(return_value=SimpleNamespace(output_text=response(PRODUCT)))
        llm = make_openai_llm("test-model", client=SimpleNamespace(responses=SimpleNamespace(create=create)))
        self.assertIn("programs", json.loads(llm("prompt")))
        self.assertEqual(create.call_args.kwargs["temperature"], 0.8)
        with self.assertRaises(NotFittedError):
            LLMFEClassifier(llm).predict(self.X)
        for kwargs in ({"n_islands": 0}, {"temperature": 0}, {"batch_size": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LLMFEClassifier(llm, **kwargs).fit(self.X, self.y, task_description="Sign")
        with self.assertRaises(ValueError):
            LLMFEClassifier(llm).fit(self.X.assign(**{"class": self.y}), self.y, task_description="Sign")
        train, test, model = llm_fe_transform(self.X, self.y, self.X.iloc[:2],
            llm=lambda text: "malformed", task_description="Sign", iterations=1, batch_size=1)
        pd.testing.assert_frame_equal(train, self.X)
        pd.testing.assert_frame_equal(test, self.X.iloc[:2])
        self.assertEqual(model.result_.input_columns, tuple(self.X.columns))


if __name__ == "__main__":
    unittest.main()
