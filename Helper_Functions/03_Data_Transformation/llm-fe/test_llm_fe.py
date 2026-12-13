"""Offline checks of evolutionary search, fitted statistics, and inference."""
import json
import os
import tempfile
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
    from .verification import resolve_estimator, statistical_screen
else:
    import llm_fe as implementation
    from llm_fe import LLMFEClassifier, LLMFERegressor, make_openai_llm, llm_fe_transform
    from population import FeatureProgram, IslandMemory
    from program_runner import run_program, validate_program
    from verification import resolve_estimator, statistical_screen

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


DECLARED = {"interaction": ["a", "b"], "second_interaction": ["a", "b"], "squared": ["x"],
            "frequency": ["group"], "bad": ["missing"]}


def declare(name, inputs=None, ids=None, rationale="Supported by the cited asset."):
    inputs = DECLARED[name] if inputs is None else inputs
    return {"name": name, "input_columns": inputs,
            "knowledge_ids": [f"schema:{c}" for c in inputs] if ids is None else ids,
            "rationale": rationale}


def response(*programs, features=None):
    """Each program declares the DECLARED columns its code creates, citing schema assets."""
    entries = []
    for code in programs:
        declared = features if features is not None else [
            declare(name) for name in DECLARED if f"'{name}'" in code]
        entries.append({"code": code, "explanation": "Domain interaction.", "features": declared})
    return json.dumps({"programs": entries})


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
        shown = [float(example.split("x is ")[1].split(",")[0]) for example in prompts[0]["training_examples"]]
        self.assertTrue(all(example.startswith("If x is ") and ", Then target is " in example
                            for example in prompts[0]["training_examples"]))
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
        code = PRODUCT.replace("    return out", "    out['frequency'] = fe.frequency(df['group'], key='freq')\n    return out")
        # Three levels, two sharing a frequency: not a mere relabeling of the group.
        X = self.X.assign(group=np.array(["x", "y", "y", "z", "z"])[np.arange(len(self.X)) % 5])
        # The frequency has no target signal; disable L2 signal and L3 ablation here.
        model = LLMFEClassifier(lambda text: response(code), iterations=1, batch_size=1,
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), timeout=20,
            signal_quantile=None, ablation=False).fit(
                X, self.y, task_description="Sign agreement with a group frequency")
        self.assertIn("freq", model.result_.statistics)
        unseen = X.iloc[:2].copy()
        unseen['group'] = ["y", "unknown"]
        features = model.result_.transform(unseen)
        np.testing.assert_allclose(features.frequency, [.4, 0.])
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

    def test_knowledge_provenance_and_layered_verification(self):
        X = self.X.assign(noise=np.arange(len(self.X)) % 7)
        knowledge = [{"id": "rule:agree", "kind": "detection_rule", "source": "Analyst handbook s.2",
                      "content": "Matching signs of a and b indicate agreement.", "fields": ("a", "b")},
                     {"id": "opinion:noise", "kind": "expert_opinion", "source": "Interview",
                      "content": "The noise counter is meaningless.", "fields": ("noise",)}]
        code = """def modify_features(df):
    out = df.copy()
    out['interaction'] = df['a'] * df['b']
    out['copy_a'] = df['a'] * 2.0
    out['uncited'] = df['a'] - df['b']
    out['bogus'] = df['a'] + df['b']
    out['wrong_field'] = df['b'] * 3.0 + df['a']
    out['constant'] = df['a'] * 0
    out['noise_sq'] = df['noise'] ** 2
    return out
"""
        features = [declare("interaction", ids=["rule:agree"]),
                    declare("copy_a", inputs=["a"]),
                    declare("uncited", inputs=["a", "b"], ids=[]),
                    declare("bogus", inputs=["a", "b"], ids=["rule:unknown"]),
                    declare("wrong_field", inputs=["a", "b"], ids=["opinion:noise"]),
                    declare("constant", inputs=["a"]),
                    declare("noise_sq", inputs=["noise"], ids=["opinion:noise"])]
        prompts = []
        def llm(text):
            prompts.append(json.loads(text))
            return response(code, features=features)
        model = LLMFEClassifier(llm, knowledge=knowledge, iterations=1, batch_size=1,
            estimator=DecisionTreeClassifier(max_depth=2, random_state=0), timeout=20).fit(
                X, self.y, task_description="Predict whether signs agree")
        self.assertEqual(prompts[0]["knowledge"]["assets"][0]["id"], "rule:agree")
        self.assertTrue(any("L2" in line for line in prompts[0]["evaluation"]["verification"]))
        rejected = {c: (r["layer"], r["reasons"]) for c, r in model.best_program_.rejected.items()}
        self.assertEqual(rejected["copy_a"][0], "statistical")
        self.assertIn("redundant", rejected["copy_a"][1])
        self.assertEqual(rejected["uncited"], ("provenance", ["uncited"]))
        self.assertEqual(rejected["bogus"], ("provenance", ["unknown_knowledge_ids"]))
        self.assertEqual(rejected["wrong_field"], ("provenance", ["ungrounded_citation"]))
        self.assertIn("constant", rejected["constant"][1])
        self.assertIn("no_signal", rejected["noise_sq"][1])
        self.assertEqual(list(model.best_program_.features), ["interaction"])
        # The program computes every column; only verified ones are kept.
        self.assertIn("bogus", model.result_.program_columns)
        self.assertNotIn("bogus", model.get_feature_names_out())
        self.assertEqual(model.transform(X.iloc[:4]).columns.tolist(), model.get_feature_names_out().tolist())
        audit = model.provenance_
        [feature] = audit["features"]
        self.assertEqual(feature["name"], "interaction")
        self.assertEqual(feature["knowledge"][0]["source"], "Analyst handbook s.2")
        self.assertEqual(len(feature["knowledge"][0]["content_sha256"]), 64)
        self.assertGreater(feature["ablation"]["contribution"], 0)
        self.assertGreater(feature["statistics"]["signal"], feature["statistics"]["noise_threshold"])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "audit.json")
            model.export_provenance(path)
            with open(path) as handle:
                self.assertEqual(json.load(handle)["features"][0]["knowledge_ids"], ["rule:agree"])
        for invalid in ([{"id": "x", "kind": "rumor", "content": "c", "source": "s"}],
                        [{"id": "x", "kind": "domain_fact", "content": "c", "source": "s", "fields": ("zzz",)}],
                        [{"id": "schema:a", "kind": "domain_fact", "content": "c", "source": "s"}]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                LLMFEClassifier(llm, knowledge=invalid, iterations=1).fit(X, self.y, task_description="Sign")

    def test_undeclared_or_rewritten_columns_and_relaxed_provenance(self):
        rewrite = """def modify_features(df):
    out = df.copy()
    out['a'] = df['a'] * df['b']
    return out
"""
        model = LLMFEClassifier(lambda text: response(rewrite, features=[]), iterations=1, batch_size=1,
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), timeout=20).fit(
                self.X, self.y, task_description="Sign")
        self.assertIn("every generated feature failed verification", model.history_[0]["error"])
        self.assertIn("undeclared", model.history_[0]["error"])
        self.assertEqual(model.best_score_, model.baseline_score_)
        self.assertEqual(model.generation_scores_[0]["discarded"], 1)
        relaxed = LLMFEClassifier(lambda text: response(rewrite, features=[]), iterations=1, batch_size=1,
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), timeout=20,
            require_provenance=False).fit(self.X, self.y, task_description="Sign")
        self.assertEqual(relaxed.best_score_, 1.0)
        self.assertIsNone(relaxed.provenance_["features"][0]["input_columns"])
        unused = [declare("interaction", inputs=["a", "b"])]
        unused[0]["input_columns"] = ["a"]
        code = PRODUCT.replace("df['a'] * df['b']", "df['b'] * df['b']")
        model = LLMFEClassifier(lambda text: response(code, features=unused), iterations=1, batch_size=1,
            estimator=DecisionTreeClassifier(max_depth=1, random_state=0), timeout=20).fit(
                self.X, self.y, task_description="Sign")
        self.assertIn("inputs_not_in_code", model.history_[0]["error"])

    def test_final_ablation_removes_features_without_model_effect(self):
        X = self.X.assign(counter=np.arange(len(self.X)) % 7)
        code = PRODUCT.replace("    return out", "    out['counter_sq'] = df['counter'] ** 2\n    return out")
        features = [declare("interaction"), declare("counter_sq", inputs=["counter"])]
        model = LLMFEClassifier(lambda text: response(code, features=features), iterations=1,
            batch_size=1, estimator=DecisionTreeClassifier(max_depth=1, random_state=0),
            timeout=20, signal_quantile=None).fit(X, self.y, task_description="Sign")
        self.assertIn("counter_sq", model.best_program_.features)  # Passed L1/L2.
        self.assertEqual(model.provenance_["rejected"]["counter_sq"]["layer"], "model_effect")
        self.assertNotIn("counter_sq", model.get_feature_names_out())
        self.assertIn("interaction", model.get_feature_names_out())
        self.assertEqual(model.best_score_, 1.0)
        kept = LLMFEClassifier(lambda text: response(code, features=features), iterations=1,
            batch_size=1, estimator=DecisionTreeClassifier(max_depth=1, random_state=0),
            timeout=20, signal_quantile=None, ablation=False).fit(X, self.y, task_description="Sign")
        self.assertIn("counter_sq", kept.get_feature_names_out())

    def test_top_k_parents_generation_scores_and_parallel_batches(self):
        prompts = []
        replies = iter([response(INVALID, PRODUCT, SECOND_PRODUCT), response(PRODUCT, PRODUCT, PRODUCT)])
        def llm(text):
            prompts.append(json.loads(text))
            return next(replies)
        kwargs = dict(iterations=2, batch_size=3, n_islands=1, parent_selection="top_k",
                      parents_per_prompt=2, estimator=DecisionTreeClassifier(max_depth=1, random_state=0),
                      timeout=20)
        model = LLMFEClassifier(llm, n_jobs=3, **kwargs).fit(self.X, self.y, task_description="Sign")
        self.assertEqual([p["score"] for p in prompts[1]["parents"]], [1.0, 1.0])
        self.assertEqual(len(model.generation_scores_), 2)
        first = model.generation_scores_[0]
        self.assertEqual((first["valid"], first["discarded"], first["batch_best"], first["global_best"]),
                         (2, 1, 1.0, 1.0))
        self.assertEqual(model.provenance_["program"]["lineage"][0]["generation"], -1)
        replies = iter([response(INVALID, PRODUCT, SECOND_PRODUCT), response(PRODUCT, PRODUCT, PRODUCT)])
        serial = LLMFEClassifier(llm, n_jobs=1, **kwargs).fit(self.X, self.y, task_description="Sign")
        self.assertEqual([h.get("score") for h in serial.history_], [h.get("score") for h in model.history_])
        self.assertEqual(serial.result_.code, model.result_.code)

    def test_downstream_estimators_and_string_labels(self):
        # Balanced XOR gives XGBoost zero first-split gain; use a learnable target here.
        labels = pd.Series(np.where(self.X.a > 0, "agree", "disagree"), name="class")
        model = LLMFEClassifier(lambda text: response(PRODUCT), iterations=1, batch_size=1,
                                timeout=20).fit(self.X, labels, task_description="Sign")
        self.assertIn("XGBClassifier", model.provenance_["estimator"])
        self.assertEqual(model.predict(self.X.iloc[:4]).tolist(), labels.iloc[:4].tolist())
        self.assertEqual(model.classes_.tolist(), ["agree", "disagree"])
        mlp = resolve_estimator("mlp", True, 0)
        self.assertEqual(type(mlp[-1]).__name__, "MLPClassifier")
        self.assertEqual(type(resolve_estimator(None, False, 0)).__name__, "XGBRegressor")
        with self.assertRaises(ValueError):
            resolve_estimator("svm", True, 0)
        try:
            import tabpfn  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError):
                resolve_estimator("tabpfn", True, 0)
        with self.assertRaises(ValueError):
            LLMFEClassifier(lambda text: "", parent_selection="best").fit(self.X, self.y, task_description="Sign")

    def test_statistical_screen_units(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"x": rng.normal(size=400)})
        target = (frame.x > 0).astype(int).to_numpy()
        frame["signal"] = frame.x.round(1)
        frame["noise"] = rng.normal(size=400)
        frame["sparse"] = np.where(np.arange(400) < 300, np.nan, frame.x)
        frame["category"] = np.where(frame.x > 0, "up", "down")
        options = dict(classification=True, max_missing=0.5, max_correlation=0.98, signal_quantile=0.95,
                       permutations=20, min_signal=1e-3, max_rows=300, seed=0)
        reports = statistical_screen(frame, target, ["signal", "noise", "sparse", "category"], [], **options)
        self.assertTrue(reports["signal"]["passed"])
        self.assertEqual(reports["noise"]["reasons"], ["no_signal"])
        self.assertIn("missing_rate", reports["sparse"]["reasons"])
        # Categorical features use discrete mutual information on their codes.
        self.assertTrue(reports["category"]["passed"])
        self.assertLess(reports["category"]["redundancy"], 0.98)
        redundant = statistical_screen(frame, target, ["signal"], ["x"], **options)
        self.assertEqual(redundant["signal"]["reasons"], ["redundant"])
        self.assertEqual(redundant["signal"]["redundant_with"], "x")


if __name__ == "__main__":
    unittest.main()
