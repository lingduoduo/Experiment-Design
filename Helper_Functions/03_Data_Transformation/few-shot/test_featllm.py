"""Offline tests of the FeatLLM workflow; no external API access."""
import json
import sys
import unittest
import warnings
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

if __package__:
    from .featllm import FeatLLMClassifier, _fit_weights, few_shot_feature_engineering, make_openai_llm
    from .feature_code import check_code, run_rule_code
    from .featllm import _balanced_examples, _feature_bags
else:
    from featllm import FeatLLMClassifier, _fit_weights, few_shot_feature_engineering, make_openai_llm
    from feature_code import check_code, run_rule_code
    from featllm import _balanced_examples, _feature_bags
featllm_module = sys.modules[FeatLLMClassifier.__module__]


class SignLLM:
    def __init__(self):
        self.prompts = []

    def __call__(self, text):
        prompt = json.loads(text)
        self.prompts.append(prompt)
        if prompt["stage"] == "extract_rules":
            rules = []
            for item in prompt["classes"]:
                comparator = ">" if item["label"] == "high" else "<="
                for i in range(prompt["rules_per_class"]):
                    rules.append({"id": f"c{item['class_index']}_r{i}",
                                  "class_index": item["class_index"],
                                  "condition": f"signal {comparator} 0",
                                  "explanation": "The sign separates the two regimes."})
            analysis = [{"feature": f["name"], "relationship": "Sign drives the regime."}
                        for f in prompt["features"]]
            return json.dumps({"feature_analysis": analysis, "rules": rules})
        return json.dumps({"code": "\n".join(
            f"out[{rule['id']!r}] = (df['signal'] {rule['condition'].split(' ', 1)[1]}).fillna(False).astype(int)"
            for rule in prompt["rules"])})


class FeatLLMTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"signal": [-4., -2., -1., 1., 2., 4.]}, index=[10, 20, 30, 40, 50, 60])
        self.y = pd.Series(["low"] * 3 + ["high"] * 3, index=self.X.index, name="label")

    def test_ensemble_training_replay_and_no_inference_llm(self):
        llm = SignLLM()
        original = self.X.copy(deep=True)
        model = FeatLLMClassifier(llm, n_estimators=2, rules_per_class=2,
                                 max_examples=4, timeout=20).fit(
            self.X, self.y, task_description="Predict high or low from sign")
        self.assertEqual(len(llm.prompts), 4)
        for prompt in llm.prompts[::2]:
            self.assertEqual(len(prompt["labeled_examples"]), 4)
            self.assertEqual({e["class_index"] for e in prompt["labeled_examples"]}, {0, 1})
            self.assertNotIn("label", prompt["features"][0]["name"])
        for member in model.members_:
            self.assertTrue(np.all(member.weights >= 0))
            self.assertLess(member.loss, np.log(2))
        model.llm = lambda prompt: self.fail("prediction must not query the LLM")
        unseen = pd.DataFrame({"signal": [-10., 10., np.nan]}, index=[3, 8, 9])
        probabilities = model.predict_proba(unseen)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_allclose(probabilities[2], [0.5, 0.5])
        self.assertEqual(model.predict(unseen).tolist()[:2], ["low", "high"])
        transformed = model.transform(unseen)
        self.assertEqual(transformed.shape, (3, 8))
        self.assertEqual(transformed.index.tolist(), [3, 8, 9])
        self.assertEqual(transformed.columns.tolist(), model.get_feature_names_out().tolist())
        pd.testing.assert_frame_equal(self.X, original)

    def test_error_feedback_repairs_both_stages(self):
        good = SignLLM()
        counts = {"extract_rules": 0, "compile_rules": 0}
        seen = []
        def llm(text):
            prompt = json.loads(text)
            stage = prompt["stage"]
            counts[stage] += 1
            seen.append(prompt)
            if counts[stage] == 1:
                return '{}' if stage == "extract_rules" else json.dumps({"code": "out['wrong'] = 2"})
            return good(text)
        model = FeatLLMClassifier(llm, n_estimators=1, rules_per_class=1, timeout=20).fit(
            self.X, self.y, task_description="Sign classification")
        self.assertEqual([h["success"] for h in model.history_], [False, True, False, True])
        self.assertIn("feedback", seen[1])
        self.assertIn("feedback", seen[3])

    def test_multiclass_categorical_missing_and_unseen(self):
        X = pd.DataFrame({"color": ["red", "green", "blue"] * 2})
        y = pd.Series(["red", "green", "blue"] * 2, name="label")
        def llm(text):
            prompt = json.loads(text)
            if prompt["stage"] == "extract_rules":
                return json.dumps({"rules": [{"id": f"r{c['class_index']}",
                    "class_index": c["class_index"], "condition": c["label"],
                    "explanation": "Class-specific category membership."} for c in prompt["classes"]]})
            return json.dumps({"code": "\n".join(
                f"out[{r['id']!r}] = df['color'].isin([{r['condition']!r}]).astype(int)" for r in prompt["rules"])})
        train, test, model = few_shot_feature_engineering(
            X, y, pd.DataFrame({"color": ["unknown", None]}),
            task_description="Predict the color category", llm=llm, n_estimators=1,
            rules_per_class=1, timeout=20)
        self.assertEqual(train.shape, (6, 3))
        self.assertEqual(test.to_numpy().sum(), 0)
        np.testing.assert_allclose(model.predict_proba(pd.DataFrame({"color": [None]})), [[1/3] * 3])
        self.assertEqual(model.predict(X).tolist(), y.tolist())

    def test_optimizer_class_local_nonnegative_weights(self):
        Z = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
        weights, loss = _fit_weights(Z, np.array([0, 0, 1, 1]), np.array([0, 1]), 2, 0.001, 500)
        self.assertTrue(np.all(weights > 0))
        self.assertLess(loss, 0.1)

    def test_restrictions_binary_validation_and_timeout(self):
        for code in ('import os', 'df.to_csv("out")', 'x = df.__class__', 'open("file")',
                     'x = df.transform("to_csv")', 'x = pd.read_pickle("file")'):
            with self.subTest(code=code), self.assertRaises(ValueError):
                check_code(code)
        for code in ("out['r'] = 2", "out['r'] = np.nan", "out = pd.DataFrame()"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                run_rule_code(code, self.X, ["r"], timeout=20)
        with self.assertRaises(TimeoutError):
            run_rule_code("out['r'] = 1", self.X, ["r"], timeout=0.001)

    def test_feature_bagging_and_prompt_example_limits(self):
        prompts = []
        X = self.X.assign(other=1, third=2, fourth=3)
        def llm(text):
            prompt = json.loads(text)
            prompts.append(prompt)
            if prompt["stage"] == "extract_rules":
                return json.dumps({"rules": [{"id": f"r{c['class_index']}",
                    "class_index": c["class_index"], "condition": "constant rule",
                    "explanation": "Fixture for checking prompt boundaries."} for c in prompt["classes"]]})
            return json.dumps({"code": "\n".join(f"out[{r['id']!r}] = 0" for r in prompt["rules"])})
        model = FeatLLMClassifier(llm, n_estimators=2, rules_per_class=1,
                                 max_features=2, max_examples=2, timeout=20).fit(
            X, self.y, task_description="Check feature bags")
        covered = [c for member in model.members_ for c in member.columns]
        self.assertEqual(sorted(covered), sorted(X.columns))  # disjoint and complete
        for member, prompt in zip(model.members_, prompts[::2]):
            self.assertEqual(len(member.columns), 2)
            self.assertEqual(len(prompt["labeled_examples"]), 2)
            for example in prompt["labeled_examples"]:
                self.assertEqual(set(example["predictors"]), set(member.columns))
            self.assertEqual({e["class_index"] for e in prompt["labeled_examples"]}, {0, 1})

    def test_mocked_openai_adapter(self):
        create = Mock(return_value=SimpleNamespace(output_text='{"rules": []}'))
        adapter = make_openai_llm("test-model", client=SimpleNamespace(
            responses=SimpleNamespace(create=create)))
        self.assertEqual(json.loads(adapter("prompt")), {"rules": []})
        self.assertEqual(create.call_args.kwargs["model"], "test-model")

    def test_parameter_validation_and_unfitted_prediction(self):
        with self.assertRaises(NotFittedError):
            FeatLLMClassifier(SignLLM()).predict(self.X)
        for kwargs in ({"max_examples": 1}, {"n_estimators": 0}, {"rules_per_class": 0}, {"l2": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                FeatLLMClassifier(SignLLM(), **kwargs).fit(self.X, self.y, task_description="Sign")
        with self.assertRaises(ValueError):
            FeatLLMClassifier(SignLLM()).fit(self.X.assign(label=self.y), self.y, task_description="Sign")
        with self.assertRaisesRegex(ValueError, "rule extraction failed"):
            FeatLLMClassifier(lambda prompt: "{}", max_retries=0).fit(self.X, self.y, task_description="Sign")

    def test_two_step_prompt_metadata_and_analysis(self):
        llm = SignLLM()
        X = self.X.assign(kind=["a", "b", None, "a", "b", "a"])
        model = FeatLLMClassifier(llm, n_estimators=1, rules_per_class=1, timeout=20).fit(
            X, self.y, task_description="Sign", feature_descriptions={"signal": "Sensor value"})
        prompt = llm.prompts[0]
        self.assertIn("Step 1", prompt["instructions"])
        self.assertIn("feature_analysis", prompt["response_format"])
        features = {f["name"]: f for f in prompt["features"]}
        self.assertEqual(features["signal"]["type"], "numerical")
        self.assertEqual(features["signal"]["description"], "Sensor value")
        self.assertEqual(features["kind"]["type"], "categorical")
        self.assertEqual(sorted(features["kind"]["categories"]), ["a", "b"])
        self.assertEqual(set(model.members_[0].feature_analysis), {"signal", "kind"})

    def test_balanced_examples_and_auto_feature_blocks(self):
        rng = np.random.default_rng(0)
        labels = np.array([0] * 20 + [1] * 3 + [2] * 20)
        picked = _balanced_examples(labels, 3, 16, rng)
        self.assertEqual(len(picked), 16)
        self.assertEqual(len(set(picked)), 16)
        counts = np.bincount(labels[picked], minlength=3)
        self.assertEqual(counts[1], 3)  # small class fully used, rest balanced
        self.assertLessEqual(abs(counts[0] - counts[2]), 1)
        columns = [f"c{i}" for i in range(25)]
        bags = _feature_bags(columns, "auto", 3, rng)
        self.assertEqual(sorted(c for bag in bags for c in bag), sorted(columns))
        self.assertTrue(all(len(bag) <= 10 for bag in bags))
        self.assertEqual(_feature_bags(columns[:5], "auto", 2, rng), [tuple(columns[:5])] * 2)

    def test_failed_member_is_dropped_with_warning(self):
        good, calls = SignLLM(), {"n": 0}
        def llm(text):
            calls["n"] += 1
            return "{}" if calls["n"] == 1 else good(text)  # member 0 fails extraction
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = FeatLLMClassifier(llm, n_estimators=2, rules_per_class=1,
                                      max_retries=0, timeout=20).fit(
                self.X, self.y, task_description="Sign")
        self.assertEqual(len(model.members_), 1)
        self.assertTrue(any("dropped 1 of 2" in str(w.message) for w in caught))
        self.assertIn("rule extraction failed", model.history_[1]["error"])
        self.assertEqual(model.predict(self.X).tolist(), self.y.tolist())

    def test_parallel_members_match_sequential(self):
        # SignLLM always uses `signal`, so members whose block lacks it are
        # dropped; dropping must also be identical under threads.
        X = self.X.assign(other=1.0, third=2.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fits = [FeatLLMClassifier(SignLLM(), n_estimators=3, rules_per_class=1,
                                      max_features=1, n_jobs=n, timeout=20).fit(
                        X, self.y, task_description="Sign") for n in (1, 3)]
        self.assertEqual(len(fits[0].members_), 1)
        self.assertEqual([m.columns for m in fits[0].members_],
                         [m.columns for m in fits[1].members_])
        self.assertEqual([h["member"] for h in fits[0].history_],
                         [h["member"] for h in fits[1].history_])

    def test_prediction_uses_one_worker(self):
        model = FeatLLMClassifier(SignLLM(), n_estimators=3, rules_per_class=1, timeout=20).fit(
            self.X, self.y, task_description="Sign")
        calls = []
        original = featllm_module.run_rule_programs
        def counting(jobs, frame, timeout):
            calls.append(len(jobs))
            return original(jobs, frame, timeout)
        with patch.object(featllm_module, "run_rule_programs", counting):
            model.predict_proba(self.X)
        self.assertEqual(calls, [3])


if __name__ == "__main__":
    unittest.main()
