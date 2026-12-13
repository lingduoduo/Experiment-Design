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
    from .rules import Unreadable, check_single_feature, diagnose, parse_condition
else:
    from featllm import FeatLLMClassifier, _fit_weights, few_shot_feature_engineering, make_openai_llm
    from feature_code import check_code, run_rule_code
    from featllm import _balanced_examples, _feature_bags
    from rules import Unreadable, check_single_feature, diagnose, parse_condition
featllm_module = sys.modules[FeatLLMClassifier.__module__]


def analysis(prompt):
    return json.dumps({"feature_analysis": [
        {"feature": f["name"], "relationship": "Sign drives the regime."} for f in prompt["features"]]})


class SignLLM:
    """Analysis without examples, then distinct single-feature threshold rules."""
    def __init__(self, unreadable=False):
        self.prompts = []
        self.unreadable = unreadable

    def __call__(self, text):
        prompt = json.loads(text)
        self.prompts.append(prompt)
        if prompt["stage"] == "analyze_features":
            return analysis(prompt)
        if prompt["stage"] == "extract_rules":
            rules = []
            for item in prompt["classes"]:
                high = item["label"] == "high"
                for i in range(prompt["rules_per_class"]):
                    value = 2 * i if high else -2 * i
                    rules.append({"id": f"c{item['class_index']}_r{i}",
                                  "class_index": item["class_index"], "feature": "signal",
                                  "condition": (f"signal is {'' if high else 'not '}positive"
                                                if self.unreadable else
                                                f"signal {'>' if high else '<='} {value}"),
                                  "explanation": "The sign separates the two regimes."})
            return json.dumps({"rules": rules})
        def expression(condition):
            if "positive" in condition:
                return f"df['signal'] {'<=' if 'not' in condition else '>'} 0"
            return "df['signal'] " + condition.split(" ", 1)[1]
        return json.dumps({"code": "\n".join(
            f"out[{rule['id']!r}] = ({expression(rule['condition'])}).fillna(False).astype(int)"
            for rule in prompt["rules"])})


class FeatLLMTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"signal": [-4., -2., -1., 1., 2., 4.]}, index=[10, 20, 30, 40, 50, 60])
        self.y = pd.Series(["low"] * 3 + ["high"] * 3, index=self.X.index, name="label")

    def test_ensemble_training_replay_and_no_inference_llm(self):
        llm = SignLLM()
        original = self.X.copy(deep=True)
        model = FeatLLMClassifier(llm, n_estimators=2, rules_per_class=2,
                                 examples_per_class=2, timeout=20).fit(
            self.X, self.y, task_description="Predict high or low from sign")
        # One shared example-free analysis, then one rule call per member; the
        # grammar compiles every rule, so no translation call is needed.
        self.assertEqual([p["stage"] for p in llm.prompts],
                         ["analyze_features", "extract_rules", "extract_rules"])
        self.assertNotIn("labeled_examples", llm.prompts[0])
        for prompt in llm.prompts[1:]:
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
            counts[stage] = counts.get(stage, 0) + 1
            seen.append(prompt)
            if stage == "analyze_features":
                return analysis(prompt)
            if counts[stage] == 1:
                return '{}' if stage == "extract_rules" else json.dumps({"code": "out['wrong'] = 2"})
            return good(text)
        good.unreadable = True  # "signal is positive" needs the translation call
        model = FeatLLMClassifier(llm, n_estimators=1, rules_per_class=1, timeout=20).fit(
            self.X, self.y, task_description="Sign classification")
        self.assertEqual([(h["stage"], h["success"]) for h in model.history_],
                         [("analyze_features", True), ("extract_rules", False), ("extract_rules", True),
                          ("compile_rules", False), ("compile_rules", True)])
        self.assertIn("feedback", seen[2])
        self.assertIn("feedback", seen[4])
        self.assertEqual(model.predict(self.X).tolist(), self.y.tolist())

    def test_multiclass_categorical_missing_and_unseen(self):
        X = pd.DataFrame({"color": ["red", "green", "blue"] * 2})
        y = pd.Series(["red", "green", "blue"] * 2, name="label")
        def llm(text):
            prompt = json.loads(text)
            if prompt["stage"] == "analyze_features":
                return analysis(prompt)
            return json.dumps({"rules": [{"id": f"r{c['class_index']}",
                "class_index": c["class_index"], "condition": f"color is in [{c['label']}]",
                "explanation": "Class-specific category membership."} for c in prompt["classes"]]})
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
            if prompt["stage"] == "analyze_features":
                return analysis(prompt)
            first = prompt["features"][0]["name"]
            return json.dumps({"rules": [{"id": f"r{c['class_index']}",
                "class_index": c["class_index"], "condition": f"{first} > 0",
                "explanation": "Fixture for checking prompt boundaries."} for c in prompt["classes"]]})
        model = FeatLLMClassifier(llm, n_estimators=2, rules_per_class=1, prune_rules=False,
                                 max_features=2, examples_per_class=1, timeout=20).fit(
            X, self.y, task_description="Check feature bags")
        covered = [c for member in model.members_ for c in member.columns]
        self.assertEqual(sorted(covered), sorted(X.columns))  # disjoint and complete
        extracts = [p for p in prompts if p["stage"] == "extract_rules"]
        for member, prompt in zip(model.members_, extracts):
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
        for kwargs in ({"examples_per_class": 0}, {"n_estimators": 0}, {"rules_per_class": 0},
                       {"l2": -1}, {"sample_fraction": 0.}, {"compiler": "regex"},
                       {"max_features": 1.5}, {"prune_rules": "yes"}):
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
        prompt, extract = llm.prompts[0], llm.prompts[1]
        self.assertEqual(prompt["stage"], "analyze_features")
        self.assertIn("Step 1", prompt["instructions"])
        self.assertIn("No data examples", prompt["instructions"])
        self.assertNotIn("labeled_examples", prompt)
        self.assertIn("feature_analysis", prompt["response_format"])
        self.assertEqual({a["feature"] for a in extract["feature_analysis"]}, {"signal", "kind"})
        self.assertIn("ONE feature", extract["instructions"])
        features = {f["name"]: f for f in prompt["features"]}
        self.assertEqual(features["signal"]["type"], "numerical")
        self.assertEqual(features["signal"]["description"], "Sensor value")
        self.assertEqual(features["kind"]["type"], "categorical")
        self.assertEqual(sorted(features["kind"]["categories"]), ["a", "b"])
        self.assertEqual(set(model.members_[0].feature_analysis), {"signal", "kind"})

    def test_balanced_examples_and_auto_feature_blocks(self):
        rng = np.random.default_rng(0)
        labels = np.array([0] * 20 + [1] * 3 + [2] * 20)
        picked = _balanced_examples(labels, 3, 8, rng)
        self.assertEqual(len(set(picked)), len(picked))
        self.assertEqual(np.bincount(labels[picked], minlength=3).tolist(), [8, 3, 8])
        halves = _balanced_examples(labels, 3, None, rng, sample_fraction=0.5)
        self.assertEqual(np.bincount(labels[halves], minlength=3).tolist(), [10, 2, 10])
        fractional = _feature_bags([f"c{i}" for i in range(10)], 0.3, 4, rng)
        self.assertTrue(all(len(bag) == 3 for bag in fractional))
        self.assertGreater(len(set(fractional)), 1)  # independent random subsets
        columns = [f"c{i}" for i in range(25)]
        bags = _feature_bags(columns, "auto", 3, rng)
        self.assertEqual(sorted(c for bag in bags for c in bag), sorted(columns))
        self.assertTrue(all(len(bag) <= 10 for bag in bags))
        self.assertEqual(_feature_bags(columns[:5], "auto", 2, rng), [tuple(columns[:5])] * 2)

    def test_failed_member_is_dropped_with_warning(self):
        good, calls = SignLLM(), {"n": 0}
        def llm(text):
            if json.loads(text)["stage"] == "extract_rules":
                calls["n"] += 1
                if calls["n"] == 1:
                    return "{}"  # member 0 fails extraction
            return good(text)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = FeatLLMClassifier(llm, n_estimators=2, rules_per_class=1,
                                      max_retries=0, timeout=20).fit(
                self.X, self.y, task_description="Sign")
        self.assertEqual(len(model.members_), 1)
        self.assertTrue(any("dropped 1 of 2" in str(w.message) for w in caught))
        failure = next(h for h in model.history_ if h["stage"] == "member")
        self.assertIn("rule extraction failed", failure["error"])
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


    def test_rule_grammar_synonyms_and_single_feature_limit(self):
        meta = {"age": {"type": "numerical"}, "hours": {"type": "numerical"},
                "work": {"type": "categorical", "values": ["Private", "Self-emp", "Gov"]}}
        cases = {"age is greater than 50": (">", 50.), "Age at least 30": (">=", 30.),
                 "age is less than or equal to 40": ("<=", 40.), "`age` < 1,000": ("<", 1000.)}
        for text, (op, value) in cases.items():
            with self.subTest(text=text):
                spec = parse_condition(text, meta)
                self.assertEqual((spec["feature"], spec["op"], spec["value"]), ("age", op, value))
        self.assertEqual(parse_condition("hours is within range of [40, 30]", meta),
                         {"feature": "hours", "op": "between", "low": 30., "high": 40.})
        self.assertEqual(parse_condition("hours between 30 and 40", meta)["op"], "between")
        self.assertEqual(parse_condition("work is one of ['private', Gov]", meta)["values"],
                         ["Gov", "Private"])
        self.assertEqual(parse_condition("work is Gov", meta)["values"], ["Gov"])
        for text in ("age > 50 and hours > 40", "age > 50 or age < 20", "work > 3",
                     "work is in [Unknown]", "income > 3"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_condition(text, meta)
        with self.assertRaises(Unreadable):
            parse_condition("age is old", meta)
        check_single_feature("out['r'] = (df['age'] > 3).astype(int)", [{"id": "r", "feature": "age"}])
        for code in ("out['r'] = ((df['age'] > 3) & (df['hours'] > 1)).astype(int)",
                     "out['r'] = (df['hours'] > 3).astype(int)", "x = 1"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                check_single_feature(code, [{"id": "r", "feature": "age"}])

    def test_compound_rules_are_rejected_with_feedback(self):
        X = self.X.assign(other=[1., 2., 3., 4., 5., 6.])
        good, extracts = SignLLM(), []
        def llm(text):
            prompt = json.loads(text)
            if prompt["stage"] == "extract_rules":
                extracts.append(prompt)
                if len(extracts) == 1:
                    return json.dumps({"rules": [{"id": f"r{c['class_index']}", "class_index": c["class_index"],
                        "condition": "signal > 0 and other > 2", "explanation": "Two features."}
                        for c in prompt["classes"]]})
            return good(text)
        model = FeatLLMClassifier(llm, n_estimators=1, rules_per_class=1, timeout=20).fit(
            X, self.y, task_description="Sign")
        self.assertIn("single-feature", extracts[1]["feedback"]["error"])
        self.assertEqual({rule["feature"] for rule in model.members_[0].rules}, {"signal"})
        self.assertEqual(model.members_[0].rules[0]["parsed"]["op"], ">")  # class 0 is "high"

    def test_compiler_modes_and_cached_analysis(self):
        llm = SignLLM()
        model = FeatLLMClassifier(llm, n_estimators=3, rules_per_class=1, compiler="llm",
                                  timeout=20).fit(self.X, self.y, task_description="Sign")
        stages = [p["stage"] for p in llm.prompts]
        self.assertEqual(stages.count("analyze_features"), 1)  # same feature subset: cached
        self.assertEqual(stages.count("compile_rules"), 3)       # paper's translation call
        self.assertEqual(model.predict(self.X).tolist(), self.y.tolist())
        single = SignLLM()
        FeatLLMClassifier(single, n_estimators=1, rules_per_class=1, separate_analysis=False,
                          timeout=20).fit(self.X, self.y, task_description="Sign")
        self.assertEqual([p["stage"] for p in single.prompts], ["extract_rules"])
        self.assertIn("feature_analysis", single.prompts[0]["response_format"])

    def test_constant_duplicate_and_contradictory_rules(self):
        Z = np.array([[1, 1, 0, 1, 0], [1, 1, 1, 0, 0], [1, 0, 0, 1, 0], [1, 0, 1, 0, 0]], float)
        report = diagnose(Z, ["a", "b", "c", "d", "e"], np.array([0, 0, 0, 1, 1]))
        self.assertEqual(report["constant"], ["a", "e"])
        self.assertEqual(report["duplicate"], [])
        self.assertEqual(report["contradiction"], [])
        report = diagnose(Z[:, [1, 1, 1]], ["x", "y", "z"], np.array([0, 0, 1]))
        self.assertEqual(report["duplicate"], [["x", "y"]])
        self.assertEqual(report["contradiction"], [["x", "z"], ["y", "z"]])
        def llm(text):
            prompt = json.loads(text)
            if prompt["stage"] == "analyze_features":
                return analysis(prompt)
            high = [">= -100", "> 0", "> 0.5"]   # constant, informative, duplicate of "> 0"
            low = ["<= 0", "<= 100", "< 0.5"]
            return json.dumps({"rules": [
                {"id": f"c{c['class_index']}_{i}", "class_index": c["class_index"],
                 "condition": f"signal {(high if c['label'] == 'high' else low)[i]}",
                 "explanation": "Fixture."} for c in prompt["classes"] for i in range(3)]})
        pruned = FeatLLMClassifier(llm, n_estimators=1, rules_per_class=3, timeout=20).fit(
            self.X, self.y, task_description="Sign")
        member = pruned.members_[0]
        self.assertEqual(sorted(member.diagnostics["constant"]), ["c0_0", "c1_1"])
        self.assertEqual(member.diagnostics["duplicate"], [["c0_1", "c0_2"], ["c1_0", "c1_2"]])
        self.assertEqual(member.active_ids, ["c0_1", "c1_0"])
        self.assertTrue(np.all(member.weights[~member.active] == 0))
        self.assertEqual(pruned.transform(self.X).shape, (6, 2))
        kept = FeatLLMClassifier(llm, n_estimators=1, rules_per_class=3, prune_rules=False,
                                 timeout=20).fit(self.X, self.y, task_description="Sign")
        self.assertEqual(kept.transform(self.X).shape, (6, 6))
        self.assertEqual(pruned.predict(self.X).tolist(), self.y.tolist())

    def test_adapter_temperature(self):
        create = Mock(return_value=SimpleNamespace(output_text="{}"))
        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        make_openai_llm("m", client=client, temperature=0.7)("prompt")
        self.assertEqual(create.call_args.kwargs["temperature"], 0.7)
        make_openai_llm("m", client=client)("prompt")
        self.assertNotIn("temperature", create.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
