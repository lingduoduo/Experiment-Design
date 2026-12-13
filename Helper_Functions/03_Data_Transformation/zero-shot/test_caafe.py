"""Deterministic offline checks; no paid LLM calls."""
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from .caafe import (CAAFEClassifier, caafe_transform, run_feature_code, make_openai_llm,
                        _parse_response, evaluate_caafe)
else:
    from caafe import (CAAFEClassifier, caafe_transform, run_feature_code, make_openai_llm,
                       _parse_response, evaluate_caafe)
caafe_module = sys.modules[CAAFEClassifier.__module__]


def proposal(code, name="interaction"):
    return json.dumps({"code": code, "features": [
        {"name": name, "explanation": "Sign agreement is the relevant domain interaction."}]})


class CAAFETests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"a": [-1, -1, 1, 1] * 20, "b": [-1, 1, -1, 1] * 20})
        self.y = (self.X.a * self.X.b > 0).astype(int).rename("target")

    def test_selection_repair_and_prediction(self):
        responses = iter([
            proposal('df["bad"] = df["missing"]'),
            proposal('# Domain feature: sign interaction\ndf["interaction"] = df["a"] * df["b"]'),
            proposal('df["duplicate"] = df["interaction"]', "duplicate"),
        ])
        prompts = []
        def llm(prompt):
            prompts.append(prompt)
            return next(responses)
        original = self.X.copy(deep=True)
        classifier = CAAFEClassifier(
            llm, base_classifier=DecisionTreeClassifier(max_depth=1, random_state=0),
            iterations=3, n_splits=2, timeout=20,
        ).fit(self.X, self.y, dataset_description="Predict whether two signs agree.")
        result = classifier.result_
        self.assertEqual([h["accepted"] for h in result.history], [False, True, False])
        self.assertIn("Iteration 1: REJECTED", prompts[1])
        self.assertIn("unknown columns ['missing']", prompts[1])  # caught before execution
        self.assertIn('df["interaction"]', prompts[2])  # accepted code is carried forward
        self.assertEqual(result.best_score, 1.0)
        self.assertGreater(result.best_score, result.baseline_score)
        self.assertEqual(len(result.history[1]["fold_scores"]), 2)
        self.assertIn("roc_auc", classifier.best_metrics_)
        self.assertEqual(len(result.features), 1)
        pd.testing.assert_frame_equal(original, self.X)
        unseen = self.X.iloc[:4].set_axis([101, 102, 103, 104])
        self.assertEqual(classifier.transform(unseen).index.tolist(), [101, 102, 103, 104])
        self.assertEqual(classifier.predict(unseen).tolist(), self.y.iloc[:4].tolist())
        self.assertEqual(classifier.predict_proba(unseen).shape, (4, 2))
        self.assertIn('df["interaction"]', classifier.code)

    def test_python_dates_strings_bins_and_drops(self):
        frame = pd.DataFrame({"date": ["2026-12-12", "2026-12-14"],
                              "city": [" New York ", "Boston"], "age": [25, 70]}, index=[5, 9])
        code = '''df["weekday"] = pd.to_datetime(df["date"]).dt.dayofweek
 df["city_clean"] = df["city"].str.strip().str.lower()
 df["age_group"] = pd.cut(df["age"], bins=[0, 30, 100], labels=["young", "older"])
 df.drop(columns=["date"], inplace=True)'''.replace('\n ', '\n')
        transformed = run_feature_code(code, frame, timeout=20)
        self.assertEqual(transformed.weekday.tolist(), [5, 0])
        self.assertEqual(transformed.city_clean.tolist(), ["new york", "boston"])
        self.assertEqual(transformed.age_group.tolist(), ["young", "older"])
        self.assertNotIn("date", transformed)
        self.assertIn("date", frame)

    def test_block_unsafe_code_and_row_changes(self):
        for code in ('import os', 'df.to_csv("out.csv")', 'df = df.__class__',
                     'open("secret")', 'np.load("secret")'):
            with self.subTest(code=code), self.assertRaises(ValueError):
                run_feature_code(code, self.X)
        with self.assertRaises(ValueError):
            run_feature_code('df = df.iloc[:1]', self.X, timeout=20)

    def test_multiclass_metrics(self):
        frame = pd.DataFrame({"value": list(range(3)) * 30})
        target = pd.Series(list(range(3)) * 30, name="class")
        classifier = CAAFEClassifier(
            lambda prompt: "{}", iterations=1, n_splits=2,
            base_classifier=DecisionTreeClassifier(random_state=0),
        ).fit(frame, target, dataset_description="Predict one of three classes")
        self.assertEqual(classifier.best_metrics_["roc_auc"], 1.0)
        self.assertEqual(classifier.predict_proba(frame.iloc[:2]).shape, (2, 3))

    def test_openai_adapter_with_fake_client(self):
        create = Mock(return_value=SimpleNamespace(output_text=proposal('df["x"] = df["a"]')))
        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        adapter = make_openai_llm("test-model", client=client)
        self.assertIn("code", json.loads(adapter("test prompt")))
        self.assertEqual(create.call_args.kwargs["input"], "test prompt")
        self.assertEqual(create.call_args.kwargs["model"], "test-model")

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            run_feature_code('for i in range(1000000000):\n    x = i * i', self.X, timeout=0.05)

    def test_wrapper_and_named_target_leakage(self):
        train, valid, result = caafe_transform(
            self.X, self.y, self.X.copy(), self.y.copy(),
            dataset_description="Predict sign agreement", iterations=1, timeout=20,
            estimator=DecisionTreeClassifier(max_depth=1), scoring="accuracy",
            llm=lambda prompt: proposal('df["interaction"] = df["a"] * df["b"]'),
        )
        self.assertEqual(result.best_score, 1.0)
        pd.testing.assert_frame_equal(train, valid)
        with self.assertRaises(ValueError):
            CAAFEClassifier(lambda p: "{}").fit(
                self.X.assign(target=self.y), self.y, dataset_description="Sign")

    def test_categorical_model_and_metadata_only_prompt(self):
        frame = self.X.assign(city=["A", "B"] * 40)
        prompts = []
        def llm(prompt):
            prompts.append(prompt)
            return "malformed JSON"
        classifier = CAAFEClassifier(llm, iterations=1, n_splits=1, sample_rows=0).fit(
            frame, self.y, dataset_description="Sign and city")
        self.assertNotIn("Samples", prompts[0])
        self.assertIn("city (object): NaN-freq [0%]", prompts[0])
        self.assertIn("error", classifier.result_.history[0])
        self.assertEqual(classifier.predict(frame.iloc[:2]).shape, (2,))

    def test_transform_string_dispatch_is_restricted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "leak.csv")
            for code in (f'df["a"].transform("to_csv", 0, "{path}")',
                         f'df.groupby("a").transform("to_pickle", path="{path}")',
                         'df["x"] = df["a"].transform(str.upper)'):
                with self.subTest(code=code), self.assertRaises(ValueError):
                    run_feature_code(code, self.X, timeout=20)
            self.assertFalse(os.path.exists(path))
        out = run_feature_code('df["b_mean_by_a"] = df.groupby("a")["b"].transform("mean")',
                               self.X, timeout=20)
        self.assertIn("b_mean_by_a", out)

    def test_paper_style_code_block_response(self):
        response = """Here is the next block:
```python
# Sign agreement
# Usefulness: the target is whether a and b share a sign.
# Input samples: 'a': [-1, 1, 1], 'b': [-1, 1, -1]
df['interaction'] = df['a'] * df['b']
# b is redundant once the interaction exists
df.drop(columns=['b'], inplace=True)
```end"""
        code, features = _parse_response(response)
        self.assertTrue(code.startswith("# Sign agreement"))
        self.assertEqual([f["name"] for f in features], ["interaction", "b"])
        self.assertIn("Usefulness", features[0]["explanation"])
        with self.assertRaises(ValueError):
            _parse_response("```python\ndf['x'] = df['a']\n```")  # unexplained

    def test_prompt_describes_columns_target_and_metrics(self):
        prompts = []
        def llm(prompt):
            prompts.append(prompt)
            return "{}"
        CAAFEClassifier(llm, iterations=1, n_splits=2, sample_rows=3,
                        base_classifier=DecisionTreeClassifier(random_state=0)).fit(
            self.X.assign(note=[None, "x"] * 40), self.y,
            dataset_description="Predict whether two signs agree.")
        prompt = prompts[0]
        self.assertIn('Predict whether two signs agree.', prompt)
        self.assertIn('predicting "target"', prompt)
        self.assertIn("a (int64): NaN-freq [0%], Samples", prompt)
        self.assertRegex(prompt, r"note \(object\): NaN-freq \[\d+%\]")
        self.assertIn("Current validation score: accuracy=", prompt)
        self.assertIn('"features"', prompt)

    def test_one_worker_per_candidate(self):
        calls = []
        original = caafe_module._run_batch
        def counting(code, frame, row_sets, timeout):
            calls.append(len(frame) if row_sets is None else len(row_sets))
            return original(code, frame, row_sets, timeout)
        with patch.object(caafe_module, "_run_batch", counting):
            classifier = CAAFEClassifier(
                lambda p: proposal('# Sign agreement\ndf["interaction"] = df["a"] * df["b"]'),
                iterations=1, n_splits=3, timeout=20,
                base_classifier=DecisionTreeClassifier(max_depth=1, random_state=0),
            ).fit(self.X, self.y, dataset_description="Sign agreement")
        self.assertTrue(classifier.result_.history[0]["accepted"])
        # Selection: 3 cached train + 3 valid frames + the full training frame in
        # a single spawn, then one run for the final fit.
        self.assertEqual(calls, [7, 1])


    def tree(self):
        return DecisionTreeClassifier(max_depth=1, random_state=0)

    def test_optional_description_and_structured_comments(self):
        prompts = []
        paper = """```python
# Sign agreement of a and b
# Usefulness: equal signs define the class.
# Used columns: ['a', 'b']
# Input samples: 'a': [-1, 1, 1], 'b': [1, 1, -1]
df['agree'] = df['a'] * df['b']
```end"""
        def llm(prompt):
            prompts.append(prompt)
            return paper
        classifier = CAAFEClassifier(llm, base_classifier=self.tree(), iterations=1,
                                     n_splits=2, timeout=20).fit(self.X, self.y)
        self.assertIn("No description was provided", prompts[0])
        self.assertIn("# Used columns:", prompts[0])
        self.assertIn("Think step by step", prompts[0])
        feature = classifier.result_.features[0]
        self.assertEqual(feature["usefulness"], "equal signs define the class.")
        self.assertEqual(feature["used_columns"], ["a", "b"])
        self.assertEqual(feature["description"], "Sign agreement of a and b")
        self.assertIn("'a': [-1, 1, 1]", feature["input_samples"])
        self.assertEqual(classifier.result_.history[0]["used_columns"], ["a", "b"])

    def test_accepted_output_is_next_input_and_deltas_are_recorded(self):
        blocks = iter([
            proposal('# Sign agreement\nscale = 2\ndf["interaction"] = df["a"] * df["b"] * scale'),
            proposal('# Reuses the accepted column\ndf["agree"] = df["interaction"] > 0', "agree"),
            proposal('# Uses a variable from an earlier block\ndf["again"] = df["a"] * scale', "again"),
        ])
        seen = []
        original = caafe_module._run_frames
        def spy(code, frames, timeout):
            seen.append([list(frame.columns) for frame in frames])
            return original(code, frames, timeout)
        with patch.object(caafe_module, "_run_frames", spy):
            classifier = CAAFEClassifier(lambda p: next(blocks), base_classifier=self.tree(),
                                         iterations=3, n_splits=2, timeout=20).fit(
                self.X, self.y, dataset_description="signs")
        history = classifier.result_.history
        # Block 2 runs on the cached output of block 1, not on raw columns.
        self.assertTrue(all("interaction" in columns for columns in seen[1]))
        self.assertTrue(history[0]["accepted"])
        self.assertEqual(set(history[0]["deltas"]), {"accuracy", "roc_auc"})
        self.assertAlmostEqual(history[0]["improvement"], sum(history[0]["deltas"].values()) / 2)
        self.assertGreater(history[0]["improvement"], 0)
        self.assertFalse(history[1]["accepted"])  # no further gain: rolled back
        self.assertIn("NameError", history[2]["error"])  # earlier variables are not carried over
        self.assertNotIn("agree", classifier.result_.output_columns)
        self.assertEqual(classifier.result_.estimator, "DecisionTreeClassifier")

    def test_tabpfn_option_and_final_evaluation_protocol(self):
        import importlib.util
        if importlib.util.find_spec("tabpfn") is None:
            with self.assertRaises(ImportError):
                CAAFEClassifier(lambda p: "", base_classifier="tabpfn").fit(
                    self.X, self.y, dataset_description="x")
        with self.assertRaises(ValueError):
            CAAFEClassifier(lambda p: "", base_classifier="xgboost").fit(
                self.X, self.y, dataset_description="x")
        table = evaluate_caafe(
            self.X, self.y, lambda p: proposal('# Sign agreement\ndf["interaction"] = df["a"] * df["b"]'),
            seeds=(0, 1), base_classifier=self.tree(), iterations=1, n_splits=2, timeout=20)
        self.assertEqual(table.seed.tolist(), [0, 1, "mean"])
        mean = table.iloc[-1]
        self.assertEqual(mean.caafe_accuracy, 1.0)
        self.assertGreater(mean.delta_accuracy, 0)
        self.assertEqual(mean.accepted_blocks, 1)


if __name__ == "__main__":
    unittest.main()
