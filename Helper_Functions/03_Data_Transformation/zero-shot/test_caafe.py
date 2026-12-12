"""Deterministic offline checks; no paid LLM calls."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from .caafe import CAAFEClassifier, caafe_transform, run_feature_code, make_openai_llm
else:
    from caafe import CAAFEClassifier, caafe_transform, run_feature_code, make_openai_llm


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
            prompts.append(json.loads(prompt))
            return next(responses)
        original = self.X.copy(deep=True)
        classifier = CAAFEClassifier(
            llm, base_classifier=DecisionTreeClassifier(max_depth=1, random_state=0),
            iterations=3, n_splits=2, timeout=20,
        ).fit(self.X, self.y, dataset_description="Predict whether two signs agree.")
        result = classifier.result_
        self.assertEqual([h["accepted"] for h in result.history], [False, True, False])
        self.assertIn("error", prompts[1]["feedback"][0])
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
            prompts.append(json.loads(prompt))
            return "malformed JSON"
        classifier = CAAFEClassifier(llm, iterations=1, n_splits=1, sample_rows=0).fit(
            frame, self.y, dataset_description="Sign and city")
        self.assertEqual(prompts[0]["training_samples"], [])
        self.assertIn("error", classifier.result_.history[0])
        self.assertEqual(classifier.predict(frame.iloc[:2]).shape, (2,))


if __name__ == "__main__":
    unittest.main()
