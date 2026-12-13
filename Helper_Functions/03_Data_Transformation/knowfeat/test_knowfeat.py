"""Scripted-agent verification; no live LLM or network calls."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from .knowfeat import KnowFeatClassifier, knowfeat_transform
    from .knowledge import KnowledgeAsset, dimension_budgets, knowledge_assets
    from .program_runner import run_program, validate_program
    from .verification import quality, calibrate_thresholds, statistical_check
else:
    from knowfeat import KnowFeatClassifier, knowfeat_transform
    from knowledge import KnowledgeAsset, dimension_budgets, knowledge_assets
    from program_runner import run_program, validate_program
    from verification import quality, calibrate_thresholds, statistical_check

CODE = "def generate_feature(df):\n    return df['a'] * df['b']\n"
ASSET = KnowledgeAsset("EXPERT_SIGN", "expert_opinion", "Sign agreement is determined by the product of two signals.",
                       "Synthetic fixture definition", dimensions=("signals",), fields=("a", "b"))


def action(code=CODE, source="EXPERT_SIGN", name="sign_product", inputs=("a", "b"), steps=None):
    return json.dumps({"tool": "register_feature", "arguments": {
        "name": name, "code": code, "knowledge_ids": [source],
        "explanation": "Product encodes agreement between signal signs.",
        "design_rationale": "The supplied expert definition motivates multiplying the signals.",
        "computation_steps": steps or [f"Because {source} indicates sign agreement matters, we read the signals",
                                       "Multiply corresponding row values"],
        "input_columns": list(inputs)}})


class KnowFeatTests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"a": [-1., -1., 1., 1.] * 50, "b": [-1., 1., -1., 1.] * 50})
        self.y = pd.Series((self.X.a * self.X.b > 0).astype(int), name="target")

    def model(self, llm, **kwargs):
        options = dict(knowledge=[ASSET], dimensions=("signals",), rounds=1, budget_per_dimension=1,
                       seeds=(42, 123), n_noise=20, timeout=20,
                       estimator=DecisionTreeClassifier(max_depth=1, random_state=0))
        options.update(kwargs)
        return KnowFeatClassifier(llm, **options)

    def test_explore_repair_verify_and_provenance_replay(self):
        responses = iter([json.dumps({"tool": "explore_data", "arguments": {"columns": ["a", "b"]}}),
                          action("def generate_feature(df):\n    return df['missing']\n"), action()])
        prompts = []
        def llm(text):
            prompts.append(json.loads(text))
            return next(responses)
        original = self.X.copy(deep=True)
        model = self.model(llm).fit(self.X, self.y, task_description="Predict whether signs agree")
        self.assertEqual(len(model.features_), 1)
        self.assertGreater(model.best_metrics_["roc_auc"], model.baseline_metrics_["roc_auc"])
        self.assertIn("statistics", prompts[1]["transcript"][0]["result"])
        self.assertIn("error", prompts[2]["transcript"][-1]["result"])
        card = model.features_[0].provenance
        self.assertEqual(card["knowledge_ids"], ["EXPERT_SIGN"])
        self.assertTrue(card["accepted"])
        self.assertEqual(card["knowledge_assets"][0]["source"], "Synthetic fixture definition")
        self.assertTrue(all(card["verification"][key]["passed"] for key in ("L1", "L2")))
        self.assertTrue(card["verification"]["L3"][0]["passed"])
        model.llm = lambda prompt: self.fail("prediction cannot call the LLM")
        unseen = self.X.iloc[:4].set_axis([10, 20, 30, 40])
        self.assertEqual(model.predict(unseen).tolist(), self.y.iloc[:4].tolist())
        self.assertEqual(model.transform(unseen).index.tolist(), unseen.index.tolist())
        np.testing.assert_allclose(model.predict_proba(unseen).sum(axis=1), 1.)
        pd.testing.assert_frame_equal(self.X, original)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "provenance.json"
            model.export_provenance(path)
            self.assertTrue(json.loads(path.read_text())[0]["accepted"])

    def test_l2_rejects_constant_and_unknown_sources_are_rejected(self):
        constant = "def generate_feature(df):\n    return df['a'] * 0\n"
        model = self.model(lambda prompt: action(constant)).fit(self.X, self.y, task_description="Signs")
        self.assertEqual(model.features_, [])
        self.assertEqual(model.history_[0]["stage"], "L2")
        self.assertIn("constant", model.history_[0]["quality"]["reasons"])
        unknown = self.model(lambda prompt: action(source="INVENTED_SOURCE"), max_repairs=0).fit(
            self.X, self.y, task_description="Signs")
        self.assertEqual(unknown.features_, [])
        self.assertIn("unknown or uninjected", unknown.history_[0]["error"])

    def test_forward_selection_revisits_failed_candidate_after_context_changes(self):
        import importlib
        implementation = importlib.import_module(KnowFeatClassifier.__module__)
        original_evaluator = implementation.fit_evaluator
        X = pd.DataFrame({"s": [0., 0., 1., 1.] * 50, "t": [0., 1., 0., 1.] * 50})
        y = pd.Series(((X.s + X.t) > 1).astype(int), name="target")
        replies = []
        for name, column in (("weak", "s"), ("strong", "t")):
            replies.append(action(f"def generate_feature(df):\n    return df['{column}']\n",
                                  source=f"schema:{column}", name=name, inputs=(column,)))
        replies = iter(replies)
        def controlled_evaluator(train, *args, **kwargs):
            metrics, model, encoder = original_evaluator(train, *args, **kwargs)
            # Controlled scores isolate forward-selection control flow.
            metrics["roc_auc"] = 0.7 if {"weak", "strong"}.issubset(train.columns) else 0.6 if "strong" in train else 0.5
            return metrics, model, encoder
        with patch.object(implementation, "fit_evaluator", side_effect=controlled_evaluator):
            model = KnowFeatClassifier(lambda p: next(replies), dimensions=("signals",), rounds=1,
                budget_per_dimension=2, seeds=(42,), n_noise=10, timeout=20,
                estimator=DecisionTreeClassifier(max_depth=1)).fit(X, y, task_description="Joint binary rules")
        self.assertEqual([f.name for f in model.features_], ["strong", "weak"])
        self.assertEqual(model.features_[1].provenance["accepted_via"], "forward_selection")

    def test_recall_improvement_requires_precision_floor(self):
        import importlib
        implementation = importlib.import_module(KnowFeatClassifier.__module__)
        original = implementation.fit_evaluator
        def controlled(train, *args, **kwargs):
            metrics, model, encoder = original(train, *args, **kwargs)
            metrics.update(recall=0.8 if "sign_product" in train else 0.5,
                           precision=0.8 if "sign_product" in train else 0.99)
            return metrics, model, encoder
        with patch.object(implementation, "fit_evaluator", side_effect=controlled):
            model = self.model(lambda p: action(), scoring="recall", min_precision=0.9).fit(
                self.X, self.y, task_description="Recall subject to a precision floor")
        self.assertEqual(model.features_, [])
        card = model.provenance_[0]
        self.assertGreater(card["verification"]["L3"][0]["delta"], 0)
        self.assertFalse(card["verification"]["L3"][0]["passed"])

    def test_noise_calibration_rare_indicators_and_redundancy(self):
        labels = np.array([0] * 990 + [1] * 10)
        result = quality(labels.astype(float), labels)
        self.assertGreater(result["iv"], 1.)
        self.assertEqual(result["ks"], 1.)
        thresholds = calibrate_thresholds(labels, 20, 0.95, np.random.default_rng(0))
        checked = statistical_check(labels.astype(float), labels, [], thresholds, 0.3, 0.7)
        self.assertTrue(checked["passed"])
        duplicate = statistical_check(labels.astype(float), labels, [labels.astype(float)], thresholds, 0.3, 0.7)
        self.assertIn("redundancy", duplicate["reasons"])

    def test_budget_and_knowledge_filters(self):
        budgets = dimension_budgets({"strong": 10., "weak": 1., "unexplored": 0.}, 9)
        self.assertEqual(sum(budgets.values()), 9)
        self.assertGreater(budgets["unexplored"], budgets["strong"])
        self.assertTrue(all(value >= 1 for value in budgets.values()))
        assets = knowledge_assets(self.X, [ASSET], ("expert_opinion",), ("signals",))
        self.assertEqual(list(assets), ["EXPERT_SIGN"])
        with self.assertRaises(ValueError):
            knowledge_assets(self.X, [ASSET, ASSET], None, ("signals",))

    def test_execution_statistics_timeout_and_restricted_calls(self):
        code = "def generate_feature(df):\n    return fe.group_stat(df['group'], df['value'], key='mean')\n"
        train = pd.DataFrame({"group": ["a", "a", "b"], "value": [1., 3., 10.]})
        valid = pd.DataFrame({"group": ["a", "b"], "value": [99., 99.]})
        _, result, state = run_program(code, [(train, valid)], timeout=20)[0]
        np.testing.assert_allclose(result, [2., 10.])
        frozen = run_program(code, [(valid.iloc[:1], None)], timeout=20, fitted_statistics=state)[0][0]
        self.assertEqual(frozen.iloc[0], 2.)
        for unsafe in ("import os", "def generate_feature(df):\n    return df.__class__",
                       "def generate_feature(df):\n    return df.to_csv('file')"):
            with self.subTest(code=unsafe), self.assertRaises(ValueError): validate_program(unsafe)
        with self.assertRaises(TimeoutError): run_program(CODE, [(self.X, None)], timeout=0.001)

    def test_finish_is_bounded_and_unfitted_and_parameter_errors(self):
        calls = []
        def llm(prompt):
            calls.append(prompt)
            return json.dumps({"tool": "finish"})
        model = KnowFeatClassifier(llm, dimensions=("a", "b"), rounds=2,
            budget_per_dimension=3, patience=1, seeds=(42,), n_noise=5,
            estimator=DecisionTreeClassifier(max_depth=1)).fit(self.X, self.y, task_description="Sign")
        self.assertEqual(len(calls), 2)
        self.assertEqual(model.features_, [])
        inverted = self.model(llm, positive_label=0).fit(self.X, self.y, task_description="Zero is the event")
        self.assertEqual(inverted.classes_.tolist(), [1, 0])
        with self.assertRaises(NotFittedError): KnowFeatClassifier(llm).predict(self.X)
        with self.assertRaises(ValueError): self.model(llm).fit(self.X.assign(target=self.y), self.y, task_description="Sign")
        with self.assertRaises(ValueError): KnowFeatClassifier(llm, n_noise=0).fit(self.X, self.y, task_description="Sign")

    @unittest.skipUnless(importlib.util.find_spec("xgboost"), "install xgboost")
    def test_real_xgboost_and_native_treeshap(self):
        from xgboost import XGBClassifier
        model = KnowFeatClassifier(lambda prompt: action(), knowledge=[ASSET], dimensions=("signals",),
            rounds=1, budget_per_dimension=1, seeds=(42,), n_noise=10, timeout=20,
            estimator=XGBClassifier(n_estimators=15, max_depth=1, n_jobs=1, eval_metric="logloss")).fit(
                self.X, self.y, task_description="Sign agreement")
        self.assertEqual(len(model.features_), 1)
        self.assertEqual(model.budget_history_[0]["importance_methods"], ["xgboost_treeshap"])

    def _implementation(self):
        import importlib
        return importlib.import_module(KnowFeatClassifier.__module__)

    def test_provenance_chain_and_field_grounding_are_enforced(self):
        unreferenced = action(steps=["Read a and b", "Multiply them"])
        responses = iter([unreferenced, action()])
        prompts = []
        def llm(text):
            prompts.append(json.loads(text))
            return next(responses)
        model = self.model(llm).fit(self.X, self.y, task_description="Signs")
        self.assertIn("missing ['EXPERT_SIGN']", prompts[1]["transcript"][-1]["result"]["error"])
        self.assertEqual(len(model.features_), 1)  # repaired on the next step
        # Citing schema:b while computing only from a is a provenance mismatch.
        mismatch = action("def generate_feature(df):\n    return df['a'] * 2\n", source="schema:b", inputs=("a",))
        rejected = self.model(lambda p: mismatch, max_repairs=0).fit(self.X, self.y, task_description="Signs")
        self.assertEqual(rejected.features_, [])
        self.assertIn("none of which are input_columns", rejected.history_[0]["error"])

    def test_l3_requires_seed_majority_and_stops_early(self):
        implementation = self._implementation()
        original = implementation.fit_evaluator
        fits = []
        def one_lucky_seed(train, y_train, valid, y_valid, estimator, seed, threshold):
            metrics, model, encoder = original(train, y_train, valid, y_valid, estimator, seed, threshold)
            fits.append(seed)
            # The candidate wins big on one seed and loses slightly on the rest:
            # its MEAN improves, but a single lucky split should not be enough.
            candidate = "sign_product" in train
            metrics["roc_auc"] = (0.99 if seed == 42 else 0.49) if candidate else 0.5
            return metrics, model, encoder
        with patch.object(implementation, "fit_evaluator", side_effect=one_lucky_seed):
            model = self.model(lambda p: action(), seeds=(42, 1, 2, 3, 4)).fit(
                self.X, self.y, task_description="Signs")
        report = model.provenance_[0]["verification"]["L3"][0]
        # Under a mean-only rule this would pass: (0.99 + 4 * 0.49) / 5 = 0.59 > 0.5.
        self.assertEqual(len(report["per_seed"]), 4)
        self.assertFalse(report["passed"])
        self.assertTrue(report["early_stopped"])
        self.assertEqual(report["required_seed_wins"], 3)
        # 5 baseline fits, then the candidate stops after its 3rd losing seed (42 wins, 1-3 lose).
        self.assertEqual(len(fits), 5 + 4)
        self.assertEqual(model.features_, [])

    def test_knowledge_cap_rotates_least_cited_assets(self):
        assets = [KnowledgeAsset(f"EXP_{i}", "expert_opinion", f"Expert note {i} on a and b.", "fixture",
                                 dimensions=("signals",), fields=("a", "b")) for i in range(4)]
        prompts = []
        def llm(text):
            prompt = json.loads(text)
            prompts.append(prompt)
            first = prompt["knowledge"][0]["id"]
            return action(f"def generate_feature(df):\n    return df['a'] * df['b'] + {len(prompts)}\n",
                          source=first, name=f"f{len(prompts)}")
        KnowFeatClassifier(llm, knowledge=assets, dimensions=("signals",), rounds=1, budget_per_dimension=3,
                           seeds=(42,), n_noise=10, max_knowledge=2, timeout=20,
                           estimator=DecisionTreeClassifier(max_depth=1)).fit(self.X, self.y, task_description="Signs")
        injected = [[item["id"] for item in prompt["knowledge"]] for prompt in prompts]
        self.assertTrue(all(len(ids) == 2 for ids in injected))
        self.assertEqual(prompts[0]["knowledge_omitted"], 4)  # 4 experts + 2 schema assets, cap 2
        self.assertEqual(injected[0], ["EXP_0", "EXP_1"])     # dimension-tagged first
        self.assertEqual(injected[1], ["EXP_1", "EXP_2"])     # EXP_0 now cited: rotated out
        self.assertEqual(injected[2], ["EXP_2", "EXP_3"])

    def test_pool_duplicate_skips_l3_and_parallel_seeds_match(self):
        implementation = self._implementation()
        original = implementation.fit_evaluator
        def no_gain(train, *args, **kwargs):
            metrics, model, encoder = original(train, *args, **kwargs)
            metrics["roc_auc"] = 0.5
            return metrics, model, encoder
        twin = "def generate_feature(df):\n    return df['b'] * df['a']\n"
        replies = iter([action(), action(twin, name="twin")])
        with patch.object(implementation, "fit_evaluator", side_effect=no_gain):
            model = self.model(lambda p: next(replies), budget_per_dimension=2).fit(
                self.X, self.y, task_description="Signs")
        first, second = model.provenance_
        self.assertEqual(len(first["verification"]["L3"]), 1)  # evaluated, pooled
        self.assertEqual(second["verification"]["L2"]["reasons"], ["duplicate_of_pool"])
        self.assertEqual(second["verification"]["L3"], [])      # no refit for the twin
        fits = [self.model(lambda p: action(), seeds=(42, 123, 456), n_jobs=n).fit(
                    self.X, self.y, task_description="Signs") for n in (1, 3)]
        self.assertEqual(fits[0].best_metrics_, fits[1].best_metrics_)
        self.assertEqual([f.name for f in fits[0].features_], [f.name for f in fits[1].features_])

    def test_statistical_floors(self):
        labels = np.random.default_rng(0).integers(0, 2, 20000)
        thresholds = calibrate_thresholds(labels, 10, 0.95, np.random.default_rng(1))
        # Paper card thresholds (IV > 0.02, KS > 0.05) bind when noise is tiny.
        self.assertEqual((thresholds["iv"], thresholds["ks"]), (0.02, 0.05))
        self.assertLess(thresholds["noise_iv"], 0.02)
        custom = calibrate_thresholds(labels, 10, 0.95, np.random.default_rng(1), {"iv": 0., "ks": 0.})
        self.assertEqual(custom["iv"], custom["noise_iv"])
        for kwargs in ({"min_iv": -1}, {"min_ks": float("nan")}, {"post_selection": "yes"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.model(lambda p: action(), **kwargs).fit(self.X, self.y, task_description="Signs")

    def test_funnel_and_feature_card_summary(self):
        constant = "def generate_feature(df):\n    return df['a'] * 0\n"
        replies = iter([action("def generate_feature(df):\n    return df['missing']\n"), action(),
                        action(constant, name="flat")])
        model = self.model(lambda p: next(replies), budget_per_dimension=2).fit(
            self.X, self.y, task_description="Signs")
        self.assertEqual({k: v for k, v in model.funnel_.items() if k != "by_dimension"},
                         {"proposed": 3, "L1_passed": 2, "L2_passed": 1, "L3_passed": 1, "selected": 1})
        self.assertEqual(model.funnel_["by_dimension"]["signals"]["proposed"], 3)
        accepted, flat = model.provenance_
        summary = accepted["summary"]
        self.assertEqual(summary["status"], "accepted")
        self.assertEqual(summary["knowledge_ids"], ["EXPERT_SIGN"])
        self.assertEqual(summary["L2"]["iv_threshold"], model.thresholds_["iv"])
        self.assertGreater(summary["L2"]["iv"], summary["L2"]["iv_threshold"])
        self.assertEqual(summary["L2"]["correlation_threshold"], 0.7)
        self.assertGreater(summary["L3"]["delta_roc_auc"], 0)
        self.assertEqual(summary["L3"]["stage"], "registration")
        for fragment in ("grounded in EXPERT_SIGN", "IV=", f"threshold >{model.thresholds_['iv']:.3f}", "KS=", "max correlation",
                         "missing 0%", "ΔAUC=+", "ΔRecall=", "precision", "Decision: accepted."):
            self.assertIn(fragment, summary["text"])
        self.assertEqual(flat["summary"]["status"], "rejected_L2")
        self.assertIsNone(flat["summary"]["L3"])
        self.assertIn("failed: constant", flat["summary"]["text"])

    def test_post_selection_removes_features_made_redundant(self):
        import importlib
        implementation = importlib.import_module(KnowFeatClassifier.__module__)
        original_evaluator = implementation.fit_evaluator
        X = pd.DataFrame({"s": [0., 0., 1., 1.] * 50, "t": [0., 1., 0., 1.] * 50})
        y = pd.Series(((X.s + X.t) > 1).astype(int), name="target")
        def scripted():
            return iter([action(f"def generate_feature(df):\n    return df['{column}'] * 1.0\n",
                                source=f"schema:{column}", name=name, inputs=(column,))
                         for name, column in (("first", "s"), ("second", "t"))])
        def controlled(train, *args, **kwargs):
            metrics, model, encoder = original_evaluator(train, *args, **kwargs)
            # 'second' alone is as good as both: 'first' becomes redundant later.
            metrics["roc_auc"] = 0.7 if "second" in train else 0.6 if "first" in train else 0.5
            return metrics, model, encoder
        fits = {}
        for post in (True, False):
            replies = scripted()
            with patch.object(implementation, "fit_evaluator", side_effect=controlled):
                fits[post] = KnowFeatClassifier(lambda p: next(replies), dimensions=("signals",), rounds=1,
                    budget_per_dimension=2, seeds=(42, 123), n_noise=10, timeout=20, post_selection=post,
                    estimator=DecisionTreeClassifier(max_depth=1)).fit(X, y, task_description="Joint rules")
        model = fits[True]
        self.assertEqual([f.name for f in model.features_], ["second"])
        self.assertEqual(model.best_metrics_["roc_auc"], 0.7)
        first = model.provenance_[0]
        self.assertEqual(first["removed_by"], "post_selection")
        self.assertFalse(first["accepted"])
        self.assertEqual(first["summary"]["status"], "removed_post_selection")
        self.assertEqual(first["summary"]["L3"]["stage"], "post_selection")
        self.assertEqual(first["summary"]["L3"]["delta_roc_auc"], 0)
        self.assertEqual(model.funnel_["L3_passed"], 2)
        self.assertEqual(model.funnel_["selected"], 1)
        self.assertEqual(model.get_feature_names_out().tolist(), ["s", "t", "second"])
        self.assertEqual(model.history_[-1]["stage"], "post_selection")
        self.assertEqual([f.name for f in fits[False].features_], ["first", "second"])


if __name__ == "__main__":
    unittest.main()
