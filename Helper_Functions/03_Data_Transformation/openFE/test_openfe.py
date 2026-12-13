"""Offline OpenFE checks with real LightGBM and no network/API requirements."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

if __package__:
    from . import feature_boost as boosting
    import importlib
    implementation = importlib.import_module(__package__ + ".openfe_transform")
    from .feature_boost import feature_boost, objective_loss, cross_fitted_margins, parameters
    from .openfe_transform import OpenFETransformer, OpenFEClassifier, OpenFERegressor, openfe_transform
    from .operators import FeatureEvaluator, FeatureNode, bounded_candidates, generate_candidates, leaves, ordinal_views
else:
    import feature_boost as boosting
    import openfe_transform as implementation
    from feature_boost import feature_boost, objective_loss, cross_fitted_margins, parameters
    from openfe_transform import OpenFETransformer, OpenFEClassifier, OpenFERegressor, openfe_transform
    from operators import FeatureEvaluator, FeatureNode, bounded_candidates, generate_candidates, leaves, ordinal_views


class OperatorTests(unittest.TestCase):
    def test_frozen_statistics_missing_categories_and_indices(self):
        train = pd.DataFrame({"group": ["a", "a", "b"], "value": [1., 3., 10.]}, index=[5, 5, 7])
        valid = pd.DataFrame({"group": ["a", "b", "new", None], "value": [100., 100., 1., np.nan]}, index=[9, 8, 7, 6])
        group, value = leaves(train)
        frequency = FeatureNode("frequency", (group,))
        mean = FeatureNode("group_mean", (group, value))
        rank = FeatureNode("group_rank", (group, value))
        evaluator = FeatureEvaluator([frequency, mean, rank])
        fitted = evaluator.fit_transform(train)
        result = evaluator.transform(valid)
        np.testing.assert_allclose(result[frequency.name], [2/3, 1/3, 0, 0])
        np.testing.assert_allclose(result[mean.name].iloc[:2], [2., 10.])
        self.assertTrue(result[mean.name].iloc[2:].isna().all())
        np.testing.assert_allclose(result[rank.name].iloc[:2], [1., 1.])
        pd.testing.assert_frame_equal(result.iloc[:1], evaluator.transform(valid.iloc[:1]))
        self.assertEqual(fitted.index.tolist(), train.index.tolist())

    def test_safe_arithmetic_combinations_and_higher_order(self):
        frame = pd.DataFrame({"a": [-1., 4., 0.], "b": [0., 2., 0.],
                              "c": ["a|b", "a", None], "d": ["c", "b|c", "x"]})
        a, b, c, d = leaves(frame)
        division = FeatureNode("divide", (a, b))
        logarithm = FeatureNode("log", (a,))
        combination = FeatureNode("combine", (c, d), kind="categorical")
        nested = FeatureNode("square", (FeatureNode("multiply", (a, b)),))
        result = FeatureEvaluator([division, logarithm, combination, nested]).fit_transform(frame)
        self.assertTrue(np.isnan(result[division.name].iloc[0]))
        self.assertEqual(result[division.name].iloc[1], 2.)
        self.assertTrue(np.isnan(result[logarithm.name].iloc[0]))
        self.assertNotEqual(result[combination.name].iloc[0], result[combination.name].iloc[1])
        self.assertEqual(nested.order, 2)
        self.assertEqual(result[nested.name].iloc[1], 64.)
        candidates = list(generate_candidates([a, b, nested.inputs[0]], 2, ("square",)))
        self.assertIn(nested, candidates)
        sample, total = bounded_candidates(iter(range(1000)), 7, np.random.default_rng(0))
        self.assertEqual(len(sample), 7)
        self.assertEqual(total, 1000)
        self.assertTrue(any(index > 7 for index in sample))

    def test_ordinal_views_offer_numeric_and_categorical_operations(self):
        frame = pd.DataFrame({"age_band": [1, 2, 1, 2], "amount": [10., 20., 30., 40.]})
        age, amount = leaves(frame)
        views = ordinal_views(frame, ["age_band"])
        self.assertEqual(views[0].order, 0)
        self.assertEqual(views[0].kind, "categorical")
        self.assertNotEqual(views[0].name, age.name)
        candidates = list(generate_candidates([age, amount] + views, 1, ("group_mean", "multiply")))
        grouped = FeatureNode("group_mean", (views[0], amount))
        self.assertIn(grouped, candidates)
        self.assertIn(FeatureNode("multiply", (age, amount)), candidates)
        result = FeatureEvaluator([grouped]).fit_transform(frame)
        np.testing.assert_allclose(result[grouped.name], [20, 30, 20, 30])
        self.assertEqual(ordinal_views(frame, ()), [])
        self.assertEqual(len(ordinal_views(frame)), 2)
        with self.assertRaises(ValueError):
            ordinal_views(frame, ["missing"])

    def test_deduplication_precedes_correction_fitting_across_batches(self):
        frame = pd.DataFrame({"a": [1., 2., 3., 4.], "copy": [1., 2., 3., 4.]})
        nodes = [FeatureNode("abs", (node,)) for node in leaves(frame)]
        y = np.array([0., 1., 0., 1.])
        args = (y, y, np.zeros(4), np.zeros(4), {}, 2, "regression", 0, None)
        outcomes = []
        for workers in (1, 2):
            with patch.object(implementation, "feature_boost", return_value=(0.1, np.array([1.0]))) as fit:
                outcomes.append(implementation._map_candidates(
                    nodes, workers, frame, frame, *args, batch_size=1))
            self.assertEqual(fit.call_count, 1)
            self.assertEqual([item[0] for item in outcomes[-1]], ["ok", "duplicate"])
        self.assertEqual(outcomes[0], outcomes[1])

    def test_preparation_shares_operands_and_isolates_bad_trees(self):
        import importlib
        operators = importlib.import_module(FeatureEvaluator.__module__)
        frame = pd.DataFrame({"group": ["a", "a", "b"], "value": [1., 3., 10.]})
        group, value = leaves(frame)
        nodes = [FeatureNode(op, (group, value)) for op in ("group_mean", "group_std", "group_max")]
        with patch.object(operators, "_category", wraps=operators._category) as encode:
            prepared = list(implementation._prepared_columns(nodes, frame, frame, batch_size=3))
        self.assertEqual(encode.call_count, 2)  # One shared operand per input frame.
        self.assertTrue(all(item[3] is None for item in prepared))
        prepared = list(implementation._prepared_columns(
            nodes[:1] + [FeatureNode("invalid", (value,))], frame, frame, batch_size=2))
        self.assertIsNone(prepared[0][3])
        self.assertIn("unknown operator", prepared[1][3])

    def test_residual_and_numeric_frequency(self):
        frame = pd.DataFrame({"x": [1.25, -0.75, 2.0, 2.0, np.nan]})
        (x,) = leaves(frame)
        residual = FeatureNode("residual", (x,))
        frequency = FeatureNode("frequency", (x,))
        evaluator = FeatureEvaluator([residual, frequency])
        result = evaluator.fit_transform(frame)
        np.testing.assert_allclose(result[residual.name].iloc[:4], [0.25, 0.25, 0., 0.])
        np.testing.assert_allclose(result[frequency.name], [0.25, 0.25, 0.5, 0.5, 0.])
        unseen = evaluator.transform(pd.DataFrame({"x": [2.0, 99.0]}))
        np.testing.assert_allclose(unseen[frequency.name], [0.5, 0.])
        self.assertIn(frequency, list(generate_candidates([x], 1, ("frequency",))))

    def test_featureboost_adds_frozen_raw_margin(self):
        frame = pd.DataFrame({"x": [0., 1.]})
        base = np.array([2., 3.])
        correction = np.array([0.5, -0.5])
        fake = unittest.mock.Mock()
        fake.feature_importance.return_value = np.array([1.])
        with patch.object(boosting, "train_model", return_value=fake) as train, \
             patch.object(boosting, "raw_predict", return_value=correction):
            delta, _ = feature_boost(frame, frame, np.array([1., 3.]), np.array([1., 3.]),
                base, base, {}, 2, "regression", 0)
        np.testing.assert_array_equal(train.call_args.kwargs["init_score"], base)
        expected = objective_loss(np.array([1., 3.]), base, "regression", 0) - objective_loss(
            np.array([1., 3.]), base + correction, "regression", 0)
        self.assertEqual(delta, expected)


@unittest.skipUnless(importlib.util.find_spec("lightgbm"), "install requirements-openfe.txt")
class OpenFETests(unittest.TestCase):
    def setUp(self):
        self.X = pd.DataFrame({"a": [-1., -1., 1., 1.] * 50,
                               "b": [-1., 1., -1., 1.] * 50})
        self.y = pd.Series((self.X.a * self.X.b > 0).astype(int), name="class")

    def engineer(self, **kwargs):
        return OpenFETransformer(operators=("multiply",), max_candidates=5,
            pruning_rounds=2, n_features=1, features_per_order=1,
            baseline_rounds=5, feature_boost_rounds=15,
            baseline_params={"num_leaves": 2, "max_depth": 1}, **kwargs)

    def test_interaction_selection_pruning_replay_and_no_mutation(self):
        original = self.X.copy(deep=True)
        with patch.object(implementation, "cross_fitted_margins",
                          wraps=implementation.cross_fitted_margins) as base_fit:
            model = self.engineer().fit(self.X, self.y)
        self.assertEqual(base_fit.call_count, 2)  # Initial base plus one greedy confirmation.
        self.assertEqual(model.history_[0]["confirmation"][0]["formula"],
                         model.selected_features_[0].formula)
        self.assertEqual(len(model.selected_features_), 1)
        self.assertEqual(model.selected_features_[0].operator, "multiply")
        self.assertLess(model.best_loss_, model.baseline_loss_)
        self.assertEqual([stage["fraction"] for stage in model.history_[0]["pruning"]], [0.5, 1.])
        unseen = pd.DataFrame({"a": [-2., 3.], "b": [4., 5.]}, index=[101, 100])
        transformed = model.transform(unseen)
        np.testing.assert_allclose(transformed[model.selected_features_[0].name], [-8., 15.])
        self.assertEqual(transformed.index.tolist(), unseen.index.tolist())
        self.assertEqual(transformed.columns.tolist(), model.get_feature_names_out().tolist())
        pd.testing.assert_frame_equal(self.X, original)
        self.assertEqual(clone(model).pruning_rounds, 2)
        with self.assertRaises(ValueError):
            model.transform(unseen.drop(columns="a"))

    def test_classifier_and_multiclass_offsets(self):
        model = OpenFEClassifier(feature_engineer=self.engineer(), n_estimators=20).fit(self.X, self.y)
        np.testing.assert_allclose(model.predict_proba(self.X.iloc[:4]).sum(axis=1), 1.)
        self.assertEqual(model.predict(self.X.iloc[:4]).tolist(), self.y.iloc[:4].tolist())
        x = pd.DataFrame({"value": np.tile([0., 1., 2.], 30)})
        y = np.tile(np.arange(3), 30)
        base = np.tile(np.log([0.6, 0.3, 0.1]), (len(y), 1))
        params = parameters("classification", 3, 0, 1, correction=True)
        delta, gains = feature_boost(x, x, y, y, base, base, params, 10, "classification", 3)
        self.assertGreater(delta, 0)
        self.assertEqual(len(gains), 1)
        multiclass = OpenFEClassifier(feature_engineer=OpenFETransformer(
            operators=("square",), baseline_rounds=3, feature_boost_rounds=3,
            pruning_rounds=1), n_estimators=10).fit(x, pd.Series(y, name="label"))
        self.assertEqual(multiclass.predict_proba(x.iloc[:3]).shape, (3, 3))
        np.testing.assert_allclose(multiclass.predict_proba(x.iloc[:3]).sum(axis=1), 1.)

    def test_regression_and_explicit_holdout(self):
        x = np.linspace(-3., 3., 120)
        X = pd.DataFrame({"x": x})
        y = pd.Series(x * x, name="target")
        transformer = OpenFETransformer(task="regression", operators=("square",), n_features=1,
            baseline_rounds=2, feature_boost_rounds=25, pruning_rounds=1,
            baseline_params={"num_leaves": 2, "max_depth": 1})
        train = np.arange(0, 120, 2)
        valid = np.arange(1, 120, 2)
        model = OpenFERegressor(feature_engineer=transformer, n_estimators=30).fit(
            X.iloc[train], y.iloc[train], X_valid=X.iloc[valid], y_valid=y.iloc[valid])
        self.assertLess(model.feature_engineer_.best_loss_, model.feature_engineer_.baseline_loss_)
        self.assertEqual(model.predict(X.iloc[valid]).shape, (60,))
        self.assertEqual(model.feature_engineer_.evaluator_.nodes[0].column, "x")

    def test_constant_candidates_fallback_and_input_validation(self):
        X = pd.DataFrame({"x": np.ones(60), "y": np.ones(60), "group": ["a", "b"] * 30})
        y = pd.Series([0, 1] * 30, name="label")
        model = self.engineer().fit(X, y)
        self.assertEqual(model.selected_features_, [])
        pd.testing.assert_frame_equal(model.transform(X), X)
        with self.assertRaises(NotFittedError):
            self.engineer().transform(X)
        with self.assertRaises(ValueError):
            self.engineer().fit(X.assign(label=y), y)
        for kwargs in ({"max_order": 0}, {"operators": ("unknown",)}, {"pruning_rounds": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                OpenFETransformer(**kwargs).fit(X, y)
        Z_train, Z_test, fitted = openfe_transform(X, y, X.iloc[:2], operators=("multiply",),
                                                  baseline_rounds=2, feature_boost_rounds=2)
        pd.testing.assert_frame_equal(Z_train, X)
        pd.testing.assert_frame_equal(Z_test, X.iloc[:2])
        self.assertEqual(fitted.get_feature_names_out().tolist(), X.columns.tolist())
        # Identity fallback must not serialize unused original categories.
        import importlib
        operators = importlib.import_module(FeatureEvaluator.__module__)
        with patch.object(operators, "_category", side_effect=AssertionError("unnecessary category encoding")):
            pd.testing.assert_frame_equal(fitted.transform(X), X)

    def test_cross_fitted_margins(self):
        X = pd.DataFrame({"x": np.arange(60, dtype=float)})
        y = np.array([0, 1] * 30)
        params = parameters("classification", 2, 0, 1)
        with patch.object(boosting, "train_model", wraps=boosting.train_model) as fit:
            train, valid = cross_fitted_margins(X, y, X.iloc[:5], params, 3, "classification", 3, 0,
                                                early_stopping_rounds=2)
        self.assertEqual(fit.call_count, 3)
        self.assertEqual((train.shape, valid.shape), ((60,), (5,)))
        # Each fold model trains on 40 rows and early-stops on its own 20 held-out
        # training rows, never on the validation frame.
        for call in fit.call_args_list:
            self.assertEqual(len(call.args[0]), 40)
            self.assertEqual(len(call.kwargs["stop_on"][0]), 20)
            self.assertTrue(set(call.args[0].index).isdisjoint(call.kwargs["stop_on"][0].index))
        with patch.object(boosting, "train_model", wraps=boosting.train_model) as fit:
            cross_fitted_margins(X, np.array([0] * 59 + [1]), X, params, 3, "classification", 5, 0)
        self.assertEqual(fit.call_count, 1)  # a singleton class falls back to in-sample
        train, valid = cross_fitted_margins(X, X.x.to_numpy(), X.iloc[:3], parameters("regression", 0, 0, 1),
                                            3, "regression", 4, 0)
        self.assertEqual((train.shape, valid.shape), ((60,), (3,)))
        with patch.object(boosting, "train_model", wraps=boosting.train_model) as fit:
            train, valid = cross_fitted_margins(X.iloc[:3], X.x.to_numpy()[:3], X.iloc[:1],
                parameters("regression", 0, 0, 1), 3, "regression", 5, 0)
        self.assertEqual(fit.call_count, 3)  # Cap requested folds to available rows.
        self.assertEqual((train.shape, valid.shape), ((3,), (1,)))

    def test_featureboost_early_stopping_scores_noise_near_zero(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 400)
        noise = pd.DataFrame({"noise": rng.normal(size=400)})
        base = np.zeros(400)
        params = parameters("classification", 2, 0, 1, correction=True)
        stopped, _ = feature_boost(noise.iloc[:200], noise.iloc[200:], y[:200], y[200:],
                                   base[:200], base[200:], params, 100, "classification", 2, 5)
        overfit, _ = feature_boost(noise.iloc[:200], noise.iloc[200:], y[:200], y[200:],
                                   base[:200], base[200:], params, 100, "classification", 2)
        self.assertGreater(stopped, overfit)
        self.assertLess(abs(stopped), 0.02)

    def test_parallel_scoring_matches_sequential(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300),
                          "g": rng.choice(["u", "v", "w"], 300)})
        y = pd.Series((X.a * X.b + (X.g == "u") > 0).astype(int), name="label")
        fits = [OpenFETransformer(n_jobs=n, candidate_batch_size=1 if n == 2 else 32,
                                  n_features=3, max_candidates=40, pruning_rounds=2,
                                  baseline_rounds=10, feature_boost_rounds=10).fit(X, y)
                for n in (1, 2)]
        scores = [[item["loss_reduction"] for stage in f.history_[0]["pruning"] for item in stage["scores"]]
                  for f in fits]
        np.testing.assert_allclose(scores[0], scores[1])
        self.assertEqual(fits[0].feature_definitions_, fits[1].feature_definitions_)
        self.assertTrue(fits[0].selected_features_)

    def test_defaults_find_planted_interaction_in_noisy_data(self):
        # Regression: without early stopping and cross-fitting, noisy small-subset
        # FeatureBoost scores pruned this interaction before the full-data stage.
        rng = np.random.default_rng(1)
        n = 4000
        X = pd.DataFrame({f"x{i}": rng.normal(size=n) for i in range(5)})
        y = pd.Series((1.5 * X.x0 * X.x1 + X.x2 + rng.logistic(size=n) > 0).astype(int), name="y")
        model = OpenFETransformer(n_features=5, max_candidates=200, n_jobs=2).fit(X, y)
        self.assertEqual(model.feature_definitions_[0]["formula"], "multiply('x0', 'x1')")
        self.assertLess(model.best_loss_, model.baseline_loss_)


if __name__ == "__main__":
    unittest.main()
