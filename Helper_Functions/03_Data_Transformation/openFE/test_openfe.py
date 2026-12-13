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
    from .operators import text_columns
    from .screening import bin_codes, gradients, newton_gain
else:
    import feature_boost as boosting
    import openfe_transform as implementation
    from feature_boost import feature_boost, objective_loss, cross_fitted_margins, parameters
    from openfe_transform import OpenFETransformer, OpenFEClassifier, OpenFERegressor, openfe_transform
    from operators import FeatureEvaluator, FeatureNode, bounded_candidates, generate_candidates, leaves, ordinal_views
    from operators import text_columns
    from screening import bin_codes, gradients, newton_gain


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


class LongTailAndTextTests(unittest.TestCase):
    def test_long_tail_groups_are_pooled_and_shrunk(self):
        train = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 4 + ["r1", "r2"],
                              "v": [1., 1., 1., 1., 5., 5., 5., 5., 100., 200.]})
        group, value = leaves(train)
        mean = FeatureNode("group_mean", (group, value))
        rank = FeatureNode("group_rank", (group, value))
        evaluator = FeatureEvaluator([mean, rank], min_group_size=3, smoothing=4.0)
        evaluator.fit_transform(train)
        test = pd.DataFrame({"g": ["a", "r1", "unseen", None], "v": [1., 150., 150., 1.]})
        result = evaluator.transform(test)
        overall = train.v.mean()
        # n / (n + k) shrinkage toward the global mean for a common group.
        self.assertAlmostEqual(result[mean.name].iloc[0], 0.5 * 1. + 0.5 * overall)
        # Rare and unseen groups share the pooled long-tail statistic; missing keys stay NaN.
        self.assertAlmostEqual(result[mean.name].iloc[1], 150.)
        self.assertAlmostEqual(result[mean.name].iloc[2], 150.)
        self.assertTrue(np.isnan(result[mean.name].iloc[3]))
        np.testing.assert_allclose(result[rank.name].iloc[1:3], [0.5, 0.5])
        # Group std of a one-row group is undefined and falls back to the prior.
        std = FeatureNode("group_std", (group, value))
        legacy = FeatureEvaluator([std]).fit_transform(train)
        smoothed = FeatureEvaluator([std], min_group_size=1, smoothing=1.0).fit_transform(train)
        self.assertTrue(legacy[std.name].iloc[-1:].isna().all())
        self.assertTrue(np.isfinite(smoothed[std.name]).all())

    def test_text_columns_get_text_operators_not_grouping(self):
        rng = np.random.default_rng(0)
        notes = [" ".join(["word"] * int(k)) + f" id{i}" for i, k in enumerate(rng.integers(3, 9, 40))]
        X = pd.DataFrame({"note": notes, "city": ["x", "y"] * 20, "v": rng.normal(size=40)})
        self.assertEqual(text_columns(X), ("note",))
        self.assertEqual(text_columns(X, ()), ())
        with self.assertRaises(ValueError):
            text_columns(X, ("v",))
        features = leaves(X, text_columns(X))
        self.assertEqual([node.kind for node in features], ["text", "categorical", "numeric"])
        candidates = list(generate_candidates(features, 1, ("text_length", "word_count", "group_mean",
                                                            "frequency", "combine")))
        formulas = {node.formula for node in candidates}
        self.assertIn("text_length('note')", formulas)
        self.assertIn("group_mean('city', 'v')", formulas)
        self.assertFalse([f for f in formulas if "note" in f and not f.startswith(("text_", "word_"))])
        node = FeatureNode("word_count", (features[0],))
        counted = FeatureEvaluator([node]).fit_transform(X.assign(note=X.note.where(X.index != 0)))
        self.assertTrue(np.isnan(counted[node.name].iloc[0]))
        self.assertEqual(counted[node.name].iloc[1], len(notes[1].split()))


class ScreeningTests(unittest.TestCase):
    def test_newton_gain_rewards_signal_and_bins_are_inductive(self):
        rng = np.random.default_rng(0)
        x = pd.Series(rng.normal(size=2000))
        y = (x + 0.3 * rng.logistic(size=2000) > 0).astype(int).to_numpy()
        noise = pd.Series(rng.normal(size=2000))
        base = np.zeros(2000)
        g, h = gradients(y[:1000], base[:1000], "classification", 2)
        signal = newton_gain(x[:1000], x[1000:], g, h, y[1000:], base[1000:], "classification", 2)
        chance = newton_gain(noise[:1000], noise[1000:], g, h, y[1000:], base[1000:], "classification", 2)
        self.assertGreater(signal, 0.2)
        self.assertLess(chance, 0.01)
        categories = pd.Series(["a"] * 6 + ["b"] * 2 + [None])
        train_codes, valid_codes, size = bin_codes(categories, pd.Series(["b", "new", None, "a"]),
                                                   min_bin_size=5)
        self.assertEqual(size, 3)  # "a", the long tail ("b" and unseen), and missing
        self.assertEqual(valid_codes.tolist(), [1, 1, 2, 0])
        self.assertEqual(train_codes[-1], 2)

    def test_multiclass_and_regression_gradients(self):
        y = np.array([0, 1, 2, 1])
        g, h = gradients(y, np.zeros((4, 3)), "classification", 3)
        np.testing.assert_allclose(g.sum(axis=1), 0., atol=1e-12)
        self.assertEqual(h.shape, (4, 3))
        x = pd.Series([0., 1., 2., 1.])
        self.assertGreater(newton_gain(x, x, g, h, y, np.zeros((4, 3)), "classification", 3,
                                       min_bin_size=1, reg_lambda=0.1), 0)
        target = np.array([1., 2., 3., 4.])
        g, h = gradients(target, np.zeros(4), "regression", 0)
        self.assertGreater(newton_gain(pd.Series(target), pd.Series(target), g, h, target, np.zeros(4),
                                       "regression", 0, min_bin_size=1, reg_lambda=0.), 7.)

    def test_screen_ranks_planted_interaction_in_wide_pool(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(1200, 12)), columns=[f"w{i}" for i in range(12)])
        y = (X.w3 * X.w7 + 0.5 * rng.logistic(size=1200) > 0).astype(int).to_numpy()
        nodes = list(generate_candidates(leaves(X), 1, ("multiply", "add", "subtract", "divide")))
        margins = np.zeros(1200)
        kept, report = implementation._newton_screen(
            nodes, X.iloc[:800], X.iloc[800:], y[:800], y[800:], margins[:800], margins[800:],
            "classification", 2, 10, 64, {"min_group_size": 5, "smoothing": 0.})
        self.assertEqual(kept[0].formula, "multiply('w3', 'w7')")
        self.assertEqual(report["pool"], len(nodes))
        self.assertEqual(report["kept"], 10)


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
        for kwargs in ({"max_order": 0}, {"operators": ("unknown",)}, {"pruning_rounds": 0},
                       {"screen_candidates": 0}, {"confirmation_size": 1.0}, {"group_smoothing": -1.},
                       {"min_group_size": 0}, {"confirmation_z": float("nan")}):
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


    def test_selection_and_confirmation_rows_are_disjoint(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400)})
        y = pd.Series((X.a * X.b > 0).astype(int), name="label")
        with patch.object(implementation, "feature_boost", wraps=implementation.feature_boost) as boost:
            model = self.engineer().set_params(baseline_params=None, max_candidates=50).fit(X, y)
        self.assertEqual(model.validation_split_, {"selection_rows": 50, "confirmation_rows": 50,
                                                   "disjoint": True})
        # Every FeatureBoost call (halving and joint attribution) sees selection rows only.
        self.assertTrue(all(len(call.args[1]) <= 50 for call in boost.call_args_list))
        self.assertEqual(model.selected_features_[0].formula, "multiply('a', 'b')")
        confirmation = model.history_[0]["confirmation"][0]
        self.assertGreater(confirmation["z"], 1.)
        shared = self.engineer().set_params(confirmation_size=0.).fit(self.X, self.y)
        self.assertEqual(shared.validation_split_["selection_rows"], 50)
        self.assertFalse(shared.validation_split_["disjoint"])

    def test_screening_and_adaptive_halving_rounds(self):
        model = OpenFETransformer(features_per_order=5)
        self.assertEqual(model._pruning_rounds(200, 10000, 10000, 2), 4)  # 200 -> ~12 candidates
        self.assertEqual(model._pruning_rounds(200, 10000, 250, 2), 2)   # capped by selection rows
        self.assertEqual(model._pruning_rounds(5, 10000, 10000, 2), 1)
        self.assertEqual(OpenFETransformer(pruning_rounds=3)._pruning_rounds(5, 10, 10, 2), 3)
        fitted = self.engineer().set_params(operators=("multiply", "add", "subtract"),
                                            screen_candidates=2, pruning_rounds=None).fit(self.X, self.y)
        screening = fitted.history_[0]["screening"]
        self.assertEqual((screening["pool"], screening["kept"]), (4, 2))
        self.assertEqual(fitted.history_[0]["pruning"][0]["evaluated"], 2)
        # On +/-1 inputs a*b, a+b and a-b all separate the classes perfectly.
        self.assertEqual(len(fitted.selected_features_), 1)

    def test_classifier_uses_text_derived_features(self):
        rng = np.random.default_rng(0)
        k = rng.integers(2, 25, 600)
        X = pd.DataFrame({"note": [" ".join(["tok"] * int(c)) + f" #{i}" for i, c in enumerate(k)],
                          "v": rng.normal(size=600)})
        y = pd.Series((k > 13).astype(int), name="label")
        model = OpenFEClassifier(OpenFETransformer(n_features=2, baseline_rounds=20,
                                                   feature_boost_rounds=20), n_estimators=30).fit(X, y)
        engineer = model.feature_engineer_
        self.assertEqual(engineer.text_features_, ("note",))
        self.assertTrue({d["formula"] for d in engineer.feature_definitions_} &
                        {"text_length('note')", "word_count('note')"})
        self.assertNotIn("note", model.encoder_.columns_)
        self.assertGreater((model.predict(X) == y).mean(), 0.9)
        self.assertIn("note", engineer.transform(X).columns)  # keep_original returns raw text


if __name__ == "__main__":
    unittest.main()
