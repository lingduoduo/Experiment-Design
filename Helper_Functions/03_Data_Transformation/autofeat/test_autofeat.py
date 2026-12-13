"""Offline tests for symbolic generation, noise selection, and linear prediction."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

if __package__:
    from .autofeat_transform import AutoFeatRegressor, AutoFeatClassifier, autofeat_transform
    from . import selection as selection_module
    from .selection import FeatureSelector, _noise_counts
    from .expressions import (Expression, _affine_key, construct_features, evaluate_expression,
                              make_expression, parse_units, pi_groups)
else:
    from autofeat_transform import AutoFeatRegressor, AutoFeatClassifier, autofeat_transform
    import selection as selection_module
    from selection import FeatureSelector, _noise_counts
    from expressions import (Expression, _affine_key, construct_features, evaluate_expression,
                             make_expression, parse_units, pi_groups)


class AutoFeatTests(unittest.TestCase):
    def test_symbolic_generation_ratios_and_safe_domains(self):
        frame = pd.DataFrame({"a": [1., 2., 3., 4.], "b": [2., 3., 5., 7.]})
        inputs = [Expression(sp.Symbol(f"x{i}", real=True), "input", base_column=c) for i, c in enumerate(frame)]
        nodes, data, medians, history = construct_features(
            frame, inputs, steps=2, transformations=("reciprocal",), combinations_=("multiply",),
            max_generated=50, max_candidates=100, min_finite_fraction=1.,
            rng=np.random.default_rng(0), include_pi=False)
        ratio = next(node for node in nodes if node.symbolic == inputs[0].symbolic / inputs[1].symbolic)
        np.testing.assert_allclose(data[ratio.name], frame.a / frame.b)
        self.assertEqual([step.get("type", step["step"]) for step in history], ["unary", "binary", "filter"])
        self.assertEqual(len({node.symbolic for node in nodes}), len(nodes))
        reciprocal = make_expression("reciprocal", (inputs[0],), 1)
        values = evaluate_expression(reciprocal, pd.DataFrame({"a": [0., 2.]}), {})
        self.assertTrue(np.isnan(values[0]))
        self.assertEqual(values[1], 0.5)

    def test_nonlinear_regression_and_interpretable_coefficients(self):
        rng = np.random.default_rng(12)
        X = pd.DataFrame({"measurement": rng.uniform(-2, 2, 180)})
        y = pd.Series(3 * X.measurement ** 2 + rng.normal(0, 0.05, len(X)), name="response")
        model = AutoFeatRegressor(feateng_steps=1, transformations=("square",),
            selection_runs=3, noise_features=2, max_features=5, random_state=1).fit(X, y)
        unseen = pd.DataFrame({"measurement": np.linspace(-1.8, 1.8, 60)}, index=np.arange(100, 160))
        truth = 3 * unseen.measurement ** 2
        baseline = Ridge().fit(X, y)
        self.assertGreater(r2_score(truth, model.predict(unseen)), 0.98)
        self.assertGreater(r2_score(truth, model.predict(unseen)), r2_score(truth, baseline.predict(unseen)) + 0.5)
        self.assertEqual(len(model.new_features_), 1)
        self.assertIn("measurement**2", model.feature_formulas_[model.new_features_[0]])
        design = model.transform(unseen)
        np.testing.assert_allclose(model.predict(unseen), design.to_numpy() @ model.coef_ + model.intercept_)
        self.assertEqual(design.index.tolist(), unseen.index.tolist())
        self.assertEqual(design.columns.tolist(), model.get_feature_names_out().tolist())
        self.assertEqual(clone(model).feateng_steps, 1)

    def test_feature_selector_noise_and_chunked_stability(self):
        rng = np.random.default_rng(5)
        X = pd.DataFrame(rng.normal(size=(180, 90)), columns=[f"x{i}" for i in range(90)])
        X["duplicate"] = X.x0
        y = 5 * X.x0 - 3 * X.x1 + rng.normal(0, 0.1, len(X))
        selector = FeatureSelector(selection_runs=3, noise_features=2, max_features=8, random_state=4).fit(X, y)
        self.assertIn("x0", selector.selected_features_)
        self.assertIn("x1", selector.selected_features_)
        self.assertNotIn("duplicate", selector.selected_features_)
        self.assertLess(len(selector.selected_features_), 10)
        self.assertGreater(len(selector.history_[0]["noise_thresholds"]), 1)
        pd.testing.assert_frame_equal(selector.transform(X), selector.transform(X.iloc[::-1]).loc[X.index])

    def test_classifier_uses_interaction_without_inference_fitting(self):
        rng = np.random.default_rng(2)
        X = pd.DataFrame({"a": rng.choice([-1., 1.], 180), "b": rng.choice([-1., 1.], 180)})
        y = pd.Series(np.where(X.a * X.b > 0, "agree", "different"), name="class")
        model = AutoFeatClassifier(feateng_steps=2, transformations=(), combinations=("multiply",),
            selection_runs=2, noise_features=2, cv=2, max_iter=3000).fit(X, y)
        self.assertGreater(model.score(X, y), 0.99)
        self.assertTrue(any("a*b" == model.feature_formulas_[name] for name in model.new_features_))
        probabilities = model.predict_proba(X.iloc[:4])
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        self.assertEqual(model.classes_.tolist(), ["agree", "different"])

    def test_categorical_missing_values_unknown_levels_and_frozen_imputation(self):
        X = pd.DataFrame({"numeric": np.tile([1., 2., np.nan, 4.], 20), "group": ["a", "b"] * 40})
        y = pd.Series(np.tile([1., 4., 3., 6.], 20), name="target")
        original = X.copy(deep=True)
        model = AutoFeatRegressor(feateng_steps=1, transformations=("square",), selection_runs=2,
                                  noise_features=2, max_generated_features=20).fit(X, y)
        unseen = pd.DataFrame({"numeric": [np.nan, 100.], "group": ["unknown", "a"]}, index=[99, 98])
        full = model.transform(unseen)
        alone = model.transform(unseen.iloc[:1])
        pd.testing.assert_frame_equal(full.iloc[:1], alone)
        self.assertTrue(np.isfinite(full.to_numpy()).all())
        np.testing.assert_allclose(full.numeric.iloc[0], 2.)
        pd.testing.assert_frame_equal(X, original)
        with self.assertRaises(ValueError):
            model.transform(unseen.drop(columns="group"))

    def test_multiclass_and_array_helper(self):
        X = np.tile(np.array([[-2.], [0.], [2.]]), (30, 1))
        y = np.tile(np.array(["left", "center", "right"]), 30)
        train, test, model = autofeat_transform(X, y, X[:3], task="classification",
            feateng_steps=1, transformations=("square",), selection_runs=2, noise_features=2, cv=2)
        self.assertEqual(model.predict_proba(X[:3]).shape, (3, 3))
        self.assertEqual(model.predict(X[:3]).tolist(), y[:3].tolist())
        self.assertEqual(list(train.columns), list(test.columns))

    @unittest.skipUnless(importlib.util.find_spec("pint"), "install pint for optional unit checks")
    def test_physical_dimensions_conversion_and_buckingham_groups(self):
        scales, dimensions = parse_units(["distance", "duration", "speed"],
            {"distance": "centimeter", "duration": "second", "speed": "meter / second"})
        self.assertAlmostEqual(scales["distance"], 0.01)
        inputs = [Expression(sp.Symbol(c, real=True), "input", base_column=c, dimension=dimensions[c]) for c in scales]
        self.assertIsNone(make_expression("add", (inputs[0], inputs[1]), 2))
        self.assertIsNone(make_expression("log", (inputs[0],), 1))
        groups = pi_groups(inputs)
        self.assertTrue(groups)
        self.assertTrue(all(not group.dimension for group in groups))
        frame = pd.DataFrame({"distance": [1., 2.], "duration": [2., 2.], "speed": [0.5, 1.]})
        result = evaluate_expression(groups[0], frame, {})
        np.testing.assert_allclose(result, [1., 1.])
        with self.assertRaises(ValueError):
            parse_units(["temperature"], {"temperature": "degC"})
        X = pd.DataFrame({"distance": np.linspace(100., 400., 40)})
        model = AutoFeatRegressor(units={"distance": "centimeter"}, feateng_steps=1,
            transformations=("square",), selection_runs=1, noise_features=1).fit(
                X, pd.Series(X.distance / 100, name="target"))
        np.testing.assert_allclose(model.transform(X).distance, X.distance / 100)
        self.assertEqual(model.input_scales_["distance"], 0.01)

    def test_input_validation_and_constant_fallback(self):
        X = pd.DataFrame({"x": np.ones(40)})
        y = pd.Series(np.arange(40, dtype=float), name="response")
        model = AutoFeatRegressor(feateng_steps=1, transformations=("square",), selection_runs=2,
                                  noise_features=2).fit(X, y)
        self.assertEqual(model.new_features_, [])
        self.assertTrue(np.isfinite(model.predict(X)).all())
        with self.assertRaises(NotFittedError):
            AutoFeatRegressor().predict(X)
        with self.assertRaises(ValueError):
            AutoFeatRegressor().fit(X.assign(response=y), y)
        for kwargs in ({"feateng_steps": 0}, {"transformations": ("invalid",)}, {"max_samples": 2},
                       {"max_gb": 0}, {"solver": "sgd"}, {"validation_fraction": 1.},
                       {"group_by": "x"}, {"group_by": ["missing"]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AutoFeatRegressor(**kwargs).fit(X, y)

    def _inputs(self, frame):
        return [Expression(sp.Symbol(f"x{i}", real=True), "input", base_column=c) for i, c in enumerate(frame)]

    def _construct(self, frame, **kwargs):
        options = dict(steps=2, transformations=(), combinations_=("add", "multiply"), max_generated=100,
                       max_candidates=1000, min_finite_fraction=1., rng=np.random.default_rng(0), include_pi=False)
        options.update(kwargs)
        return construct_features(frame, self._inputs(frame), **options)

    def test_generation_filters_follow_reference_implementation(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"a": rng.uniform(1, 2, 50), "b": rng.uniform(-1, 1, 50),
                              "flag": rng.integers(0, 2, 50).astype(float)})
        nodes, data, _, history = self._construct(frame, steps=1, transformations=("square", "log", "abs"))
        formulas = {str(node.symbolic) for node in nodes}
        self.assertNotIn("x2**2", formulas)      # flag**2 == flag: identical to its parent
        self.assertNotIn("x0**2", formulas)      # a**2 on [1, 2]: |corr| with a >= 0.95
        self.assertIn("x1**2", formulas)         # b**2 on [-1, 1] is new information
        self.assertEqual(history[-1]["step"], "filter")
        self.assertLess(history[-1]["selectable"], history[-1]["generated"])
        # Sums are expandable but never selectable; the final step only multiplies.
        nodes, _, _, history = self._construct(frame[["a", "b"]], steps=2, transformations=("square",),
                                               combinations_=("add", "subtract", "multiply"))
        self.assertFalse(any(isinstance(node.symbolic, sp.Add) for node in nodes))
        centered = pd.DataFrame({"a": rng.uniform(-1, 1, 50), "b": rng.uniform(-1, 1, 50)})
        nodes, _, _, history = self._construct(centered, steps=3, transformations=("square",))
        self.assertTrue(any("(x0 + x1)**2" == str(node.symbolic) for node in nodes))

    def test_domain_guards_skip_overflow_prone_transforms(self):
        # exp on [0, 9.5] is strongly nonlinear (selectable); on [0, 50] it overflows the guard.
        frame = pd.DataFrame({"small": np.linspace(0., 9.5, 20), "large": np.linspace(0., 50., 20)})
        nodes, _, _, _ = self._construct(frame, steps=1, transformations=("exp",))
        formulas = {str(node.symbolic) for node in nodes}
        self.assertIn("exp(x0)", formulas)
        self.assertNotIn("exp(x1)", formulas)

    def test_auto_noise_and_parallel_selection_is_deterministic(self):
        self.assertEqual(_noise_counts(10, "auto"), (10, 5))
        self.assertEqual(_noise_counts(2, "auto"), (2, 3))
        self.assertEqual(_noise_counts(4, 7), (7, 7))
        rng = np.random.default_rng(3)
        X = pd.DataFrame(rng.normal(size=(150, 20)), columns=[f"x{i}" for i in range(20)])
        y = 4 * X.x0 - 2 * X.x1 + rng.normal(0, 0.1, len(X))
        fits = [FeatureSelector(selection_runs=3, n_jobs=n, random_state=1).fit(X, y) for n in (1, 2)]
        self.assertEqual(fits[0].selected_features_, fits[1].selected_features_)
        self.assertEqual(fits[0].selection_counts_, fits[1].selection_counts_)
        self.assertTrue({"x0", "x1"}.issubset(fits[0].selected_features_))

    def test_finds_planted_product_and_sparse_final_model(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({f"x{i}": rng.uniform(0.5, 3, 900) for i in range(5)})
        y = pd.Series(3 * X.x0 * X.x1 + rng.normal(0, 0.1, len(X)), name="y")
        model = AutoFeatRegressor(random_state=0).fit(X.iloc[:600], y.iloc[:600])
        terms = {model.feature_formulas_.get(c, c): w for c, w in zip(model.output_features_, model.coef_)}
        self.assertAlmostEqual(terms["x0*x1"], 3., delta=0.1)
        self.assertGreater(r2_score(y.iloc[600:], model.predict(X.iloc[600:])), 0.999)
        self.assertGreater(sum(abs(w) < 1e-12 for w in model.coef_), 0)  # lasso zeroes unused columns


    def test_noise_columns_are_distinct_and_lars_failure_falls_back(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
        y = pd.Series(2 * X.a + rng.normal(0, 0.1, 200), name="y")
        designs = []
        original = selection_module._importance

        def capture(Z, *args):
            designs.append(Z)
            return original(Z, *args)
        with patch.object(selection_module, "_importance", side_effect=capture):
            FeatureSelector(selection_runs=1, noise_features=9).fit(X, y)
        # 4 real + 9 shuffled (cycled over columns) + 9 Gaussian, all independent.
        widest = max(designs, key=lambda Z: Z.shape[1])
        self.assertEqual(np.linalg.matrix_rank(widest), widest.shape[1])
        with patch.object(selection_module.LassoLarsCV, "fit", side_effect=ValueError("lars")):
            selector = FeatureSelector(selection_runs=1, solver="lars").fit(X, y)
        self.assertIn("a", selector.selected_features_)
        messages = [m for record in selector.history_ for m in record["warnings"]]
        self.assertTrue(any("LassoLarsCV failed" in m for m in messages))

    def test_affine_duplicates_constants_and_step_budget(self):
        x = np.linspace(1., 3., 30)
        self.assertEqual(_affine_key(x), _affine_key(2 * x + 1))
        self.assertEqual(_affine_key(x), _affine_key(-x))
        self.assertNotEqual(_affine_key(x), _affine_key(x ** 2))
        self.assertIsNone(_affine_key(np.ones(30)))
        frame = pd.DataFrame({"a": x, "b": np.sin(x) + 2})
        # log(a**2) == 2 log(a): an affine duplicate under a different formula.
        nodes, _, _, history = self._construct(frame, steps=3, transformations=("log", "square"),
                                               combinations_=("multiply",))
        formulas = {str(node.symbolic) for node in nodes}
        self.assertFalse({"log(x0**2)", "2*log(x0)"}.issubset(formulas))
        self.assertGreater(sum(h.get("duplicate", 0) for h in history), 0)
        wide = pd.DataFrame(np.random.default_rng(0).uniform(1, 2, (40, 6)), columns=list("abcdef"))
        _, _, _, history = self._construct(wide, steps=3, transformations=("log", "sqrt"),
                                           combinations_=("multiply",), max_generated=30)
        steps = [h for h in history if isinstance(h["step"], int)]
        self.assertEqual(steps[0]["allowance"], 10)          # 30 spread over three steps
        self.assertGreater(steps[2]["accepted"], 0)           # the last step is not starved
        X = pd.DataFrame({"a": np.random.default_rng(1).uniform(1, 2, 200)})
        y = pd.Series(X.a ** 2, name="y")
        tiny = AutoFeatRegressor(feateng_steps=1, max_gb=3e-6, selection_runs=1).fit(X, y)
        budget = tiny.generation_history_[-1]
        self.assertEqual(budget["step"], "budget")
        self.assertEqual(budget["memory_cap"], int(3e-6 * 2**30 // (16 * 200)))

    def test_depth_guard_drops_unneeded_complexity(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.uniform(0.5, 3, 800), "b": rng.uniform(0.5, 3, 800)})
        product = AutoFeatRegressor(feateng_steps=2, random_state=0).fit(
            X, pd.Series(X.a * X.b + rng.normal(0, 0.05, 800), name="y"))
        self.assertEqual(product.selected_depth_, 2)
        self.assertIn("a*b", product.model_formula_)
        scores = {record["depth"]: record for record in product.step_scores_}
        self.assertTrue(scores[2]["chosen"])
        self.assertEqual(scores[0]["features"], ["a", "b"])  # plain linear reference
        self.assertLess(scores[2]["holdout_loss"], scores[0]["holdout_loss"])
        # Deeper columns that are pure noise: the one-standard-error rule keeps depth 0.
        noise = pd.DataFrame(rng.normal(size=(800, 4)), columns=[f"n{i}" for i in range(4)])
        design = pd.concat([X, noise], axis=1)
        target = (2 * X.a + rng.normal(0, 1., 800)).to_numpy()
        depth, scores = AutoFeatRegressor()._choose_depth(
            design, target, np.arange(600), np.arange(600, 800), list(design.columns),
            {"a": 0, "b": 0, **{c: 2 for c in noise}}, ["a", "b"])
        self.assertEqual(depth, 0)
        self.assertEqual([r["depth"] for r in scores], [0, 1, 2])
        self.assertGreaterEqual(scores[2]["train_r2"], scores[0]["train_r2"])  # deeper always fits training better
        unguarded = AutoFeatRegressor(feateng_steps=2, validation_fraction=0, random_state=0).fit(
            X, pd.Series(X.a * X.b, name="y"))
        self.assertEqual(unguarded.step_scores_, [])

    def test_l1_classifier_group_aggregates_and_formula(self):
        rng = np.random.default_rng(0)
        # 200 numeric store IDs: too many levels to one-hot, meaningless as a number.
        stores = rng.integers(0, 200, 2000)
        level = rng.normal(size=200) * 2
        X = pd.DataFrame({"store": stores, "price": level[stores] + rng.normal(size=2000)})
        y = pd.Series(3 * level[stores] + rng.normal(0, 0.3, 2000), name="y")
        model = AutoFeatRegressor(feateng_steps=1, transformations=("square",), group_by=["store"],
                                  random_state=0).fit(X, y)
        descriptions = {d["formula"] for d in model.feature_definitions_}
        self.assertIn("mean(price | store)", descriptions)
        self.assertIn("share(store)", descriptions)
        self.assertIn("mean(price | store)", model.model_formula_)
        group_column = next(d["name"] for d in model.feature_definitions_ if d["formula"] == "mean(price | store)")
        unseen = model.transform(pd.DataFrame({"store": [9999], "price": [0.]}))
        self.assertAlmostEqual(unseen[group_column].iloc[0], X.price.mean())
        seen = model.transform(X.iloc[:1])[group_column].iloc[0]
        members = X.price[X.store == X.store.iloc[0]]
        self.assertAlmostEqual(seen, (members.sum() + 10 * X.price.mean()) / (len(members) + 10))
        C = pd.DataFrame({"u": rng.normal(size=400), "v": rng.normal(size=400)})
        labels = pd.Series((C.u * C.v > 0).astype(int), name="label")
        classifier = AutoFeatClassifier(feateng_steps=2, transformations=(), random_state=0).fit(C, labels)
        self.assertEqual(classifier.model_.penalty, "l1")
        self.assertIn("u*v", classifier.model_formula_)


if __name__ == "__main__":
    unittest.main()
