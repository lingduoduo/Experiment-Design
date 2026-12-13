"""Offline tests for symbolic generation, noise selection, and linear prediction."""
import importlib.util
import unittest

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

if __package__:
    from .autofeat_transform import AutoFeatRegressor, AutoFeatClassifier, autofeat_transform
    from .selection import FeatureSelector, _noise_counts
    from .expressions import (Expression, construct_features, evaluate_expression,
                              make_expression, parse_units, pi_groups)
else:
    from autofeat_transform import AutoFeatRegressor, AutoFeatClassifier, autofeat_transform
    from selection import FeatureSelector, _noise_counts
    from expressions import (Expression, construct_features, evaluate_expression,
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
        for kwargs in ({"feateng_steps": 0}, {"transformations": ("invalid",)}, {"max_samples": 2}):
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


if __name__ == "__main__":
    unittest.main()
