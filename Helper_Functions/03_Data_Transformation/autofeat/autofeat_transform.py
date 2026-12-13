"""Interpretable nonlinear feature engineering inspired by autofeat.

Horn, Pack & Rieger: https://arxiv.org/abs/1901.07329.
Independent implementation: symbolic expansion, noise-filtered sparse selection,
optional dimensional constraints/Buckingham pi groups, and linear prediction.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.linear_model import LassoLarsCV, LogisticRegressionCV, RidgeCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

if __package__:
    from .expressions import (COMBINATIONS, TRANSFORMATIONS, SUPPORTED_TRANSFORMATIONS,
        Expression, construct_features, evaluate_expression, parse_units)
    from .selection import FeatureSelector, subsample
else:
    from expressions import (COMBINATIONS, TRANSFORMATIONS, SUPPORTED_TRANSFORMATIONS,
        Expression, construct_features, evaluate_expression, parse_units)
    from selection import FeatureSelector, subsample


def _frame(X):
    if isinstance(X, pd.DataFrame):
        result = X.copy(deep=True)
    else:
        values = np.asarray(X)
        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional table")
        result = pd.DataFrame(values, columns=[f"x{i}" for i in range(values.shape[1])])
    if result.empty or not result.columns.is_unique or not all(isinstance(c, str) for c in result):
        raise ValueError("X must contain rows and unique string column names")
    return result


def _categories(frame):
    return frame.astype(object).map(
        lambda value: "[missing]" if pd.isna(value) else json.dumps([type(value).__name__, str(value)]))


class _Preprocessor:
    def fit_transform(self, X, units, max_base_features):
        self.columns_ = tuple(X.columns)
        self.numeric_ = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
        self.categorical_ = [c for c in X if c not in self.numeric_]
        values = X[self.numeric_].astype(float).replace([np.inf, -np.inf], np.nan)
        self.medians_ = values.median().fillna(0.)
        self.scales_, self.dimensions_ = parse_units(self.numeric_, units)
        self.category_names_, self.category_descriptions_ = [], {}
        self.encoder_ = None
        if self.categorical_:
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=float)
            self.encoder_.fit(_categories(X[self.categorical_]))
            for column, categories in zip(self.categorical_, self.encoder_.categories_):
                for category in categories:
                    name = "af_cat_" + hashlib.sha256(repr((column, category)).encode()).hexdigest()[:16]
                    if name in self.numeric_:
                        raise ValueError("encoded category name collides with a numeric input")
                    self.category_names_.append(name)
                    self.category_descriptions_[name] = f"indicator({column} == {category})"
        count = len(self.numeric_) + len(self.category_names_)
        if count > max_base_features:
            raise ValueError("encoded base features exceed max_base_features; reduce categorical cardinality first")
        return self.transform(X)

    def transform(self, X):
        if set(X.columns) != set(self.columns_):
            raise ValueError("predictor columns must match training")
        numeric = X[self.numeric_].astype(float).replace([np.inf, -np.inf], np.nan).fillna(self.medians_)
        for column in self.numeric_:
            numeric[column] = numeric[column] * self.scales_[column]
        if self.encoder_ is None:
            return numeric
        categories = self.encoder_.transform(_categories(X[self.categorical_]))
        return pd.concat([numeric, pd.DataFrame(categories, columns=self.category_names_, index=X.index)], axis=1)


class _AutoFeatBase(TransformerMixin, BaseEstimator):
    def __init__(self, *, feateng_steps=2, transformations=None, combinations=None,
                 max_generated_features=300, max_candidates_per_step=2000,
                 max_base_features=200, max_samples=2000, min_finite_fraction=0.95,
                 selection_runs=5, noise_features="auto", min_frequency=0.5,
                 correlation_threshold=0.9, parent_correlation=0.95, max_features=30, cv=3,
                 max_iter=2000, units=None, random_state=0, n_jobs=1):
        self.feateng_steps = feateng_steps
        self.transformations = transformations
        self.combinations = combinations
        self.max_generated_features = max_generated_features
        self.max_candidates_per_step = max_candidates_per_step
        self.max_base_features = max_base_features
        self.max_samples = max_samples
        self.min_finite_fraction = min_finite_fraction
        self.selection_runs = selection_runs
        self.noise_features = noise_features
        self.min_frequency = min_frequency
        self.correlation_threshold = correlation_threshold
        self.parent_correlation = parent_correlation
        self.max_features = max_features
        self.cv = cv
        self.max_iter = max_iter
        self.units = units
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        frame = _frame(X)
        target = np.asarray(y)
        if target.ndim != 1 or len(target) != len(frame) or pd.isna(target).any():
            raise ValueError("target must be one-dimensional, nonmissing, and match predictor rows")
        if isinstance(y, pd.Series):
            if not y.index.equals(frame.index):
                raise ValueError("target Series index must match predictors")
            if y.name in frame.columns:
                raise ValueError("remove the named target from predictors")
        for name in ("feateng_steps", "max_generated_features", "max_candidates_per_step", "max_base_features",
                     "selection_runs", "max_features", "cv", "max_iter", "n_jobs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.cv < 2:
            raise ValueError("cv must be at least two")
        if self.max_samples is not None and (type(self.max_samples) is not int or self.max_samples < 6):
            raise ValueError("max_samples must be None or an integer of at least six")
        if self.noise_features != "auto" and (type(self.noise_features) is not int or self.noise_features < 1):
            raise ValueError("noise_features must be 'auto' or a positive integer")
        for name in ("min_finite_fraction", "min_frequency", "correlation_threshold", "parent_correlation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        transformations = TRANSFORMATIONS if self.transformations is None else tuple(self.transformations)
        combinations_ = ("add", "subtract", "multiply") if self.combinations is None else tuple(self.combinations)
        if len(set(transformations)) != len(transformations) or not set(transformations).issubset(SUPPORTED_TRANSFORMATIONS):
            raise ValueError("unsupported or duplicate transformations")
        if len(set(combinations_)) != len(combinations_) or not set(combinations_).issubset(COMBINATIONS):
            raise ValueError("unsupported or duplicate combinations")
        if not transformations and not combinations_:
            raise ValueError("provide transformations or combinations")
        if self._task == "classification":
            label_encoder = LabelEncoder().fit(target)
            values = label_encoder.transform(target)
            if len(label_encoder.classes_) < 2:
                raise ValueError("classification requires at least two classes")
        else:
            values = np.asarray(target, dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("regression target must be finite")
        rng = np.random.default_rng(self.random_state)
        rows = subsample(values, min(len(frame), self.max_samples or len(frame)), self._task, rng)
        processor = _Preprocessor()
        base = processor.fit_transform(frame, self.units, self.max_base_features)
        inputs = [Expression(sp.Symbol(f"x{i}", real=True), "input", base_column=column,
                             dimension=processor.dimensions_.get(column, ())) for i, column in enumerate(base)]
        features, pool, medians, generation_history = construct_features(
            base.iloc[rows], inputs, steps=self.feateng_steps,
            transformations=transformations, combinations_=combinations_,
            max_generated=self.max_generated_features, max_candidates=self.max_candidates_per_step,
            min_finite_fraction=self.min_finite_fraction, rng=rng, include_pi=bool(self.units),
            parent_correlation=self.parent_correlation, original_correlation=self.correlation_threshold)
        selector = FeatureSelector(task=self._task, selection_runs=self.selection_runs,
            noise_features=self.noise_features, min_frequency=self.min_frequency,
            correlation_threshold=self.correlation_threshold, max_features=self.max_features,
            cv=self.cv, max_iter=self.max_iter, random_state=self.random_state, n_jobs=self.n_jobs)
        selector.fit(pool, values[rows])
        selected = set(selector.selected_features_)
        new = [node for node in features if node.operation != "input" and node.name in selected]
        self.preprocessor_ = processor
        self.new_expressions_ = tuple(new)
        self.generated_medians_ = medians
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        design = self._transform(frame)
        # Preserve augmented outputs for downstream users, but train the head
        # only on sparse-selected columns. Fall back to encoded originals when
        # noise filtering selects no features at all.
        active = [column for column in design if column in selected] or list(base.columns)
        scaler = StandardScaler()
        scaled = scaler.fit_transform(design.loc[:, active])
        if self._task == "regression":
            # The paper's final model: cross-validated LARS lasso, which keeps the
            # formula sparse. Features are standardized for conditioning; the
            # coefficients are mapped back to the original feature scales below.
            if np.all(scaler.var_ <= 1e-24):  # constant design: LARS has no path; intercept only
                model = RidgeCV().fit(scaled, values)
            else:
                model = LassoLarsCV(cv=min(self.cv, len(values)), max_iter=self.max_iter).fit(scaled, values)
        else:
            folds = min(self.cv, int(np.bincount(values).min()))
            if folds < 2:
                raise ValueError("classification needs at least two training examples per class")
            model = LogisticRegressionCV(Cs=[0.1, 1., 10.], cv=folds, solver="lbfgs",
                max_iter=self.max_iter, scoring="neg_log_loss", random_state=self.random_state).fit(scaled, values)
            self.classes_ = label_encoder.classes_
        self.model_, self.scaler_ = model, scaler
        self.model_features_ = tuple(active)
        self.output_features_ = tuple(design.columns)
        self.selected_features_ = selector.selected_features_
        self.new_features_ = [node.name for node in new]
        self.selector_ = selector
        self.generation_history_ = generation_history
        self.feature_pool_ = tuple(features)
        display = {node.symbolic: sp.Symbol(processor.category_descriptions_.get(node.name, node.name)) for node in inputs}
        self.feature_formulas_ = {node.name: str(node.symbolic.xreplace(display)) for node in features}
        self.feature_definitions_ = [{"name": node.name, "formula": self.feature_formulas_[node.name],
            "dimension": {key: str(power) for key, power in node.dimension}, "step": node.step}
            for node in inputs + new]
        self.input_scales_ = dict(processor.scales_)
        active_coefficients = np.asarray(model.coef_) / scaler.scale_
        self.intercept_ = np.asarray(model.intercept_) - active_coefficients @ scaler.mean_
        self.coef_ = np.zeros(active_coefficients.shape[:-1] + (len(design.columns),))
        positions = [design.columns.get_loc(column) for column in active]
        self.coef_[..., positions] = active_coefficients
        return self

    def _transform(self, frame):
        base = self.preprocessor_.transform(frame)
        cache = {}
        generated = {}
        for node in self.new_expressions_:
            values = evaluate_expression(node, base, cache)
            generated[node.name] = np.where(np.isfinite(values), values, self.generated_medians_[node.name])
        return pd.concat([base, pd.DataFrame(generated, index=frame.index)], axis=1)

    def transform(self, X):
        check_is_fitted(self, "model_")
        return self._transform(_frame(X))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "model_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("input_features must match training columns")
        return np.asarray(self.output_features_, dtype=object)

    def predict(self, X):
        design = self.transform(X)
        values = self.model_.predict(self.scaler_.transform(design.loc[:, list(self.model_features_)]))
        return self.classes_[values.astype(int)] if self._task == "classification" else values


class AutoFeatRegressor(RegressorMixin, _AutoFeatBase):
    """Sparse-selected nonlinear features followed by a sparse LassoLarsCV model."""
    _task = "regression"


class AutoFeatClassifier(ClassifierMixin, _AutoFeatBase):
    """Sparse-selected nonlinear features followed by logistic classification."""
    _task = "classification"

    def predict_proba(self, X):
        design = self.transform(X)
        return self.model_.predict_proba(self.scaler_.transform(design.loc[:, list(self.model_features_)]))


def autofeat_transform(X_train, y_train, X_test=None, *, task="regression", **kwargs):
    """Return (engineered training features, optional test features, fitted model)."""
    if task not in {"regression", "classification"}:
        raise ValueError("task must be regression or classification")
    cls = AutoFeatRegressor if task == "regression" else AutoFeatClassifier
    model = cls(**kwargs).fit(X_train, y_train)
    return model.transform(X_train), None if X_test is None else model.transform(X_test), model
