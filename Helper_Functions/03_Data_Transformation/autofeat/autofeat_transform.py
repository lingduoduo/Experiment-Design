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
from sklearn.linear_model import LassoCV, LassoLarsCV, LogisticRegressionCV, RidgeCV
from sklearn.model_selection import train_test_split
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


GROUP_SMOOTHING = 10.0  # Pseudo-rows pulling a group mean toward the global mean.
BYTES_PER_FEATURE_ROW = 16  # Raw and median-filled float64 copies per generated column.


def _categories(frame):
    return frame.astype(object).map(
        lambda value: "[missing]" if pd.isna(value) else json.dumps([type(value).__name__, str(value)]))


def _name(prefix, parts):
    return prefix + hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


class _Preprocessor:
    def fit_transform(self, X, units, max_base_features, group_by=()):
        self.columns_ = tuple(X.columns)
        self.numeric_ = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
        self.categorical_ = [c for c in X if c not in self.numeric_]
        values = X[self.numeric_].astype(float).replace([np.inf, -np.inf], np.nan)
        self.medians_ = values.median().fillna(0.)
        self.scales_, self.dimensions_ = parse_units(self.numeric_, units)
        # Label-free group aggregation: shrunk per-group means of every numeric
        # input (empirical Bayes; unseen groups get the global mean) and the
        # group's training share. Fitted on training predictors only.
        self.group_by_ = tuple(group_by)
        self.group_maps_, self.group_descriptions_ = {}, {}
        filled = values.fillna(self.medians_)
        for group in self.group_by_:
            keys = _categories(X[[group]])[group]
            shares = keys.value_counts(normalize=True)
            name = _name("af_grp_", (group, "share"))
            self.group_maps_[name] = (group, None, shares.to_dict(), 0.)
            self.group_descriptions_[name] = f"share({group})"
            for column in self.numeric_:
                if column == group:
                    continue
                stats = filled[column].groupby(keys).agg(["sum", "count"])
                overall = float(filled[column].mean())
                shrunk = (stats["sum"] + GROUP_SMOOTHING * overall) / (stats["count"] + GROUP_SMOOTHING)
                name = _name("af_grp_", (group, column))
                self.group_maps_[name] = (group, column, shrunk.to_dict(), overall)
                self.group_descriptions_[name] = f"mean({column} | {group})"
                self.dimensions_[name] = self.dimensions_.get(column, ())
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
        if set(self.group_maps_).intersection(self.numeric_):
            raise ValueError("group aggregate name collides with a numeric input")
        count = len(self.numeric_) + len(self.category_names_) + len(self.group_maps_)
        if count > max_base_features:
            raise ValueError("encoded base features exceed max_base_features; reduce categorical cardinality first")
        return self.transform(X)

    def transform(self, X):
        if set(X.columns) != set(self.columns_):
            raise ValueError("predictor columns must match training")
        numeric = X[self.numeric_].astype(float).replace([np.inf, -np.inf], np.nan).fillna(self.medians_)
        unscaled = numeric.copy()
        for column in self.numeric_:
            numeric[column] = numeric[column] * self.scales_[column]
        parts = [numeric]
        if self.encoder_ is not None:
            categories = self.encoder_.transform(_categories(X[self.categorical_]))
            parts.append(pd.DataFrame(categories, columns=self.category_names_, index=X.index))
        if self.group_maps_:
            keys = {group: _categories(X[[group]])[group] for group in self.group_by_}
            aggregates = {}
            for name, (group, column, mapping, default) in self.group_maps_.items():
                scale = 1. if column is None else self.scales_[column]
                aggregates[name] = keys[group].map(mapping).astype(float).fillna(default) * scale
            parts.append(pd.DataFrame(aggregates, index=X.index))
        return pd.concat(parts, axis=1) if len(parts) > 1 else numeric


class _AutoFeatBase(TransformerMixin, BaseEstimator):
    def __init__(self, *, feateng_steps=2, transformations=None, combinations=None,
                 max_generated_features=2000, max_candidates_per_step=5000,
                 max_base_features=200, max_samples=2000, min_finite_fraction=0.95,
                 selection_runs=5, noise_features="auto", min_frequency=0.5,
                 correlation_threshold=0.9, parent_correlation=0.95, max_features=30, cv=3,
                 max_iter=2000, units=None, random_state=0, n_jobs=1, max_gb=1.0,
                 solver="cd", validation_fraction=0.2, group_by=None):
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
        self.max_gb = max_gb
        self.solver = solver
        self.validation_fraction = validation_fraction
        self.group_by = group_by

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
        if (isinstance(self.max_gb, bool) or not isinstance(self.max_gb, (int, float))
                or not np.isfinite(self.max_gb) or self.max_gb <= 0):
            raise ValueError("max_gb must be a positive number")
        if self.solver not in {"cd", "lars"}:
            raise ValueError("solver must be 'cd' or 'lars'")
        if (isinstance(self.validation_fraction, bool) or not isinstance(self.validation_fraction, (int, float))
                or not 0 <= self.validation_fraction < 1):
            raise ValueError("validation_fraction must be in [0, 1)")
        group_by = () if self.group_by is None else tuple(self.group_by)
        if isinstance(self.group_by, str) or len(set(group_by)) != len(group_by) or \
                not set(group_by).issubset(frame.columns):
            raise ValueError("group_by must be a sequence of unique predictor column names")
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
        base = processor.fit_transform(frame, self.units, self.max_base_features, group_by)
        names = {**processor.category_descriptions_, **processor.group_descriptions_}
        inputs = [Expression(sp.Symbol(f"x{i}", real=True), "input", base_column=column,
                             dimension=processor.dimensions_.get(column, ())) for i, column in enumerate(base)]
        # Memory budget (the reference max_gb): each generated column keeps a raw
        # and a median-filled float64 copy of the sampled rows.
        memory_cap = int(self.max_gb * 2**30 // (BYTES_PER_FEATURE_ROW * len(rows)))
        budget = max(1, min(self.max_generated_features, memory_cap))
        features, pool, medians, generation_history = construct_features(
            base.iloc[rows], inputs, steps=self.feateng_steps,
            transformations=transformations, combinations_=combinations_,
            max_generated=budget, max_candidates=self.max_candidates_per_step,
            min_finite_fraction=self.min_finite_fraction, rng=rng, include_pi=bool(self.units),
            parent_correlation=self.parent_correlation, original_correlation=self.correlation_threshold)
        generation_history.append({"step": "budget", "max_generated": budget, "memory_cap": memory_cap})
        # Hold out rows from target-driven selection to choose the expansion depth.
        fit_positions, holdout_positions = self._holdout(values[rows], rng)
        selector = FeatureSelector(task=self._task, selection_runs=self.selection_runs,
            noise_features=self.noise_features, min_frequency=self.min_frequency,
            correlation_threshold=self.correlation_threshold, max_features=self.max_features,
            cv=self.cv, max_iter=self.max_iter, random_state=self.random_state, n_jobs=self.n_jobs,
            solver=self.solver)
        selector.fit(pool.iloc[fit_positions], values[rows][fit_positions])
        selected = set(selector.selected_features_)
        steps = {node.name: node.step for node in features}
        self.preprocessor_ = processor
        self.generated_medians_ = medians
        self.new_expressions_ = tuple(node for node in features
                                      if node.operation != "input" and node.name in selected)
        design_all = self._transform(frame)
        depth, self.step_scores_ = self._choose_depth(
            design_all.iloc[rows], values[rows], fit_positions, holdout_positions,
            [c for c in design_all if c in selected], steps, list(base.columns))
        new = [node for node in self.new_expressions_ if node.step <= depth]
        kept = {c for c in selected if steps[c] <= depth}
        self.new_expressions_ = tuple(new)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        design = self._transform(frame)
        # Preserve augmented outputs for downstream users, but train the head
        # only on sparse-selected columns. Fall back to encoded originals when
        # noise filtering selects no features at all.
        active = [column for column in design if column in kept] or list(base.columns)
        scaler = StandardScaler()
        scaled = scaler.fit_transform(design.loc[:, active])
        model = self._fit_head(scaled, values, scaler.var_)
        if self._task == "classification":
            self.classes_ = label_encoder.classes_
        self.model_, self.scaler_ = model, scaler
        self.selected_depth_ = depth
        self.model_features_ = tuple(active)
        self.output_features_ = tuple(design.columns)
        self.selected_features_ = [c for c in selector.selected_features_ if c in kept]
        self.new_features_ = [node.name for node in new]
        self.selector_ = selector
        self.generation_history_ = generation_history
        self.feature_pool_ = tuple(features)
        display = {node.symbolic: sp.Symbol(names.get(node.name, node.name)) for node in inputs}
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
        symbols = {node.name: node.symbolic.xreplace(display) for node in features}
        self.model_formula_ = self._formula(active, active_coefficients, symbols)
        return self

    def _holdout(self, target, rng):
        positions = np.arange(len(target))
        if not self.validation_fraction:
            return positions, positions[:0]
        stratify = target if self._task == "classification" else None
        try:
            fit, holdout = train_test_split(positions, test_size=self.validation_fraction,
                                            stratify=stratify, random_state=int(rng.integers(2**31 - 1)))
        except ValueError:  # Too few rows (per class) to hold any out.
            return positions, positions[:0]
        if self._task == "classification" and np.bincount(target[fit]).min() < 2:
            return positions, positions[:0]
        return np.sort(fit), np.sort(holdout)

    def _fit_head(self, scaled, values, variances):
        if self._task == "regression":
            # The paper's final model is a cross-validated sparse lasso, which
            # keeps the formula short. Features are standardized for conditioning;
            # coefficients are mapped back to the original feature scales.
            if np.all(variances <= 1e-24):  # constant design: no lasso path; intercept only
                return RidgeCV().fit(scaled, values)
            folds = min(self.cv, len(values))
            if self.solver == "cd":
                return LassoCV(cv=folds, max_iter=self.max_iter, n_alphas=30,
                               random_state=self.random_state).fit(scaled, values)
            try:
                return LassoLarsCV(cv=folds, max_iter=self.max_iter).fit(scaled, values)
            except (ValueError, np.linalg.LinAlgError):
                return LassoCV(cv=folds, max_iter=self.max_iter, n_alphas=30,
                               random_state=self.random_state).fit(scaled, values)
        folds = min(self.cv, int(np.bincount(values).min()))
        if folds < 2:
            raise ValueError("classification needs at least two training examples per class")
        # L1 logistic regression, as in the paper: the coefficients are the explanation.
        # liblinear is fast for binary tasks; saga keeps multiclass multinomial.
        solver = "liblinear" if len(np.unique(values)) == 2 else "saga"
        return LogisticRegressionCV(Cs=[0.1, 1., 10.], cv=folds, penalty="l1", solver=solver,
            max_iter=self.max_iter, scoring="neg_log_loss",
            random_state=self.random_state).fit(scaled, values)

    def _row_losses(self, model, scaled, values):
        if self._task == "regression":
            return (values - model.predict(scaled)) ** 2
        probabilities = np.clip(model.predict_proba(scaled), 1e-15, 1)
        return -np.log(probabilities[np.arange(len(values)), values])

    def _choose_depth(self, design, values, fit, holdout, selected, steps, originals):
        """Pick the shallowest expansion depth whose holdout loss is within one
        paired standard error of the best depth (the one-standard-error rule).

        Selection never saw the holdout rows, so this measures what deeper,
        more complex features actually add out of sample. The paper reports a
        widening train/test gap at three steps; this guard drops deeper
        features unless they pay for themselves. Depth 0 without selected
        inputs is the plain linear model on all encoded inputs, which is also
        the final model's fallback.
        """
        top = max([steps[c] for c in selected], default=0)
        if not len(holdout) or not selected:
            return top, []
        scores, losses = [], {}
        for depth in range(top + 1):
            active = [c for c in selected if steps[c] <= depth] or (originals if depth == 0 else [])
            if not active or (scores and active == scores[-1]["features"]):
                if scores:
                    scores.append(dict(scores[-1], depth=depth))
                    losses[depth] = losses[depth - 1]
                continue
            scaler = StandardScaler().fit(design.iloc[fit][active])
            try:
                model = self._fit_head(scaler.transform(design.iloc[fit][active]), values[fit], scaler.var_)
            except ValueError:
                continue
            train = self._row_losses(model, scaler.transform(design.iloc[fit][active]), values[fit])
            held = self._row_losses(model, scaler.transform(design.iloc[holdout][active]), values[holdout])
            record = {"depth": depth, "features": active, "train_loss": float(train.mean()),
                      "holdout_loss": float(held.mean())}
            if self._task == "regression":
                record["train_r2"] = float(1 - train.mean() / np.var(values[fit]))
                record["holdout_r2"] = float(1 - held.mean() / np.var(values[holdout]))
            scores.append(record)
            losses[depth] = held
        if not losses:
            return top, scores
        best = min(losses, key=lambda d: (losses[d].mean(), d))
        chosen = best
        for depth in sorted(losses):
            difference = losses[depth] - losses[best]
            error = difference.std(ddof=1) / np.sqrt(len(difference)) if len(difference) > 1 else 0.
            if difference.mean() <= error:
                chosen = depth
                break
        for record in scores:
            record["chosen"] = record["depth"] == chosen
        return chosen, scores

    def _formula(self, active, coefficients, symbols):
        """sympy-simplified linear model on original feature scales (4 significant digits)."""
        def build(weights, intercept):
            terms = [sp.Float(float(f"{intercept:.4g}"))]
            for column, weight in zip(active, weights):
                if abs(weight) > 1e-12:
                    terms.append(sp.Float(float(f"{weight:.4g}")) * sp.simplify(symbols[column]))
            return str(sp.Add(*terms))
        intercepts = np.atleast_1d(self.intercept_)
        if coefficients.ndim == 1:
            return build(coefficients, float(intercepts[0]))
        return {str(label): build(row, float(b)) for label, row, b in zip(self.classes_, coefficients, intercepts)} \
            if len(coefficients) > 1 else build(coefficients[0], float(intercepts[0]))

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
