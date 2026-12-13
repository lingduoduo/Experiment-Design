"""OpenFE-inspired expand/reduce feature generation with real FeatureBoost.

Reference: Zhang et al., ICML 2023, https://arxiv.org/abs/2211.12507.
Independent implementation: training-fitted inductive operators, bounded candidate
sampling, successive pruning, and joint gain attribution. No LLM or API required.
"""
from __future__ import annotations

import hashlib
import numbers

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

if __package__:
    from .operators import (ALL_OPERATORS, FeatureEvaluator, FeatureNode, bounded_candidates,
                            generate_candidates, leaves, ordinal_views, text_columns)
    from .screening import gradients, newton_gain
    from .feature_boost import (MatrixEncoder, cross_fitted_margins, feature_boost, objective_loss,
                                parameters, raw_predict, row_losses, train_model)
else:
    from operators import (ALL_OPERATORS, FeatureEvaluator, FeatureNode, bounded_candidates,
                           generate_candidates, leaves, ordinal_views, text_columns)
    from screening import gradients, newton_gain
    from feature_boost import (MatrixEncoder, cross_fitted_margins, feature_boost, objective_loss,
                               parameters, raw_predict, row_losses, train_model)

# Smallest training block used by the first successive-halving stage.
MIN_BLOCK_ROWS = 100
# Quantile bins per numeric candidate in the Newton screen.
SCREEN_BINS = 32


def _frame(X):
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if not all(isinstance(c, str) for c in X):
        raise ValueError("column names must be strings")


def _target(X, y):
    values = np.asarray(y)
    if values.ndim != 1 or len(values) != len(X) or pd.isna(values).any():
        raise ValueError("target must be nonmissing, one-dimensional, and match predictor rows")
    if isinstance(y, pd.Series):
        if not y.index.equals(X.index):
            raise ValueError("target Series index must match X")
        if y.name in X.columns:
            raise ValueError("remove the named target from predictors")
    return values


def _sample_order(y, task, rng):
    """Nested sample prefixes; include every training class in every budget."""
    if task == "regression":
        return rng.permutation(len(y)), 2
    mandatory = [int(rng.choice(np.flatnonzero(y == c))) for c in np.unique(y)]
    remaining = np.setdiff1d(np.arange(len(y)), mandatory)
    rng.shuffle(remaining)
    return np.concatenate([mandatory, remaining]).astype(int), max(2, len(mandatory))


def _deduplication_key(train, valid):
    values = pd.concat([train, valid], ignore_index=True)
    hashed = pd.util.hash_pandas_object(values, index=False).to_numpy().tobytes()
    return hashlib.sha256(hashed).digest()


def _score_prepared(index, key, train, valid, args):
    try:
        delta, _ = feature_boost(train, valid, *args)
        return index, ("ok", key, delta)
    except (ValueError, TypeError, ArithmeticError) as exc:
        return index, ("error", None, f"{type(exc).__name__}: {exc}")


def _confirmation_split(y, task, size, random_state):
    """Disjoint selection/confirmation validation rows (same rows when size == 0).

    Screening, halving, and attribution read only the selection rows; greedy
    acceptance and the reported loss read only the confirmation rows, so the
    search cannot keep tuning against the rows that certify its result.
    """
    rows = np.arange(len(y))
    if size == 0:
        return rows, rows
    if len(y) < 4:
        raise ValueError("confirmation_size > 0 needs at least four validation rows")
    try:
        select, confirm = train_test_split(rows, test_size=size, random_state=random_state,
                                           stratify=y if task == "classification" else None)
    except ValueError:  # A class too small to stratify.
        select, confirm = train_test_split(rows, test_size=size, random_state=random_state)
    return np.sort(select), np.sort(confirm)


def _newton_screen(nodes, train, valid, y_train, y_valid, margins_train, margins_valid,
                   task, n_classes, keep, batch_size, options):
    """Rank a large pool with one retrain-free Newton step per candidate."""
    g, h = gradients(y_train, margins_train, task, n_classes)
    seen, scores, errors = set(), [], []
    duplicates = constants = 0
    for index, column_train, column_valid, error in _prepared_columns(
            nodes, train, valid, batch_size, options):
        if error is not None:
            errors.append({"formula": nodes[index].formula, "error": error})
            continue
        values_train, values_valid = column_train.iloc[:, 0], column_valid.iloc[:, 0]
        if values_train.nunique(dropna=False) <= 1:
            constants += 1
            continue
        key = _deduplication_key(values_train, values_valid)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        try:
            delta = newton_gain(values_train, values_valid, g, h, y_valid, margins_valid, task,
                                n_classes, SCREEN_BINS, options["min_group_size"])
        except (ValueError, TypeError, ArithmeticError) as exc:
            errors.append({"formula": nodes[index].formula, "error": f"{type(exc).__name__}: {exc}"})
            continue
        scores.append((nodes[index], delta))
    scores.sort(key=lambda item: (-item[1], item[0].formula))
    kept = scores[:keep]
    report = {"pool": len(nodes), "evaluated": len(scores), "duplicates": duplicates,
              "constants": constants, "errors": errors, "kept": len(kept),
              "positive": sum(delta > 0 for _, delta in scores),
              "scores": [{"formula": node.formula, "loss_reduction": delta} for node, delta in kept]}
    return [node for node, _ in kept], report


def _prepared_columns(nodes, train, valid, batch_size, options=None):
    """Share DAG operands within bounded batches; isolate any invalid trees."""
    options = options or {}
    for start in range(0, len(nodes), batch_size):
        batch = nodes[start:start + batch_size]
        try:
            evaluator = FeatureEvaluator(batch, **options)
            fitted = evaluator.fit_transform(train)
            transformed = evaluator.transform(valid)
        except (ValueError, TypeError, ArithmeticError):
            # A bad tree must not discard other candidates in its batch.
            for index, node in enumerate(batch, start):
                try:
                    evaluator = FeatureEvaluator([node], **options)
                    fitted_one = evaluator.fit_transform(train)
                    transformed_one = evaluator.transform(valid)
                    yield index, fitted_one, transformed_one, None
                except (ValueError, TypeError, ArithmeticError) as exc:
                    yield index, None, None, f"{type(exc).__name__}: {exc}"
        else:
            for offset in range(len(batch)):
                yield start + offset, fitted.iloc[:, [offset]], transformed.iloc[:, [offset]], None


def _map_candidates(nodes, n_jobs, train, valid, *args, batch_size=32, options=None):
    """Prepare/deduplicate in order, then fit only unique nonconstant candidates.

    A serial producer shares DAG computations and assigns deterministic duplicate
    representatives. Threaded consumers fit single-threaded LightGBM models.
    Joblib predispatch bounds outstanding column batches; the complete candidate
    matrix is never materialized. All return slots preserve enumeration order.
    """
    outcomes = [None] * len(nodes)
    seen = set()

    def prepared():
        for index, column_train, column_valid, error in _prepared_columns(
                nodes, train, valid, batch_size, options):
            if error is not None:
                outcomes[index] = ("error", None, error)
            elif column_train.iloc[:, 0].nunique(dropna=False) <= 1:
                outcomes[index] = ("constant", None, None)
            else:
                key = _deduplication_key(column_train.iloc[:, 0], column_valid.iloc[:, 0])
                if key in seen:
                    outcomes[index] = ("duplicate", key, None)
                else:
                    seen.add(key)
                    yield index, key, column_train, column_valid

    if n_jobs == 1:
        scored = (_score_prepared(*item, args) for item in prepared())
        for index, outcome in scored:
            outcomes[index] = outcome
    else:
        scored = Parallel(n_jobs=n_jobs, prefer="threads", pre_dispatch=2 * n_jobs, batch_size=1)(
            delayed(_score_prepared)(*item, args) for item in prepared())
        for index, outcome in scored:
            outcomes[index] = outcome
    return outcomes


class OpenFETransformer(TransformerMixin, BaseEstimator):
    """Generate feature trees, prune with FeatureBoost, and replay selected trees.

    Supports classification (binary/multiclass) and regression. Validation rows
    are split into selection rows (screening, halving, attribution) and
    confirmation rows (acceptance, reported losses); ``confirmation_size=0``
    shares them. Baseline margins for training rows are cross-fitted over
    ``n_folds`` (1 = in-sample). Pools larger than ``screen_candidates`` are first
    ranked by a retrain-free Newton step on the baseline margins; survivors go
    through LightGBM successive halving (``pruning_rounds=None`` adapts the
    rounds). Candidates are scored in ``n_jobs`` threads with single-threaded
    LightGBM, so scores do not depend on ``n_jobs``. Shortlisted features are
    confirmed greedily: each is kept only if the paired confirmation-loss
    reduction exceeds ``min_improvement`` and ``confirmation_z`` standard errors.
    Group statistics pool groups smaller than ``min_group_size`` and shrink the
    rest by ``group_smoothing``. Free-text columns (``text_features``) get only
    text operators and stay out of the baseline matrix. All statistical operators
    are refitted on the complete training set after selection, then frozen for
    test batches. transform preserves original columns by default. Numeric
    columns with fewer than 100 distinct training values are also offered as
    categorical ordinal views; set ordinal_features=() to disable inference.
    """
    def __init__(self, *, task="classification", n_features=10, max_order=1,
                 features_per_order=5, max_candidates=10000, operators=None,
                 pruning_rounds=None, validation_size=0.25, baseline_rounds=100,
                 feature_boost_rounds=100, early_stopping_rounds=5, min_improvement=0.0,
                 baseline_params=None, boosting_params=None, keep_original=True,
                 random_state=0, n_jobs=1, n_folds=5, candidate_batch_size=32,
                 ordinal_features=None, screen_candidates=200, confirmation_size=0.5,
                 min_group_size=5, group_smoothing=10.0, text_features=None,
                 confirmation_z=1.0):
        self.task = task
        self.n_features = n_features
        self.max_order = max_order
        self.features_per_order = features_per_order
        self.max_candidates = max_candidates
        self.operators = operators
        self.pruning_rounds = pruning_rounds
        self.validation_size = validation_size
        self.baseline_rounds = baseline_rounds
        self.feature_boost_rounds = feature_boost_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.min_improvement = min_improvement
        self.baseline_params = baseline_params
        self.boosting_params = boosting_params
        self.keep_original = keep_original
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.n_folds = n_folds
        self.candidate_batch_size = candidate_batch_size
        self.ordinal_features = ordinal_features
        self.screen_candidates = screen_candidates
        self.confirmation_size = confirmation_size
        self.min_group_size = min_group_size
        self.group_smoothing = group_smoothing
        self.text_features = text_features
        self.confirmation_z = confirmation_z

    def fit(self, X, y, *, X_valid=None, y_valid=None):
        _frame(X)
        target = _target(X, y)
        if self.task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        for name in ("n_features", "max_order", "features_per_order", "max_candidates",
                     "baseline_rounds", "feature_boost_rounds", "n_jobs",
                     "n_folds", "candidate_batch_size", "min_group_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("pruning_rounds", "screen_candidates"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be None or a positive integer")
        if (isinstance(self.confirmation_size, bool) or not isinstance(self.confirmation_size, numbers.Real)
                or not 0 <= self.confirmation_size < 1):
            raise ValueError("confirmation_size must be in [0, 1)")
        if (isinstance(self.group_smoothing, bool) or not isinstance(self.group_smoothing, numbers.Real)
                or not np.isfinite(self.group_smoothing) or self.group_smoothing < 0):
            raise ValueError("group_smoothing must be finite and nonnegative")
        if (isinstance(self.confirmation_z, bool) or not isinstance(self.confirmation_z, numbers.Real)
                or not np.isfinite(self.confirmation_z) or self.confirmation_z < 0):
            raise ValueError("confirmation_z must be finite and nonnegative")
        if self.early_stopping_rounds is not None and (
                type(self.early_stopping_rounds) is not int or self.early_stopping_rounds < 1):
            raise ValueError("early_stopping_rounds must be None or a positive integer")
        if not isinstance(self.keep_original, bool):
            raise ValueError("keep_original must be boolean")
        if (isinstance(self.min_improvement, bool) or not isinstance(self.min_improvement, numbers.Real)
                or not np.isfinite(self.min_improvement) or self.min_improvement < 0):
            raise ValueError("min_improvement must be finite and nonnegative")
        for name in ("baseline_params", "boosting_params"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), dict):
                raise TypeError(f"{name} must be a dictionary")
        operators = ALL_OPERATORS if self.operators is None else tuple(self.operators)
        if not operators or len(set(operators)) != len(operators) or not set(operators).issubset(ALL_OPERATORS):
            raise ValueError("operators must be a nonempty sequence of unique supported names")
        if (X_valid is None) != (y_valid is None):
            raise ValueError("provide both X_valid and y_valid")
        if self.task == "classification":
            label_encoder = LabelEncoder().fit(target)
            labels = label_encoder.transform(target)
            n_classes = len(label_encoder.classes_)
            if n_classes < 2:
                raise ValueError("classification needs at least two classes")
        else:
            if not pd.api.types.is_numeric_dtype(target) or not np.isfinite(target).all():
                raise ValueError("regression targets must be finite numeric values")
            labels, n_classes = target.astype(float), 0
        if X_valid is None:
            tr, va = train_test_split(np.arange(len(X)), test_size=self.validation_size,
                stratify=labels if self.task == "classification" else None, random_state=self.random_state)
            train, valid, y_train, y_validation = X.iloc[tr], X.iloc[va], labels[tr], labels[va]
        else:
            _frame(X_valid)
            validation_target = _target(X_valid, y_valid)
            if set(X_valid.columns) != set(X.columns):
                raise ValueError("validation predictors must match training columns")
            train, valid, y_train = X, X_valid.loc[:, X.columns], labels
            y_validation = (label_encoder.transform(validation_target) if self.task == "classification"
                            else np.asarray(validation_target, dtype=float))
            if not np.isfinite(y_validation).all():
                raise ValueError("validation targets must be finite")
        text = text_columns(train, self.text_features)
        original = leaves(X, text)
        # Free text never enters the gradient-boosting matrix; only its derived features do.
        modeled = [node for node in original if node.kind != "text"]
        if not modeled:
            raise ValueError("at least one numeric or categorical column is required")
        ordinal = ordinal_views(train, self.ordinal_features)
        options = {"min_group_size": self.min_group_size, "smoothing": float(self.group_smoothing)}
        rng = np.random.default_rng(self.random_state)
        base_params = parameters(self.task, n_classes, self.random_state, self.n_jobs, self.baseline_params)
        boost_params = parameters(self.task, n_classes, self.random_state, self.n_jobs,
                                  self.boosting_params, correction=True)
        # Tiny per-candidate models: parallelize across candidates, not threads.
        candidate_params = dict(boost_params, num_threads=1)
        select_rows, confirm_rows = _confirmation_split(
            y_validation, self.task, self.confirmation_size, self.random_state)
        select, y_select, y_confirm = valid.iloc[select_rows], y_validation[select_rows], y_validation[confirm_rows]
        train_order, min_train = _sample_order(y_train, self.task, rng)
        valid_order, min_valid = _sample_order(y_select, self.task, rng)
        selected, best_selected, history, rankings = [], [], [], []

        def fit_baseline(nodes):
            """Cross-fitted margins; loss is measured on confirmation rows only."""
            evaluator = FeatureEvaluator(modeled + nodes, **options)
            base_train = evaluator.fit_transform(train)
            base_valid = evaluator.transform(valid)
            encoder = MatrixEncoder()
            encoded = encoder.fit_transform(base_train)
            margins_train, margins_valid = cross_fitted_margins(
                encoded, y_train, encoder.transform(base_valid), base_params, self.baseline_rounds,
                self.task, self.n_folds, self.random_state, self.early_stopping_rounds)
            losses = row_losses(y_confirm, margins_valid[confirm_rows], self.task, n_classes)
            if not np.isfinite(losses).all():
                raise ValueError("baseline evaluation produced a nonfinite loss")
            return (base_train, base_valid.iloc[select_rows], margins_train,
                    margins_valid[select_rows], losses)

        def improvement(new, old):
            """Paired mean loss reduction and its z statistic on confirmation rows."""
            difference = old - new
            mean = float(difference.mean())
            error = float(difference.std(ddof=1) / np.sqrt(len(difference))) if len(difference) > 1 else 0.
            return mean, (mean / error if error > 0 else (np.inf if mean > 0 else 0.))

        base_train, base_select, margins_train, margins_select, best_rows = fit_baseline(selected)
        best_loss = float(best_rows.mean())
        baseline_loss = best_loss
        for order in range(1, self.max_order + 1):
            if len(selected) >= self.n_features:
                break
            candidates, total = bounded_candidates(
                generate_candidates(original + ordinal + selected, order, operators), self.max_candidates, rng)
            record = {"order": order, "enumerated": total, "sampled": len(candidates), "pruning": []}
            history.append(record)
            if not candidates:
                break
            if self.screen_candidates is not None and len(candidates) > self.screen_candidates:
                # Stage 0: retrain-free Newton estimate of each candidate's loss reduction.
                candidates, record["screening"] = _newton_screen(
                    candidates, train, select, y_train, y_select, margins_train, margins_select,
                    self.task, n_classes, self.screen_candidates, self.candidate_batch_size, options)
                if not candidates:
                    record["reason"] = "No valid candidates survived screening"
                    break
            rounds = self._pruning_rounds(len(candidates), len(train), len(select), min_train)
            record["pruning_rounds"] = rounds
            for stage in range(rounds):
                fraction = 2.0 ** (stage - rounds + 1)
                train_rows = train_order[:min(len(train), max(min_train, int(np.ceil(len(train) * fraction))))]
                valid_rows = valid_order[:min(len(select), max(min_valid, int(np.ceil(len(select) * fraction))))]
                outcomes = _map_candidates(
                    candidates, self.n_jobs, train.iloc[train_rows], select.iloc[valid_rows],
                    y_train[train_rows], y_select[valid_rows],
                    margins_train[train_rows], margins_select[valid_rows],
                    candidate_params, self.feature_boost_rounds, self.task, n_classes,
                    self.early_stopping_rounds, batch_size=self.candidate_batch_size, options=options)
                scores, errors, duplicates = [], [], 0
                for node, (status, key, value) in zip(candidates, outcomes):
                    if status == "error":
                        errors.append({"formula": node.formula, "error": value})
                    elif status == "duplicate":
                        duplicates += 1
                    elif status == "ok":
                        scores.append((node, value))
                scores.sort(key=lambda item: (-item[1], item[0].formula))
                survivors = scores[:max(1, int(np.ceil(len(scores) / 2)))]
                if stage == rounds - 1:
                    survivors = [item for item in survivors if item[1] > self.min_improvement]
                record["pruning"].append({"fraction": fraction, "train_rows": len(train_rows),
                    "validation_rows": len(valid_rows), "evaluated": len(scores),
                    "duplicates": duplicates, "errors": errors, "kept": len(survivors),
                    "scores": [{"formula": node.formula, "loss_reduction": delta} for node, delta in scores]})
                candidates = [node for node, _ in survivors]
                if not candidates:
                    break
            if not candidates:
                record["reason"] = "No positive incremental candidates survived"
                break
            evaluator = FeatureEvaluator(candidates, **options)
            additions_train = evaluator.fit_transform(train)
            additions_select = evaluator.transform(select)
            augmented_train = pd.concat([base_train, additions_train], axis=1)
            augmented_select = pd.concat([base_select, additions_select], axis=1)
            delta, importance = feature_boost(augmented_train, augmented_select, y_train, y_select,
                margins_train, margins_select, boost_params, self.feature_boost_rounds, self.task, n_classes,
                self.early_stopping_rounds)
            gains = importance[len(base_train.columns):]
            ranked = sorted(zip(candidates, gains), key=lambda item: (-item[1], item[0].formula))
            record["joint_loss_reduction"] = delta
            record["attribution"] = [{"formula": node.formula, "gain": float(gain)} for node, gain in ranked]
            if delta <= self.min_improvement:
                record["reason"] = "Joint FeatureBoost did not improve validation loss"
                break
            limit = min(self.features_per_order, self.n_features - len(selected))
            # Greedy confirmation in attribution order: refit the cross-fitted base
            # with each candidate and keep it only if the paired CONFIRMATION loss
            # reduction exceeds min_improvement and confirmation_z standard errors.
            # Bounded to 2 * limit trials so cost stays O(features_per_order).
            shortlist = [(node, gain) for node, gain in ranked if gain > 0][:2 * limit]
            record["confirmation"] = []
            accepted = 0
            for node, gain in shortlist:
                if accepted >= limit:
                    break
                fitted = fit_baseline(selected + [node])
                gain_mean, z = improvement(fitted[-1], best_rows)
                record["confirmation"].append({"formula": node.formula,
                    "validation_loss": float(fitted[-1].mean()), "improvement": gain_mean, "z": z})
                if gain_mean > self.min_improvement and z >= self.confirmation_z:
                    selected.append(node)
                    rankings.append({"node": node, "gain": float(gain), "order": order})
                    base_train, base_select, margins_train, margins_select, best_rows = fitted
                    best_loss = float(best_rows.mean())
                    accepted += 1
            best_selected = list(selected)
            record["augmented_validation_loss"] = best_loss
            if not accepted:
                record["reason"] = "No candidate improved the refitted base model"
                break
        names = [node.name for node in best_selected]
        if set(names).intersection(X.columns):
            raise ValueError("generated feature name collides with an original column")
        evaluator = FeatureEvaluator(original + best_selected, **options)
        evaluator.fit_transform(X)  # Refit unsupervised mappings on all TRAINING rows.
        self.evaluator_ = evaluator
        self.ordinal_features_ = tuple(node.inputs[0].column for node in ordinal)
        self.text_features_ = tuple(text)
        self.validation_split_ = {"selection_rows": len(select_rows),
                                  "confirmation_rows": len(confirm_rows),
                                  "disjoint": self.confirmation_size > 0}
        self.selected_features_ = best_selected
        self.feature_definitions_ = [{"name": node.name, "formula": node.formula, "order": node.order}
                                     for node in best_selected]
        selected_set = set(best_selected)
        self.feature_importances_ = {item["node"].name: item["gain"] for item in rankings
                                    if item["node"] in selected_set}
        self.history_ = history
        self.baseline_loss_ = baseline_loss
        self.best_loss_ = best_loss
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        if self.task == "classification":
            self.classes_ = label_encoder.classes_
        return self

    def _pruning_rounds(self, n_candidates, n_train, n_select, min_train):
        """Halving rounds: enough to cut the pool to ~2 * features_per_order, but
        never so many that the first training or selection block has fewer than
        MIN_BLOCK_ROWS rows (early stopping on a few dozen rows is pure noise)."""
        if self.pruning_rounds is not None:
            return self.pruning_rounds
        by_pool = int(np.floor(np.log2(max(n_candidates / (2 * self.features_per_order), 1))))
        rows = min(n_train, n_select)
        by_data = 1 + int(np.floor(np.log2(max(rows / max(MIN_BLOCK_ROWS, min_train), 1))))
        return max(1, min(by_pool, by_data))

    def transform(self, X):
        check_is_fitted(self, "evaluator_")
        _frame(X)
        if set(X.columns) != set(self.feature_names_in_):
            raise ValueError("predictor columns must match training")
        ordered = X.loc[:, list(self.feature_names_in_)]
        # Replay only selected trees and their dependencies. Original columns
        # are returned unchanged, so serializing/transforming all of them wastes
        # work, particularly for wide categorical frames or identity fallback.
        evaluator = FeatureEvaluator(self.selected_features_)
        evaluator.state_ = self.evaluator_.state_
        generated = evaluator.transform(ordered)
        # Preserve original values/dtypes rather than exposing internal category keys.
        return pd.concat([ordered.copy(deep=True), generated], axis=1) if self.keep_original else generated

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("input_features must match training columns")
        return np.asarray((list(self.feature_names_in_) if self.keep_original else []) +
                          [node.name for node in self.selected_features_], dtype=object)


class _OpenFEPredictor(BaseEstimator):
    def __init__(self, feature_engineer=None, *, model_params=None, n_estimators=100, random_state=0, n_jobs=1):
        self.feature_engineer = feature_engineer
        self.model_params = model_params
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y, **fit_params):
        for name in ("n_estimators", "n_jobs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.model_params is not None and not isinstance(self.model_params, dict):
            raise TypeError("model_params must be a dictionary")
        transformer = (OpenFETransformer(task=self._task, random_state=self.random_state, n_jobs=self.n_jobs)
                       if self.feature_engineer is None else clone(self.feature_engineer).set_params(task=self._task))
        transformer.fit(X, y, **fit_params)
        # Native model encoding uses canonical category keys from the feature DAG.
        columns = [c for c in transformer.get_feature_names_out() if c not in transformer.text_features_]
        frame = transformer.evaluator_.transform(X).loc[:, columns]
        if frame.shape[1] == 0:
            raise ValueError("no generated features were selected; use keep_original=True for prediction")
        encoder = MatrixEncoder()
        encoded = encoder.fit_transform(frame)
        target = _target(X, y)
        if self._task == "classification":
            labels = LabelEncoder().fit(target)
            values, count = labels.transform(target), len(labels.classes_)
            self.classes_ = labels.classes_
        else:
            values, count = target.astype(float), 0
        params = parameters(self._task, count, self.random_state, self.n_jobs, self.model_params)
        self.model_ = train_model(encoded, values, params, self.n_estimators)
        self.feature_engineer_ = transformer
        self.encoder_ = encoder
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "feature_engineer_")
        return self.feature_engineer_.transform(X)

    def _raw(self, X):
        check_is_fitted(self, "model_")
        _frame(X)
        if set(X.columns) != set(self.feature_names_in_):
            raise ValueError("predictor columns must match training")
        frame = self.feature_engineer_.evaluator_.transform(
            X.loc[:, list(self.feature_names_in_)]).loc[:, list(self.encoder_.columns_)]
        return raw_predict(self.model_, self.encoder_.transform(frame))


class OpenFEClassifier(ClassifierMixin, _OpenFEPredictor):
    _task = "classification"

    def predict_proba(self, X):
        raw = self._raw(X)
        if len(self.classes_) == 2:
            positive = expit(raw)
            return np.column_stack([1 - positive, positive])
        return softmax(raw, axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class OpenFERegressor(RegressorMixin, _OpenFEPredictor):
    _task = "regression"

    def predict(self, X):
        return self._raw(X)


def openfe_transform(X_train, y_train, X_test=None, **kwargs):
    """Return (augmented training frame, optional test frame, fitted transformer)."""
    transformer = OpenFETransformer(**kwargs).fit(X_train, y_train)
    return transformer.transform(X_train), None if X_test is None else transformer.transform(X_test), transformer
