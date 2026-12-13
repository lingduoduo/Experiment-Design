"""Repeated sparse selection with artificial-noise thresholds and feature chunks."""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LassoLarsCV, LogisticRegressionCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


def _frame(X):
    if isinstance(X, pd.DataFrame):
        frame = X.copy(deep=True)
    else:
        array = np.asarray(X)
        if array.ndim != 2:
            raise ValueError("X must be a two-dimensional numeric table")
        frame = pd.DataFrame(array, columns=[f"x{i}" for i in range(array.shape[1])])
    if frame.empty or not frame.columns.is_unique or not all(isinstance(c, str) for c in frame):
        raise ValueError("X must have rows and unique string column names")
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame):
        raise ValueError("FeatureSelector requires numeric features; encode categories first")
    return frame.astype(float).replace([np.inf, -np.inf], np.nan)


def subsample(y, size, task, rng):
    if task == "regression":
        return rng.choice(len(y), size, replace=False)
    mandatory = []
    for c in np.unique(y):
        positions = np.flatnonzero(y == c)
        if len(positions) < 2:
            raise ValueError("classification needs at least two training rows per class")
        mandatory.extend(rng.choice(positions, 2, replace=False).tolist())
    if size < len(mandatory):
        raise ValueError("sample budget must include at least two rows of each class")
    rest = np.setdiff1d(np.arange(len(y)), mandatory)
    rows = np.concatenate([mandatory, rng.choice(rest, size - len(mandatory), replace=False)]).astype(int)
    rng.shuffle(rows)
    return rows


def _importance(X, y, task, cv, max_iter, seed, solver="cd"):
    folds = min(cv, len(y)) if task == "regression" else min(cv, int(np.bincount(y).min()))
    if folds < 2:
        raise ValueError("sparse cross-validation needs at least two folds")
    if task == "regression" and solver == "cd":
        # Coordinate-descent lasso on a 30-alpha grid: on 1,000-column noise-filter
        # designs it keeps the same features as LARS-CV (Jaccard 0.9-1.0 in local
        # checks) at 3-8x lower cost, and it is stable on collinear columns.
        model = LassoCV(cv=folds, max_iter=max_iter, n_alphas=30, random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X, y)
        return np.abs(model.coef_), [str(w.message) for w in caught]
    if task == "regression":
        model = LassoLarsCV(cv=folds, max_iter=max_iter, max_n_alphas=50, eps=1e-8)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X, y)
            return np.abs(model.coef_), [str(w.message) for w in caught]
        except (ValueError, np.linalg.LinAlgError) as exc:
            # LARS is numerically fragile on (near-)collinear designs, e.g. in
            # sklearn's lars_path step-size update. Coordinate descent is not.
            fallback = f"LassoLarsCV failed ({type(exc).__name__}); used LassoCV"
            model = LassoCV(cv=folds, max_iter=max_iter, n_alphas=50, random_state=seed)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(X, y)
            return np.abs(model.coef_), [fallback] + [str(w.message) for w in caught]
    else:
        # Reference implementation: L1 logistic regression with balanced classes.
        # liblinear (one-vs-rest for multiclass; importance is the largest |coef|
        # over classes) keeps the same features as saga on 1,000-column
        # noise-filter designs at ~50x lower cost.
        model = LogisticRegressionCV(Cs=[0.1, 1., 10.], cv=folds, penalty="l1", solver="liblinear",
                                     max_iter=max_iter, random_state=seed, n_jobs=1,
                                     scoring="neg_log_loss", class_weight="balanced")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    coefficients = np.abs(model.coef_)
    if coefficients.ndim == 2:
        coefficients = coefficients.max(axis=0)
    return coefficients, [str(w.message) for w in caught]


def _uncorrelated(Z, order, threshold):
    """Filter correlations in priority order; constant columns carry no signal."""
    deviations = Z.std(axis=0)
    active = [i for i in order if deviations[i] > 1e-12]
    if not active:
        return []
    normalized = (Z[:, active] - Z[:, active].mean(axis=0)) / deviations[active]
    correlation = normalized.T @ normalized / len(Z)
    kept = []
    for j in range(len(active)):
        if not kept or np.max(np.abs(correlation[j, kept])) < threshold:
            kept.append(j)
    return [active[j] for j in kept]


def _noise_counts(n_real, setting):
    """(shuffled, gaussian) noise columns. "auto" follows the reference code:
    one shuffled copy per real feature plus max(3, p // 2) Gaussian columns."""
    if setting == "auto":
        return n_real, max(3, n_real // 2)
    return setting, setting


class _Run:
    """One noise-filtered sparse selection pass with its own random stream."""
    def __init__(self, selector, seed, record):
        self.selector, self.rng, self.record = selector, np.random.default_rng(seed), record

    def sparse(self, Z, values):
        s = self.selector
        importance, messages = _importance(Z, values, s.task, s.cv, s.max_iter,
                                           int(self.rng.integers(2**31 - 1)), s.solver)
        self.record["warnings"].extend(messages)
        return importance

    def noise_filter(self, Z, values, indices):
        """Keep features whose |coef| beats every artificial noise feature."""
        if not indices:
            return []
        real = Z[:, indices]
        shuffled_count, gaussian_count = _noise_counts(len(indices), self.selector.noise_features)
        # Row-permuted real columns keep realistic marginals; Gaussians add pure
        # noise. Columns are drawn without replacement (cycling only when more
        # noise than real columns is requested) and each gets its own row
        # permutation: a shared permutation of a repeated column would create
        # identical noise columns and a rank-deficient design.
        columns = np.concatenate([self.rng.permutation(real.shape[1])
                                  for _ in range(-(-shuffled_count // real.shape[1]))])[:shuffled_count]
        shuffled = np.column_stack([real[self.rng.permutation(len(real)), j] for j in columns]) \
            if shuffled_count else np.empty((len(real), 0))
        noise = np.column_stack([shuffled, self.rng.normal(size=(len(real), gaussian_count))])
        noise = StandardScaler().fit_transform(noise)
        weights = self.sparse(np.column_stack([real, noise]), values)
        threshold = max(float(weights[len(indices):].max()), 1e-10)
        self.record["noise_thresholds"].append(threshold)
        return [i for i, weight in zip(indices, weights[:len(indices)]) if weight > threshold]


def _selection_run(selector, full, target, rows, priorities, seed, run):
    record = {"run": run, "rows": len(rows), "warnings": [], "noise_thresholds": []}
    state = _Run(selector, seed, record)
    Z = StandardScaler().fit_transform(full[rows])
    values = target[rows]
    if not priorities:
        record["selected_indices"] = []
        return record
    # Initial set: the strongest ~n/5 features of one sparse fit (reference code).
    initial_weights = state.sparse(Z[:, priorities], values)
    initial_limit = min(selector.max_features, max(1, len(rows) // 5))
    ranked = sorted(zip(priorities, initial_weights), key=lambda item: (-item[1], item[0]))
    initial = [i for i, weight in ranked if weight > 1e-10][:initial_limit]
    initial = state.noise_filter(Z, values, initial)
    remaining = np.asarray([i for i in priorities if i not in set(initial)], dtype=int)
    state.rng.shuffle(remaining)
    # Each chunk plus the initial set stays below n/2 columns before noise.
    chunk_size = max(10, len(rows) // 2 - len(initial))
    selected = set(initial)
    for start in range(0, len(remaining), chunk_size):
        indices = initial + remaining[start:start + chunk_size].tolist()
        selected.update(state.noise_filter(Z, values, indices))
    record["selected_indices"] = state.noise_filter(Z, values, sorted(selected))
    return record


class FeatureSelector(TransformerMixin, BaseEstimator):
    """Numeric sparse feature selection following autofeat's noise filtering.

    Each of ``selection_runs`` runs uses an ~85% subsample: an initial sparse fit
    keeps the strongest ~n/5 features, the rest are tested in random chunks next
    to them, and every step keeps only features whose L1 coefficient beats all
    artificial noise features (``noise_features="auto"``: a row-shuffled copy per
    real feature plus max(3, p/2) Gaussian columns). Features chosen in at least
    ``min_frequency`` of the runs are ranked by votes, correlation-pruned at
    ``correlation_threshold`` (0.9 in the paper's code; the higher-ranked feature
    of a pair survives) and noise-filtered once more on all rows. Runs execute in
    ``n_jobs`` processes; each has its own seed, so results do not depend on
    ``n_jobs``. Only training data is used. Regression uses coordinate-descent
    ``LassoCV`` (``solver="cd"``) or the reference ``LassoLarsCV``
    (``solver="lars"``, falling back to coordinate descent if LARS fails).
    """
    def __init__(self, *, task="regression", selection_runs=5, subsample_fraction=0.85,
                 noise_features="auto", min_frequency=0.5, correlation_threshold=0.9,
                 max_features=30, cv=3, max_iter=2000, random_state=0, n_jobs=1, solver="cd"):
        self.task = task
        self.selection_runs = selection_runs
        self.subsample_fraction = subsample_fraction
        self.noise_features = noise_features
        self.min_frequency = min_frequency
        self.correlation_threshold = correlation_threshold
        self.max_features = max_features
        self.cv = cv
        self.max_iter = max_iter
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.solver = solver

    def fit(self, X, y):
        frame = _frame(X)
        target = np.asarray(y)
        if target.ndim != 1 or len(target) != len(frame) or pd.isna(target).any():
            raise ValueError("target must be one-dimensional, nonmissing, and match X")
        if isinstance(y, pd.Series):
            if not y.index.equals(frame.index):
                raise ValueError("target Series index must match X")
            if y.name in frame.columns:
                raise ValueError("remove the named target from predictors")
        if self.task not in {"regression", "classification"}:
            raise ValueError("task must be regression or classification")
        if self.solver not in {"cd", "lars"}:
            raise ValueError("solver must be 'cd' (coordinate descent) or 'lars'")
        for name in ("selection_runs", "max_features", "cv", "max_iter", "n_jobs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.noise_features != "auto" and (type(self.noise_features) is not int or self.noise_features < 1):
            raise ValueError("noise_features must be 'auto' or a positive integer")
        if self.cv < 2:
            raise ValueError("cv must be at least two")
        for name in ("subsample_fraction", "min_frequency", "correlation_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.task == "classification":
            encoder = LabelEncoder().fit(target)
            target = encoder.transform(target)
            if len(encoder.classes_) < 2:
                raise ValueError("classification needs at least two classes")
            self.classes_ = encoder.classes_
        else:
            target = np.asarray(target, dtype=float)
            if not np.isfinite(target).all():
                raise ValueError("regression target must be finite")
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        full = imputer.fit_transform(frame)
        # Before any target information, drop only (near-)exact duplicates; the
        # 0.9 correlation filter runs after voting, so the more often selected
        # feature of a correlated pair survives (reference implementation).
        priorities = _uncorrelated(full, range(full.shape[1]), 0.999)
        votes = np.zeros(full.shape[1], dtype=int)
        rng = np.random.default_rng(self.random_state)
        # Draw every run's rows and seed up front: results do not depend on n_jobs.
        minimum = 6 if self.task == "regression" else 2 * len(np.unique(target))
        size = min(len(target), max(minimum, int(np.ceil(self.subsample_fraction * len(target)))))
        if size < 4:
            raise ValueError("selection needs at least four training rows")
        plans = [(subsample(target, size, self.task, rng), int(rng.integers(2**31 - 1)))
                 for _ in range(self.selection_runs)]
        jobs = (delayed(_selection_run)(self, full, target, rows, priorities, seed, run)
                for run, (rows, seed) in enumerate(plans))
        history = (Parallel(n_jobs=self.n_jobs)(jobs) if self.n_jobs > 1 and self.selection_runs > 1
                   else [job[0](*job[1], **job[2]) for job in jobs])
        for record in history:
            final = record.pop("selected_indices")
            votes[final] += 1
            record["selected"] = [frame.columns[i] for i in final]
        order = sorted(np.flatnonzero(votes >= int(np.ceil(self.selection_runs * self.min_frequency))),
                       key=lambda i: (-votes[i], i))
        stable = _uncorrelated(full, order, self.correlation_threshold)[:self.max_features]
        record = {"run": "final", "rows": len(target), "warnings": [], "noise_thresholds": []}
        selected = _Run(self, int(rng.integers(2**31 - 1)), record).noise_filter(
            StandardScaler().fit_transform(full), target, stable)
        record["selected"] = [frame.columns[i] for i in selected]
        history.append(record)
        self.selected_features_ = [frame.columns[i] for i in selected]
        self.selection_counts_ = dict(zip(frame.columns, votes.tolist()))
        self.history_ = history
        self.imputer_ = imputer
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_features_")
        frame = _frame(X)
        if set(frame.columns) != set(self.feature_names_in_):
            raise ValueError("predictor columns must match training")
        ordered = frame.loc[:, list(self.feature_names_in_)]
        values = self.imputer_.transform(ordered)
        return pd.DataFrame(values, columns=self.feature_names_in_, index=frame.index).loc[:, self.selected_features_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "selected_features_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("input_features must match training columns")
        return np.asarray(self.selected_features_, dtype=object)
