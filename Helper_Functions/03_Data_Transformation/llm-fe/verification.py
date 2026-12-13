"""Layered feature verification and downstream model choices.

L1 (execution) lives in ``program_runner``; this module provides L2 (statistical
quality: missingness, constants, redundancy, noise-calibrated signal) and the
downstream estimators used for L3 (model effect).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def _numeric(series):
    """Float view used for statistics; categories become codes, missing stays NaN."""
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return series.astype(float).to_numpy(), False
    codes, _ = pd.factorize(series.astype(object), use_na_sentinel=True)
    return np.where(codes < 0, np.nan, codes).astype(float), True


def _correlation(left, right):
    mask = np.isfinite(left) & np.isfinite(right)
    if mask.sum() <= 2 or np.std(left[mask]) == 0 or np.std(right[mask]) == 0:
        return 0.
    return float(abs(np.corrcoef(left[mask], right[mask])[0, 1]))


def _signal(values, discrete, labels, classification, permutations, quantile, seed):
    """Mutual information against the target, and the same statistic for
    shuffled copies of the feature (the noise level it must clear)."""
    filled = np.where(np.isfinite(values), values, -1. if discrete else np.nanmedian(values))
    rng = np.random.default_rng(seed)
    matrix = np.column_stack([filled] + [rng.permutation(filled) for _ in range(permutations)])
    estimate = mutual_info_classif if classification else mutual_info_regression
    scores = estimate(matrix, labels, discrete_features=discrete, random_state=seed)
    return float(scores[0]), float(np.quantile(scores[1:], quantile)) if permutations else 0.


def statistical_screen(frame, labels, derived, reference, *, classification, max_missing,
                       max_correlation, signal_quantile, permutations, min_signal, max_rows, seed):
    """Check derived columns on training rows; returns {column: report}.

    Columns are screened in order, so a later near-copy of an accepted feature
    is rejected as redundant. ``reference`` columns (unchanged inputs) are only
    compared against, never rejected.
    """
    if len(frame) > max_rows:
        rows = np.sort(np.random.default_rng(seed).choice(len(frame), max_rows, replace=False))
        frame, labels = frame.iloc[rows], np.asarray(labels)[rows]
    accepted = {column: _numeric(frame[column])[0] for column in reference}
    reports = {}
    for column in derived:
        values, discrete = _numeric(frame[column])
        finite = np.isfinite(values)
        report = {"missing_rate": float(1 - finite.mean()), "reasons": []}
        if report["missing_rate"] > max_missing:
            report["reasons"].append("missing_rate")
        if np.unique(values[finite]).size <= 1:
            report["reasons"].append("constant")
        else:
            report["redundancy"], report["redundant_with"] = max(
                ((_correlation(values, other), name) for name, other in accepted.items()),
                default=(0., None))
            if report["redundancy"] >= max_correlation:
                report["reasons"].append("redundant")
            if signal_quantile is not None:
                report["signal"], report["noise_threshold"] = _signal(
                    values, discrete, labels, classification, permutations, signal_quantile, seed)
                if report["signal"] <= max(report["noise_threshold"], min_signal):
                    report["reasons"].append("no_signal")
        report["passed"] = not report["reasons"]
        if report["passed"]:
            accepted[column] = values
        reports[column] = report
    return reports


ESTIMATORS = ("xgboost", "tabpfn", "mlp")


def resolve_estimator(spec, classification, random_state):
    """XGBoost by default (as in LLM-FE); 'tabpfn', 'mlp' or any sklearn estimator."""
    if isinstance(spec, BaseEstimator):
        return clone(spec)
    if spec in (None, "xgboost"):
        try:
            from xgboost import XGBClassifier, XGBRegressor
        except ImportError as exc:
            raise ImportError("Install the default evaluator (pip install xgboost) or pass estimator=") from exc
        cls = XGBClassifier if classification else XGBRegressor
        return cls(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist",
                   n_jobs=1, random_state=random_state)
    if spec == "mlp":
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        cls = MLPClassifier if classification else MLPRegressor
        return make_pipeline(StandardScaler(), cls(hidden_layer_sizes=(64, 32), max_iter=500,
                                                   random_state=random_state))
    if spec == "tabpfn":
        try:
            from tabpfn import TabPFNClassifier, TabPFNRegressor
        except ImportError as exc:
            raise ImportError("Install the optional evaluator: pip install tabpfn") from exc
        cls = TabPFNClassifier if classification else TabPFNRegressor
        try:
            return cls(random_state=random_state)
        except TypeError:
            return cls()
    raise ValueError(f"estimator must be one of {ESTIMATORS}, None, or an sklearn estimator")
