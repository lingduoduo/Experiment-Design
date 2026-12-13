"""Noise-calibrated L2 statistics and seeded model evaluation helpers."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.base import clone
from sklearn.metrics import precision_score, recall_score, roc_auc_score


def quality(values, y, bins=10):
    values = np.asarray(values, dtype=float)
    y = np.asarray(y)
    finite = np.isfinite(values)
    missing_rate = float(1 - finite.mean())
    if not finite.any() or not np.any(y[finite] == 0) or not np.any(y[finite] == 1):
        return {"iv": 0., "ks": 0., "missing_rate": missing_rate}
    unique = np.unique(values[finite])
    # Preserve rare binary indicators; quantile edges alone can collapse them
    # into one bin when positives are scarce (particularly important in AML).
    assignments = np.full(len(values), -1)
    if len(unique) <= bins:
        assignments[finite] = np.searchsorted(unique, values[finite])
    else:
        edges = np.unique(np.quantile(values[finite], np.linspace(0, 1, bins + 1)))
        assignments[finite] = np.searchsorted(edges[1:-1], values[finite], side="right")
    levels = np.unique(assignments)
    positive = np.array([np.sum((assignments == b) & (y == 1)) + 0.5 for b in levels])
    negative = np.array([np.sum((assignments == b) & (y == 0)) + 0.5 for b in levels])
    positive, negative = positive / positive.sum(), negative / negative.sum()
    iv = np.sum((positive - negative) * np.log(positive / negative))
    ks = ks_2samp(values[finite & (y == 0)], values[finite & (y == 1)]).statistic
    return {"iv": float(iv), "ks": float(ks), "missing_rate": missing_rate}


MIN_THRESHOLDS = {"iv": 0.02, "ks": 0.05}


def calibrate_thresholds(y, count, quantile, rng, floors=None):
    """Noise-calibrated IV/KS thresholds, never below the given floors.

    Default floors follow the paper's feature cards (IV > 0.02, KS > 0.05):
    with very large samples the noise quantile approaches zero and would
    otherwise admit features with negligible signal.
    """
    floors = MIN_THRESHOLDS if floors is None else floors
    results = []
    for index in range(count):
        values = (rng.normal(size=len(y)) if index % 3 == 0 else
                  rng.uniform(size=len(y)) if index % 3 == 1 else rng.integers(0, 2, len(y)))
        results.append(quality(values, y))
    thresholds = {}
    for key in ("iv", "ks"):
        noise = float(np.quantile([r[key] for r in results], quantile))
        thresholds[key] = max(noise, floors[key])
        thresholds[f"noise_{key}"] = noise
    return thresholds


def statistical_check(values, y, accepted, thresholds, max_missing, max_correlation):
    result = quality(values, y)
    result["thresholds"] = dict(thresholds)
    result["redundancy"] = 0.
    for previous in accepted:
        left, right = np.asarray(values), np.asarray(previous)
        mask = np.isfinite(left) & np.isfinite(right)
        if mask.sum() > 2 and np.std(left[mask]) > 0 and np.std(right[mask]) > 0:
            result["redundancy"] = max(result["redundancy"], float(abs(np.corrcoef(left[mask], right[mask])[0, 1])))
    reasons = []
    if result["missing_rate"] > max_missing: reasons.append("missing_rate")
    if pd.Series(values).nunique(dropna=True) <= 1: reasons.append("constant")
    if result["iv"] <= thresholds["iv"]: reasons.append("iv")
    if result["ks"] <= thresholds["ks"]: reasons.append("ks")
    if result["redundancy"] >= max_correlation: reasons.append("redundancy")
    result.update(passed=not reasons, reasons=reasons)
    return result


class TabularEncoder:
    """Training-only numeric imputation and categorical vocabulary."""
    def fit_transform(self, X):
        from sklearn.preprocessing import OneHotEncoder
        self.columns_ = tuple(X.columns)
        self.numeric_ = list(X.select_dtypes(include=["number", "bool"]).columns)
        self.categorical_ = [c for c in X if c not in self.numeric_]
        self.medians_ = X[self.numeric_].astype(float).replace([np.inf, -np.inf], np.nan).median().fillna(0)
        self.encoder_ = None
        if self.categorical_:
            self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            self.encoder_.fit(self._strings(X))
        return self.transform(X)

    def _strings(self, X):
        import json
        return X[self.categorical_].astype(object).map(
            lambda v: "[missing]" if pd.isna(v) else json.dumps([type(v).__name__, str(v)]))

    def transform(self, X):
        if tuple(X.columns) != self.columns_:
            raise ValueError("model feature schema differs from training")
        numeric = X[self.numeric_].astype(float).replace([np.inf, -np.inf], np.nan).fillna(self.medians_).to_numpy()
        return numeric if self.encoder_ is None else np.column_stack([numeric, self.encoder_.transform(self._strings(X))])


def default_estimator():
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("Install the default KnowFeat evaluator: pip install xgboost") from exc
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         tree_method="hist", n_jobs=1, eval_metric="logloss")


def fit_evaluator(X_train, y_train, X_valid, y_valid, estimator, seed, threshold):
    model = clone(estimator)
    if "random_state" in model.get_params():
        model.set_params(random_state=seed)
    encoder = TabularEncoder()
    encoded_train = encoder.fit_transform(X_train)
    model.fit(encoded_train, y_train)
    encoded_valid = encoder.transform(X_valid)
    probabilities = model.predict_proba(encoded_valid)[:, list(model.classes_).index(1)]
    labels = probabilities >= threshold
    metrics = {"roc_auc": float(roc_auc_score(y_valid, probabilities)),
               "recall": float(recall_score(y_valid, labels, zero_division=0)),
               "precision": float(precision_score(y_valid, labels, zero_division=0))}
    return metrics, model, encoder


def feature_importance(model, encoder, frame):
    """Native XGBoost TreeSHAP; custom evaluators use declared model importance."""
    if hasattr(model, "get_booster"):
        import xgboost as xgb
        values = model.get_booster().predict(xgb.DMatrix(encoder.transform(frame)), pred_contribs=True)
        return np.abs(values[:, :-1]).mean(axis=0), "xgboost_treeshap"
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_), "custom_model_importance"
    if hasattr(model, "coef_"):
        return np.abs(np.asarray(model.coef_)).reshape(-1), "custom_model_coefficients"
    return np.zeros(encoder.transform(frame).shape[1]), "unavailable_uniform_budget"
