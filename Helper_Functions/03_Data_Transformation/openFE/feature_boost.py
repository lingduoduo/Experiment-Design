"""LightGBM FeatureBoost using frozen baseline raw margins as init_score."""
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.model_selection import KFold, StratifiedKFold


def lightgbm():
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("Install OpenFE dependencies: pip install -r requirements-openfe.txt") from exc
    return lgb


class MatrixEncoder:
    """Native categorical encoding fitted on training predictors only."""
    def fit_transform(self, X):
        self.columns_ = tuple(X.columns)
        self.categories_ = {}
        for c in X:
            if not pd.api.types.is_numeric_dtype(X[c]):
                self.categories_[c] = pd.unique(X[c].dropna()).tolist()
        return self.transform(X)

    def transform(self, X):
        if tuple(X.columns) != self.columns_:
            raise ValueError("encoded feature schema differs from training")
        result = pd.DataFrame(index=X.index)
        for index, c in enumerate(self.columns_):
            if c in self.categories_:
                result[f"f{index}"] = pd.Categorical(X[c], categories=self.categories_[c])
            else:
                result[f"f{index}"] = X[c].astype(float).replace([np.inf, -np.inf], np.nan)
        return result


def parameters(task, n_classes, random_state, n_jobs, overrides=None, correction=False):
    params = {"objective": "regression" if task == "regression" else
              "binary" if n_classes == 2 else "multiclass",
              "verbosity": -1, "learning_rate": 0.1, "num_leaves": 15,
              "min_data_in_leaf": 5, "num_threads": n_jobs,
              "seed": random_state, "deterministic": True, "force_col_wise": True}
    if n_classes > 2 and task == "classification":
        params["num_class"] = n_classes
    if overrides:
        # Objective/offset/iteration/thread settings are controlled by the method.
        forbidden = {"objective", "application", "app", "loss", "objective_type", "num_class", "num_classes",
                     "boost_from_average", "num_iterations", "num_iteration", "num_boost_round",
                     "n_estimators", "num_round", "num_rounds", "n_iter", "num_trees",
                     "num_tree", "nrounds", "max_iter",
                     "num_threads", "num_thread", "n_jobs", "nthread", "nthreads"}
        if forbidden.intersection(overrides):
            raise ValueError("set task, rounds, and n_jobs through the transformer parameters")
        params.update(overrides)
    if correction:
        params["boost_from_average"] = False
    return params


def train_model(X, y, params, rounds, init_score=None, stop_on=None, early_stopping_rounds=None):
    """Train LightGBM; optionally early-stop on ``stop_on=(X, y)``."""
    lgb = lightgbm()
    dataset = lgb.Dataset(X, label=y, init_score=init_score, free_raw_data=True)
    if stop_on is None or early_stopping_rounds is None:
        return lgb.train(params, dataset, num_boost_round=rounds)
    held_out = lgb.Dataset(stop_on[0], label=stop_on[1], reference=dataset)
    return lgb.train(params, dataset, num_boost_round=rounds, valid_sets=[held_out],
                     callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])


def raw_predict(model, X, num_iteration=None):
    return np.asarray(model.predict(X, raw_score=True, num_iteration=num_iteration,
                                    num_threads=model.params["num_threads"]))


def cross_fitted_margins(X_train, y, X_valid, params, rounds, task, n_folds, random_state,
                         early_stopping_rounds=None):
    """Baseline raw margins via cross-fitting to reduce in-sample overfitting.

    Each training row is predicted by the fold model that never saw it, and
    validation rows get the average of the same fold models, so both margins come
    from models of the same strength. (In-sample training margins are overfitted:
    the residual left for FeatureBoost is too small. Mixing out-of-fold training
    margins with a full-data model on validation makes FeatureBoost relearn the
    baseline and over-correct.) Folds are capped by the smallest class; with fewer
    than two folds this falls back to one in-sample model. With
    ``early_stopping_rounds`` each fold model stops on its own held-out fold
    (training rows only), so the baseline does not overfit and the validation
    rows stay untouched for comparing feature sets.
    """
    folds = min(n_folds, len(X_train))
    if task == "classification":
        folds = min(folds, int(np.bincount(y).min()))
    if folds < 2:
        model = train_model(X_train, y, params, rounds)
        return raw_predict(model, X_train), raw_predict(model, X_valid)
    splitter = (StratifiedKFold if task == "classification" else KFold)(
        n_splits=folds, shuffle=True, random_state=random_state)
    margins_train, margins_valid = None, 0.
    for fit_rows, held_out in splitter.split(X_train, y):
        model = train_model(X_train.iloc[fit_rows], y[fit_rows], params, rounds,
                            stop_on=(X_train.iloc[held_out], y[held_out]),
                            early_stopping_rounds=early_stopping_rounds)
        best = model.best_iteration or None
        predicted = raw_predict(model, X_train.iloc[held_out], best)
        if margins_train is None:
            margins_train = np.zeros((len(X_train),) + predicted.shape[1:])
        margins_train[held_out] = predicted
        margins_valid = margins_valid + raw_predict(model, X_valid, best) / folds
    return margins_train, margins_valid


def row_losses(y, raw, task, n_classes):
    """Per-row objective loss at raw margins."""
    if task == "regression":
        return (np.asarray(y) - raw) ** 2
    if n_classes == 2:
        return np.logaddexp(0, raw) - y * raw
    return logsumexp(raw, axis=1) - raw[np.arange(len(y)), y]


def objective_loss(y, raw, task, n_classes):
    return float(np.mean(row_losses(y, raw, task, n_classes)))


def feature_boost(train, valid, y_train, y_valid, base_train, base_valid,
                  params, rounds, task, n_classes, early_stopping_rounds=None):
    """Fit ONLY a correction; baseline fitting is never repeated per candidate.

    LightGBM predict does not include Dataset.init_score, so explicitly add the
    frozen baseline margin before evaluating validation loss. With
    ``early_stopping_rounds`` the correction stops at its best validation round,
    as in the reference implementation; without it, small subsets overfit and
    real signal can score below zero during halving.
    """
    encoder = MatrixEncoder()
    encoded_train = encoder.fit_transform(train)
    encoded_valid = encoder.transform(valid)
    if early_stopping_rounds is None:
        correction = train_model(encoded_train, y_train, params, rounds, init_score=base_train)
        best = None
    else:
        lgb = lightgbm()
        train_set = lgb.Dataset(encoded_train, label=y_train, init_score=base_train)
        valid_set = lgb.Dataset(encoded_valid, label=y_valid, init_score=base_valid,
                                reference=train_set)
        correction = lgb.train(params, train_set, num_boost_round=rounds, valid_sets=[valid_set],
                               callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
        best = correction.best_iteration or None
    raw = base_valid + raw_predict(correction, encoded_valid, best)
    loss = objective_loss(y_valid, raw, task, n_classes)
    delta = objective_loss(y_valid, base_valid, task, n_classes) - loss
    if not np.isfinite(delta):
        raise ValueError("FeatureBoost returned a nonfinite loss reduction")
    return float(delta), correction.feature_importance(importance_type="gain")
