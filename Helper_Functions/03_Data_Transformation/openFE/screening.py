"""Retrain-free FeatureBoost screen: one Newton step on the frozen baseline margins.

The baseline model has already produced raw margins ``m`` for every row. For a
twice-differentiable loss, adding a candidate-dependent correction ``w[b(x)]``
(one value per bin of the candidate) changes the loss by approximately

    sum_b  G_b * w_b + 0.5 * H_b * w_b**2,   G_b = sum g_i, H_b = sum h_i,

which is minimized by ``w_b = -G_b / (H_b + lambda)``. Leaf values are fitted on
training rows, while the reported loss reduction is evaluated exactly on held-out
rows, so a candidate cannot score positively by memorizing its training bins.
No model is trained: one ``bincount`` per candidate (per class for multiclass),
so very large candidate pools can be ranked before LightGBM pruning.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, softmax

if __package__:
    from .feature_boost import objective_loss
else:
    from feature_boost import objective_loss


def gradients(y, margins, task, n_classes):
    """First and second derivatives of the training loss at the baseline margins."""
    margins = np.asarray(margins, dtype=float)
    if task == "regression":
        # Squared error; the constant factor 2 cancels in -G/H.
        return margins - y, np.ones_like(margins)
    if n_classes == 2:
        p = expit(margins)
        return p - y, np.maximum(p * (1 - p), 1e-6)
    p = softmax(margins, axis=1)
    g = p.copy()
    g[np.arange(len(y)), y] -= 1
    # Diagonal Hessian per class, as in LightGBM's multiclass objective.
    return g, np.maximum(p * (1 - p), 1e-6)


def bin_codes(train, valid, n_bins=32, min_bin_size=5):
    """Integer bins fitted on training values only.

    Numeric values use training quantile edges. Categories with fewer than
    ``min_bin_size`` training rows share one long-tail bin, which also receives
    unseen categories. Missing values have their own bin.
    """
    if pd.api.types.is_numeric_dtype(train):
        values_train = train.to_numpy(dtype=float)
        values_valid = valid.to_numpy(dtype=float)
        finite = values_train[np.isfinite(values_train)]
        if not len(finite):
            edges = np.array([])
        else:
            edges = np.unique(np.quantile(finite, np.linspace(0, 1, n_bins + 1)[1:-1]))
        missing = len(edges) + 1

        def code(values):
            result = np.searchsorted(edges, values, side="right")
            result[~np.isfinite(values)] = missing
            return result
        return code(values_train), code(values_valid), missing + 1
    counts = train.value_counts(dropna=True)
    frequent = counts.index[counts >= min_bin_size]
    mapping = pd.Series(np.arange(len(frequent)), index=frequent)
    tail, missing = len(frequent), len(frequent) + 1

    def code(values):
        result = values.map(mapping).to_numpy(dtype=float)
        result[np.isnan(result)] = tail
        result[values.isna().to_numpy()] = missing
        return result.astype(int)
    return code(train), code(valid), missing + 1


def newton_gain(train, valid, g, h, y_valid, base_valid, task, n_classes,
                n_bins=32, min_bin_size=5, reg_lambda=1.0):
    """Held-out loss reduction of one regularized Newton step on ``train`` bins."""
    codes_train, codes_valid, size = bin_codes(train, valid, n_bins, min_bin_size)
    if g.ndim == 1:
        G = np.bincount(codes_train, weights=g, minlength=size)
        H = np.bincount(codes_train, weights=h, minlength=size)
    else:
        G = np.column_stack([np.bincount(codes_train, weights=g[:, k], minlength=size)
                             for k in range(g.shape[1])])
        H = np.column_stack([np.bincount(codes_train, weights=h[:, k], minlength=size)
                             for k in range(h.shape[1])])
    leaf = -G / (H + reg_lambda)
    before = objective_loss(y_valid, base_valid, task, n_classes)
    after = objective_loss(y_valid, base_valid + leaf[codes_valid], task, n_classes)
    delta = before - after
    if not np.isfinite(delta):
        raise ValueError("Newton screening returned a nonfinite loss reduction")
    return float(delta)
