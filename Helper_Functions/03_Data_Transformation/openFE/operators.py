"""Typed feature trees and inductive, training-fitted tabular operators."""
from dataclasses import dataclass
import hashlib
from itertools import combinations, permutations
import json

import numpy as np
import pandas as pd
from scipy.special import expit

NUMERIC_UNARY = ("abs", "log", "sqrt", "square", "sigmoid", "round", "residual")
NUMERIC_COMMUTATIVE = ("add", "multiply", "minimum", "maximum")
NUMERIC_ORDERED = ("subtract", "divide")
GROUP_NUMERIC = ("group_mean", "group_median", "group_min", "group_max", "group_std", "group_rank")
TEXT_UNARY = ("text_length", "word_count")
ALL_OPERATORS = NUMERIC_UNARY + NUMERIC_COMMUTATIVE + NUMERIC_ORDERED + GROUP_NUMERIC + (
    "frequency", "combine", "combine_frequency", "group_nunique") + TEXT_UNARY


@dataclass(frozen=True)
class FeatureNode:
    operator: str
    inputs: tuple = ()
    column: str | None = None
    kind: str = "numeric"

    @property
    def order(self):
        return 0 if self.operator in {"column", "ordinal"} else 1 + max(node.order for node in self.inputs)

    @property
    def formula(self):
        if self.operator == "column":
            return repr(self.column)
        return f"{self.operator}({', '.join(node.formula for node in self.inputs)})"

    @property
    def name(self):
        if self.operator == "column":
            return self.column
        return "openfe_" + hashlib.sha256(self.formula.encode()).hexdigest()[:16]


def text_columns(X, columns=None, min_length=20, min_unique_ratio=0.5):
    """Free-text columns: excluded from grouping/combination, offered text operators.

    None infers non-numeric columns whose nonmissing training strings average at
    least ``min_length`` characters and are mostly distinct. These behave like
    unbounded-cardinality categories, so grouping by them only memorizes rows.
    An explicit sequence overrides inference; an empty sequence disables it.
    """
    candidates = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    if columns is not None:
        if isinstance(columns, str):
            raise ValueError("text_features must be a sequence of column names, not text")
        columns = tuple(columns)
        if len(set(columns)) != len(columns) or not set(columns).issubset(candidates):
            raise ValueError("text_features must contain unique non-numeric training column names")
        return columns
    found = []
    for c in candidates:
        values = X[c].dropna().astype(str)
        if len(values) and values.str.len().mean() >= min_length and \
                values.nunique() >= min_unique_ratio * len(values):
            found.append(c)
    return tuple(found)


def leaves(X, text=()):
    return [FeatureNode("column", column=c,
            kind="numeric" if pd.api.types.is_numeric_dtype(X[c]) else
                 "text" if c in text else "categorical") for c in X]


def ordinal_views(X, columns=None):
    """Treat numeric ordinal inputs as both numerical and categorical (paper D.2).

    None infers numeric columns with fewer than 100 distinct training values.
    An explicit sequence overrides inference; an empty sequence disables it.
    Views are search metadata, not extra baseline/output columns.
    """
    numeric = {node.column: node for node in leaves(X) if node.kind == "numeric"}
    if columns is None:
        columns = [c for c in X if c in numeric and X[c].nunique(dropna=True) < 100]
    else:
        if isinstance(columns, str):
            raise ValueError("ordinal_features must be a sequence of numeric column names, not text")
        columns = tuple(columns)
        if len(set(columns)) != len(columns) or not set(columns).issubset(numeric):
            raise ValueError("ordinal_features must contain unique numeric training column names")
    return [FeatureNode("ordinal", (numeric[c],), kind="categorical") for c in columns]


def generate_candidates(features, order, operators):
    """Enumerate typed trees, avoiding redundant commutative operand orders."""
    numeric = [node for node in features if node.kind == "numeric"]
    categorical = [node for node in features if node.kind == "categorical"]
    text = [node for node in features if node.kind == "text"]
    def node(op, inputs, kind="numeric"):
        result = FeatureNode(op, tuple(inputs), kind=kind)
        return result if result.order == order else None
    for op in operators:
        if op in NUMERIC_UNARY:
            arguments = ((n,) for n in numeric)
        elif op in NUMERIC_COMMUTATIVE:
            arguments = combinations(numeric, 2)
        elif op in NUMERIC_ORDERED:
            arguments = permutations(numeric, 2)
        elif op == "frequency":
            # The paper applies frequency encoding to every feature type
            # except free text, whose frequencies are almost all 1/n.
            arguments = ((n,) for n in features if n.kind != "text")
        elif op in TEXT_UNARY:
            arguments = ((n,) for n in text)
        elif op in ("combine", "combine_frequency"):
            arguments = combinations(categorical, 2)
        elif op in GROUP_NUMERIC:
            arguments = ((c, n) for c in categorical for n in numeric)
        elif op == "group_nunique":
            arguments = permutations(categorical, 2)
        else:
            raise ValueError(f"unknown operator: {op}")
        for inputs in arguments:
            result = node(op, inputs, "categorical" if op == "combine" else "numeric")
            if result is not None:
                yield result


def bounded_candidates(candidates, limit, rng):
    """Reservoir sample the enumeration without storing the full search space."""
    reservoir = []
    total = 0
    for total, candidate in enumerate(candidates, start=1):
        if len(reservoir) < limit:
            reservoir.append(candidate)
        else:
            index = int(rng.integers(total))
            if index < limit:
                reservoir[index] = candidate
    return reservoir, total


def _category(values):
    # Typed JSON keys avoid delimiter collisions and mixed-type category aliases.
    return values.astype(object).map(
        lambda v: None if pd.isna(v) else json.dumps([type(v).__name__, str(v)]))


def _combine(left, right):
    # Operands are JSON texts, which are self-delimiting, so "[a,b]" is an
    # unambiguous key; vectorized string concatenation avoids a Python row loop.
    present = left.notna() & right.notna()
    joined = "[" + left.where(present, "") + "," + right.where(present, "") + "]"
    return joined.where(present, None).astype(object)


def _group_rank(keys, values, mapping, default=None):
    """Percentile of each value within its training group, one searchsorted per group.

    Keys without their own reference (unseen or long-tail) use ``default`` when given.
    """
    result = np.full(len(keys), np.nan)
    numbers = values.to_numpy(dtype=float)
    for key, positions in keys.groupby(keys.to_numpy(), sort=False).indices.items():
        reference = mapping.get(key, default)
        if reference is None or not len(reference):
            continue
        ranks = np.searchsorted(reference, numbers[positions], side="right") / len(reference)
        ranks[np.isnan(numbers[positions])] = np.nan
        result[positions] = ranks
    return pd.Series(result, index=keys.index)


def _group_statistic(keys, values, op, min_group_size, smoothing):
    """Training mapping plus a fallback for long-tail and unseen groups.

    Groups with fewer than ``min_group_size`` rows are pooled into one tail
    bucket. Statistics of the remaining groups are shrunk toward the global
    statistic with weight n / (n + smoothing) (empirical Bayes). Unseen and
    tail keys receive the pooled tail statistic, or the global statistic when
    no group is rare. With the defaults (1, 0) this is the raw group statistic
    and unseen keys map to NaN.
    """
    data = pd.DataFrame({"key": keys.to_numpy(), "value": values.to_numpy()}).dropna(subset=["key"])
    statistic = op.removeprefix("group_")
    legacy = min_group_size <= 1 and smoothing <= 0
    sizes = data.groupby("key").size()
    rare = set(sizes.index[sizes < min_group_size])
    tail = data[data["key"].isin(rare)]
    common = data[~data["key"].isin(rare)]
    if op == "group_rank":
        mapping = {key: np.sort(group.dropna().to_numpy(dtype=float))
                   for key, group in common.groupby("key")["value"]}
        source = tail if len(tail) else data
        default = None if legacy else np.sort(source["value"].dropna().to_numpy(dtype=float))
        return mapping, default
    grouped = common.groupby("key")["value"]
    raw = grouped.agg(statistic)
    if legacy:
        return raw.to_dict(), np.nan
    if statistic == "nunique":
        overall = float(data.groupby("key")["value"].nunique().mean()) if len(data) else np.nan
        pooled = float(tail.groupby("key")["value"].nunique().mean()) if len(tail) else overall
    else:
        overall = float(data["value"].agg(statistic)) if data["value"].notna().any() else np.nan
        pooled = float(tail["value"].agg(statistic)) if tail["value"].notna().any() else overall
    counts = grouped.count().astype(float)
    weight = counts / (counts + smoothing) if smoothing > 0 else pd.Series(1.0, index=counts.index)
    shrunk = weight * raw.astype(float) + (1 - weight) * overall
    # Statistics undefined for a group (e.g. std of one row) fall back to the prior.
    shrunk = shrunk.fillna(overall)
    return shrunk.to_dict(), (overall if np.isnan(pooled) else pooled)


class FeatureEvaluator:
    """Fit a feature DAG on training predictors, then freeze all learned mappings.

    ``min_group_size`` and ``smoothing`` control long-tail group statistics
    (see ``_group_statistic``); they only matter when fitting.
    """
    def __init__(self, nodes, min_group_size=1, smoothing=0.0):
        self.nodes = tuple(nodes)
        self.min_group_size = min_group_size
        self.smoothing = smoothing

    def fit_transform(self, X):
        self.state_ = {}
        return self._evaluate(X, fitting=True)

    def transform(self, X):
        if not hasattr(self, "state_"):
            raise ValueError("feature evaluator is not fitted")
        return self._evaluate(X, fitting=False)

    def _evaluate(self, X, fitting):
        cache = {}
        def evaluate(node):
            if node in cache:
                return cache[node]
            op = node.operator
            if op == "column":
                if node.kind == "numeric":
                    values = pd.to_numeric(X[node.column]).astype(float)
                elif node.kind == "text":
                    raw = X[node.column]
                    values = raw.astype(object).where(raw.notna(), None).map(
                        lambda v: v if v is None else str(v))
                else:
                    values = _category(X[node.column])
            else:
                args = [evaluate(child) for child in node.inputs]
                a = args[0]
                with np.errstate(all="ignore"):
                    if op == "ordinal": values = _category(a)
                    elif op == "abs": values = a.abs()
                    elif op == "log": values = np.log(a.where(a > 0))
                    elif op == "sqrt": values = np.sqrt(a.where(a >= 0))
                    elif op == "square": values = a * a
                    elif op == "sigmoid": values = pd.Series(expit(a.to_numpy()), index=X.index)
                    elif op == "round": values = a.round()
                    elif op == "residual": values = a - np.floor(a)
                    elif op == "text_length": values = a.str.len().astype(float)
                    elif op == "word_count": values = a.str.split().str.len().astype(float)
                    elif op == "add": values = a + args[1]
                    elif op == "subtract": values = a - args[1]
                    elif op == "multiply": values = a * args[1]
                    elif op == "divide": values = a / args[1].where(args[1] != 0)
                    elif op == "minimum": values = np.minimum(a, args[1])
                    elif op == "maximum": values = np.maximum(a, args[1])
                    elif op == "combine": values = _combine(a, args[1])
                    elif op in ("frequency", "combine_frequency"):
                        keys = a if op == "frequency" else _combine(a, args[1])
                        if fitting:
                            self.state_[node] = keys.value_counts(normalize=True, dropna=True).to_dict()
                        mapping = self.state_[node]
                        values = keys.map(mapping).astype(float).fillna(0.)
                    elif op.startswith("group_"):
                        b = args[1]
                        if fitting:
                            self.state_[node] = _group_statistic(
                                a, b, op, self.min_group_size, self.smoothing)
                        mapping, default = self.state_[node]
                        if op == "group_rank":
                            values = _group_rank(a, b, mapping, default)
                        else:
                            values = a.map(mapping).astype(float)
                            if not np.isnan(default):
                                # Unseen and long-tail keys get the pooled prior; missing keys stay NaN.
                                values = values.where(values.notna() | a.isna(), default)
                    else:
                        raise ValueError(f"unknown operator: {op}")
            if node.kind == "numeric":
                values = values.replace([np.inf, -np.inf], np.nan)
            cache[node] = values
            return values
        return pd.DataFrame({node.name: evaluate(node) for node in self.nodes}, index=X.index)
