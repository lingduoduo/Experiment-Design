"""Bounded symbolic feature construction and physical-dimension constraints."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import combinations

import numpy as np
import pandas as pd
import sympy as sp

TRANSFORMATIONS = ("log", "sqrt", "reciprocal", "square", "cube", "abs", "exp")
SUPPORTED_TRANSFORMATIONS = TRANSFORMATIONS + ("exp2", "sin", "cos")
COMBINATIONS = ("add", "subtract", "multiply", "divide")


def _dimension(mapping):
    return tuple(sorted((str(key), Fraction(str(value))) for key, value in mapping.items() if value))


def _combine_dimensions(a, b, sign=1):
    result = dict(a)
    for key, value in b:
        result[key] = result.get(key, Fraction(0)) + sign * value
    return _dimension(result)


def _power_dimension(dimension, power):
    return _dimension({key: value * power for key, value in dimension})


@dataclass(frozen=True)
class Expression:
    symbolic: object
    operation: str
    inputs: tuple = ()
    base_column: str | None = None
    dimension: tuple = ()
    step: int = 0

    @property
    def name(self):
        if self.operation == "input":
            return self.base_column
        return "af_" + hashlib.sha256(str(self.symbolic).encode()).hexdigest()[:16]


def parse_units(columns, units):
    """Convert supplied multiplicative units to SI magnitudes and dimensions."""
    units = {} if units is None else units
    if not isinstance(units, dict) or not set(units).issubset(columns):
        raise ValueError("units must map numeric input column names to unit strings")
    if not units:
        return {c: 1.0 for c in columns}, {c: () for c in columns}
    try:
        import pint
    except ImportError as exc:
        raise ImportError("Physical units require the optional dependency: pip install pint") from exc
    registry = pint.UnitRegistry()
    scales, dimensions = {}, {}
    for column in columns:
        unit = units.get(column, "dimensionless")
        zero = registry.Quantity(0, unit).to_base_units()
        one = registry.Quantity(1, unit).to_base_units()
        if not np.isclose(zero.magnitude, 0):
            raise ValueError("offset units are unsupported; convert them to multiplicative units first")
        scales[column] = float(one.magnitude)
        dimensions[column] = _dimension(one.dimensionality)
    return scales, dimensions


def pi_groups(inputs):
    """Dimensionless products from a rational dimensional-matrix nullspace."""
    dimensional = [node for node in inputs if node.dimension]
    if not dimensional:
        return []
    dimensions = sorted({key for node in dimensional for key, _ in node.dimension})
    matrix = sp.Matrix([[sp.Rational(dict(node.dimension).get(key, 0)) for node in dimensional]
                        for key in dimensions])
    result = []
    for vector in matrix.nullspace():
        denominator = sp.ilcm(*[int(value.q) for value in vector]) if len(vector) > 1 else int(vector[0].q)
        powers = tuple(int(value * denominator) for value in vector)
        expression = sp.Mul(*[node.symbolic ** power for node, power in zip(dimensional, powers)])
        result.append(Expression(expression, "pi", tuple(zip(dimensional, powers))))
    return result


def make_expression(operation, inputs, step):
    a = inputs[0]
    x = a.symbolic
    dimension = a.dimension
    if operation in {"log", "exp", "exp2", "sin", "cos"} and dimension:
        return None
    if operation == "log": symbolic = sp.log(x)
    elif operation == "sqrt": symbolic, dimension = sp.sqrt(x), _power_dimension(dimension, Fraction(1, 2))
    elif operation == "reciprocal": symbolic, dimension = 1 / x, _power_dimension(dimension, -1)
    elif operation == "square": symbolic, dimension = x ** 2, _power_dimension(dimension, 2)
    elif operation == "cube": symbolic, dimension = x ** 3, _power_dimension(dimension, 3)
    elif operation == "abs": symbolic = sp.Abs(x)
    elif operation == "exp": symbolic = sp.exp(x)
    elif operation == "exp2": symbolic = 2 ** x
    elif operation == "sin": symbolic = sp.sin(x)
    elif operation == "cos": symbolic = sp.cos(x)
    else:
        b = inputs[1]
        y = b.symbolic
        if operation in {"add", "subtract"} and dimension != b.dimension:
            return None
        if operation == "add": symbolic = x + y
        elif operation == "subtract": symbolic = x - y
        elif operation == "multiply": symbolic, dimension = x * y, _combine_dimensions(dimension, b.dimension)
        elif operation == "divide": symbolic, dimension = x / y, _combine_dimensions(dimension, b.dimension, -1)
        else: raise ValueError(f"unsupported operation: {operation}")
    return Expression(symbolic, operation, tuple(inputs), dimension=dimension, step=step)


def evaluate_expression(node, base, cache):
    if node in cache:
        return cache[node]
    operation = node.operation
    with np.errstate(all="ignore"):
        if operation == "input":
            values = base[node.base_column].to_numpy(dtype=float)
        elif operation == "pi":
            values = np.ones(len(base))
            for child, power in node.inputs:
                values = values * evaluate_expression(child, base, cache) ** power
        else:
            args = [evaluate_expression(child, base, cache) for child in node.inputs]
            x = args[0]
            if operation == "log": values = np.log(np.where(x > 0, x, np.nan))
            elif operation == "sqrt": values = np.sqrt(np.where(x >= 0, x, np.nan))
            elif operation == "reciprocal": values = 1 / np.where(x != 0, x, np.nan)
            elif operation == "square": values = x * x
            elif operation == "cube": values = x ** 3
            elif operation == "abs": values = np.abs(x)
            elif operation == "exp": values = np.exp(x)
            elif operation == "exp2": values = np.exp2(x)
            elif operation == "sin": values = np.sin(x)
            elif operation == "cos": values = np.cos(x)
            elif operation == "add": values = x + args[1]
            elif operation == "subtract": values = x - args[1]
            elif operation == "multiply": values = x * args[1]
            elif operation == "divide": values = x / np.where(args[1] != 0, args[1], np.nan)
            else: raise ValueError(f"unsupported operation: {operation}")
    values = np.asarray(values, dtype=float)
    values = np.where(np.isfinite(values), values, np.nan)
    cache[node] = values
    return values


def _sample_operations(features, step, transformations, combinations_, limit, rng, final=False):
    # At the final step a sum/difference can neither be selected (top-level Add)
    # nor expanded further, so only products/ratios are generated there, as in
    # the reference implementation.
    if final:
        combinations_ = tuple(op for op in combinations_ if op in {"multiply", "divide"})

    def candidates():
        if step % 2:
            for feature in features:
                for operation in transformations:
                    yield operation, (feature,)
        else:
            for a, b in combinations(features, 2):
                for operation in combinations_:
                    yield operation, (a, b)
                    if operation in {"subtract", "divide"}:
                        yield operation, (b, a)
    sampled, total = [], 0
    for total, candidate in enumerate(candidates(), 1):
        if len(sampled) < limit:
            sampled.append(candidate)
        else:
            index = int(rng.integers(total))
            if index < limit:
                sampled[index] = candidate
    return sampled, total


# Reference-implementation guards: skip a transformation whose training input
# would produce overflow-prone magnitudes, instead of imputing most of its values.
_DOMAIN_GUARDS = {
    "exp": lambda x: np.nanmax(x) < 10,
    "exp2": lambda x: np.nanmax(x) < 50,
    "square": lambda x: np.nanmax(np.abs(x)) < 1e6,
    "cube": lambda x: np.nanmax(np.abs(x)) < 1e4,
}


def _abs_correlation(values, others):
    """Largest absolute Pearson correlation between one column and several."""
    if not len(others):
        return 0.
    stacked = np.column_stack([values] + list(others))
    centered = stacked - stacked.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    if norms[0] <= 1e-12:
        return 1.
    norms = np.where(norms > 1e-12, norms, np.inf)
    correlations = centered[:, 1:].T @ centered[:, 0] / (norms[1:] * norms[0])
    return float(np.max(np.abs(correlations)))


def _affine_key(values):
    """Hash identifying a column up to affine rescaling (|corr| == 1)."""
    centered = values - values.mean()
    scale = np.abs(centered).max()
    if scale <= 1e-12:
        return None
    normalized = centered / scale
    pivot = normalized[np.argmax(np.abs(normalized) > 1e-6)]
    normalized = np.round(normalized * np.sign(pivot), 8) + 0.  # + 0. folds -0.0 into 0.0
    return hashlib.sha256(normalized.tobytes()).digest()


def construct_features(base, inputs, *, steps, transformations, combinations_,
                       max_generated, max_candidates, min_finite_fraction, rng, include_pi,
                       parent_correlation=0.95, original_correlation=0.9):
    """Generate the feature pool before any target-dependent selection.

    Every admitted feature can be expanded in later steps, but only *selectable*
    features enter the returned pool, following the reference implementation:
    a feature is not selectable if it is (almost) a rescaled parent
    (|corr| >= ``parent_correlation``), if it is a top-level sum/difference
    (a linear model already represents it), or if it is highly correlated with an
    original input (|corr| >= ``original_correlation``).

    Constant columns and columns that equal an earlier feature up to an affine
    rescaling (for example ``log(x**2)`` and ``log(x)``) are never admitted.
    The ``max_generated`` budget is spread over the remaining steps, so an early
    binary step cannot use it all and starve later steps.
    """
    features = list(inputs)
    known = {node.symbolic for node in features}
    cache, medians, history = {}, {}, []
    data = {node.name: evaluate_expression(node, base, cache) for node in inputs}
    selectable = set()
    seen = {_affine_key(values) for values in data.values()} - {None}
    rejected = {"constant": 0, "duplicate": 0}

    def admit(node):
        if node is None or not node.symbolic.free_symbols or node.symbolic in known:
            return False
        if node.operation in _DOMAIN_GUARDS:
            parent = data[node.inputs[0].name]
            if not _DOMAIN_GUARDS[node.operation](parent):
                return False
        values = evaluate_expression(node, base, cache)
        finite = np.isfinite(values)
        if finite.mean() < min_finite_fraction or not finite.any():
            cache.pop(node, None)
            return False
        median = float(np.median(values[finite]))
        filled = np.where(finite, values, median)
        key = _affine_key(filled)
        if key is None or np.std(filled) <= 1e-12:
            cache.pop(node, None)
            rejected["constant"] += 1
            return False
        if key in seen:
            cache.pop(node, None)
            rejected["duplicate"] += 1
            return False
        if node.name in data:
            raise ValueError("generated feature name collides with a base feature")
        parents = [] if node.operation == "pi" else [data[child.name] for child in node.inputs]
        if _abs_correlation(filled, parents) >= 1 - 1e-9:
            cache.pop(node, None)  # numerically identical to a parent: useless even to expand
            return False
        medians[node.name] = median
        seen.add(key)
        known.add(node.symbolic)
        features.append(node)
        data[node.name] = filled
        if _abs_correlation(filled, parents) < parent_correlation and not isinstance(node.symbolic, sp.Add):
            selectable.add(node.name)
        return True

    if include_pi:
        for node in pi_groups(inputs):
            if len(features) - len(inputs) >= max_generated:
                break
            admit(node)
    for step in range(1, steps + 1):
        remaining = max_generated - (len(features) - len(inputs))
        if remaining <= 0:
            break
        # Fair share of what is left; unused allowance carries to later steps.
        allowance = remaining if step == steps else max(1, remaining // (steps - step + 1))
        candidates, total = _sample_operations(features, step, transformations, combinations_,
                                               max_candidates, rng, final=step == steps)
        accepted = 0
        before = dict(rejected)
        for operation, operands in candidates:
            if accepted >= allowance:
                break
            if admit(make_expression(operation, operands, step)):
                accepted += 1
        history.append({"step": step, "type": "unary" if step % 2 else "binary",
                        "enumerated": total, "sampled": len(candidates), "accepted": accepted,
                        "allowance": allowance,
                        "constant": rejected["constant"] - before["constant"],
                        "duplicate": rejected["duplicate"] - before["duplicate"]})
    originals = [data[node.name] for node in inputs]
    pool = [node for node in features[len(inputs):] if node.name in selectable
            and _abs_correlation(data[node.name], originals) < original_correlation]
    history.append({"step": "filter", "generated": len(features) - len(inputs),
                    "selectable": len(pool)})
    pool = list(inputs) + pool
    return pool, pd.DataFrame({node.name: data[node.name] for node in pool}, index=base.index), \
        medians, history
