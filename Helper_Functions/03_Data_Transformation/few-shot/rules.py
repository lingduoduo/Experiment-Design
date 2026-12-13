"""FeatLLM's constrained rule grammar: single-feature conditions only.

Allowed forms (paper, Section 3.1):
    categorical:  <feature> is in [<category>, ...]
    numerical:    <feature> (> | >= | < | <=) <number>
                  <feature> is within range of [<low>, <high>]

LLMs phrase these with synonyms ("greater than", "at least", "between 3 and
5", "is one of"). ``parse_condition`` normalizes the common ones and rejects
compound conditions (AND/OR, several features). Parsed rules compile to code
deterministically; only conditions it cannot read need the LLM translation
call, whose output is then checked to read exactly the declared feature.
"""
import ast
import re


import pandas as pd

_NUMBER = r"[-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
# Longest phrases first so "greater than or equal to" wins over "greater than".
_COMPARATORS = [
    (">=", ("greater than or equal to", "more than or equal to", "at least", "no less than",
            "not less than", ">=", "=>", "≥")),
    ("<=", ("less than or equal to", "at most", "no more than", "not more than",
            "not greater than", "<=", "=<", "≤")),
    (">", ("greater than", "more than", "larger than", "higher than", "above", "over",
           "exceeds", ">")),
    ("<", ("less than", "smaller than", "lower than", "fewer than", "below", "under", "<")),
]
_RANGE = re.compile(
    r"^(?:is\s+)?(?:with\s*in|in|between|from)?\s*(?:the\s+)?(?:range\s+(?:of\s+)?)?"
    rf"[\[(]?\s*({_NUMBER})\s*(?:,|and|to|-|–)\s*({_NUMBER})\s*[\])]?$", re.IGNORECASE)
_MEMBERSHIP = re.compile(
    r"^(?:is\s+)?(?:isin|in|one\s+of|any\s+of|among|in\s+the\s+set)\s*[:]?\s*[\[({](.*)[\])}]$",
    re.IGNORECASE)
_EQUALS = re.compile(r"^(?:is|==|=|equals|is\s+equal\s+to)\s+(.+)$", re.IGNORECASE)
_COMPOUND = re.compile(r"\b(?:and|or)\b|&&|\|\||\s&\s|\s\|\s", re.IGNORECASE)


class Unreadable(ValueError):
    """A single-feature condition the grammar cannot read; the LLM translates it."""


def _without_comparators(text):
    for _, phrases in _COMPARATORS:
        for phrase in phrases:
            text = re.sub(re.escape(phrase), " ", text, flags=re.IGNORECASE)
    return text


def _number(text):
    return float(text.replace(",", ""))


def _split_values(text):
    values = re.findall(r"'([^']*)'|\"([^\"]*)\"|([^,]+)", text)
    return [next(part for part in match if part).strip() for match in values
            if any(part.strip() for part in match)]


def _feature_prefix(condition, features):
    """The feature the condition starts with (longest name, case-insensitive)."""
    text = condition.strip().strip("`")
    lowered = text.lower()
    for name in sorted(features, key=len, reverse=True):
        for form in (name, f"`{name}`", f"'{name}'", f'"{name}"', f"[{name}]"):
            if lowered.startswith(form.lower()):
                rest = text[len(form):].strip().strip("`'\"").strip()
                return name, rest
    raise ValueError("condition must start with one of the listed feature names")


def _mentions(text, features):
    return {name for name in features
            if re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", text, re.IGNORECASE)}


def parse_condition(condition, metadata):
    """Parse one natural-language condition into a single-feature spec.

    ``metadata`` maps feature name -> {"type": "numerical"|"categorical",
    "values": training categories (categorical only)}. Returns
    ``{"feature", "op", ...}`` with op in {">", ">=", "<", "<=", "between", "in"}.
    Raises ValueError for compound conditions, unknown features, or category
    misuse, and its subclass ``Unreadable`` for a single numerical feature with
    phrasing the grammar does not know (left to LLM translation).
    """
    if not isinstance(condition, str) or not condition.strip():
        raise ValueError("empty condition")
    feature, rest = _feature_prefix(condition, metadata)
    others = _mentions(rest, metadata) - {feature}
    if others:
        raise ValueError(f"single-feature rules only; also mentions {sorted(others)}")
    kind = metadata[feature]["type"]
    range_match = _RANGE.match(rest)
    if kind == "numerical" and range_match:
        low, high = sorted((_number(range_match.group(1)), _number(range_match.group(2))))
        return {"feature": feature, "op": "between", "low": low, "high": high}
    membership = _MEMBERSHIP.match(rest)
    if not membership and _COMPOUND.search(_without_comparators(rest)):
        raise ValueError("single-feature rules only; AND/OR conditions are not allowed")
    if membership or (kind == "categorical" and _EQUALS.match(rest)):
        raw = _split_values(membership.group(1)) if membership else [_EQUALS.match(rest).group(1)]
        raw = [value.strip().strip("'\"") for value in raw if value.strip()]
        if not raw:
            raise ValueError("membership needs at least one category")
        if kind == "categorical":
            known = {str(v).strip().lower(): v for v in metadata[feature]["values"]}
            matched = [known[v.lower()] for v in raw if v.lower() in known]
            if not matched:
                raise ValueError(f"none of {raw} is a training category of {feature}")
            return {"feature": feature, "op": "in", "values": sorted(set(map(str, matched)))}
        try:
            return {"feature": feature, "op": "in", "values": sorted({_number(v) for v in raw})}
        except ValueError as exc:
            raise ValueError(f"numerical feature {feature} needs numeric values") from exc
    if kind == "categorical":
        raise ValueError(f"categorical feature {feature} only supports 'is in [categories]'")
    for op, phrases in _COMPARATORS:
        for phrase in phrases:
            pattern = rf"^(?:is\s+)?{re.escape(phrase)}\s*({_NUMBER})\s*$"
            match = re.match(pattern, rest, re.IGNORECASE)
            if match:
                return {"feature": feature, "op": op, "value": _number(match.group(1))}
    raise Unreadable(f"unreadable condition for numerical feature {feature}: {rest!r}")


def rule_code(rule_id, spec):
    """Deterministic, allowlisted Python for one parsed rule (missing -> 0)."""
    column = f"df[{spec['feature']!r}]"
    if spec["op"] == "in":
        values = spec["values"]
        if values and isinstance(values[0], str):
            expression = f"{column}.astype(str).isin({values!r}) & {column}.notna()"
        else:
            expression = f"pd.to_numeric({column}, errors='coerce').isin({values!r})"
    else:
        number = f"pd.to_numeric({column}, errors='coerce')"
        if spec["op"] == "between":
            expression = f"{number}.between({spec['low']!r}, {spec['high']!r})"
        else:
            expression = f"{number} {spec['op']} {spec['value']!r}"
    return f"out[{rule_id!r}] = ({expression}).fillna(False).astype(int)"


def check_single_feature(code, rules):
    """Every statement must assign one rule from exactly its declared feature."""
    expected = {rule["id"]: rule.get("feature") for rule in rules}
    for statement in ast.parse(code).body:
        target = statement.targets[0] if isinstance(statement, ast.Assign) and \
            len(statement.targets) == 1 else None
        if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                and target.value.id == "out" and isinstance(target.slice, ast.Constant)):
            raise ValueError("each statement must be out['<rule id>'] = <expression>")
        rule_id = target.slice.value
        if rule_id not in expected:
            raise ValueError(f"unknown rule id {rule_id!r}")
        reads = {node.slice.value for node in ast.walk(statement.value)
                 if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                 and node.value.id == "df" and isinstance(node.slice, ast.Constant)}
        if len(reads) != 1:
            raise ValueError(f"rule {rule_id!r} must read exactly one feature, read {sorted(reads)}")
        if expected[rule_id] is not None and reads != {expected[rule_id]}:
            raise ValueError(f"rule {rule_id!r} declares {expected[rule_id]!r} but reads {sorted(reads)}")


def diagnose(Z, rule_ids, rule_classes):
    """Rules the paper leaves to the linear head: constant, duplicate, contradictory.

    Columns are compared on the training rows. ``duplicate`` repeats an earlier
    rule of the same class; ``contradiction`` equals a rule of another class.
    """
    constant, duplicate, contradiction, seen = [], [], [], {}
    for index, (rule_id, klass) in enumerate(zip(rule_ids, rule_classes)):
        column = Z[:, index]
        if column.min() == column.max():
            constant.append(rule_id)
            continue
        key = column.tobytes()
        for other, other_class in seen.get(key, []):
            (duplicate if other_class == klass else contradiction).append([other, rule_id])
        seen.setdefault(key, []).append((rule_id, klass))
    return {"constant": constant, "duplicate": duplicate, "contradiction": contradiction}


def metadata_index(X, columns):
    """Feature name -> type and training categories, for parsing."""
    index = {}
    for name in columns:
        column = X[name]
        if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            index[name] = {"type": "numerical"}
        else:
            index[name] = {"type": "categorical",
                           "values": [str(v) for v in pd.unique(column.dropna())]}
    return index


__all__ = ["Unreadable", "parse_condition", "rule_code", "check_single_feature", "diagnose", "metadata_index"]
