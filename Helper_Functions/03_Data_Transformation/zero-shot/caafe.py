"""CAAFE: Context-Aware Automated Feature Engineering with LLMs.

Implements the loop of Hollmann, Müller & Hutter (2023),
"Large Language Models for Automated Data Science: Introducing CAAFE for
Context-Aware Automated Feature Engineering" (https://arxiv.org/abs/2305.03403):

1. Describe the dataset to an LLM: optional user-written context, column names,
   dtypes, missing-value rates, and sample values (training rows only), plus a
   code template with chain-of-thought instructions (meaning and usefulness ->
   used columns -> sample values -> code).
2. The LLM writes one commented pandas code block that adds semantically
   meaningful features or drops redundant ones, explaining each change.
3. The block is parsed and checked against an operation allowlist; columns it
   reads must exist. Errors are fed back to the next iteration.
4. The block runs on every train/validation split (never on the full frame
   before splitting) and a downstream classifier (e.g. TabPFN) is scored. It is
   kept only if the average of mean(delta accuracy) and mean(delta ROC AUC)
   over the splits is positive; otherwise it is rolled back.
5. An accepted block's transformed splits become the next iteration's input,
   and the accepted program is replayed on future data before prediction.

``evaluate_caafe`` repeats the paper's final protocol: 50/50 splits over five
random seeds, comparing the base classifier with and without CAAFE.

Generated code is checked against an AST allowlist and run in a spawned child
process with a timeout. This is defense in depth, not a security sandbox; run
untrusted providers or prompts inside an isolated OS/container account.
"""
from __future__ import annotations

import ast
import json
import multiprocessing as mp
import numbers
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, get_scorer, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.utils.validation import check_is_fitted

# ---------------------------------------------------------------------------
# Generated-code allowlist: no imports, arbitrary calls, file/network access,
# or Python reflection.
# ---------------------------------------------------------------------------
_METHODS = {
    "astype", "fillna", "replace", "clip", "round", "abs", "isin", "isna", "notna",
    "where", "mask", "map", "drop", "copy", "sum", "mean", "min", "max", "median",
    "std", "var", "count", "nunique", "transform", "groupby", "rank", "quantile",
    "lower", "upper", "strip", "contains", "startswith", "endswith", "len", "split",
    "get", "extract", "slice", "floor", "ceil", "total_seconds", "between", "to_numpy",
}
_ACCESSORS = {"str", "dt", "loc", "iloc", "index", "columns", "shape", "day", "month",
              "year", "dayofweek", "dayofyear", "hour", "minute", "days", "quarter",
              "is_month_end", "is_month_start"}
_NUMPY = {"where", "select", "log", "log1p", "sqrt", "exp", "abs", "minimum", "maximum",
          "clip", "isfinite", "isnan", "nan", "inf"}
_PANDAS = {"to_datetime", "to_numeric", "cut", "qcut", "Series", "DataFrame", "concat"}
_BUILTINS = {"int": int, "float": float, "str": str, "bool": bool, "len": len,
             "range": range, "enumerate": enumerate, "zip": zip, "list": list,
             "dict": dict, "tuple": tuple, "abs": abs, "min": min, "max": max,
             "sum": sum, "round": round}
# pandas resolves string arguments of ``transform`` to arbitrary methods
# (e.g. ``transform("to_csv", 0, path)`` writes a file), so only these
# aggregation names are accepted there.
_TRANSFORM_FUNCS = {"sum", "mean", "min", "max", "median", "std", "var", "count",
                    "nunique", "rank", "first", "last", "size", "prod", "cumsum",
                    "cumprod", "cummin", "cummax", "cumcount"}
_NODES = {
    ast.Module, ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.If, ast.Pass,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.Subscript, ast.Slice,
    ast.List, ast.Tuple, ast.Dict, ast.Set, ast.Attribute, ast.Call, ast.keyword,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.BitAnd, ast.BitOr, ast.BitXor, ast.Invert, ast.USub, ast.UAdd,
    ast.And, ast.Or, ast.Not, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
    ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
}


def _check_transform_call(node):
    funcs = node.args[:1] + [k.value for k in node.keywords if k.arg == "func"]
    if not funcs:
        raise ValueError("transform requires an aggregation name")
    for func in funcs:
        if isinstance(func, ast.Constant) and func.value in _TRANSFORM_FUNCS:
            continue
        if isinstance(func, ast.Name) and func.id in _BUILTINS:
            continue
        raise ValueError("transform accepts only: " + ", ".join(sorted(_TRANSFORM_FUNCS)))


def _check_code(code):
    if not isinstance(code, str) or not code.strip() or len(code) > 30000:
        raise ValueError("code must contain 1–30000 characters")
    tree = ast.parse(code)
    if len(list(ast.walk(tree))) > 5000:
        raise ValueError("code is too complex")
    for node in ast.walk(tree):
        if type(node) not in _NODES:
            raise ValueError(f"unsupported Python syntax: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError("private names are forbidden")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in {"pd", "np", *_BUILTINS}:
            raise ValueError("cannot overwrite execution helpers")
        if isinstance(node, ast.Attribute):
            if isinstance(node.ctx, ast.Store):
                raise ValueError("assign columns using df['name'], not attributes")
            root = node.value.id if isinstance(node.value, ast.Name) else None
            allowed = _NUMPY if root == "np" else _PANDAS if root == "pd" else _METHODS | _ACCESSORS
            if node.attr not in allowed:
                raise ValueError(f"unsupported attribute: {node.attr}")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _BUILTINS:
                    raise ValueError(f"unsupported function: {node.func.id}")
            elif not isinstance(node.func, ast.Attribute):
                raise ValueError("indirect calls are forbidden")
            elif node.func.attr == "transform":
                _check_transform_call(node)
    return tree


# ---------------------------------------------------------------------------
# Execution: one spawned worker runs a program on many row subsets.
# ---------------------------------------------------------------------------
def _execute(program, frame):
    namespace = {"__builtins__": _BUILTINS, "df": frame.copy(deep=True), "np": np, "pd": pd}
    exec(program, namespace)
    result = namespace["df"]
    if not isinstance(result, pd.DataFrame) or result.empty:
        raise ValueError("code must leave a nonempty DataFrame named df")
    if len(result) != len(frame) or not result.index.equals(frame.index):
        raise ValueError("code must preserve row count, order, and index")
    if not result.columns.is_unique or not all(isinstance(c, str) for c in result.columns):
        raise ValueError("generated columns must have unique string names")
    numeric = result.select_dtypes(include="number").columns
    result[numeric] = result[numeric].replace([np.inf, -np.inf], np.nan)
    return result


def _worker(connection, code, frame, row_sets):
    try:
        program = compile(_check_code(code), "<caafe-generated>", "exec")
        # ``frame`` is either one DataFrame indexed by row_sets, or a list of
        # already-transformed frames (row_sets is then None).
        targets = frame if row_sets is None else [
            frame if rows is None else frame.iloc[rows] for rows in row_sets]
        outputs = [_execute(program, target) for target in targets]
        connection.send((True, outputs))
    except Exception as exc:
        connection.send((False, f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def _validate_timeout(timeout):
    if (not isinstance(timeout, numbers.Real) or isinstance(timeout, bool)
            or not np.isfinite(timeout) or timeout <= 0):
        raise ValueError("timeout must be positive and finite")


def _run_batch(code, frame, row_sets, timeout):
    """Run ``code`` separately on ``frame.iloc[rows]`` for each entry of row_sets.

    Each subset is transformed independently (no state is shared between them),
    so transformations on validation rows never see training rows. One process
    is spawned per batch; the deadline is ``timeout`` per subset.
    """
    _check_code(code)
    _validate_timeout(timeout)
    count = len(frame) if row_sets is None else len(row_sets)
    # Spawn avoids inheriting threaded ML runtime state. Keep application calls
    # under an `if __name__ == '__main__'` guard when using scripts.
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(writer, code, frame, row_sets), daemon=True)
    deadline = timeout * count
    try:
        process.start()
        writer.close()
        if not reader.poll(deadline):
            raise TimeoutError(f"generated code exceeded {timeout} seconds per execution")
        try:
            success, result = reader.recv()
        except EOFError as exc:
            raise RuntimeError("generated-code worker exited without a result") from exc
        if not success:
            raise ValueError(result)
        return result
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join()
        reader.close()
        writer.close()


def _run_frames(code, frames, timeout):
    """Run ``code`` independently on each frame of a list (one worker)."""
    return _run_batch(code, list(frames), None, timeout)


def run_feature_code(code, frame, timeout=10.0):
    """Execute allowlisted Python in a child process, preserving the input frame.

    Not an OS security sandbox. The timeout limits execution duration, not memory.
    """
    return _run_batch(code, frame, [None], timeout)[0]


# ---------------------------------------------------------------------------
# Downstream model and evaluation.
# ---------------------------------------------------------------------------
def _categorical_strings(values):
    return pd.DataFrame(values).astype(object).where(pd.notna(values), np.nan).map(
        lambda value: str(value) if pd.notna(value) else np.nan
    )


def _base_estimator(base_classifier, random_state):
    """RandomForest by default; "tabpfn" loads the paper's evaluation model."""
    if base_classifier is None:
        return RandomForestClassifier(n_estimators=100, random_state=random_state)
    if isinstance(base_classifier, str):
        if base_classifier != "tabpfn":
            raise ValueError('base_classifier must be an sklearn classifier, None, or "tabpfn"')
        try:
            from tabpfn import TabPFNClassifier
        except ImportError as exc:
            raise ImportError('base_classifier="tabpfn" needs: pip install tabpfn') from exc
        return TabPFNClassifier(random_state=random_state)
    return base_classifier


def _model(frame, estimator):
    numeric = list(frame.select_dtypes(include=["number", "bool"]).columns)
    categorical = [c for c in frame if c not in numeric]
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("categorical", make_pipeline(
            FunctionTransformer(_categorical_strings),
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    return make_pipeline(preprocessing, clone(estimator))


def _validate_frame(frame):
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("predictors must be a nonempty DataFrame with unique columns")
    if not all(isinstance(c, str) for c in frame):
        raise ValueError("column names must be strings")


def _validate_target(frame, target):
    if np.asarray(target).ndim != 1 or len(frame) != len(target) or pd.isna(target).any():
        raise ValueError("target must be one-dimensional, nonmissing, and match row count")
    if isinstance(target, pd.Series) and not target.index.equals(frame.index):
        raise ValueError("target Series index must match predictor index")
    if isinstance(target, pd.Series) and target.name in frame.columns:
        raise ValueError("remove the named target column from predictors")
    return np.asarray(target)


def _metrics(model, X, y, scoring):
    if scoring != "caafe":
        return {scoring: float(get_scorer(scoring)(model, X, y))}
    accuracy = accuracy_score(y, model.predict(X))
    probabilities = model.predict_proba(X)
    classes = model.classes_
    auc = roc_auc_score(y, probabilities[:, 1]) if len(classes) == 2 else roc_auc_score(
        y, probabilities, labels=classes, multi_class="ovr", average="macro")
    return {"accuracy": float(accuracy), "roc_auc": float(auc)}


def _score_parts(parts, y, splits, estimator, scoring):
    """Fit and score the classifier on transformed (train, valid) split pairs."""
    scores, schema = [], None
    for (train_idx, valid_idx), (train, valid) in zip(splits, parts):
        if list(train.columns) != list(valid.columns):
            raise ValueError("generated schema differs between training and validation")
        if schema is not None and schema != list(train.columns):
            raise ValueError("generated schema differs across validation splits")
        schema = list(train.columns)
        model = _model(train, estimator)
        model.fit(train, y[train_idx])
        scores.append(_metrics(model, valid, y[valid_idx], scoring))
    means = {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}
    if not all(np.isfinite(v) for v in means.values()):
        raise ValueError("evaluation produced a nonfinite score")
    return means, scores, schema


def _apply_block(block, parts, full, timeout):
    """Run one code block on every cached split pair and the full training frame.

    Each frame is transformed separately (no shared state), so validation rows
    never see training rows. Returns the new parts and full frame.
    """
    frames = [frame for pair in parts for frame in pair] + [full]
    outputs = _run_frames(block, frames, timeout)
    new_parts = list(zip(outputs[0:-1:2], outputs[1:-1:2]))
    new_full = outputs[-1]
    if list(new_full.columns) != list(new_parts[0][0].columns):
        raise ValueError("full-training schema differs from validation schema")
    return new_parts, new_full


def _deltas(candidate, current):
    """Per-metric mean over splits of candidate minus current split scores."""
    return {key: float(np.mean([c[key] - b[key] for c, b in zip(candidate, current)]))
            for key in candidate[0]}


def _column_reads(tree):
    """Constant column names read through df[...] / df.loc[..., ...] in source order."""
    reads, writes = [], set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "df":
            key = node.slice
            names = [key] if isinstance(key, ast.Constant) else list(key.elts) if isinstance(key, (ast.List, ast.Tuple)) else []
            for item in names:
                if isinstance(item, ast.Constant) and isinstance(item.value, str):
                    (writes.add if isinstance(node.ctx, ast.Store) else reads.append)(item.value)
    return reads, writes


def _check_columns(code, columns):
    """Reject blocks that read columns which neither exist nor are created first."""
    reads, writes = _column_reads(ast.parse(code))
    missing = sorted({name for name in reads if name not in columns and name not in writes})
    if missing:
        raise ValueError(f"unknown columns {missing}; available columns: {list(columns)}")
    return sorted(set(name for name in reads if name in columns))


# ---------------------------------------------------------------------------
# Prompting (follows the prompt structure in the CAAFE paper's appendix).
# ---------------------------------------------------------------------------
def _short(value, limit):
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _describe_columns(frame, columns, n_samples, random_state):
    """One line per column: dtype, NaN frequency, and sample values (training rows only)."""
    rows = frame.sample(min(n_samples, len(frame)), random_state=random_state) if n_samples else frame.iloc[:0]
    lines = []
    for name in columns:
        column = frame[name]
        line = f"{name} ({column.dtype}): NaN-freq [{column.isna().mean():.0%}]"
        if n_samples:
            samples = ", ".join(repr(_short(v, 40)) if isinstance(v, str) else _short(v, 40)
                                for v in rows[name].tolist())
            line += f", Samples [{samples}]"
        lines.append(line)
    return "\n".join(lines)


def _feedback_lines(history, window):
    lines = []
    for record in history[-window:] if window else []:
        status = "ACCEPTED" if record["accepted"] else "REJECTED"
        line = f"Iteration {record['iteration']}: {status}"
        if "metrics" in record:
            metrics = ", ".join(f"{k}={v:.4f}" for k, v in record["metrics"].items())
            line += f" ({metrics}; improvement {record['improvement']:+.4f})"
        if "error" in record:
            line += f"\n  Error: {_short(record['error'], 400)}"
        if "code" in record and not record["accepted"]:
            line += "\n  Code:\n" + _short(record["code"], 1200)
        lines.append(line)
    return "\n".join(lines) or "None yet."


def build_prompt(*, dataset_description, target_name, column_summary, n_rows,
                 current_columns, accepted_code, metrics, history,
                 feedback_window=10):
    """Return the CAAFE prompt for the next code block."""
    metric_text = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
    description = (dataset_description or "").strip() or (
        "No description was provided. Infer each column's meaning from its name, "
        "dtype, and sample values, and state your assumptions in the comments.")
    return f"""\
The dataframe `df` is loaded and in memory. Columns are also named attributes.
Description of the dataset in `df` (column dtypes might be inaccurate):
\"\"\"{description}\"\"\"

Columns in `df` (true feature dtypes listed here):
{column_summary}

This code was written by an expert data scientist working to improve predictions. \
It is a snippet of code that adds new columns to the dataset.
Number of samples (rows) in training dataset: {n_rows}

This code generates additional columns that are useful for a downstream \
classification algorithm predicting "{target_name}".
Additional columns add new semantic information, that is they use real world \
knowledge on the dataset. They can e.g. be feature combinations, transformations, \
or bins where the new column is a function of existing columns of the same row.
The scale of columns and offset does not matter. Make sure all used columns exist. \
Follow the above description of columns closely and consider the datatypes and \
meanings of classes.
This code also drops columns, if these may be redundant and hurt the predictive \
performance of the downstream classifier (feature selection). Dropping columns may \
help as the chance of overfitting is lower, especially if the dataset is small.
The classifier is trained on the dataset with the generated columns and evaluated \
on held-out validation splits; the score is the mean of {', '.join(metrics)}. \
A code block is kept only if it improves that score.
Added columns can be used in later code blocks; dropped columns are not available anymore.

Think step by step, in this order, for every added column, writing each step as a comment:
1. State what the feature means and why it helps predict "{target_name}".
2. List the existing columns it uses.
3. Copy three sample values of each used column from the column list above.
4. Only then write the code.

Code formatting for each added column:
# (Feature name and description)
# Usefulness: (Why this adds useful real world knowledge to classify "{target_name}" according to dataset description and attributes.)
# Used columns: ['a', 'b']
# Input samples: (Three samples of the columns used in the following code, e.g. 'a': [1, 2, 3], 'b': [4, 5, 6])
df['new_column'] = ...

Code formatting for dropping columns:
# Explanation why the column XX is dropped
df.drop(columns=['XX'], inplace=True)

Execution rules:
- `df` holds predictors only (no target); `pd` and `np` are available. Never use the target.
- Preserve every row, the row order, and the index. Produce the same columns on unseen data.
- Validation rows are transformed separately, so prefer row-wise expressions and fixed \
domain thresholds over statistics learned from the data.
- Your block runs on the output of the accepted code. Variables defined in earlier blocks \
are not available; only the columns listed below are.
- No imports, function definitions, lambdas, comprehensions, private attributes, or file/network access.
- Allowed DataFrame/Series methods: {', '.join(sorted(_METHODS))}.
- Allowed numpy members: {', '.join(sorted(_NUMPY))}. Allowed pandas functions: {', '.join(sorted(_PANDAS))}.
- `transform` accepts only: {', '.join(sorted(_TRANSFORM_FUNCS))}.

Current columns: {current_columns}
Current validation score: {metric_text}
Already accepted code (do not repeat it; its output is your `df`):
{accepted_code or '# none'}

Feedback on previous code blocks:
{_feedback_lines(history, feedback_window)}

Write the NEXT code block: generate one or a few useful features and/or drop redundant \
columns, fixing any error reported above. Return a JSON object only:
{{"code": "<python code following the formatting above>", \
"features": [{{"name": "<created, modified or dropped column>", \
"explanation": "<one sentence: why it is useful>", "used_columns": ["<existing column>"]}}]}}"""


# ---------------------------------------------------------------------------
# Response parsing: JSON (preferred) or a paper-style ```python block.
# ---------------------------------------------------------------------------
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


_FIELD = re.compile(r"^(usefulness|used columns|input samples)\s*:\s*(.*)$", re.IGNORECASE)


def _comment_fields(comments):
    """Structured fields of the paper's comment template, when present."""
    fields = {}
    for comment in comments:
        match = _FIELD.match(comment)
        if not match:
            if comment and "description" not in fields:
                fields["description"] = comment
            continue
        key, value = match.group(1).lower(), match.group(2).strip()
        if key == "usefulness":
            fields["usefulness"] = value
        elif key == "input samples":
            fields["input_samples"] = value
        else:
            fields["used_columns"] = re.findall(r"['\"]([^'\"]+)['\"]", value) or \
                [part.strip() for part in value.strip("[]").split(",") if part.strip()]
    return fields


def _explanations_from_comments(code):
    """Name each assigned/dropped column and explain it with the preceding comments."""
    lines = code.splitlines()
    features, comments = [], []
    tree = ast.parse(code)
    by_line = {}
    for node in tree.body:
        names = []
        if isinstance(node, ast.Assign):
            names = [t.slice.value for t in node.targets if isinstance(t, ast.Subscript)
                     and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str)]
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Attribute) and call.func.attr == "drop":
                for kw in call.keywords:
                    if kw.arg == "columns" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        names = [e.value for e in kw.value.elts if isinstance(e, ast.Constant)]
        if names:
            by_line[node.lineno] = names
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            comments.append(stripped.lstrip("#").strip())
        elif number in by_line:
            explanation = " ".join(c for c in comments if c)
            fields = _comment_fields(comments)
            for name in by_line[number]:
                features.append({"name": str(name), "explanation": explanation, **fields})
            comments = []
    if not features or not all(f["explanation"] for f in features):
        raise ValueError("explain every created or dropped column in a preceding comment")
    return features


def _parse_response(response):
    if not isinstance(response, str):
        raise ValueError("LLM adapter must return text")
    text = response.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    if text.startswith("{"):
        proposal = json.loads(text)
        if not isinstance(proposal, dict):
            raise ValueError("response must be a JSON object")
        code, explanations = proposal.get("code"), proposal.get("features")
        _check_code(code)
    else:
        # Paper-style response: a fenced python block (optionally ending in ```end).
        match = _FENCE.search(text.replace("```end", "```"))
        code = match.group(1).strip() if match else text
        _check_code(code)
        explanations = _explanations_from_comments(code)
    if not isinstance(explanations, list) or not explanations:
        raise ValueError("provide feature explanations (including dropped columns)")
    for feature in explanations:
        if not isinstance(feature, dict) or not all(
            isinstance(feature.get(key), str) and feature[key].strip()
            for key in ("name", "explanation")
        ):
            raise ValueError("each feature needs name and explanation strings")
    return code, explanations


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------
@dataclass
class CAAFEResult:
    """Generated program, explanations, and complete selection feedback."""
    features: list
    history: list
    baseline_score: float
    best_score: float
    input_columns: tuple
    code: str
    output_columns: tuple
    timeout: float = 10.0
    baseline_metrics: dict = None
    best_metrics: dict = None
    estimator: str = ""

    def transform(self, df):
        _validate_frame(df)
        if set(df.columns) != set(self.input_columns):
            raise ValueError("predictor columns must match the original training columns")
        frame = df.loc[:, list(self.input_columns)].copy(deep=True)
        result = run_feature_code(self.code, frame, self.timeout) if self.code else frame
        if tuple(result.columns) != self.output_columns:
            raise ValueError("generated program produced a different column schema")
        return result


class CAAFEClassifier(ClassifierMixin, BaseEstimator):
    """Generate domain-aware Python features and fit a downstream classifier.

    ``llm(prompt)`` returns either JSON with ``code`` (pandas Python) and
    ``features`` (name/explanation dicts), or a ```python block whose comments
    explain each added/dropped column (the paper's format). See README_CAAFE.md.
    A block is kept when the average of mean(delta accuracy) and mean(delta ROC
    AUC) over ``n_splits`` stratified holdouts exceeds ``min_improvement``.
    ``base_classifier`` is any sklearn classifier, None (random forest), or
    "tabpfn" (the paper's evaluator; requires the tabpfn package).
    """
    def __init__(self, llm, *, base_classifier=None, iterations=10, n_splits=10,
                 validation_size=0.25, scoring="caafe", min_improvement=0.0,
                 random_state=0, timeout=10.0, sample_rows=10, feedback_window=10):
        self.llm = llm
        self.base_classifier = base_classifier
        self.iterations = iterations
        self.n_splits = n_splits
        self.validation_size = validation_size
        self.scoring = scoring
        self.min_improvement = min_improvement
        self.random_state = random_state
        self.timeout = timeout
        self.sample_rows = sample_rows
        self.feedback_window = feedback_window

    def _check_params(self, dataset_description):
        if not callable(self.llm):
            raise TypeError("llm must be callable")
        for name in ("iterations", "n_splits"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("sample_rows", "feedback_window"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        _validate_timeout(self.timeout)
        if (not isinstance(self.min_improvement, numbers.Real)
                or not np.isfinite(self.min_improvement) or self.min_improvement < 0):
            raise ValueError("min_improvement must be nonnegative and finite")
        if dataset_description is not None and not isinstance(dataset_description, str):
            raise ValueError("dataset_description must be text or None")
        if self.scoring != "caafe":
            get_scorer(self.scoring)

    def fit(self, X, y, *, dataset_description=None, _validation=None):
        """Select features using training-only context, then fit on all X.

        Use an untouched test set for final performance assessment. Selection
        scores are optimistic after repeated search. Sample values are sent to
        the LLM by default; set sample_rows=0 to send metadata only.
        """
        _validate_frame(X)
        target = _validate_target(X, y)
        self._check_params(dataset_description)
        estimator = _base_estimator(self.base_classifier, self.random_state)
        if _validation is None:
            splits = list(StratifiedShuffleSplit(
                n_splits=self.n_splits, test_size=self.validation_size,
                random_state=self.random_state).split(X, target))
            frame, labels = X, target
            # Prompt context uses only training rows from the first selection split.
            context_frame = X.iloc[splits[0][0]]
        else:
            valid, valid_y = _validation
            _validate_frame(valid)
            valid_target = _validate_target(valid, valid_y)
            if set(valid.columns) != set(X.columns):
                raise ValueError("validation predictor columns must match training")
            frame = pd.concat([X, valid.loc[:, X.columns]], ignore_index=True)
            labels = np.concatenate([target, valid_target])
            splits = [(np.arange(len(X)), np.arange(len(X), len(frame)))]
            context_frame = X
        train_rows = np.arange(len(X))

        # Step 5 state: transformed split pairs and full training frame of the
        # accepted program. Each candidate block runs on these, not on raw data.
        parts = [(frame.iloc[t], frame.iloc[v]) for t, v in splits]
        full = X.copy(deep=True)
        best_metrics, fold_scores, schema = _score_parts(parts, labels, splits, estimator, self.scoring)
        baseline_metrics, baseline_fold_scores = best_metrics.copy(), fold_scores
        best_score = baseline_score = float(np.mean(list(best_metrics.values())))
        column_summary = _describe_columns(
            context_frame, list(X.columns), self.sample_rows, self.random_state)
        target_name = str(getattr(y, "name", None) or "the target")
        code, accepted, history = "", [], []

        for iteration in range(self.iterations):
            prompt = build_prompt(
                dataset_description=dataset_description, target_name=target_name,
                column_summary=column_summary, n_rows=len(context_frame),
                current_columns=schema, accepted_code=code, metrics=best_metrics,
                history=history, feedback_window=self.feedback_window)
            response = self.llm(prompt)  # Provider failures propagate; iterations are bounded.
            record = {"iteration": iteration + 1, "accepted": False, "response": response}
            try:
                block, explanations = _parse_response(response)
                record.update(code=block, features=explanations)
                used = _check_columns(block, schema)
                for feature in explanations:
                    declared = feature.get("used_columns")
                    if declared is not None and set(declared) - set(schema) - {f["name"] for f in explanations}:
                        record.setdefault("warnings", []).append(
                            f"{feature['name']}: declared columns {declared} not all available")
                record["used_columns"] = used
                candidate_parts, candidate_full = _apply_block(block, parts, full, self.timeout)
                metrics, scores, candidate_schema = _score_parts(
                    candidate_parts, labels, splits, estimator, self.scoring)
                deltas = _deltas(scores, fold_scores)
                improvement = float(np.mean(list(deltas.values())))
                score = float(np.mean(list(metrics.values())))
                record.update(metrics=metrics, fold_scores=scores, score=score,
                              deltas=deltas, improvement=improvement)
                if improvement > self.min_improvement:
                    code = code + "\n" + block if code else block
                    parts, full, schema = candidate_parts, candidate_full, candidate_schema
                    best_metrics, best_score, fold_scores = metrics, score, scores
                    accepted.extend(explanations)
                    record["accepted"] = True
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            history.append(record)

        result = CAAFEResult(accepted, history, baseline_score, best_score,
                             tuple(X.columns), code, tuple(schema), self.timeout,
                             baseline_metrics, best_metrics, type(estimator).__name__)
        transformed = result.transform(X)
        model = _model(transformed, estimator)
        model.fit(transformed, target)
        self.result_ = result
        self.model_ = model
        self.classes_ = model.classes_
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.baseline_metrics_ = baseline_metrics
        self.best_metrics_ = best_metrics
        self.baseline_fold_scores_ = baseline_fold_scores
        return self

    def fit_pandas(self, df, target_column_name, dataset_description=None):
        """Convenience entry point matching the original CAAFE usage style."""
        return self.fit(df.drop(columns=[target_column_name]), df[target_column_name],
                        dataset_description=dataset_description)

    @property
    def code(self):
        check_is_fitted(self, "result_")
        return self.result_.code

    def transform(self, X):
        check_is_fitted(self, "result_")
        return self.result_.transform(X)

    def predict(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict(self.transform(X))

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(self.transform(X))


def caafe_transform(X_train, y_train, X_valid, y_valid, *, dataset_description=None,
                    llm, iterations=10, estimator=None, scoring="caafe",
                    min_improvement=0.0, timeout=10.0, sample_rows=10):
    """Return transformed train/validation frames and a reusable CAAFEResult.

    Uses the supplied holdout instead of repeated internal splits. For the full
    repeated-validation and prediction workflow, use CAAFEClassifier directly.
    """
    classifier = CAAFEClassifier(
        llm, base_classifier=estimator, iterations=iterations, scoring=scoring,
        min_improvement=min_improvement, timeout=timeout, sample_rows=sample_rows)
    classifier.fit(X_train, y_train, dataset_description=dataset_description,
                   _validation=(X_valid, y_valid))
    return classifier.transform(X_train), classifier.transform(X_valid), classifier.result_


def evaluate_caafe(X, y, llm, *, dataset_description=None, seeds=(0, 1, 2, 3, 4),
                   test_size=0.5, base_classifier=None, **kwargs):
    """The paper's final evaluation: stratified 50/50 splits over five seeds.

    For each seed, fit the base classifier on raw training features and a
    CAAFEClassifier (``llm`` and ``kwargs``) on the same rows, and score both on
    the untouched test half. Returns one row per seed plus a "mean" row with
    accuracy, ROC AUC, the deltas, and the number of accepted code blocks.
    Costs ``iterations`` LLM calls per seed.
    """
    _validate_frame(X)
    target = _validate_target(X, y)
    rows = []
    for seed in seeds:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train, test = next(splitter.split(X, target))
        y_train = y.iloc[train] if isinstance(y, pd.Series) else target[train]
        estimator = _base_estimator(base_classifier, seed)
        baseline = _model(X.iloc[train], estimator).fit(X.iloc[train], target[train])
        before = _metrics(baseline, X.iloc[test], target[test], "caafe")
        model = CAAFEClassifier(llm, base_classifier=base_classifier, random_state=seed, **kwargs).fit(
            X.iloc[train], y_train, dataset_description=dataset_description)
        after = _metrics(model.model_, model.transform(X.iloc[test]), target[test], "caafe")
        rows.append({"seed": seed, "baseline_accuracy": before["accuracy"],
                     "baseline_roc_auc": before["roc_auc"], "caafe_accuracy": after["accuracy"],
                     "caafe_roc_auc": after["roc_auc"],
                     "accepted_blocks": sum(h["accepted"] for h in model.result_.history)})
    table = pd.DataFrame(rows)
    table["delta_accuracy"] = table.caafe_accuracy - table.baseline_accuracy
    table["delta_roc_auc"] = table.caafe_roc_auc - table.baseline_roc_auc
    mean = table.drop(columns="seed").mean().to_dict()
    return pd.concat([table, pd.DataFrame([{"seed": "mean", **mean}])], ignore_index=True)


def make_openai_llm(model, *, client=None):
    """Build an LLM adapter using the optional OpenAI SDK's Responses API.

    Set OPENAI_API_KEY in the environment, or pass an already configured client.
    Model selection is explicit so callers control availability and API cost.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("provide a model name available to your account")
    if client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the optional SDK with: pip install openai") from exc
        client = OpenAI(timeout=60.0, max_retries=2)

    def generate(prompt):
        response = client.responses.create(
            model=model,
            instructions="You are an expert data scientist doing domain-aware tabular "
                         "feature engineering. Return the requested JSON only.",
            input=prompt,
            text={"format": {"type": "json_object"}},
        )
        if not response.output_text:
            raise ValueError("LLM returned no text; inspect provider refusal or completion status")
        return response.output_text

    return generate
