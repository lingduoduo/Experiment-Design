"""CAAFE: Context-Aware Automated Feature Engineering with LLMs.

Implements the loop of Hollmann, Müller & Hutter (2023),
"Large Language Models for Automated Data Science: Introducing CAAFE for
Context-Aware Automated Feature Engineering" (https://arxiv.org/abs/2305.03403):

1. Describe the dataset to an LLM: user-written context, column names, dtypes,
   missing-value rates, and sample values (training rows only).
2. The LLM writes one commented pandas code block that adds semantically
   meaningful features or drops redundant ones, explaining each change.
3. The block is executed on every train/validation split (never on the full
   frame before splitting) and a downstream classifier is scored.
4. The block is kept only if mean(ROC AUC, accuracy) improves; the result and
   any error are fed back to the LLM for the next iteration.
5. The accepted program is replayed on future data before prediction.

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
        outputs = [_execute(program, frame if rows is None else frame.iloc[rows])
                   for rows in row_sets]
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
    # Spawn avoids inheriting threaded ML runtime state. Keep application calls
    # under an `if __name__ == '__main__'` guard when using scripts.
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(writer, code, frame, row_sets), daemon=True)
    deadline = timeout * len(row_sets)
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


def _evaluate(frame, y, splits, estimator, scoring, code, timeout, full_rows=None):
    """Score ``code`` on every split; also replay it on ``full_rows`` if given.

    Returns (mean metrics, per-split metrics, split schema, full-rows schema).
    """
    if code:
        # Replay the complete program separately on each partition. Never create
        # features on the full frame before splitting (aggregate leakage).
        row_sets = [rows for split in splits for rows in split]
        if full_rows is not None:
            row_sets.append(full_rows)
        outputs = _run_batch(code, frame, row_sets, timeout)
        parts = list(zip(outputs[0:2 * len(splits):2], outputs[1:2 * len(splits):2]))
        full_schema = list(outputs[-1].columns) if full_rows is not None else None
    else:
        parts = [(frame.iloc[t], frame.iloc[v]) for t, v in splits]
        full_schema = list(frame.columns) if full_rows is not None else None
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
    if full_schema is not None and full_schema != schema:
        raise ValueError("full-training schema differs from validation schema")
    means = {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}
    if not all(np.isfinite(v) for v in means.values()):
        raise ValueError("evaluation produced a nonfinite score")
    return means, scores, schema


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
    return f"""\
The dataframe `df` is loaded and in memory. Columns are also named attributes.
Description of the dataset in `df` (column dtypes might be inaccurate):
\"\"\"{dataset_description.strip()}\"\"\"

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

Code formatting for each added column:
# (Feature name and description)
# Usefulness: (Why this adds useful real world knowledge to classify "{target_name}" according to dataset description and attributes.)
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
- No imports, function definitions, lambdas, comprehensions, private attributes, or file/network access.
- Allowed DataFrame/Series methods: {', '.join(sorted(_METHODS))}.
- Allowed numpy members: {', '.join(sorted(_NUMPY))}. Allowed pandas functions: {', '.join(sorted(_PANDAS))}.
- `transform` accepts only: {', '.join(sorted(_TRANSFORM_FUNCS))}.

Current columns: {current_columns}
Current validation score: {metric_text}
Already accepted code (do not repeat it; it runs before your block):
{accepted_code or '# none'}

Feedback on previous code blocks:
{_feedback_lines(history, feedback_window)}

Write the NEXT code block: generate one or a few useful features and/or drop redundant \
columns, fixing any error reported above. Return a JSON object only:
{{"code": "<python code following the formatting above>", \
"features": [{{"name": "<created, modified or dropped column>", "explanation": "<domain rationale>"}}]}}"""


# ---------------------------------------------------------------------------
# Response parsing: JSON (preferred) or a paper-style ```python block.
# ---------------------------------------------------------------------------
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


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
            for name in by_line[number]:
                features.append({"name": str(name), "explanation": explanation})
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
    Default selection averages accuracy and ROC AUC over ``n_splits`` stratified
    holdouts. Supply any sklearn classifier (e.g. TabPFN) as ``base_classifier``.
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
        if not isinstance(dataset_description, str) or not dataset_description.strip():
            raise ValueError("provide a nonempty dataset_description")
        if self.scoring != "caafe":
            get_scorer(self.scoring)

    def fit(self, X, y, *, dataset_description, _validation=None):
        """Select features using training-only context, then fit on all X.

        Use an untouched test set for final performance assessment. Selection
        scores are optimistic after repeated search. Sample values are sent to
        the LLM by default; set sample_rows=0 to send metadata only.
        """
        _validate_frame(X)
        target = _validate_target(X, y)
        self._check_params(dataset_description)
        estimator = (RandomForestClassifier(n_estimators=100, random_state=self.random_state)
                     if self.base_classifier is None else self.base_classifier)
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

        best_metrics, fold_scores, schema = _evaluate(
            frame, labels, splits, estimator, self.scoring, "", self.timeout)
        baseline_metrics = best_metrics.copy()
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
                candidate_code = code + "\n" + block if code else block
                metrics, scores, candidate_schema = _evaluate(
                    frame, labels, splits, estimator, self.scoring, candidate_code,
                    self.timeout, full_rows=train_rows)
                score = float(np.mean(list(metrics.values())))
                record.update(metrics=metrics, fold_scores=scores, score=score,
                              improvement=score - best_score)
                if score > best_score + self.min_improvement:
                    code, schema = candidate_code, candidate_schema
                    best_metrics, best_score = metrics, score
                    accepted.extend(explanations)
                    record["accepted"] = True
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            history.append(record)

        result = CAAFEResult(accepted, history, baseline_score, best_score,
                             tuple(X.columns), code, tuple(schema), self.timeout)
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
        self.baseline_fold_scores_ = fold_scores
        return self

    def fit_pandas(self, df, target_column_name, dataset_description):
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


def caafe_transform(X_train, y_train, X_valid, y_valid, *, dataset_description,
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
