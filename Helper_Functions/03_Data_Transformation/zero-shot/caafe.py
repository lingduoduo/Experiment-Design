"""CAAFE-style LLM feature engineering: https://arxiv.org/abs/2305.03403.

Generated pandas/NumPy Python is checked against an AST allowlist and run in a
separate process with a timeout. This is defense in depth, not a security sandbox;
run with an isolated OS/container account for untrusted prompts or providers.
"""
from __future__ import annotations

import ast
import json
import multiprocessing as mp
import numbers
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

# No arbitrary attribute calls, imports, file/network access, or Python reflection.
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
    return tree


def _worker(connection, code, frame):
    try:
        namespace = {"__builtins__": _BUILTINS, "df": frame.copy(deep=True), "np": np, "pd": pd}
        exec(compile(_check_code(code), "<caafe-generated>", "exec"), namespace)
        result = namespace["df"]
        if not isinstance(result, pd.DataFrame) or result.empty:
            raise ValueError("code must leave a nonempty DataFrame named df")
        if not result.index.equals(frame.index) or len(result) != len(frame):
            raise ValueError("code must preserve row count, order, and index")
        if not result.columns.is_unique or not all(isinstance(c, str) for c in result.columns):
            raise ValueError("generated columns must have unique string names")
        numeric = result.select_dtypes(include="number").columns
        result[numeric] = result[numeric].replace([np.inf, -np.inf], np.nan)
        connection.send((True, result))
    except Exception as exc:
        connection.send((False, f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def run_feature_code(code, frame, timeout=10.0):
    """Execute allowlisted Python in a child process, preserving the input frame.

    Not an OS security sandbox. The timeout limits execution duration, not memory.
    """
    _check_code(code)
    if not isinstance(timeout, numbers.Real) or not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    # Spawn avoids inheriting threaded ML runtime state. Keep application calls
    # under an `if __name__ == '__main__'` guard when using scripts.
    context = mp.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(writer, code, frame), daemon=True)
    try:
        process.start()
        writer.close()
        if not reader.poll(timeout):
            raise TimeoutError(f"generated code exceeded {timeout} seconds")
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


def _evaluate(frame, y, splits, estimator, scoring, code, timeout):
    scores = []
    schema = None
    for train_idx, valid_idx in splits:
        train, valid = frame.iloc[train_idx].copy(), frame.iloc[valid_idx].copy()
        if code:
            # Replay the complete program separately on each split. Never create
            # features on the full frame before splitting (aggregate leakage).
            train = run_feature_code(code, train, timeout)
            valid = run_feature_code(code, valid, timeout)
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


def _parse_response(response):
    if not isinstance(response, str):
        raise ValueError("LLM adapter must return text")
    response = response.strip()
    if response.startswith("```json") and response.endswith("```"):
        response = response[7:-3].strip()
    proposal = json.loads(response)
    if not isinstance(proposal, dict):
        raise ValueError("response must be a JSON object")
    code, explanations = proposal.get("code"), proposal.get("features")
    _check_code(code)
    if not isinstance(explanations, list) or not explanations:
        raise ValueError("provide feature explanations (including dropped columns)")
    for feature in explanations:
        if not isinstance(feature, dict) or not all(
            isinstance(feature.get(key), str) and feature[key].strip()
            for key in ("name", "explanation")
        ):
            raise ValueError("each feature needs name and explanation strings")
    return code, explanations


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

    ``llm(prompt)`` returns JSON with ``code`` (pandas Python) and ``features``
    (name/explanation dictionaries). See README_CAAFE.md for an OpenAI adapter.
    Default selection averages accuracy and ROC AUC over 10 stratified holdouts.
    Supply any sklearn classifier, e.g. TabPFN, as ``base_classifier``. This is a
    CAAFE-style implementation, not a reproduction of the paper's benchmarks.
    """
    def __init__(self, llm, *, base_classifier=None, iterations=10, n_splits=10,
                 validation_size=0.25, scoring="caafe", min_improvement=0.0,
                 random_state=0, timeout=10.0, sample_rows=10):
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

    def fit(self, X, y, *, dataset_description, _validation=None):
        """Select features using training-only context, then fit on all X.

        Use an untouched test set for final performance assessment. Selection
        scores are optimistic after repeated search. Sample rows are sent to the
        LLM by default; set sample_rows=0 to send metadata only.
        """
        _validate_frame(X)
        target = _validate_target(X, y)
        if not callable(self.llm):
            raise TypeError("llm must be callable")
        for name in ("iterations", "n_splits"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.sample_rows) is not int or self.sample_rows < 0:
            raise ValueError("sample_rows must be a nonnegative integer")
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if not np.isfinite(self.min_improvement) or self.min_improvement < 0:
            raise ValueError("min_improvement must be nonnegative and finite")
        if not isinstance(dataset_description, str) or not dataset_description.strip():
            raise ValueError("provide a nonempty dataset_description")
        if self.scoring != "caafe":
            get_scorer(self.scoring)
        estimator = (RandomForestClassifier(n_estimators=100, random_state=self.random_state)
                     if self.base_classifier is None else self.base_classifier)
        if _validation is None:
            splits = list(StratifiedShuffleSplit(
                n_splits=self.n_splits, test_size=self.validation_size,
                random_state=self.random_state).split(X, target))
            frame, labels = X, target
            # Context uses only training rows from the first selection split.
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
        best_metrics, fold_scores, schema = _evaluate(
            frame, labels, splits, estimator, self.scoring, "", self.timeout)
        baseline_metrics = best_metrics.copy()
        best_score = baseline_score = float(np.mean(list(best_metrics.values())))
        code, accepted, history = "", [], []
        samples = context_frame.sample(min(self.sample_rows, len(context_frame)),
                                       random_state=self.random_state)
        for iteration in range(self.iterations):
            prompt = json.dumps({
                "task": "Context-aware automated feature engineering for classification (CAAFE).",
                "dataset_description": dataset_description,
                "target_description": str(getattr(y, "name", None) or "user-described classification target"),
                "columns": [{"name": c, "dtype": str(context_frame[c].dtype),
                             "missing_fraction": float(context_frame[c].isna().mean())} for c in context_frame],
                "training_samples": json.loads(samples.to_json(orient="records", date_format="iso")),
                "current_columns": schema, "accepted_code": code,
                "current_metrics": best_metrics, "feedback": history,
                "response_format": {"code": "# Explain usefulness\ndf['new'] = ...",
                                    "features": [{"name": "new", "explanation": "Domain rationale"}]},
                "instructions": "Return a JSON object only. Generate the NEXT incremental Python block, "
                    "not the already accepted code. df is a pandas DataFrame of predictors only; pd and np "
                    "are provided. Create semantically meaningful features using domain knowledge, including "
                    "interactions, categorical/string transformations, date features, bins, or dropping "
                    "redundant columns. Explain each created/modified/dropped feature. Preserve rows/index "
                    "and produce the same columns on unseen data. Never use targets or fit data-dependent "
                    "statistics/encoders on validation data: prefer row-wise expressions and fixed domain "
                    "thresholds. Do not use imports, functions, lambdas, comprehensions, private attributes, "
                    "file/network access, or arbitrary calls. Assign columns using df['name']. "
                    "Allowed pandas/Series methods: " + ", ".join(sorted(_METHODS)) +
                    "; NumPy functions/constants: " + ", ".join(sorted(_NUMPY)) +
                    "; pandas functions: " + ", ".join(sorted(_PANDAS)) +
                    ". Validation improvements determine acceptance. Repair prior errors or propose a new feature.",
            }, default=str)
            response = self.llm(prompt)  # Provider failures propagate; iterations are bounded.
            record = {"iteration": iteration + 1, "accepted": False, "response": response}
            try:
                block, explanations = _parse_response(response)
                candidate_code = code + "\n" + block
                metrics, scores, candidate_schema = _evaluate(
                    frame, labels, splits, estimator, self.scoring, candidate_code, self.timeout)
                score = float(np.mean(list(metrics.values())))
                record.update(code=block, features=explanations, metrics=metrics,
                              fold_scores=scores, score=score, improvement=score - best_score)
                if score > best_score + self.min_improvement:
                    # Verify deployment schema before retaining the program.
                    full = run_feature_code(candidate_code, X, self.timeout)
                    if list(full.columns) != candidate_schema:
                        raise ValueError("full-training schema differs from validation schema")
                    code, schema, best_metrics, best_score = candidate_code, candidate_schema, metrics, score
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
            instructions="You are an expert in domain-aware tabular feature engineering. Return the requested JSON only.",
            input=prompt,
            text={"format": {"type": "json_object"}},
        )
        if not response.output_text:
            raise ValueError("LLM returned no text; inspect provider refusal or completion status")
        return response.output_text

    return generate
