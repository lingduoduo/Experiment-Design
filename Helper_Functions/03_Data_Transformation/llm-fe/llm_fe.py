"""LLM-guided evolutionary feature programs inspired by LLM-FE.

Abhyankar, Shojaee & Reddy: https://arxiv.org/abs/2503.14434.
Independent implementation with island memory, score clusters, Boltzmann parent
selection, and whole-program mutation/crossover. No benchmark reproduction claim.
"""
from __future__ import annotations

import ast
import hashlib
import json
import numbers
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import get_scorer
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.utils.validation import check_is_fitted

if __package__:
    from .population import FeatureProgram, IslandMemory
    from .program_runner import run_program, validate_program
else:
    from population import FeatureProgram, IslandMemory
    from program_runner import run_program, validate_program

IDENTITY_PROGRAM = "def modify_features(df):\n    return df.copy()\n"


def _fingerprint(code):
    tree = validate_program(code)
    # Comments/formatting/docstrings do not define a new transformation.
    function = tree.body[0]
    if (function.body and isinstance(function.body[0], ast.Expr)
            and isinstance(function.body[0].value, ast.Constant)
            and isinstance(function.body[0].value.value, str)):
        function.body.pop(0)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _validate_frame(X):
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("predictors must be a nonempty DataFrame with unique columns")
    if not all(isinstance(c, str) for c in X):
        raise ValueError("predictor column names must be strings")


def _target(X, y):
    values = np.asarray(y)
    if values.ndim != 1 or len(values) != len(X) or pd.isna(values).any():
        raise ValueError("target must be nonmissing, one-dimensional, and match predictor rows")
    if isinstance(y, pd.Series):
        if not y.index.equals(X.index):
            raise ValueError("target Series index must match predictor index")
        if y.name in X.columns:
            raise ValueError("remove the named target from predictors")
    return values


def _strings(values):
    return pd.DataFrame(values).astype(object).map(lambda v: str(v) if pd.notna(v) else np.nan)


def _pipeline(X, estimator):
    numeric = list(X.select_dtypes(include=["number", "bool"]).columns)
    categorical = [column for column in X if column not in numeric]
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
        ("categorical", make_pipeline(FunctionTransformer(_strings),
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    return make_pipeline(preprocessing, clone(estimator))


def _response(text, batch_size):
    if not isinstance(text, str):
        raise ValueError("LLM adapter must return text")
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("programs"), list):
        raise ValueError("response must be a JSON object containing programs")
    programs = parsed["programs"]
    if len(programs) != batch_size:
        raise ValueError(f"return exactly {batch_size} complete programs")
    return programs


@dataclass
class LLMFEResult:
    """Replayable best program with frozen training statistics, without an LLM."""
    code: str
    explanation: str
    baseline_score: float
    best_score: float
    input_columns: tuple
    output_columns: tuple
    history: list
    statistics: dict = field(default_factory=dict)
    timeout: float = 30.0

    def transform(self, X):
        _validate_frame(X)
        if set(X.columns) != set(self.input_columns):
            raise ValueError("predictor columns must match training")
        frame = X.loc[:, list(self.input_columns)]
        if _fingerprint(self.code) == _fingerprint(IDENTITY_PROGRAM):
            return frame.copy(deep=True)
        result = run_program(self.code, [(frame, None)], self.timeout,
                             fitted_statistics=self.statistics)[0][0]
        if tuple(result.columns) != self.output_columns:
            raise ValueError("generated output schema differs from training")
        return result


class _LLMFEBase(BaseEstimator):
    def __init__(self, llm, *, estimator=None, iterations=20, batch_size=3,
                 n_islands=3, population_size=50, parents_per_prompt=3,
                 temperature=0.1, temperature_period=10000, min_improvement=0.0,
                 scoring=None, validation_size=0.25, n_splits=1, sample_rows=10,
                 random_state=0, timeout=30.0):
        self.llm = llm
        self.estimator = estimator
        self.iterations = iterations
        self.batch_size = batch_size
        self.n_islands = n_islands
        self.population_size = population_size
        self.parents_per_prompt = parents_per_prompt
        self.temperature = temperature
        self.temperature_period = temperature_period
        self.min_improvement = min_improvement
        self.scoring = scoring
        self.validation_size = validation_size
        self.n_splits = n_splits
        self.sample_rows = sample_rows
        self.random_state = random_state
        self.timeout = timeout

    def fit(self, X, y, *, task_description, feature_descriptions=None, X_valid=None, y_valid=None):
        """Search using fixed internal splits or a supplied validation holdout.

        Prompts contain labeled TRAINING examples; hold out independent test data.
        Final preprocessing, fitted statistics and estimator use all X/y, never
        an explicitly supplied validation set. Selection scores are not test scores.
        """
        _validate_frame(X)
        labels = _target(X, y)
        if not callable(self.llm):
            raise TypeError("llm must be callable")
        if not isinstance(task_description, str) or not task_description.strip():
            raise ValueError("provide a nonempty task_description")
        feature_descriptions = {} if feature_descriptions is None else feature_descriptions
        if not isinstance(feature_descriptions, dict):
            raise TypeError("feature_descriptions must be a dictionary")
        for name in ("iterations", "batch_size", "n_islands", "population_size",
                     "parents_per_prompt", "temperature_period", "n_splits"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.sample_rows) is not int or self.sample_rows < 0:
            raise ValueError("sample_rows must be a nonnegative integer")
        for name in ("temperature", "timeout", "min_improvement"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not np.isfinite(value) or value < 0
                    or (name != "min_improvement" and value == 0)):
                raise ValueError(f"invalid {name}")
        classification = self._task == "classification"
        if classification and len(np.unique(labels)) < 2:
            raise ValueError("classification needs at least two classes")
        if not classification and (not np.issubdtype(labels.dtype, np.number)
                                   or not np.isfinite(labels).all()):
            raise ValueError("regression target must be finite numeric values")
        if (X_valid is None) != (y_valid is None):
            raise ValueError("supply both X_valid and y_valid")
        if X_valid is not None:
            _validate_frame(X_valid)
            valid_labels = _target(X_valid, y_valid)
            if set(X.columns) != set(X_valid.columns):
                raise ValueError("validation predictors must match training columns")
            frame = pd.concat([X, X_valid.loc[:, X.columns]], ignore_index=True)
            evaluation_labels = np.concatenate([labels, valid_labels])
            splits = [(np.arange(len(X)), np.arange(len(X), len(frame)))]
            context, context_labels = X, labels
        else:
            splitter = StratifiedShuffleSplit if classification else ShuffleSplit
            splits = list(splitter(n_splits=self.n_splits, test_size=self.validation_size,
                                   random_state=self.random_state).split(X, labels))
            frame, evaluation_labels = X, labels
            context, context_labels = X.iloc[splits[0][0]], labels[splits[0][0]]
        scoring = self.scoring or ("accuracy" if classification else "neg_root_mean_squared_error")
        scorer = get_scorer(scoring)
        estimator = self.estimator
        if estimator is None:
            estimator = (RandomForestClassifier if classification else RandomForestRegressor)(
                n_estimators=100, random_state=self.random_state)
        rng = np.random.default_rng(self.random_state)
        jobs = [(frame.iloc[tr], frame.iloc[va]) for tr, va in splits] + [(X, None)]

        def evaluate(code, explanation, generation, parents):
            if code == IDENTITY_PROGRAM:
                transformed = [(train.copy(), None if valid is None else valid.copy(), {})
                               for train, valid in jobs]
            else:
                transformed = run_program(code, jobs, self.timeout)
            schema = tuple(transformed[-1][0].columns)
            scores = []
            for (train, valid, _), (tr, va) in zip(transformed, splits):
                if tuple(train.columns) != schema or tuple(valid.columns) != schema:
                    raise ValueError("program produced inconsistent schemas across splits")
                model = _pipeline(train, estimator)
                model.fit(train, evaluation_labels[tr])
                score = float(scorer(model, valid, evaluation_labels[va]))
                if not np.isfinite(score):
                    raise ValueError("evaluation returned a nonfinite score")
                scores.append(score)
            program = FeatureProgram(code, explanation, float(np.mean(scores)), tuple(scores),
                                     schema, _fingerprint(code), generation, tuple(parents))
            return program, transformed[-1][0], transformed[-1][2]

        best, best_frame, best_statistics = evaluate(IDENTITY_PROGRAM, "Original predictors", -1, ())
        baseline_score = best.score
        islands = [IslandMemory(self.population_size) for _ in range(self.n_islands)]
        for island in islands:
            island.add(best)
        # Successful programs are cached even if they do not enter a population.
        cache = {best.fingerprint: best}
        history = []
        self.history_ = history
        self.islands_ = islands
        sample_count = min(self.sample_rows, len(context))
        indices = rng.choice(len(context), sample_count, replace=False)
        rows = json.loads(context.iloc[indices].to_json(orient="records", date_format="iso"))
        examples = [{"predictors": row, "target": context_labels[index].item()
                     if isinstance(context_labels[index], np.generic) else context_labels[index]}
                    for row, index in zip(rows, indices)]
        for generation in range(self.iterations):
            island_index = int(rng.integers(self.n_islands))
            island = islands[island_index]
            threshold = island.best_score
            parents = island.sample(self.parents_per_prompt, rng, self.temperature, self.temperature_period)
            parent_ids = tuple(p.fingerprint for p in parents)
            prompt = {
                "method": "LLM-FE", "generation": generation, "island": island_index,
                "response_batch_size": self.batch_size,
                "task": self._task, "task_description": task_description,
                "target_name": str(getattr(y, "name", None) or "target"),
                "features": [{"name": c, "dtype": str(context[c].dtype),
                              "description": str(feature_descriptions.get(c, "")),
                              "missing_fraction": float(context[c].isna().mean())} for c in context],
                "training_examples": examples,
                "evaluation": {"scoring": scoring, "higher_is_better": True,
                               "splits": len(splits), "baseline_score": baseline_score,
                               "pseudocode": "For each fixed split: transform training and validation "
                                   "separately, fitting fe statistics on training only; fit preprocessing "
                                   "and estimator on training; score validation; return mean score.",
                               "estimator": repr(estimator)},
                "operation": "crossover_and_mutation" if len(parents) > 1 else "mutation",
                "parents": [{"code": p.code, "explanation": p.explanation, "score": p.score,
                             "fold_scores": p.fold_scores, "id": p.fingerprint} for p in parents],
                "recent_feedback": history[-self.batch_size * 3:],
                "instructions": f"Return JSON with exactly {self.batch_size} distinct programs. "
                    "Each must define a COMPLETE standalone modify_features(df) function returning a "
                    "DataFrame; it always receives original predictors, not previous outputs. Mutate "
                    "and recombine successful parent ideas. Use domain knowledge for meaningful complex "
                    "interactions, nonlinear features, categorical combinations, dates, and feature selection. "
                    "Explain usefulness concisely in explanation/docstrings. Preserve rows/index and use "
                    "the same output columns on unseen rows. No target access, imports, annotations, "
                    "decorators, nested functions, lambdas, comprehensions, I/O, or private attributes. "
                    "pd and np are provided. Use row-wise expressions and fixed thresholds; no batch "
                    "aggregates or data-dependent bins. For TRAINING-FITTED statistics use "
                    "fe.frequency(df['category'], key='unique_name') or "
                    "fe.group_stat(df['category'], df['value'], key='unique_name', statistic='mean'). "
                    "Available group statistics: mean, median, min, max, std, nunique. Use each helper "
                    "key once per function. Validation/test reuse training mappings. Unseen groups yield "
                    "NaN (imputed downstream); unseen frequency categories yield zero.",
                "response_format": {"programs": [{"code": "def modify_features(df):\n    out = df.copy()\n    out['interaction'] = df['a'] * df['b']\n    return out",
                                                  "explanation": "Domain justification"}]},
            }
            text = self.llm(json.dumps(prompt, default=str))  # Provider failures propagate.
            try:
                proposals = _response(text, self.batch_size)
            except (ValueError, TypeError) as exc:
                history.append({"generation": generation, "island": island_index,
                                "error": f"{type(exc).__name__}: {exc}", "response": text})
                continue
            for proposal in proposals:
                record = {"generation": generation, "island": island_index,
                          "parents": parent_ids, "admitted": False}
                try:
                    if not isinstance(proposal, dict):
                        raise ValueError("each program must be an object")
                    code, explanation = proposal.get("code"), proposal.get("explanation")
                    record.update(code=code, explanation=explanation)
                    if not isinstance(explanation, str) or not explanation.strip():
                        raise ValueError("each program needs a domain explanation")
                    fingerprint = _fingerprint(code)
                    if fingerprint in cache:
                        candidate = cache[fingerprint]
                        record.update(cached=True, score=candidate.score, fold_scores=candidate.fold_scores)
                    else:
                        candidate, candidate_frame, statistics = evaluate(code, explanation, generation, parent_ids)
                        cache[fingerprint] = candidate
                        record.update(cached=False, score=candidate.score, fold_scores=candidate.fold_scores)
                        if candidate.score > best.score + self.min_improvement:
                            best, best_frame, best_statistics = candidate, candidate_frame, statistics
                    # Compare every member of a batch with its island's score at
                    # generation start, preserving distinct equal-fitness programs.
                    if candidate.score > threshold + self.min_improvement:
                        record["admitted"] = island.add(candidate)
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                history.append(record)
        model = _pipeline(best_frame, estimator)
        model.fit(best_frame, labels)
        self.result_ = LLMFEResult(best.code, best.explanation, baseline_score, best.score,
                                   tuple(X.columns), best.columns, history, best_statistics, self.timeout)
        self.best_program_ = best
        self.baseline_score_ = baseline_score
        self.best_score_ = best.score
        self.scoring_ = scoring
        self.model_ = model
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        if classification:
            self.classes_ = model.classes_
        return self

    def transform(self, X):
        check_is_fitted(self, "result_")
        return self.result_.transform(X)

    def predict(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict(self.transform(X))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "result_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("input_features must match training columns")
        return np.asarray(self.result_.output_columns, dtype=object)


class LLMFEClassifier(ClassifierMixin, _LLMFEBase):
    """Evolutionary feature engineering and final fitting for classification."""
    _task = "classification"

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(self.transform(X))


class LLMFERegressor(RegressorMixin, _LLMFEBase):
    """Evolutionary feature engineering and final fitting for regression."""
    _task = "regression"


def llm_fe_transform(X_train, y_train, X_test=None, *, llm, task_description,
                     task="classification", feature_descriptions=None, **kwargs):
    """Return (transformed training, optional test predictors, fitted estimator)."""
    if task not in {"classification", "regression"}:
        raise ValueError("task must be classification or regression")
    cls = LLMFEClassifier if task == "classification" else LLMFERegressor
    model = cls(llm, **kwargs).fit(X_train, y_train, task_description=task_description,
                                  feature_descriptions=feature_descriptions)
    return model.transform(X_train), None if X_test is None else model.transform(X_test), model


def make_openai_llm(model, *, client=None, temperature=0.8):
    """Optional OpenAI adapter; select a model supporting JSON and temperature."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("provide an available model name")
    if client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the optional SDK: pip install openai") from exc
        client = OpenAI(timeout=60.0, max_retries=2)

    def generate(prompt):
        response = client.responses.create(
            model=model, input=prompt, temperature=temperature,
            instructions="You optimize tabular feature transformation programs using evolutionary experience. Return the requested JSON only.",
            text={"format": {"type": "json_object"}},
        )
        if not response.output_text:
            raise ValueError("provider returned no text; inspect completion/refusal status")
        return response.output_text

    return generate
