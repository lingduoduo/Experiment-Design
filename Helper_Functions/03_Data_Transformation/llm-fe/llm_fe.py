"""LLM-guided evolutionary feature programs inspired by LLM-FE.

Abhyankar, Shojaee & Reddy: https://arxiv.org/abs/2503.14434.
Independent implementation with island memory, score clusters, Boltzmann (or
top-k) parent selection and whole-program mutation/crossover. Extensions for
regulated domains: a structured knowledge base injected into every prompt,
layered verification (L1 execution, L2 statistical quality, L3 model effect)
and per-feature provenance to cited knowledge. No benchmark reproduction claim;
provenance links are recorded claims, not proof of domain validity.
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import numbers

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import get_scorer
from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, OneHotEncoder
from sklearn.utils.validation import check_is_fitted

if __package__:
    from .knowledge import KnowledgeAsset, knowledge_assets
    from .population import FeatureProgram, IslandMemory
    from .program_runner import run_program, validate_program
    from .verification import resolve_estimator, statistical_screen
else:
    from knowledge import KnowledgeAsset, knowledge_assets
    from population import FeatureProgram, IslandMemory
    from program_runner import run_program, validate_program
    from verification import resolve_estimator, statistical_screen

IDENTITY_PROGRAM = "def modify_features(df):\n    return df.copy()\n"
PARENT_SELECTION = ("boltzmann", "top_k")


def _fingerprint(code):
    tree = validate_program(code)
    # Comments/formatting/docstrings do not define a new transformation.
    function = tree.body[0]
    if (function.body and isinstance(function.body[0], ast.Expr)
            and isinstance(function.body[0].value, ast.Constant)
            and isinstance(function.body[0].value.value, str)):
        function.body.pop(0)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _string_constants(code):
    return {node.value for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.Constant) and isinstance(node.value, str)}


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


def _proposal(proposal):
    """(code, explanation, {feature name: declaration}) from one response entry."""
    if not isinstance(proposal, dict):
        raise ValueError("each program must be an object")
    code, explanation = proposal.get("code"), proposal.get("explanation")
    if not isinstance(code, str):
        raise ValueError("each program needs code text")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("each program needs a domain explanation")
    features = proposal.get("features", [])
    if not isinstance(features, list):
        raise ValueError("features must be a list of declarations")
    declarations = {}
    for item in features:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ValueError("each feature declaration needs a name")
        if item["name"] in declarations:
            raise ValueError(f"feature declared twice: {item['name']}")
        declarations[item["name"]] = item
    return code, explanation, declarations


def _provenance(item, strings, columns, knowledge, required):
    """Check one feature's declaration; returns (record, reasons)."""
    if item is None:
        return None, ["undeclared"] if required else []
    reasons = []
    inputs, ids, rationale = item.get("input_columns"), item.get("knowledge_ids"), item.get("rationale")
    valid_inputs = isinstance(inputs, list) and inputs and all(isinstance(c, str) for c in inputs)
    if not valid_inputs:
        reasons.append("invalid_input_columns")
    elif set(inputs) - set(columns):
        reasons.append("unknown_input_columns")
    elif set(inputs) - strings:
        # Every declared input must be referenced by name in the program text.
        reasons.append("inputs_not_in_code")
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        reasons.append("invalid_knowledge_ids")
    elif any(i not in knowledge for i in ids):
        reasons.append("unknown_knowledge_ids")
    elif required and not ids:
        reasons.append("uncited")
    elif valid_inputs and any(knowledge[i].fields and not set(knowledge[i].fields) & set(inputs)
                              for i in ids):
        # Field-specific knowledge only supports features built from its fields.
        reasons.append("ungrounded_citation")
    if not isinstance(rationale, str) or not rationale.strip():
        reasons.append("missing_rationale")
    record = {"input_columns": inputs, "knowledge_ids": ids, "rationale": rationale}
    return record, reasons


def _serialize(row, target_name, label):
    parts = ", ".join(f"{column} is {'missing' if pd.isna(value) else value}"
                      for column, value in row.items())
    return f"If {parts}, Then {target_name} is {label}."


def _json_safe(value):
    return json.loads(json.dumps(value, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)))


class LLMFEResult:
    """Replayable best program with frozen training statistics, without an LLM.

    ``program_columns`` is what the code returns; ``output_columns`` is the
    verified subset that is kept.
    """
    def __init__(self, code, explanation, baseline_score, best_score, input_columns,
                 output_columns, history, statistics=None, timeout=30.0,
                 program_columns=None, provenance=None):
        self.code = code
        self.explanation = explanation
        self.baseline_score = baseline_score
        self.best_score = best_score
        self.input_columns = tuple(input_columns)
        self.output_columns = tuple(output_columns)
        self.program_columns = tuple(program_columns or output_columns)
        self.history = history
        self.statistics = statistics or {}
        self.timeout = timeout
        self.provenance = provenance or {}

    def transform(self, X):
        _validate_frame(X)
        if set(X.columns) != set(self.input_columns):
            raise ValueError("predictor columns must match training")
        frame = X.loc[:, list(self.input_columns)]
        if _fingerprint(self.code) == _fingerprint(IDENTITY_PROGRAM):
            result = frame.copy(deep=True)
        else:
            result = run_program(self.code, [(frame, None)], self.timeout,
                                 fitted_statistics=self.statistics)[0][0]
        if tuple(result.columns) != self.program_columns:
            raise ValueError("generated output schema differs from training")
        return result.loc[:, list(self.output_columns)]


class _LLMFEBase(BaseEstimator):
    def __init__(self, llm, *, estimator=None, knowledge=None, iterations=20, batch_size=3,
                 n_islands=3, population_size=50, parents_per_prompt=3,
                 parent_selection="boltzmann", temperature=0.1, temperature_period=10000,
                 min_improvement=0.0, scoring=None, validation_size=0.25, n_splits=1,
                 sample_rows=10, max_knowledge=40, require_provenance=True, max_missing=0.5,
                 max_correlation=0.98, signal_quantile=0.95, n_permutations=20,
                 min_signal=1e-3, statistical_rows=2000, ablation=True, ablation_tolerance=0.0,
                 n_jobs=1, random_state=0, timeout=30.0):
        self.llm = llm
        self.estimator = estimator
        self.knowledge = knowledge
        self.iterations = iterations
        self.batch_size = batch_size
        self.n_islands = n_islands
        self.population_size = population_size
        self.parents_per_prompt = parents_per_prompt
        self.parent_selection = parent_selection
        self.temperature = temperature
        self.temperature_period = temperature_period
        self.min_improvement = min_improvement
        self.scoring = scoring
        self.validation_size = validation_size
        self.n_splits = n_splits
        self.sample_rows = sample_rows
        self.max_knowledge = max_knowledge
        self.require_provenance = require_provenance
        self.max_missing = max_missing
        self.max_correlation = max_correlation
        self.signal_quantile = signal_quantile
        self.n_permutations = n_permutations
        self.min_signal = min_signal
        self.statistical_rows = statistical_rows
        self.ablation = ablation
        self.ablation_tolerance = ablation_tolerance
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.timeout = timeout

    def _check_parameters(self):
        for name in ("iterations", "batch_size", "n_islands", "population_size",
                     "parents_per_prompt", "temperature_period", "n_splits", "n_permutations",
                     "statistical_rows", "n_jobs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("sample_rows", "max_knowledge"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("temperature", "timeout", "min_improvement", "min_signal", "ablation_tolerance"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not np.isfinite(value) or value < 0
                    or (name in {"temperature", "timeout"} and value == 0)):
                raise ValueError(f"invalid {name}")
        if self.parent_selection not in PARENT_SELECTION:
            raise ValueError(f"parent_selection must be one of {PARENT_SELECTION}")
        if not isinstance(self.max_missing, numbers.Real) or not 0 <= self.max_missing <= 1:
            raise ValueError("max_missing must be in [0, 1]")
        if not isinstance(self.max_correlation, numbers.Real) or not 0 < self.max_correlation <= 1:
            raise ValueError("max_correlation must be in (0, 1]")
        if self.signal_quantile is not None and (
                not isinstance(self.signal_quantile, numbers.Real) or not 0 < self.signal_quantile < 1):
            raise ValueError("signal_quantile must be in (0, 1) or None to skip the signal check")
        for name in ("require_provenance", "ablation"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")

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
        self._check_parameters()
        knowledge = knowledge_assets(X, self.knowledge)
        classification = self._task == "classification"
        if classification and len(np.unique(labels)) < 2:
            raise ValueError("classification needs at least two classes")
        if not classification and (not np.issubdtype(labels.dtype, np.number)
                                   or not np.isfinite(labels).all()):
            raise ValueError("regression target must be finite numeric values")
        if (X_valid is None) != (y_valid is None):
            raise ValueError("supply both X_valid and y_valid")
        encoder = LabelEncoder().fit(labels) if classification else None
        encode = encoder.transform if classification else (lambda values: values)
        if X_valid is not None:
            _validate_frame(X_valid)
            valid_labels = _target(X_valid, y_valid)
            if set(X.columns) != set(X_valid.columns):
                raise ValueError("validation predictors must match training columns")
            if classification and set(np.unique(valid_labels)) - set(encoder.classes_):
                raise ValueError("validation labels contain classes absent from training")
            frame = pd.concat([X, X_valid.loc[:, X.columns]], ignore_index=True)
            evaluation_labels = np.concatenate([encode(labels), encode(valid_labels)])
            splits = [(np.arange(len(X)), np.arange(len(X), len(frame)))]
            context, context_labels = X, labels
        else:
            splitter = StratifiedShuffleSplit if classification else ShuffleSplit
            splits = list(splitter(n_splits=self.n_splits, test_size=self.validation_size,
                                   random_state=self.random_state).split(X, labels))
            frame, evaluation_labels = X, encode(labels)
            context, context_labels = X.iloc[splits[0][0]], labels[splits[0][0]]
        scoring = self.scoring or ("accuracy" if classification else "neg_root_mean_squared_error")
        scorer = get_scorer(scoring)
        estimator = resolve_estimator(self.estimator, classification, self.random_state)
        rng = np.random.default_rng(self.random_state)
        jobs = [(frame.iloc[tr], frame.iloc[va]) for tr, va in splits] + [(X, None)]
        screening_input, screening_labels = jobs[0][0], evaluation_labels[splits[0][0]]

        def scores(transformed, columns):
            columns, results = list(columns), []
            for (train, valid, _), (tr, va) in zip(transformed, splits):
                model = _pipeline(train[columns], estimator)
                model.fit(train[columns], evaluation_labels[tr])
                score = float(scorer(model, valid[columns], evaluation_labels[va]))
                if not np.isfinite(score):
                    raise ValueError("evaluation returned a nonfinite score")
                results.append(score)
            return results

        def evaluate(code, explanation, declarations, generation, parents, island_index):
            # L1: allowlisted, timed execution in a spawned worker with a fixed schema.
            if code == IDENTITY_PROGRAM:
                transformed = [(train.copy(), None if valid is None else valid.copy(), {})
                               for train, valid in jobs]
            else:
                transformed = run_program(code, jobs, self.timeout)
            schema = tuple(transformed[-1][0].columns)
            for train, valid, _ in transformed[:-1]:
                if tuple(train.columns) != schema or tuple(valid.columns) != schema:
                    raise ValueError("program produced inconsistent schemas across splits")
            first = transformed[0][0]
            # New columns and rewritten inputs are both generated features.
            derived = [c for c in schema if c not in X.columns or not first[c].equals(screening_input[c])]
            strings = _string_constants(code)
            features, rejected = {}, {}
            for column in derived:
                record, reasons = _provenance(declarations.get(column), strings, X.columns,
                                              knowledge, self.require_provenance)
                if reasons:
                    rejected[column] = {"layer": "provenance", "reasons": reasons}
                else:
                    features[column] = {"provenance": record}
            if features:
                # L2: statistical quality on the first split's TRAINING rows only.
                reports = statistical_screen(
                    first, screening_labels, list(features), [c for c in schema if c not in derived],
                    classification=classification, max_missing=self.max_missing,
                    max_correlation=self.max_correlation, signal_quantile=self.signal_quantile,
                    permutations=self.n_permutations, min_signal=self.min_signal,
                    max_rows=self.statistical_rows, seed=self.random_state)
                for column, report in reports.items():
                    if report["passed"]:
                        features[column]["statistics"] = report
                    else:
                        rejected[column] = {"layer": "statistical", "reasons": report["reasons"],
                                            "statistics": report}
                        del features[column]
            if derived and not features:
                raise ValueError("every generated feature failed verification: " + json.dumps(
                    {c: r["reasons"] for c, r in rejected.items()}))
            kept = tuple(c for c in schema if c not in rejected)
            # L3 (program level): downstream validation score is the fitness.
            fold_scores = scores(transformed, kept)
            program = FeatureProgram(code, explanation, float(np.mean(fold_scores)), tuple(fold_scores),
                                     kept, _fingerprint(code), generation, tuple(parents),
                                     island_index, schema, features, rejected)
            return program, transformed

        best, best_transformed = evaluate(IDENTITY_PROGRAM, "Original predictors", {}, -1, (), -1)
        baseline_score = best.score
        islands = [IslandMemory(self.population_size) for _ in range(self.n_islands)]
        for island in islands:
            island.add(best)
        # Successful programs (and failures) are cached by code and declarations.
        cache, failures = {(best.fingerprint, "{}"): best}, {}
        programs = {best.fingerprint: best}
        history, generation_scores = [], []
        self.history_ = history
        self.islands_ = islands
        self.generation_scores_ = generation_scores
        target_name = str(getattr(y, "name", None) or "target")
        sample_count = min(self.sample_rows, len(context))
        indices = rng.choice(len(context), sample_count, replace=False)
        examples = [_serialize(context.iloc[i], target_name, context_labels[i]) for i in indices]
        domain = [asset.prompt() for asset in knowledge.values() if asset.kind != "schema_metadata"]
        knowledge_prompt = {
            "assets": domain[:self.max_knowledge], "omitted_assets": max(0, len(domain) - self.max_knowledge),
            "schema_ids": "Each column c also has the citable asset 'schema:c' (its metadata only).",
        }
        for generation in range(self.iterations):
            island_index = int(rng.integers(self.n_islands))
            island = islands[island_index]
            threshold = island.best_score
            parents = (island.top_k(self.parents_per_prompt) if self.parent_selection == "top_k" else
                       island.sample(self.parents_per_prompt, rng, self.temperature, self.temperature_period))
            parent_ids = tuple(p.fingerprint for p in parents)
            prompt = {
                "method": "LLM-FE", "generation": generation, "island": island_index,
                "response_batch_size": self.batch_size,
                "task": self._task, "task_description": task_description,
                "target_name": target_name,
                "features": [{"name": c, "dtype": str(context[c].dtype),
                              "description": str(feature_descriptions.get(c, "")),
                              "missing_fraction": float(context[c].isna().mean())} for c in context],
                "training_examples": examples,
                "knowledge": knowledge_prompt,
                "evaluation": {
                    "scoring": scoring, "higher_is_better": True, "splits": len(splits),
                    "baseline_score": baseline_score, "estimator": repr(estimator),
                    "pseudocode": "For each fixed split: transform training and validation "
                        "separately, fitting fe statistics on training only; fit preprocessing "
                        "and estimator on training; score validation; return mean score.",
                    "verification": [
                        "L1 execution: allowlisted syntax, no errors, finish within "
                        f"{self.timeout} seconds, same rows/index and a fixed schema.",
                        "Provenance: every new or rewritten column must be declared with its "
                        "input_columns (named in the code), cited knowledge_ids and a rationale. "
                        "Field-specific knowledge can only support features using those fields.",
                        f"L2 statistics on training rows: missing rate <= {self.max_missing}, not "
                        f"constant, |correlation| < {self.max_correlation} with kept columns, and "
                        + ("mutual information with the target above shuffled-feature noise."
                           if self.signal_quantile is not None else "no signal test."),
                        "Rejected columns are dropped before scoring; a program whose generated "
                        "columns all fail is discarded.",
                        "L3 model effect: the validation score is the fitness; for the final "
                        "program, features whose removal does not lower it are dropped.",
                    ]},
                "operation": "crossover_and_mutation" if len(parents) > 1 else "mutation",
                "parents": [{"code": p.code, "explanation": p.explanation, "score": p.score,
                             "fold_scores": p.fold_scores, "id": p.fingerprint,
                             "features": {name: f["provenance"] for name, f in p.features.items()},
                             "rejected": {name: r["reasons"] for name, r in p.rejected.items()}}
                            for p in parents],
                "recent_feedback": history[-self.batch_size * 3:],
                "instructions": f"Return JSON with exactly {self.batch_size} distinct programs. "
                    "Each must define a COMPLETE standalone modify_features(df) function returning a "
                    "DataFrame; it always receives original predictors, not previous outputs. Mutate "
                    "and recombine successful parent ideas. Ground features in the supplied knowledge "
                    "assets: build interactions, nonlinear transforms, categorical combinations, dates "
                    "and selections that the cited assets support. For EVERY new or rewritten column "
                    "add an entry to 'features' with name, input_columns, knowledge_ids (cite domain "
                    "assets where they apply, schema:<column> otherwise) and a one-sentence rationale. "
                    "Preserve rows/index and use the same output columns on unseen rows. No target "
                    "access, imports, annotations, decorators, nested functions, lambdas, "
                    "comprehensions, I/O, or private attributes. pd and np are provided. Use row-wise "
                    "expressions and fixed thresholds; no batch aggregates or data-dependent bins. For "
                    "TRAINING-FITTED statistics use fe.frequency(df['category'], key='unique_name') or "
                    "fe.group_stat(df['category'], df['value'], key='unique_name', statistic='mean'). "
                    "Available group statistics: mean, median, min, max, std, nunique. Use each helper "
                    "key once per function. Validation/test reuse training mappings. Unseen groups "
                    "yield NaN (imputed downstream); unseen frequency categories yield zero.",
                "response_format": {"programs": [{
                    "code": "def modify_features(df):\n    out = df.copy()\n    out['interaction'] = df['a'] * df['b']\n    return out",
                    "explanation": "Domain justification",
                    "features": [{"name": "interaction", "input_columns": ["a", "b"],
                                  "knowledge_ids": ["rule-id"], "rationale": "Why rule-id implies it"}]}]},
            }
            text = self.llm(json.dumps(prompt, default=str))  # Provider failures propagate.
            try:
                proposals = _response(text, self.batch_size)
            except (ValueError, TypeError) as exc:
                history.append({"generation": generation, "island": island_index,
                                "error": f"{type(exc).__name__}: {exc}", "response": text})
                generation_scores.append({"generation": generation, "island": island_index,
                                          "valid": 0, "discarded": 0, "batch_best": None,
                                          "global_best": best.score})
                continue
            prepared = []
            for proposal in proposals:
                record = {"generation": generation, "island": island_index,
                          "parents": parent_ids, "admitted": False}
                try:
                    code, explanation, declarations = _proposal(proposal)
                    record.update(code=code, explanation=explanation)
                    key = (_fingerprint(code), json.dumps(declarations, sort_keys=True, default=str))
                    prepared.append((record, key, code, explanation, declarations))
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {exc}"
                    prepared.append((record, None, None, None, None))
            pending = {}
            for _, key, code, explanation, declarations in prepared:
                if key is not None and key not in cache and key not in failures and key not in pending:
                    pending[key] = (code, explanation, declarations)

            def attempt(key):
                code, explanation, declarations = pending[key]
                try:
                    return key, evaluate(code, explanation, declarations, generation, parent_ids,
                                         island_index), None
                except Exception as exc:
                    return key, None, f"{type(exc).__name__}: {exc}"

            if self.n_jobs == 1 or len(pending) < 2:
                outcomes = list(map(attempt, pending))
            else:
                with ThreadPoolExecutor(min(self.n_jobs, len(pending))) as pool:
                    outcomes = list(pool.map(attempt, pending))
            evaluated = {key: (value, error) for key, value, error in outcomes}
            batch_scores, discarded = [], 0
            for record, key, *_ in prepared:
                if key is None:
                    discarded += 1
                    history.append(record)
                    continue
                fresh = key in evaluated
                record["cached"] = not fresh
                value, error = evaluated.pop(key) if fresh else (None, failures.get(key))
                if fresh and error is not None:
                    failures[key] = error
                if error is not None:
                    record["error"] = error
                    discarded += 1
                    history.append(record)
                    continue
                if fresh:
                    candidate, transformed = value
                    cache[key] = candidate
                    programs.setdefault(candidate.fingerprint, candidate)
                    if candidate.score > best.score + self.min_improvement:
                        best, best_transformed = candidate, transformed
                candidate = cache[key]
                record.update(score=candidate.score, fold_scores=candidate.fold_scores,
                              features=sorted(candidate.features),
                              rejected={c: r["reasons"] for c, r in candidate.rejected.items()})
                batch_scores.append(candidate.score)
                # Compare every member of a batch with its island's score at
                # generation start, preserving distinct equal-fitness programs.
                if candidate.score > threshold + self.min_improvement:
                    record["admitted"] = island.add(candidate)
                history.append(record)
            generation_scores.append({
                "generation": generation, "island": island_index, "valid": len(batch_scores),
                "discarded": discarded, "batch_best": max(batch_scores, default=None),
                "global_best": best.score})

        # L3 (feature level): backward ablation of generated features of T*.
        kept, final_score = list(best.columns), best.score
        features, rejected = copy.deepcopy(best.features), copy.deepcopy(best.rejected)
        if self.ablation:
            for column in [c for c in best.columns if c in best.features]:
                trial = [c for c in kept if c != column]
                if not trial:
                    continue
                without = float(np.mean(scores(best_transformed, trial)))
                entry = {"score_with": final_score, "score_without": without,
                         "contribution": final_score - without}
                if entry["contribution"] <= self.ablation_tolerance:
                    kept, final_score = trial, without
                    rejected[column] = {"layer": "model_effect", "reasons": ["no_contribution"],
                                        "ablation": entry}
                    del features[column]
                else:
                    features[column]["ablation"] = entry
        best_frame = best_transformed[-1][0][kept]
        final_labels = encode(labels)
        model = _pipeline(best_frame, estimator)
        model.fit(best_frame, final_labels)

        lineage, frontier, seen = [], list(best.parents), set()
        while frontier:
            fingerprint = frontier.pop(0)
            if fingerprint in seen or fingerprint not in programs:
                continue
            seen.add(fingerprint)
            ancestor = programs[fingerprint]
            lineage.append({"id": fingerprint, "generation": ancestor.generation,
                            "island": ancestor.island, "score": ancestor.score})
            frontier.extend(ancestor.parents)
        provenance = _json_safe({
            "method": "LLM-FE", "task_description": task_description, "target": target_name,
            "scoring": scoring, "estimator": repr(estimator), "baseline_score": baseline_score,
            "search_score": best.score, "final_score": final_score,
            "program": {"id": best.fingerprint, "generation": best.generation, "island": best.island,
                        "code": best.code, "explanation": best.explanation, "lineage": lineage},
            "features": [dict(name=name, **(features[name]["provenance"] or dict.fromkeys(
                                  ("input_columns", "knowledge_ids", "rationale"))),
                              knowledge=[knowledge[i].snapshot() for i in
                                         (features[name]["provenance"] or {}).get("knowledge_ids") or ()],
                              statistics=features[name].get("statistics"),
                              ablation=features[name].get("ablation"))
                         for name in kept if name in features],
            "unchanged_inputs": [c for c in kept if c not in features],
            "rejected": rejected, "generation_scores": generation_scores,
            "verification": {"require_provenance": self.require_provenance,
                             "max_missing": self.max_missing, "max_correlation": self.max_correlation,
                             "signal_quantile": self.signal_quantile, "ablation": self.ablation},
        })
        self.result_ = LLMFEResult(best.code, best.explanation, baseline_score, final_score,
                                   tuple(X.columns), tuple(kept), history, best_transformed[-1][2],
                                   self.timeout, best.program_columns, provenance)
        self.best_program_ = best
        self.baseline_score_ = baseline_score
        self.best_score_ = final_score
        self.provenance_ = provenance
        self.knowledge_ = knowledge
        self.scoring_ = scoring
        self.estimator_ = estimator
        self.label_encoder_ = encoder
        self.model_ = model
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        if classification:
            self.classes_ = encoder.classes_
        return self

    def transform(self, X):
        check_is_fitted(self, "result_")
        return self.result_.transform(X)

    def predict(self, X):
        check_is_fitted(self, "model_")
        predictions = self.model_.predict(self.transform(X))
        if self.label_encoder_ is None:
            return predictions
        return self.label_encoder_.inverse_transform(np.asarray(predictions).astype(int).ravel())

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "result_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("input_features must match training columns")
        return np.asarray(self.result_.output_columns, dtype=object)

    def export_provenance(self, path):
        """Write the audit record (program, lineage, per-feature knowledge
        snapshots, verification reports, rejections, per-generation scores)."""
        check_is_fitted(self, "provenance_")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.provenance_, handle, indent=2, ensure_ascii=False)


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
            instructions="You optimize tabular feature transformation programs using evolutionary "
                         "experience and the supplied domain knowledge. Return the requested JSON only.",
            text={"format": {"type": "json_object"}},
        )
        if not response.output_text:
            raise ValueError("provider returned no text; inspect completion/refusal status")
        return response.output_text

    return generate


__all__ = ["KnowledgeAsset", "LLMFEClassifier", "LLMFERegressor", "LLMFEResult",
           "llm_fe_transform", "make_openai_llm"]
