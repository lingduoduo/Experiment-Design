"""Knowledge-guided feature engineering inspired by KnowFeat (2026).

https://arxiv.org/abs/2609.03529. Independent implementation; provenance links
are recorded claims, not proof of domain validity or regulatory compliance.
"""
from __future__ import annotations

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import json
import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

if __package__:
    from .knowledge import DEFAULT_DIMENSIONS, KNOWLEDGE_TYPES, KnowledgeAsset, dimension_budgets, knowledge_assets
    from .program_runner import run_program, run_feature_programs, validate_program
    from .verification import (calibrate_thresholds, default_estimator, feature_importance,
                               fit_evaluator, statistical_check, TabularEncoder)
else:
    from knowledge import DEFAULT_DIMENSIONS, KNOWLEDGE_TYPES, KnowledgeAsset, dimension_budgets, knowledge_assets
    from program_runner import run_program, run_feature_programs, validate_program
    from verification import (calibrate_thresholds, default_estimator, feature_importance,
                              fit_evaluator, statistical_check, TabularEncoder)


def _frame(X):
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("predictors must be a nonempty DataFrame with unique columns")
    if not all(isinstance(c, str) for c in X):
        raise ValueError("predictor column names must be strings")


def _response(text):
    if not isinstance(text, str):
        raise ValueError("LLM callback must return text")
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("return a JSON tool call object")
    return result


def _fingerprint(code):
    tree = validate_program(code)
    function = tree.body[0]
    if (function.body and isinstance(function.body[0], ast.Expr)
            and isinstance(function.body[0].value, ast.Constant)
            and isinstance(function.body[0].value.value, str)):
        function.body.pop(0)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


def _max_abs_correlation(values, others):
    """Largest |Pearson| between a candidate and other candidates' full outputs."""
    best = 0.
    left = np.asarray(values, dtype=float)
    for other in others:
        right = np.asarray(other, dtype=float)
        mask = np.isfinite(left) & np.isfinite(right)
        if mask.sum() > 2 and np.std(left[mask]) > 0 and np.std(right[mask]) > 0:
            best = max(best, float(abs(np.corrcoef(left[mask], right[mask])[0, 1])))
    return best


def _check_grounding(arguments, available, inputs):
    """Enforce the paper's provenance chain on registration.

    Every cited knowledge ID must appear in the reasoning chain (rationale or a
    computation step: "Because <ID> indicates <insight>, we compute ..."), and a
    cited asset that concerns specific fields must share at least one of them with
    the feature's input columns. A violation is returned to the agent as an L1
    repair error, like a code error.
    """
    chain = " ".join([arguments["design_rationale"], *arguments["computation_steps"]])
    unreferenced = [key for key in arguments["knowledge_ids"] if key not in chain]
    if unreferenced:
        raise ValueError(f"reasoning chain must reference every cited knowledge ID; missing {unreferenced}. "
                         "Write steps like 'Because <ID> indicates <insight>, we compute <transformation>'")
    for key in arguments["knowledge_ids"]:
        fields = available[key].fields
        if fields and not set(fields) & set(inputs):
            raise ValueError(f"cited asset {key} concerns fields {list(fields)}, none of which are input_columns")


def _explore(X, columns, sample_rows):
    if not isinstance(columns, list) or not columns or not set(columns).issubset(X.columns):
        raise ValueError("explore_data columns must be a nonempty list of predictor names")
    frame = X.loc[:, columns]
    description = frame.describe(include="all").astype(object).where(lambda df: pd.notna(df), None).to_dict()
    return {"rows": len(frame), "statistics": description,
            "missing_rate": frame.isna().mean().to_dict(),
            "samples": json.loads(frame.head(sample_rows).to_json(orient="records", date_format="iso"))}


def _summarize(card, selected, scoring, max_correlation, max_missing):
    """Compact feature card in the paper's format: cited IDs, L2 values against
    thresholds, the deciding L3 deltas and precision, and the final decision."""
    l2, reports = card["verification"]["L2"], card["verification"]["L3"]
    admitted = [r for r in reports if r["passed"] and r["stage"] != "post_selection"]
    post = [r for r in reports if r["stage"] == "post_selection"]
    if selected:
        status = "accepted"
    elif card.get("removed_by") == "post_selection":
        status = "removed_post_selection"
    elif not l2["passed"]:
        status = "rejected_L2"
    else:
        status = "rejected_L3"
    statistics = {"iv": l2["iv"], "iv_threshold": l2["thresholds"]["iv"], "ks": l2["ks"],
                  "ks_threshold": l2["thresholds"]["ks"], "max_correlation": l2["redundancy"],
                  "correlation_threshold": max_correlation, "missing_rate": l2["missing_rate"],
                  "missing_threshold": max_missing, "passed": l2["passed"], "reasons": l2["reasons"]}
    text = (f"{card['name']}: grounded in {', '.join(card['knowledge_ids'])}. "
            f"L2: IV={l2['iv']:.3f} (threshold >{l2['thresholds']['iv']:.3f}), "
            f"KS={l2['ks']:.3f} (threshold >{l2['thresholds']['ks']:.3f}), "
            f"max correlation {l2['redundancy']:.2f} (<{max_correlation:g}), "
            f"missing {l2['missing_rate']:.0%} (<={max_missing:.0%})"
            + ("" if l2["passed"] else f", failed: {', '.join(l2['reasons'])}") + ".")
    deciding = post[-1] if post else admitted[-1] if admitted else reports[-1] if reports else None
    model = None
    if deciding is not None:
        before, after = deciding["before"], deciding["after"]
        model = {"stage": deciding["stage"], "passed": deciding["passed"], "metric": scoring,
                 "delta_roc_auc": after["roc_auc"] - before["roc_auc"],
                 "delta_recall": after["recall"] - before["recall"],
                 "precision": after["precision"], "seed_wins": deciding["seed_wins"],
                 "required_seed_wins": deciding["required_seed_wins"], "seeds": len(deciding["per_seed"])}
        text += (f" L3 ({deciding['stage']}): ΔAUC={model['delta_roc_auc'] * 100:+.2f} pp, "
                 f"ΔRecall={model['delta_recall'] * 100:+.2f} pp, precision {model['precision']:.1%}, "
                 f"seed wins {model['seed_wins']}/{model['seeds']}.")
    text += f" Decision: {status}."
    return {"status": status, "knowledge_ids": list(card["knowledge_ids"]), "L2": statistics,
            "L3": model, "text": text}


@dataclass
class FeatureArtifact:
    name: str
    code: str
    input_columns: tuple
    dimension: str
    statistics: dict
    provenance: dict

    def transform(self, X, timeout=30.):
        return run_program(self.code, [(X.loc[:, list(self.input_columns)], None)], timeout,
                           fitted_statistics=self.statistics)[0][0].rename(self.name)


@dataclass
class _Candidate:
    artifact: FeatureArtifact
    full: object
    folds: list
    last_against: tuple = field(default_factory=tuple)


class KnowFeatClassifier(ClassifierMixin, BaseEstimator):
    """Knowledge-backed binary feature engineering with sequential verification.

    llm(prompt) returns JSON calls to explore_data, register_feature, or finish.
    Registration immediately triggers L1/L2/L3 verification. X/y supplied to fit
    are development data only; keep an independent frozen test set outside fit.
    Default evaluation uses XGBoost and native TreeSHAP; a custom sklearn binary
    classifier can be supplied, with explicitly labeled importance fallback.
    """
    def __init__(self, llm, *, knowledge=None, knowledge_types=None,
                 dimensions=DEFAULT_DIMENSIONS, rounds=5, budget_per_dimension=3,
                 min_budget=1, patience=2, max_features=20, max_agent_steps=6,
                 max_repairs=2, n_noise=100, noise_quantile=0.95,
                 max_missing_rate=0.3, max_correlation=0.7,
                 seeds=(42, 123, 456, 789, 2024), validation_size=0.2,
                 scoring="roc_auc", positive_label=None, min_precision=0.9, decision_threshold=0.5,
                 min_improvement=0.0, estimator=None, sample_rows=0,
                 failure_memory=10, cross_examples=5, shap_rows=256,
                 timeout=30., random_state=42, min_seed_win_rate=0.5,
                 max_knowledge=40, n_jobs=1, min_iv=0.02, min_ks=0.05, post_selection=True):
        self.llm = llm
        self.knowledge = knowledge
        self.knowledge_types = knowledge_types
        self.dimensions = dimensions
        self.rounds = rounds
        self.budget_per_dimension = budget_per_dimension
        self.min_budget = min_budget
        self.patience = patience
        self.max_features = max_features
        self.max_agent_steps = max_agent_steps
        self.max_repairs = max_repairs
        self.n_noise = n_noise
        self.noise_quantile = noise_quantile
        self.max_missing_rate = max_missing_rate
        self.max_correlation = max_correlation
        self.seeds = seeds
        self.validation_size = validation_size
        self.scoring = scoring
        self.positive_label = positive_label
        self.min_precision = min_precision
        self.decision_threshold = decision_threshold
        self.min_improvement = min_improvement
        self.estimator = estimator
        self.sample_rows = sample_rows
        self.failure_memory = failure_memory
        self.cross_examples = cross_examples
        self.shap_rows = shap_rows
        self.timeout = timeout
        self.random_state = random_state
        self.min_seed_win_rate = min_seed_win_rate
        self.max_knowledge = max_knowledge
        self.n_jobs = n_jobs
        self.min_iv = min_iv
        self.min_ks = min_ks
        self.post_selection = post_selection

    def fit(self, X, y, *, task_description):
        _frame(X)
        target = np.asarray(y)
        if target.ndim != 1 or len(target) != len(X) or pd.isna(target).any():
            raise ValueError("target must be one-dimensional, nonmissing, and match X")
        if isinstance(y, pd.Series):
            if not y.index.equals(X.index): raise ValueError("target index must match X")
            if y.name in X.columns: raise ValueError("remove the named target from predictors")
        if not callable(self.llm): raise TypeError("llm must be callable")
        if not isinstance(task_description, str) or not task_description.strip():
            raise ValueError("provide a nonempty task_description")
        for name in ("rounds", "budget_per_dimension", "min_budget", "patience", "max_features",
                     "max_agent_steps", "n_noise", "failure_memory", "cross_examples", "shap_rows",
                     "n_jobs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_repairs", "sample_rows"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        for name in ("noise_quantile", "max_missing_rate", "max_correlation", "min_precision", "decision_threshold"):
            value = getattr(self, name)
            if isinstance(value, bool) or not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if (isinstance(self.min_seed_win_rate, bool) or not np.isfinite(self.min_seed_win_rate)
                or not 0 <= self.min_seed_win_rate <= 1):
            raise ValueError("min_seed_win_rate must be in [0, 1]")
        if self.max_knowledge is not None and (type(self.max_knowledge) is not int or self.max_knowledge < 1):
            raise ValueError("max_knowledge must be None or a positive integer")
        if not np.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if not np.isfinite(self.min_improvement) or self.min_improvement < 0:
            raise ValueError("min_improvement must be nonnegative and finite")
        for name in ("min_iv", "min_ks"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a nonnegative number")
        if not isinstance(self.post_selection, bool):
            raise ValueError("post_selection must be a boolean")
        if self.scoring not in {"roc_auc", "recall"}:
            raise ValueError("scoring must be roc_auc or recall")
        if isinstance(self.dimensions, str):
            raise ValueError("dimensions must be a sequence, not text")
        dimensions = tuple(self.dimensions)
        if (not dimensions or len(set(dimensions)) != len(dimensions)
                or not all(isinstance(d, str) and d for d in dimensions)):
            raise ValueError("dimensions must be unique nonempty names")
        seeds = tuple(self.seeds)
        if not seeds or len(set(seeds)) != len(seeds) or not all(type(seed) is int for seed in seeds):
            raise ValueError("seeds must be distinct integers")
        if self.budget_per_dimension < self.min_budget:
            raise ValueError("budget_per_dimension must cover min_budget")
        encoder = LabelEncoder().fit(target)
        if len(encoder.classes_) != 2:
            raise ValueError("KnowFeat IV/KS and evaluator require binary classification")
        class_labels = encoder.classes_.copy()
        if self.positive_label is not None:
            if self.positive_label not in class_labels:
                raise ValueError("positive_label must occur in training targets")
            positive = self.positive_label
            class_labels = np.asarray([label for label in class_labels if label != positive] + [positive],
                                      dtype=class_labels.dtype)
        labels = (target == class_labels[1]).astype(int)
        assets = knowledge_assets(X, self.knowledge, self.knowledge_types, dimensions)
        if not assets:
            raise ValueError("knowledge filtering left no assets to ground features")
        splits = [next(StratifiedShuffleSplit(n_splits=1, test_size=self.validation_size,
                                             random_state=seed).split(X, labels)) for seed in seeds]
        rng = np.random.default_rng(self.random_state)
        thresholds = calibrate_thresholds(labels, self.n_noise, self.noise_quantile, rng,
                                          {"iv": self.min_iv, "ks": self.min_ks})
        estimator = default_estimator() if self.estimator is None else self.estimator
        accepted, pool, history, failures, seen = [], [], [], [], set()
        self.history_, self.failure_memory_, self.provenance_ = history, failures, []
        self.thresholds_ = thresholds

        def feature_frame(candidates, fold=None, side=0):
            rows = np.arange(len(X)) if fold is None else splits[fold][side]
            result = X.iloc[rows].copy(deep=True)
            for candidate in candidates:
                values = candidate.full if fold is None else candidate.folds[fold][side]
                result[candidate.artifact.name] = np.asarray(values)
            return result

        required_wins = math.ceil(self.min_seed_win_rate * len(seeds))

        def fit_seed(candidates, fold):
            train_rows, valid_rows = splits[fold]
            train, valid = feature_frame(candidates, fold, 0), feature_frame(candidates, fold, 1)
            metrics, model, fitted_encoder = fit_evaluator(train, labels[train_rows], valid,
                labels[valid_rows], estimator, seeds[fold], self.decision_threshold)
            return metrics, (model, fitted_encoder, valid)

        def evaluate(candidates, reference=None):
            """Fit every seed (n_jobs at a time, in threads). Against a reference
            evaluation, stop as soon as too many seeds have failed to improve for
            the seed-majority rule to be met: most candidates are rejected, and
            L3 dominates runtime in the paper."""
            results, models, wins, losses = [], [], 0, 0
            for start in range(0, len(seeds), self.n_jobs):
                folds = range(start, min(start + self.n_jobs, len(seeds)))
                if self.n_jobs == 1:
                    batch = [fit_seed(candidates, fold) for fold in folds]
                else:
                    with ThreadPoolExecutor(max_workers=self.n_jobs) as pool_:
                        batch = list(pool_.map(lambda fold: fit_seed(candidates, fold), folds))
                for fold, (metrics, fitted) in zip(folds, batch):
                    results.append(metrics)
                    models.append(fitted)
                    if reference is not None:
                        if metrics[self.scoring] > reference["per_seed"][fold][self.scoring]:
                            wins += 1
                        else:
                            losses += 1
                if reference is not None and losses > len(seeds) - required_wins:
                    break
            means = {key: float(np.mean([r[key] for r in results])) for key in results[0]}
            return {"metrics": means, "per_seed": results, "models": models,
                    "seed_wins": wins, "complete": len(results) == len(seeds)}

        baseline = current = evaluate(accepted)

        def improves(evaluation):
            return (evaluation["complete"] and evaluation["seed_wins"] >= required_wins
                    and evaluation["metrics"][self.scoring] > current["metrics"][self.scoring] + self.min_improvement
                    and (self.scoring != "recall" or evaluation["metrics"]["precision"] >= self.min_precision))

        def remember(card, reason):
            failures.append({"name": card.get("name"), "dimension": card.get("dimension"),
                             "reason": reason, "code": card.get("code")})

        def model_check(candidate, stage):
            candidate.last_against = tuple(c.artifact.name for c in accepted)
            evaluation = evaluate(accepted + [candidate], reference=current)
            passed = improves(evaluation)
            report = {"stage": stage, "passed": passed, "against": candidate.last_against,
                "before": dict(current["metrics"]), "after": evaluation["metrics"],
                "per_seed": evaluation["per_seed"], "seeds": seeds[:len(evaluation["per_seed"])],
                "seed_wins": evaluation["seed_wins"], "required_seed_wins": required_wins,
                "early_stopped": not evaluation["complete"],
                "delta": evaluation["metrics"][self.scoring] - current["metrics"][self.scoring]}
            candidate.artifact.provenance["verification"]["L3"].append(report)
            return passed, evaluation

        def register(arguments, dimension, available, round_index):
            if not isinstance(arguments, dict): raise ValueError("register_feature arguments must be an object")
            for key in ("name", "code", "explanation", "design_rationale"):
                if not isinstance(arguments.get(key), str) or not arguments[key].strip():
                    raise ValueError(f"feature requires a nonempty {key}")
            for key in ("knowledge_ids", "computation_steps", "input_columns"):
                value = arguments.get(key)
                if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
                    raise ValueError(f"feature requires a nonempty {key} list")
            name, code = arguments["name"], arguments["code"]
            if name in X.columns or any(c.artifact.name == name for c in accepted + pool):
                raise ValueError("feature name collides with an existing column or candidate")
            if not set(arguments["knowledge_ids"]).issubset(available):
                raise ValueError("feature cites unknown or uninjected knowledge IDs")
            inputs = tuple(arguments["input_columns"])
            if len(set(inputs)) != len(inputs) or not set(inputs).issubset(X.columns):
                raise ValueError("input_columns must be unique raw predictor names")
            _check_grounding(arguments, available, inputs)
            fingerprint = _fingerprint(code)
            if fingerprint in seen: raise ValueError("this program has already been evaluated")
            jobs = [(X.iloc[tr].loc[:, list(inputs)], X.iloc[va].loc[:, list(inputs)]) for tr, va in splits]
            jobs.append((X.loc[:, list(inputs)], None))
            results = run_program(code, jobs, self.timeout)
            seen.add(fingerprint)
            card = {"name": name, "dimension": dimension, "round": round_index,
                "code": code, "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
                "explanation": arguments["explanation"], "design_rationale": arguments["design_rationale"],
                "computation_steps": list(arguments["computation_steps"]), "input_columns": inputs,
                "knowledge_ids": list(arguments["knowledge_ids"]),
                "knowledge_assets": [snapshots[key] for key in arguments["knowledge_ids"]],
                "verification": {"L1": {"passed": True, "independent_frames": 2 * len(splits) + 1}, "L3": []},
                "accepted": False,
                "calibration": {"n_noise": self.n_noise, "quantile": self.noise_quantile,
                                "random_state": self.random_state},
                "evaluation_protocol": {"seeds": seeds, "validation_size": self.validation_size,
                    "metric": self.scoring, "positive_label": str(class_labels[1]),
                    "precision_requirement": self.min_precision if self.scoring == "recall" else None,
                    "decision_threshold": self.decision_threshold}}
            artifact = FeatureArtifact(name, code, inputs, dimension, results[-1][2], card)
            candidate = _Candidate(artifact, results[-1][0], [(r[0], r[1]) for r in results[:-1]])
            l2 = statistical_check(candidate.full, labels,
                [c.full for c in accepted], thresholds, self.max_missing_rate, self.max_correlation)
            if l2["passed"]:
                # Different code, same values: skip the costly L3 refit of a pooled twin.
                twins = [c.artifact.name for c in pool if _max_abs_correlation(candidate.full, [c.full]) >= 0.999]
                if twins:
                    l2.update(passed=False, reasons=["duplicate_of_pool"], duplicate_of=twins[0])
            card["verification"]["L2"] = l2
            self.provenance_.append(card)
            return candidate

        # Snapshots (with content hashes) are computed once, not on every agent step.
        snapshots = {key: asset.snapshot() for key, asset in assets.items()}
        order = {key: index for index, key in enumerate(assets)}

        def knowledge_for(dimension):
            """Assets injected for one agent slot. With more than max_knowledge
            eligible assets, prefer those tagged for this dimension, then the least
            cited so far, so successive slots rotate through the knowledge base
            instead of resending all of it (prompt cost grows with every step)."""
            keys = [key for key, asset in assets.items() if not asset.dimensions or dimension in asset.dimensions]
            if self.max_knowledge is not None and len(keys) > self.max_knowledge:
                cited = Counter(key for card in self.provenance_ for key in card["knowledge_ids"])
                keys.sort(key=lambda key: (dimension not in assets[key].dimensions, cited[key], order[key]))
                keys = keys[:self.max_knowledge]
            return {key: assets[key] for key in keys}, len(keys)

        def importances(evaluation, candidates):
            """Mean native TreeSHAP (or labeled fallback) per candidate across seeds."""
            importance, methods = {c.artifact.name: 0. for c in candidates}, []
            if candidates:
                for model, fitted_encoder, validation_frame in evaluation["models"]:
                    values, method = feature_importance(model, fitted_encoder, validation_frame.iloc[:self.shap_rows])
                    methods.append(method)
                    for name in importance:
                        importance[name] += float(values[fitted_encoder.numeric_.index(name)]) / len(evaluation["models"])
            return importance, methods

        proposed = Counter({dimension: 0 for dimension in dimensions})
        budgets = {dimension: self.budget_per_dimension for dimension in dimensions}
        budget_history, cross_context, idle = [], [], 0
        for round_index in range(self.rounds):
            before_count = len(accepted)
            for dimension, budget in budgets.items():
                finished_dimension = False
                for slot in range(budget):
                    if len(accepted) >= self.max_features: break
                    available, _ = knowledge_for(dimension)
                    if not available: break
                    eligible = sum(1 for asset in assets.values()
                                   if not asset.dimensions or dimension in asset.dimensions)
                    transcript, repairs = [], 0
                    for step in range(self.max_agent_steps):
                        prompt = {"method": "KnowFeat", "round": round_index, "dimension": dimension,
                            "slot": slot, "task_description": task_description,
                            "classes": [str(label) for label in class_labels], "positive_label": str(class_labels[1]),
                            "knowledge": [snapshots[key] for key in available],
                            "knowledge_omitted": eligible - len(available),
                            "columns": list(X.columns), "current_metrics": current["metrics"],
                            "statistical_thresholds": thresholds, "transcript": transcript,
                            "recent_failures": [f for f in failures if f["dimension"] == dimension][-self.failure_memory:],
                            "cross_dimension_examples": cross_context,
                            "tools": {"explore_data": {"columns": ["raw_column"]},
                                "register_feature": {"name": "new_feature", "code": "def generate_feature(df):\n    return df['a'] * df['b']",
                                "knowledge_ids": ["schema:a"], "explanation": "Feature meaning",
                                "design_rationale": "Brief justification tied to the cited assets",
                                "computation_steps": ["Because schema:a indicates a signed signal, we compute its product with b"],
                                "input_columns": ["a", "b"]},
                                "finish": {}},
                            "instructions": "Return one JSON object with tool and arguments. Explore development "
                                "predictors as needed, then register exactly one feature. Registration immediately "
                                "triggers sequential L1/L2/L3 verification; batch proposals are forbidden. Cite only "
                                "injected knowledge IDs and give a concise design rationale, not private reasoning. "
                                "Code must define one unannotated generate_feature(df), returning one numeric pandas "
                                "Series with unchanged row index. df exposes only declared raw input_columns; never "
                                "use targets or row IDs as predictors. pd, np and fe are preloaded. Use row-wise "
                                "pandas/NumPy expressions or training-fitted fe.frequency(series,key='unique') / "
                                "fe.group_stat(groups,values,key='unique',statistic='mean') helpers. No imports, "
                                "I/O, private attributes, nested functions, lambdas, or arbitrary calls. Use a finish "
                                "tool call if no grounded new feature can be proposed. Repair L1 errors using feedback. "
                                "Provenance is checked: every cited knowledge ID must appear in the reasoning chain, "
                                "e.g. a step 'Because <ID> indicates <insight>, we compute <transformation>', and a "
                                "cited asset about specific fields must share a field with input_columns. L3 accepts "
                                "only features that improve the metric on a majority of evaluation seeds."}
                        text = self.llm(json.dumps(prompt, default=str))
                        arguments = {}
                        try:
                            action = _response(text)
                            tool, arguments = action.get("tool"), action.get("arguments", {})
                            if tool == "finish":
                                finished_dimension = True
                                break
                            if tool == "explore_data":
                                result = _explore(X, arguments.get("columns"), self.sample_rows)
                                transcript.append({"tool": tool, "result": result})
                                continue
                            if tool != "register_feature": raise ValueError("unknown tool")
                            proposed[dimension] += 1
                            candidate = register(arguments, dimension, available, round_index)
                        except Exception as exc:
                            report = {"round": round_index, "dimension": dimension, "stage": "L1_or_registration",
                                      "error": f"{type(exc).__name__}: {exc}", "response": text}
                            history.append(report)
                            transcript.append({"tool": "verification", "result": report})
                            repairs += 1
                            if repairs > self.max_repairs:
                                failed = arguments if isinstance(arguments, dict) else {}
                                remember({"name": failed.get("name"), "dimension": dimension,
                                          "code": failed.get("code")}, report["error"])
                                break
                            continue
                        card = candidate.artifact.provenance
                        if not card["verification"]["L2"]["passed"]:
                            remember(card, card["verification"]["L2"]["reasons"])
                            history.append({"round": round_index, "dimension": dimension, "name": card["name"],
                                            "stage": "L2", "passed": False, "quality": card["verification"]["L2"]})
                            break
                        passed, evaluation = model_check(candidate, "registration")
                        if passed:
                            accepted.append(candidate)
                            current = evaluation
                            card["accepted"] = True
                        else:
                            pool.append(candidate)
                            remember(card, "L3 did not improve the current feature set")
                        history.append({"round": round_index, "dimension": dimension, "name": card["name"],
                                        "stage": "L3", "passed": passed, "metrics": evaluation["metrics"]})
                        break
                    if finished_dimension:
                        break
            # Revisit L2-passed failures only after the accepted context changes.
            for candidate in sorted(list(pool), key=lambda c: -(c.artifact.provenance["verification"]["L2"]["iv"] +
                                                                 c.artifact.provenance["verification"]["L2"]["ks"])):
                if len(accepted) >= self.max_features: break
                if candidate.last_against == tuple(c.artifact.name for c in accepted): continue
                l2 = statistical_check(candidate.full, labels, [c.full for c in accepted],
                    thresholds, self.max_missing_rate, self.max_correlation)
                if not l2["passed"]: continue
                passed, evaluation = model_check(candidate, "forward_selection")
                if passed:
                    accepted.append(candidate)
                    pool.remove(candidate)
                    current = evaluation
                    candidate.artifact.provenance.update(accepted=True, accepted_via="forward_selection")
                history.append({"round": round_index, "name": candidate.artifact.name,
                                "stage": "forward_selection", "passed": passed})
            importance, methods = importances(current, accepted)
            dimension_scores = {}
            for dimension in dimensions:
                scores = [importance[c.artifact.name] for c in accepted if c.artifact.dimension == dimension]
                dimension_scores[dimension] = float(np.mean(scores)) if scores else 0.
            next_budgets = dimension_budgets(dimension_scores,
                len(dimensions) * self.budget_per_dimension, self.min_budget)
            budget_history.append({"round": round_index, "used": dict(budgets), "next": next_budgets,
                                   "dimension_importance": dimension_scores, "importance_methods": sorted(set(methods))})
            cross_context = [{"name": c.artifact.name, "dimension": c.artifact.dimension,
                              "explanation": c.artifact.provenance["explanation"], "code": c.artifact.code}
                             for c in sorted(accepted, key=lambda c: -importance[c.artifact.name])[:self.cross_examples]]
            budgets = next_budgets
            idle = idle + 1 if len(accepted) == before_count else 0
            if idle >= self.patience or len(accepted) >= self.max_features: break
        # L3 post-hoc selection: features accepted early can become redundant once
        # later ones arrive. Revisit them, least important first, and keep each
        # only if the set with it still beats the set without it under the same
        # seed-majority rule used for acceptance.
        if self.post_selection and len(accepted) > 1:
            importance, _ = importances(current, accepted)
            for candidate in sorted(list(accepted), key=lambda c: importance[c.artifact.name]):
                if len(accepted) < 2:
                    break
                others = [c for c in accepted if c is not candidate]
                without = evaluate(others)
                wins = sum(full[self.scoring] > reduced[self.scoring]
                           for full, reduced in zip(current["per_seed"], without["per_seed"]))
                delta = current["metrics"][self.scoring] - without["metrics"][self.scoring]
                needed = wins >= required_wins and delta > self.min_improvement
                valid_without = self.scoring != "recall" or without["metrics"]["precision"] >= self.min_precision
                keep = needed or not valid_without
                card = candidate.artifact.provenance
                card["verification"]["L3"].append({
                    "stage": "post_selection", "passed": keep,
                    "against": tuple(c.artifact.name for c in others),
                    "before": dict(without["metrics"]), "after": dict(current["metrics"]),
                    "per_seed": current["per_seed"], "seeds": seeds, "seed_wins": wins,
                    "required_seed_wins": required_wins, "early_stopped": False, "delta": delta})
                history.append({"stage": "post_selection", "name": card["name"], "passed": keep,
                                "metrics": without["metrics"] if not keep else current["metrics"]})
                if not keep:
                    accepted.remove(candidate)
                    current = without
                    card.update(accepted=False, removed_by="post_selection")
        final_names = {c.artifact.name for c in accepted}
        for card in self.provenance_:
            card["summary"] = _summarize(card, card["name"] in final_names, self.scoring,
                                         self.max_correlation, self.max_missing_rate)
        stages = ("proposed", "L1_passed", "L2_passed", "L3_passed", "selected")
        by_dimension = {}
        for dimension in dimensions:
            cards = [card for card in self.provenance_ if card["dimension"] == dimension]
            by_dimension[dimension] = dict(zip(stages, (
                proposed[dimension], len(cards),
                sum(card["verification"]["L2"]["passed"] for card in cards),
                sum(any(r["passed"] and r["stage"] != "post_selection" for r in card["verification"]["L3"])
                    for card in cards),
                sum(card["name"] in final_names for card in cards))))
        self.funnel_ = {stage: sum(counts[stage] for counts in by_dimension.values()) for stage in stages}
        self.funnel_["by_dimension"] = by_dimension
        # Final fit uses all supplied development rows. Frozen test data is never
        # supplied to this method and only reaches transform/predict afterwards.
        full = feature_frame(accepted)
        final_encoder = TabularEncoder()
        encoded = final_encoder.fit_transform(full)
        from sklearn.base import clone
        model = clone(estimator)
        if "random_state" in model.get_params(): model.set_params(random_state=seeds[0])
        model.fit(encoded, labels)
        self.model_, self.encoder_ = model, final_encoder
        self.features_ = [c.artifact for c in accepted]
        self.classes_ = class_labels
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.baseline_metrics_, self.best_metrics_ = baseline["metrics"], current["metrics"]
        self.budget_history_ = budget_history
        self.knowledge_ = assets
        return self

    def transform(self, X):
        check_is_fitted(self, "features_")
        _frame(X)
        if set(X.columns) != set(self.feature_names_in_):
            raise ValueError("predictor columns must match training")
        result = X.loc[:, list(self.feature_names_in_)].copy(deep=True)
        outputs = run_feature_programs(
            [(feature.code, feature.input_columns, feature.statistics) for feature in self.features_], X, self.timeout)
        for feature, values in zip(self.features_, outputs):
            result[feature.name] = np.asarray(values)
        return result

    def predict_proba(self, X):
        design = self.transform(X)
        return self.model_.predict_proba(self.encoder_.transform(design))

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("input_features must match training columns")
        return np.asarray(list(self.feature_names_in_) + [feature.name for feature in self.features_], dtype=object)

    def export_provenance(self, path):
        check_is_fitted(self, "features_")
        from pathlib import Path
        Path(path).write_text(json.dumps(self.provenance_, indent=2, default=str) + "\n")


def knowfeat_transform(X_train, y_train, X_test=None, *, llm, task_description, **kwargs):
    model = KnowFeatClassifier(llm, **kwargs).fit(X_train, y_train, task_description=task_description)
    return model.transform(X_train), None if X_test is None else model.transform(X_test), model


def make_openai_llm(model, *, client=None):
    if not isinstance(model, str) or not model.strip(): raise ValueError("provide a model name")
    if client is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the optional SDK: pip install openai") from exc
        client = OpenAI(timeout=60., max_retries=2)
    def generate(prompt):
        response = client.responses.create(model=model, input=prompt,
            instructions="You are a knowledge-grounded feature engineering agent. Return one requested JSON tool call only.",
            text={"format": {"type": "json_object"}})
        if not response.output_text: raise ValueError("provider returned no text")
        return response.output_text
    return generate
