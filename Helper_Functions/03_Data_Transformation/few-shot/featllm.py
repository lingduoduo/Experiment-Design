"""Few-shot feature engineering inspired by FeatLLM (Han et al., ICML 2024).

https://arxiv.org/abs/2404.09491
LLMs extract class-specific rules and compile them into binary-feature Python.
Nonnegative, bias-free softmax heads are trained and ensembled without LLM calls
at prediction time. This is an independent implementation, not benchmark code.
"""
from __future__ import annotations

import json
import numbers
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

if __package__:
    from .feature_code import run_rule_code
else:
    from feature_code import run_rule_code


def _json_response(text):
    if not isinstance(text, str):
        raise ValueError("LLM must return text")
    text = text.strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response must be a JSON object")
    return parsed


def _frame(X):
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns")
    if not all(isinstance(c, str) for c in X):
        raise ValueError("predictor column names must be strings")


def _rules(text, n_classes, n_rules):
    rules = _json_response(text).get("rules")
    if not isinstance(rules, list) or len(rules) != n_classes * n_rules:
        raise ValueError("return exactly rules_per_class rules for every class")
    ids, counts = set(), np.zeros(n_classes, dtype=int)
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("each rule must be an object")
        for key in ("id", "condition", "explanation"):
            if not isinstance(rule.get(key), str) or not rule[key].strip():
                raise ValueError(f"rule requires a nonempty {key}")
        class_id = rule.get("class_index")
        if type(class_id) is not int or not 0 <= class_id < n_classes:
            raise ValueError("invalid class_index")
        if rule["id"] in ids:
            raise ValueError("rule IDs must be unique")
        ids.add(rule["id"])
        counts[class_id] += 1
    if not np.all(counts == n_rules):
        raise ValueError("each class must have rules_per_class rules")
    return rules


def _fit_weights(Z, y, rule_classes, n_classes, l2, max_iter):
    """Convex cross-entropy with class-local weights constrained to be >= 0."""
    def objective(weights):
        logits = np.column_stack([
            Z[:, rule_classes == c] @ weights[rule_classes == c] for c in range(n_classes)
        ])
        loss = np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])
        residual = softmax(logits, axis=1)
        residual[np.arange(len(y)), y] -= 1
        gradient = np.mean(Z * residual[:, rule_classes], axis=0) + l2 * weights
        return loss + 0.5 * l2 * np.dot(weights, weights), gradient

    result = minimize(objective, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B",
                      bounds=[(0, None)] * Z.shape[1], options={"maxiter": max_iter})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"nonnegative head did not converge: {result.message}")
    return result.x, float(result.fun)


@dataclass
class RuleEnsembleMember:
    """One saved feature bag, generated rules/program, and fitted linear head."""
    columns: tuple
    rules: list
    code: str
    weights: np.ndarray
    rule_classes: np.ndarray
    loss: float


class FeatLLMClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage LLM feature engineering for few-shot tabular classification.

    Supply only the labeled few-shot training set to fit. ``llm(prompt) -> str``
    receives JSON prompts and returns the requested JSON. Stage 1 extracts rules;
    stage 2 translates them to Python using df predictors and an out DataFrame.
    Features replace raw predictors. Prediction averages class probabilities from
    independently trained nonnegative softmax heads. No validation set or LLM
    inference on new rows is required.
    """
    def __init__(self, llm, *, n_estimators=10, rules_per_class=10, max_features=30,
                 max_examples=32, max_retries=2, l2=0.001, max_iter=1000,
                 random_state=0, timeout=15.0):
        self.llm = llm
        self.n_estimators = n_estimators
        self.rules_per_class = rules_per_class
        self.max_features = max_features
        self.max_examples = max_examples
        self.max_retries = max_retries
        self.l2 = l2
        self.max_iter = max_iter
        self.random_state = random_state
        self.timeout = timeout

    def fit(self, X, y, *, task_description, feature_descriptions=None, class_descriptions=None):
        """Generate rules from labeled training examples and train ensemble heads.

        Labels and sampled rows ARE sent to the LLM. Hold out evaluation data
        before calling fit. API exceptions propagate; invalid responses/code are
        retried up to max_retries per stage and recorded in history_.
        """
        _frame(X)
        if not callable(self.llm):
            raise TypeError("llm must be callable")
        if not isinstance(task_description, str) or not task_description.strip():
            raise ValueError("provide a nonempty task_description")
        for name in ("n_estimators", "rules_per_class", "max_iter"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("max_features", "max_examples"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be None or a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        for name in ("l2", "timeout"):
            value = getattr(self, name)
            if not isinstance(value, numbers.Real) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.timeout == 0:
            raise ValueError("timeout must be positive")
        target = np.asarray(y)
        if target.ndim != 1 or len(target) != len(X) or pd.isna(target).any():
            raise ValueError("y must be a nonmissing one-dimensional target matching X")
        if isinstance(y, pd.Series):
            if not y.index.equals(X.index):
                raise ValueError("target Series index must match X")
            if y.name in X.columns:
                raise ValueError("remove the named target from predictors")
        encoder = LabelEncoder().fit(target)
        labels = encoder.transform(target)
        n_classes = len(encoder.classes_)
        if n_classes < 2:
            raise ValueError("classification requires at least two classes")
        if self.max_examples is not None and self.max_examples < n_classes:
            raise ValueError("max_examples must allow at least one example per class")
        feature_descriptions = {} if feature_descriptions is None else feature_descriptions
        class_descriptions = {} if class_descriptions is None else class_descriptions
        if not isinstance(feature_descriptions, dict) or not isinstance(class_descriptions, dict):
            raise TypeError("feature_descriptions and class_descriptions must be dictionaries")
        rng = np.random.default_rng(self.random_state)
        members, history = [], []
        for trial in range(self.n_estimators):
            feature_count = min(self.max_features or X.shape[1], X.shape[1])
            columns = tuple(rng.choice(np.asarray(X.columns), feature_count, replace=False).tolist())
            limit = min(self.max_examples or len(X), len(X))
            selected = [int(rng.choice(np.flatnonzero(labels == c))) for c in range(n_classes)]
            rest = np.setdiff1d(np.arange(len(X)), selected)
            selected.extend(rng.choice(rest, limit - len(selected), replace=False).tolist())
            rng.shuffle(selected)
            examples = json.loads(X.iloc[selected].loc[:, list(columns)].to_json(
                orient="records", date_format="iso"))
            # Separate label metadata from predictor names to avoid collisions.
            examples = [{"predictors": values, "class_index": int(labels[row])}
                        for values, row in zip(examples, selected)]
            metadata = [{"name": c, "dtype": str(X[c].dtype),
                         "description": str(feature_descriptions.get(c, ""))} for c in columns]
            context = {
                "stage": "extract_rules", "task_description": task_description,
                "classes": [{"class_index": c, "label": str(label),
                             "description": str(class_descriptions.get(label, ""))}
                            for c, label in enumerate(encoder.classes_)],
                "features": metadata, "labeled_examples": examples,
                "rules_per_class": self.rules_per_class,
                "instructions": "Infer class-specific conditions using domain knowledge and the labeled "
                    "examples. Give a short domain justification, not a reasoning trace. Use numeric "
                    "thresholds/ranges or categorical membership, optionally combined by AND/OR. "
                    "Only use supplied predictors and fixed constants; never depend on batch statistics, "
                    "row identity, targets, or example memorization. Return exactly rules_per_class "
                    "rules per class with unique IDs. Return JSON only.",
                "response_format": {"rules": [{"id": "class0_rule0", "class_index": 0,
                    "condition": "age >= 65", "explanation": "Domain justification"}]},
            }
            rules = None
            for attempt in range(self.max_retries + 1):
                response = self.llm(json.dumps(context, default=str))
                record = {"member": trial, "stage": "extract_rules", "attempt": attempt,
                          "response": response}
                try:
                    rules = _rules(response, n_classes, self.rules_per_class)
                    record["success"] = True
                except (ValueError, TypeError, KeyError) as exc:
                    record.update(success=False, error=f"{type(exc).__name__}: {exc}")
                    context["feedback"] = record["error"]
                history.append(record)
                if record["success"]:
                    break
            if rules is None:
                self.history_ = history
                raise ValueError(f"rule extraction failed for member {trial}: {history[-1]['error']}")
            code_context = {
                "stage": "compile_rules", "features": metadata, "rules": rules,
                "instructions": "Translate these rules to row-wise pandas/NumPy Python. df is a "
                    "predictor DataFrame; out is an empty DataFrame with the same index; pd and np "
                    "are provided. Assign out['rule_id'] to 0/1 for every rule in the supplied order. "
                    "Missing values must yield 0 for a condition unless a rule explicitly tests missingness. "
                    "Handle missing and unseen categories. Use column subscripts, comparisons, "
                    "parenthesized &/|, .isin, .between, .fillna, .astype, .str methods, .dt fields, "
                    "pd.to_datetime, pd.to_numeric, np.where. No imports, functions, loops, lambda, "
                    "aggregates, private attributes, file/network access, or target access. Return JSON only.",
                "response_format": {"code": "out['class0_rule0'] = (df['age'] >= 65).fillna(False).astype(int)"},
            }
            Z, code = None, None
            for attempt in range(self.max_retries + 1):
                response = self.llm(json.dumps(code_context, default=str))
                record = {"member": trial, "stage": "compile_rules", "attempt": attempt,
                          "response": response}
                try:
                    candidate = _json_response(response).get("code")
                    result = run_rule_code(candidate, X.loc[:, list(columns)],
                                           [rule["id"] for rule in rules], self.timeout)
                    Z, code = result.to_numpy(), candidate
                    record["success"] = True
                except Exception as exc:
                    record.update(success=False, error=f"{type(exc).__name__}: {exc}")
                    code_context["feedback"] = {"error": record["error"], "previous_response": response}
                history.append(record)
                if record["success"]:
                    break
            if Z is None:
                self.history_ = history
                raise ValueError(f"rule compilation failed for member {trial}: {history[-1]['error']}")
            rule_classes = np.array([rule["class_index"] for rule in rules])
            weights, loss = _fit_weights(Z, labels, rule_classes, n_classes, self.l2, self.max_iter)
            members.append(RuleEnsembleMember(columns, rules, code, weights, rule_classes, loss))
        self.members_ = members
        self.history_ = history
        self.classes_ = encoder.classes_
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _transform_members(self, X):
        check_is_fitted(self, "members_")
        _frame(X)
        if set(X.columns) != set(self.feature_names_in_):
            raise ValueError("predictor columns must match training columns")
        return [run_rule_code(member.code, X.loc[:, list(member.columns)],
                              [rule["id"] for rule in member.rules], self.timeout)
                for member in self.members_]

    def transform(self, X):
        """Return only generated binary features, with ensemble-prefixed names."""
        return pd.concat([frame.add_prefix(f"member{i}__")
                          for i, frame in enumerate(self._transform_members(X))], axis=1)

    def predict_proba(self, X):
        """Average member softmax probabilities; never query the LLM."""
        frames = self._transform_members(X)
        outputs = []
        for member, frame in zip(self.members_, frames):
            Z = frame.to_numpy()
            logits = np.column_stack([
                Z[:, member.rule_classes == c] @ member.weights[member.rule_classes == c]
                for c in range(len(self.classes_))
            ])
            outputs.append(softmax(logits, axis=1))
        return np.mean(outputs, axis=0)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "members_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("input_features must match training feature names")
        return np.asarray([f"member{i}__{rule['id']}" for i, member in enumerate(self.members_)
                           for rule in member.rules], dtype=object)


def few_shot_feature_engineering(X_train, y_train, X_test=None, *, task_description,
                                 llm, feature_descriptions=None, class_descriptions=None, **kwargs):
    """Return (training binary features, optional test binary features, classifier)."""
    model = FeatLLMClassifier(llm, **kwargs).fit(
        X_train, y_train, task_description=task_description,
        feature_descriptions=feature_descriptions, class_descriptions=class_descriptions)
    return model.transform(X_train), None if X_test is None else model.transform(X_test), model


def make_openai_llm(model, *, client=None):
    """Optional SDK adapter; configure OPENAI_API_KEY outside source code."""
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
            model=model, input=prompt,
            instructions="Engineer class-specific rules for few-shot tabular classification. Return the requested JSON only.",
            text={"format": {"type": "json_object"}},
        )
        if not response.output_text:
            raise ValueError("provider returned no text; inspect completion/refusal status")
        return response.output_text

    return generate
