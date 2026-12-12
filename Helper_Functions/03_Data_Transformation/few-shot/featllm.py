"""Few-shot feature engineering following FeatLLM (Han et al., ICML 2024).

https://arxiv.org/abs/2404.09491 · authors' code: https://github.com/Sungwon-Han/FeatLLM

Per ensemble member:
1. Bag a block of features and a class-balanced set of labeled demonstrations.
2. Rule extraction: the LLM first relates every feature to the task using general
   knowledge (step 1), then infers ``rules_per_class`` conditions per class (step 2).
3. Data parsing: the LLM translates the rules into row-wise pandas code that emits
   one binary column per rule.
4. A bias-free linear head with nonnegative, class-local weights learns how much
   each rule supports its class.
Members whose generation fails are dropped; class probabilities of the remaining
members are averaged. Prediction makes no LLM calls.
"""
from __future__ import annotations

import json
import numbers
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.validation import check_is_fitted

if __package__:
    from .feature_code import run_rule_code, run_rule_programs
else:
    from feature_code import run_rule_code, run_rule_programs

# Paper defaults: >= 20 columns are split into disjoint blocks of 10 per query;
# at most 16 demonstrations, balanced across classes.
_AUTO_BAG_THRESHOLD, _AUTO_BAG_SIZE = 20, 10
_MAX_LISTED_CATEGORIES = 20


# ---------------------------------------------------------------------------
# Validation and parsing
# ---------------------------------------------------------------------------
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


def _rules(parsed, n_classes, n_rules):
    rules = parsed.get("rules")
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


def _analysis(parsed, columns):
    """Step-1 reasoning: {feature: relationship}. Optional, but kept when valid."""
    items = parsed.get("feature_analysis")
    if not isinstance(items, list):
        return {}
    return {str(i["feature"]): str(i["relationship"]) for i in items
            if isinstance(i, dict) and i.get("feature") in columns
            and isinstance(i.get("relationship"), str)}


# ---------------------------------------------------------------------------
# Bagging
# ---------------------------------------------------------------------------
def _feature_bags(columns, max_features, n_bags, rng):
    """Disjoint feature blocks, cycled so every column is shown to the LLM."""
    columns = np.asarray(columns, dtype=object)
    if max_features == "auto":
        max_features = _AUTO_BAG_SIZE if len(columns) >= _AUTO_BAG_THRESHOLD else None
    if max_features is None or max_features >= len(columns):
        return [tuple(columns.tolist())] * n_bags
    bags = []
    while len(bags) < n_bags:
        shuffled = rng.permutation(columns)
        n_blocks = -(-len(columns) // max_features)
        bags.extend(tuple(block.tolist()) for block in np.array_split(shuffled, n_blocks))
    return bags[:n_bags]


def _balanced_examples(labels, n_classes, limit, rng):
    """Draw up to ``limit`` rows spread evenly over classes, then shuffle them."""
    pools = [rng.permutation(np.flatnonzero(labels == c)).tolist() for c in range(n_classes)]
    selected = []
    while len(selected) < limit and any(pools):
        for pool in pools:  # round-robin keeps class counts within one of each other
            if pool and len(selected) < limit:
                selected.append(pool.pop())
    return rng.permutation(selected).tolist()


def _feature_metadata(X, columns, descriptions):
    metadata = []
    for name in columns:
        column = X[name]
        item = {"name": name, "description": str(descriptions.get(name, ""))}
        if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
            item["type"] = "numerical"
        else:
            item["type"] = "categorical"
            values = [str(v) for v in pd.unique(column.dropna())]
            if len(values) > _MAX_LISTED_CATEGORIES:
                values = [values[0], "...", values[-1]]
            item["categories"] = values
        metadata.append(item)
    return metadata


# ---------------------------------------------------------------------------
# Linear head
# ---------------------------------------------------------------------------
def _logits(Z, weights, mask):
    """mask[r, c] = 1 when rule r belongs to class c; logits = Z @ (w * mask)."""
    return Z @ (weights[:, None] * mask)


def _fit_weights(Z, y, rule_classes, n_classes, l2, max_iter):
    """Convex cross-entropy with class-local weights constrained to be >= 0."""
    mask = np.eye(n_classes)[rule_classes]
    rows = np.arange(len(y))

    def objective(weights):
        logits = _logits(Z, weights, mask)
        loss = np.mean(logsumexp(logits, axis=1) - logits[rows, y])
        residual = softmax(logits, axis=1)
        residual[rows, y] -= 1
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
    feature_analysis: dict = field(default_factory=dict)

    @property
    def rule_ids(self):
        return [rule["id"] for rule in self.rules]


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
_EXTRACT_INSTRUCTIONS = (
    "You are an expert. Given the task description, the list of features and the "
    "labeled examples, extract conditions for each class to solve the task. "
    "Step 1: using general knowledge and common sense (not the examples), analyze in "
    "one short sentence per feature the causal relationship or tendency between the "
    "feature and the task. Step 2: based on step 1 and the examples, infer exactly "
    "rules_per_class different conditions for EACH class. Write conditions in these "
    "forms, optionally combined with AND/OR: '[feature] is in [list of categories]', "
    "'[feature] (> | >= | < | <=) [number]', '[feature] is within range of [start, end]'. "
    "Use only the listed features and fixed constants; never depend on batch statistics, "
    "row identity, targets, or memorized examples. Give each rule a unique id and a short "
    "domain explanation. Return JSON only."
)
_COMPILE_INSTRUCTIONS = (
    "Translate every rule into row-wise pandas/NumPy Python. df holds the listed input "
    "features; out is an empty DataFrame with the same index; pd and np are provided. "
    "Assign out['<rule id>'] = 0/1 for every rule, in the supplied order. Match the code "
    "to each feature's type (numerical comparisons, categorical .isin membership). Missing "
    "values must yield 0 unless a rule explicitly tests missingness; unseen categories fail "
    "membership. Use column subscripts, comparisons, parenthesized &/|, .isin, .between, "
    ".fillna, .astype, .str methods, .dt fields, pd.to_datetime, pd.to_numeric, np.where. "
    "No imports, functions, loops, lambda, aggregates, private attributes, file/network "
    "access, or target access. Return JSON only."
)


def _extract_prompt(task_description, classes, metadata, examples, rules_per_class):
    return {
        "stage": "extract_rules", "task_description": task_description,
        "classes": classes, "features": metadata, "labeled_examples": examples,
        "rules_per_class": rules_per_class, "instructions": _EXTRACT_INSTRUCTIONS,
        "response_format": {
            "feature_analysis": [{"feature": "age", "relationship": "Risk rises with age."}],
            "rules": [{"id": "class0_rule0", "class_index": 0, "condition": "age >= 65",
                       "explanation": "Domain justification"}]},
    }


def _compile_prompt(metadata, rules):
    return {
        "stage": "compile_rules", "features": metadata, "rules": rules,
        "instructions": _COMPILE_INSTRUCTIONS,
        "response_format": {"code": "out['class0_rule0'] = (df['age'] >= 65).fillna(False).astype(int)"},
    }


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------
class FeatLLMClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage LLM feature engineering for few-shot tabular classification.

    Supply only the labeled few-shot training set to fit. ``llm(prompt) -> str``
    receives JSON prompts with a ``stage`` field and returns the requested JSON.
    With ``n_jobs > 1`` members are generated concurrently in threads, so ``llm``
    must be thread-safe. Generated binary features replace raw predictors.

    ``max_features``: "auto" (paper: blocks of 10 when there are >= 20 columns,
    otherwise all), None (all columns), or an int block size. Blocks are disjoint
    and cycled, so every column reaches the LLM once ``n_estimators`` is at least
    the number of blocks. ``max_examples`` caps class-balanced demonstrations
    (paper: 16).
    """
    def __init__(self, llm, *, n_estimators=10, rules_per_class=10, max_features="auto",
                 max_examples=16, max_retries=2, l2=0.001, max_iter=1000,
                 random_state=0, timeout=15.0, n_jobs=1):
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
        self.n_jobs = n_jobs

    def _check_params(self, task_description):
        if not callable(self.llm):
            raise TypeError("llm must be callable")
        if not isinstance(task_description, str) or not task_description.strip():
            raise ValueError("provide a nonempty task_description")
        for name in ("n_estimators", "rules_per_class", "max_iter", "n_jobs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_features != "auto" and self.max_features is not None and (
                type(self.max_features) is not int or self.max_features < 1):
            raise ValueError("max_features must be 'auto', None, or a positive integer")
        if self.max_examples is not None and (
                type(self.max_examples) is not int or self.max_examples < 1):
            raise ValueError("max_examples must be None or a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        for name in ("l2", "timeout"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not np.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.timeout == 0:
            raise ValueError("timeout must be positive")

    def _ask(self, prompt, parse, member, stage, history):
        """Query with error feedback until ``parse`` succeeds or retries run out."""
        for attempt in range(self.max_retries + 1):
            response = self.llm(json.dumps(prompt, default=str))  # API errors propagate.
            record = {"member": member, "stage": stage, "attempt": attempt, "response": response}
            try:
                value = parse(response)
                record["success"] = True
                history.append(record)
                return value
            except Exception as exc:
                record.update(success=False, error=f"{type(exc).__name__}: {exc}")
                prompt["feedback"] = {"error": record["error"], "previous_response": response}
                history.append(record)
        label = {"extract_rules": "rule extraction", "compile_rules": "rule compilation"}[stage]
        raise ValueError(f"{label} failed for member {member}: {record['error']}")

    def _build_member(self, member, X, labels, columns, selected, context):
        """Run both LLM stages and fit one head. Returns (member or None, history)."""
        n_classes, history = len(context["classes"]), []
        metadata = _feature_metadata(X, columns, context["feature_descriptions"])
        examples = json.loads(X.iloc[selected].loc[:, list(columns)].to_json(
            orient="records", date_format="iso"))
        # Separate label metadata from predictor names to avoid collisions.
        examples = [{"predictors": values, "class_index": int(labels[row])}
                    for values, row in zip(examples, selected)]
        try:
            parsed = {}
            def parse_rules(response):
                parsed.clear()
                parsed.update(_json_response(response))
                return _rules(parsed, n_classes, self.rules_per_class)
            rules = self._ask(_extract_prompt(context["task"], context["classes"], metadata,
                                              examples, self.rules_per_class),
                              parse_rules, member, "extract_rules", history)
            rule_ids = [rule["id"] for rule in rules]
            frame = X.loc[:, list(columns)]
            def parse_code(response):
                code = _json_response(response).get("code")
                return code, run_rule_code(code, frame, rule_ids, self.timeout).to_numpy()
            code, Z = self._ask(_compile_prompt(metadata, rules), parse_code,
                                member, "compile_rules", history)
            rule_classes = np.array([rule["class_index"] for rule in rules])
            weights, loss = _fit_weights(Z, labels, rule_classes, n_classes,
                                         self.l2, self.max_iter)
        except ValueError as exc:
            history.append({"member": member, "stage": "member", "success": False,
                            "error": str(exc)})
            return None, history
        return RuleEnsembleMember(columns, rules, code, weights, rule_classes, loss,
                                  _analysis(parsed, columns)), history

    def fit(self, X, y, *, task_description, feature_descriptions=None, class_descriptions=None):
        """Generate rules from labeled training examples and train ensemble heads.

        Labels and sampled rows ARE sent to the LLM. Hold out evaluation data
        before calling fit. API exceptions propagate. Invalid responses/code are
        repaired with error feedback up to ``max_retries`` times per stage; a
        member that still fails is dropped (with a warning), as in the paper.
        """
        _frame(X)
        self._check_params(task_description)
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

        # Draw every bag up front so results do not depend on n_jobs or thread timing.
        rng = np.random.default_rng(self.random_state)
        bags = _feature_bags(X.columns, self.max_features, self.n_estimators, rng)
        limit = min(self.max_examples or len(X), len(X))
        demos = [_balanced_examples(labels, n_classes, limit, rng) for _ in bags]
        context = {
            "task": task_description, "feature_descriptions": feature_descriptions,
            "classes": [{"class_index": c, "label": str(label),
                         "description": str(class_descriptions.get(label, ""))}
                        for c, label in enumerate(encoder.classes_)],
        }
        jobs = [(m, X, labels, bags[m], demos[m], context) for m in range(self.n_estimators)]
        if self.n_jobs == 1:
            outcomes = [self._build_member(*job) for job in jobs]
        else:
            with ThreadPoolExecutor(max_workers=self.n_jobs) as pool:
                outcomes = list(pool.map(lambda job: self._build_member(*job), jobs))

        history = [record for _, records in outcomes for record in records]
        members = [member for member, _ in outcomes if member is not None]
        self.history_ = history
        failures = [records[-1]["error"] for member, records in outcomes if member is None]
        if not members:
            raise ValueError(f"all {self.n_estimators} ensemble members failed; last error: "
                             f"{failures[-1]}")
        if failures:
            warnings.warn(f"dropped {len(failures)} of {self.n_estimators} ensemble members; "
                          f"see history_. First error: {failures[0]}", RuntimeWarning)
        self.members_ = members
        self.classes_ = encoder.classes_
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def _transform_members(self, X):
        check_is_fitted(self, "members_")
        _frame(X)
        if set(X.columns) != set(self.feature_names_in_):
            raise ValueError("predictor columns must match training columns")
        # One worker process evaluates every member's program.
        return run_rule_programs([(m.code, m.columns, m.rule_ids) for m in self.members_],
                                 X, self.timeout)

    def transform(self, X):
        """Return only generated binary features, with ensemble-prefixed names."""
        return pd.concat([frame.add_prefix(f"member{i}__")
                          for i, frame in enumerate(self._transform_members(X))], axis=1)

    def predict_proba(self, X):
        """Average member softmax probabilities; never query the LLM."""
        frames = self._transform_members(X)  # checks fitted state first
        eye = np.eye(len(self.classes_))
        outputs = [softmax(_logits(frame.to_numpy(), member.weights, eye[member.rule_classes]),
                           axis=1)
                   for member, frame in zip(self.members_, frames)]
        return np.mean(outputs, axis=0)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "members_")
        if input_features is not None and list(input_features) != list(self.feature_names_in_):
            raise ValueError("input_features must match training feature names")
        return np.asarray([f"member{i}__{rule_id}" for i, member in enumerate(self.members_)
                           for rule_id in member.rule_ids], dtype=object)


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
            instructions="You are an expert in few-shot tabular classification. Follow the "
                         "stage instructions and return the requested JSON only.",
            text={"format": {"type": "json_object"}},
        )
        if not response.output_text:
            raise ValueError("provider returned no text; inspect completion/refusal status")
        return response.output_text

    return generate
