# Few-shot feature engineering with FeatLLM

An independent implementation inspired by **Large Language Models Can Automatically
Engineer Features for Few-Shot Tabular Learning**, Han, Yoon, Arik, and Pfister,
ICML 2024 ([paper](https://arxiv.org/abs/2404.09491),
[authors' code](https://github.com/Sungwon-Han/FeatLLM)).

An LLM uses a small labeled table to propose class-specific rules. A second LLM
call translates the rules into Python that produces binary features. Nonnegative,
bias-free softmax heads learn the rules' importance. Multiple feature/example bags
form an ensemble. **Prediction needs no LLM calls.**

## Install and try offline

From `03_Data_Transformation/`:

```sh
cd few-shot
pip install -r requirements-featllm.txt
python example_offline.py
python -m unittest test_featllm -v
```

Python 3.10+ is required. The example uses scripted responses to demonstrate the
workflow without API charges; it is not a real LLM evaluation. Keep application
scripts in `few-shot/`, or add its absolute path to `PYTHONPATH`. Its hyphen cannot
appear in a regular dotted Python import. Spawned workers require a guarded
script entry point as shown below.

## Real LLM usage

Install `openai` separately for the optional adapter. Set `OPENAI_API_KEY` and
`FEATLLM_MODEL` in your environment; select an available model with JSON output.
Other providers can supply any `llm(prompt: str) -> str` callback.

```python
import os
import pandas as pd
from featllm import FeatLLMClassifier, make_openai_llm


def main():
    # Only the available small labeled training set; no test rows.
    train = pd.read_csv("few_shot_customers.csv")
    X_train = train.drop(columns="churn")
    y_train = train["churn"]
    X_test = pd.read_csv("test_customers_predictors.csv")
    model = FeatLLMClassifier(
        llm=make_openai_llm(os.environ["FEATLLM_MODEL"]),
        n_estimators=5, rules_per_class=10,
        max_features=30, max_examples=32, random_state=42,
    )
    model.fit(
        X_train, y_train,
        task_description="Will a customer churn? 1 means churn; 0 means retained.",
        feature_descriptions={
            "tenure_months": "Months since account opening.",
            "monthly_charge": "Monthly subscription price in dollars.",
        },
        class_descriptions={0: "retained", 1: "churned"},
    )
    print(model.predict(X_test))
    print(model.predict_proba(X_test))  # Columns follow model.classes_.
    print(model.transform(X_test))      # Binary features replace raw predictors.
    for member in model.members_:
        print(member.rules)            # Conditions and domain explanations.
        print(member.code)             # Generated Python.
        print(member.weights)          # Learned nonnegative weights.
    print(model.history_)              # Both stages and repair feedback.


if __name__ == "__main__":
    main()
```

Use only the available few-shot labeled rows in `fit`. `max_examples` limits
prompt demonstrations, not the rows used to train each head. Each prompt includes
at least one example per class. `max_examples=None` uses all training examples;
`max_features=None` uses all predictors. Columns and examples are sampled without
replacement per member, and demonstration order is shuffled. `random_state`
controls this bagging; provider sampling can introduce additional randomness.

For transformation-focused use:

```python
from featllm import few_shot_feature_engineering

Z_train, Z_test, classifier = few_shot_feature_engineering(
    X_train, y_train, X_test,
    task_description="Describe the prediction task and label meanings.",
    llm=your_llm_adapter, n_estimators=5,
)
```

## Algorithm and response contracts

1. Sample predictor columns and a class-covering set of labeled demonstrations.
2. Ask the LLM for `rules_per_class` conditions per class, with domain explanations.
3. Ask the LLM to translate those rules into row-wise pandas/NumPy Python. `df`
   contains predictors; `out` is an empty DataFrame with the same index.
4. Run code on copied predictors in a child process. Validate binary values,
   row indices, and output schema. Failed rule/code responses are repaired using
   error feedback, with `max_retries=2` additional attempts per stage.
5. Train `logit[class] = sum(binary_rule * nonnegative_weight)` using only that
   class's rules. Optimize multiclass softmax cross-entropy with L-BFGS-B bounds.
6. Repeat and average class probabilities across members at inference.

Prompts are JSON strings with a `stage` field. For `extract_rules`, a response
with `rules_per_class=1` and two classes could be:

```json
{"rules": [
  {"id": "retained_rule", "class_index": 0, "condition": "tenure_months >= 24", "explanation": "Long tenure can indicate loyalty."},
  {"id": "churn_rule", "class_index": 1, "condition": "tenure_months < 6", "explanation": "Early accounts may have higher attrition."}
]}
```

Class indices refer to the explicit label map in the prompt. For `compile_rules`:

```json
{"code": "out['retained_rule'] = (df['tenure_months'] >= 24).fillna(False).astype(int)\nout['churn_rule'] = (df['tenure_months'] < 6).fillna(False).astype(int)"}
```

The adapter must return text, not a provider response object. API failures
propagate. Exhausted rule/code repairs raise an error; `history_` remains available.
Conditions support numeric comparisons/ranges, categorical membership, and Boolean
combinations. Missing values should produce 0 unless explicitly tested; unseen
categories fail membership. Binary/schema validation cannot prove that generated
code faithfully represents each natural-language rule, so inspect both.

## Relationship to the paper and practical limits

The main design follows FeatLLM: two-stage generation, class-specific binary
rules, nonnegative linear heads, feature/example bagging, and probability averaging.
Differences: JSON structures responses; SciPy bounded optimization with a
configurable L2 penalty replaces the original training setup; generated Python
uses an operation allowlist and process timeout. This does not reproduce the
paper's experimental splits, exact hyperparameters, or benchmark gains. It is
classification, including multiclass, rather than regression or model-family
hyperparameter search.

Labeled training examples and their labels, descriptions, generated rules/code,
and repair feedback are sent to the selected provider. Protect sensitive training
data before using a hosted service. No test rows are intentionally included in
prompts. Normally fitting makes `2 * n_estimators` LLM calls plus any repairs;
inference makes zero. Worker startup adds local overhead per ensemble member.

Generated-code checks reject imports, arbitrary calls, reflection, I/O, functions,
loops, and batch aggregates. This is **not an OS security sandbox** or a memory
limit; use an isolated container/account for untrusted code. Conditions should
use fixed constants and row-wise values to remain consistent across batches.

Keep an independent test set to assess actual few-shot generalization. Exclude
targets and target-derived predictors from X. Predictor columns must have unique
string names and match at training/prediction time; row indices are preserved.
Rules that all evaluate to zero yield uniform probabilities because there is no
bias. The default L2 penalty stabilizes optimization on perfectly separated rules.

From the parent `03_Data_Transformation/`, run all method tests with:

```sh
python -m unittest discover -v
```
