# Few-shot feature engineering with FeatLLM

An independent implementation inspired by **Large Language Models Can Automatically
Engineer Features for Few-Shot Tabular Learning**, Han, Yoon, Arik, and Pfister,
ICML 2024 ([paper](https://arxiv.org/abs/2404.09491),
[authors' code](https://github.com/Sungwon-Han/FeatLLM)).

An LLM first reasons about how each feature relates to the task, without seeing
any examples, then uses a few labeled rows per class to propose class-specific,
single-feature rules. Rules compile to Python that produces binary features;
a translation LLM call handles phrasing the rule grammar cannot read.
Nonnegative, bias-free softmax heads learn the rules' importance. Feature and
example bags form an ensemble. **Prediction needs no LLM calls.**

```
features (name, type, description) · task · 8 labeled rows per class
   │
   ├─ step 1  LLM, no examples: common-sense feature → class tendencies
   │          (one call per distinct feature subset, shared by members)
   ├─ step 2  LLM + step 1 + shuffled examples: 10 rules per class, each ONE feature:
   │          "x is in [..]" · "x > / >= / < / <= v" · "x is within range of [a, b]"
   ├─ step 3  grammar → code (synonyms normalized) │ unreadable → LLM translation,
   │          checked to read only the rule's feature → 0/1 matrix z_k per class
   ├─ step 4  per class: bias-free linear weights ≥ 0 → softmax (trained on the shots)
   └─ step 5  repeat T times over feature/sample bags, average probabilities
   ▼
rules (text + code) · per-class binary features · weights · no LLM at inference
```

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
        llm=make_openai_llm(os.environ["FEATLLM_MODEL"], temperature=0.5),
        n_estimators=5, rules_per_class=10,
        max_features="auto", examples_per_class=8, random_state=42,
        n_jobs=5,  # generate members concurrently; the adapter must be thread-safe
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
        print(member.feature_analysis) # Step-1 feature/task reasoning.
        print(member.rules)            # Conditions, parsed specs, explanations.
        print(member.diagnostics)      # Constant/duplicate/contradictory rules.
        print(member.code)             # Generated Python.
        print(member.weights)          # Learned nonnegative weights.
    print(model.history_)              # Both stages and repair feedback.


if __name__ == "__main__":
    main()
```

Use only the available few-shot labeled rows in `fit`. `examples_per_class`
(default 8) limits prompt demonstrations per class, not the rows used to train
each head; `None` shows every row. Each member draws its own random rows per
class and shuffles their order. `sample_fraction` < 1 first subsamples each
class's rows per member (bagging over samples).

`max_features="auto"` follows the paper: with 20 or more predictors, columns are
shuffled into disjoint blocks of 10 and members cycle through the blocks, so every
column reaches the LLM once `n_estimators` is at least the number of blocks; with
fewer predictors, every member sees all columns. An integer sets the block size;
a float in (0, 1) draws an independent random fraction of the columns per member;
`None` always uses all columns. All bags are drawn up front from `random_state`,
so results do not depend on `n_jobs`; provider sampling can add randomness.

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

1. Take the member's feature subset and up to `examples_per_class` shuffled rows
   per class. Features are described as numerical, or categorical with their
   observed categories (the first and last when there are more than 20).
2. **Step 1 (`analyze_features`)**: a separate call with **no examples** asks the
   LLM, from general knowledge only, how each feature relates to each class. It
   runs once per distinct feature subset and is shared by members using that
   subset (with fewer than 20 columns, one call serves the whole ensemble).
   `separate_analysis=False` instead asks for the analysis inside the rule call,
   as the authors' single prompt does, where the examples are visible.
3. **Step 2 (`extract_rules`)**: with the step-1 analysis and the examples, the LLM
   writes `rules_per_class` rules per class. Each rule tests **one** feature:
   `x is in [categories]` for categorical features; `x > v`, `x >= v`, `x < v`,
   `x <= v`, or `x is within range of [a, b]` for numerical ones. Common
   synonyms are accepted ("greater than", "at least", "between 3 and 5",
   "is one of", "is Gov"). AND/OR, a second feature, unknown features, unknown
   categories, or comparisons on categorical features reject the response with
   the offending rule ids as feedback.
4. **Step 3 (compile)**: rules the grammar reads compile to code deterministically
   (`member.rules[i]["parsed"]` holds the spec). Only unreadable single-feature
   phrasing goes to the `compile_rules` LLM call (the paper's data-parsing step);
   its code must assign each rule once and read exactly that rule's feature.
   `compiler="llm"` sends every rule to the LLM, as in the paper. The code runs
   on copied predictors in a child process; values must be binary and the index
   preserved.
5. **Rule hygiene.** The paper feeds every rule to the head. `diagnostics` lists
   rules that are constant on the training rows, duplicates of a same-class rule,
   and contradictions (identical to a rule of another class). With
   `prune_rules=True` (default) constant rules and later duplicates are removed
   before fitting (a constant-1 rule would act as the class bias the model
   deliberately omits); contradictions are kept and left to the weights.
   `prune_rules=False` keeps everything, as in the paper.
6. Train `logit[class] = sum(binary_rule * nonnegative_weight)` using only that
   class's rules. Optimize multiclass softmax cross-entropy with L-BFGS-B bounds.
7. Repeat for every member (concurrently with `n_jobs > 1`). A member that still
   fails after its repairs is dropped with a `RuntimeWarning`, as the authors' code
   drops failed trials; fitting fails only if every member fails.
8. At inference, run all members' programs in one worker process and average
   their class probabilities. `transform` returns the active rules.

Prompts are JSON strings with a `stage` field. For `extract_rules`, a response
with `rules_per_class=1` and two classes could be:

```json
{"rules": [
  {"id": "retained_rule", "class_index": 0, "feature": "tenure_months", "condition": "tenure_months >= 24", "explanation": "Long tenure can indicate loyalty."},
  {"id": "churn_rule", "class_index": 1, "feature": "tenure_months", "condition": "tenure_months < 6", "explanation": "Early accounts may have higher attrition."}
]}
```

Class indices refer to the explicit label map in the prompt; `feature` is
optional but, if present, must match the tested feature. `compile_rules` is
needed only for rules the grammar cannot read:

```json
{"code": "out['retained_rule'] = (df['tenure_months'] >= 24).fillna(False).astype(int)\nout['churn_rule'] = (df['tenure_months'] < 6).fillna(False).astype(int)"}
```

The adapter must return text, not a provider response object. API failures
propagate. A member whose repairs are exhausted is dropped; `history_` records every
attempt and failure. If step 1 fails after its repairs, step 2 asks for the
analysis itself. Missing values should produce 0 unless explicitly tested; unseen
categories fail membership. Binary/schema validation cannot prove that generated
code faithfully represents each natural-language rule, so inspect both.

## Relationship to the paper and practical limits

The main design follows FeatLLM: two-step reasoning, then rules; class-specific,
single-feature binary rules; nonnegative, bias-free linear heads; feature and
example bagging; dropping failed trials; and unweighted probability averaging.
Differences: step 1 is a separate example-free call (the authors' single prompt
shows the examples); grammar-conforming rules compile without an LLM call; JSON
structures responses; one compile call covers all classes when it is needed (the
authors make one call per class); constant and duplicate rules are pruned by
default; the head is fitted by convex L-BFGS-B with an L2 penalty instead of Adam
with fold-wise early stopping and weight averaging; generated Python uses an
operation allowlist and process timeout. The authors use temperature 0.5 for rule
extraction and 0 for compilation: `make_openai_llm(..., temperature=0.5)` sets
one temperature, or write an adapter that reads the prompt's `stage` field. This does not reproduce the
paper's experimental splits, exact hyperparameters, or benchmark gains. It is
classification, including multiclass, rather than regression or model-family
hyperparameter search.

Labeled training examples and their labels, descriptions, generated rules/code,
and repair feedback are sent to the selected provider. Protect sensitive training
data before using a hosted service. No test rows are intentionally included in
prompts. Fitting makes one step-1 call per distinct feature subset, one rule call
per member, and a translation call only for members with unreadable rules (or
always with `compiler="llm"`), plus repairs; inference makes zero. Fitting starts one worker process per compile attempt;
each `predict`/`transform` call starts a single worker for the whole ensemble.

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
