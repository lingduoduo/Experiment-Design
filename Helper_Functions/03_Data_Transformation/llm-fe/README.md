# LLM-FE: evolutionary feature engineering

Inspired by **LLM-FE: Automated Feature Engineering for Tabular Data with LLMs as
Evolutionary Optimizers**, Abhyankar, Shojaee, and Reddy
([paper](https://arxiv.org/abs/2503.14434),
[authors' code](https://github.com/nikhilsab/LLMFE)).

This method searches over complete Python feature-transformation programs. The
LLM mutates and recombines scored examples drawn from multiple island populations.
A downstream model evaluates candidates on fixed validation splits. The best
program is retained, fitted on training data, and replayed on future predictors.

Unlike the single accepted path in `zero-shot/` or the rule ensembles in
`few-shot/`, this folder keeps a population of past programs to guide further
search. It supports classification and regression.

For regulated domains (anti-money laundering, credit, insurance), three extensions
address gaps in the original method, reusing the design of `../knowfeat/`:

1. **Structured domain knowledge.** A knowledge base of regulatory/risk
   indicators, detection rules, expert opinions, court evidence and domain facts
   is injected into every prompt, so generation does not rely only on the
   model's built-in (possibly stale) knowledge.
2. **Layered verification.** L1 execution (allowlist, errors, timeout, schema),
   L2 statistical quality (missingness, constants, redundancy, signal above
   shuffled-feature noise) and L3 model effect (validation fitness, then
   ablation of the final program's features) keep redundant, useless or
   harmful columns out of training.
3. **Auditable provenance.** Every generated column must declare its inputs,
   cited knowledge IDs and a rationale. The fitted model exports an audit record
   linking each kept feature to hashed snapshots of its knowledge sources, its
   verification reports, the program lineage and every rejection.

## Install and try without API calls

From `03_Data_Transformation/`:

```sh
cd llm-fe
pip install -r requirements-llm-fe.txt
python example_offline.py
python -m unittest test_llm_fe -v
```

Requires Python 3.10+. The example uses scripted LLM responses, demonstrating
population updates, mutation/crossover prompts, candidate caching, and prediction.
It is not a live-LLM evaluation. Keep application scripts inside `llm-fe/` or add
its absolute path to `PYTHONPATH`; the hyphen cannot appear in a regular dotted
Python import. Scripts must use a main guard for spawned workers.

## Real LLM example

Install `openai` separately for the optional adapter and set `OPENAI_API_KEY` and
`LLM_FE_MODEL` in your environment. Choose a model that supports JSON output and
the temperature parameter. Any other provider can implement `llm(prompt) -> str`.

```python
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from llm_fe import LLMFEClassifier, make_openai_llm


def main():
    data = pd.read_csv("customers.csv")
    X = data.drop(columns="churn")
    y = data["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    knowledge = [
        {"id": "rule:short-tenure", "kind": "detection_rule",
         "source": "Retention playbook v3, section 4",
         "content": "Customers in their first 6 months with high charges churn most.",
         "fields": ("tenure_months", "monthly_charge")},
        {"id": "opinion:pricing", "kind": "expert_opinion", "source": "Pricing team, 2026-03",
         "content": "Charge relative to the plan's typical price signals dissatisfaction.",
         "fields": ("monthly_charge", "plan")},
    ]
    model = LLMFEClassifier(
        llm=make_openai_llm(os.environ["LLM_FE_MODEL"]),
        knowledge=knowledge,
        iterations=20, batch_size=3, n_islands=3,
        parents_per_prompt=3, population_size=50,
        random_state=42,
    )
    model.fit(
        X_train, y_train,
        task_description="Predict customer churn; 1 means churn and 0 means retained.",
        feature_descriptions={
            "tenure_months": "Months since account opening.",
            "monthly_charge": "Monthly subscription price in dollars.",
        },
    )
    print(model.result_.code)
    print(model.result_.explanation)
    print(model.baseline_score_, model.best_score_)
    print(model.history_)              # Scores, errors, rejections, admission/cache flags.
    print(model.generation_scores_)    # Batch best and global best per generation.
    print(model.provenance_["features"])
    model.export_provenance("feature_audit.json")
    print(model.predict(X_test))
    print(model.predict_proba(X_test))  # Columns follow model.classes_.
    features = model.transform(X_test)
    # The result is independently reusable and makes no LLM calls.
    same_features = model.result_.transform(X_test)


if __name__ == "__main__":
    main()
```

For regression, use `LLMFERegressor` with a numeric target. Its default scorer is
`neg_root_mean_squared_error`, so larger (less negative) values are better.
Classification defaults to accuracy. Both accept sklearn `estimator` and `scoring`
parameters. As in the paper, the default downstream model is XGBoost
(`estimator=None` or `"xgboost"`); `"mlp"` (standardized sklearn MLP), `"tabpfn"`
(requires `pip install tabpfn`) or any sklearn estimator can be used instead.
Preprocessing is training-fitted numeric imputation and categorical
imputation/one-hot encoding. Classification labels are encoded internally and
predictions are returned in the original labels. This is feature-program optimization,
not an automatic search over model families or hyperparameters.

A helper also returns transformed frames:

```python
from llm_fe import llm_fe_transform

Z_train, Z_test, fitted_model = llm_fe_transform(
    X_train, y_train, X_test,
    task="classification", task_description="Describe the task and label meanings.",
    llm=your_llm_adapter, iterations=5,
)
```

## Evolution and evaluation

- Each island starts with the scored identity program (original predictors).
- One island is chosen randomly per generation. With the default
  `parent_selection="boltzmann"` programs are clustered by exact
  validation score; clusters are sampled using stable Boltzmann probabilities.
  Temperature follows `temperature * (1 - (population_count % temperature_period) /
  temperature_period)`. Programs within each selected cluster are chosen uniformly,
  without replacement. `parent_selection="top_k"` instead takes the island's
  `parents_per_prompt` best programs. Parents are presented in increasing score
  order, together with their feature declarations and rejected columns.
- The LLM returns `batch_size` complete programs. A single parent prompts mutation;
  multiple parents prompt crossover and mutation. Programs always operate on the
  original predictors, not a progressively transformed frame.
- Every candidate uses the same validation split(s), model, preprocessing, and
  scorer. For repeated evaluation, set `n_splits` above its default of 1. Entire
  programs are transformed independently per split, in one worker per candidate.
  `n_jobs` evaluates a batch's novel candidates concurrently (same results as
  serial evaluation).
- Programs exceeding the island's best score at generation start by more than
  `min_improvement` are admitted. Distinct equally scoring candidates in one
  improving batch are preserved in one score cluster. Memory is bounded by
  `population_size`, retaining higher-scoring programs.
- Formatting/comment/docstring duplicates (with identical feature declarations)
  reuse cached scores or cached errors. Programs that fail L1, or whose
  generated columns all fail verification, are discarded; errors and rejection
  reasons appear in subsequent prompts. Malformed batch responses
  consume a generation. Provider/API errors propagate rather than retry forever.
- The globally best qualifying program is replayed on all training rows, and the
  final estimator is fitted there. The identity remains available if search finds
  no improvement. Predicting new rows does not call the LLM.
- `generation_scores_` records, per generation, the island, the number of valid
  and discarded candidates, the batch's best score and the global best so far.

Internally generated splits use `validation_size=0.25`; classification is
stratified. Alternatively, call `fit(..., X_valid=..., y_valid=...)` to supply one
holdout. This set is used for selection, never for final training. Prompt samples
come from the first sub-training partition (or the explicitly supplied training
set), excluding validation rows/labels. Use `sample_rows=0` to send metadata only.
Repeated selection can overfit validation scores; keep an independent final test.

## Knowledge, verification and provenance

### Knowledge base

Pass `knowledge=` as a list of `KnowledgeAsset` objects or dictionaries:

| field | meaning |
| --- | --- |
| `id` | unique citation key |
| `kind` | `risk_indicator`, `detection_rule`, `expert_opinion`, `court_evidence` or `domain_fact` |
| `content` | the statement the feature relies on |
| `source` | where it comes from (regulation, rulebook section, case number, interview) |
| `fields` | optional columns the asset is about; must exist in the training data |
| `dimensions` | optional free-form tags |

The same asset types are used in `../knowfeat/`, so one knowledge base can drive
both methods. A `schema:<column>` asset is generated for every column; features
with no domain support can cite those. Up to `max_knowledge` domain assets (40 by
default, in the order given) go into each prompt. Knowledge text is sent to the
LLM provider.

### Verification layers

| layer | checks | on failure |
| --- | --- | --- |
| L1 execution | AST allowlist, errors, `timeout`, row/index preservation, fixed schema across splits | program discarded |
| provenance | each new **or rewritten** column is declared; `input_columns` exist and are named in the code; `knowledge_ids` exist and, unless `require_provenance=False`, at least one is cited; field-specific assets share a field with the inputs; a rationale is given | column dropped |
| L2 statistics | on the first split's training rows (at most `statistical_rows`): missing rate ≤ `max_missing` (0.5), not constant, \|correlation\| < `max_correlation` (0.98) with unchanged inputs and earlier kept features, mutual information with the target above the `signal_quantile` (0.95) quantile of `n_permutations` shuffled copies and above `min_signal` | column dropped |
| L3 model effect | validation score of the kept columns is the program's fitness; after search, each generated feature of the best program is removed in turn and stays out if the score does not fall by more than `ablation_tolerance` | column dropped (`ablation=True`) |

If every generated column of a program fails, the program is discarded. A
program may still drop input columns (feature selection). Set
`signal_quantile=None` to skip the signal test, for example when features only
help jointly; ablation then still removes those that do not improve the model.
The ablation reuses the validation split(s), so `best_score_` is an optimistic
selection score.

### Audit record

`model.provenance_` (and `export_provenance(path)`, JSON) contains the task, the
scorer and estimator, baseline/search/final scores, the best program's code,
explanation and lineage of ancestor programs, and for every kept generated
feature: inputs, cited IDs, rationale, a snapshot of each cited asset with a
SHA-256 of its content, L2 statistics and the ablation result. It also lists
unchanged inputs, every rejected column with its layer and reasons,
per-generation scores and the verification settings. `result_.program_columns`
is what the program computes; `result_.output_columns` is the verified subset
returned by `transform`.

## Response format and feature programs

The LLM callback receives a JSON prompt containing metadata, `sample_rows` (10)
serialized training rows (`If tenure_months is 3, monthly_charge is 80.5, Then
churn is 1.`), the knowledge assets, evaluation and verification details, parent
code/scores/declarations, and recent feedback. Return JSON with exactly the
requested `response_batch_size` complete programs:

```json
{"programs": [{
  "code": "def modify_features(df):\n    out = df.copy()\n    out['early_high_charge'] = (df['tenure_months'] < 6) * df['monthly_charge']\n    out['region_frequency'] = fe.frequency(df['region'], key='region_frequency')\n    return out\n",
  "explanation": "Early, expensive accounts and regional prevalence may distinguish retention patterns.",
  "features": [
    {"name": "early_high_charge", "input_columns": ["tenure_months", "monthly_charge"],
     "knowledge_ids": ["rule:short-tenure"], "rationale": "The rule flags high charges in the first 6 months."},
    {"name": "region_frequency", "input_columns": ["region"],
     "knowledge_ids": ["schema:region"], "rationale": "Regional prevalence; no domain rule applies."}
  ]
}]}
```

This example is for `batch_size=1`. Define exactly one unannotated function named
`modify_features` with one argument. `np`, `pd`, and `fe` are preloaded. Return a
DataFrame preserving row count/order/index and a fixed column schema. Programs may
add nonlinear interactions, fixed bins, string/date transformations, and remove or
replace columns. Missing/infinite numeric results receive downstream imputation;
infinities generated by the program are converted to NaN. Raw input infinities
should be cleaned before fitting.

For statistical operators, **fit on training rows and reuse the saved mapping**:

```python
out["frequency"] = fe.frequency(df["region"], key="region_frequency")
out["regional_mean"] = fe.group_stat(
    df["region"], df["monthly_charge"], key="region_charge", statistic="mean"
)
```

`frequency` returns normalized training frequencies; unseen/missing categories
produce zero. `group_stat` supports `mean`, `median`, `min`, `max`, `std`, and
`nunique`; unseen groups produce NaN. Each call needs a distinct key, used
consistently across every batch. Training mappings are fitted independently in
validation folds, then refitted on the full training set for deployment. They are
stored in `result_.statistics`. Direct batch aggregates and data-dependent bins
are excluded from the supported method calls; use fixed domain thresholds or the
fitted helpers to avoid inconsistent validation/test behavior. Static checks
cannot prove that arbitrary generated logic is independent of batch composition.

## Scope, execution limits, and verification

This is an independent implementation of the paper's main search mechanism, not
the authors' benchmark code. Differences include JSON response contracts, bounded
memory, cache reuse, retaining all qualifying candidates relative to the batch's
initial island score, optional repeated splits, training-fitted statistic helpers,
the knowledge/verification/provenance extensions above, and n_jobs-threaded
rather than distributed islands. The prompt does not alternate between
the paper's two instruction templates. Exact experimental settings and reported
gains are not reproduced.

Programs pass an AST operation allowlist and execute in a spawned process with a
configurable **total worker** timeout (default 30 seconds, including startup and
all transformed splits). Estimator fitting is outside that deadline. No memory
limit or full OS sandbox is provided; use container/account isolation and resource
limits for untrusted generated code. The paper's 2 GB evaluation cap is not
implemented. Schema/value checks cannot establish domain validity or prevent all
forms of leakage. Exclude targets and target-derived columns from predictors.

Descriptions, sampled training rows and labels, generated programs, scores, and
errors go to your selected LLM provider. Test data stays local during prediction.
Normally search makes `iterations` LLM calls, each requesting `batch_size`
programs; SDK-level network retries may add requests. Budget model fitting and API
cost accordingly. Supply a fast downstream estimator for initial experiments.

Offline tests cover island clustering/selection (Boltzmann and top-k),
mutation/crossover, caching, parallel batches, validation improvements, identity
fallback, classification/regression, string labels, estimator choices, frozen
statistics, error feedback, schema restrictions, timeouts, knowledge validation,
every provenance and L2 rejection reason, ablation, the audit export, and the
mocked adapter.
From the parent transformation folder:

```sh
python -m unittest discover -v
```
