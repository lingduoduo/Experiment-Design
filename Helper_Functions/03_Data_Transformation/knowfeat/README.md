# KnowFeat: knowledge-guided feature engineering via LLM agents

An independent implementation inspired by **KnowFeat: Knowledge-Guided Feature
Engineering via LLM Agents**, You et al. (2026)
([paper](https://arxiv.org/abs/2609.03529),
[authors' repository](https://github.com/youchengsong/large-llm-create-feature)).

An LLM agent explores development data, registers knowledge-backed feature code,
and receives sequential verification feedback. Candidates pass execution checks,
noise-calibrated statistical checks, and repeated model evaluation. Accepted
features retain executable code, frozen training statistics, and source-linked
provenance. Failed ideas become memory for later prompts. Native XGBoost TreeSHAP
contributions guide exploration across semantic dimensions.

## Installation and local example

From `03_Data_Transformation/`:

```sh
cd knowfeat
pip install -r requirements-knowfeat.txt
python example_offline.py
python -m unittest test_knowfeat -v
```

Requires Python 3.10+. The example uses a **scripted agent**, real XGBoost fits,
and a synthetic sign-agreement task. It demonstrates exploration, verification,
provenance, TreeSHAP, and prediction without additional LLM calls. Its knowledge
asset is explicitly synthetic. This is not a reproduction of the paper's AML
or public-dataset benchmarks.

Place application scripts in this directory, or add its absolute path to
`PYTHONPATH` for imports such as `from knowfeat import KnowFeatClassifier`.
From the parent transformation directory, the local `knowfeat` package exports
the same API. Scripts must have an `if __name__ == '__main__':` guard because
execution workers use multiprocessing spawn.

## Supply knowledge and a real LLM

Install the optional `openai` SDK for the provided adapter. Configure
`OPENAI_API_KEY` and `KNOWFEAT_MODEL` in the environment; choose a model supporting
JSON responses. Other providers can supply any `llm(prompt: str) -> str` callback.

```python
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from knowfeat import KnowFeatClassifier, KnowledgeAsset, make_openai_llm


def main():
    data = pd.read_csv("development_and_test.csv")
    X = data.drop(columns="target")
    y = data["target"]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )
    # Supply reviewed, task-specific content rather than asking the LLM to invent
    # sources. These variables should come from your own knowledge records.
    asset = KnowledgeAsset(
        id="EXPERT_01",
        kind="expert_opinion",
        content=reviewed_expert_statement,
        source=source_document_or_interview_reference,
        dimensions=("amount_frequency",),
        fields=("amount", "transaction_count"),
    )
    model = KnowFeatClassifier(
        llm=make_openai_llm(os.environ["KNOWFEAT_MODEL"]),
        knowledge=[asset],
        rounds=3,
        budget_per_dimension=2,
        positive_label=1,
    )
    model.fit(X_dev, y_dev, task_description="Describe the binary target and domain.")
    print(model.baseline_metrics_, model.best_metrics_)  # Selection scores only.
    print(model.get_feature_names_out())
    print(model.predict_proba(X_test))  # Columns follow model.classes_.
    augmented_test = model.transform(X_test)
    model.export_provenance("feature_provenance.json")


if __name__ == "__main__":
    main()
```

The two knowledge variables above are placeholders for actual reviewed content.
This library does not search for regulations, retrieve court judgments, or verify
whether a supplied document establishes a claimed domain relationship. It checks
that cited IDs were injected and preserves source snapshots/hashes for inspection.
Provenance is **traceability**, not proof of correctness or compliance.

## Knowledge types and semantic dimensions

`KnowledgeAsset` requires `id`, `kind`, `content`, and `source` strings. Optional
`fields` and `dimensions` restrict relevance and are checked against the training
schema/configuration. Asset IDs must be unique. The five supported types are:

| Kind | Intended content |
| --- | --- |
| `schema_metadata` | Column definitions and basic training statistics |
| `risk_indicator` | Reviewed domain indicators and directionality |
| `detection_rule` | Operational conditions and implementation hints |
| `expert_opinion` | Documented heuristics or domain insights |
| `court_evidence` | Referenced evidence extracted from actual case documents |

Schema assets named `schema:<column>` are generated automatically. Set
`knowledge_types=("schema_metadata",)` for schema-only operation, or select other
types for an ablation. All types are eligible by default. An empty dimension list
on an asset makes it available to every search dimension. Source content remains
user-supplied; the library fabricates no regulatory or legal assets.

The default search dimensions mirror the paper's AML organization:
`amount_frequency`, `time_geography`, `behavior_sequence`, and
`entity_association`. Supply your own `dimensions` for other domains. With
`budget_per_dimension=3`, each initially receives three candidate slots per round.

## Agent tools and response format

The callback receives a JSON prompt with task/schema knowledge, current selection
metrics, the active dimension, previous tool results, recent failures, and
cross-dimension feature examples. Return one JSON tool call at a time:

```json
{"tool": "explore_data", "arguments": {"columns": ["amount", "transaction_count"]}}
```

Exploration returns descriptive statistics, missing rates, and up to `sample_rows`
training examples (default zero). It is a bounded summary tool rather than an
arbitrary Python exploration environment. Then register one feature:

```json
{
  "tool": "register_feature",
  "arguments": {
    "name": "amount_per_transaction",
    "code": "def generate_feature(df):\n    return df['amount'] / df['transaction_count'].replace(0, np.nan)\n",
    "knowledge_ids": ["EXPERT_01"],
    "explanation": "Average amount relative to transaction volume.",
    "design_rationale": "Explain briefly how the supplied expert statement supports this design.",
    "computation_steps": ["Because EXPERT_01 indicates average transaction size matters, we read amount and transaction_count", "Replace zero denominators with missing", "Divide row-wise"],
    "input_columns": ["amount", "transaction_count"]
  }
}
```

This is an illustrative response contract, not a factual risk claim. IDs must
exist in the current prompt.

**Provenance is enforced, not just recorded.** Following the paper's reasoning
format ("Step NN: Because [knowledge ID] indicates [insight], we compute
[transformation]"), every cited ID must appear in `design_rationale` or a
computation step. A cited asset that concerns specific `fields` (including every
`schema:<column>` asset) must share at least one field with `input_columns`. For
example, citing `schema:b` for code that reads only `a` is rejected. Violations
come back to the agent as L1 repair errors, like code errors. The agent supplies a concise rationale and explicit
computation steps, rather than a private reasoning trace. Registration immediately
triggers verification; batch submissions and delayed unverified feature pools are
not accepted. `{"tool": "finish"}` stops the current dimension for that round.
`max_agent_steps` and `max_repairs` bound tool calls and execution repair attempts.

## Three-stage verification

**L1: execution.** Code must define one unannotated `generate_feature(df)` function
returning a numeric pandas Series with unchanged row count/order/index. The agent
sees only declared raw `input_columns`; it cannot access labels. Imports, private
attributes, arbitrary calls, file/network methods, and nested functions are
rejected. A spawned process runs each candidate independently on internal train/
validation partitions and the full development frame. Up to two repairs are
allowed by default.

`pd`, `np`, and training-fitted helpers are available:

```python
fe.frequency(df["category"], key="frequency")
fe.group_stat(df["category"], df["amount"], key="group_mean", statistic="mean")
```

Each key must be unique within a function and consistent across batches. Group
statistics support `mean`, `median`, `min`, `max`, `std`, and `nunique`. Fold
validation reuses fold-training mappings; final deployment reuses development
mappings. Unseen frequency categories yield zero; unseen groups yield NaN.

**L2: statistics.** Calibrate IV and KS thresholds using `n_noise=100` random
features at `noise_quantile=0.95`. IV uses up to ten quantile bins, explicit
low-cardinality bins, a missing-value bin, and smoothing. Keeping binary indicators
in separate bins prevents rare events from disappearing into a single quantile
bin. KS measures class-conditional distribution separation.

Both IV and KS must exceed their calibrated thresholds. Missing rate must be at
most `max_missing_rate=0.3`; constant features fail. Maximum absolute Pearson
correlation with accepted generated features must be below `max_correlation=0.7`.
The paper's prose specifies 30% missingness; this implementation uses that value
rather than the diagram's different threshold. L2 uses development labels only.

A candidate whose full development output is a near-exact copy (|corr| ≥ 0.999)
of a pooled candidate fails L2 as `duplicate_of_pool`. Different code with the
same values would otherwise pay for a full L3 refit. Calibrated thresholds never
fall below `min_iv=0.02` and `min_ks=0.05`, the thresholds shown on the paper's
feature cards, so a large-sample noise quantile near zero cannot admit negligible
signals. `thresholds_` records both the applied thresholds and the raw noise
quantiles (`noise_iv`, `noise_ks`).

**L3: effectiveness.** The default evaluator is XGBoost with 200 trees, depth 6,
and learning rate 0.1. Fixed stratified internal 80/20 splits use seeds
`(42, 123, 456, 789, 2024)`. Candidate and current feature sets use the same rows
and model seeds. Accept only a strictly positive mean AUC improvement beyond
`min_improvement` that also wins on at least `min_seed_win_rate=0.5` of the seeds
(3 of 5). This is stricter than the paper's mean-only rule, so a single lucky split
cannot carry a candidate: one seed at +0.49 and four at −0.01 raise the mean but
are rejected. Seeds are evaluated `n_jobs` at a time in threads. Evaluation stops
as soon as the majority can no longer be reached, because most candidates fail and
L3 is the dominant cost (41% of runtime in the paper). Reports record `seed_wins`,
`required_seed_wins`, and `early_stopped`. Set `min_seed_win_rate=0` for the
paper's mean-only rule.

For a recall-oriented task, set `scoring="recall"`; mean recall must improve and
mean precision must meet `min_precision=0.9` at `decision_threshold=0.5`.
`positive_label` identifies the event of interest; its probability is always in
column 1 of `predict_proba`. If omitted, the last sorted training class is positive.
This explicit control matters when string label ordering differs from event meaning.

Candidates passing L2 but failing L3 enter a pool. Greedy forward selection
revisits them after accepted context changes and rechecks redundancy. This can
capture improvements conditional on already accepted features, but cannot guarantee
recovery of arbitrary pairs that are useless individually.

**L3 post-hoc selection.** A feature accepted early can become redundant once
later features arrive. After the last round (`post_selection=True`), accepted
features are revisited from least to most important (TreeSHAP). Each is kept only
if the set with it beats the set without it under the same rule as acceptance:
mean improvement above `min_improvement` and wins on the required share of seeds.
For `scoring="recall"`, a feature is also kept when removing it would break the
precision floor. Removed features stay in `provenance_` with
`removed_by="post_selection"`. This is the paper's final selection step (on
SimECNY it reduced 52 candidates to 4). It reuses the selection splits, so
`best_metrics_` remains a selection score.

## Feature funnel and feature cards

`funnel_` counts candidates at each stage, overall and per dimension under
`by_dimension`:

| stage | meaning |
| --- | --- |
| `proposed` | `register_feature` calls, including ones that fail registration or execution |
| `L1_passed` | registered, grounded, and executed on every frame |
| `L2_passed` | passed the statistical checks at registration |
| `L3_passed` | accepted at registration or by forward selection |
| `selected` | kept after post-hoc selection, i.e. the final features |

Every card in `provenance_` gets a `summary`. It holds the final `status`
(`accepted`, `removed_post_selection`, `rejected_L2`, `rejected_L3`), the cited
knowledge IDs, L2 values next to their thresholds (IV, KS, maximum correlation,
missing rate), and the deciding L3 result: ΔAUC, ΔRecall, precision and seed
wins. For a final feature, the deciding result comes from post-hoc selection,
meaning its contribution to the final set. Each summary also has one line of
`text` in the paper's style, for example:

```text
sign_product: grounded in EXPERT_SIGN. L2: IV=10.502 (threshold >0.229), KS=1.000 (threshold >0.152),
max correlation 0.00 (<0.7), missing 0% (<=30%). L3 (registration): ΔAUC=+55.00 pp,
ΔRecall=+32.50 pp, precision 100.0%, seed wins 2/2. Decision: accepted.
```

The full card still holds the code and its hash, inputs, explanation,
reasoning-chain steps, knowledge snapshots with content hashes, and every L1, L2
and L3 report.

## Search memory, attribution, and replay

After each round, XGBoost's native `pred_contribs=True` supplies TreeSHAP values;
no separate SHAP package is required. Mean absolute contributions are aggregated
for accepted features in each dimension. Inverse-contribution weights redistribute
the next round's fixed total budget, preserving `min_budget=1` per dimension.
Largest-remainder rounding keeps the total exact. Top features propagate across
dimensions as examples.

Knowledge snapshots and content hashes are computed once per fit. When a dimension
has more than `max_knowledge=40` eligible assets (the paper's corpus has 309 court
documents), each agent slot receives the 40 most relevant: assets tagged for that
dimension first, then those cited least so far, then the original order. As
features cite assets, later slots rotate through the rest of the knowledge base
instead of resending all of it at every step. The prompt reports
`knowledge_omitted`. Set `max_knowledge=None` to inject everything, as the paper
does. Recent failures remain in prompts; repeated identical
programs are not re-evaluated.

You can supply another sklearn-compatible binary classifier via `estimator`.
Such models must provide `predict_proba`. Their tree importance or coefficient
magnitudes are explicitly labeled as a **custom-model fallback**, not SHAP. Models
without either use uniform budgeting. The final classifier is fitted on all
supplied development data. Predictions use the first configured model seed,
whereas selection reports means across all configured seeds.

`transform` replays all accepted programs in one worker using saved training
statistics, preserving original predictors and appending numeric features.
`predict` and `predict_proba` perform no LLM calls. Individual reusable artifacts
are in `features_`. Provenance cards include source snapshots/content hashes,
code/hash, declared raw inputs, explanations/computation steps, calibration
configuration, evaluation protocol, and L1/L2/L3 results. `provenance_` also retains
L2-passed/rejected registrations; L1/registration failures are in `history_`.
`failure_memory_`, `thresholds_`, and `budget_history_` expose search diagnostics.

A transformation helper is available:

```python
from knowfeat import knowfeat_transform
Z_dev, Z_test, model = knowfeat_transform(
    X_dev, y_dev, X_test, llm=your_agent_callback,
    task_description="Describe the binary prediction task", knowledge=assets,
)
```

## Limits and validation protocol

This is an independent implementation of the paper's main design, not the authors'
benchmark code. Differences include JSON tool calls, automatic verification on
registration, bounded summary exploration, explicit training-fitted statistical
helpers, native TreeSHAP, and binary classification only. No domain-specific
knowledge corpus, AML graph topology pipeline, temporal sequence engine, or
published benchmark result is bundled. More complex relational features require
appropriate raw/precomputed predictors or extension of the runner.

The caller must freeze an independent test set **before** `fit`. All generation,
L2 calibration, and L3 selection use only the development data passed to `fit`.
Repeated search can overfit the internal selection partitions; their scores are
not final test estimates. Random stratified splits are not a substitute for
appropriate temporal/entity-separated evaluation when rows are dependent.

Dataset schema/knowledge, requested development summaries/samples, code, scores,
and errors are sent to your selected LLM provider. Test rows are processed locally
after fitting. Source-ID validation does not establish that an asset supports a
particular feature or that the code faithfully implements the explanation.

The operation allowlist, subprocess separation, and total worker timeout are
**not an OS security sandbox or memory limit**. Run untrusted generated programs
inside an isolated container/account with appropriate resource limits. `timeout`
covers startup and all executions within that worker; model fits are outside the
deadline. Large feature pools, repeated seeded models, and categorical encoding
can consume substantial time/memory. Start with small budgets, one round, and a
fast evaluator. A strong baseline may leave no improving features, which is a
valid outcome.

From the parent transformation folder, run all method checks with:

```sh
python -m unittest discover -v
```

Offline tests use scripted agents, so no LLM is called. They cover:
- exploration, repair, and provenance replay;
- the enforced reasoning-chain and field-grounding checks;
- L2 rejections, noise calibration with floors, and pool-duplicate skipping;
- the L3 seed-majority rule with early rejection (a mean-only gain from one lucky seed is rejected);
- forward selection, recall with a precision floor, and inverse-SHAP budgets;
- knowledge-cap rotation by citation count, and identical results for any `n_jobs`;
- sandbox restrictions, timeouts, and native XGBoost TreeSHAP.
