# OpenFE: automated feature generation

An independent implementation inspired by **OpenFE: Automated Feature Generation
with Expert-level Performance**, Zhang et al., ICML 2023
([paper](https://arxiv.org/abs/2211.12507),
[authors' implementation](https://github.com/IIIS-Li-Group/OpenFE)).

OpenFE expands a typed pool of feature transformations, then reduces it using
incremental predictive value. This folder implements the main mechanisms:
**FeatureBoost**, successive featurewise pruning, and joint feature-importance
attribution. It uses LightGBM locally and needs no LLM, network call, or API key.
The paper's title is not a claim that this implementation matches expert results.

The pipeline at a glance (each order of `max_order` runs one expand/reduce round):

```
(X, y), task ──► cross-fitted baseline margins ŷ  (training rows only)
   │
   ├─ 1. Expand    typed operators over current features T → candidate pool A(T)
   ├─ 2. Screen    retrain-free Newton step on ŷ: estimated Δloss per candidate
   │               (whole pool, one bincount each) → top `screen_candidates`
   ├─ 3a. Halve    LightGBM FeatureBoost (init_score = ŷ) on growing data blocks,
   │               keep the top half each round; rounds adapt to pool and data
   ├─ 3b. Attribute joint FeatureBoost over T + survivors, rank by split gain
   ├─ 4. Confirm   greedy refits; accept only a significant paired loss drop on
   │               confirmation rows the search never saw
   └─ repeat with T ← T + accepted, until no Δ > 0, the order cap, or n_features
   ▼
readable formulas · transform() for any model · OpenFEClassifier/Regressor (LightGBM)
```

## Install and run

From `03_Data_Transformation/`:

```sh
cd openFE
pip install -r requirements-openfe.txt
python example_offline.py
python -m unittest test_openfe -v
```

Requires Python 3.10+. The example discovers a product interaction in a synthetic
sign-agreement task. It holds out a separate test set and reports selection losses
and test accuracy. This is a functional demonstration, not a benchmark replication.

The code is separate from the authors' `openfe` PyPI package. Use
`from openfe_transform import ...` in scripts inside this method directory, or add
its absolute path to `PYTHONPATH` when running elsewhere. Do not install the
upstream package merely to run these files; `lightgbm` and the listed dependencies
are sufficient.

## Generate and reuse features

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from openfe_transform import OpenFETransformer

X = pd.read_csv("predictors.csv")
y = pd.read_csv("target.csv")["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

engineer = OpenFETransformer(
    task="classification",
    n_features=10,
    max_order=2,
    features_per_order=5,
    max_candidates=10000,      # pool sampled from the typed enumeration per order
    screen_candidates=200,     # Newton-screen survivors; None disables screening
    pruning_rounds=None,       # None adapts to pool size and data; or a fixed int
    confirmation_size=0.5,     # validation share reserved for acceptance; 0 shares
    confirmation_z=1.0,        # paired z needed to accept a feature
    min_group_size=5,          # smaller groups/categories share a long-tail bucket
    group_smoothing=10.0,      # empirical-Bayes shrinkage of group statistics
    text_features=None,        # infer free-text columns; () disables this
    n_folds=5,                 # cross-fitted baseline margins (1 = in-sample)
    early_stopping_rounds=5,   # None disables early stopping
    random_state=42,
    n_jobs=4,                  # candidate-scoring threads; results do not depend on it
    candidate_batch_size=32,   # bounded shared feature calculations
    ordinal_features=None,     # infer numeric ordinal columns; () disables this
)
Z_train = engineer.fit_transform(X_train, y_train)
Z_test = engineer.transform(X_test)
print(engineer.feature_definitions_)  # Name, readable formula, and tree depth.
print(engineer.feature_importances_)  # Joint correction-model split gains.
print(engineer.history_)              # Budgets, scores, pruning, and errors.
print(engineer.baseline_loss_, engineer.best_loss_)  # On confirmation rows.
print(engineer.validation_split_, engineer.text_features_)
```

Predictor inputs must be nonempty DataFrames with unique string column names.
Target Series indices must match the predictors, and targets/target-derived
predictors must be excluded from X. Row indices, original values, and original
column dtypes are preserved. Training-fitted statistical mappings are frozen for
new rows. Columns can arrive in a different order; missing or extra columns raise
an error.

`keep_original=True` returns original plus selected generated columns.
`keep_original=False` returns generated columns only; if search finds no
improvement, this is an empty-column DataFrame. All mappings are fitted on the
training set passed to `fit`, never on test predictors or test targets.

Use `task="regression"` for finite numeric targets. Classification supports binary
and multiclass labels. The selection objective is binary/multiclass log loss or
regression MSE; lower values are better. A supplied holdout is supported:

```python
engineer.fit(X_train, y_train, X_valid=X_valid, y_valid=y_valid)
```

Otherwise, a fixed internal holdout uses `validation_size=0.25`, with stratification
for classification. An explicit holdout is not used when refitting final feature
mappings. Time/group-aware tasks should supply an appropriate external validation
partition.

### Selection bias

Every stage of the search is driven by labels, so a validation set that takes
part in thousands of decisions stops being an unbiased judge. Two safeguards:

- The validation rows are split (`confirmation_size=0.5`, stratified) into
  **selection** rows and **confirmation** rows. Screening, halving, and joint
  attribution read only selection rows. Greedy acceptance, `best_loss_`, and
  `baseline_loss_` read only confirmation rows.
- Acceptance is a paired test: per-row confirmation losses with and without the
  feature must improve by more than `min_improvement` with a z statistic of at
  least `confirmation_z`. A feature that wins only by noise on a few hundred
  rows is rejected; each trial's improvement and z are recorded in `history_`.

The confirmation rows are still reused across the greedy trials, so `best_loss_`
remains slightly optimistic. Keep an untouched test set for final assessment.
`confirmation_size=0` with `confirmation_z=0` restores the earlier behavior.

A convenience function returns both frames and the fitted transformer:

```python
from openfe_transform import openfe_transform

Z_train, Z_test, engineer = openfe_transform(
    X_train, y_train, X_test, task="classification", n_features=10,
)
```

## Fit a downstream predictor

```python
from openfe_transform import OpenFEClassifier, OpenFERegressor, OpenFETransformer

classifier = OpenFEClassifier(
    feature_engineer=OpenFETransformer(n_features=10, max_order=2),
    n_estimators=100, random_state=42,
).fit(X_train, y_train)
predictions = classifier.predict(X_test)
probabilities = classifier.predict_proba(X_test)  # Follows classifier.classes_.
features = classifier.transform(X_test)

# For a regression dataset:
regressor = OpenFERegressor(
    feature_engineer=OpenFETransformer(task="regression", n_features=10),
)
```

Wrappers clone the supplied transformer and set its task to match the predictor.
They fit a fresh LightGBM model on the selected training representation; they do
not add FeatureBoost's correction trees at prediction time. `keep_original=False`
is respected; prediction fitting raises a clear error if it leaves no columns.
You can instead train any suitable downstream model on `Z_train` yourself.

## Search and reduction

1. Enumerate typed first-order feature trees from the original columns, with
   numeric ordinal columns available in both numeric and categorical roles as
   described in Appendix D.2 of the paper. Later orders can combine original
   features with previously selected trees.
2. Reservoir-sample at most `max_candidates` trees per order. This bounds the
   candidate list, rather than selecting an enumeration prefix. The default of
   10,000 covers every first-order tree of a ~40-column numeric table.
3. Cross-fit the baseline LightGBM model over `n_folds` folds of the training
   rows. Each training row gets the margin of a model that did not train on that
   row; validation rows get the average of
   the same fold models, so both come from models of equal strength. Each fold
   model early-stops on its own held-out fold (training rows only). Margins are
   cached; the baseline is not refitted per candidate.
4. **Newton screen (retrain-free FeatureBoost).** When the pool exceeds
   `screen_candidates`, compute the loss gradients g and Hessians h at the cached
   baseline margins once. For each candidate, bin its training values (32
   training quantiles; categories with fewer than `min_group_size` rows share a
   long-tail bin, which also receives unseen values; missing values get a bin),
   fit one regularized Newton leaf per bin, w = −ΣG / (ΣH + 1), on training rows,
   and measure the exact loss reduction of adding w on selection rows. No model
   is trained; each candidate costs one `bincount` (per class for multiclass,
   with diagonal Hessians). Duplicates and constants are dropped, and the top
   `screen_candidates` continue. On a 30-column table (3,720 candidates) the
   planted interaction ranked first.
5. Fit a small candidate-only correction model with `Dataset.init_score` set to
   the frozen baseline margins, early-stopped on validation loss as in the
   reference implementation. Add the correction's raw predictions to baseline
   margins explicitly, then measure validation loss reduction. This is actual
   incremental FeatureBoost, not retraining an augmented base model per candidate.
   Candidates are scored in `n_jobs` threads with single-threaded LightGBM.
   A deterministic producer calculates shared operands in bounded batches and
   removes duplicate/constant outputs **before fitting correction models**. A bad
   feature is isolated without dropping valid trees from the same batch.
6. Over the halving rounds, increase nested training/selection budgets
   geometrically to the full split, remove constant/equal-valued candidates, and
   keep the top half by incremental loss reduction. The last round requires
   positive improvement. With `pruning_rounds=None` the number of rounds is
   ⌊log2(pool / (2·features_per_order))⌋, capped so the first block still has
   at least 100 training and 100 selection rows (early stopping on a few dozen
   rows is noise that discards real features). An integer fixes the rounds.
7. Fit a joint correction using current and surviving features. Rank candidates
   by their LightGBM split-gain contributions, considering interactions.
8. Confirm greedily in that order, trying at most `2 * features_per_order`
   candidates: refit the cross-fitted baseline with each one and keep it only if
   the paired confirmation-loss improvement passes the test above. Stop after `features_per_order` acceptances or the
   `n_features` cap. Accepting candidates one at a time keeps a strong feature
   even when lower-ranked noise in the same batch would hurt a joint refit.
9. Refit the selected feature DAG's unsupervised mappings on all supplied training
   rows. If no candidate improves, return the original representation.

Why these choices: without early stopping, FeatureBoost on the small early pruning
budgets overfits, and a real interaction can score below zero and be pruned by
chance. In-sample baseline margins leave too little residual for candidates to
explain. Out-of-fold training margins paired with a full-data validation model
make the correction relearn the baseline and over-correct. The offline tests
include a planted-interaction regression check for this behavior.

`baseline_rounds`, `feature_boost_rounds` (upper bounds when early stopping is on),
`baseline_params`, and `boosting_params` control model budgets and regularization. For example, small `num_leaves` and
`max_depth` values make a simple baseline for experimentation. Objective, class
count, iteration count, initial-score behavior, and thread count are controlled
through the public task/round/thread parameters. `n_jobs` must be a positive
integer. Native LightGBM categorical encoding is fitted on training data only;
unseen levels are treated as missing.

## Operators and learned state

Pass an `operators` tuple to narrow the search. Supported names are:

| Inputs | Operators |
| --- | --- |
| Numeric unary | `abs`, `log`, `sqrt`, `square`, `sigmoid`, `round`, `residual` (x − ⌊x⌋) |
| Numeric pairs | `add`, `subtract`, `multiply`, `divide`, `minimum`, `maximum` |
| Any single feature | `frequency` (normalized training frequency of the value) |
| Categorical pairs | `combine`, `combine_frequency`, `group_nunique` |
| Category + numeric | `group_mean`, `group_median`, `group_min`, `group_max`, `group_std`, `group_rank` |
| Free text | `text_length` (characters), `word_count` (whitespace tokens) |

Noncommutative operations enumerate both operand orders. Commutative operations
avoid symmetric duplicates. By default, `ordinal_features=None` infers numeric
columns with fewer than 100 distinct sub-training values and offers them in both
roles, following the paper's ordinal-feature treatment. These categorical views
are search metadata; they do not duplicate original baseline/output columns.
`ordinal_features=("age_band",)` explicitly chooses numeric ordinal columns;
`ordinal_features=()` disables inference and preserves the earlier numeric-only
search behavior. Inspect inferred names in `ordinal_features_`.

Categorical/string columns remain categorical. Cast arbitrary numeric identifiers
to category/string when their numeric ordering has no meaning. Datetime columns
are treated as categorical; extract meaningful calendar components before search.
Only the training partition determines automatic ordinal inference, and its
presence changes the candidate pool under a fixed `max_candidates` cap.

Division by zero, invalid logs/roots, and infinities become NaN; native LightGBM
handles missing values. Categorical combinations use unambiguous typed keys.
Frequencies are normalized training frequencies, with zero for unseen/missing
values (numeric features are keyed by exact value).

**Long-tail groups.** Group aggregates use training mappings. Groups with fewer
than `min_group_size` training rows are pooled into one tail bucket, and each
remaining group statistic is shrunk toward the global statistic with weight
n / (n + `group_smoothing`) (empirical Bayes), so a user with two transactions no
longer gets an extreme mean. Unseen groups receive the pooled tail statistic (or
the global one when no group is rare); `group_rank` ranks them against the tail
distribution. Missing keys stay NaN. Statistics undefined for a group, such as
the standard deviation of one row, fall back to the prior. `min_group_size=1`
with `group_smoothing=0` gives raw group statistics and NaN for unseen groups.

**Free text.** With `text_features=None`, non-numeric columns whose training
strings average at least 20 characters and are mostly distinct are treated as
text (`text_features_`). Text columns are never grouped, combined, or
frequency-encoded (each value is nearly unique), are excluded from the LightGBM
baseline matrix, and are offered `text_length`/`word_count` instead. They are
still returned unchanged by `transform` with `keep_original=True`. This is shallow
text handling; use embeddings or a text model for semantic content.
`group_rank` uses the training group's empirical CDF, so a test row's value does
not change when its prediction batch changes. Learned mappings for nested trees
are available in `engineer.evaluator_.state_`.

## Scope and practical limits

Remaining limitations: selection is label-driven end to end (see *Selection
bias*); operators assume values that can be computed and grouped, so text gets
only length statistics; and the Newton screen scores each candidate alone, so a
feature that helps only together with another can rank low before the joint stage.

This implementation follows the paper's key search mechanisms but does not
reproduce its benchmark code or reported expert-level performance. Differences
include bounded reservoir candidate sampling, a focused operator set, inductive
training-only statistics rather than transductive train/test aggregation,
configurable pruning budgets, gain attribution, and a validation-based safeguard
that can retain an earlier representation. The default search is first order;
set `max_order` above 1 to search selected higher-order combinations.

Candidate values are computed lazily on each pruning budget, rather than storing
the entire candidate matrix. `candidate_batch_size=32` controls shared calculation
size, and bounded thread predispatch limits outstanding work. Smaller batches use
less preparation memory; larger batches reuse more operands. Duplicate
representatives and score ordering are deterministic across batch/thread counts.
Transforming new rows evaluates only selected trees and their dependencies, while
returning original columns directly. Identity fallback performs no category
serialization.

Cost is dominated by candidate scoring (parallel) and
cross-fitted baseline refits: `n_folds` models for the initial baseline and for
each greedy confirmation trial. The retained joint stage can still consume substantial
memory. Reservoir sampling bounds storage but still traverses the typed enumeration;
a very wide table can take time to enumerate. Reduce the operator set, candidate
cap, tree rounds, and expansion depth for initial runs. Mappings may grow with
categorical cardinality. No claimed gains replace evaluation on your own dataset.

Run all method checks from the parent transformation directory:

```sh
python -m unittest discover -v
```

Tests cover useful interaction selection (including a noisy planted interaction),
Newton screening (signal vs noise, multiclass/regression gradients, a planted
interaction ranked first in a wide pool), adaptive halving rounds, disjoint
selection/confirmation rows, long-tail pooling and shrinkage, text detection and
text-derived features,
increasing pruning budgets, frozen statistics, higher-order trees, safe arithmetic,
the new operators, cross-fitted margins, early stopping, raw-margin offsets,
multiclass FeatureBoost, identical results for any `n_jobs`, classification/
regression prediction, input checks, and fallback.
LightGBM-dependent tests are skipped if that dependency is absent; operator tests
remain available.

## Quality benchmark

`benchmark_quality.py` fits `OpenFEClassifier(OpenFETransformer(n_features=5),
n_estimators=200)` on 2,000 rows and reports AUC on 2,000 held-out rows, averaged
over three seeds. Baseline is the previous version of this folder (commit
`ba02c15`). Results are in `benchmark_quality_results.json`.

| Fixture | Test AUC: baseline → now | Features kept (mean) | Shared validation, no z-test |
| --- | ---: | ---: | ---: |
| Interaction, 8 columns | 0.753 → 0.762 | 3.7 → 1.3 | 0.760, 4.3 kept |
| Interaction, 30 columns (3,720 candidates) | 0.695 → 0.705 | 1.7 → 1.3 | 0.704, 2.7 kept |
| Long-tail user IDs (Zipf) | 0.767 → 0.768 | 3.3 → 1.7 | 0.774, 2.7 kept |
| Free-text column | 0.556 → 0.884 | 0.3 → 1.7 | 0.884, 1.7 kept |

The 30-column baseline sampled 500 of 3,720 candidates and missed the planted
`multiply('w3', 'w17')` in one of three seeds; the screened full pool found it
in all three. Now the planted interaction is usually the only feature kept, while
the shared-validation variant also keeps 2–4 noise features. AUC barely moves
because LightGBM tolerates extra noise columns; the leaner sets are the selection-
bias improvement. Text is the large gain. Search time on the 30-column fixture
rose from about 3 s to 5 s for a 7× larger pool. These are synthetic fixtures,
not the paper's benchmarks.

```sh
python benchmark_quality.py
python benchmark_quality.py --source-dir /path/to/baseline
python benchmark_quality.py --kwargs '{"confirmation_size": 0, "confirmation_z": 0}'
```

## Execution benchmark (earlier change)

`benchmark_openfe.py` times two seeded synthetic fixtures (1,500 rows, three
repetitions) and counts FeatureBoost calls. The measured medians for this change:

| Fixture | Before | After | FeatureBoost calls | Selection / validation loss |
| --- | ---: | ---: | --- | --- |
| Duplicate-heavy numeric | 0.268 s | 0.111 s | 81 → 18 | Identical |
| Mixed numeric/categorical | 0.622 s | 0.545 s | 204 → 204 | Identical |

This is about 2.4× and 1.14× faster on these local fixtures. It is not the paper's
benchmark, and timings vary with hardware, dependencies, and data. The JSON
artifact records measurements and the baseline commit. These fixtures contain
continuous numeric inputs, so the comparison measures execution changes without
changing the candidate pool through ordinal inference.

```sh
python benchmark_openfe.py --repeat 3
# Compare with a baseline source snapshot containing the three implementation modules:
python benchmark_openfe.py --source-dir /path/to/baseline --repeat 3
```
