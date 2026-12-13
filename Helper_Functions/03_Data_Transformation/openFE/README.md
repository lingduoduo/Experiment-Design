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
    max_candidates=500,
    pruning_rounds=3,
    n_folds=5,                 # cross-fitted baseline margins (1 = in-sample)
    early_stopping_rounds=5,   # None disables early stopping
    random_state=42,
    n_jobs=4,                  # candidate-scoring threads; results do not depend on it
)
Z_train = engineer.fit_transform(X_train, y_train)
Z_test = engineer.transform(X_test)
print(engineer.feature_definitions_)  # Name, readable formula, and tree depth.
print(engineer.feature_importances_)  # Joint correction-model split gains.
print(engineer.history_)              # Budgets, scores, pruning, and errors.
print(engineer.baseline_loss_, engineer.best_loss_)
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
mappings. Repeated feature selection can overfit this holdout; use an independent
test set for final assessment. Time/group-aware tasks should supply an appropriate
external validation partition.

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

1. Enumerate typed first-order feature trees from the original columns. Later
   orders can combine original features with previously selected trees.
2. Reservoir-sample at most `max_candidates` trees per order. This bounds the
   candidate list, rather than selecting an enumeration prefix.
3. Cross-fit the baseline LightGBM model over `n_folds` folds of the training
   rows, as the paper does for its initial scores. Each training row gets the
   margin of the fold model that never saw it; validation rows get the average of
   the same fold models, so both come from models of equal strength. Each fold
   model early-stops on its own held-out fold (training rows only). Margins are
   cached; the baseline is not refitted per candidate.
4. Fit a small candidate-only correction model with `Dataset.init_score` set to
   the frozen baseline margins, early-stopped on validation loss as in the
   reference implementation. Add the correction's raw predictions to baseline
   margins explicitly, then measure validation loss reduction. This is actual
   incremental FeatureBoost, not retraining an augmented base model per candidate.
   Candidates are scored in `n_jobs` threads with single-threaded LightGBM.
5. Over `pruning_rounds`, increase nested training/validation budgets geometrically
   to the full split, remove constant/equal-valued candidates, and keep the top
   half by incremental loss reduction. The last round requires positive improvement.
6. Fit a joint correction using current and surviving features. Rank candidates
   by their LightGBM split-gain contributions, considering interactions.
7. Confirm greedily in that order, trying at most `2 * features_per_order`
   candidates: refit the cross-fitted baseline with each one and keep it only if
   validation loss improves. Stop after `features_per_order` acceptances or the
   `n_features` cap. Accepting candidates one at a time keeps a strong feature
   even when lower-ranked noise in the same batch would hurt a joint refit.
8. Refit the selected feature DAG's unsupervised mappings on all supplied training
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

Noncommutative operations enumerate both operand orders. Commutative operations
avoid symmetric duplicates. Numeric transformations of categorical codes are not
implicitly generated; explicitly cast integer-coded categories to pandas category
or string dtype before fitting. Datetime columns are treated as categorical;
extract meaningful calendar components before search if needed.

Division by zero, invalid logs/roots, and infinities become NaN; native LightGBM
handles missing values. Categorical combinations use unambiguous typed keys.
Frequencies are normalized training frequencies, with zero for unseen/missing
values (numeric features are keyed by exact value). Group aggregates use training mappings, with NaN for unseen groups.
`group_rank` uses the training group's empirical CDF, so a test row's value does
not change when its prediction batch changes. Learned mappings for nested trees
are available in `engineer.evaluator_.state_`.

## Scope and practical limits

This implementation follows the paper's key search mechanisms but does not
reproduce its benchmark code or reported expert-level performance. Differences
include bounded reservoir candidate sampling, a focused operator set, inductive
training-only statistics rather than transductive train/test aggregation,
configurable pruning budgets, gain attribution, and a validation-based safeguard
that can retain an earlier representation. The default search is first order;
set `max_order` above 1 to search selected higher-order combinations.

Candidate values are computed lazily on each pruning budget, rather than storing
the entire candidate matrix. Cost is dominated by candidate scoring (parallel) and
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
increasing pruning budgets, frozen statistics, higher-order trees, safe arithmetic,
the new operators, cross-fitted margins, early stopping, raw-margin offsets,
multiclass FeatureBoost, identical results for any `n_jobs`, classification/
regression prediction, input checks, and fallback.
LightGBM-dependent tests are skipped if that dependency is absent; operator tests
remain available.
