# autofeat: nonlinear feature engineering for interpretable linear models

Inspired by **The autofeat Python Library for Automated Feature Engineering and
Selection**, Horn, Pack, and Rieger
([paper](https://arxiv.org/abs/1901.07329),
[authors' library](https://github.com/cod3licious/autofeat)).

This independent implementation generates a bounded pool of nonlinear expressions,
selects robust features with repeated sparse fits and artificial-noise thresholds,
and fits an interpretable linear predictor. It includes regression, binary and
multiclass classification, standalone feature selection, and optional physical-unit
constraints. It runs locally without an LLM or API key.

```
(X, y) ─► impute · one-hot · optional group aggregates (group_by)
   │
   ├─ 1. Expand    unary steps (log, √, 1/x, x², x³, |x|, exp, …) alternate with
   │               pair steps (+ − × ÷); budget = min(max_generated_features,
   │               max_gb memory cap), shared fairly across steps
   ├─ 2. Clean     drop constants, invalid-heavy columns, and affine duplicates
   ├─ 3. Select    on selection rows only: L1 fit → noise filter → chunks →
   │               repeated subsamples → vote → correlation filter → final noise filter
   ├─ 4. Depth     held-out rows choose how many expansion steps the model may use
   │               (one-standard-error rule); deeper features must pay for themselves
   └─ 5. Model     sparse LassoCV / L1 logistic on all training rows
   ▼
selected features · coef_ · sympy model_formula_ · transform() for other models
```

## Install and run

From `03_Data_Transformation/`:

```sh
cd autofeat
pip install -r requirements-autofeat.txt
# Optional physical units and Buckingham pi groups:
pip install pint
python example_offline.py
python -m unittest test_autofeat -v
```

Requires Python 3.10+. The local example discovers a squared measurement term and
compares its test-set R² with a raw-feature ridge model on synthetic data. This
is a functional example, not reproduction of the paper's experiments.

This folder is separate from the upstream `autofeat` distribution. Inside the
method directory use `from autofeat_transform import ...` and
`from selection import FeatureSelector`; do not install the upstream library to
run these files. From the parent transformation directory, this local package also
exports `AutoFeatRegressor`, `AutoFeatClassifier`, and `FeatureSelector`.

## Regression and feature replay

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from autofeat_transform import AutoFeatRegressor

X = pd.read_csv("measurements.csv")
y = pd.read_csv("response.csv")["response"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = AutoFeatRegressor(
    feateng_steps=2,
    transformations=("log", "sqrt", "reciprocal", "square", "cube", "abs", "exp"),
    selection_runs=5,
    max_generated_features=2000,
    max_gb=1.0,                  # memory cap on generated columns (reference max_gb)
    max_candidates_per_step=5000,
    max_samples=2000,
    solver="cd",                 # coordinate-descent lasso; "lars" = reference LassoLarsCV
    validation_fraction=0.2,     # rows held out of selection to choose the depth; 0 disables
    group_by=None,               # e.g. ["store_id"]: shrunk group means of numeric inputs
    correlation_threshold=0.9,   # paper's code: final and original-feature filter
    parent_correlation=0.95,     # paper's code: generated vs its parents
    noise_features="auto",       # p shuffled + max(3, p/2) Gaussian per noise fit
    n_jobs=4,                    # parallel selection runs; results do not depend on it
    random_state=42,
)
Z_train = model.fit_transform(X_train, y_train)
Z_test = model.transform(X_test)
predictions = model.predict(X_test)
print(model.new_features_)
print(model.feature_definitions_)
print(pd.Series(model.coef_, index=model.get_feature_names_out()))
print(model.intercept_)
print(model.model_formula_)      # e.g. "3.0*x0*x1 + 0.12*log(x4) + 0.51"
print(model.selected_depth_, model.step_scores_)  # train vs holdout loss per depth
```

`transform` returns the imputed numeric inputs, one-hot-encoded categorical inputs,
and selected generated features. It computes only the selected expression DAGs,
not the entire search pool. Medians, category vocabulary, expressions, and scaling
are learned from training rows and frozen for future batches. Unknown categories
produce all-zero indicators. Invalid generated values are replaced with the
training-sample median stored for that expression.

Inputs can be DataFrames with unique string names or two-dimensional NumPy arrays
(named `x0`, `x1`, etc.). Predictor column sets must match training; order can differ.
DataFrame indices are preserved, and target Series indices must match X. Exclude
targets and target-derived columns from predictors.

`feature_formulas_` maps names to readable symbolic expressions.
`feature_definitions_` adds physical dimensions and generation steps.
`generation_history_` records enumeration/sample/admission counts per step and a
final `filter` record with how many generated features stayed selectable;
`selector_.history_` records noise thresholds, selected subsets, and solver
warnings. `selected_features_` is the sparse selector's result; `new_features_`
is its generated subset. The prediction model uses the selected base/generated
columns listed in `model_features_`. Augmented outputs also retain other encoded
base columns for downstream use; their exposed coefficients are zero. If no
feature beats noise, the predictor falls back to all encoded base inputs.

## Classification and a transformation helper

```python
from autofeat_transform import AutoFeatClassifier, autofeat_transform

classifier = AutoFeatClassifier(feateng_steps=2, selection_runs=5).fit(X_train, y_train)
labels = classifier.predict(X_test)
probabilities = classifier.predict_proba(X_test)  # Columns follow classes_.

Z_train, Z_test, fitted = autofeat_transform(
    X_train, y_train, X_test, task="classification", feateng_steps=2,
)
```

Use `task="regression"` with the helper for numeric responses. The final regression
model is a cross-validated lasso (`LassoCV`, or the paper's `LassoLarsCV` with
`solver="lars"`), so unused columns get exactly zero coefficients and the fitted
formula stays short (an all-constant design falls back to an intercept-only
ridge). Classification uses cross-validated **L1** logistic regression, as in the
paper (`liblinear` for binary, multinomial `saga` for multiclass). Selection uses
the same lasso or L1 logistic CV with balanced class weights. Both models
standardize training features for fitting, then expose `coef_` and `intercept_`
converted back to the **transformed feature** scales. For regression,
`predict(X)` equals `transform(X) @ coef_ + intercept_` up to floating-point error.
These coefficients describe associations in the fitted model, not causal effects.

`model_formula_` is the whole fitted model as one SymPy-simplified expression
with 4 significant digits, written in the original column names (category
indicators and group aggregates use their descriptions). Multiclass models give a
dict of per-class logit formulas.

## How generation and selection work

1. Fit numeric median imputation and categorical one-hot encoding on training data.
2. Generate optional dimensionless Buckingham pi groups when units are provided.
3. Alternate unary transformation steps (1, 3, ...) and pairwise combination steps
   (2, 4, ...). The default transformations above are supplemented by optional
   `exp2`, `sin`, and `cos`. Pair operations are `add`, `subtract`, `multiply`, and
   optional `divide`. Reciprocals followed by products also generate ratios.
4. Canonicalize expressions with SymPy to remove symbolic identities/duplicates.
   Drop constant expressions, those with too many invalid values, and any column
   equal to an earlier feature up to affine rescaling (for example `log(x**2)`
   versus `log(x)`, found by hashing the centred, scaled, sign-normalized values).
   Counts are in `generation_history_` (`constant`, `duplicate`). Skip overflow-prone transformations using
   the reference implementation's training-range guards: `exp` needs x < 10,
   `exp2` x < 50, `square` |x| < 1e6, and `cube` |x| < 1e4. At the final step,
   only products and ratios are generated, because a sum made there could
   neither be selected nor expanded.
5. Every admitted feature can be expanded later, but only *selectable* ones reach
   selection, following the paper's code: not a near-rescaling of a parent
   (|corr| < `parent_correlation`=0.95), not a top-level sum/difference (the
   linear model already represents those), and |corr| < `correlation_threshold`
   (0.9) with every original input.
6. Hold out `validation_fraction` of the sampled rows (stratified for
   classification). Selection never sees them. Each of `selection_runs` runs
   takes an ~85% subsample of the remaining rows (`subsample_fraction`).
   A sparse fit picks the strongest ~n/5 features as an initial set, which is
   noise-filtered. The remaining features are tested in random chunks next to the
   initial set, and the union is noise-filtered again. Noise filtering keeps real
   features whose |coefficient| beats every artificial noise feature. With
   `noise_features="auto"` that is a row-shuffled copy of each real column plus
   max(3, p/2) Gaussian columns, so the bar rises with the number of candidates.
   Every shuffled column has its own row permutation and columns are drawn
   without replacement, so noise columns are never identical copies (identical
   copies made the design rank-deficient and crashed LARS). Regression fits use
   coordinate-descent `LassoCV` (30 alphas) by default; on 1,000-column
   noise-filter designs it kept the same features as `LassoLarsCV` (Jaccard
   0.9–1.0) at 3–8× lower cost. `solver="lars"` keeps LARS and falls back to
   coordinate descent if LARS fails. Classification uses `liblinear` L1 logistic
   regression, about 50× faster than `saga` with the same core features.
   Before any target information, only near-exact duplicates (|corr| ≥ 0.999) are
   removed.
7. Count selections across runs and keep features meeting `min_frequency`. Remove
   correlations at `correlation_threshold` (0.9), keeping the more often selected
   feature of each pair, then apply a final fresh-noise filter on all rows. Runs
   are seeded up front and can run in `n_jobs` processes with identical results.
8. **Choose the expansion depth.** For each depth d, fit the final model type on
   selection rows using selected features of step ≤ d (depth 0 without selected
   inputs is the plain linear model on all inputs) and score per-row loss on the
   held-out rows. Keep the shallowest depth within one paired standard error of
   the best. The paper reports a widening train/test gap at three steps; this
   guard drops deeper features unless they improve held-out loss.
   `step_scores_` records train and holdout loss (and R² for regression).
9. Fit the final linear predictor on all training rows using selected base and
   generated columns. If no feature survives selection, fit a raw-encoded-feature
   linear baseline. Output frames still include encoded originals for reuse.

Trade-off of the original-feature filter: a monotone transform such as `log(x)`
or `1/x` over a narrow range correlates above 0.9 with `x` and is removed, so the
model approximates it through other terms. Raise `correlation_threshold` if you
need such terms explicitly, at the cost of more redundant candidates.

No target data is sent anywhere. No arbitrary Python source is generated or
executed. Expression operations are implemented directly with NumPy; SymPy is used
for algebra and dimensional nullspaces.

## Group aggregates

autofeat itself has no grouping. `group_by=["store"]` adds, for each listed
column, its training share (`share(store)`) and a shrunk mean of every numeric
input (`mean(price | store)`): (Σx + 10·global mean) / (n + 10). Unseen groups get
the global mean. Aggregates are label-free, fitted on training predictors, enter
generation like other inputs, and keep the input's physical dimension. They help
most when a column has too many levels to one-hot (numeric IDs, for example);
with few levels the one-hot indicators already capture group effects.

## Standalone feature selection

```python
from selection import FeatureSelector

selector = FeatureSelector(task="regression", selection_runs=5, random_state=42)
selected_train = selector.fit_transform(numeric_features_train, y_train)
selected_test = selector.transform(numeric_features_test)
print(selector.selected_features_)
print(selector.selection_counts_)
```

This class accepts numeric candidate tables only. Its output contains only selected
columns with training-median imputation. It can return zero columns if no feature
beats noise. Selection uses standardized coefficients to make comparisons across
feature scales meaningful. Classification requires at least two rows per class;
row-sampling budgets must preserve this coverage.

## Physical units

Install `pint`, then provide numeric input units:

```python
model = AutoFeatRegressor(
    units={"distance": "centimeter", "duration": "second", "speed": "meter/second"},
    feateng_steps=2,
)
model.fit(X_train, y_train)
```

Specified magnitudes are converted to SI base units before construction. Therefore,
returned numeric base columns and coefficient scales are in those converted units;
`input_scales_` records the conversion factors. Unspecified columns are assumed
dimensionless. Offset units such as degrees Celsius must be converted to
multiplicative units before fitting.

Additions/subtractions require matching physical dimensions. Products, ratios,
roots, and powers propagate dimensions; logarithms, exponentials, and trigonometric
operations require dimensionless arguments. A rational nullspace of the dimension
matrix provides a basis of Buckingham pi products. These are candidate features,
not guaranteed useful or valid causal laws. The implementation does not enumerate
every equivalent dimensionless group. One-hot indicators are dimensionless.

## Budgets, differences, and validation

This is an independent adaptation of the paper, not its published package or a
claim to reproduce benchmark gains. Key differences include bounded sampled
expansion, a fixed finite-value acceptance threshold, a `min_frequency` vote
cutoff (the reference code ranks by votes without a cutoff), median imputation of
invalid values, coordinate-descent lasso by default, the held-out depth guard,
and optional group aggregates. Unit support uses Pint for parsing
and SI conversion and SymPy for dimensional algebra.

The pool can grow rapidly. The generation budget is the smaller of
`max_generated_features` and the `max_gb` memory cap (16 bytes per sampled row per
generated column); `generation_history_` ends with a `budget` record. The budget
is spread over the remaining steps, so a pair step cannot consume it all and
leave nothing for a later step (with a 300-feature cap, the previous version
admitted no step-3 features at all). `max_generated_features` caps accepted new expressions;
`max_candidates_per_step` reservoir-samples attempted operations per step without
storing the full enumeration. It still traverses that enumeration, so wide tables
can be expensive.
`max_base_features=200` rejects overly wide encoded inputs instead of silently
expanding thousands of category indicators.

`max_samples=2000` caps rows used for generation and sparse selection. Imputation
and category vocabulary are fitted on the complete training set, and final model
fitting also uses all training rows. Set `max_samples=None` to remove the row cap.
Invalid generated values (zero denominators, negative square roots/log arguments,
or overflow) become NaN; candidates must meet `min_finite_fraction=0.95` during
generation. No test-derived statistics or labels are used. Sparse CV fits and
correlation matrices can still consume time and memory; begin with one or two
steps and a small operator set.

Limits that remain: the search is designed to give linear models nonlinear
features, so gradient-boosted trees, which already model interactions, usually
gain little; inputs are numeric (categories are one-hot or grouped); and
selection on a small dataset can overfit despite repeated runs, noise filtering,
and the depth guard (the guard checks one holdout and can still admit a feature
that wins by chance). Hold out independent evaluation data before fitting. Solver warnings are recorded
in `selector_.history_`; inspect them when interpreting results. The code does not
promise that every nonlinear relationship will be discovered within a capped pool.

## Local benchmark

`benchmark_quality.py` fits on 1,000 rows and scores 1,000 held-out rows, over
three seeds (defaults, `n_features` unchanged). Synthetic fixtures, not the
paper's experiments; times are single-process on a laptop with runs in parallel.

| Fixture | Train | Test | Fit time | Nonzero coefs | Chosen depth |
| --- | ---: | ---: | ---: | ---: | --- |
| Physics-style `2·x0/x1 + 0.5·x2²·x3 + log x4` (R²) | 0.993 | 0.991 | 36 s | 9.7 | 2, 2, 2 |
| `c0·c1 + 0.5·c2²` classification (AUC) | 0.850 | 0.842 | 42 s | 3.3 | 2, 2, 2 |
| 40 store levels, `group_by=["store"]` (R²) | 0.992 | 0.991 | 59 s | 22.3 | 2, 2, 0 |
| Same, without `group_by` (R²) | 0.928 | 0.915 | 60 s | 27.7 | 0, 0, 0 |
| `a·b` searched with 3 steps (R²) | 0.765 | 0.766 | 272 s | 1.0 | 2, 2, 2 |

Before this change, the physics fixture crashed in every seed (identical noise
columns made LARS fail), and L1 `saga` selection took about 100 s per selection
run on the classification fixture. With three steps, the depth guard kept the
step-2 product and dropped all step-3 features. Three steps remain the slowest
setting, because the pool and the chunked sparse fits grow with it.

```sh
python benchmark_quality.py .
python benchmark_quality.py . '{"group_by": 1}'
python benchmark_quality.py . '{"validation_fraction": 0}'
```

From the parent `03_Data_Transformation/`, run all method tests with:

```sh
python -m unittest discover -v
```

Local tests cover distinct noise columns and the LARS fallback, affine
deduplication and per-step budgets, the memory cap, the depth guard, the L1
classifier, group aggregates, the model formula, nonlinear accuracy, a planted product interaction recovered with
its coefficient by the sparse final model, classification/multiclass probabilities,
symbolic ratios, the generation filters (parent correlation, sums, final-step
products), domain guards, auto noise sizing, identical selection for any `n_jobs`,
chunked noise selection, correlation deduplication, safe domains, missing/unseen
inputs, coefficient interpretation, and optional dimensional checks.
