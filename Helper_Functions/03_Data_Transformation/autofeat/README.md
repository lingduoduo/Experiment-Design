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
    max_generated_features=300,
    max_candidates_per_step=2000,
    max_samples=2000,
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
model is `LassoLarsCV`, as in the paper's code, so unused columns get exactly zero
coefficients and the fitted formula stays short (an all-constant design falls back
to an intercept-only ridge). Classification uses cross-validated L2 logistic
regression. Selection uses Lasso LARS CV or L1 logistic CV with balanced class
weights. Both models
standardize training features for fitting, then expose `coef_` and `intercept_`
converted back to the **transformed feature** scales. For regression,
`predict(X)` equals `transform(X) @ coef_ + intercept_` up to floating-point error.
These coefficients describe associations in the fitted model, not causal effects.

## How generation and selection work

1. Fit numeric median imputation and categorical one-hot encoding on training data.
2. Generate optional dimensionless Buckingham pi groups when units are provided.
3. Alternate unary transformation steps (1, 3, ...) and pairwise combination steps
   (2, 4, ...). The default transformations above are supplemented by optional
   `exp2`, `sin`, and `cos`. Pair operations are `add`, `subtract`, `multiply`, and
   optional `divide`. Reciprocals followed by products also generate ratios.
4. Canonicalize expressions with SymPy to remove symbolic identities/duplicates.
   Drop constant expressions, those with too many invalid values, and those
   numerically identical to a parent. Skip overflow-prone transformations using
   the reference implementation's training-range guards: `exp` needs x < 10,
   `exp2` x < 50, `square` |x| < 1e6, and `cube` |x| < 1e4. At the final step,
   only products and ratios are generated, because a sum made there could
   neither be selected nor expanded.
5. Every admitted feature can be expanded later, but only *selectable* ones reach
   selection, following the paper's code: not a near-rescaling of a parent
   (|corr| < `parent_correlation`=0.95), not a top-level sum/difference (the
   linear model already represents those), and |corr| < `correlation_threshold`
   (0.9) with every original input.
6. Each of `selection_runs` runs takes an ~85% row subsample (`subsample_fraction`).
   A sparse fit picks the strongest ~n/5 features as an initial set, which is
   noise-filtered. The remaining features are tested in random chunks next to the
   initial set, and the union is noise-filtered again. Noise filtering keeps real
   features whose |coefficient| beats every artificial noise feature. With
   `noise_features="auto"` that is a row-shuffled copy of each real column plus
   max(3, p/2) Gaussian columns, so the bar rises with the number of candidates.
   Before any target information, only near-exact duplicates (|corr| ≥ 0.999) are
   removed.
7. Count selections across runs and keep features meeting `min_frequency`. Remove
   correlations at `correlation_threshold` (0.9), keeping the more often selected
   feature of each pair, then apply a final fresh-noise filter on all rows. Runs
   are seeded up front and can run in `n_jobs` processes with identical results.
8. Fit the final linear predictor on all training rows using selected base and
   generated columns. If no feature survives selection, fit a raw-encoded-feature
   linear baseline. Output frames still include encoded originals for reuse.

Trade-off of the original-feature filter: a monotone transform such as `log(x)`
or `1/x` over a narrow range correlates above 0.9 with `x` and is removed, so the
model approximates it through other terms. Raise `correlation_threshold` if you
need such terms explicitly, at the cost of more redundant candidates.

No target data is sent anywhere. No arbitrary Python source is generated or
executed. Expression operations are implemented directly with NumPy; SymPy is used
for algebra and dimensional nullspaces.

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
invalid values, and an L2 logistic final classifier. Unit support uses Pint for parsing
and SI conversion and SymPy for dimensional algebra.

The pool can grow rapidly. `max_generated_features` caps accepted new expressions;
`max_candidates_per_step` reservoir-samples attempted operations per step without
storing the full enumeration. It still traverses that enumeration, so wide tables
can be expensive. Reaching the generated-feature cap stops further expansion.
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

Selection on a small dataset can overfit despite repeated runs and noise filtering.
Hold out independent evaluation data before fitting. Solver warnings are recorded
in `selector_.history_`; inspect them when interpreting results. The code does not
promise that every nonlinear relationship will be discovered within a capped pool.

From the parent `03_Data_Transformation/`, run all method tests with:

```sh
python -m unittest discover -v
```

Local tests cover nonlinear accuracy, a planted product interaction recovered with
its coefficient by the sparse final model, classification/multiclass probabilities,
symbolic ratios, the generation filters (parent correlation, sums, final-step
products), domain guards, auto noise sizing, identical selection for any `n_jobs`,
chunked noise selection, correlation deduplication, safe domains, missing/unseen
inputs, coefficient interpretation, and optional dimensional checks.
