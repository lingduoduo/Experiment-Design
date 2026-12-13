# CAAFE: context-aware automated feature engineering

This implementation follows the generate → execute → evaluate → retain → feedback
workflow from [Hollmann, Müller, and Hutter (2023)](https://arxiv.org/abs/2305.03403).
An LLM uses dataset descriptions, training column metadata, and training sample
rows to write **Python code and explanations**. Candidate programs are evaluated
on repeated stratified train/validation splits. Only improvements are retained.
The final program transforms future data, and a fitted downstream classifier
provides predictions.

## Install and run

The method files live in `zero-shot/`. From `03_Data_Transformation`, enter
that folder before running the examples or installing dependencies:

```sh
cd zero-shot
```

Python 3.10+; install dependencies with:

```sh
pip install -r requirements-caafe.txt
# Optional, for the provided OpenAI adapter:
pip install openai
```

Set `OPENAI_API_KEY` and `CAAFE_LLM_MODEL` in your environment. Choose an available
model that supports JSON output. Then, in a Python script:

```python
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from caafe import CAAFEClassifier, make_openai_llm


def main():
    df = pd.read_csv("customers.csv")
    X = df.drop(columns="churn")
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    automl = CAAFEClassifier(
        llm=make_openai_llm(os.environ["CAAFE_LLM_MODEL"]),
        base_classifier=None,      # random forest; "tabpfn" for the paper's evaluator
        iterations=10,
        n_splits=10,
        validation_size=0.25,
        random_state=42,
    )
    automl.fit(
        X_train, y_train,
        dataset_description=(      # optional; None asks the LLM to infer meanings
            "Predict customer churn. tenure_months is account age; monthly_charge "
            "is subscription price; contract is the billing agreement. Explain "
            "features using customer retention and subscription economics."
        ),
    )
    print(automl.code)                     # Accepted Python program
    print(automl.result_.features)          # Domain explanations
    print(automl.result_.history)           # Every proposal, score, and error
    print(automl.baseline_metrics_)
    print(automl.best_metrics_)
    predictions = automl.predict(X_test)
    probabilities = automl.predict_proba(X_test)
    engineered_test = automl.transform(X_test)
    print(predictions[:5])


if __name__ == "__main__":
    main()
```

Save the example script inside `zero-shot/` so `from caafe import ...` resolves.
The hyphen in `zero-shot` prevents using it in a normal dotted Python import;
treat it as a method directory, or add its absolute path to `PYTHONPATH` when
running a script elsewhere.

The main guard is required for spawned execution workers in scripts. Keep the
module on the Python import path. Use an importable script for execution from
interactive environments that cannot spawn local worker functions.

`fit_pandas(df_train, target_column_name="churn", dataset_description="...")`
is available when training predictors and target are in one frame. For `fit`,
`transform`, and prediction, provide predictors only. Inputs require unique string
column names; target Series indices must match predictor indices. Original input
frames are copied. String, categorical, date, and numeric feature engineering are
supported through allowlisted pandas/NumPy operations.

## What gets automated

The loop mirrors Figure 1 of the paper:

```
prompt: description (optional) · columns, dtypes, NaN rates, 10 training samples
        · code template · chain-of-thought order
   │
   └─ for 10 iterations:
        LLM → commented code block
        → parse + allowlist + column check ──error──► feedback to next prompt
        → run on the accepted state of 10 train/valid splits (one worker)
        → classifier per split; Δ = mean(ΔACC, ΔAUC) over splits
        → Δ > 0: keep, its output becomes the next input │ else roll back
   ▼
augmented DataFrame · full Python program · one "why useful" line per feature
```

1. **Context.** Build a prompt from your optional `dataset_description` (without
   one, the LLM is told to infer column meanings from names and samples and state
   its assumptions), the target name, and one line per column: dtype, NaN
   frequency, and `sample_rows` sample values from training rows only (the paper's
   prompt layout).
2. **Generate.** The prompt asks the LLM to reason in a fixed order, as comments:
   what the feature means and why it helps, which columns it uses, three sample
   values of each, and only then the code. The comment template is
   `# Feature name`, `# Usefulness: ...`, `# Used columns: [...]`,
   `# Input samples: ...`, then `df['new'] = ...`, or
   `df.drop(columns=[...], inplace=True)` with a reason.
3. **Check.** Parse the block and check syntax and allowed operations. Every column
   it reads through `df['...']` must exist or be created earlier in the block;
   otherwise it is rejected before execution with the list of available columns.
   Any error becomes feedback.
4. **Execute and evaluate.** Run the block in **one** spawned worker on every cached
   training and validation partition separately, fit imputation, categorical
   encoding, and the classifier on the training partitions only, and reuse the
   same partitions for every candidate.
5. **Select.** For each split compute the change in accuracy and in ROC AUC
   against the current accepted state. Keep the block only if the average of
   mean(ΔACC) and mean(ΔAUC) exceeds `min_improvement` (0, the paper's rule);
   otherwise roll back. `history` records `deltas` and `improvement`.
6. **Advance.** An accepted block's transformed partitions (and transformed full
   training frame) become the next iteration's input; the raw data are not
   re-processed. Each block therefore sees only columns, not variables, from
   earlier blocks.
7. **Feedback.** The next prompt contains the accepted code, current scores, and
   the last `feedback_window` attempts (scores, improvement, rejected code, errors),
   so the LLM can repair failures or try a different idea.
8. **Deploy.** Replay the accepted program on all training predictors and fit the
   final model; `transform`/`predict` replay it on new data.

The LLM can add or modify columns and drop redundant ones. It can use interactions,
string cleaning, dates, domain thresholds, bins, and NumPy operations. For example,
an actual model response could be:

```json
{
  "code": "# Approximate cumulative subscription spend\ndf['total_spend'] = df['tenure_months'] * df['monthly_charge']\n# Extract billing month\ndf['billing_month'] = pd.to_datetime(df['billing_date']).dt.month\ndf.drop(columns=['billing_date'], inplace=True)",
  "features": [
    {"name": "total_spend", "explanation": "Approximate accumulated subscription spend may distinguish established customers."},
    {"name": "billing_month", "explanation": "Captures seasonal retention effects."},
    {"name": "billing_date", "explanation": "Drop the raw date after extracting the useful calendar component."}
  ]
}
```

Any provider can be used: supply `llm(prompt: str) -> str`. JSON as above is
preferred. A paper-style fenced block is also accepted; explanations are then read
from the comments preceding each assigned or dropped column, and a block without
explanatory comments is rejected. Template fields become structured entries in
`result_.features` (`description`, `usefulness`, `used_columns`,
`input_samples`), next to the full `explanation`:

````text
```python
# Approximate cumulative subscription spend
# Usefulness: long-tenured, high-spend customers churn less.
# Used columns: ['tenure_months', 'monthly_charge']
# Input samples: 'tenure_months': [3, 40, 12], 'monthly_charge': [20.0, 75.5, 50.0]
df['total_spend'] = df['tenure_months'] * df['monthly_charge']
```end
````

The OpenAI adapter uses the [official Python SDK's Responses API](https://github.com/openai/openai-python).
Provider errors propagate; malformed responses and transformation/evaluation
failures consume an iteration and become feedback. The loop is bounded by
`iterations`. Each proposal costs one worker process plus `n_splits` model fits,
so start with a small iteration/split count for larger datasets. `timeout` applies
per program execution (the worker's deadline is `timeout` × number of partitions).

## Evaluation and customization

Default selection score is `(mean accuracy + mean ROC AUC) / 2`. Binary and
multiclass classification are supported; multiclass AUC uses macro one-vs-rest.
Pass a sklearn scorer name such as `scoring="roc_auc"` or `"balanced_accuracy"`
to use another metric. Splits must be large enough to contain every class.

The default downstream model is a random forest. `base_classifier="tabpfn"` uses
the paper's evaluator (`pip install tabpfn`; it may download model weights on
first use and is meant for small tables). Any sklearn-compatible classifier also
works; the default `"caafe"` score requires `predict_proba`. The name of the
estimator used is stored in `result_.estimator`. This automates feature
engineering and model fitting, rather than searching model families or tuning
hyperparameters. The paper's benchmark outcomes are not reproduced.

### Final evaluation protocol

The paper evaluates on separate 50/50 splits over five random seeds.
`evaluate_caafe` runs that protocol: for each seed it fits the base classifier on
raw features and a `CAAFEClassifier` on the same training half, then scores both
on the untouched test half.

```python
from caafe import evaluate_caafe

table = evaluate_caafe(X, y, llm=your_llm_adapter, dataset_description="...",
                       base_classifier="tabpfn", iterations=10)
print(table)  # per seed and mean: accuracy, ROC AUC, deltas, accepted blocks
```

It costs `iterations` LLM calls per seed (50 for the defaults).

For an explicit existing validation set, the convenience function remains:

```python
from caafe import caafe_transform

train_features, valid_features, result = caafe_transform(
    X_train, y_train, X_valid, y_valid,
    dataset_description="Describe the prediction target, columns, units, and domain.",
    llm=your_llm_adapter,
)
future_features = result.transform(X_test)
print(result.code)
```

This wrapper uses one supplied holdout. `CAAFEClassifier` uses repeated internal
splits by default. Keep an independent test set for final evaluation: repeated
feature selection can overfit validation results.

## Execution and data handling

Generated code has an AST operation allowlist, no imports or arbitrary calls,
`transform` restricted to named aggregations (`"mean"`, `"sum"`, `"rank"`, …,
because pandas otherwise dispatches strings such as `"to_csv"` to any method), a
separate process, a configurable timeout, and schema/index checks. Imports,
reflection, file/network methods, lambdas, comprehensions, and function definitions
are rejected. This **is not an OS security sandbox** and does not impose memory
limits. Execute untrusted code in an isolated container/account with resource
limits and without secrets. A subprocess alone does not provide that isolation.

Selection uses the same validation splits for every iteration and keeps any
positive mean change, so with ten attempts a block can be accepted by chance;
`min_improvement` raises the bar, and only an untouched test set (as in
`evaluate_caafe`) gives an unbiased estimate.

The prompt instructs row-wise transformations or fixed domain constants. Aggregate
operations are available, but learned mappings, quantile bins, group aggregates,
and other batch-dependent transformations need manual review: replay does not
persist their training statistics, so values may differ across batches. Schema
checks catch column differences, not semantic leakage or incorrect domain ideas.
Never include targets or target-derived predictors.

Descriptions, column metadata, up to `sample_rows=10` training examples, generated
code, and selection feedback are sent to the selected LLM. Set `sample_rows=0`
to omit examples. No target values are intentionally included. Review the domain
explanations and generated code before deployment.

Run offline verification inside `zero-shot/`:

```sh
python -m unittest test_caafe -v
```

Or run from the parent `03_Data_Transformation/` directory:

```sh
python -m unittest discover -v
```

Tests use scripted LLM responses; they do not call a live provider or validate
benchmark gains.
