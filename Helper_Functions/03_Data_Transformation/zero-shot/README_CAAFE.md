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
        iterations=10,
        n_splits=10,
        validation_size=0.25,
        random_state=42,
    )
    automl.fit(
        X_train, y_train,
        dataset_description=(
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

1. **Context.** Build a prompt from your `dataset_description`, the target name,
   and one line per column: dtype, NaN frequency, and `sample_rows` sample values
   taken from training rows only (the paper's prompt layout).
2. **Generate.** The LLM writes the next code block in the paper's comment template
   (`# Feature name`, `# Usefulness: ...`, `# Input samples: ...`, then
   `df['new'] = ...`, or `df.drop(columns=[...], inplace=True)` with a reason).
3. **Check and execute.** Validate syntax and allowed operations, then run the
   accepted program plus the candidate block in **one** spawned worker that
   transforms every training and validation partition separately.
4. **Evaluate.** Fit imputation, categorical encoding, and the classifier on the
   training partitions only; reuse the same partitions for every candidate.
5. **Select.** Keep the block only if mean(accuracy, ROC AUC) improves by more
   than `min_improvement` (the paper's acceptance rule).
6. **Feedback.** The next prompt contains the accepted code, current scores, and
   the last `feedback_window` attempts (scores, improvement, rejected code, errors),
   so the LLM can repair failures or try a different idea.
7. **Deploy.** Replay the accepted program on all training predictors and fit the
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
explanatory comments is rejected:

````text
```python
# Approximate cumulative subscription spend
# Usefulness: long-tenured, high-spend customers churn less.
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

The default downstream model is a random forest. Pass another sklearn-compatible
classifier using `base_classifier=...`; the default `"caafe"` score requires
`predict_proba`. This automates feature engineering and model fitting, rather than
searching model families or tuning hyperparameters. TabPFN can be supplied by the
caller; the paper's exact estimator, evaluation splits, and benchmark outcomes
are not reproduced.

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
