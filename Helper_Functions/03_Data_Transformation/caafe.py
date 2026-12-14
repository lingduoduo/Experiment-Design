from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FeatureGenerator = Callable[
    [str, pd.DataFrame], Union[pd.DataFrame, Tuple[pd.DataFrame, str]]
]


def _build_prompt(
    features: pd.DataFrame,
    target: str,
    dataset_description: str,
    iteration: int,
    previous_error: Optional[str] = None,
) -> str:
    column_summary = "\n".join(
        f"- {column}: dtype={features[column].dtype}, "
        f"missing={features[column].isna().mean():.1%}"
        for column in features.columns
    )
    sample = features.head(10).to_dict(orient="records")
    error_context = f"\nPrevious proposal error: {previous_error}" if previous_error else ""
    return (
        "Propose context-aware feature engineering for this supervised "
        "classification dataset. Return a transformed pandas DataFrame with "
        "the same rows and index; do not include or derive features from target values. "
        "Add semantically meaningful features and explain their usefulness in your response. "
        "Preserve useful existing columns.\n\n"
        f"Dataset description: {dataset_description}\n"
        f"Target column (not included in the sample): {target}\n"
        f"Iteration: {iteration}\n"
        f"Rows available: {len(features)}\n"
        f"Columns:\n{column_summary}\n"
        f"Sample rows (features only): {sample!r}"
        f"{error_context}"
    )


def _score_features(
    features: pd.DataFrame,
    labels: pd.Series,
    estimator: object,
    splits: list,
    scoring: Optional[str],
) -> float:
    numeric_columns = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [column for column in features.columns if column not in numeric_columns]
    features = features.copy()
    for column in categorical_columns:
        # Normalize nullable strings, booleans and mixed objects for sklearn.
        values = features[column].astype("string").astype(object)
        features[column] = values.where(pd.notna(values), np.nan)
    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers=transformers)),
            ("estimator", clone(estimator)),
        ]
    )
    scores = cross_val_score(
        pipeline, features, labels, cv=splits, scoring=scoring, error_score="raise"
    )
    if not np.isfinite(scores).all():
        raise ValueError("Cross-validation scores must be finite.")
    return float(scores.mean())


def caafe_feature_engineering(
    data: pd.DataFrame,
    target: str,
    feature_generator: FeatureGenerator,
    dataset_description: str,
    *,
    estimator: Optional[object] = None,
    scoring: Optional[str] = None,
    cv: int = 5,
    max_iterations: int = 5,
    random_state: int = 42,
    return_history: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, list]]:
    """Iteratively propose and cross-validate context-aware classification features.

    ``feature_generator`` is a provider-agnostic callback such as an LLM adapter.
    It receives a context prompt and a copy of the current feature DataFrame, and
    must return a transformed DataFrame with the same rows and index, optionally
    paired with a textual explanation. Generated code should be reviewed and
    executed by the caller, not by this helper.

    Scores guide feature selection; evaluate the final features on a separate
    held-out dataset for a generalization estimate. The callback sees all input
    feature rows before cross-validation, so use row-wise transformations here:
    fitted transformations must instead be learned within each training fold.
    This helper returns features for the supplied rows, not a fitted transformer
    that can apply the selected proposal to new data.
    """
    if data.columns.has_duplicates:
        raise ValueError("Input column names must be unique.")
    if target not in data.columns:
        raise ValueError(f"Target column {target!r} was not found in data.")
    if cv < 2:
        raise ValueError("cv must be at least 2.")
    if max_iterations < 0:
        raise ValueError("max_iterations must be non-negative.")

    labels = data[target].copy()
    best_features = data.drop(columns=[target]).copy()
    if best_features.empty:
        raise ValueError("At least one feature column is required.")
    if labels.isna().any():
        raise ValueError("Target values must not contain missing values.")

    class_counts = labels.value_counts()
    if len(class_counts) < 2:
        raise ValueError("Classification requires at least two target classes.")
    if class_counts.min() < cv:
        raise ValueError("Each target class must contain at least cv observations.")

    if estimator is None:
        estimator = LogisticRegression(max_iter=1000)
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    splits = list(splitter.split(best_features, labels))
    best_score = _score_features(best_features, labels, estimator, splits, scoring)
    history = [{"iteration": 0, "score": best_score, "accepted": True, "explanation": "Baseline"}]
    previous_error = None

    for iteration in range(1, max_iterations + 1):
        prompt = _build_prompt(
            best_features, target, dataset_description, iteration, previous_error
        )
        try:
            generated = feature_generator(prompt, best_features.copy())
            explanation = "Feature proposal"
            if isinstance(generated, tuple):
                if len(generated) != 2 or not isinstance(generated[1], str):
                    raise TypeError("A tuple proposal must contain a DataFrame and explanation string.")
                proposal, explanation = generated
            else:
                proposal = generated
            if not isinstance(proposal, pd.DataFrame):
                raise TypeError("feature_generator must return a pandas DataFrame.")
            if len(proposal) != len(data) or not proposal.index.equals(data.index):
                raise ValueError("A proposal must preserve the input row count and index.")
            if target in proposal.columns:
                raise ValueError("A proposal must not include the target column.")
            if proposal.empty or proposal.columns.has_duplicates:
                raise ValueError("A proposal must contain uniquely named feature columns.")

            proposal_score = _score_features(proposal, labels, estimator, splits, scoring)
            accepted = proposal_score > best_score
            history.append(
                {
                    "iteration": iteration,
                    "score": proposal_score,
                    "accepted": accepted,
                    "explanation": explanation,
                }
            )
            previous_error = None
            if accepted:
                best_features = proposal.copy()
                best_score = proposal_score
        except Exception as error:
            previous_error = str(error)
            history.append(
                {
                    "iteration": iteration,
                    "score": None,
                    "accepted": False,
                    "explanation": f"Proposal failed: {error}",
                }
            )

    return (best_features, history) if return_history else best_features
