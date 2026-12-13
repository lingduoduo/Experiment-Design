"""Discover a nonlinear measurement relationship using an interpretable model."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

from autofeat_transform import AutoFeatRegressor


def main():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"measurement": rng.uniform(-2, 2, 240)})
    y = pd.Series(3 * X.measurement ** 2 + rng.normal(0, 0.05, len(X)), name="response")
    train, test = train_test_split(np.arange(len(X)), test_size=0.25, random_state=42)
    baseline = Ridge().fit(X.iloc[train], y.iloc[train])
    model = AutoFeatRegressor(
        feateng_steps=1, transformations=("square",), selection_runs=3,
        noise_features=2, random_state=42,
    ).fit(X.iloc[train], y.iloc[train])
    print("Raw-feature ridge test R²:", round(r2_score(y.iloc[test], baseline.predict(X.iloc[test])), 4))
    print("Autofeat-inspired test R²:", round(r2_score(y.iloc[test], model.predict(X.iloc[test])), 4))
    print("Selected new features:", {name: model.feature_formulas_[name] for name in model.new_features_})
    print("Coefficients on transformed feature scales:")
    print(pd.Series(model.coef_, index=model.get_feature_names_out()))
    print("Intercept:", model.intercept_)


if __name__ == "__main__":
    main()
