"""A local OpenFE interaction-discovery example; no LLM or API key is needed."""
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from openfe_transform import OpenFEClassifier, OpenFETransformer


def main():
    X = pd.DataFrame({"a": [-1., -1., 1., 1.] * 100,
                      "b": [-1., 1., -1., 1.] * 100})
    y = pd.Series((X.a * X.b > 0).astype(int), name="agreement")
    train, test = train_test_split(range(len(X)), test_size=0.2, stratify=y, random_state=42)
    engineer = OpenFETransformer(
        operators=("multiply",), n_features=1, features_per_order=1,
        baseline_rounds=5, feature_boost_rounds=15, pruning_rounds=2,
        baseline_params={"max_depth": 1, "num_leaves": 2}, random_state=42,
    )
    classifier = OpenFEClassifier(feature_engineer=engineer, n_estimators=20).fit(
        X.iloc[train], y.iloc[train])
    fitted = classifier.feature_engineer_
    print("Selected features:", fitted.feature_definitions_)
    print("Baseline validation loss:", round(fitted.baseline_loss_, 4))
    print("Best validation loss:", round(fitted.best_loss_, 4))
    print("Untouched synthetic test accuracy:", accuracy_score(y.iloc[test], classifier.predict(X.iloc[test])))
    print("Transformed test rows:")
    print(classifier.transform(X.iloc[test[:4]]))


if __name__ == "__main__":
    main()
