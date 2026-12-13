"""A scripted-agent KnowFeat example with real XGBoost evaluation and TreeSHAP."""
import json

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from knowfeat import KnowFeatClassifier
from knowledge import KnowledgeAsset


class DemoAgent:
    """Synthetic fixture, not a live LLM or a paper benchmark."""
    def __init__(self):
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        prompt = json.loads(text)
        if not prompt["transcript"]:
            return json.dumps({"tool": "explore_data", "arguments": {"columns": ["a", "b"]}})
        return json.dumps({"tool": "register_feature", "arguments": {
            "name": "sign_agreement", "code": "def generate_feature(df):\n    return df['a'] * df['b']\n",
            "knowledge_ids": ["EXPERT_SIGN"], "explanation": "A signed product measures sign agreement.",
            "design_rationale": "The supplied synthetic definition motivates this interaction.",
            "computation_steps": ["Because EXPERT_SIGN indicates a positive product means agreement, "
                                  "we read the two numeric signals", "Multiply them row by row"],
            "input_columns": ["a", "b"]}})


def main():
    X = pd.DataFrame({"a": [-1., -1., 1., 1.] * 100, "b": [-1., 1., -1., 1.] * 100})
    y = pd.Series((X.a * X.b > 0).astype(int), name="agreement")
    train, test = train_test_split(range(len(X)), stratify=y, test_size=0.2, random_state=0)
    asset = KnowledgeAsset("EXPERT_SIGN", "expert_opinion",
        "Two signals agree in sign when their product is positive.",
        "Synthetic task definition", dimensions=("signals",), fields=("a", "b"))
    agent = DemoAgent()
    model = KnowFeatClassifier(agent, knowledge=[asset], dimensions=("signals",),
        rounds=1, budget_per_dimension=1, seeds=(42, 123), n_noise=30,
        estimator=XGBClassifier(n_estimators=20, max_depth=1, n_jobs=1, eval_metric="logloss"),
    ).fit(X.iloc[train], y.iloc[train], task_description="Do the two signed signals agree?")
    calls_after_fit = agent.calls
    probabilities = model.predict_proba(X.iloc[test])[:, 1]
    print("Baseline selection AUC:", model.baseline_metrics_["roc_auc"])
    print("Selected-set selection AUC:", model.best_metrics_["roc_auc"])
    print("Untouched synthetic test AUC:", roc_auc_score(y.iloc[test], probabilities))
    print("Accepted features:", [f.name for f in model.features_])
    print("Provenance source IDs:", model.features_[0].provenance["knowledge_ids"])
    print("Importance method:", model.budget_history_[0]["importance_methods"])
    print("Feature funnel:", {k: v for k, v in model.funnel_.items() if k != "by_dimension"})
    print("Feature card:", model.features_[0].provenance["summary"]["text"])
    print("LLM calls during prediction:", agent.calls - calls_after_fit)


if __name__ == "__main__":
    main()
