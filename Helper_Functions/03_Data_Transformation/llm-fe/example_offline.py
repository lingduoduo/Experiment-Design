"""Demonstrate LLM-FE with knowledge, layered verification and provenance, no API calls."""
import json

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from llm_fe import LLMFEClassifier

KNOWLEDGE = [
    {"id": "rule:sign-agreement", "kind": "detection_rule", "source": "Illustrative rulebook, section 2",
     "content": "Transactions whose two signed signals agree are flagged.", "fields": ("a", "b")},
    {"id": "opinion:batch-id", "kind": "expert_opinion", "source": "Illustrative analyst note",
     "content": "batch_id is an operational counter with no risk meaning.", "fields": ("batch_id",)},
]


class DemoLLM:
    """Offline fixture, not an actual LLM or a benchmark reproduction."""
    def __init__(self):
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        prompt = json.loads(text)
        print(f"Generation {prompt['generation']}: {prompt['operation']}; "
              f"{len(prompt['parents'])} parent(s); {len(prompt['knowledge']['assets'])} knowledge assets")
        programs = []
        for index in range(prompt["response_batch_size"]):
            code = ("def modify_features(df):\n    out = df.copy()\n"
                    f"    out['agree_{index}'] = df['a'] * df['b']\n"
                    f"    out['batch_sq_{index}'] = df['batch_id'] ** 2\n"
                    f"    out['a_copy_{index}'] = df['a'] * 2.0\n    return out\n")
            programs.append({"code": code, "explanation": "Sign agreement follows the detection rule.",
                             "features": [
                {"name": f"agree_{index}", "input_columns": ["a", "b"],
                 "knowledge_ids": ["rule:sign-agreement"], "rationale": "Product is positive when signs agree."},
                {"name": f"batch_sq_{index}", "input_columns": ["batch_id"],
                 "knowledge_ids": ["schema:batch_id"], "rationale": "Exploratory transform."},
                {"name": f"a_copy_{index}", "input_columns": ["a"],
                 "knowledge_ids": ["schema:a"], "rationale": "Rescaled signal."}]})
        return json.dumps({"programs": programs})


def main():
    X = pd.DataFrame({"a": [-1, -1, 1, 1] * 20, "b": [-1, 1, -1, 1] * 20,
                      "batch_id": np.arange(80) % 7})
    y = pd.Series((X.a * X.b > 0).astype(int), name="agreement")
    llm = DemoLLM()
    model = LLMFEClassifier(
        llm, knowledge=KNOWLEDGE, estimator=DecisionTreeClassifier(max_depth=2, random_state=0),
        iterations=2, batch_size=2, n_islands=1,
    ).fit(X, y, task_description="Predict whether two signed signals agree.")
    print("Baseline validation score:", model.baseline_score_)
    print("Best validation score:", model.best_score_)
    print("Per-generation scores:", model.generation_scores_)
    print("Kept columns:", model.get_feature_names_out().tolist())
    for name, rejection in model.provenance_["rejected"].items():
        print(f"Rejected {name}: {rejection['layer']} {rejection['reasons']}")
    for feature in model.provenance_["features"]:
        print(f"Provenance {feature['name']}: {feature['knowledge_ids']} -> "
              f"{[k['source'] for k in feature['knowledge']]}")
    calls_after_fit = llm.calls
    print("Predictions:", model.predict(X.iloc[:4]))
    print("LLM calls during inference:", llm.calls - calls_after_fit)


if __name__ == "__main__":
    main()
