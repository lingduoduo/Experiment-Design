"""Demonstrate LLM-FE's memory loop with scripted responses and no API calls."""
import json

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from llm_fe import LLMFEClassifier


class DemoLLM:
    """Offline fixture, not an actual LLM or a benchmark reproduction."""
    def __init__(self):
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        prompt = json.loads(text)
        print(f"Generation {prompt['generation']}: {prompt['operation']}; "
              f"{len(prompt['parents'])} scored parent programs")
        programs = []
        for index in range(prompt["response_batch_size"]):
            programs.append({
                "code": "def modify_features(df):\n    out = df.copy()\n"
                        f"    out['interaction_{index}'] = df['a'] * df['b']\n    return out\n",
                "explanation": "The product indicates whether the signs agree.",
            })
        return json.dumps({"programs": programs})


def main():
    X = pd.DataFrame({"a": [-1, -1, 1, 1] * 20, "b": [-1, 1, -1, 1] * 20})
    y = pd.Series((X.a * X.b > 0).astype(int), name="agreement")
    llm = DemoLLM()
    model = LLMFEClassifier(
        llm, estimator=DecisionTreeClassifier(max_depth=1, random_state=0),
        iterations=2, batch_size=2, n_islands=1,
    ).fit(X, y, task_description="Predict whether two signed signals agree.")
    print("Baseline validation score:", model.baseline_score_)
    print("Best validation score:", model.best_score_)
    print("Best program:\n", model.result_.code)
    calls_after_fit = llm.calls
    print("Predictions:", model.predict(X.iloc[:4]))
    print("LLM calls during inference:", llm.calls - calls_after_fit)


if __name__ == "__main__":
    main()
