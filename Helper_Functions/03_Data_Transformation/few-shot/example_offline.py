"""Run both FeatLLM stages with scripted responses; no API key required."""
import json

import numpy as np
import pandas as pd

from featllm import FeatLLMClassifier


class DemoLLM:
    """Demonstration fixture, not a real LLM or benchmark."""
    def __init__(self):
        self.calls = 0

    def __call__(self, text):
        self.calls += 1
        prompt = json.loads(text)
        if prompt["stage"] == "extract_rules":
            return json.dumps({"rules": [
                {"id": f"class{item['class_index']}", "class_index": item["class_index"],
                 "condition": "positive" if item["label"] == "high" else "nonpositive",
                 "explanation": "The measurement sign defines the class."}
                for item in prompt["classes"]]})
        return json.dumps({"code": "\n".join(
            f"out[{r['id']!r}] = (df['measurement'] {'>' if r['condition'] == 'positive' else '<='} 0).fillna(False).astype(int)"
            for r in prompt["rules"])})


def main():
    X = pd.DataFrame({"measurement": [-3., -2., -1., 1., 2., 3.]})
    y = pd.Series(["low"] * 3 + ["high"] * 3, name="regime")
    llm = DemoLLM()
    model = FeatLLMClassifier(llm, n_estimators=2, rules_per_class=1).fit(
        X, y, task_description="Predict the sign-defined measurement regime.")
    calls_after_fit = llm.calls
    unseen = pd.DataFrame({"measurement": [-10., 10.]}, index=[100, 101])
    print("Generated binary features:")
    print(model.transform(unseen))
    print("Predictions:", model.predict(unseen))
    print("Probabilities:", np.round(model.predict_proba(unseen), 4))
    print("LLM calls during fitting:", calls_after_fit)
    print("LLM calls during inference:", llm.calls - calls_after_fit)


if __name__ == "__main__":
    main()
