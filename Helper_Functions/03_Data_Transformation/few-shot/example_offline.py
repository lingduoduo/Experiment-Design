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
        if prompt["stage"] == "analyze_features":  # step 1: no examples are shown
            return json.dumps({"feature_analysis": [
                {"feature": "measurement", "relationship": "Positive values indicate the high regime."}]})
        # Step 2: single-feature rules in the constrained grammar; they compile
        # without a translation call.
        return json.dumps({"rules": [
            {"id": f"class{item['class_index']}", "class_index": item["class_index"],
             "feature": "measurement",
             "condition": "measurement > 0" if item["label"] == "high" else "measurement <= 0",
             "explanation": "The measurement sign defines the class."}
            for item in prompt["classes"]]})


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
    print("Rules:", [(r["condition"], r["parsed"]) for r in model.members_[0].rules])
    print("Generated code:\n" + model.members_[0].code)
    print("Probabilities:", np.round(model.predict_proba(unseen), 4))
    print("LLM calls during fitting:", calls_after_fit)
    print("LLM calls during inference:", llm.calls - calls_after_fit)


if __name__ == "__main__":
    main()
