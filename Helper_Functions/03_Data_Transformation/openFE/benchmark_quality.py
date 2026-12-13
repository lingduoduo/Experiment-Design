"""Held-out AUC on synthetic fixtures; not a reproduction of the paper's benchmarks.

Compare a baseline snapshot with the working tree:
python benchmark_quality.py --source-dir /path/to/snapshot
python benchmark_quality.py --kwargs '{"confirmation_z": 0}'

Fixtures: a planted interaction among 8 columns, the same in a 30-column pool
(3,720 first-order candidates), Zipf-distributed user IDs (long-tail groups),
and a free-text column whose word count drives the label.
"""
import argparse
import importlib
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def fixtures(seed, n=4000):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 8)), columns=[f"x{i}" for i in range(8)])
    W = pd.DataFrame(rng.normal(size=(n, 30)), columns=[f"w{i}" for i in range(30)])
    users = rng.zipf(1.6, size=n) % 3000
    effect = rng.normal(size=3001) * 1.5
    R = pd.DataFrame({"user": users.astype(str), "amount": effect[users] + rng.normal(size=n),
                      "z": rng.normal(size=n)})
    words = np.array("alpha beta gamma delta eps zeta eta theta iota kappa".split())
    counts = rng.integers(3, 30, size=n)
    T = pd.DataFrame({"note": [" ".join(rng.choice(words, size=c)) + f" #{i}" for i, c in enumerate(counts)],
                      "v": rng.normal(size=n)})
    return {
        "interaction": (X, X.x0 * X.x1 + 0.5 * X.x2 + rng.logistic(size=n) * 0.7 > 0),
        "wide": (W, W.w3 * W.w17 + rng.logistic(size=n) * 0.7 > 0),
        "relational": (R, effect[users] + 0.3 * R.z + rng.logistic(size=n) > 0),
        "text": (T, (counts - 16) / 5 + 0.5 * T.v + rng.logistic(size=n) * 0.7 > 0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--kwargs", default="{}", help="JSON OpenFETransformer overrides")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(args.source_dir.resolve()))
    module = importlib.import_module("openfe_transform")
    overrides = json.loads(args.kwargs)
    report = {}
    for seed in range(args.seeds):
        for name, (X, y) in fixtures(seed).items():
            y = pd.Series(y.astype(int), name="target")
            half = len(X) // 2
            started = time.perf_counter()
            model = module.OpenFEClassifier(
                module.OpenFETransformer(n_features=5, random_state=seed, **overrides), n_estimators=200)
            model.fit(X.iloc[:half], y.iloc[:half])
            seconds = time.perf_counter() - started
            auc = roc_auc_score(y.iloc[half:], model.predict_proba(X.iloc[half:])[:, 1])
            report.setdefault(name, []).append({
                "seed": seed, "test_auc": round(float(auc), 4), "seconds": round(seconds, 2),
                "selected": [d["formula"] for d in model.feature_engineer_.feature_definitions_]})
    summary = {name: {"mean_test_auc": round(float(np.mean([r["test_auc"] for r in runs])), 4),
                      "mean_seconds": round(float(np.mean([r["seconds"] for r in runs])), 2),
                      "mean_selected": round(float(np.mean([len(r["selected"]) for r in runs])), 2),
                      "runs": runs} for name, runs in report.items()}
    print(json.dumps({"source": str(args.source_dir.resolve()), "kwargs": overrides,
                      "fixtures": summary}, indent=2))


if __name__ == "__main__":
    main()
