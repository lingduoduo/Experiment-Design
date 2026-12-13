"""Reproducible local timing fixtures; these are not the paper's benchmarks.

Run this script separately against a baseline snapshot and the working tree:
python benchmark_openfe.py --source-dir /path/to/snapshot --repeat 3
python benchmark_openfe.py --repeat 3
"""
import argparse
import importlib
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--rows", type=int, default=1500)
    args = parser.parse_args()
    if args.repeat < 1 or args.rows < 100:
        parser.error("repeat must be positive and rows must be at least 100")
    sys.path.insert(0, str(args.source_dir.resolve()))
    module = importlib.import_module("openfe_transform")
    rng = np.random.default_rng(42)
    numeric = rng.normal(size=(args.rows, 6))
    fixtures = {
        "duplicates": pd.DataFrame({f"x{i}": numeric[:, 0] for i in range(6)}),
        "mixed": pd.DataFrame({f"x{i}": numeric[:, i] for i in range(6)}).assign(
            group=rng.choice(["a", "b", "c"], args.rows)),
    }
    reports = {}
    for name, X in fixtures.items():
        y = pd.Series((X.x0 * X.x1 + rng.logistic(size=len(X)) > 0).astype(int), name="target")
        times, calls, model = [], [], None
        for _ in range(args.repeat):
            with patch.object(module, "feature_boost", wraps=module.feature_boost) as score:
                started = time.perf_counter()
                model = module.OpenFETransformer(
                    n_features=2, features_per_order=2, max_candidates=120,
                    baseline_rounds=20, feature_boost_rounds=20, pruning_rounds=3,
                    n_folds=3, n_jobs=1, random_state=42,
                ).fit(X, y)
                times.append(time.perf_counter() - started)
                calls.append(score.call_count)
        reports[name] = {"seconds_median": statistics.median(times), "seconds": times,
                         "feature_boost_calls": calls, "best_loss": model.best_loss_,
                         "baseline_loss": model.baseline_loss_,
                         "selected": model.feature_definitions_}
    print(json.dumps({"source": str(args.source_dir.resolve()), "rows": args.rows,
                      "repeat": args.repeat, "fixtures": reports}, indent=2))


if __name__ == "__main__":
    main()
