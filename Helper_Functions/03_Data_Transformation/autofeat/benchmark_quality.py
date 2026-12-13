"""Train/test scores on synthetic fixtures; not the paper's benchmarks.

Usage: python benchmark_quality.py <source-dir> [JSON overrides]
Example: python benchmark_quality.py . '{"group_by": 1}'  (group_by applies to the groups fixture)
"""
import sys, time, warnings, json; warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd
from autofeat_transform import AutoFeatRegressor, AutoFeatClassifier
from sklearn.metrics import r2_score, roc_auc_score
KW = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
def fixtures(seed, n=2000):
    r = np.random.default_rng(seed)
    X = pd.DataFrame(r.uniform(0.5, 3, size=(n, 6)), columns=[f"x{i}" for i in range(6)])
    out = {"physics": ("reg", X, 2 * X.x0 / X.x1 + 0.5 * X.x2 ** 2 * X.x3 + np.log(X.x4) + r.normal(scale=0.3, size=n))}
    C = pd.DataFrame(r.normal(size=(n, 5)), columns=[f"c{i}" for i in range(5)])
    out["classify"] = ("clf", C, (C.c0 * C.c1 + 0.5 * C.c2 ** 2 + r.logistic(size=n) * 0.5 > 0.5).astype(int))
    g = r.integers(0, 40, size=n); level = r.normal(size=40) * 2
    G = pd.DataFrame({"store": g.astype(str), "price": level[g] + r.normal(size=n), "z": r.normal(size=n)})
    out["groups"] = ("reg", G, 3 * level[g] + G.z + r.normal(scale=0.5, size=n))
    W = pd.DataFrame(r.uniform(0.5, 3, size=(n, 3)), columns=["a", "b", "c"])
    out["noise3"] = ("reg", W, W.a * W.b + r.normal(scale=1.0, size=n))
    return out
res = {}
for seed in (0, 1, 2):
    for name, (kind, X, y) in fixtures(seed).items():
        kw = dict(KW)
        if name == "noise3": kw["feateng_steps"] = 3
        if name == "groups" and "group_by" in kw: kw["group_by"] = ["store"]
        else: kw.pop("group_by", None)
        tr, te = slice(0, 1000), slice(1000, None)
        y = pd.Series(np.asarray(y), index=X.index, name="target")
        cls = AutoFeatRegressor if kind == "reg" else AutoFeatClassifier
        t = time.perf_counter()
        try: m = cls(random_state=seed, **kw).fit(X[tr], y[tr])
        except ValueError as e:
            res.setdefault(name, []).append(("crash", "crash", 0, 0, None)); continue
        sec = time.perf_counter() - t
        if kind == "reg":
            score = r2_score(y[te], m.predict(X[te])); train = r2_score(y[tr], m.predict(X[tr]))
        else:
            score = roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]); train = roc_auc_score(y[tr], m.predict_proba(X[tr])[:, 1])
        nz = int((np.abs(np.atleast_2d(m.coef_)) > 1e-12).any(axis=0).sum())
        res.setdefault(name, []).append((round(train, 4), round(score, 4), round(sec, 1), nz, getattr(m, "selected_depth_", None)))
for name, rows in res.items():
    crashes = sum(r[0] == "crash" for r in rows); rows = [r for r in rows if r[0] != "crash"]
    if not rows: print(name, "all crashed"); continue
    print(f"crashes {crashes}", end=" ")
    print(f"{name:9s} train {np.mean([r[0] for r in rows]):.4f} test {np.mean([r[1] for r in rows]):.4f} sec {np.mean([r[2] for r in rows]):5.1f} nonzero {np.mean([r[3] for r in rows]):4.1f} depth {[r[4] for r in rows]}")
