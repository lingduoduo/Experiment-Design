"""Structured knowledge assets and verifiable source snapshots."""
from dataclasses import asdict, dataclass
import hashlib
import json

KNOWLEDGE_TYPES = ("schema_metadata", "risk_indicator", "detection_rule", "expert_opinion", "court_evidence")
DEFAULT_DIMENSIONS = ("amount_frequency", "time_geography", "behavior_sequence", "entity_association")


@dataclass(frozen=True)
class KnowledgeAsset:
    id: str
    kind: str
    content: str
    source: str
    dimensions: tuple = ()
    fields: tuple = ()

    def __post_init__(self):
        for key in ("id", "content", "source"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError(f"knowledge asset requires a nonempty {key}")
        if self.kind not in KNOWLEDGE_TYPES:
            raise ValueError(f"unknown knowledge type: {self.kind}")
        for key in ("dimensions", "fields"):
            values = getattr(self, key)
            if isinstance(values, str) or not all(isinstance(value, str) and value for value in values):
                raise ValueError(f"asset {key} must contain strings")

    def snapshot(self):
        payload = asdict(self)
        payload["content_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return payload


def knowledge_assets(X, supplied, types, dimensions):
    selected_types = set(KNOWLEDGE_TYPES if types is None else types)
    if not selected_types or not selected_types.issubset(KNOWLEDGE_TYPES):
        raise ValueError("knowledge_types must contain supported types")
    assets = []
    for asset in supplied or ():
        item = asset if isinstance(asset, KnowledgeAsset) else KnowledgeAsset(**asset)
        if set(item.fields) - set(X.columns):
            raise ValueError(f"unknown fields in knowledge asset {item.id}")
        if set(item.dimensions) - set(dimensions):
            raise ValueError(f"unknown dimensions in knowledge asset {item.id}")
        assets.append(item)
    for column in X:
        series = X[column]
        content = {"column": column, "dtype": str(series.dtype), "missing_rate": float(series.isna().mean()),
                   "cardinality": int(series.nunique(dropna=True))}
        assets.append(KnowledgeAsset(f"schema:{column}", "schema_metadata", json.dumps(content),
                                      "training schema", fields=(column,)))
    if len({item.id for item in assets}) != len(assets):
        raise ValueError("knowledge asset IDs must be unique, including generated schema IDs")
    return {item.id: item for item in assets if item.kind in selected_types}


def dimension_budgets(scores, total, minimum=1):
    """Inverse-importance allocation with deterministic largest-remainder rounding."""
    import numpy as np
    if not scores or total < len(scores) * minimum:
        raise ValueError("total budget must cover the minimum for every dimension")
    keys = list(scores)
    values = np.array([scores[key] for key in keys], dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("dimension importances must be finite and nonnegative")
    inverse = 1 / np.maximum(values, 1e-8)
    shares = (total - len(keys) * minimum) * inverse / inverse.sum()
    allocated = np.floor(shares).astype(int) + minimum
    remaining = total - int(allocated.sum())
    for index in np.argsort(-(shares - np.floor(shares)), kind="stable")[:remaining]:
        allocated[index] += 1
    return dict(zip(keys, allocated.tolist()))
