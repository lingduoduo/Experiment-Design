"""Structured domain knowledge that generated features must cite.

Asset types follow the KnowFeat folder (``../knowfeat/knowledge.py``) so the same
knowledge base can drive both methods. ``domain_fact`` covers general domains.
"""
from dataclasses import asdict, dataclass
import hashlib
import json

KNOWLEDGE_TYPES = ("schema_metadata", "risk_indicator", "detection_rule", "expert_opinion",
                   "court_evidence", "domain_fact")


@dataclass(frozen=True)
class KnowledgeAsset:
    """One citable statement: a regulatory indicator, detection rule, expert
    opinion, judicial evidence, or general domain fact, with its source."""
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
            object.__setattr__(self, key, tuple(values))

    def prompt(self):
        return {"id": self.id, "kind": self.kind, "content": self.content,
                "source": self.source, "fields": list(self.fields)}

    def snapshot(self):
        """Audit record: the asset plus a hash of exactly what was cited."""
        payload = asdict(self)
        payload["content_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return payload


def knowledge_assets(X, supplied):
    """Validate supplied assets and add one ``schema:<column>`` asset per column."""
    assets = []
    for asset in supplied or ():
        item = asset if isinstance(asset, KnowledgeAsset) else KnowledgeAsset(**asset)
        if item.kind == "schema_metadata":
            raise ValueError("schema_metadata assets are generated from the training columns")
        if set(item.fields) - set(X.columns):
            raise ValueError(f"unknown fields in knowledge asset {item.id}")
        assets.append(item)
    for column in X:
        series = X[column]
        content = {"column": column, "dtype": str(series.dtype),
                   "missing_rate": float(series.isna().mean()),
                   "cardinality": int(series.nunique(dropna=True))}
        assets.append(KnowledgeAsset(f"schema:{column}", "schema_metadata", json.dumps(content),
                                     "training schema", fields=(column,)))
    if len({item.id for item in assets}) != len(assets):
        raise ValueError("knowledge asset IDs must be unique, including generated schema IDs")
    return {item.id: item for item in assets}
