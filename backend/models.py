"""Data provenance categories and schema metadata for MediSense AI."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict

DATA_CATEGORY_VERIFIED = "verified"
DATA_CATEGORY_OPEN_SOURCE = "open_source"
DATA_CATEGORY_USER_ENTERED = "user_entered"
DATA_CATEGORY_SYNTHETIC_DEMO = "synthetic_demo"

VALID_DATA_CATEGORIES = {
    DATA_CATEGORY_VERIFIED,
    DATA_CATEGORY_OPEN_SOURCE,
    DATA_CATEGORY_USER_ENTERED,
    DATA_CATEGORY_SYNTHETIC_DEMO,
}

DATA_CATEGORY_LABELS = {
    DATA_CATEGORY_VERIFIED: "VERIFIED OFFICIAL DATA",
    DATA_CATEGORY_OPEN_SOURCE: "UNVERIFIED DATA (OpenStreetMap ODbL)",
    DATA_CATEGORY_USER_ENTERED: "USER-ENTERED DATA (Local SQLite)",
    DATA_CATEGORY_SYNTHETIC_DEMO: "DEMO DATA (Sample / Simulated)",
}

DATA_CLASSIFICATION_LABELS = {
    "live": "LIVE DATA",
    "cached": "CACHED DATA",
    "demo": "DEMO DATA",
    "unverified": "UNVERIFIED DATA",
    "user_entered": "USER-ENTERED DATA",
    "external_confirmed": "EXTERNAL CONFIRMATION",
}


@dataclass
class ProvenanceMeta:
    data_category: str
    data_source: str
    source_url: str = ""
    is_verified: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["category_label"] = DATA_CATEGORY_LABELS.get(
            self.data_category, "Unclassified"
        )
        return d
