"""Manually reviewable disease-to-specialist governance & audit trail workflow (Phase 2).

Supports inspecting disease mappings, proposed specialties, rationale, and verified evidence URLs,
recording reviewer decisions (APPROVED / REJECTED / NEEDS_CLINICAL_REVIEW), changing primary or
secondary specialties safely against ml/taxonomy.py, and keeping an immutable JSONL audit log.

CRITICAL GOVERNANCE RULE: Software administrator approval is an audit-workflow state only and
does NOT constitute qualified medical/clinical validation.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ml.taxonomy import (
    MAPPING_STATUSES,
    REVIEWER_STATUSES,
    is_emergency_label_disallowed,
    validate_specialty,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAPPING_CSV_PATH = PROJECT_ROOT / "data" / "metadata" / "disease_specialist_mapping.csv"
REVIEW_AUDIT_LOG = PROJECT_ROOT / "data" / "metadata" / "mapping_review_audit.jsonl"

REQUIRED_COLUMNS: Tuple[str, ...] = (
    "source_disease_label",
    "normalized_disease_label",
    "proposed_primary_specialty",
    "proposed_secondary_specialty",
    "mapping_status",
    "mapping_rationale",
    "evidence_source",
    "evidence_url",
    "reviewer_status",
    "review_notes",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_disease_mappings(csv_path: Path = MAPPING_CSV_PATH) -> List[Dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Disease mapping artifact not found: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = tuple(reader.fieldnames or ())
        missing = [c for c in REQUIRED_COLUMNS if c not in cols]
        if missing:
            raise ValueError(f"Mapping CSV missing required columns: {missing}")
        return [dict(r) for r in reader]


def save_disease_mappings(rows: List[Dict[str, str]], csv_path: Path = MAPPING_CSV_PATH) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".tmp.csv")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(REQUIRED_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in REQUIRED_COLUMNS})
    tmp_path.replace(csv_path)


def list_mappings(
    mapping_status: str = "",
    reviewer_status: str = "",
    specialty: str = "",
    query: str = "",
    csv_path: Path = MAPPING_CSV_PATH,
) -> List[Dict[str, str]]:
    rows = load_disease_mappings(csv_path)
    out = []
    q = (query or "").strip().lower()
    for r in rows:
        if mapping_status and r.get("mapping_status") != mapping_status:
            continue
        if reviewer_status and r.get("reviewer_status") != reviewer_status:
            continue
        if specialty and specialty not in {
            r.get("proposed_primary_specialty"),
            r.get("proposed_secondary_specialty"),
        }:
            continue
        if q and q not in r.get("source_disease_label", "").lower() and q not in r.get("normalized_disease_label", "").lower():
            continue
        out.append(r)
    return out


def review_mapping(
    source_disease_label: str,
    decision: str,
    reviewer_id: str,
    review_notes: str = "",
    new_primary_specialty: Optional[str] = None,
    new_secondary_specialty: Optional[str] = None,
    csv_path: Path = MAPPING_CSV_PATH,
    audit_log_path: Path = REVIEW_AUDIT_LOG,
) -> Dict[str, Any]:
    """Record a manual review decision for a single Kaggle disease label with strict validation & audit log."""
    decision_norm = (decision or "").strip().upper()
    if decision_norm not in REVIEWER_STATUSES:
        raise ValueError(f"Invalid decision '{decision}'. Allowed: {REVIEWER_STATUSES}")
    if not (reviewer_id or "").strip():
        raise ValueError("reviewer_id is required for audit logging.")

    if new_primary_specialty is not None:
        if is_emergency_label_disallowed(new_primary_specialty) or not validate_specialty(new_primary_specialty):
            raise ValueError(f"Invalid primary specialty: {new_primary_specialty!r}")
    if new_secondary_specialty is not None and new_secondary_specialty != "":
        if is_emergency_label_disallowed(new_secondary_specialty) or not validate_specialty(new_secondary_specialty):
            raise ValueError(f"Invalid secondary specialty: {new_secondary_specialty!r}")

    rows = load_disease_mappings(csv_path)
    target_row = None
    for row in rows:
        if row["source_disease_label"] == source_disease_label:
            target_row = row
            break
    if target_row is None:
        raise KeyError(f"Disease label not found in mapping CSV: {source_disease_label!r}")

    prev_snapshot = dict(target_row)

    if new_primary_specialty is not None:
        target_row["proposed_primary_specialty"] = new_primary_specialty.strip()
    if new_secondary_specialty is not None:
        target_row["proposed_secondary_specialty"] = new_secondary_specialty.strip()

    target_row["reviewer_status"] = decision_norm
    if decision_norm == "APPROVED":
        if target_row["proposed_primary_specialty"] == "Unmapped / Clinical Review Required":
            raise ValueError(
                "Cannot set reviewer_status='APPROVED' while primary specialty is 'Unmapped / Clinical Review Required'. "
                "Assign a valid clinical department first or reject/mark NEEDS_CLINICAL_REVIEW."
            )
        target_row["mapping_status"] = "REVIEWED"
    elif decision_norm == "REJECTED":
        target_row["proposed_primary_specialty"] = "Unmapped / Clinical Review Required"
        target_row["mapping_status"] = "UNMAPPED"
    else:
        target_row["mapping_status"] = "NEEDS_CLINICAL_REVIEW"

    stamp = _utc_now()
    note_prefix = f"[{stamp} | {reviewer_id.strip()} | {decision_norm} | Software Review - Not Clinical Validation]"
    combined_note = f"{note_prefix} {review_notes.strip()}".strip()
    existing_note = (target_row.get("review_notes") or "").strip()
    target_row["review_notes"] = f"{combined_note} || {existing_note}" if existing_note else combined_note

    save_disease_mappings(rows, csv_path)

    audit_entry = {
        "timestamp_utc": stamp,
        "reviewer_id": reviewer_id.strip(),
        "governance_disclaimer": "Software administrator / engineer review decision — NOT qualified clinical validation.",
        "source_disease_label": source_disease_label,
        "decision": decision_norm,
        "previous_primary": prev_snapshot.get("proposed_primary_specialty"),
        "new_primary": target_row.get("proposed_primary_specialty"),
        "previous_secondary": prev_snapshot.get("proposed_secondary_specialty"),
        "new_secondary": target_row.get("proposed_secondary_specialty"),
        "previous_mapping_status": prev_snapshot.get("mapping_status"),
        "new_mapping_status": target_row.get("mapping_status"),
        "review_notes": review_notes.strip(),
    }
    audit_log_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_log_path.open("a", encoding="utf-8") as af:
        af.write(json.dumps(audit_entry) + "\n")

    return {"status": "success", "updated_row": target_row, "audit_entry": audit_entry}


def get_review_summary(csv_path: Path = MAPPING_CSV_PATH) -> Dict[str, Any]:
    rows = load_disease_mappings(csv_path)
    by_mapping: Dict[str, int] = {}
    by_reviewer: Dict[str, int] = {}
    by_specialty: Dict[str, int] = {}
    for r in rows:
        ms = r.get("mapping_status", "UNKNOWN")
        rs = r.get("reviewer_status", "UNKNOWN")
        sp = r.get("proposed_primary_specialty", "UNKNOWN")
        by_mapping[ms] = by_mapping.get(ms, 0) + 1
        by_reviewer[rs] = by_reviewer.get(rs, 0) + 1
        by_specialty[sp] = by_specialty.get(sp, 0) + 1
    return {
        "total_diseases": len(rows),
        "by_mapping_status": by_mapping,
        "by_reviewer_status": by_reviewer,
        "by_primary_specialty": dict(sorted(by_specialty.items(), key=lambda kv: -kv[1])),
    }
