"""MediSense AI — Modular Flask Backend API."""

from __future__ import annotations

import base64
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import wraps
import hashlib
import hmac
import json
import logging
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List
import uuid

from flask import Flask, g, jsonify, request
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

# Ensure project root is importable whether run as `python backend/app.py` or `python -m backend.app`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.db import (
    backup_database,
    get_db_connection,
    initialize_database,
    list_backups,
    log_audit,
    restore_database,
)
from backend.models import (
    DATA_CATEGORY_OPEN_SOURCE,
    DATA_CATEGORY_SYNTHETIC_DEMO,
    DATA_CATEGORY_USER_ENTERED,
    DATA_CATEGORY_VERIFIED,
)
from ml.predict import get_model_metadata, load_model_bundle, predict_triage
from osm_services import (
    compute_osm_route,
    find_osm_places,
    find_osm_places_with_meta,
    geocode_city,
)
from services.assistant_service import generate_assistant_response
from services.directory_service import (
    get_doctor_by_id,
    get_facility_by_id,
    get_facility_doctors_and_departments,
    query_doctors,
    query_facilities,
    resolve_reference_coords,
)
from services.report_parser import (
    analyze_report_text,
    compute_file_hash,
    extract_text_from_report,
    validate_uploaded_file,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("medisense.api")

app = Flask(__name__)
app.config["SECRET_KEY"] = settings.SECRET_KEY
app.config["UPLOAD_FOLDER"] = str(settings.UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = settings.MAX_UPLOAD_BYTES
settings.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
initialize_database()

# In-memory sliding-window rate limiter per client IP
_RATE_BUCKETS: Dict[str, deque] = defaultdict(deque)


@app.before_request
def _enforce_rate_limit():
    if request.path in {"/", "/api/health", "/api/docs"}:
        return None
    ip = request.remote_addr or "local"
    now = time.time()
    bucket = _RATE_BUCKETS[ip]
    while bucket and now - bucket[0] > 60.0:
        bucket.popleft()
    if len(bucket) >= settings.RATE_LIMIT_PER_MIN:
        return jsonify(
            {
                "status": "error",
                "message": "Rate limit exceeded. Please wait a minute before retrying.",
            }
        ), 429
    bucket.append(now)
    return None


@app.after_request
def _apply_cors_and_headers(response):
    origin = request.headers.get("Origin", "")
    if origin and (origin in settings.CORS_ORIGINS or "*" in settings.CORS_ORIGINS):
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Admin-Token"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PATCH, OPTIONS"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.errorhandler(413)
def _handle_large_file(_err):
    return jsonify(
        {
            "status": "error",
            "message": f"Uploaded file exceeds max allowed size ({settings.MAX_UPLOAD_BYTES // (1024*1024)} MB).",
        }
    ), 413


@app.errorhandler(404)
def _handle_not_found(_err):
    return jsonify({"status": "error", "message": "Endpoint not found"}), 404


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def issue_auth_token(payload: Dict[str, Any], ttl_seconds: int = 8 * 3600) -> str:
    now = int(time.time())
    claims = {**payload, "iat": now, "exp": now + ttl_seconds}
    body_b64 = _b64url_encode(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = hmac.new(settings.SECRET_KEY.encode("utf-8"), body_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{body_b64}.{_b64url_encode(sig)}"


def decode_auth_token(token: str) -> Dict[str, Any] | None:
    if not token or "." not in token:
        return None
    try:
        body_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(settings.SECRET_KEY.encode("utf-8"), body_b64.encode("ascii"), hashlib.sha256).digest()
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        claims = json.loads(_b64url_decode(body_b64).decode("utf-8"))
        if int(claims.get("exp", 0)) < int(time.time()):
            return None
        return claims if isinstance(claims, dict) else None
    except Exception:
        return None


def _get_request_identity() -> Dict[str, Any] | None:
    admin_hdr = request.headers.get("X-Admin-Token", "").strip()
    if admin_hdr and hmac.compare_digest(admin_hdr, settings.ADMIN_TOKEN):
        return {
            "sub": "admin_token",
            "role": "admin",
            "full_name": "System Admin",
            "patient_id": None,
            "doctor_id": None,
        }

    auth_hdr = request.headers.get("Authorization", "").strip()
    bearer = ""
    if auth_hdr.lower().startswith("bearer "):
        bearer = auth_hdr[7:].strip()
    elif request.headers.get("X-Auth-Token", "").strip():
        bearer = request.headers.get("X-Auth-Token", "").strip()

    if bearer:
        if hmac.compare_digest(bearer, settings.ADMIN_TOKEN) and not "." in bearer:
            return {
                "sub": "admin_bearer",
                "role": "admin",
                "full_name": "System Admin",
                "patient_id": None,
                "doctor_id": None,
            }
        return decode_auth_token(bearer)
    return None


def _require_roles(*allowed_roles: str):
    allowed = set(allowed_roles)

    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            identity = _get_request_identity()
            if not identity:
                msg = (
                    "Admin authentication required (valid X-Admin-Token header)."
                    if allowed == {"admin"}
                    else "Authentication required. Sign in via /api/auth/login to obtain a Bearer token."
                )
                return jsonify({"status": "error", "message": msg}), 401
            if str(identity.get("role", "")).lower() not in allowed:
                return jsonify(
                    {
                        "status": "error",
                        "message": f"Forbidden: role '{identity.get('role')}' is not authorized for this resource.",
                    }
                ), 403
            g.auth_user = identity
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def _require_admin_token(fn):
    return _require_roles("admin")(fn)


def _parse_int(val: Any, default: int, min_v: int, max_v: int) -> int:
    try:
        parsed = int(val)
        return max(min_v, min(max_v, parsed))
    except (TypeError, ValueError):
        return default


def _parse_float(val: Any) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_appointment_date(raw_date: str):
    """Parse common UI date formats and return datetime.date or None."""
    text = (raw_date or "").strip()
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


# =========================================================
# CORE HEALTH & DOCUMENTATION
# =========================================================

@app.route("/", methods=["GET"])
def home():
    return jsonify(
        {
            "application": "MediSense AI",
            "project": "MediSense AI",
            "message": "MediSense AI Backend is running successfully!",
            "status": "success",
            "port": settings.PORT,
            "docs_url": "/api/docs",
        }
    )


@app.route("/api/health", methods=["GET"])
def health_check():
    db_ok = True
    cached_counts = {"hospitals": 0, "clinics": 0, "pharmacies": 0}
    try:
        conn = get_db_connection()
        conn.execute("SELECT 1").fetchone()
        cached_counts["hospitals"] = conn.execute(
            "SELECT COUNT(*) FROM hospitals WHERE LOWER(facility_type)='hospital' AND data_category='open_source'"
        ).fetchone()[0]
        cached_counts["clinics"] = conn.execute(
            "SELECT COUNT(*) FROM hospitals WHERE LOWER(facility_type)='clinic' AND data_category='open_source'"
        ).fetchone()[0]
        cached_counts["pharmacies"] = conn.execute(
            "SELECT COUNT(*) FROM medical_stores WHERE data_category='open_source'"
        ).fetchone()[0]
        conn.close()
    except Exception:
        db_ok = False
    model_meta = get_model_metadata()
    return jsonify(
        {
            "application": "MediSense AI",
            "project": "MediSense AI",
            "version": "2.1.0",
            "status": "healthy" if db_ok else "degraded",
            "port": settings.PORT,
            "database": "connected" if db_ok else "error",
            "ml_model_loaded": bool(model_meta.get("loaded")),
            "ml_model_version": model_meta.get("model_version"),
            "external_data_provider": {
                "name": "OpenStreetMap Overpass & Nominatim (ODbL 1.0)",
                "status": "live_with_sqlite_cache_fallback",
                "cached_counts": cached_counts,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    ), 200 if db_ok else 503


@app.route("/api/docs", methods=["GET"])
def api_docs():
    """Structured API documentation describing endpoints, parameters, and data provenance."""
    return jsonify(
        {
            "openapi": "3.0.3",
            "info": {
                "title": "MediSense AI Healthcare Technology API",
                "version": "2.0.0",
                "description": (
                    "Modular Flask API separating real open-source OSM listings, "
                    "verified helplines, user-entered records, and synthetic demo profiles."
                ),
            },
            "endpoints": [
                {"method": "GET", "path": "/api/health", "summary": "API, DB, and ML model health check"},
                {"method": "POST", "path": "/api/patient-info", "summary": "Create patient record"},
                {"method": "GET", "path": "/api/patients", "summary": "List patient IDs & display labels (for clinician portal)"},
                {"method": "POST", "path": "/api/patient", "summary": "Save patient symptom assessment & run ML screening"},
                {"method": "POST", "path": "/api/lab-report", "summary": "Upload lab report (legacy compatible)"},
                {"method": "POST", "path": "/api/lab-report/analyze", "summary": "Upload, extract text/OCR, and parse biomarkers"},
                {"method": "GET", "path": "/api/reports", "summary": "List stored lab reports"},
                {"method": "POST", "path": "/api/ml/predict", "summary": "Run trained ML specialist triage + confidence gating"},
                {"method": "GET", "path": "/api/ml/model-info", "summary": "Model version, training dataset license, and evaluation metrics"},
                {"method": "GET", "path": "/api/ml/symptoms", "summary": "Supported ML symptom vocabulary"},
                {"method": "POST", "path": "/api/assistant/chat", "summary": "Safety-guarded AI health education & triage assistant"},
                {"method": "GET", "path": "/api/hospitals", "summary": "List/filter hospitals (supports city, department, pagination)"},
                {"method": "GET", "path": "/api/hospitals/{id}", "summary": "Hospital detail by ID"},
                {"method": "GET", "path": "/api/clinics", "summary": "List/filter clinics"},
                {"method": "GET", "path": "/api/pharmacies", "summary": "List/filter pharmacies / medical stores"},
                {"method": "GET", "path": "/api/doctors", "summary": "List/filter doctors (clearly labeled verified vs synthetic_demo)"},
                {"method": "GET", "path": "/api/doctors/{id}", "summary": "Doctor detail by ID"},
                {"method": "GET", "path": "/api/facilities/{id}/doctors", "summary": "Associated doctors (if verified) plus facility departments & demo fallback"},
                {"method": "GET", "path": "/api/health-facilities/search", "summary": "Unified facility search with sorting & pagination"},
                {"method": "GET", "path": "/api/health-facilities/nearby", "summary": "Live/cached OSM nearby facilities by city or lat/lon"},
                {"method": "GET", "path": "/api/health-facilities/top-rated", "summary": "Top-rated facilities only when verified rating data exists"},
                {"method": "GET", "path": "/api/locations/geocode", "summary": "Geocode city or starting address via OpenStreetMap Nominatim"},
                {"method": "GET", "path": "/api/routes/directions", "summary": "Live OSRM road distance, duration, and GeoJSON polyline (driving/walking)"},
                {"method": "GET/POST", "path": "/api/appointments", "summary": "Manage patient appointment demo requests with facility snapshots"},
                {"method": "PATCH", "path": "/api/appointments/{id}", "summary": "Update appointment booking status (Approve, Complete, Cancel)"},
                {"method": "GET/POST", "path": "/api/followups", "summary": "Manage clinician follow-up notes"},
                {"method": "GET/POST", "path": "/api/reminders", "summary": "Manage patient health reminders"},
                {"method": "GET", "path": "/api/emergency-contacts", "summary": "Public emergency helplines"},
                {"method": "GET", "path": "/api/admin/analytics", "summary": "Aggregated facility counts, data breakdown, and model telemetry"},
                {"method": "GET", "path": "/api/admin/audit-logs", "summary": "Recent database audit log entries"},
                {"method": "POST", "path": "/api/admin/backup", "summary": "Create timestamped SQLite backup"},
            ],
        }
    ), 200


# =========================================================
# AUTHENTICATION & SESSION IDENTITY (HMAC BEARER TOKENS)
# =========================================================


@app.route("/api/auth/register", methods=["POST"])
def auth_register():
    data = request.get_json(silent=True) or {}
    full_name = str(data.get("full_name", "")).strip()[:100]
    email = str(data.get("email", "")).strip().lower()[:120]
    password = str(data.get("password") or "")
    requested_role = str(data.get("role", "patient")).strip().lower()

    if requested_role == "admin":
        return jsonify({"status": "error", "message": "Administrator accounts cannot be self-registered."}), 403
    if requested_role not in {"patient", "doctor"}:
        return jsonify({"status": "error", "message": "Role must be patient or doctor."}), 400
    if not full_name or not email or "@" not in email:
        return jsonify({"status": "error", "message": "Valid full_name and email are required."}), 400
    if len(password) < 6:
        return jsonify({"status": "error", "message": "Password must be at least 6 characters."}), 400

    conn = get_db_connection()
    try:
        if conn.execute("SELECT id FROM auth_accounts WHERE email = ?", (email,)).fetchone():
            return jsonify({"status": "error", "message": "An account with this email already exists."}), 409

        pw_hash = generate_password_hash(password)
        acur = conn.execute(
            """
            INSERT INTO auth_accounts
                (email, password_hash, role, full_name, patient_id, doctor_id, is_active, is_demo_account)
            VALUES (?, ?, ?, ?, NULL, NULL, 1, 0)
            """,
            (email, pw_hash, requested_role, full_name),
        )
        account_id = acur.lastrowid
        conn.commit()

        token = issue_auth_token({
            "sub": f"acct:{account_id}",
            "email": email,
            "role": requested_role,
            "full_name": full_name,
            "patient_id": None,
            "doctor_id": None,
        })

        log_audit("auth_api", "REGISTER_ACCOUNT", "auth_accounts", str(account_id), {"role": requested_role})

        return jsonify({
            "status": "success",
            "access_token": token,
            "role": requested_role,
            "full_name": full_name,
            "patient_id": None,
            "doctor_id": None,
            "profile_complete": requested_role != "patient",
            "email": email,
        }), 201

    except sqlite3.Error:
        conn.rollback()
        logger.exception("Database error in auth_register")
        return jsonify({"status": "error", "message": "Database error during registration"}), 500
    finally:
        conn.close()



@app.route("/api/auth/login", methods=["POST"])
def auth_login():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()[:120]
    password = str(data.get("password") or "")
    requested_role = str(data.get("requested_role") or "").strip().lower()

    if not email or not password:
        return jsonify({"status": "error", "message": "Email and password are required."}), 400

    conn = get_db_connection()
    try:
        acct = conn.execute(
            "SELECT * FROM auth_accounts WHERE email = ? AND is_active = 1",
            (email,),
        ).fetchone()

        if not acct or not check_password_hash(acct["password_hash"], password):
            return jsonify({"status": "error", "message": "Invalid email or password."}), 401

        true_role = str(acct["role"]).lower()
        if requested_role and requested_role != true_role:
            return jsonify({
                "status": "error",
                "message": f"Role mismatch: this account is authorized as '{true_role}', not '{requested_role}'.",
            }), 403

        profile_complete = true_role != "patient" or bool(acct["patient_id"])

        token = issue_auth_token({
            "sub": f"acct:{acct['id']}",
            "email": acct["email"],
            "role": true_role,
            "full_name": acct["full_name"],
            "patient_id": acct["patient_id"],
            "doctor_id": acct["doctor_id"],
        })

        log_audit("auth_api", "LOGIN_SUCCESS", "auth_accounts", str(acct["id"]), {"role": true_role})

        return jsonify({
            "status": "success",
            "access_token": token,
            "role": true_role,
            "full_name": acct["full_name"],
            "patient_id": acct["patient_id"],
            "doctor_id": acct["doctor_id"],
            "email": acct["email"],
            "is_demo_account": bool(acct["is_demo_account"]),
            "profile_complete": profile_complete,
        }), 200
    finally:
        conn.close()



@app.route("/api/auth/complete-profile", methods=["POST"])
@_require_roles("patient")
def auth_complete_profile():
    auth = g.auth_user
    subject = str(auth.get("sub") or "")

    if not subject.startswith("acct:"):
        return jsonify({"status": "error", "message": "A registered patient account is required."}), 403

    try:
        account_id = int(subject.split(":", 1)[1])
    except (TypeError, ValueError):
        return jsonify({"status": "error", "message": "Invalid account identity."}), 401

    data = request.get_json(silent=True) or {}
    raw_age = data.get("age")

    if raw_age is None or isinstance(raw_age, bool):
        return jsonify({"status": "error", "message": "Age is required to complete your profile."}), 400

    try:
        age = int(raw_age)
    except (TypeError, ValueError):
        return jsonify({"status": "error", "message": "Age must be a valid whole number."}), 400

    if age < 1 or age > 120:
        return jsonify({"status": "error", "message": "Age must be between 1 and 120."}), 400

    gender = str(data.get("gender") or "").strip()[:30] or None

    conn = get_db_connection()
    try:
        conn.execute("BEGIN IMMEDIATE")

        acct = conn.execute(
            """
            SELECT id, email, role, full_name, patient_id, doctor_id, is_active
            FROM auth_accounts WHERE id = ?
            """,
            (account_id,),
        ).fetchone()

        if not acct or not acct["is_active"] or acct["role"] != "patient":
            conn.rollback()
            return jsonify({"status": "error", "message": "Active patient account not found."}), 403

        if acct["patient_id"]:
            patient = conn.execute(
                "SELECT id, record_uid FROM patients WHERE id = ?",
                (acct["patient_id"],),
            ).fetchone()

            if not patient:
                conn.rollback()
                return jsonify({"status": "error", "message": "Linked patient record could not be found."}), 409

            patient_id = patient["id"]
            record_uid = patient["record_uid"]
        else:
            record_uid = f"PAT-{uuid.uuid4().hex[:8].upper()}"

            patient_cursor = conn.execute(
                """
                INSERT INTO patients (
                    record_uid, full_name, age, gender, medical_history,
                    current_medications, data_category, data_source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record_uid,
                    acct["full_name"],
                    age,
                    gender,
                    json.dumps([]),
                    json.dumps([]),
                    DATA_CATEGORY_USER_ENTERED,
                    "Patient Profile Setup",
                ),
            )
            patient_id = patient_cursor.lastrowid

            conn.execute(
                "UPDATE auth_accounts SET patient_id = ? WHERE id = ? AND patient_id IS NULL",
                (patient_id, account_id),
            )

        conn.commit()

        new_token = issue_auth_token({
            "sub": f"acct:{account_id}",
            "email": acct["email"],
            "role": "patient",
            "full_name": acct["full_name"],
            "patient_id": patient_id,
            "doctor_id": acct["doctor_id"],
        })

        log_audit("auth_api", "COMPLETE_PATIENT_PROFILE", "patients", str(patient_id))

        return jsonify({
            "status": "success",
            "message": "Patient profile completed successfully.",
            "access_token": new_token,
            "patient_id": patient_id,
            "record_uid": record_uid,
            "profile_complete": True,
        }), 200

    except sqlite3.Error:
        conn.rollback()
        logger.exception("Database error in auth_complete_profile")
        return jsonify({"status": "error", "message": "Database error while completing profile."}), 500
    finally:
        conn.close()


@app.route("/api/auth/me", methods=["GET"])
def auth_me():
    ident = _get_request_identity()
    if not ident:
        return jsonify({"status": "error", "message": "Authentication required."}), 401
    return jsonify({"status": "success", "user": ident}), 200


# =========================================================
# PATIENT & SYMPTOM ASSESSMENT ENDPOINTS (LEGACY-COMPATIBLE)
# =========================================================

@app.route("/api/patient-info", methods=["POST"])
@_require_roles("doctor", "admin")
def patient_info():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"status": "error", "message": "No patient information received"}), 400

    age = data.get("age")
    if age is None:
        return jsonify({"status": "error", "message": "Age is required"}), 400
    try:
        age = int(age)
    except (ValueError, TypeError):
        return jsonify({"status": "error", "message": "Age must be a valid number"}), 400
    if age < 0 or age > 120:
        return jsonify({"status": "error", "message": "Please provide a valid age (0–120)"}), 400

    full_name = str(data.get("full_name", "Patient User")).strip()[:100]
    gender = str(data.get("gender") or "").strip()[:30]
    medical_history = data.get("medical_history", [])
    current_medications = data.get("current_medications", [])
    uid = f"PAT-{uuid.uuid4().hex[:8].upper()}"

    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO patients (
                record_uid, full_name, age, gender, medical_history,
                current_medications, data_category, data_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                full_name,
                age,
                gender,
                json.dumps(medical_history),
                json.dumps(current_medications),
                DATA_CATEGORY_USER_ENTERED,
                "Patient API Registration",
            ),
        )
        conn.commit()
        patient_id = cur.lastrowid
        log_audit("patient_api", "CREATE_PATIENT", "patients", str(patient_id), {"age": age})
        return jsonify(
            {
                "status": "success",
                "message": "Patient information saved successfully",
                "patient_id": patient_id,
                "record_uid": uid,
                "patient_info": {
                    "full_name": full_name,
                    "age": age,
                    "gender": gender,
                    "medical_history": medical_history,
                    "current_medications": current_medications,
                },
            }
        ), 200
    except sqlite3.Error:
        logger.exception("Database error in patient_info")
        return jsonify({"status": "error", "message": "Database error while saving patient information"}), 500
    finally:
        conn.close()


@app.route("/api/patients", methods=["GET"])
@_require_roles("doctor", "admin")
def list_patients_endpoint():
    caller_role = g.auth_user["role"]
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT id, record_uid, full_name, age, gender, data_category, created_at FROM patients ORDER BY id ASC LIMIT 50"
        ).fetchall()
        return jsonify(
            {
                "status": "success",
                "patients": [
                    {
                        "id": r["id"],
                        "record_uid": r["record_uid"] or f"PAT-{r['id']}",
                        "full_name": (
                            f"Patient #{r['id']} (PII Masked)"
                            if caller_role == "admin"
                            else (r["full_name"] or f"Patient #{r['id']}")
                        ),
                        "age": r["age"],
                        "gender": r["gender"] or "",
                        "data_category": r["data_category"] or DATA_CATEGORY_USER_ENTERED,
                    }
                    for r in rows
                ],
            }
        ), 200
    finally:
        conn.close()


@app.route("/api/patients/<int:patient_id>", methods=["GET", "PATCH"])
@_require_roles("patient", "doctor", "admin")
def patient_profile_endpoint(patient_id: int):
    auth = g.auth_user
    if auth["role"] == "patient" and auth.get("patient_id") != patient_id:
        return jsonify({"status": "error", "message": "Forbidden: cannot access another patient's profile."}), 403
    if request.method == "PATCH" and auth["role"] not in {"patient", "admin"}:
        return jsonify({"status": "error", "message": "Forbidden: only the patient owner or admin can update profile."}), 403
    conn = get_db_connection()
    try:
        if request.method == "GET":
            row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
            if not row:
                return jsonify({"status": "error", "message": "Patient not found"}), 404
            return jsonify(
                {
                    "status": "success",
                    "patient": {
                        "id": row["id"],
                        "record_uid": row["record_uid"],
                        "full_name": row["full_name"] or "Patient",
                        "age": row["age"],
                        "gender": row["gender"] or "Female",
                        "medical_history": json.loads(row["medical_history"]) if row["medical_history"] else [],
                        "current_medications": json.loads(row["current_medications"]) if row["current_medications"] else [],
                        "data_category": row["data_category"] or DATA_CATEGORY_USER_ENTERED,
                    },
                }
            ), 200

        data = request.get_json(silent=True) or {}
        try:
            age = int(data.get("age", 20))
        except (TypeError, ValueError):
            return jsonify({"status": "error", "message": "Invalid age"}), 400
        if age < 0 or age > 120:
            return jsonify({"status": "error", "message": "Age must be between 0 and 120"}), 400

        full_name = str(data.get("full_name", "Patient")).strip()[:100]
        gender = str(data.get("gender", "Female")).strip()[:30]
        med_hist = data.get("medical_history", [])
        meds = data.get("current_medications", [])
        cur = conn.execute(
            """
            UPDATE patients
            SET full_name = ?, age = ?, gender = ?, medical_history = ?,
                current_medications = ?, data_category = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (full_name, age, gender, json.dumps(med_hist), json.dumps(meds), DATA_CATEGORY_USER_ENTERED, patient_id),
        )
        conn.commit()
        if cur.rowcount == 0:
            return jsonify({"status": "error", "message": "Patient not found"}), 404
        log_audit("patient_api", "UPDATE_PROFILE", "patients", str(patient_id))
        return jsonify({"status": "success", "patient_id": patient_id}), 200
    finally:
        conn.close()


@app.route("/api/patient", methods=["POST"])
@_require_roles("patient", "doctor", "admin")
def patient_input():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"status": "error", "message": "No patient data received"}), 400

    auth = g.auth_user
    symptoms = data.get("symptoms", [])
    patient_id = data.get("patient_id")
    if auth["role"] == "patient":
        if not auth.get("patient_id"):
            return jsonify({
                "status": "error",
                "code": "PROFILE_INCOMPLETE",
                "message": "Complete your patient profile before submitting an assessment.",
            }), 409

        if patient_id is not None:
            try:
                requested_patient_id = int(patient_id)
            except (TypeError, ValueError):
                return jsonify({"status": "error", "message": "Invalid patient ID."}), 400

            if requested_patient_id != int(auth["patient_id"]):
                return jsonify({"status": "error", "message": "Forbidden: cannot submit assessments for another patient."}), 403

        patient_id = auth["patient_id"]
    if not symptoms:
        return jsonify({"status": "error", "message": "Please provide symptoms"}), 400
    if not isinstance(symptoms, list):
        return jsonify({"status": "error", "message": "Symptoms must be a list"}), 400
    if not patient_id:
        return jsonify({"status": "error", "message": "Patient ID is required"}), 400

    duration = str(data.get("duration") or "")[:60]
    severity = data.get("severity")
    if severity is not None:
        try:
            severity = max(1, min(10, int(severity)))
        except (TypeError, ValueError):
            severity = None
    notes = str(data.get("notes") or "")[:500]
    raw_age = data.get("age")
    age_val = None
    if raw_age is not None and str(raw_age).strip() != "":
        try:
            age_val = int(raw_age)
            if age_val < 1 or age_val > 120:
                return jsonify({"status": "error", "message": "Age must be between 1 and 120"}), 400
        except (TypeError, ValueError):
            return jsonify({"status": "error", "message": "Age must be a valid integer"}), 400
    gender_val = str(data.get("gender") or "").strip()[:30]
    feeling_val = str(data.get("feeling") or "").strip()[:80]
    baseline_val = str(data.get("baseline_conditions") or "").strip()[:500]
    red_flag_val = str(data.get("red_flag_check") or "").strip()[:120]
    client_request_id = str(data.get("client_request_id") or "").strip()[:64] or None
    uid = f"SYM-{uuid.uuid4().hex[:8].upper()}"

    conn = get_db_connection()
    try:
        cur = conn.cursor()
        patient = cur.execute("SELECT id FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if not patient:
            return jsonify({"status": "error", "message": "Patient not found"}), 404

        if client_request_id:
            existing_req = cur.execute(
                "SELECT id, record_uid, created_at FROM symptom_records WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
            if existing_req:
                triage_existing = predict_triage(
                    [str(s) for s in symptoms],
                    severity=severity,
                    duration=duration,
                    red_flag_check=red_flag_val,
                )
                return jsonify(
                    {
                        "status": "success",
                        "duplicate_prevented": True,
                        "message": "Duplicate submission prevented; returning previously saved assessment.",
                        "patient_id": patient_id,
                        "symptom_record_id": existing_req["id"],
                        "record_uid": existing_req["record_uid"],
                        "symptoms": symptoms,
                        "triage": triage_existing,
                    }
                ), 200

        triage = predict_triage(
            [str(s) for s in symptoms],
            severity=severity,
            duration=duration,
            red_flag_check=red_flag_val,
        )
        if triage.get("status") == "unavailable":
            return jsonify(
                {
                    "status": "error",
                    "message": triage.get("message", "ML triage model is currently unavailable."),
                }
            ), 503

        cur.execute(
            """
            INSERT INTO symptom_records (
                record_uid, patient_id, symptoms, duration, severity, notes,
                age, gender, feeling, baseline_conditions, red_flag_check, client_request_id,
                data_category, data_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                patient_id,
                json.dumps(symptoms),
                duration,
                severity,
                notes,
                age_val,
                gender_val,
                feeling_val,
                baseline_val,
                red_flag_val,
                client_request_id,
                DATA_CATEGORY_USER_ENTERED,
                "Health Assessment Form",
            ),
        )
        conn.commit()
        symptom_record_id = cur.lastrowid

        if triage.get("status") in {"success", "insufficient_input"}:
            top_cond = (
                triage["top_conditions"][0]["condition"]
                if triage.get("top_conditions")
                else "Insufficient symptom signal"
            )
            cur.execute(
                """
                INSERT INTO predictions (
                    record_uid, patient_id, symptom_record_id, predicted_condition,
                    recommended_specialist, confidence_score, confidence_justified,
                    model_version, model_type, top_predictions_json, disclaimer
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"PRD-{uuid.uuid4().hex[:8].upper()}",
                    patient_id,
                    symptom_record_id,
                    top_cond,
                    triage.get("recommended_specialist"),
                    triage.get("confidence_score"),
                    1 if triage.get("confidence_justified") else 0,
                    triage.get("model_version"),
                    triage.get("model_type", "trained_ml_model"),
                    json.dumps(triage.get("top_conditions", [])),
                    triage.get("disclaimer"),
                ),
            )
            conn.commit()

        log_audit("patient_api", "CREATE_ASSESSMENT", "symptom_records", str(symptom_record_id))
        return jsonify(
            {
                "status": "success",
                "message": "Symptoms saved successfully",
                "patient_id": patient_id,
                "symptom_record_id": symptom_record_id,
                "record_uid": uid,
                "symptoms": symptoms,
                "triage": triage,
            }
        ), 200
    except sqlite3.Error:
        logger.exception("Database error in patient_input")
        return jsonify({"status": "error", "message": "Database error while saving symptoms"}), 500
    finally:
        conn.close()


@app.route("/api/assessments", methods=["GET"])
@_require_roles("patient", "doctor", "admin")
def get_assessments():
    auth = g.auth_user
    req_pid = request.args.get("patient_id")
    if auth["role"] == "patient":
        if req_pid is not None and str(req_pid).strip() != "" and _parse_int(req_pid, -1, 1, 100000) != int(auth["patient_id"]):
            return jsonify({"status": "error", "message": "Forbidden: cannot access another patient's assessments."}), 403
        patient_id = int(auth["patient_id"])
    else:
        patient_id = _parse_int(req_pid, 1, 1, 100000)
    conn = get_db_connection()
    try:
        rows = conn.execute(
            """
            SELECT s.id, s.record_uid, s.symptoms, s.duration, s.severity, s.notes,
                   s.baseline_conditions, s.data_category, s.created_at,
                   p.predicted_condition, p.recommended_specialist,
                   p.confidence_score, p.confidence_justified
            FROM symptom_records s
            LEFT JOIN predictions p ON p.id = COALESCE(
                (
                    SELECT MAX(p1.id) FROM predictions p1
                    WHERE p1.symptom_record_id = s.id
                ),
                (
                    SELECT MIN(p2.id) FROM predictions p2
                    WHERE p2.patient_id = s.patient_id
                      AND p2.symptom_record_id IS NULL
                      AND p2.created_at >= s.created_at
                )
            )
            WHERE s.patient_id = ?
            ORDER BY s.id DESC LIMIT 50
            """,
            (patient_id,),
        ).fetchall()
        items = []
        for r in rows:
            items.append(
                {
                    "id": r["id"],
                    "record_uid": r["record_uid"],
                    "symptoms": json.loads(r["symptoms"]) if r["symptoms"] else [],
                    "duration": r["duration"] or "",
                    "severity": r["severity"],
                    "notes": r["notes"] or "",
                    "baseline_conditions": r["baseline_conditions"] or "",
                    "recommended_specialist": r["recommended_specialist"] or "Pending Review",
                    "predicted_condition": r["predicted_condition"] or "",
                    "confidence_score": r["confidence_score"],
                    "confidence_justified": bool(r["confidence_justified"]),
                    "data_category": r["data_category"] or DATA_CATEGORY_USER_ENTERED,
                    "created_at": r["created_at"],
                }
            )
        return jsonify({"status": "success", "count": len(items), "assessments": items}), 200
    finally:
        conn.close()


# =========================================================
# LAB REPORT UPLOAD & ANALYSIS
# =========================================================

def _save_and_analyze_report(patient_id: int, file_storage, title: str, category: str, lab_name: str):
    file_bytes = file_storage.read()
    ok, msg, _ext = validate_uploaded_file(file_storage.filename, file_bytes)
    if not ok:
        return None, (jsonify({"status": "error", "message": msg}), 400)

    conn = get_db_connection()
    try:
        patient = conn.execute("SELECT id FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if not patient:
            return None, (jsonify({"status": "error", "message": "Patient not found"}), 404)

        file_hash = compute_file_hash(file_bytes)
        dup = conn.execute(
            "SELECT id, filename FROM lab_reports WHERE patient_id = ? AND file_hash = ?",
            (patient_id, file_hash),
        ).fetchone()
        if dup:
            return None, (
                jsonify(
                    {
                        "status": "error",
                        "message": f"Duplicate report detected (already uploaded as '{dup['filename']}', ID {dup['id']}).",
                    }
                ),
                409,
            )

        safe_name = f"{uuid.uuid4().hex[:8]}_{secure_filename(file_storage.filename)}"
        dst_path = (settings.UPLOAD_FOLDER / safe_name).resolve()
        if dst_path.parent != settings.UPLOAD_FOLDER.resolve():
            return None, (jsonify({"status": "error", "message": "Invalid upload filename"}), 400)
        dst_path.write_bytes(file_bytes)

        extraction = extract_text_from_report(file_storage.filename, file_bytes)
        analysis = analyze_report_text(extraction.get("extracted_text", ""))
        uid = f"RPT-{uuid.uuid4().hex[:6].upper()}"

        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO lab_reports (
                record_uid, patient_id, title, category, lab_name, filename, file_path,
                file_hash, extracted_text, parsed_biomarkers, missing_fields,
                extraction_method, status, clinician_notes, data_category, data_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                patient_id,
                title or file_storage.filename,
                category or "General",
                lab_name or "Uploaded Lab",
                file_storage.filename,
                str(dst_path),
                file_hash,
                extraction.get("extracted_text", ""),
                json.dumps(analysis.get("biomarkers", [])),
                json.dumps(analysis.get("missing_information", [])),
                extraction.get("extraction_method", ""),
                "Analyzed" if analysis.get("biomarkers") else "Uploaded (Needs Review)",
                analysis.get("summary", ""),
                DATA_CATEGORY_USER_ENTERED,
                "User Report Upload",
            ),
        )
        conn.commit()
        report_id = cur.lastrowid
        log_audit("patient_api", "UPLOAD_LAB_REPORT", "lab_reports", str(report_id), {"filename": file_storage.filename})

        return {
            "report_id": report_id,
            "record_uid": uid,
            "patient_id": patient_id,
            "filename": file_storage.filename,
            "extraction": extraction,
            "analysis": analysis,
        }, None
    finally:
        conn.close()


@app.route("/api/lab-report", methods=["POST"])
@_require_roles("patient", "doctor", "admin")
def upload_lab_report():
    if "report" not in request.files:
        return jsonify({"status": "error", "message": "No report file received"}), 400
    file = request.files["report"]
    if not file.filename:
        return jsonify({"status": "error", "message": "Please select a file"}), 400
    patient_id = request.form.get("patient_id")
    if not patient_id and g.auth_user["role"] == "patient":
        patient_id = g.auth_user["patient_id"]
    if not patient_id:
        return jsonify({"status": "error", "message": "Patient ID is required"}), 400
    try:
        patient_id_int = int(patient_id)
    except (ValueError, TypeError):
        return jsonify({"status": "error", "message": "Invalid patient ID"}), 400
    if g.auth_user["role"] == "patient" and patient_id_int != int(g.auth_user["patient_id"]):
        return jsonify({"status": "error", "message": "Forbidden: cannot upload reports to another patient's vault."}), 403

    res, err = _save_and_analyze_report(
        patient_id_int,
        file,
        request.form.get("title", "").strip(),
        request.form.get("category", "General").strip(),
        request.form.get("lab_name", "Uploaded Lab").strip(),
    )
    if err:
        return err
    return jsonify(
        {
            "status": "success",
            "message": "Lab report uploaded and linked successfully",
            **res,
        }
    ), 200


@app.route("/api/lab-report/analyze", methods=["POST"])
def analyze_lab_report_endpoint():
    if "report" not in request.files:
        # Allow analyzing pasted/edited text directly as JSON
        data = request.get_json(silent=True) or {}
        if data.get("text"):
            return jsonify(
                {
                    "status": "success",
                    "analysis": analyze_report_text(str(data["text"])),
                }
            ), 200
        return jsonify({"status": "error", "message": "Provide a 'report' file or JSON 'text'"}), 400

    auth = _get_request_identity()
    if not auth or auth["role"] not in {"patient", "doctor", "admin"}:
        return jsonify({"status": "error", "message": "Authentication required to upload and persist lab reports."}), 401

    file = request.files["report"]
    req_pid = request.form.get("patient_id")
    if auth["role"] == "patient":
        if req_pid is not None and str(req_pid).strip() != "" and _parse_int(req_pid, -1, 1, 100000) != int(auth["patient_id"]):
            return jsonify({"status": "error", "message": "Forbidden: cannot upload lab reports for another patient."}), 403
        patient_id = int(auth["patient_id"])
    else:
        patient_id = _parse_int(req_pid, 1, 1, 100000)
    res, err = _save_and_analyze_report(
        patient_id,
        file,
        request.form.get("title", "").strip(),
        request.form.get("category", "General").strip(),
        request.form.get("lab_name", "Uploaded Lab").strip(),
    )
    if err:
        return err
    return jsonify({"status": "success", **res}), 200


@app.route("/api/reports", methods=["GET"])
@_require_roles("patient", "doctor", "admin")
def list_reports():
    auth = g.auth_user
    patient_id = request.args.get("patient_id")
    if auth["role"] == "patient":
        if patient_id is not None and str(patient_id).strip() != "" and _parse_int(patient_id, -1, 1, 100000) != int(auth["patient_id"]):
            return jsonify({"status": "error", "message": "Forbidden: cannot access another patient's lab reports."}), 403
        patient_id = str(auth["patient_id"])
    include_text = request.args.get("include_text", "0") == "1"
    conn = get_db_connection()
    try:
        q = "SELECT * FROM lab_reports WHERE 1=1"
        params: List[Any] = []
        if patient_id:
            q += " AND patient_id = ?"
            params.append(_parse_int(patient_id, 1, 1, 100000))
        q += " ORDER BY id DESC LIMIT 100"
        rows = conn.execute(q, params).fetchall()
        reports = [
            {
                "id": r["id"],
                "record_uid": r["record_uid"] or f"RPT-{r['id']}",
                "patient_id": r["patient_id"],
                "title": r["title"] or r["filename"],
                "category": r["category"] or "General",
                "lab": r["lab_name"] or "Uploaded Lab",
                "filename": r["filename"],
                "status": r["status"] or "Uploaded",
                "summary": r["clinician_notes"] or "",
                "extracted_text": (r["extracted_text"] or "") if include_text else "",
                "biomarkers": json.loads(r["parsed_biomarkers"]) if r["parsed_biomarkers"] else [],
                "missing_fields": json.loads(r["missing_fields"]) if r["missing_fields"] else [],
                "extraction_method": r["extraction_method"] or "",
                "data_category": r["data_category"] or DATA_CATEGORY_USER_ENTERED,
                "uploaded_at": r["uploaded_at"],
            }
            for r in rows
        ]
        return jsonify({"status": "success", "count": len(reports), "reports": reports}), 200
    finally:
        conn.close()


@app.route("/api/reports/<int:report_id>", methods=["PATCH"])
@_require_roles("patient", "doctor", "admin")
def update_report_review(report_id: int):
    auth = g.auth_user
    data = request.get_json(silent=True) or {}
    status = str(data.get("status", "Doctor Reviewed")).strip()[:60]
    notes = str(data.get("notes", "")).strip()[:1000]
    conn = get_db_connection()
    try:
        rpt_row = conn.execute("SELECT id, patient_id FROM lab_reports WHERE id = ?", (report_id,)).fetchone()
        if not rpt_row:
            return jsonify({"status": "error", "message": "Report not found"}), 404
        if auth["role"] == "patient":
            if int(rpt_row["patient_id"] or 0) != int(auth["patient_id"]):
                return jsonify({"status": "error", "message": "Forbidden: cannot modify another patient's report."}), 403
            if status == "Doctor Reviewed":
                return jsonify({"status": "error", "message": "Forbidden: only clinicians can mark a report 'Doctor Reviewed'."}), 403
        set_parts = ["status = ?", "clinician_notes = ?"]
        params: List[Any] = [status, notes]
        if "extracted_text" in data and data["extracted_text"] is not None:
            set_parts.append("extracted_text = ?")
            params.append(str(data["extracted_text"])[:50000])
        if "biomarkers" in data and isinstance(data["biomarkers"], list):
            set_parts.append("parsed_biomarkers = ?")
            params.append(json.dumps(data["biomarkers"]))
        if "missing_fields" in data and isinstance(data["missing_fields"], list):
            set_parts.append("missing_fields = ?")
            params.append(json.dumps(data["missing_fields"]))
        params.append(report_id)
        cur = conn.execute(
            f"UPDATE lab_reports SET {', '.join(set_parts)} WHERE id = ?",
            params,
        )
        conn.commit()
        if cur.rowcount == 0:
            return jsonify({"status": "error", "message": "Report not found"}), 404
        log_audit("doctor_portal", "REVIEW_REPORT", "lab_reports", str(report_id), {"status": status})
        return jsonify({"status": "success", "report_id": report_id, "new_status": status}), 200
    finally:
        conn.close()


# =========================================================
# ML & AI ASSISTANT ENDPOINTS
# =========================================================

@app.route("/api/ml/model-info", methods=["GET"])
def ml_model_info():
    meta = get_model_metadata()
    return jsonify({"status": "success", **meta}), 200


@app.route("/api/ml/symptoms", methods=["GET"])
def ml_symptoms_catalog():
    bundle = load_model_bundle()
    if bundle is None:
        return jsonify(
            {
                "status": "unavailable",
                "message": "Trained ML model artifact not found; symptom vocabulary unavailable.",
                "symptoms": [],
            }
        ), 503
    raw_cols = list(bundle.get("symptom_cols") or [])
    items = [
        {"code": col, "label": col.replace("_", " ").title()}
        for col in raw_cols
    ]
    return jsonify({"status": "success", "count": len(items), "symptoms": items}), 200


@app.route("/api/ml/predict", methods=["POST"])
def ml_predict_endpoint():
    data = request.get_json(silent=True) or {}
    symptoms = data.get("symptoms")
    if not symptoms or not isinstance(symptoms, list):
        return jsonify(
            {"status": "error", "message": "'symptoms' must be a non-empty list of strings"}
        ), 400
    severity = data.get("severity")
    duration = data.get("duration")
    red_flag_check = data.get("red_flag_check")
    result = predict_triage(
        [str(s) for s in symptoms],
        severity=severity,
        duration=duration,
        red_flag_check=red_flag_check,
    )
    return jsonify(result), 200 if result.get("status") != "unavailable" else 503


@app.route("/api/assistant/chat", methods=["POST"])
def assistant_chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    region = str(data.get("region", "Head & Neck")).strip()
    if not message:
        return jsonify({"status": "error", "message": "Message cannot be empty"}), 400
    reports = data.get("recent_reports")
    reply_obj = generate_assistant_response(message, region=region, recent_reports=reports)
    return jsonify({"status": "success", **reply_obj}), 200


# =========================================================
# DOCTOR & HOSPITAL DIRECTORY API
# =========================================================

def _facility_list_response(expected_type: str | None, endpoint_label: str):
    name_q = request.args.get("q", request.args.get("name", "")).strip()
    city = request.args.get("city", "").strip()
    dept = request.args.get("department", request.args.get("specialty", "")).strip()
    area = request.args.get("area", "").strip()
    if area and not name_q:
        name_q = area
    data_cat = request.args.get("data_category", "").strip()
    sort_by = request.args.get("sort", "distance").strip()
    page = _parse_int(request.args.get("page"), 1, 1, 1000)
    per_page = _parse_int(request.args.get("per_page"), 25, 1, 100)
    max_dist = _parse_float(request.args.get("radius_km"))
    lat = _parse_float(request.args.get("lat"))
    lon = _parse_float(request.args.get("lon"))

    ref_lat, ref_lon = lat, lon
    if (ref_lat is None or ref_lon is None) and city:
        try:
            ref_lat, ref_lon, _ = resolve_reference_coords(city=city)
        except ValueError:
            ref_lat, ref_lon = None, None

    items, total = query_facilities(
        facility_type=expected_type,
        name_query=name_q,
        city=city,
        department=dept,
        data_category=data_cat,
        sort_by=sort_by,
        page=page,
        per_page=per_page,
        ref_lat=ref_lat,
        ref_lon=ref_lon,
        max_distance_km=max_dist,
        endpoint_label=endpoint_label,
    )
    return jsonify(
        {
            "status": "success",
            "count": len(items),
            "total": total,
            "page": page,
            "per_page": per_page,
            "facilities": items,
            "hospitals": items,  # legacy key compatibility
        }
    ), 200


@app.route("/api/hospitals", methods=["GET", "POST"])
def get_hospitals():
    if request.method == "POST":
        return _create_hospital_record()
    return _facility_list_response("hospital", "/api/hospitals")


@_require_admin_token
def _create_hospital_record():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()[:150]
    area = str(data.get("area", "")).strip()[:200]
    facility_type = str(data.get("facility_type", "hospital")).strip().lower()
    if facility_type not in {"hospital", "clinic"}:
        return jsonify({"status": "error", "message": "facility_type must be hospital or clinic"}), 400
    if not name or not area:
        return jsonify({"status": "error", "message": "Hospital name and area are required"}), 400

    city = str(data.get("city", "Bhopal")).strip()[:80] or "Bhopal"
    phone = str(data.get("phone", "")).strip()[:40]
    departments = data.get("departments", ["General Medicine"])
    if not isinstance(departments, list):
        departments = [str(departments)]

    conn = get_db_connection()
    try:
        uid = f"FAC-{uuid.uuid4().hex[:6].upper()}"
        cur = conn.execute(
            """
            INSERT INTO hospitals (
                record_uid, name, facility_type, city, area, address,
                departments, phone, is_demo, is_verified, data_category, data_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)
            """,
            (
                uid,
                name,
                facility_type,
                city,
                area,
                area,
                json.dumps([str(d).strip() for d in departments if str(d).strip()]),
                phone,
                DATA_CATEGORY_USER_ENTERED,
                "Admin Portal Entry",
            ),
        )
        conn.commit()
        log_audit("admin_api", "CREATE_FACILITY", "hospitals", uid)
        return jsonify({"status": "success", "hospital_id": cur.lastrowid, "record_uid": uid}), 201
    finally:
        conn.close()


@app.route("/api/hospitals/<int:facility_id>", methods=["GET"])
def get_hospital_detail(facility_id: int):
    item = get_facility_by_id(facility_id, expected_type="hospital")
    if not item:
        return jsonify({"status": "error", "message": "Hospital not found"}), 404
    return jsonify({"status": "success", "hospital": item}), 200


@app.route("/api/clinics", methods=["GET"])
def get_clinics():
    return _facility_list_response("clinic", "/api/clinics")


@app.route("/api/clinics/<int:facility_id>", methods=["GET"])
def get_clinic_detail(facility_id: int):
    item = get_facility_by_id(facility_id, expected_type="clinic")
    if not item:
        return jsonify({"status": "error", "message": "Clinic not found"}), 404
    return jsonify({"status": "success", "clinic": item}), 200


@app.route("/api/pharmacies", methods=["GET"])
def get_pharmacies():
    return _facility_list_response("pharmacy", "/api/pharmacies")


@app.route("/api/pharmacies/<int:facility_id>", methods=["GET"])
def get_pharmacy_detail(facility_id: int):
    item = get_facility_by_id(facility_id, expected_type="pharmacy")
    if not item:
        return jsonify({"status": "error", "message": "Pharmacy not found"}), 404
    return jsonify({"status": "success", "pharmacy": item}), 200


@app.route("/api/doctors", methods=["GET"])
def get_doctors():
    name_q = request.args.get("q", request.args.get("name", "")).strip()
    city = request.args.get("city", "").strip()
    specialty = request.args.get("specialty", "").strip()
    verified_only = request.args.get("verified_only", "").lower() in {"1", "true", "yes"}
    page = _parse_int(request.args.get("page"), 1, 1, 1000)
    per_page = _parse_int(request.args.get("per_page"), 25, 1, 100)

    docs, total = query_doctors(
        name_query=name_q,
        city=city,
        specialty=specialty,
        verified_only=verified_only,
        page=page,
        per_page=per_page,
    )
    return jsonify(
        {
            "status": "success",
            "count": len(docs),
            "total": total,
            "page": page,
            "per_page": per_page,
            "doctors": docs,
        }
    ), 200


@app.route("/api/doctors/<int:doctor_id>", methods=["GET"])
def get_doctor_detail(doctor_id: int):
    doc = get_doctor_by_id(doctor_id)
    if not doc:
        return jsonify({"status": "error", "message": "Doctor not found"}), 404
    return jsonify({"status": "success", "doctor": doc}), 200


@app.route("/api/health-facilities/search", methods=["GET"])
def search_health_facilities():
    ftype = request.args.get("facility_type", request.args.get("type", "all")).strip().lower()
    return _facility_list_response(ftype, "/api/health-facilities/search")


@app.route("/api/health-facilities/nearby", methods=["GET"])
def nearby_health_facilities():
    city = request.args.get("city", "Bhopal").strip() or "Bhopal"
    kind = request.args.get("facility_type", request.args.get("kind", "all")).strip().lower()
    radius_km = _parse_float(request.args.get("radius_km")) or 10.0
    radius_m = int(max(1.0, min(50.0, radius_km)) * 1000)
    lat = _parse_float(request.args.get("lat"))
    lon = _parse_float(request.args.get("lon"))

    if kind not in {"hospital", "clinic", "pharmacy", "hospitals_and_clinics", "all"}:
        return jsonify(
            {
                "status": "error",
                "message": "Invalid kind. Use hospital, clinic, pharmacy, hospitals_and_clinics, or all.",
            }
        ), 400

    try:
        meta = find_osm_places_with_meta(
            kind=kind,
            radius_m=radius_m,
            lat=lat,
            lon=lon,
            city=city,
        )
        places = meta["places"]
        return jsonify(
            {
                "status": "success",
                "city": city,
                "city_display": meta["city_display"],
                "center_lat": meta["center_lat"],
                "center_lon": meta["center_lon"],
                "source_mode": meta["source_mode"],
                "data_freshness_label": meta.get("data_freshness_label", "LIVE DATA"),
                "verification_label": meta.get("verification_label", "UNVERIFIED DATA"),
                "overpass_warning": meta.get("overpass_warning", ""),
                "retrieved_at": meta["retrieved_at"],
                "radius_km": radius_km,
                "count": len(places),
                "data_category": DATA_CATEGORY_OPEN_SOURCE,
                "verification_notice": "OpenStreetMap listings are unverified community records (ODbL 1.0).",
                "facilities": places,
            }
        ), 200
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return jsonify(
            {
                "status": "error",
                "message": f"Nearby OSM lookup failed: {exc}",
            }
        ), 503


@app.route("/api/locations/geocode", methods=["GET"])
def geocode_location_endpoint():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"status": "error", "message": "Query parameter 'q' is required"}), 400
    try:
        lat, lon, display = geocode_city(q)
        return jsonify(
            {
                "status": "success",
                "query": q,
                "lat": lat,
                "lon": lon,
                "display_name": display,
                "data_label": "LIVE DATA" if "(Default city center coordinates)" not in display else "CACHED DATA",
            }
        ), 200
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/routes/directions", methods=["GET"])
def route_directions_endpoint():
    start_lat = _parse_float(request.args.get("start_lat"))
    start_lon = _parse_float(request.args.get("start_lon"))
    dest_lat = _parse_float(request.args.get("dest_lat"))
    dest_lon = _parse_float(request.args.get("dest_lon"))
    profile = request.args.get("profile", "driving").strip().lower()
    if start_lat is None or start_lon is None or dest_lat is None or dest_lon is None:
        return jsonify(
            {
                "status": "error",
                "message": "start_lat, start_lon, dest_lat, and dest_lon are all required numeric coordinates.",
            }
        ), 400
    try:
        route_info = compute_osm_route(start_lat, start_lon, dest_lat, dest_lon, profile=profile)
        return jsonify({"status": "success", **route_info}), 200
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400


@app.route("/api/facilities/<int:facility_id>/doctors", methods=["GET"])
def facility_doctors_endpoint(facility_id: int):
    info = get_facility_doctors_and_departments(facility_id)
    if not info:
        return jsonify({"status": "error", "message": "Facility not found"}), 404
    return jsonify({"status": "success", **info}), 200


@app.route("/api/health-facilities/top-rated", methods=["GET"])
def top_rated_facilities():
    """Return top-rated facilities ONLY when verified rating data exists; never fabricate rankings."""
    city = request.args.get("city", "").strip()
    items, _total = query_facilities(
        facility_type=request.args.get("facility_type", "all"),
        city=city,
        sort_by="rating",
        page=1,
        per_page=20,
        endpoint_label="/api/health-facilities/top-rated",
    )
    verified_rated = [it for it in items if it.get("has_verified_rating")]
    if not verified_rated:
        return jsonify(
            {
                "status": "success",
                "rating_status": "Not enough verified rating data",
                "message": (
                    "No independently verified rating data is currently available for listed facilities. "
                    "MediSense AI refuses to fabricate facility rankings."
                ),
                "count": 0,
                "facilities": [],
            }
        ), 200
    return jsonify(
        {
            "status": "success",
            "rating_status": "Verified ratings available",
            "count": len(verified_rated),
            "facilities": verified_rated,
        }
    ), 200


# =========================================================
# APPOINTMENTS, REMINDERS & EMERGENCY CONTACTS
# =========================================================

@app.route("/api/appointments", methods=["GET", "POST"])
@_require_roles("patient", "doctor", "admin")
def appointments_collection():
    auth = g.auth_user
    conn = get_db_connection()
    try:
        if request.method == "GET":
            patient_id = request.args.get("patient_id")
            if auth["role"] == "patient":
                if patient_id is not None and str(patient_id).strip() != "" and _parse_int(patient_id, -1, 1, 100000) != int(auth["patient_id"]):
                    return jsonify({"status": "error", "message": "Forbidden: cannot view another patient's appointments."}), 403
                patient_id = str(auth["patient_id"])
            q = "SELECT * FROM appointments WHERE 1=1"
            params: List[Any] = []
            if patient_id is not None and str(patient_id).strip() != "":
                q += " AND patient_id = ?"
                params.append(_parse_int(patient_id, 1, 1, 100000))
            q += " ORDER BY id DESC LIMIT 100"
            rows = conn.execute(q, params).fetchall()
            appts = []
            for r in rows:
                fac_name = (r["facility_name"] or "").strip() if "facility_name" in r.keys() else ""
                fac_addr = (r["facility_address"] or "").strip() if "facility_address" in r.keys() else ""
                is_legacy = not bool(fac_name)
                b_status = (r["booking_status"] if "booking_status" in r.keys() and r["booking_status"] else r["status"]) or "Demo Request — Not Confirmed"
                appts.append(
                    {
                        "id": r["id"],
                        "record_uid": r["record_uid"] or f"APT-{r['id']}",
                        "patient_id": r["patient_id"],
                        "facility_id": r["facility_id"] if "facility_id" in r.keys() else None,
                        "facility_name": fac_name if fac_name else "Legacy record — facility not recorded",
                        "facility_address": fac_addr if fac_addr else "Facility address not recorded (legacy booking)",
                        "is_legacy_without_facility": is_legacy,
                        "provider_id": r["provider_id"] if "provider_id" in r.keys() else None,
                        "doctor": r["doctor_name"] or "Department Request",
                        "specialty": r["specialty"] or "",
                        "date": r["appointment_date"] or "",
                        "slot": r["slot_time"] or "",
                        "appointment_type": (r["appointment_type"] if "appointment_type" in r.keys() and r["appointment_type"] else r["mode"]) or "In-Person",
                        "mode": r["mode"] or "In-Person Clinic Visit",
                        "booking_source": (r["booking_source"] if "booking_source" in r.keys() and r["booking_source"] else r["data_source"]) or "MediSense Local SQLite Booking Demo",
                        "booking_status": b_status,
                        "status": r["status"] or b_status,
                        "notes": (r["notes"] if "notes" in r.keys() else "") or "",
                        "has_external_confirmation": False,
                        "data_category": r["data_category"] or DATA_CATEGORY_USER_ENTERED,
                        "data_label": "USER-ENTERED DATA • DEMO BOOKING REQUEST",
                        "created_at": r["created_at"],
                    }
                )
            return jsonify({"status": "success", "count": len(appts), "appointments": appts}), 200

        data = request.get_json(silent=True) or {}
        if auth["role"] == "patient":
            req_pid = data.get("patient_id")
            if req_pid is not None and _parse_int(req_pid, -1, 1, 100000) != int(auth["patient_id"]):
                return jsonify({"status": "error", "message": "Forbidden: cannot book appointments for another patient."}), 403
            patient_id = int(auth["patient_id"])
        else:
            patient_id = _parse_int(data.get("patient_id"), 1, 1, 100000)
        facility_id_raw = data.get("facility_id")
        facility_id = None
        if facility_id_raw is not None and str(facility_id_raw).strip() != "":
            try:
                cand_fid = int(facility_id_raw)
                fac_row = conn.execute("SELECT id, name, address, area FROM hospitals WHERE id = ?", (cand_fid,)).fetchone()
                if fac_row:
                    facility_id = fac_row["id"]
                    if not data.get("facility_name"):
                        data["facility_name"] = fac_row["name"]
                    if not data.get("facility_address"):
                        data["facility_address"] = fac_row["address"] or fac_row["area"]
            except (TypeError, ValueError):
                return jsonify({"status": "error", "message": "Invalid facility_id"}), 400

        facility_name = str(data.get("facility_name") or "").strip()[:180]
        facility_address = str(data.get("facility_address") or "").strip()[:260]
        if not facility_name:
            return jsonify({"status": "error", "message": "Please select a hospital or clinic before booking."}), 400

        provider_id_raw = data.get("provider_id")
        provider_id = None
        if provider_id_raw is not None and str(provider_id_raw).strip() != "":
            try:
                cand_pid = int(provider_id_raw)
                doc_row = conn.execute("SELECT id FROM doctors WHERE id = ?", (cand_pid,)).fetchone()
                if doc_row:
                    provider_id = doc_row["id"]
            except (TypeError, ValueError):
                provider_id = None

        doctor_name = str(data.get("doctor") or data.get("department") or data.get("specialty") or "General Medicine").strip()[:120]
        specialty = str(data.get("specialty") or data.get("department") or doctor_name).strip()[:80]
        appt_date = str(data.get("date") or "").strip()[:40]
        slot_time = str(data.get("slot") or "").strip()[:40]
        appointment_type = str(data.get("appointment_type") or data.get("mode") or "In-Person").strip()[:80]
        mode = str(data.get("mode") or appointment_type).strip()[:80]
        notes = str(data.get("notes") or "").strip()[:400]
        client_request_id = str(data.get("client_request_id") or "").strip()[:64] or None

        if not appt_date or not slot_time:
            return jsonify({"status": "error", "message": "Appointment date and time slot are required."}), 400

        parsed_dt = _parse_appointment_date(appt_date)
        if parsed_dt is None:
            return jsonify({"status": "error", "message": "Invalid appointment date format."}), 400
        if parsed_dt < datetime.now().date():
            return jsonify({"status": "error", "message": "Appointment date cannot be in the past."}), 400

        pat = conn.execute("SELECT id FROM patients WHERE id = ?", (patient_id,)).fetchone()
        if not pat:
            return jsonify({"status": "error", "message": "Patient not found"}), 404

        if client_request_id:
            existing_req = conn.execute(
                "SELECT id, record_uid FROM appointments WHERE client_request_id = ?",
                (client_request_id,),
            ).fetchone()
            if existing_req:
                return jsonify(
                    {
                        "status": "success",
                        "duplicate_prevented": True,
                        "message": "Duplicate booking submission prevented.",
                        "appointment_id": existing_req["id"],
                        "record_uid": existing_req["record_uid"],
                    }
                ), 200

        dup = conn.execute(
            """
            SELECT id, record_uid FROM appointments
            WHERE patient_id = ?
              AND LOWER(COALESCE(facility_name, '')) = LOWER(?)
              AND LOWER(COALESCE(doctor_name, '')) = LOWER(?)
              AND appointment_date = ?
              AND slot_time = ?
              AND COALESCE(status, '') NOT LIKE 'Cancelled%'
            """,
            (patient_id, facility_name, doctor_name, appt_date, slot_time),
        ).fetchone()
        if dup:
            return jsonify(
                {
                    "status": "error",
                    "message": (
                        f"Duplicate slot prevented: an active booking request ({dup['record_uid']}) "
                        f"already exists for {facility_name} on {appt_date} at {slot_time}."
                    ),
                }
            ), 409

        uid = f"DEMO-{uuid.uuid4().hex[:6].upper()}"
        booking_source = "MediSense Local SQLite Booking Demo (No external hospital API connected)"
        booking_status = "Demo Request — Not Confirmed"
        cur = conn.execute(
            """
            INSERT INTO appointments (
                record_uid, patient_id, hospital_id, facility_id, facility_name, facility_address,
                provider_id, doctor_name, specialty, appointment_date, slot_time, mode,
                appointment_type, booking_source, booking_status, status, notes,
                client_request_id, data_category, data_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                patient_id,
                facility_id,
                facility_id,
                facility_name,
                facility_address or "Address not listed in source",
                provider_id,
                doctor_name,
                specialty,
                appt_date,
                slot_time,
                mode,
                appointment_type,
                booking_source,
                booking_status,
                booking_status,
                notes,
                client_request_id,
                DATA_CATEGORY_USER_ENTERED,
                booking_source,
            ),
        )
        conn.commit()
        appt_id = cur.lastrowid
        log_audit("patient_api", "CREATE_APPOINTMENT", "appointments", str(appt_id), {"facility": facility_name})
        return jsonify(
            {
                "status": "success",
                "appointment_id": appt_id,
                "record_uid": uid,
                "booking_status": booking_status,
                "booking_source": booking_source,
                "has_external_confirmation": False,
            }
        ), 201
    finally:
        conn.close()


@app.route("/api/appointments/<int:appt_id>", methods=["PATCH"])
@_require_roles("patient", "doctor", "admin")
def update_appointment_status(appt_id: int):
    auth = g.auth_user
    data = request.get_json(silent=True) or {}
    new_status = str(data.get("status", "")).strip()[:80]
    allowed_statuses = {
        "Demo Request — Not Confirmed",
        "Approved (Demo)",
        "Completed",
        "Cancelled (Demo)",
    }
    if not new_status or new_status not in allowed_statuses:
        return jsonify(
            {
                "status": "error",
                "message": f"Invalid status. Allowed values: {', '.join(sorted(allowed_statuses))}",
            }
        ), 400
    conn = get_db_connection()
    try:
        existing = conn.execute("SELECT id, patient_id FROM appointments WHERE id = ?", (appt_id,)).fetchone()
        if not existing:
            return jsonify({"status": "error", "message": "Appointment not found"}), 404
        if auth["role"] == "patient":
            if int(existing["patient_id"]) != int(auth["patient_id"]):
                return jsonify({"status": "error", "message": "Forbidden: cannot modify another patient's appointment."}), 403
            if new_status != "Cancelled (Demo)":
                return jsonify({"status": "error", "message": "Forbidden: patients may only cancel their own request."}), 403
        cur = conn.execute(
            "UPDATE appointments SET status = ?, booking_status = ? WHERE id = ?",
            (new_status, new_status, appt_id),
        )
        conn.commit()
        log_audit("doctor_or_patient_api", "UPDATE_APPOINTMENT", "appointments", str(appt_id), {"status": new_status, "actor": auth["role"]})
        return jsonify({"status": "success", "appointment_id": appt_id, "status_updated": new_status}), 200
    finally:
        conn.close()


@app.route("/api/reminders", methods=["GET", "POST"])
@_require_roles("patient", "doctor", "admin")
def reminders_collection():
    auth = g.auth_user
    conn = get_db_connection()
    try:
        if request.method == "GET":
            patient_id = request.args.get("patient_id")
            if auth["role"] == "patient":
                if patient_id is not None and str(patient_id).strip() != "" and _parse_int(patient_id, -1, 1, 100000) != int(auth["patient_id"]):
                    return jsonify({"status": "error", "message": "Forbidden: cannot view another patient's reminders."}), 403
                patient_id = str(auth["patient_id"])
            q = "SELECT * FROM health_reminders WHERE 1=1"
            params: List[Any] = []
            if patient_id is not None and str(patient_id).strip() != "":
                q += " AND patient_id = ?"
                params.append(_parse_int(patient_id, 1, 1, 100000))
            q += " ORDER BY id DESC LIMIT 50"
            rows = conn.execute(q, params).fetchall()
            return jsonify(
                {
                    "status": "success",
                    "reminders": [dict(r) for r in rows],
                }
            ), 200

        data = request.get_json(silent=True) or {}
        title = str(data.get("title", "")).strip()[:120]
        if not title:
            return jsonify({"status": "error", "message": "Reminder title is required"}), 400
        if auth["role"] == "patient":
            req_pid = data.get("patient_id")
            if req_pid is not None and _parse_int(req_pid, -1, 1, 100000) != int(auth["patient_id"]):
                return jsonify({"status": "error", "message": "Forbidden: cannot create reminders for another patient."}), 403
            patient_id = int(auth["patient_id"])
        else:
            patient_id = _parse_int(data.get("patient_id"), 1, 1, 100000)
        if not conn.execute("SELECT id FROM patients WHERE id = ?", (patient_id,)).fetchone():
            return jsonify({"status": "error", "message": "Patient not found"}), 404
        uid = f"REM-{uuid.uuid4().hex[:6].upper()}"
        cur = conn.execute(
            """
            INSERT INTO health_reminders (
                record_uid, patient_id, title, reminder_type, due_date, due_time, notes, status, data_category
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Active', ?)
            """,
            (
                uid,
                patient_id,
                title,
                str(data.get("reminder_type", "Checkup"))[:40],
                str(data.get("due_date", ""))[:30],
                str(data.get("due_time", ""))[:30],
                str(data.get("notes", ""))[:300],
                DATA_CATEGORY_USER_ENTERED,
            ),
        )
        conn.commit()
        return jsonify({"status": "success", "reminder_id": cur.lastrowid, "record_uid": uid}), 201
    finally:
        conn.close()


@app.route("/api/emergency-contacts", methods=["GET"])
def emergency_contacts():
    conn = get_db_connection()
    try:
        rows = conn.execute("SELECT * FROM emergency_contacts ORDER BY id ASC").fetchall()
        return jsonify({"status": "success", "contacts": [dict(r) for r in rows]}), 200
    finally:
        conn.close()


@app.route("/api/followups", methods=["GET", "POST"])
@_require_roles("patient", "doctor", "admin")
def followups_collection():
    auth = g.auth_user
    conn = get_db_connection()
    try:
        if request.method == "GET":
            patient_id = request.args.get("patient_id")
            if auth["role"] == "patient":
                if patient_id is not None and str(patient_id).strip() != "" and _parse_int(patient_id, -1, 1, 100000) != int(auth["patient_id"]):
                    return jsonify({"status": "error", "message": "Forbidden: cannot view another patient's follow-ups."}), 403
                patient_id = str(auth["patient_id"])
            q = "SELECT * FROM follow_ups WHERE 1=1"
            params: List[Any] = []
            if patient_id:
                q += " AND patient_id = ?"
                params.append(_parse_int(patient_id, 1, 1, 100000))
            q += " ORDER BY id DESC LIMIT 50"
            rows = conn.execute(q, params).fetchall()
            return jsonify({"status": "success", "followups": [dict(r) for r in rows]}), 200

        if auth["role"] not in {"doctor", "admin"}:
            return jsonify({"status": "error", "message": "Forbidden: only authorized clinicians may create follow-ups."}), 403

        data = request.get_json(silent=True) or {}
        advice = str(data.get("advice", "")).strip()[:1000]
        follow_up_date = str(data.get("date", "")).strip()[:40]
        if not advice or not follow_up_date:
            return jsonify({"status": "error", "message": "Follow-up date and advice are required"}), 400

        patient_id = _parse_int(data.get("patient_id"), 1, 1, 100000)
        if not conn.execute("SELECT id FROM patients WHERE id = ?", (patient_id,)).fetchone():
            return jsonify({"status": "error", "message": "Patient not found"}), 404
        patient_name = str(data.get("patient_name", "Patient")).strip()[:100]
        doctor_name = str(data.get("doctor_name", "Dr. Ananya Sharma (Demo)")).strip()[:100]
        uid = f"FU-{uuid.uuid4().hex[:6].upper()}"
        cur = conn.execute(
            """
            INSERT INTO follow_ups (
                record_uid, patient_id, patient_name, doctor_name,
                follow_up_date, advice, data_category, data_source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                patient_id,
                patient_name,
                doctor_name,
                follow_up_date,
                advice,
                DATA_CATEGORY_USER_ENTERED,
                "Doctor Follow-up Form",
            ),
        )
        conn.commit()
        log_audit("doctor_portal", "CREATE_FOLLOWUP", "follow_ups", str(cur.lastrowid))
        return jsonify({"status": "success", "followup_id": cur.lastrowid, "record_uid": uid}), 201
    finally:
        conn.close()


# =========================================================
# ADMIN DASHBOARD, ANALYTICS, AUDIT & BACKUP
# =========================================================

@app.route("/api/admin/analytics", methods=["GET"])
@_require_roles("admin")
def admin_analytics():
    """Aggregated system metrics (never exposing identifiable patient PII)."""
    conn = get_db_connection()
    try:
        hosp_count = conn.execute(
            "SELECT COUNT(*) FROM hospitals WHERE LOWER(facility_type) = 'hospital'"
        ).fetchone()[0]
        clinic_count = conn.execute(
            "SELECT COUNT(*) FROM hospitals WHERE LOWER(facility_type) = 'clinic'"
        ).fetchone()[0]
        pharm_count = conn.execute("SELECT COUNT(*) FROM medical_stores").fetchone()[0]
        doc_count = conn.execute("SELECT COUNT(*) FROM doctors").fetchone()[0]

        hosp_cats = {
            r["data_category"] or "unknown": r["c"]
            for r in conn.execute(
                "SELECT data_category, COUNT(*) AS c FROM hospitals GROUP BY data_category"
            ).fetchall()
        }
        doc_cats = {
            r["data_category"] or "unknown": r["c"]
            for r in conn.execute(
                "SELECT data_category, COUNT(*) AS c FROM doctors GROUP BY data_category"
            ).fetchall()
        }
        top_searches = [
            dict(r)
            for r in conn.execute(
                "SELECT endpoint, query_text, city, category, result_count, created_at "
                "FROM search_analytics ORDER BY id DESC LIMIT 15"
            ).fetchall()
        ]
        last_facility_update = conn.execute(
            "SELECT MAX(updated_at) FROM hospitals"
        ).fetchone()[0]
    finally:
        conn.close()

    model_meta = get_model_metadata()
    return jsonify(
        {
            "status": "success",
            "totals": {
                "hospitals": hosp_count,
                "clinics": clinic_count,
                "pharmacies": pharm_count,
                "doctors": doc_count,
            },
            "data_source_breakdown": {
                "facilities_by_category": hosp_cats,
                "doctors_by_category": doc_cats,
            },
            "data_freshness": {
                "last_facility_sync": last_facility_update or "No facility sync yet",
            },
            "ml_model": {
                "loaded": bool(model_meta.get("loaded")),
                "version": model_meta.get("model_version"),
                "selected_model": model_meta.get("selected_specialist_model"),
                "trained_at": model_meta.get("trained_at"),
                "dataset_license": (model_meta.get("dataset") or {}).get("license"),
                "unique_profiles": (model_meta.get("dataset") or {}).get("unique_profiles_retained"),
                "test_metrics": (model_meta.get("specialist_final_metrics") or {}).get("test"),
            },
            "recent_searches": top_searches,
        }
    ), 200


@app.route("/api/admin/audit-logs", methods=["GET"])
@_require_admin_token
def admin_audit_logs():
    limit = _parse_int(request.args.get("limit"), 25, 1, 200)
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT id, actor, action, entity_type, entity_id, details, created_at "
            "FROM audit_logs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return jsonify({"status": "success", "audit_logs": [dict(r) for r in rows]}), 200
    finally:
        conn.close()


@app.route("/api/admin/backups", methods=["GET"])
@_require_admin_token
def admin_list_backups():
    return jsonify({"status": "success", "backups": list_backups()}), 200


@app.route("/api/admin/backup", methods=["POST"])
@_require_admin_token
def admin_create_backup():
    path = backup_database(actor="admin_api")
    return jsonify(
        {
            "status": "success",
            "message": "Database backup created",
            "backup_file": path.name,
        }
    ), 201


@app.route("/api/admin/restore", methods=["POST"])
@_require_admin_token
def admin_restore_backup():
    data = request.get_json(silent=True) or {}
    filename = str(data.get("filename", "")).strip()
    if not filename:
        return jsonify({"status": "error", "message": "Backup filename is required"}), 400
    try:
        restore_database(filename, actor="admin_api")
        return jsonify({"status": "success", "message": f"Restored database from {filename}"}), 200
    except FileNotFoundError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 404


@app.route("/api/admin/doctors/<int:doc_id>/verify", methods=["POST"])
@_require_admin_token
def admin_verify_doctor(doc_id: int):
    data = request.get_json(silent=True) or {}
    action = str(data.get("action", "verify")).lower()
    if action not in {"verify", "request_docs"}:
        return jsonify({"status": "error", "message": "Invalid action; expected 'verify' or 'request_docs'."}), 400

    conn = get_db_connection()
    try:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT id, registration_number, data_source, data_category FROM doctors WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not existing:
            conn.rollback()
            return jsonify({"status": "error", "message": "Doctor not found"}), 404

        if action == "verify":
            conn.execute(
                "UPDATE doctors SET is_verified = 1, verification_status = 'Admin Verified', "
                "data_category = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (DATA_CATEGORY_VERIFIED, doc_id),
            )
            status_txt = "Admin Verified"
            new_cat = DATA_CATEGORY_VERIFIED
        else:
            reg_no = str(existing["registration_number"] or "").upper()
            src = str(existing["data_source"] or "").lower()
            new_cat = (
                DATA_CATEGORY_SYNTHETIC_DEMO
                if reg_no.startswith("DEMO-") or "synthetic demo" in src
                else DATA_CATEGORY_USER_ENTERED
            )
            conn.execute(
                "UPDATE doctors SET is_verified = 0, verification_status = 'Docs Requested', "
                "data_category = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (new_cat, doc_id),
            )
            status_txt = "Docs Requested"

        conn.commit()
        log_audit(
            "admin_portal",
            "DOCTOR_VERIFICATION",
            "doctors",
            str(doc_id),
            {"status": status_txt, "data_category": new_cat},
        )
        return jsonify(
            {
                "status": "success",
                "doctor_id": doc_id,
                "is_verified": 1 if action == "verify" else 0,
                "verification_status": status_txt,
                "data_category": new_cat,
            }
        ), 200
    except sqlite3.Error:
        conn.rollback()
        logger.exception("Database error in admin_verify_doctor")
        return jsonify({"status": "error", "message": "Database error while updating verification status"}), 500
    finally:
        conn.close()


if __name__ == "__main__":
    is_dev = settings.ENV == "development"
    # Disable Werkzeug reloader by default to prevent dual-PID socket conflicts on Windows port 5000
    app.run(host=settings.HOST, port=settings.PORT, debug=is_dev, use_reloader=False)
