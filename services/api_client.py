"""Pure HTTP API client connecting Streamlit frontend to the MediSense Flask backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# Read only the backend URL in frontend code — never read backend secrets or ADMIN_TOKEN here.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"
if "MEDISENSE_API_URL" not in os.environ and _ENV_FILE.exists():
    for _ln in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        _ln = _ln.strip()
        if _ln.startswith("MEDISENSE_API_URL="):
            os.environ.setdefault("MEDISENSE_API_URL", _ln.split("=", 1)[1].strip())
            break


try:
    import streamlit as st
    _secret_api_url = st.secrets.get("MEDISENSE_API_URL", "")
except Exception:
    _secret_api_url = ""

API_URL = (
    os.getenv("MEDISENSE_API_URL")
    or _secret_api_url
    or "http://127.0.0.1:5001"
).rstrip("/")

def _get_session_auth_token() -> str:
    """Safely read the current Streamlit session Bearer token if running inside Streamlit."""
    try:
        import streamlit as st

        return str(st.session_state.get("auth_token") or "").strip()
    except Exception:
        return ""


def _auth_headers(auth_token: Optional[str] = None, admin_token: Optional[str] = None) -> Dict[str, str]:
    """Build Authorization / X-Admin-Token headers without storing any secrets in frontend code."""
    headers: Dict[str, str] = {}
    tok = (auth_token if auth_token is not None else _get_session_auth_token()).strip()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    adm = (admin_token or "").strip()
    if adm:
        headers["X-Admin-Token"] = adm
    return headers


def login_account(email: str, password: str, requested_role: str = "") -> Dict[str, Any]:
    """Authenticate against Flask /api/auth/login and return a signed Bearer token."""
    try:
        r = requests.post(
            f"{API_URL}/api/auth/login",
            json={
                "email": email.strip(),
                "password": password,
                "requested_role": requested_role.strip().lower(),
            },
            timeout=5,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return data
        return {
            "status": "error",
            "http_status": r.status_code,
            "message": data.get("message", f"Authentication failed (HTTP {r.status_code})."),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def register_account(
    full_name: str,
    email: str,
    password: str,
    role: str = "patient",
) -> Dict[str, Any]:
    """Register an account without creating a patient profile."""
    try:
        r = requests.post(
            f"{API_URL}/api/auth/register",
            json={
                "full_name": full_name.strip(),
                "email": email.strip(),
                "password": password,
                "role": role.strip().lower(),
            },
            timeout=5,
        )
        data = _safe_json(r)
        if r.status_code == 201:
            return data
        return {
            "status": "error",
            "http_status": r.status_code,
            "message": data.get("message", f"Registration failed (HTTP {r.status_code})."),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def complete_patient_profile(
    age: int,
    gender: str = "",
    auth_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Create/link the patient profile after signup using the signed auth token."""
    try:
        r = requests.post(
            f"{API_URL}/api/auth/complete-profile",
            headers=_auth_headers(auth_token=auth_token),
            json={
                "age": age,
                "gender": gender.strip(),
            },
            timeout=5,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return data
        return {
            "status": "error",
            "http_status": r.status_code,
            "auth_required": r.status_code in {401, 403},
            "message": data.get("message", f"Profile setup failed (HTTP {r.status_code})."),
            "code": data.get("code"),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def _api_error(exc: Exception) -> Dict[str, Any]:
    return {
        "status": "backend_unavailable",
        "message": (
            f"Cannot reach Flask backend at {API_URL} ({type(exc).__name__}). "
            "Ensure the backend is running (`python backend\\app.py`)."
        ),
    }


def _safe_json(resp: requests.Response) -> Dict[str, Any]:
    try:
        data = resp.json()
        return data if isinstance(data, dict) else {"status": "error", "message": "Invalid JSON response"}
    except ValueError:
        return {"status": "error", "message": f"Backend returned HTTP {resp.status_code} (non-JSON)."}


def check_backend_status() -> Dict[str, Any]:
    try:
        r = requests.get(f"{API_URL}/api/health", timeout=2.5)
        data = _safe_json(r)
        if r.status_code == 200:
            data["connected"] = True
            data["mode"] = f"Flask HTTP API Connected ({API_URL})"
            return data
        return {
            "status": data.get("status", "degraded"),
            "connected": False,
            "mode": f"Flask API returned HTTP {r.status_code}",
            "ml_model_loaded": bool(data.get("ml_model_loaded")),
            "ml_model_version": data.get("ml_model_version"),
            "error": data.get("message", "Backend reported degraded health"),
        }
    except requests.RequestException as exc:
        return {
            "status": "offline",
            "connected": False,
            "mode": f"Backend Offline ({API_URL})",
            "ml_model_loaded": False,
            "ml_model_version": None,
            "error": _api_error(exc)["message"],
        }


def call_assistant(
    message: str, region: str, recent_reports: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Any]:
    try:
        r = requests.post(
            f"{API_URL}/api/assistant/chat",
            json={"message": message, "region": region, "recent_reports": recent_reports or []},
            timeout=5,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return data
        return {
            "status": "error",
            "reply": f"**Backend Error (HTTP {r.status_code}):** {data.get('message', 'Request failed.')}",
        }
    except requests.RequestException as exc:
        err = _api_error(exc)
        return {"status": "backend_unavailable", "reply": f"**Backend Unavailable:** {err['message']}"}


def fetch_ml_symptoms() -> Tuple[List[Dict[str, str]], Optional[str]]:
    try:
        r = requests.get(f"{API_URL}/api/ml/symptoms", timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("symptoms", []), None
        return [], data.get("message", f"ML model unavailable (HTTP {r.status_code})")
    except requests.RequestException as exc:
        return [], _api_error(exc)["message"]


def run_assessment_and_triage(
    patient_id: int,
    symptoms: List[str],
    duration: str,
    severity: int,
    notes: str,
    age: Optional[int] = None,
    gender: str = "",
    feeling: str = "",
    baseline_conditions: str = "",
    red_flag_check: str = "",
    client_request_id: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "patient_id": patient_id,
        "symptoms": symptoms,
        "duration": duration,
        "severity": severity,
        "notes": notes,
    }
    if age is not None:
        payload["age"] = age
    if gender:
        payload["gender"] = gender
    if feeling:
        payload["feeling"] = feeling
    if baseline_conditions:
        payload["baseline_conditions"] = baseline_conditions
    if red_flag_check:
        payload["red_flag_check"] = red_flag_check
    if client_request_id:
        payload["client_request_id"] = client_request_id

    try:
        r = requests.post(
            f"{API_URL}/api/patient",
            headers=_auth_headers(),
            json=payload,
            timeout=8,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return data
        return {
            "status": "error",
            "http_status": r.status_code,
            "auth_required": r.status_code in {401, 403},
            "message": data.get("message", f"HTTP {r.status_code}"),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def process_and_save_report(
    patient_id: int,
    filename: str,
    file_bytes: bytes,
    title: str,
    category: str,
    lab_name: str,
) -> Dict[str, Any]:
    try:
        r = requests.post(
            f"{API_URL}/api/lab-report/analyze",
            headers=_auth_headers(),
            files={"report": (filename, file_bytes)},
            data={
                "patient_id": str(patient_id),
                "title": title,
                "category": category,
                "lab_name": lab_name,
            },
            timeout=15,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return data
        if r.status_code == 409:
            return {"status": "duplicate", "message": data.get("message", "Duplicate report.")}
        return {
            "status": "error",
            "http_status": r.status_code,
            "auth_required": r.status_code in {401, 403},
            "message": data.get("message", f"Upload failed (HTTP {r.status_code})"),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def analyze_pasted_report_text(text: str) -> Dict[str, Any]:
    try:
        r = requests.post(f"{API_URL}/api/lab-report/analyze", json={"text": text}, timeout=5)
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("analysis") or {}
        return {"summary": data.get("message", "Analysis failed"), "biomarkers": [], "missing_information": []}
    except requests.RequestException as exc:
        return {"summary": _api_error(exc)["message"], "biomarkers": [], "missing_information": []}


def fetch_db_reports(patient_id: Optional[int] = 1) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        params: Dict[str, Any] = {"include_text": "1"}
        if patient_id is not None:
            params["patient_id"] = patient_id
        r = requests.get(
            f"{API_URL}/api/reports",
            headers=_auth_headers(),
            params=params,
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            out = []
            for rpt in data.get("reports", []):
                out.append(
                    {
                        "db_id": rpt.get("id"),
                        "patient_id": rpt.get("patient_id"),
                        "id": rpt.get("record_uid") or f"RPT-{rpt.get('id')}",
                        "title": rpt.get("title") or rpt.get("filename"),
                        "category": rpt.get("category") or "General",
                        "date": str(rpt.get("uploaded_at") or "")[:10],
                        "lab": rpt.get("lab") or "Uploaded Lab",
                        "status": rpt.get("status") or "Uploaded",
                        "summary": rpt.get("summary") or "Stored in SQLite vault.",
                        "notes": rpt.get("summary") or "",
                        "extracted_text": rpt.get("extracted_text") or "",
                        "biomarkers": rpt.get("biomarkers") or [],
                        "missing_fields": rpt.get("missing_fields") or [],
                        "extraction_method": rpt.get("extraction_method") or "",
                        "data_category": rpt.get("data_category") or "user_entered",
                    }
                )
            return out, None
        return [], data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], _api_error(exc)["message"]


def fetch_assessments(patient_id: int = 1) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        r = requests.get(f"{API_URL}/api/assessments", headers=_auth_headers(), params={"patient_id": patient_id}, timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            out = []
            for a in data.get("assessments", []):
                syms = a.get("symptoms") or []
                out.append(
                    {
                        "id": a.get("id"),
                        "record_uid": a.get("record_uid") or f"SYM-{a.get('id')}",
                        "date": str(a.get("created_at") or "")[:10],
                        "symptoms": ", ".join(str(x) for x in syms),
                        "severity": f"{a['severity']}/10" if a.get("severity") else "Not rated",
                        "duration": a.get("duration") or "Not specified",
                        "baseline_conditions": a.get("baseline_conditions") or "",
                        "specialist": a.get("recommended_specialist") or "Pending Review",
                        "predicted_condition": a.get("predicted_condition") or "",
                        "confidence_score": a.get("confidence_score"),
                        "confidence_justified": bool(a.get("confidence_justified")),
                        "data_category": a.get("data_category") or "user_entered",
                    }
                )
            return out, None
        return [], data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], _api_error(exc)["message"]


def fetch_appointments(patient_id: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        params = {"patient_id": patient_id} if patient_id is not None else {}
        r = requests.get(f"{API_URL}/api/appointments", headers=_auth_headers(), params=params, timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            out = []
            for a in data.get("appointments", []):
                out.append(
                    {
                        "db_id": a.get("id"),
                        "patient_id": a.get("patient_id"),
                        "id": a.get("record_uid") or f"APT-{a.get('id')}",
                        "facility_id": a.get("facility_id"),
                        "facility_name": a.get("facility_name") or "Legacy record — facility not recorded",
                        "facility_address": a.get("facility_address") or "Facility address not recorded (legacy booking)",
                        "is_legacy_without_facility": bool(a.get("is_legacy_without_facility")),
                        "provider_id": a.get("provider_id"),
                        "doctor": a.get("doctor") or "Department Request",
                        "specialty": a.get("specialty") or "",
                        "date": a.get("date") or "",
                        "slot": a.get("slot") or "",
                        "appointment_type": a.get("appointment_type") or a.get("mode") or "In-Person",
                        "mode": a.get("mode") or "In-Person",
                        "booking_source": a.get("booking_source") or "MediSense Local SQLite Booking Demo",
                        "booking_status": a.get("booking_status") or a.get("status") or "Demo Request — Not Confirmed",
                        "status": a.get("status") or "Demo Request — Not Confirmed",
                        "notes": a.get("notes") or "",
                        "has_external_confirmation": bool(a.get("has_external_confirmation")),
                        "data_label": a.get("data_label") or "USER-ENTERED DATA • DEMO BOOKING REQUEST",
                        "data_category": a.get("data_category") or "user_entered",
                    }
                )
            return out, None
        return [], data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], _api_error(exc)["message"]


def save_appointment_request(
    patient_id: int,
    doctor: str,
    specialty: str,
    appt_date: str,
    slot: str,
    mode: str,
    facility_id: Optional[int] = None,
    facility_name: str = "",
    facility_address: str = "",
    provider_id: Optional[int] = None,
    appointment_type: str = "",
    notes: str = "",
    client_request_id: Optional[str] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "patient_id": patient_id,
        "doctor": doctor,
        "specialty": specialty,
        "date": appt_date,
        "slot": slot,
        "mode": mode,
        "appointment_type": appointment_type or mode,
        "facility_name": facility_name,
        "facility_address": facility_address,
        "notes": notes,
    }
    if facility_id is not None:
        payload["facility_id"] = facility_id
    if provider_id is not None:
        payload["provider_id"] = provider_id
    if client_request_id:
        payload["client_request_id"] = client_request_id
    try:
        r = requests.post(
            f"{API_URL}/api/appointments",
            headers=_auth_headers(),
            json=payload,
            timeout=5,
        )
        data = _safe_json(r)
        if r.status_code in {200, 201}:
            return {
                "status": "success",
                "appointment_id": data.get("appointment_id"),
                "record_uid": data.get("record_uid", ""),
                "booking_status": data.get("booking_status", "Demo Request — Not Confirmed"),
                "booking_source": data.get("booking_source", ""),
                "duplicate_prevented": bool(data.get("duplicate_prevented")),
            }
        return {
            "status": "error",
            "http_status": r.status_code,
            "auth_required": r.status_code in {401, 403},
            "message": data.get("message", f"HTTP {r.status_code}"),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def fetch_reminders(patient_id: int = 1) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        r = requests.get(f"{API_URL}/api/reminders", headers=_auth_headers(), params={"patient_id": patient_id}, timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("reminders", []), None
        return [], data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], _api_error(exc)["message"]


def save_reminder(patient_id: int, title: str, rtype: str, due_date: str, due_time: str, notes: str) -> Dict[str, Any]:
    try:
        r = requests.post(
            f"{API_URL}/api/reminders",
            headers=_auth_headers(),
            json={
                "patient_id": patient_id,
                "title": title,
                "reminder_type": rtype,
                "due_date": due_date,
                "due_time": due_time,
                "notes": notes,
            },
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code in {200, 201}:
            return {"status": "success", "record_uid": data.get("record_uid", "")}
        return {
            "status": "error",
            "http_status": r.status_code,
            "auth_required": r.status_code in {401, 403},
            "message": data.get("message", f"HTTP {r.status_code}"),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def fetch_emergency_contacts() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        r = requests.get(f"{API_URL}/api/emergency-contacts", timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("contacts", []), None
        return [], data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], _api_error(exc)["message"]


def fetch_nearby_facilities(
    city: str = "Bhopal",
    kind: str = "all",
    radius_km: float = 10.0,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
) -> Dict[str, Any]:
    params: Dict[str, Any] = {"city": city, "kind": kind, "radius_km": radius_km}
    if lat is not None and lon is not None:
        params["lat"] = lat
        params["lon"] = lon
    try:
        r = requests.get(f"{API_URL}/api/health-facilities/nearby", params=params, timeout=35)
        data = _safe_json(r)
        if r.status_code == 200:
            return {
                "status": "success",
                "places": data.get("facilities", []),
                "center_lat": data.get("center_lat", 23.2599),
                "center_lon": data.get("center_lon", 77.4126),
                "city_display": data.get("city_display", city),
                "source_mode": data.get("source_mode", "live_overpass"),
                "data_freshness_label": data.get("data_freshness_label", "LIVE DATA"),
                "verification_label": data.get("verification_label", "UNVERIFIED DATA"),
                "overpass_warning": data.get("overpass_warning", ""),
                "retrieved_at": data.get("retrieved_at", ""),
                "meta": data,
            }
        return {"status": "error", "places": [], "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        err = _api_error(exc)
        return {"status": "backend_unavailable", "places": [], "message": err["message"]}


def geocode_location(query: str) -> Dict[str, Any]:
    try:
        r = requests.get(f"{API_URL}/api/locations/geocode", params={"q": query}, timeout=10)
        data = _safe_json(r)
        if r.status_code == 200:
            return data
        return {"status": "error", "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        return _api_error(exc)


def fetch_route_directions(
    start_lat: float,
    start_lon: float,
    dest_lat: float,
    dest_lon: float,
    profile: str = "driving",
) -> Dict[str, Any]:
    try:
        r = requests.get(
            f"{API_URL}/api/routes/directions",
            params={
                "start_lat": start_lat,
                "start_lon": start_lon,
                "dest_lat": dest_lat,
                "dest_lon": dest_lon,
                "profile": profile,
            },
            timeout=15,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return data
        return {"status": "error", "routing_available": False, "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        err = _api_error(exc)
        err["routing_available"] = False
        return err


def fetch_facility_doctors(facility_id: int) -> Dict[str, Any]:
    try:
        r = requests.get(f"{API_URL}/api/facilities/{facility_id}/doctors", timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            return data
        return {"status": "error", "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        return _api_error(exc)


def fetch_patients_list() -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        r = requests.get(f"{API_URL}/api/patients", headers=_auth_headers(), timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("patients", []), None
        return [], data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], _api_error(exc)["message"]


def fetch_doctors_directory(name: str = "", specialty: str = "", city: str = "") -> Tuple[List[Dict[str, Any]], int, Optional[str]]:
    try:
        r = requests.get(
            f"{API_URL}/api/doctors",
            params={"q": name, "specialty": specialty, "city": city, "per_page": 50},
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("doctors", []), int(data.get("total", 0)), None
        return [], 0, data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], 0, _api_error(exc)["message"]


def fetch_facilities_directory(
    facility_type: str = "all", name: str = "", city: str = "", department: str = ""
) -> Tuple[List[Dict[str, Any]], int, Optional[str]]:
    try:
        r = requests.get(
            f"{API_URL}/api/health-facilities/search",
            params={"facility_type": facility_type, "q": name, "city": city, "department": department, "per_page": 50},
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("facilities", []), int(data.get("total", 0)), None
        return [], 0, data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], 0, _api_error(exc)["message"]


def fetch_patient_profile(patient_id: int = 1) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        r = requests.get(f"{API_URL}/api/patients/{patient_id}", headers=_auth_headers(), timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("patient"), None
        return None, data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return None, _api_error(exc)["message"]


def update_patient_profile(
    patient_id: int, full_name: str, age: int, gender: str, medical_history: List[str], current_medications: List[str]
) -> Dict[str, Any]:
    try:
        r = requests.patch(
            f"{API_URL}/api/patients/{patient_id}",
            headers=_auth_headers(),
            json={
                "full_name": full_name,
                "age": age,
                "gender": gender,
                "medical_history": medical_history,
                "current_medications": current_medications,
            },
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return {"status": "success"}
        return {
            "status": "error",
            "http_status": r.status_code,
            "auth_required": r.status_code in {401, 403},
            "message": data.get("message", f"HTTP {r.status_code}"),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def review_report(
    db_id: int,
    status: str,
    notes: str,
    extracted_text: Optional[str] = None,
    biomarkers: Optional[List[Dict[str, Any]]] = None,
    missing_fields: Optional[List[str]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"status": status, "notes": notes}
    if extracted_text is not None:
        payload["extracted_text"] = extracted_text
    if biomarkers is not None:
        payload["biomarkers"] = biomarkers
    if missing_fields is not None:
        payload["missing_fields"] = missing_fields
    try:
        r = requests.patch(
            f"{API_URL}/api/reports/{db_id}",
            headers=_auth_headers(),
            json=payload,
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return {"status": "success"}
        return {
            "status": "error",
            "http_status": r.status_code,
            "auth_required": r.status_code in {401, 403},
            "message": data.get("message", f"HTTP {r.status_code}"),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def update_appointment_status_db(db_id: int, new_status: str) -> Dict[str, Any]:
    try:
        r = requests.patch(
            f"{API_URL}/api/appointments/{db_id}",
            headers=_auth_headers(),
            json={"status": new_status},
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return {"status": "success"}
        return {
            "status": "error",
            "http_status": r.status_code,
            "auth_required": r.status_code in {401, 403},
            "message": data.get("message", f"HTTP {r.status_code}"),
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def fetch_admin_analytics(admin_token: str = "") -> Dict[str, Any]:
    try:
        hdr = _auth_headers(admin_token=admin_token)
        r = requests.get(f"{API_URL}/api/admin/analytics", headers=hdr, timeout=4)
        data = _safe_json(r)
        if r.status_code != 200:
            return {
                "status": "error",
                "http_status": r.status_code,
                "auth_required": r.status_code in {401, 403},
                "message": data.get("message", f"HTTP {r.status_code}"),
            }

        audit_logs: List[Dict[str, Any]] = []
        backups: List[Dict[str, Any]] = []
        auth_error: Optional[str] = None
        if hdr:
            r_aud = requests.get(f"{API_URL}/api/admin/audit-logs?limit=12", headers=hdr, timeout=4)
            if r_aud.status_code == 200:
                audit_logs = _safe_json(r_aud).get("audit_logs", [])
            elif r_aud.status_code in {401, 403}:
                auth_error = f"Admin authentication required for Audit Logs (HTTP {r_aud.status_code})."
            r_bak = requests.get(f"{API_URL}/api/admin/backups", headers=hdr, timeout=4)
            if r_bak.status_code == 200:
                backups = _safe_json(r_bak).get("backups", [])

        return {
            "status": "success",
            "totals": data.get("totals", {"hospitals": 0, "clinics": 0, "pharmacies": 0, "doctors": 0}),
            "facilities_by_category": (data.get("data_source_breakdown") or {}).get("facilities_by_category", {}),
            "doctors_by_category": (data.get("data_source_breakdown") or {}).get("doctors_by_category", {}),
            "last_facility_sync": (data.get("data_freshness") or {}).get("last_facility_sync", "No sync recorded"),
            "recent_searches": data.get("recent_searches", []),
            "ml_model": data.get("ml_model", {}),
            "audit_logs": audit_logs,
            "backups": backups,
            "auth_error": auth_error,
        }
    except requests.RequestException as exc:
        return _api_error(exc)


def trigger_backup(admin_token: str = "") -> Dict[str, Any]:
    hdr = _auth_headers(admin_token=admin_token)
    if not hdr:
        return {"status": "error", "message": "Enter Admin API Token or sign in as Admin first to create a backup."}
    try:
        r = requests.post(
            f"{API_URL}/api/admin/backup",
            headers=hdr,
            timeout=5,
        )
        data = _safe_json(r)
        if r.status_code == 201:
            return {"status": "success", "backup_file": data.get("backup_file", "backup.db")}
        return {"status": "error", "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        return _api_error(exc)


def verify_doctor_record(doc_id: int, approve: bool = True, admin_token: str = "") -> Dict[str, Any]:
    hdr = _auth_headers(admin_token=admin_token)
    if not hdr:
        return {"status": "error", "message": "Enter Admin API Token or sign in as Admin first to modify doctor verification."}
    try:
        r = requests.post(
            f"{API_URL}/api/admin/doctors/{doc_id}/verify",
            headers=hdr,
            json={"action": "verify" if approve else "request_docs"},
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return {"status": "success", "verification_status": data.get("verification_status", "")}
        return {"status": "error", "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        return _api_error(exc)


def register_patient(full_name: str, age: int = 20, gender: str = "Female") -> Dict[str, Any]:
    try:
        r = requests.post(
            f"{API_URL}/api/patient-info",
            headers=_auth_headers(),
            json={"full_name": full_name, "age": age, "gender": gender},
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 200:
            return {"status": "success", "patient_id": data.get("patient_id"), "record_uid": data.get("record_uid")}
        return {"status": "error", "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        return _api_error(exc)


def fetch_followups(patient_id: Optional[int] = None) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        params = {"patient_id": patient_id} if patient_id else {}
        r = requests.get(f"{API_URL}/api/followups", headers=_auth_headers(), params=params, timeout=4)
        data = _safe_json(r)
        if r.status_code == 200:
            return data.get("followups", []), None
        return [], data.get("message", f"HTTP {r.status_code}")
    except requests.RequestException as exc:
        return [], _api_error(exc)["message"]


def create_followup(
    patient_id: int, patient_name: str, follow_up_date: str, advice: str, doctor_name: str = "Dr. Ananya Sharma (Demo)"
) -> Dict[str, Any]:
    try:
        r = requests.post(
            f"{API_URL}/api/followups",
            headers=_auth_headers(),
            json={
                "patient_id": patient_id,
                "patient_name": patient_name,
                "doctor_name": doctor_name,
                "date": follow_up_date,
                "advice": advice,
            },
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 201:
            return {"status": "success", "record_uid": data.get("record_uid", "")}
        return {"status": "error", "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        return _api_error(exc)


def create_facility_record(
    name: str, area: str, facility_type: str, departments: List[str], phone: str, city: str, admin_token: str = ""
) -> Dict[str, Any]:
    hdr = _auth_headers(admin_token=admin_token)
    if not hdr:
        return {"status": "error", "message": "Enter Admin API Token or sign in as Admin first to register a facility."}
    try:
        r = requests.post(
            f"{API_URL}/api/hospitals",
            headers=hdr,
            json={
                "name": name,
                "area": area,
                "facility_type": facility_type,
                "departments": departments,
                "phone": phone,
                "city": city,
            },
            timeout=4,
        )
        data = _safe_json(r)
        if r.status_code == 201:
            return {"status": "success", "record_uid": data.get("record_uid", "")}
        return {"status": "error", "message": data.get("message", f"HTTP {r.status_code}")}
    except requests.RequestException as exc:
        return _api_error(exc)
