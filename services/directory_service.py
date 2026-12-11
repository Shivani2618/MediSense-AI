"""Structured Doctor, Hospital, Clinic & Pharmacy Directory service over SQLite."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from backend.db import get_db_connection, log_search_event
from backend.models import DATA_CATEGORY_LABELS, DATA_CATEGORY_OPEN_SOURCE, DATA_CATEGORY_USER_ENTERED, DATA_CATEGORY_VERIFIED
from osm_services import geocode_city, haversine_km


def _format_rating(rating: Any, source: Optional[str], rating_date: Optional[str], is_verified: int) -> Dict[str, Any]:
    if rating is not None and is_verified:
        return {
            "rating": float(rating),
            "rating_display": f"{float(rating):.1f} ★",
            "rating_source": source or "Verified public registry",
            "rating_date": rating_date or "Unknown date",
            "has_verified_rating": True,
        }
    return {
        "rating": None,
        "rating_display": "Not enough verified rating data",
        "rating_source": source or "Not enough verified rating data",
        "rating_date": None,
        "has_verified_rating": False,
    }


def _row_to_facility(row, ref_lat: Optional[float] = None, ref_lon: Optional[float] = None) -> Dict[str, Any]:
    lat = row["latitude"]
    lon = row["longitude"]
    dist = row["distance_km"]
    if ref_lat is not None and ref_lon is not None and lat is not None and lon is not None:
        dist = haversine_km(ref_lat, ref_lon, float(lat), float(lon))

    depts = []
    if row["departments"]:
        try:
            depts = json.loads(row["departments"])
        except Exception:
            depts = [str(row["departments"])]

    cat = row["data_category"] or "open_source"
    data_label = (
        "VERIFIED OFFICIAL DATA" if row["is_verified"] else
        ("USER-ENTERED DATA" if cat == DATA_CATEGORY_USER_ENTERED else
         ("DEMO DATA" if row["is_demo"] else "CACHED DATA"))
    )
    verification_label = "VERIFIED" if row["is_verified"] else "UNVERIFIED DATA"
    rating_info = _format_rating(
        row["rating"], row["rating_source"], row["rating_date"], int(row["is_verified"] or 0)
    )
    return {
        "id": row["id"],
        "facility_id": row["id"],
        "record_uid": row["record_uid"],
        "name": row["name"],
        "facility_type": row["facility_type"] or "hospital",
        "city": row["city"] or "Bhopal",
        "area": row["area"],
        "address": row["address"] or "",
        "departments": depts,
        "phone": row["phone"] or "",
        "latitude": lat,
        "longitude": lon,
        "distance_km": dist,
        **rating_info,
        "is_verified": bool(row["is_verified"]),
        "is_demo": bool(row["is_demo"]),
        "data_category": cat,
        "data_label": data_label,
        "verification_label": verification_label,
        "category_label": DATA_CATEGORY_LABELS.get(cat, cat),
        "data_source": row["data_source"] or "OpenStreetMap (Overpass API)",
        "source_url": row["source_url"] or "",
        "license": row["license"] if "license" in row.keys() and row["license"] else (
            "ODbL 1.0 (OpenStreetMap)" if cat == "open_source" else "Internal / Demo"
        ),
        "retrieved_at": row["retrieved_at"] if "retrieved_at" in row.keys() else row["updated_at"],
        "osm_id": row["osm_id"] or "",
        "updated_at": row["updated_at"] or row["created_at"],
    }


def _row_to_pharmacy(row, ref_lat: Optional[float] = None, ref_lon: Optional[float] = None) -> Dict[str, Any]:
    lat = row["latitude"]
    lon = row["longitude"]
    dist = None
    if ref_lat is not None and ref_lon is not None and lat is not None and lon is not None:
        dist = haversine_km(ref_lat, ref_lon, float(lat), float(lon))
    cat = row["data_category"] or "open_source"
    data_label = "VERIFIED OFFICIAL DATA" if row["is_verified"] else (
        "CACHED DATA" if cat == DATA_CATEGORY_OPEN_SOURCE else "DEMO DATA"
    )
    return {
        "id": row["id"],
        "facility_id": row["id"],
        "record_uid": row["record_uid"],
        "name": row["name"],
        "facility_type": "pharmacy",
        "city": row["city"] or "Bhopal",
        "area": row["area"],
        "address": row["address"] or "",
        "phone": row["phone"] or "",
        "opening_hours": row["opening_hours"] or "",
        "latitude": lat,
        "longitude": lon,
        "distance_km": dist,
        "rating": None,
        "rating_display": "Not enough verified rating data",
        "has_verified_rating": False,
        "is_verified": bool(row["is_verified"]),
        "is_demo": bool(row["is_demo"]),
        "data_category": cat,
        "data_label": data_label,
        "verification_label": "VERIFIED" if row["is_verified"] else "UNVERIFIED DATA",
        "category_label": DATA_CATEGORY_LABELS.get(cat, cat),
        "data_source": row["data_source"] or "OpenStreetMap (Overpass API)",
        "license": row["license"] if "license" in row.keys() and row["license"] else "ODbL 1.0 (OpenStreetMap)",
        "retrieved_at": row["retrieved_at"] if "retrieved_at" in row.keys() else row["created_at"],
        "osm_id": row["osm_id"] or "",
    }


def _row_to_doctor(row) -> Dict[str, Any]:
    cat = row["data_category"] or "synthetic_demo"
    rating_info = _format_rating(
        row["rating"], row["rating_source"], row["rating_date"], int(row["is_verified"] or 0)
    )
    return {
        "id": row["id"],
        "record_uid": row["record_uid"],
        "name": row["name"],
        "specialty": row["specialty"],
        "qualification": row["qualification"] or "",
        "registration_number": row["registration_number"] or "",
        "experience_years": row["experience_years"],
        "hospital_id": row["hospital_id"] if "hospital_id" in row.keys() else None,
        "hospital": row["hospital_name"] or "",
        "city": row["city"] or "Bhopal",
        "fee": row["consultation_fee"] or "",
        "availability": row["availability"] or "",
        "bio": row["bio"] or "",
        **rating_info,
        "is_verified": bool(row["is_verified"]),
        "verification_status": row["verification_status"] or "Unverified Demo",
        "data_category": cat,
        "data_label": "VERIFIED OFFICIAL DATA" if row["is_verified"] else "DEMO DATA",
        "verification_label": "VERIFIED" if row["is_verified"] else "UNVERIFIED DATA",
        "category_label": DATA_CATEGORY_LABELS.get(cat, cat),
        "data_source": row["data_source"] or "MediSense Synthetic Demo Directory",
        "created_at": row["created_at"],
    }


def query_facilities(
    facility_type: Optional[str] = None,
    name_query: str = "",
    city: str = "",
    department: str = "",
    data_category: str = "",
    sort_by: str = "distance",
    page: int = 1,
    per_page: int = 20,
    ref_lat: Optional[float] = None,
    ref_lon: Optional[float] = None,
    max_distance_km: Optional[float] = None,
    endpoint_label: str = "/api/health-facilities",
) -> Tuple[List[Dict[str, Any]], int]:
    """Unified search/filter/pagination across hospitals, clinics, and pharmacies."""
    conn = get_db_connection()
    items: List[Dict[str, Any]] = []
    try:
        include_hospitals = facility_type in (None, "", "all", "hospital", "clinic", "hospitals_and_clinics")
        include_pharmacies = facility_type in (None, "", "all", "pharmacy")

        if include_hospitals:
            q = "SELECT * FROM hospitals WHERE 1=1"
            params: List[Any] = []
            if facility_type in ("hospital", "clinic"):
                q += " AND LOWER(facility_type) = ?"
                params.append(facility_type.lower())
            elif facility_type == "hospitals_and_clinics":
                q += " AND LOWER(COALESCE(facility_type, 'hospital')) IN ('hospital', 'clinic')"
            if name_query:
                q += " AND (LOWER(name) LIKE ? OR LOWER(COALESCE(address, '')) LIKE ? OR LOWER(area) LIKE ?)"
                like = f"%{name_query.lower()}%"
                params.extend([like, like, like])
            if city:
                q += " AND (LOWER(city) LIKE ? OR LOWER(COALESCE(address, '')) LIKE ?)"
                clike = f"%{city.lower()}%"
                params.extend([clike, clike])
            if department:
                q += " AND LOWER(COALESCE(departments, '')) LIKE ?"
                params.append(f"%{department.lower()}%")
            if data_category:
                q += " AND data_category = ?"
                params.append(data_category)

            rows = conn.execute(q, params).fetchall()
            for r in rows:
                items.append(_row_to_facility(r, ref_lat=ref_lat, ref_lon=ref_lon))

        if include_pharmacies and not department:
            q = "SELECT * FROM medical_stores WHERE 1=1"
            params = []
            if name_query:
                q += " AND (LOWER(name) LIKE ? OR LOWER(COALESCE(address, '')) LIKE ? OR LOWER(area) LIKE ?)"
                like = f"%{name_query.lower()}%"
                params.extend([like, like, like])
            if city:
                q += " AND (LOWER(city) LIKE ? OR LOWER(COALESCE(address, '')) LIKE ?)"
                clike = f"%{city.lower()}%"
                params.extend([clike, clike])
            if data_category:
                q += " AND data_category = ?"
                params.append(data_category)
            rows = conn.execute(q, params).fetchall()
            for r in rows:
                items.append(_row_to_pharmacy(r, ref_lat=ref_lat, ref_lon=ref_lon))
    finally:
        conn.close()

    if max_distance_km is not None:
        items = [
            it for it in items
            if it.get("distance_km") is not None and float(it["distance_km"]) <= float(max_distance_km)
        ]

    if sort_by == "name":
        items.sort(key=lambda x: x["name"].lower())
    elif sort_by == "rating":
        items.sort(key=lambda x: (x.get("rating") is not None, x.get("rating") or 0.0), reverse=True)
    else:
        items.sort(key=lambda x: (x.get("distance_km") is None, x.get("distance_km") or 99999.0))

    total = len(items)
    log_search_event(endpoint_label, name_query, city, facility_type or "all", total)

    page = max(1, int(page))
    per_page = max(1, min(100, int(per_page)))
    start = (page - 1) * per_page
    return items[start : start + per_page], total


def get_facility_by_id(facility_id: int, expected_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        if expected_type == "pharmacy":
            row = conn.execute("SELECT * FROM medical_stores WHERE id = ?", (facility_id,)).fetchone()
            return _row_to_pharmacy(row) if row else None

        q = "SELECT * FROM hospitals WHERE id = ?"
        params: List[Any] = [facility_id]
        if expected_type in ("hospital", "clinic"):
            q += " AND LOWER(facility_type) = ?"
            params.append(expected_type)
        row = conn.execute(q, params).fetchone()
        return _row_to_facility(row) if row else None
    finally:
        conn.close()


def query_doctors(
    name_query: str = "",
    city: str = "",
    specialty: str = "",
    verified_only: bool = False,
    page: int = 1,
    per_page: int = 20,
) -> Tuple[List[Dict[str, Any]], int]:
    conn = get_db_connection()
    try:
        q = "SELECT * FROM doctors WHERE 1=1"
        params: List[Any] = []
        if name_query:
            q += " AND (LOWER(name) LIKE ? OR LOWER(COALESCE(hospital_name, '')) LIKE ? OR LOWER(specialty) LIKE ?)"
            like = f"%{name_query.lower()}%"
            params.extend([like, like, like])
        if city:
            q += " AND LOWER(city) LIKE ?"
            params.append(f"%{city.lower()}%")
        if specialty and specialty.lower() != "all":
            q += " AND LOWER(specialty) LIKE ?"
            params.append(f"%{specialty.lower()}%")
        if verified_only:
            q += " AND is_verified = 1"
        q += " ORDER BY is_verified DESC, name ASC"
        rows = conn.execute(q, params).fetchall()
    finally:
        conn.close()

    all_docs = [_row_to_doctor(r) for r in rows]
    total = len(all_docs)
    log_search_event("/api/doctors", name_query, city, specialty or "all", total)

    page = max(1, int(page))
    per_page = max(1, min(100, int(per_page)))
    start = (page - 1) * per_page
    return all_docs[start : start + per_page], total


def get_doctor_by_id(doctor_id: int) -> Optional[Dict[str, Any]]:
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT * FROM doctors WHERE id = ?", (doctor_id,)).fetchone()
        return _row_to_doctor(row) if row else None
    finally:
        conn.close()


def resolve_reference_coords(city: str = "", lat: Optional[float] = None, lon: Optional[float] = None) -> Tuple[Optional[float], Optional[float], str]:
    if lat is not None and lon is not None:
        return float(lat), float(lon), "Provided coordinates"
    if city:
        c_lat, c_lon, disp = geocode_city(city)
        return c_lat, c_lon, disp
    return None, None, ""


STANDARD_BOOKING_DEPARTMENTS = [
    "General Medicine",
    "Cardiology",
    "Dermatology",
    "Endocrinology",
    "Gastroenterology",
    "Neurology",
    "Orthopedics",
    "Pulmonology",
]


def get_facility_doctors_and_departments(facility_id: int) -> Optional[Dict[str, Any]]:
    """Return ONLY truly linked facility doctors (never invent links) plus department & labeled demo options."""
    facility = get_facility_by_id(facility_id)
    if not facility:
        return None
    conn = get_db_connection()
    try:
        associated_rows = conn.execute(
            "SELECT * FROM doctors WHERE hospital_id = ? ORDER BY is_verified DESC, name ASC",
            (facility_id,),
        ).fetchall()
        associated = [_row_to_doctor(r) for r in associated_rows]

        # Separately return unlinked sample demo doctors strictly labeled as DEMO DATA not linked to facility
        demo_rows = conn.execute(
            "SELECT * FROM doctors WHERE hospital_id IS NULL ORDER BY name ASC"
        ).fetchall()
        sample_demo = [
            {
                **_row_to_doctor(r),
                "associated_with_selected_facility": False,
                "association_note": "DEMO DATA — Sample clinician only; NOT verified to practice at this facility.",
            }
            for r in demo_rows
        ]
    finally:
        conn.close()

    raw_depts = [d.strip() for d in (facility.get("departments") or []) if str(d).strip()]
    depts = list(dict.fromkeys(raw_depts + STANDARD_BOOKING_DEPARTMENTS))
    return {
        "facility": facility,
        "has_verified_facility_doctors": len(associated) > 0,
        "associated_doctors": associated,
        "sample_demo_doctors": sample_demo,
        "booking_departments": depts,
    }
