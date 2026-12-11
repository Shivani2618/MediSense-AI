"""OpenStreetMap Overpass & Nominatim helpers for MediSense AI.

All OpenStreetMap listings are community-contributed open data (ODbL),
not officially verified healthcare directories, and must be independently verified.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from backend.db import get_db_connection, upsert_osm_facilities

BHOPAL = (23.2599, 77.4126)

CITY_CENTER_FALLBACKS: Dict[str, Tuple[float, float]] = {
    "bhopal": (23.2599, 77.4126),
    "indore": (22.7196, 75.8577),
    "new delhi": (28.6139, 77.2090),
    "delhi": (28.6139, 77.2090),
    "mumbai": (19.0760, 72.8777),
    "bengaluru": (12.9716, 77.5946),
    "bangalore": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867),
    "pune": (18.5204, 73.8567),
    "jaipur": (26.9124, 75.7873),
    "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639),
    "lucknow": (26.8467, 80.9462),
}

OVERPASS_URLS = (
    "https://ovp.dresel.systems/api-as/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.vk.com/osm/tools/overpass/api/",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)

OSRM_DRIVING_URLS = (
    "https://router.project-osrm.org/route/v1/driving",
    "https://routing.openstreetmap.de/routed-car/route/v1/driving",
)
OSRM_WALKING_URLS = (
    "https://routing.openstreetmap.de/routed-foot/route/v1/foot",
)

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "MediSenseAI-HackathonDemo/2.1 (OpenStreetMap ODbL attribution)"
CACHE_TTL_SECONDS = 6 * 3600

_MEMORY_CACHE: Dict[Tuple[str, int, float, float], Tuple[float, List[Dict[str, Any]]]] = {}
_GEOCODE_CACHE: Dict[str, Tuple[float, float, str]] = {}


def is_valid_coord(lat: Any, lon: Any) -> bool:
    """Validate geographic coordinates are finite numbers within WGS84 bounds."""
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False
    return math.isfinite(lat_f) and math.isfinite(lon_f) and (-90.0 <= lat_f <= 90.0) and (-180.0 <= lon_f <= 180.0)


def compute_osm_route(
    start_lat: Any,
    start_lon: Any,
    dest_lat: Any,
    dest_lon: Any,
    profile: str = "driving",
) -> Dict[str, Any]:
    """Calculate road distance, travel time, and route polyline via OSRM with honest fallback."""
    if not (is_valid_coord(start_lat, start_lon) and is_valid_coord(dest_lat, dest_lon)):
        raise ValueError("Valid finite start and destination latitude/longitude coordinates are required.")

    s_lat, s_lon = float(start_lat), float(start_lon)
    d_lat, d_lon = float(dest_lat), float(dest_lon)
    norm_profile = "walking" if str(profile).strip().lower() in {"walk", "walking", "foot"} else "driving"

    osm_engine = "fossgis_osrm_foot" if norm_profile == "walking" else "fossgis_osrm_car"
    osm_directions_url = (
        f"https://www.openstreetmap.org/directions?engine={osm_engine}"
        f"&route={s_lat:.6f}%2C{s_lon:.6f}%3B{d_lat:.6f}%2C{d_lon:.6f}"
    )
    approx_km = haversine_km(s_lat, s_lon, d_lat, d_lon)
    endpoints = OSRM_WALKING_URLS if norm_profile == "walking" else OSRM_DRIVING_URLS
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    errors: List[str] = []
    for base in endpoints:
        url = f"{base}/{s_lon:.6f},{s_lat:.6f};{d_lon:.6f},{d_lat:.6f}"
        try:
            resp = requests.get(
                url,
                params={"overview": "full", "geometries": "geojson"},
                headers=headers,
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("code") == "Ok" and data.get("routes"):
                route = data["routes"][0]
                dist_km = round(float(route["distance"]) / 1000.0, 2)
                dur_mins = max(1, round(float(route["duration"]) / 60.0))
                coords_raw = (route.get("geometry") or {}).get("coordinates") or []
                route_coords = [
                    [float(pt[1]), float(pt[0])]
                    for pt in coords_raw
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2 and is_valid_coord(pt[1], pt[0])
                ]
                return {
                    "routing_available": True,
                    "routing_service": "OSRM Road Routing API",
                    "profile": norm_profile,
                    "road_distance_km": dist_km,
                    "duration_minutes": dur_mins,
                    "straight_line_approx_km": approx_km,
                    "route_coords": route_coords,
                    "osm_directions_url": osm_directions_url,
                    "data_label": "LIVE DATA",
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "message": f"Live {norm_profile} road route calculated via OSRM.",
                }
            errors.append(f"{base}: OSRM code={data.get('code')}")
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            errors.append(f"{base}: {type(exc).__name__}: {exc}")

    return {
        "routing_available": False,
        "routing_service": "Unavailable",
        "profile": norm_profile,
        "road_distance_km": None,
        "duration_minutes": None,
        "straight_line_approx_km": approx_km,
        "route_coords": [],
        "osm_directions_url": osm_directions_url,
        "data_label": "UNAVAILABLE",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "message": (
            "Live road routing (OSRM) is unavailable or timed out. "
            "Showing approximate straight-line distance only — NOT road distance or travel time."
        ),
        "error_detail": "; ".join(errors[-2:]),
    }


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two coordinates in kilometers."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return round(2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a)), 2)


def geocode_city(city_name: str) -> Tuple[float, float, str]:
    """Resolve a city name to (lat, lon, display_name) via Nominatim with safe fallback."""
    cleaned = (city_name or "Bhopal").strip()
    key = cleaned.lower()
    if key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[key]

    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={"q": cleaned, "format": "json", "limit": 1},
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=8,
        )
        resp.raise_for_status()
        items = resp.json()
        if isinstance(items, list) and items:
            lat = float(items[0]["lat"])
            lon = float(items[0]["lon"])
            display = items[0].get("display_name", cleaned)
            _GEOCODE_CACHE[key] = (lat, lon, display)
            return lat, lon, display
    except (requests.RequestException, ValueError, KeyError, TypeError):
        pass

    if key in CITY_CENTER_FALLBACKS:
        lat, lon = CITY_CENTER_FALLBACKS[key]
        res = (lat, lon, f"{cleaned.title()} (Default city center coordinates)")
        _GEOCODE_CACHE[key] = res
        return res

    raise ValueError(
        f"Could not locate '{cleaned}' via OpenStreetMap Nominatim. Try a major city name such as Bhopal, Indore, Delhi, Mumbai, or Bengaluru."
    )


def _build_selector(kind: str) -> str:
    if kind == "hospital":
        return (
            'node["amenity"="hospital"](around:{r},{lat},{lon});'
            'way["amenity"="hospital"](around:{r},{lat},{lon});'
            'relation["amenity"="hospital"](around:{r},{lat},{lon});'
        )
    if kind == "clinic":
        return (
            'node["amenity"~"^(clinic|doctors)$"](around:{r},{lat},{lon});'
            'way["amenity"~"^(clinic|doctors)$"](around:{r},{lat},{lon});'
            'relation["amenity"~"^(clinic|doctors)$"](around:{r},{lat},{lon});'
        )
    if kind == "hospitals_and_clinics":
        return (
            'node["amenity"~"^(hospital|clinic|doctors)$"](around:{r},{lat},{lon});'
            'way["amenity"~"^(hospital|clinic|doctors)$"](around:{r},{lat},{lon});'
            'relation["amenity"~"^(hospital|clinic|doctors)$"](around:{r},{lat},{lon});'
        )
    if kind == "pharmacy":
        return (
            'node["amenity"="pharmacy"](around:{r},{lat},{lon});'
            'way["amenity"="pharmacy"](around:{r},{lat},{lon});'
            'relation["amenity"="pharmacy"](around:{r},{lat},{lon});'
        )
    if kind == "all":
        return (
            'node["amenity"~"^(hospital|clinic|doctors|pharmacy)$"](around:{r},{lat},{lon});'
            'way["amenity"~"^(hospital|clinic|doctors|pharmacy)$"](around:{r},{lat},{lon});'
            'relation["amenity"~"^(hospital|clinic|doctors|pharmacy)$"](around:{r},{lat},{lon});'
        )
    raise ValueError(
        "kind must be one of: hospital, clinic, pharmacy, hospitals_and_clinics, all"
    )


def _parse_overpass_elements(
    elements: List[Dict[str, Any]], center_lat: float, center_lon: float, default_city: str
) -> List[Dict[str, Any]]:
    places: List[Dict[str, Any]] = []
    seen_ids = set()

    for item in elements:
        osm_type = item.get("type", "node")
        osm_num = item.get("id")
        osm_id = f"{osm_type}/{osm_num}" if osm_num is not None else ""
        if osm_id and osm_id in seen_ids:
            continue

        tags = item.get("tags", {}) or {}
        center = item.get("center", {}) or {}
        lat_v = item.get("lat", center.get("lat"))
        lon_v = item.get("lon", center.get("lon"))
        if lat_v is None or lon_v is None:
            continue

        try:
            lat_f = float(lat_v)
            lon_f = float(lon_v)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
            continue
        if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
            continue

        amenity = str(tags.get("amenity", "")).lower()
        if amenity == "pharmacy":
            category = "pharmacy"
        elif amenity in {"clinic", "doctors"}:
            category = "clinic"
        else:
            category = "hospital"

        addr_parts = [
            tags.get("addr:housenumber"),
            tags.get("addr:street"),
            tags.get("addr:suburb"),
            tags.get("addr:city") or default_city,
            tags.get("addr:postcode"),
        ]
        address = tags.get("addr:full") or ", ".join(str(x).strip() for x in addr_parts if x)

        phone = tags.get("phone") or tags.get("contact:phone") or tags.get("mobile") or ""
        name = tags.get("name") or tags.get("official_name") or f"Unnamed OSM {category.title()}"
        dist_km = haversine_km(center_lat, center_lon, lat_f, lon_f)

        if osm_id:
            seen_ids.add(osm_id)

        places.append(
            {
                "osm_id": osm_id,
                "name": str(name).strip(),
                "category": category,
                "lat": lat_f,
                "lon": lon_f,
                "distance_km": dist_km,
                "address": str(address).strip(),
                "phone": str(phone).strip(),
                "opening_hours": str(tags.get("opening_hours", "")).strip(),
                "specialty": str(tags.get("healthcare:speciality", "")).strip(),
                "is_verified": False,
                "data_category": "open_source",
                "data_label": "LIVE DATA",
                "verification_label": "UNVERIFIED DATA",
                "license": "ODbL 1.0 (OpenStreetMap)",
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "source": "OpenStreetMap community data (Unverified — verify before visiting)",
            }
        )

    places.sort(key=lambda x: x["distance_km"])
    return places


def _load_sqlite_osm_fallback(
    kind: str, center_lat: float, center_lon: float, radius_m: int
) -> List[Dict[str, Any]]:
    """Load previously cached open_source OSM records from SQLite when Overpass is unreachable."""
    radius_km = radius_m / 1000.0
    conn = get_db_connection()
    results: List[Dict[str, Any]] = []
    try:
        if kind in {"hospital", "clinic", "hospitals_and_clinics", "all"}:
            rows = conn.execute(
                """
                SELECT id, name, facility_type, address, phone, latitude, longitude, osm_id, retrieved_at, updated_at
                FROM hospitals
                WHERE data_category = 'open_source' AND latitude IS NOT NULL AND longitude IS NOT NULL
                """
            ).fetchall()
            for r in rows:
                ftype = r["facility_type"] or "hospital"
                if kind == "hospital" and ftype != "hospital":
                    continue
                if kind == "clinic" and ftype != "clinic":
                    continue
                dist = haversine_km(center_lat, center_lon, float(r["latitude"]), float(r["longitude"]))
                if dist <= radius_km:
                    results.append(
                        {
                            "facility_id": r["id"],
                            "osm_id": r["osm_id"] or "",
                            "name": r["name"],
                            "category": ftype,
                            "lat": float(r["latitude"]),
                            "lon": float(r["longitude"]),
                            "distance_km": dist,
                            "address": r["address"] or "",
                            "phone": r["phone"] or "",
                            "opening_hours": "",
                            "specialty": "",
                            "is_verified": False,
                            "data_category": "open_source",
                            "data_label": "CACHED DATA",
                            "verification_label": "UNVERIFIED DATA",
                            "cached_fallback": True,
                            "retrieved_at": r["retrieved_at"] or r["updated_at"] or "",
                            "source": "OpenStreetMap cached snapshot in SQLite (Unverified — live API unavailable)",
                        }
                    )

        if kind in {"pharmacy", "all"}:
            rows = conn.execute(
                """
                SELECT id, name, address, phone, latitude, longitude, opening_hours, osm_id, retrieved_at, created_at
                FROM medical_stores
                WHERE data_category = 'open_source' AND latitude IS NOT NULL AND longitude IS NOT NULL
                """
            ).fetchall()
            for r in rows:
                dist = haversine_km(center_lat, center_lon, float(r["latitude"]), float(r["longitude"]))
                if dist <= radius_km:
                    results.append(
                        {
                            "facility_id": r["id"],
                            "osm_id": r["osm_id"] or "",
                            "name": r["name"],
                            "category": "pharmacy",
                            "lat": float(r["latitude"]),
                            "lon": float(r["longitude"]),
                            "distance_km": dist,
                            "address": r["address"] or "",
                            "phone": r["phone"] or "",
                            "opening_hours": r["opening_hours"] or "",
                            "specialty": "",
                            "is_verified": False,
                            "data_category": "open_source",
                            "data_label": "CACHED DATA",
                            "verification_label": "UNVERIFIED DATA",
                            "cached_fallback": True,
                            "retrieved_at": r["retrieved_at"] or r["created_at"] or "",
                            "source": "OpenStreetMap cached snapshot in SQLite (Unverified — live API unavailable)",
                        }
                    )
    finally:
        conn.close()

    results.sort(key=lambda x: x["distance_km"])
    return results


def find_osm_places_with_meta(
    kind: str = "hospital",
    radius_m: int = 12000,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    city: str = "Bhopal",
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Query Overpass API and return places plus center coordinates, source mode, and retrieval timestamp."""
    if lat is None or lon is None:
        center_lat, center_lon, city_display = geocode_city(city)
    else:
        center_lat, center_lon = float(lat), float(lon)
        city_display = city or "Selected coordinates"

    radius_clamped = max(1000, min(50000, int(radius_m)))
    cache_key = (kind, radius_clamped, round(center_lat, 3), round(center_lon, 3))
    now_ts = time.time()
    if not force_refresh and cache_key in _MEMORY_CACHE:
        cached_at, cached_places = _MEMORY_CACHE[cache_key]
        if now_ts - cached_at < CACHE_TTL_SECONDS:
            tagged = [{**p, "data_label": "CACHED DATA", "verification_label": "UNVERIFIED DATA"} for p in cached_places]
            return {
                "places": tagged,
                "center_lat": center_lat,
                "center_lon": center_lon,
                "city_display": city_display,
                "source_mode": "memory_cache",
                "data_freshness_label": "CACHED DATA",
                "verification_label": "UNVERIFIED DATA",
                "retrieved_at": datetime.fromtimestamp(cached_at, tz=timezone.utc).isoformat(),
            }

    all_key = ("all", radius_clamped, round(center_lat, 3), round(center_lon, 3))
    if not force_refresh and kind != "all" and all_key in _MEMORY_CACHE:
        cached_at, cached_all = _MEMORY_CACHE[all_key]
        if now_ts - cached_at < CACHE_TTL_SECONDS:
            allowed = {"hospital", "clinic"} if kind == "hospitals_and_clinics" else {kind}
            filtered = [
                {**p, "data_label": "CACHED DATA", "verification_label": "UNVERIFIED DATA"}
                for p in cached_all
                if p.get("category") in allowed
            ]
            _MEMORY_CACHE[cache_key] = (cached_at, filtered)
            return {
                "places": filtered,
                "center_lat": center_lat,
                "center_lon": center_lon,
                "city_display": city_display,
                "source_mode": "memory_cache",
                "data_freshness_label": "CACHED DATA",
                "verification_label": "UNVERIFIED DATA",
                "retrieved_at": datetime.fromtimestamp(cached_at, tz=timezone.utc).isoformat(),
            }

    selector = _build_selector(kind)
    query = (
        "[out:json][timeout:30];("
        + selector.format(r=radius_clamped, lat=center_lat, lon=center_lon)
        + ");out center tags;"
    )
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}

    payload = None
    errors: List[str] = []
    deadline = time.monotonic() + 20.0

    for endpoint in OVERPASS_URLS:
        if time.monotonic() > deadline:
            errors.append("Overpass mirror loop reached 20s fallback budget.")
            break
        try:
            response = requests.post(
                endpoint,
                data={"data": query},
                headers=headers,
                timeout=(4, 12),
            )
            if response.status_code in {429, 502, 503, 504}:
                errors.append(f"{endpoint}: HTTP {response.status_code}")
                continue

            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or data.get("error"):
                raise RuntimeError(
                    str(data.get("error", "Invalid Overpass response"))
                    if isinstance(data, dict)
                    else "Invalid JSON response"
                )
            if not isinstance(data.get("elements"), list):
                raise RuntimeError("Overpass response missing 'elements' list")

            payload = data
            break
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            errors.append(f"{endpoint}: {type(exc).__name__}: {exc}")

    if payload is None:
        fallback = _load_sqlite_osm_fallback(kind, center_lat, center_lon, radius_clamped)
        if fallback:
            latest_cached_ts = max((p.get("retrieved_at") or "" for p in fallback), default="")
            return {
                "places": fallback,
                "center_lat": center_lat,
                "center_lon": center_lon,
                "city_display": city_display,
                "source_mode": "sqlite_cached_fallback",
                "data_freshness_label": "CACHED DATA",
                "verification_label": "UNVERIFIED DATA",
                "overpass_warning": "Live Overpass API unreachable/timed out; serving locally cached SQLite OSM snapshot.",
                "retrieved_at": latest_cached_ts or datetime.now(timezone.utc).isoformat(),
            }
        raise RuntimeError(
            "All Overpass endpoints failed and no cached SQLite OSM snapshot is available:\n"
            + "\n".join(errors[-6:])
        )

    places = _parse_overpass_elements(
        payload.get("elements", []), center_lat, center_lon, city or "Bhopal"
    )
    _MEMORY_CACHE[cache_key] = (now_ts, places)

    try:
        upsert_osm_facilities(places, city=city or "Bhopal")
        # Attach local SQLite facility_id where present for downstream booking linkage
        osm_ids = [p.get("osm_id") for p in places if p.get("osm_id")]
        if osm_ids:
            conn = get_db_connection()
            try:
                id_map = {
                    r["osm_id"]: r["id"]
                    for r in conn.execute("SELECT id, osm_id FROM hospitals WHERE osm_id IS NOT NULL").fetchall()
                }
                for p in places:
                    if p.get("category") != "pharmacy" and p.get("osm_id") in id_map:
                        p["facility_id"] = id_map[p["osm_id"]]
            finally:
                conn.close()
    except Exception:
        pass

    return {
        "places": places,
        "center_lat": center_lat,
        "center_lon": center_lon,
        "city_display": city_display,
        "source_mode": "live_overpass",
        "data_freshness_label": "LIVE DATA",
        "verification_label": "UNVERIFIED DATA",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
    }


def find_osm_places(
    kind: str = "hospital",
    radius_m: int = 12000,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    city: str = "Bhopal",
    force_refresh: bool = False,
) -> List[Dict[str, Any]]:
    """Query Overpass API with caching, endpoint rotation, retry, and SQLite fallback."""
    return find_osm_places_with_meta(
        kind=kind,
        radius_m=radius_m,
        lat=lat,
        lon=lon,
        city=city,
        force_refresh=force_refresh,
    )["places"]
