"""SQLite database layer with provenance tracking, migrations, audit logs, and backup/restore."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
from typing import Any, Dict, List, Optional
import uuid

from werkzeug.security import generate_password_hash

from backend.config import settings
from backend.models import (
    DATA_CATEGORY_OPEN_SOURCE,
    DATA_CATEGORY_SYNTHETIC_DEMO,
    DATA_CATEGORY_USER_ENTERED,
    DATA_CATEGORY_VERIFIED,
    VALID_DATA_CATEGORIES,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get_db_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = Path(db_path) if db_path else settings.DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    cols = {
        row["name"]
        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
    }
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def initialize_database(db_path: Optional[Path] = None) -> None:
    """Create tables, run safe non-destructive migrations, and seed clearly labeled demo/public baselines."""
    conn = get_db_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                full_name TEXT DEFAULT 'Demo Patient',
                age INTEGER NOT NULL,
                gender TEXT,
                medical_history TEXT,
                current_medications TEXT,
                data_category TEXT DEFAULT 'user_entered',
                data_source TEXT DEFAULT 'Patient Portal / API Input',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS symptom_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                patient_id INTEGER NOT NULL,
                symptoms TEXT NOT NULL,
                duration TEXT,
                severity INTEGER,
                notes TEXT,
                age INTEGER,
                gender TEXT,
                feeling TEXT,
                baseline_conditions TEXT,
                red_flag_check TEXT,
                client_request_id TEXT,
                data_category TEXT DEFAULT 'user_entered',
                data_source TEXT DEFAULT 'Health Assessment Form',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(id)
            );

            CREATE TABLE IF NOT EXISTS lab_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                patient_id INTEGER,
                title TEXT,
                category TEXT DEFAULT 'General',
                lab_name TEXT,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_hash TEXT,
                extracted_text TEXT,
                parsed_biomarkers TEXT,
                missing_fields TEXT,
                extraction_method TEXT,
                status TEXT DEFAULT 'Uploaded',
                clinician_notes TEXT,
                data_category TEXT DEFAULT 'user_entered',
                data_source TEXT DEFAULT 'User Report Upload',
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(id)
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                patient_id INTEGER NOT NULL,
                symptom_record_id INTEGER,
                predicted_condition TEXT,
                recommended_specialist TEXT,
                confidence_score REAL,
                confidence_justified INTEGER DEFAULT 0,
                model_version TEXT,
                model_type TEXT DEFAULT 'trained_ml_model',
                top_predictions_json TEXT,
                disclaimer TEXT DEFAULT 'AI screening result, not a medical diagnosis.',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(id)
            );

            CREATE TABLE IF NOT EXISTS hospitals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                name TEXT NOT NULL,
                facility_type TEXT DEFAULT 'hospital',
                city TEXT DEFAULT 'Bhopal',
                area TEXT NOT NULL,
                address TEXT,
                departments TEXT,
                phone TEXT,
                latitude REAL,
                longitude REAL,
                rating REAL,
                rating_source TEXT,
                rating_date TEXT,
                distance_km REAL,
                is_demo INTEGER DEFAULT 0,
                is_verified INTEGER DEFAULT 0,
                data_category TEXT DEFAULT 'open_source',
                data_source TEXT DEFAULT 'OpenStreetMap (Overpass API)',
                source_url TEXT DEFAULT 'https://www.openstreetmap.org/copyright',
                osm_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS doctors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                name TEXT NOT NULL,
                specialty TEXT NOT NULL,
                qualification TEXT,
                registration_number TEXT,
                experience_years INTEGER,
                hospital_id INTEGER,
                hospital_name TEXT,
                city TEXT DEFAULT 'Bhopal',
                consultation_fee TEXT,
                availability TEXT,
                bio TEXT,
                rating REAL,
                rating_source TEXT,
                rating_date TEXT,
                is_verified INTEGER DEFAULT 0,
                verification_status TEXT DEFAULT 'Unverified Demo',
                data_category TEXT DEFAULT 'synthetic_demo',
                data_source TEXT DEFAULT 'MediSense Synthetic Demo Directory',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (hospital_id) REFERENCES hospitals(id)
            );

            CREATE TABLE IF NOT EXISTS appointment_slots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hospital_id INTEGER NOT NULL,
                slot_date TEXT NOT NULL,
                slot_time TEXT NOT NULL,
                is_available INTEGER DEFAULT 1,
                FOREIGN KEY (hospital_id) REFERENCES hospitals(id),
                UNIQUE(hospital_id, slot_date, slot_time)
            );

            CREATE TABLE IF NOT EXISTS appointments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                patient_id INTEGER NOT NULL,
                hospital_id INTEGER,
                facility_id INTEGER,
                facility_name TEXT,
                facility_address TEXT,
                provider_id INTEGER,
                doctor_name TEXT,
                specialty TEXT,
                slot_id INTEGER UNIQUE,
                appointment_date TEXT,
                slot_time TEXT,
                mode TEXT DEFAULT 'In-Person Clinic Visit',
                appointment_type TEXT DEFAULT 'In-Person',
                booking_source TEXT DEFAULT 'MediSense Local SQLite Booking Demo',
                booking_status TEXT DEFAULT 'Demo Request — Not Confirmed',
                status TEXT DEFAULT 'Demo Request — Not Confirmed',
                notes TEXT,
                client_request_id TEXT,
                data_category TEXT DEFAULT 'user_entered',
                data_source TEXT DEFAULT 'Patient Booking Request',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(id),
                FOREIGN KEY (facility_id) REFERENCES hospitals(id),
                FOREIGN KEY (provider_id) REFERENCES doctors(id)
            );

            CREATE TABLE IF NOT EXISTS medical_stores (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                name TEXT NOT NULL,
                city TEXT DEFAULT 'Bhopal',
                area TEXT NOT NULL,
                address TEXT,
                phone TEXT,
                latitude REAL,
                longitude REAL,
                opening_hours TEXT,
                is_demo INTEGER DEFAULT 0,
                is_verified INTEGER DEFAULT 0,
                data_category TEXT DEFAULT 'open_source',
                data_source TEXT DEFAULT 'OpenStreetMap (Overpass API)',
                osm_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS medicines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                category TEXT
            );

            CREATE TABLE IF NOT EXISTS store_inventory (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                store_id INTEGER NOT NULL,
                medicine_id INTEGER NOT NULL,
                stock_quantity INTEGER DEFAULT 0,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (store_id) REFERENCES medical_stores(id),
                FOREIGN KEY (medicine_id) REFERENCES medicines(id),
                UNIQUE(store_id, medicine_id)
            );

            CREATE TABLE IF NOT EXISTS health_reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                patient_id INTEGER DEFAULT 1,
                title TEXT NOT NULL,
                reminder_type TEXT DEFAULT 'Checkup',
                due_date TEXT,
                due_time TEXT,
                notes TEXT,
                status TEXT DEFAULT 'Active',
                data_category TEXT DEFAULT 'user_entered',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS emergency_contacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                service_name TEXT NOT NULL,
                phone_number TEXT NOT NULL,
                region TEXT DEFAULT 'India / Bhopal',
                category TEXT DEFAULT 'Public Emergency Helpline',
                data_category TEXT DEFAULT 'verified',
                data_source TEXT DEFAULT 'Government of India / NDMA Public Helplines',
                UNIQUE(service_name, phone_number)
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                entity_id TEXT,
                details TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS search_analytics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                endpoint TEXT NOT NULL,
                query_text TEXT,
                city TEXT,
                category TEXT,
                result_count INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS follow_ups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_uid TEXT,
                patient_id INTEGER DEFAULT 1,
                patient_name TEXT,
                doctor_name TEXT DEFAULT 'Dr. Ananya Sharma (Demo)',
                follow_up_date TEXT NOT NULL,
                advice TEXT NOT NULL,
                data_category TEXT DEFAULT 'user_entered',
                data_source TEXT DEFAULT 'Doctor Portal Follow-up',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS auth_accounts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                full_name TEXT NOT NULL,
                patient_id INTEGER,
                doctor_id INTEGER,
                is_active INTEGER DEFAULT 1,
                is_demo_account INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (patient_id) REFERENCES patients(id),
                FOREIGN KEY (doctor_id) REFERENCES doctors(id)
            );
            """
        )

        # Safe table rebuild for pre-existing legacy appointments table where hospital_id / slot_id were NOT NULL
        # Must run BEFORE _ensure_column migrations so migrated columns are preserved.
        appt_info = conn.execute("PRAGMA table_info(appointments)").fetchall()
        needs_appt_rebuild = any(
            row["name"] in {"hospital_id", "slot_id"} and row["notnull"] == 1
            for row in appt_info
        )
        if needs_appt_rebuild:
            conn.executescript(
                """
                CREATE TABLE appointments_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_uid TEXT,
                    patient_id INTEGER NOT NULL,
                    hospital_id INTEGER,
                    doctor_name TEXT,
                    specialty TEXT,
                    slot_id INTEGER UNIQUE,
                    appointment_date TEXT,
                    slot_time TEXT,
                    mode TEXT DEFAULT 'In-Person Clinic Visit',
                    status TEXT DEFAULT 'Demo Request — Not Confirmed',
                    data_category TEXT DEFAULT 'user_entered',
                    data_source TEXT DEFAULT 'Patient Booking Request',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (patient_id) REFERENCES patients(id)
                );
                INSERT INTO appointments_new (
                    id, record_uid, patient_id, hospital_id, doctor_name, specialty,
                    slot_id, appointment_date, slot_time, mode, status, data_category,
                    data_source, created_at
                )
                SELECT
                    id, record_uid, patient_id, hospital_id, doctor_name, specialty,
                    slot_id, appointment_date, slot_time, mode, status, data_category,
                    data_source, created_at
                FROM appointments;
                DROP TABLE appointments;
                ALTER TABLE appointments_new RENAME TO appointments;
                """
            )

        # Safe non-destructive column migrations for pre-existing tables
        migrations = [
            ("patients", "record_uid", "TEXT"),
            ("patients", "full_name", "TEXT DEFAULT 'Demo Patient'"),
            ("patients", "data_category", "TEXT DEFAULT 'user_entered'"),
            ("patients", "data_source", "TEXT DEFAULT 'Patient Portal / API Input'"),
            ("patients", "updated_at", "TIMESTAMP"),
            ("symptom_records", "record_uid", "TEXT"),
            ("symptom_records", "duration", "TEXT"),
            ("symptom_records", "severity", "INTEGER"),
            ("symptom_records", "notes", "TEXT"),
            ("symptom_records", "age", "INTEGER"),
            ("symptom_records", "gender", "TEXT"),
            ("symptom_records", "feeling", "TEXT"),
            ("symptom_records", "baseline_conditions", "TEXT"),
            ("symptom_records", "red_flag_check", "TEXT"),
            ("symptom_records", "client_request_id", "TEXT"),
            ("symptom_records", "data_category", "TEXT DEFAULT 'user_entered'"),
            ("symptom_records", "data_source", "TEXT DEFAULT 'Health Assessment Form'"),
            ("lab_reports", "record_uid", "TEXT"),
            ("lab_reports", "title", "TEXT"),
            ("lab_reports", "category", "TEXT DEFAULT 'General'"),
            ("lab_reports", "lab_name", "TEXT"),
            ("lab_reports", "file_hash", "TEXT"),
            ("lab_reports", "extracted_text", "TEXT"),
            ("lab_reports", "parsed_biomarkers", "TEXT"),
            ("lab_reports", "missing_fields", "TEXT"),
            ("lab_reports", "extraction_method", "TEXT"),
            ("lab_reports", "status", "TEXT DEFAULT 'Uploaded'"),
            ("lab_reports", "clinician_notes", "TEXT"),
            ("lab_reports", "data_category", "TEXT DEFAULT 'user_entered'"),
            ("lab_reports", "data_source", "TEXT DEFAULT 'User Report Upload'"),
            ("predictions", "record_uid", "TEXT"),
            ("predictions", "symptom_record_id", "INTEGER"),
            ("predictions", "recommended_specialist", "TEXT"),
            ("predictions", "confidence_justified", "INTEGER DEFAULT 0"),
            ("predictions", "model_version", "TEXT"),
            ("predictions", "model_type", "TEXT DEFAULT 'trained_ml_model'"),
            ("predictions", "top_predictions_json", "TEXT"),
            ("hospitals", "record_uid", "TEXT"),
            ("hospitals", "facility_type", "TEXT DEFAULT 'hospital'"),
            ("hospitals", "city", "TEXT DEFAULT 'Bhopal'"),
            ("hospitals", "latitude", "REAL"),
            ("hospitals", "longitude", "REAL"),
            ("hospitals", "rating_source", "TEXT"),
            ("hospitals", "rating_date", "TEXT"),
            ("hospitals", "is_verified", "INTEGER DEFAULT 0"),
            ("hospitals", "data_category", "TEXT DEFAULT 'open_source'"),
            ("hospitals", "data_source", "TEXT DEFAULT 'OpenStreetMap (Overpass API)'"),
            ("hospitals", "source_url", "TEXT"),
            ("hospitals", "osm_id", "TEXT"),
            ("hospitals", "license", "TEXT DEFAULT 'ODbL 1.0 (OpenStreetMap)'"),
            ("hospitals", "retrieved_at", "TEXT"),
            ("hospitals", "updated_at", "TIMESTAMP"),
            ("medical_stores", "record_uid", "TEXT"),
            ("medical_stores", "city", "TEXT DEFAULT 'Bhopal'"),
            ("medical_stores", "latitude", "REAL"),
            ("medical_stores", "longitude", "REAL"),
            ("medical_stores", "is_verified", "INTEGER DEFAULT 0"),
            ("medical_stores", "data_category", "TEXT DEFAULT 'open_source'"),
            ("medical_stores", "data_source", "TEXT DEFAULT 'OpenStreetMap (Overpass API)'"),
            ("medical_stores", "osm_id", "TEXT"),
            ("medical_stores", "license", "TEXT DEFAULT 'ODbL 1.0 (OpenStreetMap)'"),
            ("medical_stores", "retrieved_at", "TEXT"),
            ("medical_stores", "created_at", "TIMESTAMP"),
            ("doctors", "hospital_id", "INTEGER"),
            ("doctors", "updated_at", "TIMESTAMP"),
            ("appointments", "record_uid", "TEXT"),
            ("appointments", "hospital_id", "INTEGER"),
            ("appointments", "facility_id", "INTEGER"),
            ("appointments", "facility_name", "TEXT"),
            ("appointments", "facility_address", "TEXT"),
            ("appointments", "provider_id", "INTEGER"),
            ("appointments", "doctor_name", "TEXT"),
            ("appointments", "specialty", "TEXT"),
            ("appointments", "appointment_date", "TEXT"),
            ("appointments", "slot_time", "TEXT"),
            ("appointments", "mode", "TEXT DEFAULT 'In-Person Clinic Visit'"),
            ("appointments", "appointment_type", "TEXT"),
            ("appointments", "booking_source", "TEXT"),
            ("appointments", "booking_status", "TEXT"),
            ("appointments", "notes", "TEXT"),
            ("appointments", "client_request_id", "TEXT"),
            ("appointments", "data_category", "TEXT DEFAULT 'user_entered'"),
            ("appointments", "data_source", "TEXT DEFAULT 'Patient Booking Request'"),
        ]
        for tbl, col, ddl in migrations:
            _ensure_column(conn, tbl, col, ddl)

        # Backfill only appointment metadata fields for pre-existing rows (NEVER invent facility_id/name/address)
        conn.execute(
            """
            UPDATE appointments
            SET
                appointment_type = COALESCE(NULLIF(appointment_type, ''), mode, 'In-Person'),
                booking_source = COALESCE(NULLIF(booking_source, ''), data_source, 'MediSense Local SQLite Booking Demo'),
                booking_status = COALESCE(NULLIF(booking_status, ''), status, 'Demo Request — Not Confirmed')
            WHERE appointment_type IS NULL OR booking_source IS NULL OR booking_status IS NULL
            """
        )

        # Unique indexes for duplicate prevention
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_symptom_client_req "
            "ON symptom_records(client_request_id) WHERE client_request_id IS NOT NULL AND client_request_id != ''"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_appt_client_req "
            "ON appointments(client_request_id) WHERE client_request_id IS NOT NULL AND client_request_id != ''"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_hospitals_unique_osm "
            "ON hospitals(osm_id) WHERE osm_id IS NOT NULL AND osm_id != ''"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_stores_unique_osm "
            "ON medical_stores(osm_id) WHERE osm_id IS NOT NULL AND osm_id != ''"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_doctors_unique_name_hosp "
            "ON doctors(LOWER(name), LOWER(COALESCE(hospital_name, '')))"
        )

        _seed_initial_records(conn)
        conn.commit()
    finally:
        conn.close()


def _seed_initial_records(conn: sqlite3.Connection) -> None:
    """Seed clearly labeled public emergency helplines and synthetic demo items only if tables are empty."""
    # 1. Verified public Indian emergency helplines
    public_helplines = [
        ("National Emergency Number", "112", "All India", "Emergency Response"),
        ("Medical Ambulance Helpline", "108", "Madhya Pradesh / Bhopal", "Ambulance"),
        ("Maternal & Child Health Helpline", "104", "Madhya Pradesh", "Health Helpline"),
        ("Mental Health Tele-MANAS", "14416", "All India", "Mental Health Support"),
        ("Women Helpline", "1091", "All India", "Safety Support"),
    ]
    for svc, phone, reg, cat in public_helplines:
        conn.execute(
            """
            INSERT OR IGNORE INTO emergency_contacts
            (service_name, phone_number, region, category, data_category, data_source)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                svc,
                phone,
                reg,
                cat,
                DATA_CATEGORY_VERIFIED,
                "Official Government of India Public Helpline Numbers",
            ),
        )

    # 2. Synthetic demo doctors (clearly labeled synthetic_demo & unverified)
    doc_count = conn.execute("SELECT COUNT(*) FROM doctors").fetchone()[0]
    if doc_count == 0:
        demo_doctors = [
            (
                "DOC-DEMO-01",
                "Dr. Ananya Sharma",
                "General Physician",
                "MBBS, MD (Internal Medicine) [Demo Profile]",
                "DEMO-REG-001",
                12,
                "Emerald Grove Multi-Specialty Hospital (Demo)",
                "Bhopal",
                "₹600 (Demo)",
                "Mon – Sat | 10:00 AM – 04:00 PM",
                "Synthetic demo profile for preventive medicine and primary screening.",
            ),
            (
                "DOC-DEMO-02",
                "Dr. Rohan Deshmukh",
                "Cardiologist",
                "MBBS, DM (Cardiology) [Demo Profile]",
                "DEMO-REG-002",
                15,
                "MediSense Heart & Vascular Institute (Demo)",
                "Bhopal",
                "₹1,000 (Demo)",
                "Tue, Thu, Sat | 11:00 AM – 03:00 PM",
                "Synthetic demo profile for non-invasive cardiac screening.",
            ),
            (
                "DOC-DEMO-03",
                "Dr. Meera Nair",
                "Dermatologist",
                "MBBS, MD (Dermatology) [Demo Profile]",
                "DEMO-REG-003",
                9,
                "SageSkin & Wellness Clinic (Demo)",
                "Bhopal",
                "₹750 (Demo)",
                "Mon – Fri | 02:00 PM – 07:00 PM",
                "Synthetic demo profile for clinical dermatology and allergy care.",
            ),
            (
                "DOC-DEMO-04",
                "Dr. Vikramaditya Rao",
                "Orthopedist",
                "MBBS, MS (Orthopedics) [Demo Profile]",
                "DEMO-REG-004",
                14,
                "Emerald Grove Multi-Specialty Hospital (Demo)",
                "Bhopal",
                "₹850 (Demo)",
                "Mon, Wed, Fri | 09:30 AM – 01:30 PM",
                "Synthetic demo profile for joint mobility and spine care.",
            ),
            (
                "DOC-DEMO-05",
                "Dr. Kavita Joshi",
                "Endocrinologist",
                "MBBS, DM (Endocrinology) [Demo Profile]",
                "DEMO-REG-005",
                11,
                "Emerald Grove Multi-Specialty Hospital (Demo)",
                "Bhopal",
                "₹900 (Demo)",
                "Mon, Wed, Sat | 11:00 AM – 04:00 PM",
                "Synthetic demo profile for thyroid, diabetes, and metabolic care.",
            ),
            (
                "DOC-DEMO-06",
                "Dr. Siddharth Verma",
                "Pulmonologist",
                "MBBS, MD (Pulmonary Medicine) [Demo Profile]",
                "DEMO-REG-006",
                8,
                "MediSense Heart & Vascular Institute (Demo)",
                "Bhopal",
                "₹850 (Demo)",
                "Tue – Sat | 04:00 PM – 07:30 PM",
                "Synthetic demo profile for respiratory and asthma management.",
            ),
        ]
        for d in demo_doctors:
            conn.execute(
                """
                INSERT OR IGNORE INTO doctors (
                    record_uid, name, specialty, qualification, registration_number,
                    experience_years, hospital_name, city, consultation_fee, availability,
                    bio, rating, rating_source, rating_date, is_verified,
                    verification_status, data_category, data_source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'Not enough verified rating data', NULL, 0, 'Synthetic Demo Only', ?, ?)
                """,
                (
                    *d,
                    DATA_CATEGORY_SYNTHETIC_DEMO,
                    "MediSense AI Synthetic Demo Directory (Not real clinicians)",
                ),
            )

    # 3. Ensure at least one default patient exists
    pat_count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    if pat_count == 0:
        conn.execute(
            """
            INSERT INTO patients (record_uid, full_name, age, gender, medical_history, current_medications, data_category, data_source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "PAT-DEMO-001",
                "Mahek Mankar",
                20,
                "Female",
                json.dumps(["None"]),
                json.dumps(["None"]),
                DATA_CATEGORY_SYNTHETIC_DEMO,
                "MediSense Default Demo Patient",
            ),
        )

    # 4. Demo reminder if none
    rem_count = conn.execute("SELECT COUNT(*) FROM health_reminders").fetchone()[0]
    if rem_count == 0:
        conn.execute(
            """
            INSERT INTO health_reminders (record_uid, patient_id, title, reminder_type, due_date, due_time, notes, status, data_category)
            VALUES (?, 1, ?, ?, ?, ?, ?, 'Active', ?)
            """,
            (
                "REM-DEMO-01",
                "Vitamin D Follow-up Checkup (Demo)",
                "Lab Follow-up",
                "2026-12-20",
                "09:30 AM",
                "Discuss Vitamin D levels with General Physician (Synthetic demo reminder).",
                DATA_CATEGORY_SYNTHETIC_DEMO,
            ),
        )

    # 5. Seed password-hashed development demo accounts ONLY in non-production environments when empty
    if settings.ENV != "production":
        acct_count = conn.execute("SELECT COUNT(*) FROM auth_accounts").fetchone()[0]
        if acct_count == 0:
            first_pat = conn.execute("SELECT id, full_name FROM patients ORDER BY id ASC LIMIT 1").fetchone()
            first_doc = conn.execute("SELECT id, name FROM doctors ORDER BY id ASC LIMIT 1").fetchone()
            dev_accounts = [
                (
                    "mahek@medisense.demo",
                    "medisense-patient-demo",
                    "patient",
                    first_pat["full_name"] if first_pat else "Mahek Mankar",
                    first_pat["id"] if first_pat else 1,
                    None,
                ),
                (
                    "doctor@medisense.demo",
                    "medisense-doctor-demo",
                    "doctor",
                    first_doc["name"] if first_doc else "Dr. Ananya Sharma",
                    None,
                    first_doc["id"] if first_doc else 1,
                ),
                (
                    "admin@medisense.demo",
                    settings.ADMIN_TOKEN,
                    "admin",
                    "System Admin",
                    None,
                    None,
                ),
            ]
            for email, raw_pw, role, fname, pid, did in dev_accounts:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO auth_accounts
                    (email, password_hash, role, full_name, patient_id, doctor_id, is_active, is_demo_account)
                    VALUES (?, ?, ?, ?, ?, ?, 1, 1)
                    """,
                    (email.lower(), generate_password_hash(raw_pw), role, fname, pid, did),
                )


def log_audit(
    actor: str,
    action: str,
    entity_type: str,
    entity_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> None:
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO audit_logs (actor, action, entity_type, entity_id, details)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                actor,
                action,
                entity_type,
                str(entity_id) if entity_id is not None else None,
                json.dumps(details or {}),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def _sanitize_search_text(query_text: str) -> str:
    """Scrub emails/long numeric identifiers before saving search analytics."""
    cleaned = (query_text or "").strip()[:200]
    if not cleaned:
        return ""
    import re
    cleaned = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[redacted-email]", cleaned)
    cleaned = re.sub(r"\b\d{6,}\b", "[redacted-id]", cleaned)
    return cleaned


def log_search_event(
    endpoint: str,
    query_text: str = "",
    city: str = "",
    category: str = "",
    result_count: int = 0,
    db_path: Optional[Path] = None,
) -> None:
    conn = get_db_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO search_analytics (endpoint, query_text, city, category, result_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (endpoint, _sanitize_search_text(query_text), _sanitize_search_text(city)[:80], category[:80], int(result_count)),
        )
        conn.commit()
    finally:
        conn.close()


def upsert_osm_facilities(
    places: List[Dict[str, Any]],
    city: str,
    db_path: Optional[Path] = None,
) -> int:
    """Persist OpenStreetMap places into SQLite labeled explicitly as open_source & unverified."""
    if not places:
        return 0
    conn = get_db_connection(db_path)
    inserted_or_updated = 0
    now_str = _utc_now()
    try:
        for p in places:
            osm_id = str(p.get("osm_id") or "").strip()
            if not osm_id:
                continue
            category = p.get("category", "hospital")
            name = str(p.get("name") or "Unnamed OSM Place").strip()
            address = str(p.get("address") or "").strip()
            phone = str(p.get("phone") or "").strip()
            lat = p.get("lat")
            lon = p.get("lon")
            dist = p.get("distance_km")

            if category == "pharmacy":
                conn.execute(
                    """
                    INSERT INTO medical_stores (
                        record_uid, name, city, area, address, phone, latitude, longitude,
                        opening_hours, is_demo, is_verified, data_category, data_source, osm_id,
                        license, retrieved_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?, ?, ?, ?)
                    ON CONFLICT(osm_id) WHERE osm_id IS NOT NULL AND osm_id != ''
                    DO UPDATE SET
                        name=excluded.name,
                        city=excluded.city,
                        address=excluded.address,
                        phone=excluded.phone,
                        latitude=excluded.latitude,
                        longitude=excluded.longitude,
                        opening_hours=excluded.opening_hours,
                        retrieved_at=excluded.retrieved_at
                    """,
                    (
                        f"OSM-{osm_id}",
                        name,
                        city,
                        address or city,
                        address,
                        phone,
                        lat,
                        lon,
                        p.get("opening_hours", ""),
                        DATA_CATEGORY_OPEN_SOURCE,
                        "OpenStreetMap Overpass API (ODbL) — Unverified community listing",
                        osm_id,
                        p.get("license", "ODbL 1.0 (OpenStreetMap)"),
                        p.get("retrieved_at", now_str),
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO hospitals (
                        record_uid, name, facility_type, city, area, address, departments,
                        phone, latitude, longitude, rating, rating_source, distance_km,
                        is_demo, is_verified, data_category, data_source, source_url, osm_id,
                        license, retrieved_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 'Not enough verified rating data', ?, 0, 0, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(osm_id) WHERE osm_id IS NOT NULL AND osm_id != ''
                    DO UPDATE SET
                        name=excluded.name,
                        facility_type=excluded.facility_type,
                        city=excluded.city,
                        address=excluded.address,
                        phone=excluded.phone,
                        latitude=excluded.latitude,
                        longitude=excluded.longitude,
                        distance_km=excluded.distance_km,
                        retrieved_at=excluded.retrieved_at,
                        updated_at=excluded.updated_at
                    """,
                    (
                        f"OSM-{osm_id}",
                        name,
                        category,
                        city,
                        address or city,
                        address,
                        json.dumps([p.get("specialty") or category.title()]),
                        phone,
                        lat,
                        lon,
                        dist,
                        DATA_CATEGORY_OPEN_SOURCE,
                        "OpenStreetMap Overpass API (ODbL) — Unverified community listing",
                        "https://www.openstreetmap.org/copyright",
                        osm_id,
                        p.get("license", "ODbL 1.0 (OpenStreetMap)"),
                        p.get("retrieved_at", now_str),
                        now_str,
                    ),
                )
            inserted_or_updated += 1
        conn.commit()
    finally:
        conn.close()
    return inserted_or_updated


def backup_database(
    db_path: Optional[Path] = None, backup_dir: Optional[Path] = None, actor: str = "system"
) -> Path:
    """Create a safe online SQLite backup using sqlite3.Connection.backup()."""
    src_path = Path(db_path) if db_path else settings.DB_PATH
    target_dir = Path(backup_dir) if backup_dir else settings.BACKUP_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dst_path = target_dir / f"medisense_backup_{stamp}_{uuid.uuid4().hex[:6]}.db"

    src_conn = get_db_connection(src_path)
    dst_conn = sqlite3.connect(str(dst_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    log_audit(actor, "DATABASE_BACKUP", "database", dst_path.name, {"path": str(dst_path)}, src_path)
    return dst_path


def list_backups(backup_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    target_dir = Path(backup_dir) if backup_dir else settings.BACKUP_DIR
    if not target_dir.exists():
        return []
    files = sorted(target_dir.glob("*.db"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [
        {
            "filename": p.name,
            "size_bytes": p.stat().st_size,
            "created_at": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
        }
        for p in files
    ]


def restore_database(
    backup_filename: str,
    db_path: Optional[Path] = None,
    backup_dir: Optional[Path] = None,
    actor: str = "admin",
) -> None:
    target_dir = Path(backup_dir) if backup_dir else settings.BACKUP_DIR
    dst_path = Path(db_path) if db_path else settings.DB_PATH
    src_path = (target_dir / Path(backup_filename).name).resolve()
    if not src_path.exists() or src_path.parent != target_dir.resolve():
        raise FileNotFoundError(f"Backup file not found: {backup_filename}")

    # Create safety snapshot before restoring, then use SQLite online backup API (WAL-safe)
    backup_database(dst_path, target_dir, actor="pre_restore_safety")
    src_conn = sqlite3.connect(str(src_path), timeout=15)
    dst_conn = sqlite3.connect(str(dst_path), timeout=15)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()
    log_audit(actor, "DATABASE_RESTORE", "database", src_path.name, {"restored_from": str(src_path)}, dst_path)
