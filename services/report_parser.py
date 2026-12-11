"""Lab report validation, text/OCR extraction, and unit/range-aware biomarker parser."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageOps
import pymupdf

from backend.config import settings

# Standard adult educational reference ranges (only applied when exact matching unit is parsed)
KNOWN_BIOMARKERS: Dict[str, Dict[str, Any]] = {
    "hemoglobin": {
        "display": "Hemoglobin",
        "patterns": [r"\bhemoglobin\b", r"\bhb\b"],
        "unit_patterns": [r"g/dl", r"gm/dl", r"g%"],
        "std_unit": "g/dL",
        "low": 12.0,
        "high": 17.5,
        "note": "Reference varies by biological sex and age (typical adult ~12.0–17.5 g/dL).",
    },
    "wbc": {
        "display": "White Blood Cell Count (WBC)",
        "patterns": [r"\bwbc\b", r"total leukocyte count", r"\btlc\b", r"white blood cell"],
        "unit_patterns": [r"/ul", r"/µl", r"cells/cumm", r"x10\^?3/ul", r"10\^3/ul"],
        "std_unit": "/µL",
        "low": 4000.0,
        "high": 11000.0,
        "note": "Typical adult WBC interval ~4,000–11,000 /µL.",
    },
    "platelets": {
        "display": "Platelet Count",
        "patterns": [r"\bplatelets?\b", r"platelet count"],
        "unit_patterns": [r"/ul", r"/µl", r"lakhs?/cumm", r"x10\^?3/ul"],
        "std_unit": "/µL",
        "low": 150000.0,
        "high": 450000.0,
        "note": "Typical adult platelet count ~150,000–450,000 /µL.",
    },
    "fasting_glucose": {
        "display": "Fasting Blood Glucose",
        "patterns": [r"fasting\s+(?:blood\s+)?glucose", r"\bfbs\b", r"fasting sugar"],
        "unit_patterns": [r"mg/dl"],
        "std_unit": "mg/dL",
        "low": 70.0,
        "high": 99.0,
        "note": "Normal adult fasting glucose ~70–99 mg/dL (ADA general guideline).",
    },
    "hba1c": {
        "display": "HbA1c",
        "patterns": [r"\bhba1c\b", r"glycated hemoglobin"],
        "unit_patterns": [r"%"],
        "std_unit": "%",
        "low": 4.0,
        "high": 5.6,
        "note": "Normal HbA1c is generally below 5.7% (ADA guideline).",
    },
    "vitamin_d": {
        "display": "Vitamin D (25-OH)",
        "patterns": [r"vitamin\s*d", r"25-oh\s*vitamin\s*d", r"25\(oh\)d"],
        "unit_patterns": [r"ng/ml"],
        "std_unit": "ng/mL",
        "low": 30.0,
        "high": 100.0,
        "note": "Commonly cited sufficient Vitamin D level is ~30–100 ng/mL (lab ranges vary).",
    },
    "vitamin_b12": {
        "display": "Vitamin B12",
        "patterns": [r"vitamin\s*b12", r"\bb12\b"],
        "unit_patterns": [r"pg/ml"],
        "std_unit": "pg/mL",
        "low": 200.0,
        "high": 900.0,
        "note": "Typical adult Vitamin B12 interval ~200–900 pg/mL.",
    },
    "total_cholesterol": {
        "display": "Total Cholesterol",
        "patterns": [r"total\s+cholesterol"],
        "unit_patterns": [r"mg/dl"],
        "std_unit": "mg/dL",
        "low": 0.0,
        "high": 199.9,
        "note": "Desirable total cholesterol is typically < 200 mg/dL.",
    },
    "ldl": {
        "display": "LDL Cholesterol",
        "patterns": [r"\bldl\b", r"ldl\s+cholesterol"],
        "unit_patterns": [r"mg/dl"],
        "std_unit": "mg/dL",
        "low": 0.0,
        "high": 99.9,
        "note": "Optimal LDL is typically < 100 mg/dL (risk-dependent).",
    },
    "hdl": {
        "display": "HDL Cholesterol",
        "patterns": [r"\bhdl\b", r"hdl\s+cholesterol"],
        "unit_patterns": [r"mg/dl"],
        "std_unit": "mg/dL",
        "low": 40.0,
        "high": 100.0,
        "note": "Typical protective HDL level >= 40 mg/dL.",
    },
    "triglycerides": {
        "display": "Triglycerides",
        "patterns": [r"\btriglycerides?\b"],
        "unit_patterns": [r"mg/dl"],
        "std_unit": "mg/dL",
        "low": 0.0,
        "high": 149.9,
        "note": "Normal fasting triglycerides are typically < 150 mg/dL.",
    },
    "tsh": {
        "display": "Thyroid Stimulating Hormone (TSH)",
        "patterns": [r"\btsh\b", r"thyroid stimulating hormone"],
        "unit_patterns": [r"miu/l", r"uiu/ml", r"µiu/ml"],
        "std_unit": "mIU/L",
        "low": 0.4,
        "high": 4.2,
        "note": "Typical adult TSH interval ~0.4–4.2 mIU/L (assay-dependent).",
    },
    "creatinine": {
        "display": "Serum Creatinine",
        "patterns": [r"\bcreatinine\b"],
        "unit_patterns": [r"mg/dl"],
        "std_unit": "mg/dL",
        "low": 0.6,
        "high": 1.3,
        "note": "Typical adult serum creatinine ~0.6–1.3 mg/dL (varies by sex & muscle mass).",
    },
}

MEDICAL_TERMS_GLOSSARY: Dict[str, str] = {
    "hemoglobin": "Protein in red blood cells that carries oxygen from the lungs to tissues.",
    "wbc": "White blood cells — immune cells that respond to infection or inflammation.",
    "platelets": "Blood cell fragments involved in normal blood clotting.",
    "hba1c": "Glycated hemoglobin — reflects average blood sugar levels over roughly 2–3 months.",
    "cholesterol": "Lipids (LDL, HDL, Triglycerides) measured to assess cardiovascular metabolic risk.",
    "vitamin d": "Fat-soluble nutrient essential for calcium absorption, bone health, and immunity.",
    "tsh": "Pituitary hormone that regulates thyroid gland hormone production.",
    "creatinine": "Muscle metabolism waste product filtered by the kidneys; used to assess kidney function.",
    "reference range": "Interval observed in a healthy reference population; labs calibrate slightly differently.",
}


def is_tesseract_available() -> Tuple[bool, Optional[str]]:
    if settings.TESSERACT_CMD and Path(settings.TESSERACT_CMD).exists():
        return True, settings.TESSERACT_CMD
    found = shutil.which("tesseract")
    if found:
        return True, found
    win_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if win_default.exists():
        return True, str(win_default)
    return False, None


def validate_uploaded_file(filename: str, file_bytes: bytes) -> Tuple[bool, str, str]:
    """Validate extension, size, and magic header bytes."""
    if not filename or "." not in filename:
        return False, "Invalid filename or missing extension.", ""

    ext = filename.rsplit(".", 1)[1].lower().strip()
    if ext not in settings.ALLOWED_EXTENSIONS:
        return False, "Only PDF, JPG, JPEG, and PNG files are allowed.", ext

    if not file_bytes:
        return False, "Uploaded file is empty (0 bytes).", ext

    if len(file_bytes) > settings.MAX_UPLOAD_BYTES:
        mb = settings.MAX_UPLOAD_BYTES // (1024 * 1024)
        return False, f"File exceeds maximum allowed size of {mb} MB.", ext

    if ext == "pdf" and not file_bytes.lstrip().startswith(b"%PDF"):
        return (
            False,
            "Invalid PDF file signature: file does not start with %PDF header.",
            ext,
        )
    if ext == "png" and not file_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return False, "Invalid PNG file signature.", ext
    if ext in {"jpg", "jpeg"} and not file_bytes.startswith(b"\xff\xd8\xff"):
        return False, "Invalid JPEG file signature.", ext

    return True, "Valid", ext


def extract_text_from_report(filename: str, file_bytes: bytes) -> Dict[str, Any]:
    """Extract text from PDF (PyMuPDF) or Image (Tesseract OCR if installed)."""
    ok, msg, ext = validate_uploaded_file(filename, file_bytes)
    if not ok:
        return {
            "ok": False,
            "error": msg,
            "extraction_method": "validation_failed",
            "extracted_text": "",
            "ocr_available": is_tesseract_available()[0],
            "page_count": 0,
        }

    if ext == "pdf":
        try:
            doc = pymupdf.open(stream=file_bytes, filetype="pdf")
            pages = [page.get_text("text") or "" for page in doc]
            page_count = len(doc)
            doc.close()
            text = "\n".join(pages).strip()
            if text:
                return {
                    "ok": True,
                    "extraction_method": "pymupdf_pdf_text",
                    "extracted_text": text,
                    "ocr_available": is_tesseract_available()[0],
                    "page_count": page_count,
                }
            # Scanned PDF with no text layer
            tess_ok, tess_cmd = is_tesseract_available()
            if tess_ok:
                import pytesseract

                if tess_cmd:
                    pytesseract.pytesseract.tesseract_cmd = tess_cmd
                doc = pymupdf.open(stream=file_bytes, filetype="pdf")
                ocr_pages = []
                for p in doc:
                    pix = p.get_pixmap(dpi=200)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_pages.append(pytesseract.image_to_string(img))
                doc.close()
                ocr_text = "\n".join(ocr_pages).strip()
                return {
                    "ok": bool(ocr_text),
                    "extraction_method": "pytesseract_scanned_pdf",
                    "extracted_text": ocr_text,
                    "ocr_available": True,
                    "page_count": page_count,
                    "warning": None if ocr_text else "OCR ran on scanned PDF but yielded no readable text.",
                }
            return {
                "ok": True,
                "extraction_method": "pdf_no_text_layer",
                "extracted_text": "",
                "ocr_available": False,
                "page_count": page_count,
                "warning": (
                    "This PDF has no embedded text layer (likely a scanned image) and Tesseract OCR is not "
                    "installed on this host. Please upload a digital/text PDF or paste report text manually for review."
                ),
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Unable to parse PDF: {type(exc).__name__}: {exc}",
                "extraction_method": "pdf_error",
                "extracted_text": "",
                "ocr_available": is_tesseract_available()[0],
                "page_count": 0,
            }

    # Image file (PNG / JPG / JPEG)
    tess_ok, tess_cmd = is_tesseract_available()
    if not tess_ok:
        return {
            "ok": True,
            "extraction_method": "ocr_unavailable_on_host",
            "extracted_text": "",
            "ocr_available": False,
            "page_count": 1,
            "warning": (
                "Image received and verified, but Tesseract OCR system binary is not installed on this machine. "
                "Cannot perform automatic image OCR. Upload a text-based PDF or enter/edit extracted values below."
            ),
        }

    try:
        import pytesseract

        if tess_cmd:
            pytesseract.pytesseract.tesseract_cmd = tess_cmd
        img = Image.open(io.BytesIO(file_bytes))
        gray = ImageOps.grayscale(img)
        text = pytesseract.image_to_string(gray).strip()
        return {
            "ok": True,
            "extraction_method": "pytesseract_image_ocr",
            "extracted_text": text,
            "ocr_available": True,
            "page_count": 1,
            "warning": None if text else "Image OCR completed but detected no readable text.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "error": f"Image OCR failed: {type(exc).__name__}: {exc}",
            "extraction_method": "image_ocr_error",
            "extracted_text": "",
            "ocr_available": tess_ok,
            "page_count": 1,
        }


def analyze_report_text(text: str) -> Dict[str, Any]:
    """Identify report sections, parse values ONLY when units/ranges exist, and flag missing info."""
    cleaned = (text or "").strip()
    if not cleaned:
        return {
            "sections_detected": [],
            "biomarkers": [],
            "unexplained_numbers": [],
            "terms_explained": [],
            "missing_information": [
                "No readable report text was found.",
                "Cannot interpret lab parameters without test names, numeric values, units, and reference intervals.",
            ],
            "summary": "No text available for analysis.",
            "disclaimer": "Automated text parsing only — always review original lab report with your clinician.",
        }

    lower = cleaned.lower()
    sections_detected: List[str] = []
    section_keywords = {
        "Patient / Report Header": ["patient", "age", "sex", "gender", "date", "lab"],
        "Hematology / CBC": ["hemoglobin", "wbc", "platelet", "cbc", "complete blood"],
        "Lipid Profile": ["cholesterol", "ldl", "hdl", "triglyceride", "lipid"],
        "Metabolic / Diabetes": ["glucose", "hba1c", "sugar", "fasting"],
        "Vitamins & Nutrition": ["vitamin d", "vitamin b12", "b12", "25-oh"],
        "Thyroid Panel": ["tsh", "thyroid", "t3", "t4"],
        "Renal / Liver": ["creatinine", "urea", "sgot", "sgpt", "bilirubin"],
    }
    for sec, kws in section_keywords.items():
        if any(k in lower for k in kws):
            sections_detected.append(sec)

    biomarkers: List[Dict[str, Any]] = []
    unexplained_numbers: List[str] = []
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]

    def _matches_other_biomarker(line_txt: str, current_key: str) -> bool:
        for o_key, o_spec in KNOWN_BIOMARKERS.items():
            if o_key == current_key:
                continue
            if any(re.search(pat, line_txt, re.IGNORECASE) for pat in o_spec["patterns"]):
                return True
        return False

    ref_range_regex = re.compile(
        r"(?:ref(?:erence)?\s*(?:range|interval)?[:\s]*|\()\s*([0-9]+(?:\.[0-9]+)?)\s*[-–to]+\s*([0-9]+(?:\.[0-9]+)?)",
        re.IGNORECASE,
    )

    for key, spec in KNOWN_BIOMARKERS.items():
        candidate_indices = [
            idx for idx, ln in enumerate(lines)
            if any(re.search(pat, ln, re.IGNORECASE) for pat in spec["patterns"])
        ]
        if not candidate_indices:
            continue

        unit_regex = "|".join(spec["unit_patterns"])
        matched_line = lines[candidate_indices[0]]
        matched_idx = candidate_indices[0]
        val_unit_m = None
        explicit_range_m = None

        # Pass 1: Prefer a matching line that directly has value + recognized unit on the same line.
        for idx in candidate_indices:
            ln = lines[idx]
            m = re.search(
                rf"([0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?)\s*({unit_regex})",
                ln,
                re.IGNORECASE,
            )
            if m:
                matched_line = ln
                matched_idx = idx
                val_unit_m = m
                explicit_range_m = ref_range_regex.search(ln)
                break
            if re.search(r"([0-9]+(?:\.[0-9]+)?)", ln) and not re.search(r"([0-9]+(?:\.[0-9]+)?)", matched_line):
                matched_line = ln
                matched_idx = idx

        # Pass 2: Support multiline lab tables (e.g., "Hemoglobin\n13.4 g/dL\n(12.0 - 16.0)")
        # while strictly preventing cross-biomarker bleed into subsequent tests.
        if not val_unit_m and not re.search(r"([0-9]+(?:\.[0-9]+)?)", matched_line):
            for idx in candidate_indices:
                ln = lines[idx]
                if re.search(r"([0-9]+(?:\.[0-9]+)?)", ln):
                    continue
                if idx + 1 < len(lines):
                    next_ln = lines[idx + 1]
                    if not _matches_other_biomarker(next_ln, key):
                        m_next = re.search(
                            rf"([0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?)\s*({unit_regex})",
                            next_ln,
                            re.IGNORECASE,
                        )
                        if m_next:
                            matched_line = next_ln
                            matched_idx = idx + 1
                            val_unit_m = m_next
                            explicit_range_m = ref_range_regex.search(next_ln)
                            break
                        if re.search(r"([0-9]+(?:\.[0-9]+)?)", next_ln) and not re.search(r"([0-9]+(?:\.[0-9]+)?)", matched_line):
                            matched_line = next_ln
                            matched_idx = idx + 1

        if val_unit_m and not explicit_range_m and (matched_idx + 1) < len(lines):
            adj_range_ln = lines[matched_idx + 1]
            if not _matches_other_biomarker(adj_range_ln, key):
                explicit_range_m = ref_range_regex.search(adj_range_ln)

        if not val_unit_m:
            # Number without recognized unit -> do NOT guess interpretation!
            bare_num = re.search(r"([0-9]+(?:\.[0-9]+)?)", matched_line)
            if bare_num:
                unexplained_numbers.append(
                    f"{spec['display']}: found value '{bare_num.group(1)}' without a recognized unit — cannot safely interpret."
                )
            else:
                unexplained_numbers.append(
                    f"{spec['display']} mentioned, but numeric value & unit were not detected."
                )
            continue

        raw_val = float(val_unit_m.group(1).replace(",", ""))
        unit_found = val_unit_m.group(2)

        if explicit_range_m:
            ref_low = float(explicit_range_m.group(1))
            ref_high = float(explicit_range_m.group(2))
            range_source = "Extracted from uploaded report"
        else:
            ref_low = spec["low"]
            ref_high = spec["high"]
            range_source = f"Standard general adult educational reference ({spec['std_unit']})"

        if raw_val < ref_low:
            flag = "Below Reference Interval"
        elif raw_val > ref_high:
            flag = "Above Reference Interval"
        else:
            flag = "Within Reference Interval"

        biomarkers.append(
            {
                "marker": spec["display"],
                "value": raw_val,
                "unit": unit_found,
                "reference_range": f"{ref_low:g} – {ref_high:g} {spec['std_unit']}",
                "range_source": range_source,
                "status_flag": flag,
                "educational_note": spec["note"],
            }
        )

    terms_explained = [
        {"term": term.title(), "explanation": desc}
        for term, desc in MEDICAL_TERMS_GLOSSARY.items()
        if term in lower
    ]

    missing_information: List[str] = []
    if not re.search(r"\b(?:age|yrs|years)\b", lower):
        missing_information.append("Patient age not detected (reference ranges can depend on age).")
    if not re.search(r"\b(?:male|female|sex|gender)\b", lower):
        missing_information.append("Biological sex not detected (needed for ranges like Hemoglobin).")
    if not re.search(r"\b(?:\d{1,2}[-/\s](?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{1,2})[-/\s]\d{2,4}|\d{4}-\d{2}-\d{2})\b", lower):
        missing_information.append("Collection / report date not clearly detected.")
    if not any("Extracted from uploaded report" in b["range_source"] for b in biomarkers) and biomarkers:
        missing_information.append(
            "Lab-specific reference ranges were not detected in text; general adult educational intervals were shown instead."
        )
    if unexplained_numbers:
        missing_information.extend(unexplained_numbers)
    if not biomarkers and not unexplained_numbers:
        missing_information.append(
            "No structured lab biomarkers with units were detected in the extracted text."
        )

    abnormal = [b for b in biomarkers if b["status_flag"] != "Within Reference Interval"]
    if biomarkers:
        summary = (
            f"Parsed {len(biomarkers)} parameter(s) with units: "
            + "; ".join(
                f"{b['marker']}={b['value']:g} {b['unit']} ({b['status_flag']})"
                for b in biomarkers
            )
        )
    else:
        summary = "Extracted text contains no unit-verified lab biomarkers."

    return {
        "sections_detected": sections_detected,
        "biomarkers": biomarkers,
        "abnormal_count": len(abnormal),
        "unexplained_numbers": unexplained_numbers,
        "terms_explained": terms_explained,
        "missing_information": missing_information,
        "summary": summary,
        "disclaimer": (
            "Educational report summary only — NOT a medical diagnosis. "
            "Always confirm lab values against your laboratory's printed reference range and discuss with a doctor."
        ),
    }


def compute_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()
