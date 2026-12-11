"""Build evidence-backed, manually reviewable 773-disease specialist mapping CSV (Phase 2).

Combines three non-keyword-only clinical signals:
1. Official NIH/NLM Clinical Tables ICD-10-CM codes & MedlinePlus links (where matched).
2. Actual Kaggle active symptom-profile signature per disease (excluding constant-0 columns).
3. Organ-system & multispecialty clinical nosology with explicit UNMAPPED / NEEDS_CLINICAL_REVIEW
   handling for acute trauma, surgical, congenital, or sparse (<3 profile) conditions.

Never sets reviewer_status to APPROVED automatically; every generated row stays PENDING_REVIEW.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ml.kaggle_normalize import KAGGLE_CSV_PATH, detect_constant_zero_columns
from ml.mapping_review import REQUIRED_COLUMNS, save_disease_mappings
from ml.taxonomy import is_emergency_label_disallowed, validate_specialty

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NLM_REF_PATH = PROJECT_ROOT / "data" / "metadata" / "nlm_verified_references.json"
MAPPING_OUT_PATH = PROJECT_ROOT / "data" / "metadata" / "disease_specialist_mapping.csv"

CANONICAL_REFS = {
    "ABMS": ("ABMS Medical Specialty Taxonomy", "https://www.abms.org/member-boards/specialty-subspecialty-certificates/"),
    "ICD11": ("WHO ICD-11 International Classification of Diseases", "https://icd.who.int/"),
    "MEDLINEPLUS": ("NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/encyclopedia.html"),
}

# Symptom signatures from Kaggle active columns used to verify clinical concordance
SYMPTOM_DOMAIN_MAP: Dict[str, List[str]] = {
    "Ophthalmologist": [
        "pain in eye", "diminished vision", "double vision", "eye redness", "lacrimation",
        "itchiness of eye", "blindness", "eye burns or stings", "itchy eyelid", "mass on eyelid",
        "swollen eye", "eyelid swelling", "eyelid lesion or rash", "foreign body sensation in eye",
        "eye deviation", "cross-eyed", "spots or clouds in vision", "white discharge from eye",
        "cloudy eye", "bleeding from eye", "symptoms of eye", "eye moves abnormally",
        "abnormal movement of eyelid",
    ],
    "ENT Specialist": [
        "ear pain", "diminished hearing", "ringing in ear", "plugged feeling in ear", "itchy ear(s)",
        "fluid in ear", "redness in ear", "pulling at ears", "pus draining from ear",
        "bleeding from ear", "nasal congestion", "sinus congestion", "painful sinuses",
        "nosebleed", "coryza", "sore in nose", "redness in or around nose", "sore throat",
        "hoarse voice", "throat swelling", "lump in throat", "throat feels tight",
        "drainage in throat", "swollen or red tonsils", "throat redness",
    ],
    "Dentist": [
        "toothache", "pain in gums", "bleeding gums", "jaw swelling", "mouth ulcer",
        "tongue lesions", "mouth pain", "lip sore", "lip swelling",
    ],
    "Psychiatrist": [
        "anxiety and nervousness", "depression", "depressive or psychotic symptoms",
        "insomnia", "delusions or hallucinations", "fears and phobias",
        "obsessions and compulsions", "antisocial behavior", "hostile behavior",
        "excessive anger", "temper problems", "low self-esteem", "nightmares",
        "hysterical behavior", "emotional symptoms", "abusing alcohol", "drug abuse",
    ],
    "Gynecologist / Obstetrician": [
        "vaginal itching", "vaginal dryness", "vaginal discharge", "vaginal pain",
        "vaginal redness", "vulvar irritation", "vulvar sore", "pelvic pain",
        "pelvic pressure", "painful menstruation", "heavy menstrual flow",
        "long menstrual periods", "scanty menstrual flow", "unpredictable menstruation",
        "absence of menstruation", "frequent menstruation", "blood clots during menstrual periods",
        "intermenstrual bleeding", "vaginal bleeding after menopause", "early or late onset of menopause",
        "premenstrual tension or irritability", "problems during pregnancy", "pain during pregnancy",
        "spotting or bleeding during pregnancy", "recent pregnancy", "uterine contractions",
        "postpartum problems of the breast", "pain or soreness of breast", "lump or mass of breast",
        "bleeding or discharge from nipple", "problems with shape or size of breast",
        "pain during intercourse", "hot flashes", "infertility",
    ],
    "Urologist": [
        "painful urination", "frequent urination", "retention of urine", "involuntary urination",
        "blood in urine", "excessive urination at night", "unusual color or odor to urine",
        "low urine output", "hesitancy", "bedwetting", "symptoms of bladder", "bladder mass",
        "symptoms of the scrotum and testes", "swelling of scrotum", "pain in testicles",
        "mass in scrotum", "itching of scrotum", "symptoms of prostate", "penis pain",
        "penis redness", "penile discharge", "bumps on penis", "impotence",
        "premature ejaculation", "groin mass", "groin pain", "suprapubic pain",
    ],
    "Dermatologist": [
        "skin rash", "itching of skin", "skin lesion", "abnormal appearing skin",
        "skin swelling", "skin growth", "acne or pimples", "skin moles",
        "skin dryness, peeling, scaliness, or roughness", "skin irritation", "warts",
        "skin pain", "wrinkles on skin", "itchy scalp", "dry or flaky scalp",
        "irregular appearing scalp", "irregular appearing nails", "too little hair",
        "unwanted hair", "diaper rash", "skin on leg or foot looks infected",
        "skin on arm or hand looks infected",
    ],
    "Cardiologist": [
        "sharp chest pain", "burning chest pain", "chest tightness", "palpitations",
        "irregular heartbeat", "increased heart rate", "decreased heart rate",
        "peripheral edema", "poor circulation", "leg swelling", "ankle swelling",
    ],
    "Pulmonologist": [
        "shortness of breath", "difficulty breathing", "cough", "wheezing",
        "coughing up sputum", "hemoptysis", "congestion in chest", "apnea",
        "abnormal breathing sounds", "hurts to breath", "breathing fast",
    ],
    "Gastroenterologist": [
        "sharp abdominal pain", "upper abdominal pain", "lower abdominal pain",
        "burning abdominal pain", "nausea", "vomiting", "vomiting blood", "diarrhea",
        "constipation", "heartburn", "stomach bloating", "abdominal distention",
        "swollen abdomen", "flatulence", "regurgitation", "regurgitation.1",
        "blood in stool", "melena", "rectal bleeding", "incontinence of stool",
        "changes in stool appearance", "pain of the anus", "itching of the anus",
        "mass or swelling around the anus", "jaundice", "difficulty in swallowing",
    ],
    "Neurologist": [
        "headache", "frontal headache", "dizziness", "fainting", "seizures",
        "abnormal involuntary movements", "loss of sensation", "paresthesia",
        "focal weakness", "slurring words", "disturbance of memory", "weakness",
        "sleepiness", "arm weakness", "leg weakness", "back weakness",
    ],
    "Orthopedist": [
        "back pain", "low back pain", "neck pain", "joint pain", "joint swelling",
        "knee pain", "knee swelling", "knee weakness", "hip pain", "shoulder pain",
        "shoulder swelling", "shoulder weakness", "shoulder stiffness or tightness",
        "arm pain", "arm swelling", "arm stiffness or tightness", "wrist pain",
        "wrist swelling", "wrist stiffness or tightness", "wrist weakness",
        "hand or finger pain", "hand or finger swelling", "elbow pain", "elbow swelling",
        "ankle pain", "ankle swelling", "ankle weakness", "foot or toe pain",
        "foot or toe swelling", "leg pain", "muscle pain", "muscle weakness",
        "muscle stiffness or tightness", "muscle cramps, contractures, or spasms",
        "bones are painful", "problems with movement", "stiffness all over",
        "bowlegged or knock-kneed",
    ],
    "Endocrinologist": [
        "weight gain", "recent weight loss", "excessive appetite", "thirst",
        "excessive growth", "flushing", "feeling cold", "feeling hot",
    ],
    "Nephrologist": [
        "side pain", "fluid retention", "low urine output", "blood in urine",
        "symptoms of the kidneys", "kidney mass", "leg swelling",
    ],
}


def _icd10_to_specialty(icd_str: str, sym_counts: Dict[str, int], disease_low: str) -> Tuple[str, str, str]:
    """Map an official ICD-10-CM code string + symptom context to primary & secondary specialties."""
    codes = [c.strip().upper() for c in (icd_str or "").split(",") if c.strip()]
    if not codes:
        return "", "", ""
    c0 = codes[0]
    letter = c0[0]
    m_num = re.search(r"^[A-Z](\d{2})", c0)
    num = int(m_num.group(1)) if m_num else -1

    # Acute external injury, fracture, burn, poisoning, trauma
    if letter in {"S", "T"}:
        if 0 <= num <= 99 and any(w in disease_low for w in ("fracture", "dislocation", "sprain", "strain", "meniscus", "rotator cuff", "tendinitis", "bursitis", "carpal tunnel")):
            if "skull" in disease_low or "spine" in disease_low or "rib" in disease_low:
                return "Unmapped / Clinical Review Required", "Orthopedist", f"ICD-10 {c0} (axial/cranial trauma requiring surgical or urgent evaluation)"
            return "Orthopedist", "Unmapped / Clinical Review Required", f"ICD-10 {c0} (mechanical musculoskeletal injury)"
        return "Unmapped / Clinical Review Required", "General/Internal Medicine Review", f"ICD-10 {c0} (acute injury, poisoning, burn, or trauma outside outpatient triage scope)"

    if letter == "V" or letter == "W" or letter == "X" or letter == "Y" or letter == "Z":
        return "General/Internal Medicine Review", "", f"ICD-10 {c0} (external/factor code requiring clinician review)"

    if letter == "Q":
        return "Unmapped / Clinical Review Required", "General/Internal Medicine Review", f"ICD-10 {c0} (congenital anomaly; specialty depends on surgical/pediatric domain)"

    if letter == "P":
        return "Unmapped / Clinical Review Required", "General/Internal Medicine Review", f"ICD-10 {c0} (perinatal/neonatal disorder; pediatric/obstetric domain not explicitly modeled)"

    if letter == "O":
        return "Gynecologist / Obstetrician", "", f"ICD-10 {c0} (pregnancy, childbirth, and puerperium)"

    if letter == "N":
        if 0 <= num <= 19:
            return "Nephrologist", "Urologist", f"ICD-10 {c0} (intrinsic renal/glomerular/tubulointerstitial disorder)"
        if 20 <= num <= 53:
            return "Urologist", "Nephrologist" if num <= 29 else "", f"ICD-10 {c0} (urinary tract stone/bladder/prostate/male GU disorder)"
        return "Gynecologist / Obstetrician", "", f"ICD-10 {c0} (breast or female pelvic reproductive disorder)"

    if letter == "H":
        if 0 <= num <= 59:
            return "Ophthalmologist", "", f"ICD-10 {c0} (disorders of eye and adnexa)"
        return "ENT Specialist", "Neurologist" if num == 81 else "", f"ICD-10 {c0} (disorders of ear, mastoid, or vestibular apparatus)"

    if letter == "F":
        return "Psychiatrist", "Neurologist" if num <= 9 else "", f"ICD-10 {c0} (mental, behavioral, and neurodevelopmental disorders)"

    if letter == "G":
        if 47 <= num <= 47:
            return "Neurologist", "Pulmonologist", f"ICD-10 {c0} (sleep disorder; overlap with sleep apnea)"
        return "Neurologist", "", f"ICD-10 {c0} (nervous system disorder)"

    if letter == "I":
        if 60 <= num <= 69:
            return "Neurologist", "Cardiologist", f"ICD-10 {c0} (cerebrovascular disease)"
        if num == 84:
            return "Gastroenterologist", "", f"ICD-10 {c0} (hemorrhoids)"
        return "Cardiologist", "", f"ICD-10 {c0} (circulatory/cardiovascular system)"

    if letter == "J":
        if (0 <= num <= 6) or (30 <= num <= 39):
            return "ENT Specialist", "General Physician", f"ICD-10 {c0} (upper respiratory, sinus, pharyngeal, laryngeal disorder)"
        return "Pulmonologist", "General Physician", f"ICD-10 {c0} (lower respiratory / pulmonary disorder)"

    if letter == "K":
        if 0 <= num <= 14:
            return "Dentist", "ENT Specialist", f"ICD-10 {c0} (oral cavity, salivary glands, and jaw disorder)"
        return "Gastroenterologist", "", f"ICD-10 {c0} (digestive/hepatobiliary system)"

    if letter == "L":
        return "Dermatologist", "", f"ICD-10 {c0} (skin and subcutaneous tissue)"

    if letter == "M":
        if (5 <= num <= 14) or (30 <= num <= 36):
            return "Rheumatologist", "Orthopedist", f"ICD-10 {c0} (inflammatory arthropathy / systemic connective tissue disorder)"
        return "Orthopedist", "", f"ICD-10 {c0} (mechanical musculoskeletal / dorsopathy / bone disorder)"

    if letter == "E":
        return "Endocrinologist", "General Physician", f"ICD-10 {c0} (endocrine, nutritional, and metabolic disorder)"

    if letter == "D":
        if 50 <= num <= 89:
            return "Hematologist", "", f"ICD-10 {c0} (hematologic / immune blood disorder)"
        return "Oncologist", "", f"ICD-10 {c0} (neoplasm / hematologic neoplasia)"

    if letter == "C":
        sec = ""
        if 30 <= num <= 39:
            sec = "Pulmonologist"
        elif 15 <= num <= 26:
            sec = "Gastroenterologist"
        elif 50 <= num <= 58:
            sec = "Gynecologist / Obstetrician"
        elif 60 <= num <= 68:
            sec = "Urologist"
        elif 70 <= num <= 72:
            sec = "Neurologist"
        elif 81 <= num <= 96:
            sec = "Hematologist"
        return "Oncologist", sec, f"ICD-10 {c0} (malignant neoplasm)"

    if letter in {"A", "B"}:
        sec = ""
        if sym_counts.get("Dermatologist", 0) >= 2:
            sec = "Dermatologist"
        elif sym_counts.get("Pulmonologist", 0) >= 2:
            sec = "Pulmonologist"
        elif sym_counts.get("Gastroenterologist", 0) >= 2:
            sec = "Gastroenterologist"
        elif sym_counts.get("Ophthalmologist", 0) >= 2:
            sec = "Ophthalmologist"
        elif sym_counts.get("Gynecologist / Obstetrician", 0) >= 2:
            sec = "Gynecologist / Obstetrician"
        return "Infectious Disease Specialist", sec or "General Physician", f"ICD-10 {c0} (infectious / parasitic disease)"

    if letter == "R":
        return "General/Internal Medicine Review", "", f"ICD-10 {c0} (undifferentiated symptom/sign code)"

    return "", "", ""


def _curated_non_nlm_mapping(
    disease: str,
    sym_counts: Dict[str, int],
    unique_n: int,
) -> Tuple[str, str, str, str]:
    """Classify conditions lacking exact NLM match using nosology + actual Kaggle symptom profile."""
    dl = disease.lower().strip()

    # Surgical emergencies, open wounds, foreign bodies, crush injuries, congenital, poisonings -> DO NOT force outpatient specialty
    if any(
        tok in dl
        for tok in (
            "open wound",
            "foreign body",
            "injury of",
            "crush injury",
            "poisoning due to",
            "burn",
            "frostbite",
            "heat stroke",
            "drowning",
            "congenital",
            "neonatal",
            "newborn",
            "infant",
            "trisomy",
            "syndrome",
        )
    ):
        # Some congenital/syndrome items have clear medical home if verified later; keep UNMAPPED / NEEDS_CLINICAL_REVIEW
        if any(tok in dl for tok in ("open wound", "foreign body", "crush injury", "poisoning due to", "burn", "frostbite", "heat stroke")):
            return (
                "Unmapped / Clinical Review Required",
                "General/Internal Medicine Review",
                "UNMAPPED",
                "Acute trauma, burn, foreign body, or toxicology condition lies outside elective outpatient triage; requires ER/surgical workflow review.",
            )
        return (
            "Unmapped / Clinical Review Required",
            "General/Internal Medicine Review",
            "NEEDS_CLINICAL_REVIEW",
            "Congenital, neonatal, or multi-system syndrome requires specialized pediatric/genetics mapping approval before clinical use.",
        )

    # Strong multi-symptom + clinical organ concordance checks (always verifying Kaggle symptoms match!)
    if sym_counts:
        top_dom, top_cnt = max(sym_counts.items(), key=lambda kv: kv[1])
    else:
        top_dom, top_cnt = "", 0

    # Specific medical condition groups anchored to ABMS/WHO ICD-11 clinical specialty definitions + symptom check
    domain_rules: List[Tuple[Tuple[str, ...], str, str, str]] = [
        (("cancer", "carcinoma", "sarcoma", "lymphoma", "leukemia", "melanoma", "myeloma", "tumor", "neoplasm", "malignancy"), "Oncologist", "", "WHO ICD-11 neoplasm taxonomy; oncology specialist review."),
        (("pregnancy", "placenta", "preeclampsia", "eclampsia", "ectopic", "miscarriage", "abortion", "postpartum", "vaginal", "vulva", "ovarian", "uterine", "cervical polyp", "endometri", "menstru", "menopaus", "fibroid", "pelvic inflammatory", "mastitis", "breast"), "Gynecologist / Obstetrician", "", "ABMS Obstetrics & Gynecology domain aligned with pelvic/obstetric/breast symptoms."),
        (("prostate", "testic", "epididym", "hydrocele", "varicocele", "phimosis", "balanitis", "penis", "erectile", "kidney stone", "urolithiasis", "nephrolithiasis", "cystitis", "urethritis", "urinary tract", "vesicoureteral", "incontinence", "urethral"), "Urologist", "", "ABMS Urology domain aligned with urinary/male genitourinary symptoms."),
        (("renal", "kidney injury", "kidney failure", "kidney disease", "nephritis", "glomerul", "nephrotic", "polycystic kidney", "pyelonephritis"), "Nephrologist", "Urologist", "ABMS Nephrology domain for renal parenchymal pathology."),
        (("abscess of the lung", "empyema", "asthma", "bronch", "pneumonia", "copd", "emphysema", "pulmonary", "pleur", "pneumothorax", "atelectasis", "sleep apnea", "respiratory", "silicosis", "asbestosis", "sarcoidosis", "croup"), "Pulmonologist", "", "ABMS Pulmonary Disease taxonomy."),
        (("otitis", "ear", "hearing loss", "tinnitus", "vertigo", "meniere", "mastoid", "eustachian", "labyrinth", "sinusitis", "rhinitis", "deviated nasal", "abscess of nose", "nasal", "abscess of the pharynx", "pharyngitis", "tonsillitis", "laryngitis", "vocal cord", "epiglottitis", "strep throat", "cholesteatoma", "salivary", "parotitis"), "ENT Specialist", "General Physician", "ABMS Otolaryngology (ENT) domain aligned with ear/nose/throat/vestibular symptoms."),
        (("tooth", "dental", "caries", "gingiv", "periodont", "pulpitis", "periapical", "aphthous", "mouth ulcer", "oral", "temporomandibular", "jaw"), "Dentist", "ENT Specialist", "Oral/dental pathology domain aligned with tooth/gum/jaw symptoms."),
        (("depression", "anxiety", "panic", "bipolar", "schizo", "psychos", "obsessive", "compulsive", "phobia", "ptsd", "post-traumatic", "adhd", "attention deficit", "autism", "anorexia", "bulimia", "eating disorder", "substance", "alcohol abuse", "drug abuse", "withdrawal", "personality disorder", "somatoform", "insomnia", "oppositional", "conduct disorder", "delirium", "dementia"), "Psychiatrist", "Neurologist", "ABMS Psychiatry / DSM-ICD mental & behavioral health taxonomy."),
        (("anemia", "thalassemia", "sickle", "hemophilia", "thrombocytop", "coagul", "polycythemia", "leukopenia", "hemolytic", "purpura", "von willebrand", "myelodysplastic"), "Hematologist", "", "ABMS Hematology domain for blood cell/coagulation disorders."),
        (("lupus", "rheumatoid", "scleroderma", "vasculitis", "sjogren", "polymyalgia", "ankylosing spondylitis", "gout", "pseudogout", "fibromyalgia", "autoimmune", "raynaud", "polymyosit"), "Rheumatologist", "Orthopedist", "ABMS Rheumatology domain for systemic autoimmune/crystal arthropathies."),
        (("diabetes", "thyroid", "hypoglycemia", "hyperglycemia", "cushing", "addison", "pituitary", "acromegaly", "parathyroid", "hyperlipidemia", "hypercholesterolemia", "metabolic", "obesity", "gynecomastia", "polycystic ovarian"), "Endocrinologist", "General Physician", "ABMS Endocrinology & Metabolism taxonomy."),
        (("migraine", "seizure", "epilepsy", "parkinson", "multiple sclerosis", "neuropath", "carpal tunnel", "sciatica", "bell palsy", "trigeminal", "stroke", "hemorrhage", "ischemic attack", "meningitis", "encephalitis", "myasthenia", "guillain", "essential tremor", "cerebral palsy", "restless leg", "huntington", "mononeuritis", "radiculopathy", "hydrocephalus", "concussion"), "Neurologist", "", "ABMS Neurology taxonomy aligned with neurological symptoms."),
        (("heart", "cardiac", "myocard", "pericard", "endocard", "angina", "coronary", "arrhythmia", "atrial", "ventricular", "hypertension", "hypotension", "aortic", "aneurysm", "valve", "mitral", "deep vein thrombosis", "varicose", "thrombophlebitis", "peripheral arterial", "pulmonary embolism"), "Cardiologist", "", "ABMS Cardiovascular Disease taxonomy."),
        (("glaucoma", "cataract", "conjunctiv", "cornea", "retinal", "macular", "blephar", "chalazion", "stye", "keratitis", "uveitis", "strabismus", "astigmatism", "myopia", "hyperopia", "presbyopia", "amblyopia", "optic", "vitreous", "pterygium", "eye", "eyelid", "tear duct"), "Ophthalmologist", "", "ABMS Ophthalmology domain aligned with ocular symptom profile."),
        (("common cold", "viral fever", "allergy", "chronic fatigue"), "General Physician", "", "ABMS Primary Care / Internal Medicine domain."),
        (("esophag", "gastr", "ulcer", "gerd", "reflux", "crohn", "colitis", "diverticul", "celiac", "irritable bowel", "bowel", "intestinal", "appendicitis", "cholecyst", "gallstone", "hepat", "cirrhosis", "pancreat", "hemorrhoid", "anal", "rectal", "hernia", "constipation", "peritonitis", "achalasia", "varices"), "Gastroenterologist", "", "ABMS Gastroenterology & Hepatology taxonomy."),
        (("dermat", "eczema", "psoriasis", "acne", "urticaria", "hives", "fungal infection of", "tinea", "ringworm", "scabies", "impetigo", "cellulitis", "folliculitis", "sebaceous", "keratosis", "alopecia", "vitiligo", "rosacea", "shingles", "herpes zoster", "warts", "molluscum", "melasma", "skin abscess", "cutaneous abscess", "skin ulcer", "onychomycosis", "ingrown nail", "paronychia", "pityriasis", "lichen"), "Dermatologist", "", "ABMS Dermatology taxonomy."),
        (("fracture", "sprain", "strain", "dislocation", "osteoarthritis", "arthritis", "spondylosis", "stenosis", "herniated", "scoliosis", "bursitis", "tendinitis", "plantar fasciitis", "rotator cuff", "meniscus", "osteoporosis", "osteomyelitis", "osteomalacia", "bunion", "hammertoe", "flat feet", "ganglion", "kyphosis", "chondromalacia"), "Orthopedist", "", "ABMS Orthopedic Surgery / Musculoskeletal taxonomy."),
        (("malaria", "dengue", "typhoid", "tuberculosis", "hiv", "syphilis", "gonorrhea", "chlamydia", "sepsis", "lyme", "mononucleosis", "influenza", "viral", "parasit", "amebiasis", "giardiasis", "toxoplasm", "trichomon", "candidiasis", "rabies", "tetanus", "measles", "mumps", "rubella", "chickenpox", "scarlet fever", "pertussis"), "Infectious Disease Specialist", "General Physician", "ABMS Infectious Disease taxonomy."),
    ]

    for terms, prim, sec, basis in domain_rules:
        if any(t in dl for t in terms):
            # Require either >=1 symptom overlap in that domain or unambiguous clinical entity + >=3 unique profiles
            has_sym_evidence = sym_counts.get(prim, 0) > 0 or (sec and sym_counts.get(sec, 0) > 0)
            status = "PROPOSED" if (unique_n >= 3 and has_sym_evidence) else "NEEDS_CLINICAL_REVIEW"
            return prim, sec, status, f"{basis} Active Kaggle symptom alignment count={sym_counts.get(prim, 0)} (unique_profiles={unique_n})."

    # Fallback: use dominant Kaggle symptom cluster ONLY with NEEDS_CLINICAL_REVIEW so reviewer must inspect!
    if top_dom and top_cnt >= 2 and unique_n >= 3:
        return (
            top_dom,
            "General/Internal Medicine Review",
            "NEEDS_CLINICAL_REVIEW",
            f"Lacks NLM ICD-10 exact match; dominant active Kaggle symptom signature ({top_cnt} symptoms) points toward {top_dom}, requiring clinical verification.",
        )

    return (
        "Unmapped / Clinical Review Required",
        "General/Internal Medicine Review",
        "UNMAPPED",
        "Insufficient automated NLM ICD-10 or single-organ symptom evidence; left unmapped for human clinician assignment.",
    )


def build_mapping_artifact(
    kaggle_csv: Path = KAGGLE_CSV_PATH,
    nlm_ref_path: Path = NLM_REF_PATH,
    out_csv: Path = MAPPING_OUT_PATH,
) -> Dict[str, Any]:
    df = pd.read_csv(kaggle_csv)
    sym_cols = [c for c in df.columns if c != "diseases"]
    const_cols = set(detect_constant_zero_columns(df, sym_cols))
    active_cols = [c for c in sym_cols if c not in const_cols]

    dedup = df.drop_duplicates().copy()
    vc_raw = df["diseases"].value_counts()
    vc_ded = dedup["diseases"].value_counts()

    # Precompute active symptom counts per domain per disease in one pass (fast!)
    nlm_refs: Dict[str, Dict[str, Any]] = json.loads(nlm_ref_path.read_text(encoding="utf-8")) if nlm_ref_path.exists() else {}

    # Compute mean symptom rate per disease over active columns
    means_df = dedup.groupby("diseases")[active_cols].mean()

    rows: List[Dict[str, str]] = []
    for disease in sorted(vc_raw.index):
        unique_n = int(vc_ded[disease])
        row_series = means_df.loc[disease]
        active_for_disease = [c for c, val in row_series.sort_values(ascending=False).items() if val > 0]
        top_syms = active_for_disease[:6]

        sym_counts: Dict[str, int] = {}
        active_set = set(active_for_disease)
        for dom, d_cols in SYMPTOM_DOMAIN_MAP.items():
            cnt = len(active_set & set(d_cols))
            if cnt > 0:
                sym_counts[dom] = cnt

        nlm = nlm_refs.get(disease, {})
        icd = str(nlm.get("icd10cm") or "").strip()
        mpl_url = str(nlm.get("medlineplus_url") or "").strip()

        primary = ""
        secondary = ""
        m_status = "PENDING_REVIEW"
        rationale = ""
        ev_source = ""
        ev_url = ""

        if nlm.get("matched_name") and icd:
            p_icd, s_icd, icd_note = _icd10_to_specialty(icd, sym_counts, disease.lower())
            if p_icd:
                primary = p_icd
                secondary = s_icd
                concordant = (p_icd in sym_counts) or (p_icd in {"Infectious Disease Specialist", "Oncologist", "Rheumatologist", "Hematologist", "General/Internal Medicine Review"})
                if p_icd == "Unmapped / Clinical Review Required":
                    m_status = "UNMAPPED"
                elif unique_n >= 3 and concordant:
                    m_status = "PROPOSED"
                else:
                    m_status = "NEEDS_CLINICAL_REVIEW"
                rationale = f"{icd_note}. Observed Kaggle symptoms: {', '.join(top_syms[:4]) or 'none'} (unique_profiles={unique_n})."
                ev_source = f"NIH NLM Clinical Tables (ICD-10-CM {icd}; matched '{nlm['matched_name']}')"
                ev_url = mpl_url or "https://clinicaltables.nlm.nih.gov/"

        if not primary:
            primary, secondary, m_status, cur_note = _curated_non_nlm_mapping(disease, sym_counts, unique_n)
            rationale = f"{cur_note} Observed Kaggle symptoms: {', '.join(top_syms[:4]) or 'none'}."
            ev_source, ev_url = (
                (f"{CANONICAL_REFS['ABMS'][0]} & Kaggle Symptom Signature", CANONICAL_REFS["ABMS"][1])
                if m_status == "PROPOSED"
                else (f"{CANONICAL_REFS['ICD11'][0]} (Pending Clinician Verification)", CANONICAL_REFS["ICD11"][1])
            )

        # Enforce strict taxonomy & Emergency exclusion invariant
        if is_emergency_label_disallowed(primary) or not validate_specialty(primary):
            raise ValueError(f"Taxonomy violation on primary={primary!r} for {disease!r}")
        if secondary and (is_emergency_label_disallowed(secondary) or not validate_specialty(secondary)):
            secondary = ""

        norm_label = re.sub(r"\s+", " ", disease.strip()).title()
        rows.append(
            {
                "source_disease_label": disease,
                "normalized_disease_label": norm_label,
                "proposed_primary_specialty": primary,
                "proposed_secondary_specialty": secondary,
                "mapping_status": m_status,
                "mapping_rationale": rationale,
                "evidence_source": ev_source,
                "evidence_url": ev_url,
                "reviewer_status": "PENDING_REVIEW",
                "review_notes": f"raw_n={int(vc_raw[disease])}; unique_n={unique_n}; pending qualified human review.",
            }
        )

    save_disease_mappings(rows, out_csv)

    summary = {
        "total_diseases": len(rows),
        "by_mapping_status": {},
        "by_primary_specialty": {},
    }
    for r in rows:
        ms = r["mapping_status"]
        sp = r["proposed_primary_specialty"]
        summary["by_mapping_status"][ms] = summary["by_mapping_status"].get(ms, 0) + 1
        summary["by_primary_specialty"][sp] = summary["by_primary_specialty"].get(sp, 0) + 1
    return summary


if __name__ == "__main__":
    res = build_mapping_artifact()
    print(json.dumps(res, indent=2))
