# mock_data.py — Demo data for MediSense AI Hackathon Prototype
BODY_REGIONS = {
    "Head & Neck": {
        "organs": "Brain, Sinuses, Eyes, Ears, Throat & Cervical Spine",
        "overview": "Controls sensory functions, respiratory airway entry, and neurological signaling. Head and neck symptoms often stem from sinus congestion, tension, dehydration, or viral upper respiratory infections.",
        "symptoms": ["Headache / Migraine", "Sore Throat", "Sinus Pressure", "Dizziness / Vertigo", "Neck Stiffness"],
        "specialist": "General Physician / ENT Specialist / Neurologist",
        "tips": "Stay hydrated, rest your eyes from screens, and monitor if fever or severe stiffness accompanies the pain.",
        "reply": "I've highlighted the **Head & Neck** region. Common causes include tension headaches, sinus congestion, or mild dehydration. Are you experiencing any fever, throbbing pain, or throat irritation?"
    },
    "Chest": {
        "organs": "Heart, Lungs, Bronchi, Ribs & Esophagus",
        "overview": "Houses the vital cardiovascular and respiratory systems responsible for oxygen exchange and blood circulation. Chest discomfort can range from simple acid reflux (GERD) or muscle strain to respiratory or cardiac issues.",
        "symptoms": ["Dry or Wet Cough", "Shortness of Breath", "Chest Tightness", "Heartburn / Acidity", "Palpitations"],
        "specialist": "Cardiologist / Pulmonologist",
        "tips": "Avoid heavy spicy meals before lying down. Seek immediate urgent care if chest pressure radiates to your left arm or jaw.",
        "reply": "You selected **Chest**. Mild tightness or cough can stem from seasonal allergies, acid reflux, or respiratory strain. When did you first notice this feeling?"
    },
    "Abdomen": {
        "organs": "Stomach, Liver, Gallbladder, Intestines, Pancreas & Kidneys",
        "overview": "Manages digestion, nutrient absorption, metabolic filtering, and fluid balance. Abdominal symptoms are frequently linked to acidity, gastritis, food sensitivity, or mild gastrointestinal infections.",
        "symptoms": ["Acidity / Bloating", "Stomach Cramps", "Nausea / Vomiting", "Indigestion", "Loss of Appetite"],
        "specialist": "Gastroenterologist / General Physician",
        "tips": "Eat light, easily digestible meals, drink oral rehydration fluids, and avoid excessive caffeine or fried food.",
        "reply": "You selected **Abdomen**. Digestive discomfort, bloating, or acidity often relates to meal timing, hydration, or gastritis. Is the discomfort dull or sharp?"
    },
    "Upper & Lower Limbs": {
        "organs": "Shoulder, Elbow, Wrist, Hip, Knee, Ankle Joints, Muscles & Nerves",
        "overview": "Supports body movement, weight-bearing posture, and fine motor activity. Limb pain or tingling commonly arises from muscular fatigue, joint inflammation, vitamin deficiencies (Vitamin D/B12), or repetitive strain.",
        "symptoms": ["Joint Stiffness", "Muscle Soreness", "Knee or Shoulder Pain", "Tingling / Numbness", "Swelling"],
        "specialist": "Orthopedist / Physiotherapist",
        "tips": "Apply warm or cold compress based on swelling, practice gentle stretching, and avoid sudden heavy lifting.",
        "reply": "You selected **Upper & Lower Limbs**. Joint stiffness or muscle soreness can be triggered by physical strain, posture, or vitamin deficiencies. Did it start after exercise or injury?"
    },
    "Back & Spine": {
        "organs": "Cervical, Thoracic & Lumbar Vertebrae, Spinal Discs & Paraspinal Muscles",
        "overview": "Provides structural support to the entire upper body and protects the central spinal cord. Back pain is most commonly caused by prolonged sitting posture, lumbar muscle strain, or disc pressure.",
        "symptoms": ["Lower Back Ache", "Upper Back Stiffness", "Postural Fatigue", "Radiating Leg Pain", "Muscle Spasm"],
        "specialist": "Orthopedist / Spine Specialist",
        "tips": "Maintain ergonomic chair support, take a 5-minute walk every 45 minutes of sitting, and sleep on a firm mattress.",
        "reply": "You selected **Back & Spine**. Lower or upper back stiffness frequently comes from prolonged sitting posture or muscle tension. Does stretching or resting relieve it?"
    },
    "General / Systemic": {
        "organs": "Immune System, Endocrine Glands, Blood Circulation & Metabolism",
        "overview": "Affects the whole body rather than a single localized organ. Systemic symptoms usually indicate immune response to viral/bacterial infections, sleep deprivation, anemia, or metabolic imbalances.",
        "symptoms": ["Low-Grade Fever", "Persistent Fatigue", "Body Ache & Chills", "Weakness", "Unexplained Sweating"],
        "specialist": "General Physician / Internal Medicine",
        "tips": "Track your body temperature twice daily, prioritize 7–8 hours of sleep, and consider a basic CBC blood panel if fatigue persists.",
        "reply": "You selected **General / Systemic** symptoms such as fatigue or fever. Tracking your temperature and sleep duration helps narrow down patterns. How long have you felt this way?"
    }
}

DEMO_REPORTS = [
    {
        "id": "RPT-104",
        "title": "Complete Blood Count (CBC)",
        "category": "Blood Test",
        "date": "02 Dec 2026",
        "lab": "MediSense Diagnostics Lab",
        "status": "Reviewed",
        "summary": "Hemoglobin: 13.8 g/dL (Normal) | WBC: 6,800 /µL (Normal) | Platelets: 245,000 /µL (Normal).",
        "notes": "All hematology markers fall within standard reference intervals (Demo Data)."
    },
    {
        "id": "RPT-103",
        "title": "Vitamin D & B12 Profile",
        "category": "Nutrition",
        "date": "28 Nov 2026",
        "lab": "GreenValley Pathology",
        "status": "Attention Needed",
        "summary": "Vitamin D (25-OH): 21 ng/mL (Mildly Low) | Vitamin B12: 410 pg/mL (Normal).",
        "notes": "Mild Vitamin D insufficiency noted. Morning sunlight exposure and dietary review suggested (Demo Data)."
    },
    {
        "id": "RPT-102",
        "title": "Lipid & Cholesterol Panel",
        "category": "Cardiac",
        "date": "15 Nov 2026",
        "lab": "MediSense Diagnostics Lab",
        "status": "Reviewed",
        "summary": "Total Cholesterol: 176 mg/dL | LDL: 102 mg/dL | HDL: 54 mg/dL | Triglycerides: 118 mg/dL.",
        "notes": "Healthy lipid balance maintained (Demo Data)."
    },
    {
        "id": "RPT-101",
        "title": "Annual Wellness Checkup",
        "category": "General",
        "date": "04 Oct 2026",
        "lab": "CityCare Health Center",
        "status": "Reviewed",
        "summary": "BP: 118/76 mmHg | Resting HR: 72 bpm | Fasting Glucose: 91 mg/dL.",
        "notes": "Baseline vitals stable across all metrics (Demo Data)."
    }
]

DEMO_DOCTORS = [
    {
        "id": "DOC-01",
        "name": "Dr. Ananya Sharma",
        "specialty": "General Physician",
        "experience": "12 Years",
        "hospital": "Emerald Grove Multi-Specialty Hospital",
        "rating": "4.9 ★",
        "fee": "₹600",
        "availability": "Mon, Wed, Fri | 10:00 AM – 04:00 PM",
        "bio": "Specializes in preventive medicine, metabolic wellness, and primary diagnostics.",
        "schedules": [
            {
                "hospital": "Emerald Grove Multi-Specialty Hospital (Sector 14)",
                "fee": "₹600",
                "open_days": ["Monday", "Wednesday", "Friday"],
                "open_slots": ["10:00 AM", "11:30 AM", "02:30 PM", "04:00 PM"],
                "booked_slots": ["01:00 PM"]
            },
            {
                "hospital": "CityCare Community Health Center (Arera Colony)",
                "fee": "₹500",
                "open_days": ["Tuesday", "Thursday", "Saturday"],
                "open_slots": ["05:00 PM", "06:15 PM", "07:30 PM"],
                "booked_slots": ["05:30 PM"]
            }
        ]
    },
    {
        "id": "DOC-02",
        "name": "Dr. Rohan Deshmukh",
        "specialty": "Cardiologist",
        "experience": "15 Years",
        "hospital": "MediSense Heart & Vascular Institute",
        "rating": "4.8 ★",
        "fee": "₹1,000",
        "availability": "Tue, Thu, Sat | 11:00 AM – 03:00 PM",
        "bio": "Senior interventional cardiologist focused on non-invasive cardiac screening and hypertension.",
        "schedules": [
            {
                "hospital": "MediSense Heart & Vascular Institute (Civil Lines)",
                "fee": "₹1,000",
                "open_days": ["Tuesday", "Thursday", "Saturday"],
                "open_slots": ["11:00 AM", "12:30 PM", "02:30 PM"],
                "booked_slots": ["01:30 PM"]
            },
            {
                "hospital": "Emerald Grove Multi-Specialty Hospital (Sector 14)",
                "fee": "₹1,100",
                "open_days": ["Monday", "Friday"],
                "open_slots": ["04:30 PM", "06:00 PM"],
                "booked_slots": ["05:15 PM"]
            }
        ]
    },
    {
        "id": "DOC-03",
        "name": "Dr. Meera Nair",
        "specialty": "Dermatologist",
        "experience": "9 Years",
        "hospital": "SageSkin & Wellness Clinic",
        "rating": "4.9 ★",
        "fee": "₹750",
        "availability": "Mon – Fri | 02:00 PM – 07:00 PM",
        "bio": "Expert in clinical dermatology, allergy testing, and holistic skin care.",
        "schedules": [
            {
                "hospital": "SageSkin & Wellness Clinic (MP Nagar)",
                "fee": "₹750",
                "open_days": ["Monday", "Wednesday", "Friday"],
                "open_slots": ["02:00 PM", "03:30 PM", "05:30 PM", "06:45 PM"],
                "booked_slots": ["04:30 PM"]
            },
            {
                "hospital": "CityCare Community Health Center (Arera Colony)",
                "fee": "₹700",
                "open_days": ["Tuesday", "Saturday"],
                "open_slots": ["10:30 AM", "12:00 PM"],
                "booked_slots": ["11:15 AM"]
            }
        ]
    },
    {
        "id": "DOC-04",
        "name": "Dr. Vikramaditya Rao",
        "specialty": "Orthopedist",
        "experience": "14 Years",
        "hospital": "Emerald Grove Multi-Specialty Hospital",
        "rating": "4.7 ★",
        "fee": "₹850",
        "availability": "Mon, Wed, Fri | 09:30 AM – 01:30 PM",
        "bio": "Focuses on sports injuries, posture rehabilitation, and joint mobility.",
        "schedules": [
            {
                "hospital": "Emerald Grove Multi-Specialty Hospital (Sector 14)",
                "fee": "₹850",
                "open_days": ["Monday", "Wednesday", "Friday"],
                "open_slots": ["09:30 AM", "11:00 AM", "12:45 PM"],
                "booked_slots": ["10:15 AM"]
            },
            {
                "hospital": "MediSense Heart & Vascular Institute (Civil Lines)",
                "fee": "₹900",
                "open_days": ["Thursday", "Saturday"],
                "open_slots": ["03:00 PM", "04:30 PM"],
                "booked_slots": ["03:45 PM"]
            }
        ]
    }
]
DEMO_HOSPITALS = [
    {
        "name": "Emerald Grove Multi-Specialty Hospital",
        "area": "Sector 14, Green Park Avenue",
        "distance": "1.8 km away",
        "emergency": "24/7 Emergency & ICU",
        "departments": "Cardiology, General Medicine, Orthopedics, Diagnostics",
        "phone": "+91 755-248-9010"
    },
    {
        "name": "MediSense Heart & Vascular Institute",
        "area": "Civil Lines, Lakeview Road",
        "distance": "3.4 km away",
        "emergency": "24/7 Cardiac Care",
        "departments": "Cardiology, Pulmonology, Preventive Screening",
        "phone": "+91 755-248-9044"
    },
    {
        "name": "CityCare Community Health Center",
        "area": "Arera Colony, E-4",
        "distance": "4.1 km away",
        "emergency": "Urgent Care (7 AM – 11 PM)",
        "departments": "General Medicine, Pediatrics, Pathology Lab",
        "phone": "+91 755-248-9120"
    }
]

DEMO_PHARMACIES = [
    {
        "name": "GreenLeaf 24/7 Chemist & Druggist",
        "area": "Opposite Emerald Grove Hospital, Sector 14",
        "hours": "Open 24 Hours",
        "delivery": "Free Home Delivery (30 mins)",
        "phone": "+91 98260-11223"
    },
    {
        "name": "CarePlus Wellness Pharmacy",
        "area": "Main Market, Arera Colony",
        "hours": "08:00 AM – 11:30 PM",
        "delivery": "Express Pickup & Delivery",
        "phone": "+91 98260-44556"
    },
    {
        "name": "MediTrust LifeCare Store",
        "area": "Lakeview Road, Civil Lines",
        "hours": "Open 24 Hours",
        "delivery": "Cold-Chain Medicines Available",
        "phone": "+91 98260-77889"
    }
]

DEMO_TIMELINE = [
    ("02 Dec 2026", "Lab Report Uploaded", "Complete Blood Count (CBC) — All markers normal", "▤"),
    ("28 Nov 2026", "Lab Report Reviewed", "Vitamin D & B12 Profile — Mild Vitamin D insufficiency", "💧"),
    ("22 Nov 2026", "AI Health Assessment", "Completed guided wellness & fatigue check-in", "♡"),
    ("10 Nov 2026", "Doctor Consultation", "Follow-up visit with Dr. Ananya Sharma (General Physician)", "🩺"),
    ("04 Oct 2026", "Annual Checkup", "Baseline vitals & blood pressure recorded", "✚")
]

DEMO_USERS = [
    {"ID": "USR-001", "Name": "Mahek Mankar", "Role": "Patient", "Email": "mahek@medisense.demo", "Status": "Active"},
    {"ID": "USR-002", "Name": "Dr. Ananya Sharma", "Role": "Doctor", "Email": "ananya.md@medisense.demo", "Status": "Verified"},
    {"ID": "USR-003", "Name": "Dr. Rohan Deshmukh", "Role": "Doctor", "Email": "rohan.cardio@medisense.demo", "Status": "Verified"},
    {"ID": "USR-004", "Name": "Aarav Patel", "Role": "Patient", "Email": "aarav.p@medisense.demo", "Status": "Active"},
    {"ID": "USR-005", "Name": "System Admin", "Role": "Admin", "Email": "admin@medisense.demo", "Status": "Active"}
]