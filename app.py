import streamlit as st
from datetime import date
from mock_data import DEMO_HOSPITALS
from pages_public import render_public_page
from services.api_client import login_account, register_account, complete_patient_profile
from pages_patient import render_patient_page
from pages_pro import render_pro_page
# =====================================
# PAGE CONFIG & CSS
# =====================================
st.set_page_config(
    page_title="MediSense AI — Clinical Screening & Wellness",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

with open("style.css", "r", encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)

# =====================================
# SESSION STATE INITIALIZATION (WELCOME FIRST)
# =====================================
if "is_logged_in" not in st.session_state:
    st.session_state.is_logged_in = False

if "user_role" not in st.session_state:
    st.session_state.user_role = None
if "auth_token" not in st.session_state:
    st.session_state.auth_token = None
if "patient_id" not in st.session_state:
    st.session_state.patient_id = None
if "doctor_id" not in st.session_state:
    st.session_state.doctor_id = None
if "user_email" not in st.session_state:
    st.session_state.user_email = None
if "profile_complete" not in st.session_state:
    st.session_state.profile_complete = False
if "is_demo_account" not in st.session_state:
    st.session_state.is_demo_account = False
if "record_uid" not in st.session_state:
    st.session_state.record_uid = None

if "page" not in st.session_state:
    st.session_state.page = "Welcome"

if "user_name" not in st.session_state:
    st.session_state.user_name = "Mahek Mankar"

if "selected_region" not in st.session_state:
    st.session_state.selected_region = "Chest"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        ("ai", "Hello! I am your MediSense AI Assistant. Click a body region on the left or describe how you're feeling.")
    ]

if "assess_step" not in st.session_state:
    st.session_state.assess_step = 1

if "assess_data" not in st.session_state:
    st.session_state.assess_data = {
        "age": 19,
        "gender": "Female",
        "feeling": "Mild Discomfort",
        "symptoms": [],
        "duration": "Today (Less than 24 hrs)",
        "severity": 3,
        "notes": ""
    }

if "assessments" not in st.session_state:
    st.session_state.assessments = [
        {"date": "05 Dec 2026", "symptoms": "Mild Headache, Fatigue", "severity": "4/10", "duration": "1 – 3 Days"}
    ]

if "reports" not in st.session_state:
    st.session_state.reports = [
        {
            "id": "RPT-101",
            "title": "Complete Blood Count (CBC).pdf",
            "category": "Blood Test",
            "date": "28 Nov 2026",
            "lab": "CityCare Diagnostics",
            "status": "Reviewed",
            "summary": "Routine blood count report.",
            "notes": "Demo report for review."
        },
        {
            "id": "RPT-102",
            "title": "Lipid & Glucose Panel.pdf",
            "category": "Lipid Profile",
            "date": "14 Nov 2026",
            "lab": "Emerald Grove Lab",
            "status": "Normal",
            "summary": "Lipid and glucose test report.",
            "notes": "Demo report for review."
        }
    ]
if "appointments" not in st.session_state:
    st.session_state.appointments = [
        {
            "id": "APT-301",
            "doctor": "Dr. Ananya Sharma",
            "specialty": "General Physician",
            "hospital": "Emerald Grove Multi-Specialty Hospital (Sector 14)",
            "date": "14 Dec 2026 (Monday)",
            "slot": "11:30 AM",
            "mode": "In-Person Clinic Visit",
            "status": "Confirmed"
        }
    ]

if "selected_slot" not in st.session_state:
    st.session_state.selected_slot = "10:00 AM"

if "cart" not in st.session_state:
    st.session_state.cart = {}

if "orders" not in st.session_state:
    st.session_state.orders = []

if "saved_hospitals" not in st.session_state:
    st.session_state.saved_hospitals = ["Emerald Grove Multi-Specialty Hospital"]

if "selected_hospital_card" not in st.session_state:
    st.session_state.selected_hospital_card = DEMO_HOSPITALS[0]["name"]
    
    # Doctor & Admin Portal Defaults

if "doctor_followups" not in st.session_state:
    st.session_state.doctor_followups = []

if "admin_users" not in st.session_state:
    st.session_state.admin_users = []

if "pending_doctors" not in st.session_state:
    st.session_state.pending_doctors = []

if "hospitals_list" not in st.session_state:
    st.session_state.hospitals_list = DEMO_HOSPITALS.copy()


def navigate(target_page: str):
    st.session_state.page = target_page


# =====================================
# PAGE GROUPS BY ROLE
# =====================================
PUBLIC_PAGES = ["Welcome", "Landing Page", "About MediSense", "How It Works", "Login", "Signup"]

PATIENT_PAGES = [
    "Dashboard",
    "AI Health Assistant",
    "Health Assessment",
    "Lab Report Upload",
    "My Health Reports",
    "Health History",
    "Pharmacy & Medicines",
    "My Orders",
    "Nearby Hospitals",
    "Appointment Booking",
    "Specialist Directory",
    "Profile & Settings"
]

DOCTOR_PAGES = [
    "Doctor Dashboard",
    "Patient Reports",
    "Appointment Management",
    "Patient Follow-up"

]

ADMIN_PAGES = [
    "User Management",
    "Doctor Verification",
    "Hospital Management",
    "System Monitoring"
]


# =====================================
# SIDEBAR (NO PORTAL SWITCH DROPDOWN)
# =====================================
with st.sidebar:
    st.markdown("""
    <div class="brand">
        <h2>MediSense AI</h2>
        <p>Clinical Screening & Wellness Ecosystem</p>
    </div>
    """, unsafe_allow_html=True)

    # Not Logged In -> Only Welcome / Login / Signup navigation
    if not st.session_state.is_logged_in:
        st.markdown('<span class="badge-green">WELCOME & ACCESS</span>', unsafe_allow_html=True)
        for p_name in PUBLIC_PAGES:
            btn_text = "Home / Login Gateway" if p_name == "Welcome" else p_name
            if st.button(
                btn_text,
                key=f"nav_pub_{p_name}",
                type="primary" if st.session_state.page == p_name else "secondary",
                use_container_width=True
            ):
                navigate(p_name)
                st.rerun()

    # Logged In -> Locked to Chosen Role's Portal Only
    else:
        role = st.session_state.user_role or "Patient"
        st.markdown(f'<span class="badge-green">{role.upper()} PORTAL</span>', unsafe_allow_html=True)

        if role == "Patient":
            menu_list = PATIENT_PAGES
        elif role == "Doctor":
            menu_list = DOCTOR_PAGES
        else:
            menu_list = ADMIN_PAGES

        for p_name in menu_list:
            if st.button(
                p_name,
                key=f"nav_role_{p_name}",
                type="primary" if st.session_state.page == p_name else "secondary",
                use_container_width=True
            ):
                navigate(p_name)
                st.rerun()

        st.markdown("<hr style='border-color: rgba(255,255,255,0.2); margin: 16px 0;'>", unsafe_allow_html=True)
        if st.button("⏻   Logout / Switch Account", use_container_width=True, key="sidebar_logout_btn"):
            st.session_state.is_logged_in = False
            st.session_state.user_role = None
            for auth_key in ("auth_token", "patient_id", "doctor_id", "user_email", "profile_complete", "is_demo_account", "record_uid"):
                st.session_state.pop(auth_key, None)
            st.session_state.page = "Welcome"
            st.rerun()

# =====================================
# MAIN PAGE ROUTER
# =====================================
current_page = st.session_state.page

if not st.session_state.is_logged_in:
    if current_page not in PUBLIC_PAGES:
        current_page = "Welcome"
        st.session_state.page = "Welcome"
    render_public_page(current_page, navigate)
else:
    role = st.session_state.user_role or "Patient"
    if role == "Patient":
        if (not st.session_state.get("profile_complete", False)
                or not st.session_state.get("patient_id")):
            st.session_state.page = "Profile Setup"
            render_public_page("Profile Setup", navigate)
        else:
            if current_page not in PATIENT_PAGES:
                current_page = "Dashboard"
                st.session_state.page = "Dashboard"
            render_patient_page(current_page, navigate)
    elif role == "Doctor":
        if current_page not in DOCTOR_PAGES:
            current_page = "Doctor Dashboard"
            st.session_state.page = "Doctor Dashboard"
        render_pro_page(current_page, navigate)
    else:
        if current_page not in ADMIN_PAGES:
            current_page = "User Management"
            st.session_state.page = "User Management"
        render_pro_page(current_page, navigate)

st.markdown(
    "<div style='text-align:center; color:#6D8071; font-size:12px; margin-top:32px;'>"
    "MediSense AI — Interactive Healthcare Screening & Wellness Platform"
    "</div>",
    unsafe_allow_html=True
)