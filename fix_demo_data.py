from pathlib import Path
import re

path = Path("app.py")
code = path.read_text(encoding="utf-8")

# Remove demo hospital import
code = re.sub(
    r"(?m)^from mock_data import DEMO_HOSPITALS\s*\n",
    "",
    code
)

start = code.find("# SESSION STATE INITIALIZATION")
end = code.find("def navigate(target_page: str):")

if start == -1 or end == -1 or end <= start:
    raise SystemExit("ERROR: Initialization markers nahi mile. Original file unchanged hai.")

replacement = '''# SESSION STATE INITIALIZATION — EMPTY / NON-DEMO DEFAULTS

defaults = {
    "is_logged_in": False,
    "user_role": None,
    "page": "Welcome",
    "user_name": "User",
    "selected_region": "Chest",
    "chat_history": [
        ("ai", "Hello! I am your MediSense AI Assistant. Click a body region on the left or describe how you're feeling.")
    ],
    "assess_step": 1,
    "assess_data": {
        "age": 19,
        "gender": "Female",
        "feeling": "Mild Discomfort",
        "symptoms": [],
        "duration": "Today (Less than 24 hrs)",
        "severity": 3,
        "notes": ""
    },
    "assessments": [],
    "reports": [],
    "appointments": [],
    "selected_slot": "10:00 AM",
    "cart": {},
    "orders": [],
    "saved_hospitals": [],
    "selected_hospital_card": None,
    "doctor_followups": [],
    "admin_users": [],
    "pending_doctors": [],
    "hospitals_list": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value.copy() if isinstance(value, (list, dict)) else value


'''

code = code[:start] + replacement + code[end:]

path.write_text(code, encoding="utf-8")
print("SUCCESS: app.py updated. Backup: app_backup_before_demo_cleanup.py")
