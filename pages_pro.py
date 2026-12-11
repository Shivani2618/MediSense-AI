
# pages_pro.py — Doctor Portal & Admin Portal

import streamlit as st
from datetime import date
from mock_data import DEMO_HOSPITALS, DEMO_USERS


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def get_patient_name(record):
    """Use the patient attached to a record, or the logged-in demo profile."""
    return record.get(
        "patient",
        st.session_state.get("user_name", "Demo Patient")
    )


def get_patient_list():
    """Build patient options from demo users and the current session."""
    patients = [
        user.get("name")
        for user in DEMO_USERS
        if user.get("role", "").lower() == "patient"
    ]

    current_user = st.session_state.get("user_name", "Mahek Mankar")

    if current_user not in patients:
        patients.insert(0, current_user)

    return list(dict.fromkeys(patients))


def initialise_portal_data():
    """Ensure all portal session-state collections exist."""

    defaults = {
        "appointments": [],
        "reports": [],
        "doctor_followups": [],
        "admin_users": [],
        "pending_doctors": [],
        "hospitals_list": DEMO_HOSPITALS.copy()
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, list) else value

    # Load demo users if the admin list is empty.
    if not st.session_state.admin_users:
        st.session_state.admin_users = [
            {
                "ID": user.get("id", ""),
                "Name": user.get("name", ""),
                "Role": user.get("role", ""),
                "Email": user.get("email", ""),
                "Status": user.get("status", "Active")
            }
            for user in DEMO_USERS
        ]


# ==========================================================
# MAIN PAGE RENDERER
# ==========================================================

def render_pro_page(page, navigate):

    initialise_portal_data()

    # ======================================================
    # DOCTOR PORTAL
    # ======================================================

    # 1. DOCTOR DASHBOARD
    if page == "Doctor Dashboard":

        st.markdown("""
        <div class="hero">
            <div>
                <div class="eyebrow">CLINICIAN WORKSPACE • DR. ANANYA SHARMA</div>
                <h1>Doctor Care Dashboard 🩺</h1>
                <p>Review patient reports, manage appointments and provide follow-up care.</p>
            </div>
            <div class="hero-symbol">👨‍⚕️</div>
        </div>
        """, unsafe_allow_html=True)

        pending_reports = sum(
            1 for report in st.session_state.reports
            if report.get("status", "").lower() not in
            ["doctor reviewed", "reviewed"]
        )

        pending_appointments = sum(
            1 for appointment in st.session_state.appointments
            if appointment.get("status", "").lower() not in
            ["completed", "cancelled"]
        )

        m1, m2, m3, m4 = st.columns(4)

        metrics = [
            ("▦", "ACTIVE APPOINTMENTS", f"{pending_appointments:02d}", "Awaiting completion"),
            ("▤", "REPORTS TO REVIEW", f"{pending_reports:02d}", "Pending review"),
            ("♡", "FOLLOW-UPS SENT", f"{len(st.session_state.doctor_followups):02d}", "Care instructions"),
            ("★", "PATIENT RATING", "4.9", "Demo feedback")
        ]

        for col, (icon, label, value, subtitle) in zip(
            [m1, m2, m3, m4], metrics
        ):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-icon">{icon}</div>
                    <p>{label}</p>
                    <h2>{value}</h2>
                    <span>{subtitle}</span>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        q1, q2, q3 = st.columns(3)

        with q1:
            st.button(
                "▤ Review Patient Reports",
                type="primary",
                use_container_width=True,
                on_click=navigate,
                args=("Patient Reports",)
            )

        with q2:
            st.button(
                "▦ Manage Appointments",
                use_container_width=True,
                on_click=navigate,
                args=("Appointment Management",)
            )

        with q3:
            st.button(
                "✦ Send Patient Follow-Up",
                use_container_width=True,
                on_click=navigate,
                args=("Patient Follow-up",)
            )

        st.markdown(
            '<h3 class="section-heading">Upcoming Patient Queue</h3>',
            unsafe_allow_html=True
        )

        active_appointments = [
            appt for appt in st.session_state.appointments
            if appt.get("status", "").lower() not in ["completed", "cancelled"]
        ]

        if not active_appointments:
            st.info("No active appointments at the moment.")

        for appt in active_appointments:
            patient = get_patient_name(appt)

            st.markdown(f"""
            <div class="item-card">
                <div class="item-icon">👤</div>
                <div class="item-info">
                    <b>{patient} — {appt.get('date', 'Date not set')} at {appt.get('slot', 'Time not set')}</b>
                    <p>{appt.get('specialty', 'General Consultation')} • {appt.get('mode', 'In-Person Visit')}</p>
                </div>
                <span class="item-status">{appt.get('status', 'Pending')}</span>
            </div>
            """, unsafe_allow_html=True)

    # ------------------------------------------------------
    # 2. PATIENT REPORTS
    # ------------------------------------------------------

    elif page == "Patient Reports":

        st.markdown(
            '<h1 class="page-title">Patient Lab Reports</h1>',
            unsafe_allow_html=True
        )

        st.write("Review uploaded diagnostic reports and add clinician remarks.")

        patients = get_patient_list()

        selected_patient = st.selectbox(
            "Select Patient",
            patients,
            key="doctor_report_patient"
        )

        patient_reports = [
            (idx, report)
            for idx, report in enumerate(st.session_state.reports)
            if get_patient_name(report) == selected_patient
        ]

        if not patient_reports:
            st.info("No reports are available for this patient.")
        
        for idx, rpt in patient_reports:

            with st.container():

                st.markdown(f"""
                <div class="card-box">
                    <span class="badge-green">
                        {rpt.get('category', 'REPORT').upper()}
                        • {selected_patient.upper()}
                    </span>
                    <h4 style="margin-top:8px;">
                        {rpt.get('title', 'Untitled Report')}
                        ({rpt.get('id', 'N/A')})
                    </h4>
                    <p>{rpt.get('date', 'Date not available')} • {rpt.get('lab', 'Lab not available')}</p>
                    <p><b>Summary:</b> {rpt.get('summary', 'No summary available.')}</p>
                    <p><b>Current Status:</b> {rpt.get('status', 'Pending')}</p>
                </div>
                """, unsafe_allow_html=True)

                remark = st.text_area(
                    "Clinician Remark",
                    value=rpt.get("notes", ""),
                    key=f"doc_remark_{rpt.get('id', idx)}"
                )

                if st.button(
                    "Mark Reviewed ✓",
                    key=f"doc_review_{rpt.get('id', idx)}",
                    type="primary"
                ):
                    st.session_state.reports[idx]["status"] = "Doctor Reviewed"
                    st.session_state.reports[idx]["notes"] = remark.strip()

                    st.success("Report review saved successfully!")
                    st.rerun()

    # ------------------------------------------------------
    # 3. APPOINTMENT MANAGEMENT
    # ------------------------------------------------------

    elif page == "Appointment Management":

        st.markdown(
            '<h1 class="page-title">Appointment Management</h1>',
            unsafe_allow_html=True
        )

        st.write("Approve and complete patient appointment requests.")

        if not st.session_state.appointments:
            st.info("No appointments are currently available.")

        for idx, appt in enumerate(st.session_state.appointments):

            patient = get_patient_name(appt)
            status = appt.get("status", "Pending")

            st.markdown(f"""
            <div class="card-box">
                <span class="badge-green">{appt.get('id', 'APT-DEMO')}</span>
                <h4 style="margin-top:8px;">Patient: {patient}</h4>
                <p>
                    Doctor: {appt.get('doctor', 'Not assigned')}
                    ({appt.get('specialty', 'General')})
                </p>
                <p>
                    📅 {appt.get('date', 'Date not set')}
                    • <b>{appt.get('slot', 'Time not set')}</b>
                </p>
                <p><b>Status:</b> {status}</p>
            </div>
            """, unsafe_allow_html=True)

            b1, b2, b3 = st.columns([1.3, 1.3, 3.4])

            with b1:
                if status.lower() not in ["completed", "cancelled", "approved by doctor"]:
                    if st.button(
                        "Approve Slot ✓",
                        key=f"approve_{idx}",
                        type="primary",
                        use_container_width=True
                    ):
                        st.session_state.appointments[idx]["status"] = "Approved by Doctor"
                        st.rerun()

            with b2:
                if status.lower() != "completed":
                    if st.button(
                        "Mark Completed",
                        key=f"complete_{idx}",
                        use_container_width=True
                    ):
                        st.session_state.appointments[idx]["status"] = "Completed"
                        st.rerun()

    # ------------------------------------------------------
    # 4. PATIENT FOLLOW-UP
    # ------------------------------------------------------

    elif page == "Patient Follow-up":

        st.markdown(
            '<h1 class="page-title">Patient Follow-up Care</h1>',
            unsafe_allow_html=True
        )

        patients = get_patient_list()

        with st.form("doctor_followup_form"):

            patient = st.selectbox("Select Patient", patients)

            next_visit = st.date_input(
                "Recommended Follow-up Date",
                min_value=date.today()
            )

            advice = st.text_area(
                "Care Plan & Lifestyle Guidance",
                placeholder="Enter follow-up instructions..."
            )

            submitted = st.form_submit_button(
                "Send Follow-up Plan →",
                type="primary"
            )

            if submitted:

                if not advice.strip():
                    st.error("Please enter follow-up instructions.")

                else:
                    st.session_state.doctor_followups.insert(0, {
                        "patient": patient,
                        "date": next_visit.strftime("%d %b %Y"),
                        "advice": advice.strip()
                    })

                    st.success(f"Follow-up note saved for {patient}!")
                    st.rerun()

        st.markdown(
            '<h3 class="section-heading">Sent Follow-up Notes</h3>',
            unsafe_allow_html=True
        )

        if not st.session_state.doctor_followups:
            st.info("No follow-up notes have been sent yet.")

        for followup in st.session_state.doctor_followups:

            st.markdown(f"""
            <div class="item-card">
                <div class="item-icon">📋</div>
                <div class="item-info">
                    <b>{followup.get('patient', 'Patient')} • Follow-up by {followup.get('date', 'Not set')}</b>
                    <p>{followup.get('advice', '')}</p>
                </div>
                <span class="item-status">Sent</span>
            </div>
            """, unsafe_allow_html=True)

    # ======================================================
    # ADMIN PORTAL
    # ======================================================

    # 1. USER MANAGEMENT
    elif page == "User Management":

        st.markdown(
            '<h1 class="page-title">Admin — User Management</h1>',
            unsafe_allow_html=True
        )

        st.write("Manage registered patients, doctors and administrators.")

        role_filter = st.selectbox(
            "Filter by Role",
            ["All", "Patient", "Doctor", "Admin"]
        )

        users = [
            user for user in st.session_state.admin_users
            if role_filter == "All" or user.get("Role") == role_filter
        ]

        if users:
            st.dataframe(
                users,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No users found for this role.")

        with st.expander("Add New Demo User"):

            with st.form("add_demo_user_form"):

                c1, c2, c3 = st.columns(3)

                with c1:
                    name = st.text_input("Full Name")

                with c2:
                    role = st.selectbox(
                        "Role",
                        ["Patient", "Doctor", "Admin"]
                    )

                with c3:
                    email = st.text_input("Email Address")

                submitted = st.form_submit_button(
                    "Add User",
                    type="primary"
                )

                if submitted:

                    if not name.strip() or not email.strip():
                        st.error("Please enter both name and email.")

                    elif any(
                        user.get("Email", "").lower() == email.strip().lower()
                        for user in st.session_state.admin_users
                    ):
                        st.error("This email already exists.")

                    else:
                        new_id = f"USR-{len(st.session_state.admin_users) + 1:03d}"

                        st.session_state.admin_users.append({
                            "ID": new_id,
                            "Name": name.strip(),
                            "Role": role,
                            "Email": email.strip(),
                            "Status": "Active"
                        })

                        st.success(f"{name} added successfully!")
                        st.rerun()

    # ------------------------------------------------------
    # 2. DOCTOR VERIFICATION
    # ------------------------------------------------------

    elif page == "Doctor Verification":

        st.markdown(
            '<h1 class="page-title">Admin — Doctor Verification</h1>',
            unsafe_allow_html=True
        )

        st.write("Review doctor registration credentials before approval.")

        if not st.session_state.pending_doctors:
            st.info("There are no pending doctor verification requests.")

        for idx, doctor in enumerate(st.session_state.pending_doctors):

            st.markdown(f"""
            <div class="card-box">
                <span class="badge-amber">
                    LICENSE: {doctor.get('license', 'Not provided')}
                </span>
                <h4 style="margin-top:8px;">
                    {doctor.get('name', 'Unknown Doctor')}
                    — {doctor.get('specialty', 'Specialty not provided')}
                </h4>
                <p>
                    Hospital: {doctor.get('hospital', 'Not provided')}
                    • Experience: {doctor.get('exp', 'Not provided')}
                </p>
                <p><b>Status:</b> {doctor.get('status', 'Pending')}</p>
            </div>
            """, unsafe_allow_html=True)

            b1, b2, _ = st.columns([1.3, 1.3, 3.4])

            with b1:
                if st.button(
                    "Verify & Approve ✓",
                    key=f"verify_doctor_{idx}",
                    type="primary",
                    use_container_width=True
                ):
                    st.session_state.pending_doctors[idx]["status"] = "Verified"
                    st.rerun()

            with b2:
                if st.button(
                    "Request Docs",
                    key=f"request_docs_{idx}",
                    use_container_width=True
                ):
                    st.session_state.pending_doctors[idx]["status"] = "Docs Requested"
                    st.rerun()

    # ------------------------------------------------------
    # 3. HOSPITAL MANAGEMENT
    # ------------------------------------------------------

    elif page == "Hospital Management":

        st.markdown(
            '<h1 class="page-title">Admin — Hospital Management</h1>',
            unsafe_allow_html=True
        )

        with st.expander("Register New Partner Hospital"):

            with st.form("register_hospital_form"):

                c1, c2 = st.columns(2)

                with c1:
                    hospital_name = st.text_input(
                        "Hospital Name",
                        placeholder="e.g. GreenValley Care Center"
                    )

                    hospital_area = st.text_input(
                        "Location / Area",
                        placeholder="e.g. MP Nagar, Bhopal"
                    )

                with c2:
                    departments = st.text_input(
                        "Key Departments",
                        value="General Medicine, Diagnostics"
                    )

                    phone = st.text_input(
                        "Contact Number"
                    )

                submitted = st.form_submit_button(
                    "Onboard Hospital →",
                    type="primary"
                )

                if submitted:

                    if not hospital_name.strip() or not hospital_area.strip():
                        st.error("Hospital name and location are required.")

                    else:
                        st.session_state.hospitals_list.insert(0, {
                            "name": hospital_name.strip(),
                            "area": hospital_area.strip(),
                            "distance": "Not specified",
                            "emergency": "Contact hospital",
                            "departments": departments.strip(),
                            "phone": phone.strip()
                        })

                        st.success(f"{hospital_name} added successfully!")
                        st.rerun()

        st.markdown(
            '<h3 class="section-heading">Registered Partner Hospitals</h3>',
            unsafe_allow_html=True
        )

        for hospital in st.session_state.hospitals_list:

            st.markdown(f"""
            <div class="item-card">
                <div class="item-icon">🏥</div>
                <div class="item-info">
                    <b>{hospital.get('name', 'Hospital')}</b>
                    <p>
                        {hospital.get('area', '')}
                        • {hospital.get('departments', '')}
                        • {hospital.get('phone', '')}
                    </p>
                </div>
                <span class="item-status">Active Partner</span>
            </div>
            """, unsafe_allow_html=True)

    # ------------------------------------------------------
    # 4. SYSTEM MONITORING
    # ------------------------------------------------------

    elif page == "System Monitoring":

        st.markdown(
            '<h1 class="page-title">Admin — System Monitoring</h1>',
            unsafe_allow_html=True
        )

        st.info(
            "Demo prototype monitoring. ML inference, OCR processing "
            "and production database integrations are planned for a later phase."
        )

        c1, c2, c3, c4 = st.columns(4)

        system_metrics = [
            ("✦", "FRONTEND UI", "Active", "Streamlit application"),
            ("▤", "ML TRIAGE ENGINE", "Staged", "Future integration"),
            ("✚", "OCR LAB PARSER", "Staged", "Future integration"),
            ("◷", "DEMO USERS", str(len(st.session_state.admin_users)), "Registered demo users")
        ]

        for col, (icon, label, value, subtitle) in zip(
            [c1, c2, c3, c4], system_metrics
        ):

            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-icon">{icon}</div>
                    <p>{label}</p>
                    <h2>{value}</h2>
                    <span>{subtitle}</span>
                </div>
                """, unsafe_allow_html=True)

        st.markdown(
            '<h3 class="section-heading">Module Readiness Checklist</h3>',
            unsafe_allow_html=True
        )

        modules = [
            ("Public Pages & Authentication UI", "Demo UI"),
            ("Patient Portal", "Demo UI"),
            ("Doctor Portal & Report Review", "Demo UI"),
            ("Admin Management", "Demo UI"),
            ("ML Symptom Triage Engine", "Planned"),
            ("OCR Lab Report Parser", "Planned"),
            ("Production Database", "Planned")
        ]

        for module_name, module_status in modules:

            st.markdown(f"""
            <div class="item-card">
                <div class="item-icon">⚙</div>
                <div class="item-info">
                    <b>{module_name}</b>
                </div>
                <span class="item-status">{module_status}</span>
            </div>
            """, unsafe_allow_html=True)

    else:
        st.warning("This portal page was not found.")
