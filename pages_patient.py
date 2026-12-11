# pages_patient.py — Complete Patient Portal (11 Interactive Pages)
import streamlit as st
from folium.plugins import MarkerCluster
from html import escape


def render_facility_map(places, center_lat=None, center_lon=None):
    valid_places = [
        p for p in places
        if p.get("lat") is not None and p.get("lon") is not None
    ]

    if not valid_places:
        st.info("No map locations available.")
        return

    if center_lat is None or center_lon is None:
        center_lat = sum(p["lat"] for p in valid_places) / len(valid_places)
        center_lon = sum(p["lon"] for p in valid_places) / len(valid_places)

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=13,
        tiles="OpenStreetMap",
        control_scale=True
    )

    marker_cluster = MarkerCluster().add_to(m)

    for place in valid_places:
        name = escape(str(place.get("name", "Healthcare Facility")))
        category = escape(str(place.get("category", "Facility")).title())
        address = escape(str(place.get("address", "Address not available")))
        phone = escape(str(place.get("phone") or "Not listed"))
        distance = place.get("distance_km", 0)

        popup_html = f"""
        <div style="width:230px;font-family:Arial;">
            <h4 style="margin-bottom:6px;color:#176B87;">{name}</h4>
            <b>Type:</b> {category}<br>
            <b>Distance:</b> {distance:.1f} km<br>
            <b>Address:</b> {address}<br>
            <b>Phone:</b> {phone}
        </div>
        """

        icon_color = "red" if category.lower() == "hospital" else "blue"

        folium.Marker(
            location=[place["lat"], place["lon"]],
            tooltip=name,
            popup=folium.Popup(popup_html, max_width=280),
            icon=folium.Icon(
                color=icon_color,
                icon="plus",
                prefix="fa"
            )
        ).add_to(marker_cluster)

    bounds = [
        [p["lat"], p["lon"]]
        for p in valid_places
    ]

    m.fit_bounds(bounds, padding=(35, 35))

    st_folium(
        m,
        height=520,
        use_container_width=True,
        returned_objects=[]
    )
import folium
from streamlit_folium import st_folium
import pandas as pd
from services.api_client import fetch_nearby_facilities
from datetime import date
from mock_data import (
    BODY_REGIONS,
    DEMO_REPORTS,
    DEMO_DOCTORS,
    DEMO_HOSPITALS,
    DEMO_PHARMACIES,
    DEMO_TIMELINE,
)


def _body_map_svg(view: str, selected: str) -> str:
    """Clean minimal SVG human body diagram highlighting the selected region."""
    def fill(region_name):
        return "#294B38" if selected == region_name else "#CFE0CC"

    def stroke(region_name):
        return "#1E3829" if selected == region_name else "#7B9879"

    if view == "Front View":
        return f"""
        <svg viewBox="0 0 220 360" width="100%" height="310" xmlns="http://www.w3.org/2000/svg">
          <!-- Head & Neck -->
          <circle cx="110" cy="40" r="24" fill="{fill('Head & Neck')}" stroke="{stroke('Head & Neck')}" stroke-width="2"/>
          <rect x="100" y="64" width="20" height="16" rx="5" fill="{fill('Head & Neck')}" stroke="{stroke('Head & Neck')}" stroke-width="1.5"/>
          <!-- Chest & Lungs -->
          <rect x="74" y="82" width="72" height="58" rx="14" fill="{fill('Chest & Lungs')}" stroke="{stroke('Chest & Lungs')}" stroke-width="2"/>
          <!-- Abdomen & Stomach -->
          <rect x="78" y="143" width="64" height="56" rx="12" fill="{fill('Abdomen & Stomach')}" stroke="{stroke('Abdomen & Stomach')}" stroke-width="2"/>
          <!-- Upper Limbs (Arms & Hands) -->
          <rect x="44" y="84" width="24" height="105" rx="12" fill="{fill('Upper Limbs (Arms & Hands)')}" stroke="{stroke('Upper Limbs (Arms & Hands)')}" stroke-width="2"/>
          <rect x="152" y="84" width="24" height="105" rx="12" fill="{fill('Upper Limbs (Arms & Hands)')}" stroke="{stroke('Upper Limbs (Arms & Hands)')}" stroke-width="2"/>
          <!-- Lower Limbs (Legs & Knees) -->
          <rect x="80" y="204" width="26" height="132" rx="12" fill="{fill('Lower Limbs (Legs & Knees)')}" stroke="{stroke('Lower Limbs (Legs & Knees)')}" stroke-width="2"/>
          <rect x="114" y="204" width="26" height="132" rx="12" fill="{fill('Lower Limbs (Legs & Knees)')}" stroke="{stroke('Lower Limbs (Legs & Knees)')}" stroke-width="2"/>
          <text x="110" y="354" text-anchor="middle" font-size="11" fill="#527257" font-family="Segoe UI, sans-serif">FRONT ANATOMY (DEMO)</text>
        </svg>
        """
    else:
        return f"""
        <svg viewBox="0 0 220 360" width="100%" height="310" xmlns="http://www.w3.org/2000/svg">
          <!-- Head & Neck -->
          <circle cx="110" cy="40" r="24" fill="{fill('Head & Neck')}" stroke="{stroke('Head & Neck')}" stroke-width="2"/>
          <rect x="100" y="64" width="20" height="16" rx="5" fill="{fill('Head & Neck')}" stroke="{stroke('Head & Neck')}" stroke-width="1.5"/>
          <!-- Upper & Lower Back -->
          <rect x="74" y="82" width="72" height="117" rx="14" fill="{fill('Upper & Lower Back')}" stroke="{stroke('Upper & Lower Back')}" stroke-width="2"/>
          <line x1="110" y1="88" x2="110" y2="192" stroke="#FFFFFF" stroke-width="2.5" stroke-dasharray="4 3"/>
          <!-- Upper Limbs (Arms & Hands) -->
          <rect x="44" y="84" width="24" height="105" rx="12" fill="{fill('Upper Limbs (Arms & Hands)')}" stroke="{stroke('Upper Limbs (Arms & Hands)')}" stroke-width="2"/>
          <rect x="152" y="84" width="24" height="105" rx="12" fill="{fill('Upper Limbs (Arms & Hands)')}" stroke="{stroke('Upper Limbs (Arms & Hands)')}" stroke-width="2"/>
          <!-- Lower Limbs (Legs & Knees) -->
          <rect x="80" y="204" width="26" height="132" rx="12" fill="{fill('Lower Limbs (Legs & Knees)')}" stroke="{stroke('Lower Limbs (Legs & Knees)')}" stroke-width="2"/>
          <rect x="114" y="204" width="26" height="132" rx="12" fill="{fill('Lower Limbs (Legs & Knees)')}" stroke="{stroke('Lower Limbs (Legs & Knees)')}" stroke-width="2"/>
          <text x="110" y="354" text-anchor="middle" font-size="11" fill="#527257" font-family="Segoe UI, sans-serif">BACK ANATOMY (DEMO)</text>
        </svg>
        """


def _simulated_ai_reply(prompt: str, region: str) -> str:
    p = prompt.lower()
    if "vitamin" in p or "report" in p or "blood" in p:
        return (
            "**Demo Report Insight:** Your recent Vitamin Profile (`RPT-103`) shows **Vitamin D at 21 ng/mL** (mildly below optimal), "
            "while your Complete Blood Count (`RPT-104`) is completely normal. Consider discussing a routine Vitamin D3 supplement with a General Physician."
        )
    if "headache" in p or "migraine" in p or "dizzy" in p:
        return (
            "**Demo Symptom Guidance (Head & Neck):** Rest in a dimly lit room, stay hydrated, and track screen exposure. "
            "If accompanied by fever, blurred vision, or severe neck stiffness, book an urgent consultation with a **Neurologist**."
        )
    if "appointment" in p or "doctor" in p:
        return (
            "**Demo Care Navigation:** Based on your selected region (**" + region + "**), we recommend consulting a **"
            + BODY_REGIONS[region]["specialist"] + "**. You can book a slot directly from the **Appointment Booking** tab."
        )
    return (
        f"**Demo AI Screening ({region}):** Thank you for sharing: *\"{prompt}\"*. "
        f"{BODY_REGIONS[region]['demo_guidance']} *(Note: Simulated UI response — ML triage will connect in Phase 2.)*"
    )


def render_patient_page(page, navigate):
    user_name = st.session_state.get("user_name", "Mahek")
    if "reports" not in st.session_state:
        st.session_state.reports = []

    # =====================================
    # 1. PATIENT DASHBOARD
    # =====================================
    if page == "Dashboard":
        st.markdown(f"""
        <div class="hero">
            <div>
                <div class="eyebrow">YOUR PERSONAL HEALTH SPACE</div>
                <h1>Good Morning, {user_name}! 👋</h1>
                <p>Welcome back. Here is your unified wellness overview, recent lab reports, and care schedule.</p>
            </div>
            <div class="hero-symbol">🌿</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<h3 class="section-heading">Health Overview</h3>', unsafe_allow_html=True)
        total_reports = len(st.session_state.reports)
        total_appts = len(st.session_state.appointments)
        total_assess = len(st.session_state.assessments)

        metrics = [
            ("▤", "TOTAL REPORTS", f"{total_reports:02d}", "Stored in health vault"),
            ("♡", "ASSESSMENTS", f"{total_assess:02d}", "Guided checks completed"),
            ("▦", "APPOINTMENTS", f"{total_appts:02d}", "Scheduled consultations"),
            ("✚", "WELLNESS SCORE", "86%", "Demo baseline index")
        ]
        cols = st.columns(4)
        for col, item in zip(cols, metrics):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-icon">{item[0]}</div>
                    <p>{item[1]}</p>
                    <h2>{item[2]}</h2>
                    <span>{item[3]}</span>
                </div>
                """, unsafe_allow_html=True)

        # AI Health Assistant Banner
        st.markdown("""
        <div class="ai-banner">
            <div class="ai-symbol">✦</div>
            <div>
                <div class="eyebrow">MEDISENSE INTELLIGENCE</div>
                <h3>Interactive AI Health Assistant & Body Map</h3>
                <p>Click body regions, describe symptoms, or ask questions about your recent lab reports (Demo Simulation).</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Quick Action Buttons
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            st.button("✦ Open AI Assistant", type="primary", use_container_width=True, on_click=navigate, args=("AI Health Assistant",))
        with q2:
            st.button("♡ Start Assessment", type="secondary", use_container_width=True, on_click=navigate, args=("Health Assessment",))
        with q3:
            st.button("⬆ Upload Lab Report", type="secondary", use_container_width=True, on_click=navigate, args=("Lab Report Upload",))
        with q4:
            st.button("▦ Book Appointment", type="secondary", use_container_width=True, on_click=navigate, args=("Appointment Booking",))

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown('<h3 class="section-heading">Recent Reports</h3>', unsafe_allow_html=True)
            for rpt in st.session_state.reports[:3]:
                st.markdown(f"""
                <div class="item-card">
                    <div class="item-icon">🧪</div>
                    <div class="item-info">
                        <b>{rpt['title']}</b>
                        <p>{rpt['date']} • {rpt['lab']}</p>
                    </div>
                    <span class="item-status">{rpt['status']}</span>
                </div>
                """, unsafe_allow_html=True)
            st.button("View All Reports →", key="dash_all_rpt", on_click=navigate, args=("My Health Reports",))

        with right:
            st.markdown('<h3 class="section-heading">Upcoming Appointments</h3>', unsafe_allow_html=True)
            for appt in st.session_state.appointments[:3]:
                st.markdown(f"""
                <div class="item-card">
                    <div class="item-icon">🩺</div>
                    <div class="item-info">
                        <b>{appt['doctor']} ({appt['specialty']})</b>
                        <p>{appt['date']} at {appt['slot']}</p>
                    </div>
                    <span class="item-status">{appt['status']}</span>
                </div>
                """, unsafe_allow_html=True)
            st.button("Manage Appointments →", key="dash_all_appt", on_click=navigate, args=("Appointment Booking",))

        st.markdown('<h3 class="section-heading">Recent Health Activity</h3>', unsafe_allow_html=True)
        for dt, title, desc, icon in DEMO_TIMELINE[:3]:
            st.markdown(f"""
            <div class="item-card">
                <div class="item-icon">{icon}</div>
                <div class="item-info">
                    <b>{title} — {dt}</b>
                    <p>{desc}</p>
                </div>
                <span class="item-status">Logged</span>
            </div>
            """, unsafe_allow_html=True)

    # =====================================
    # 2. AI HEALTH ASSISTANT + REALISTIC BODY MAP
    # =====================================
    elif page == "AI Health Assistant":
        st.markdown('<h1 class="page-title">AI Health Assistant & Anatomy Explorer</h1>', unsafe_allow_html=True)
        st.write("Select a body region below to explore its anatomy, common symptoms, and chat with the AI assistant.")

        left_col, right_col = st.columns([1.05, 1.3], gap="large")

        with left_col:
            view_mode = st.radio("Body Orientation", ["Front View", "Back View"], horizontal=True)
            reg = st.session_state.selected_region

            svg_body = _body_map_svg(view_mode, reg)
            st.markdown(svg_body, unsafe_allow_html=True)

            st.markdown("**Select Body Region:**")
            regions = list(BODY_REGIONS.keys())
            b_cols = st.columns(2)
            for idx, r_name in enumerate(regions):
                with b_cols[idx % 2]:
                    if st.button(
                        r_name,
                        key=f"reg_btn_{r_name}",
                        type="primary" if st.session_state.selected_region == r_name else "secondary",
                        use_container_width=True
                    ):
                        st.session_state.selected_region = r_name
                        st.session_state.chat_history.append(("user", f"I want to inspect the {r_name} region."))
                        st.session_state.chat_history.append(("ai", BODY_REGIONS[r_name]["reply"]))
                        st.rerun()

        with right_col:
            # Detailed Body Part Information Card
            active_info = BODY_REGIONS[st.session_state.selected_region]
            st.markdown(f"""
            <div class="card-box" style="border-left: 5px solid #294B38;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="badge-green">ANATOMY & REGION GUIDE</span>
                    <span style="font-size:12px; font-weight:700;">🩺 {active_info['specialist']}</span>
                </div>
                <h3 style="margin: 10px 0 4px 0;">{st.session_state.selected_region}</h3>
                <p style="font-size:13px; margin-bottom:8px;"><b>Key Organs & Structures:</b> {active_info['organs']}</p>
                <p style="font-size:13.5px; line-height:1.5; margin-bottom:10px;">{active_info['overview']}</p>
                <p style="font-size:13px; margin-bottom:6px;"><b>Common Symptoms in This Region:</b> {', '.join(active_info['symptoms'])}</p>
                <p style="font-size:13px; background:#EAF2E7; padding:8px 12px; border-radius:8px; margin-top:8px;">
                    💡 <b>Care Tip:</b> {active_info['tips']}
                </p>
            </div>
            """, unsafe_allow_html=True)

            # Interactive Symptom Chat Box
            st.markdown('<div class="card-box"><b>AI Symptom & Wellness Chat</b></div>', unsafe_allow_html=True)
            for sender, msg in st.session_state.chat_history[-6:]:
                if sender == "ai":
                    st.markdown(f'<div class="chat-ai"><b>MediSense AI:</b> {msg}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="chat-user">{msg}</div>', unsafe_allow_html=True)

            user_msg = st.chat_input("Type how you feel or ask about this body part...")
            if user_msg:
                st.session_state.chat_history.append(("user", user_msg))
                low = user_msg.lower()
                if any(w in low for w in ["head", "migraine", "throat", "dizzy"]):
                    reply = BODY_REGIONS["Head & Neck"]["reply"]
                elif any(w in low for w in ["chest", "cough", "breath", "heart"]):
                    reply = BODY_REGIONS["Chest"]["reply"]
                elif any(w in low for w in ["stomach", "abdomen", "acidity", "gas", "nausea"]):
                    reply = BODY_REGIONS["Abdomen"]["reply"]
                elif any(w in low for w in ["back", "spine", "neck"]):
                    reply = BODY_REGIONS["Back & Spine"]["reply"]
                else:
                    reply = (
                        f"Thank you for sharing. Based on your selected region (**{st.session_state.selected_region}**), "
                        f"I recommend consulting a **{active_info['specialist']}** if symptoms persist, or running the "
                        "**Guided Health Assessment** for a structured summary."
                    )
                st.session_state.chat_history.append(("ai", reply))
                st.rerun()

            with st.expander("Interactive Follow-up & Demo Screening Summary", expanded=False):
                f_dur = st.selectbox("Select Duration", ["Less than 24 hours", "1 – 3 days", "4 – 7 days", "More than a week"])
                f_sev = st.slider("Discomfort Intensity (1 = Mild, 10 = Severe)", 1, 10, 4)
                if st.button("Generate Demo Guidance Summary", type="primary"):
                    st.info(
                        f"**Demo Summary ({st.session_state.selected_region}):** Duration `{f_dur}`, Intensity `{f_sev}/10`. "
                        f"Suggested Specialist: **{active_info['specialist']}**."
                    )
    # =====================================
    # 3. GUIDED HEALTH ASSESSMENT (ALL STEPS CLICKABLE)
    # =====================================
    elif page == "Health Assessment":
        st.markdown('<h1 class="page-title">Guided Health Assessment</h1>', unsafe_allow_html=True)
        step = st.session_state.assess_step
        data = st.session_state.assess_data

        # Clickable Progress Stepper Buttons
        step_names = [
            (1, "1. Basic Info"),
            (2, "2. Symptoms"),
            (3, "3. Duration & Severity"),
            (4, "4. Review & Submit")
        ]
        p_cols = st.columns(4)
        for col, (idx, s_label) in zip(p_cols, step_names):
            with col:
                btn_label = f"✓ {s_label}" if idx < step else s_label
                if st.button(
                    btn_label,
                    key=f"step_nav_{idx}",
                    type="primary" if idx == step else "secondary",
                    use_container_width=True
                ):
                    st.session_state.assess_step = idx
                    st.rerun()

        st.progress(step / 4)

        if step == 1:
            st.markdown('<div class="card-box"><h4>Step 1: Basic Information</h4><p>Confirm your baseline details for this wellness check.</p></div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                data["age"] = st.number_input("Age (Years)", min_value=1, max_value=120, value=int(data.get("age", 20)))
            with c2:
                gender_opts = ["Female", "Male", "Other / Prefer not to say"]
                data["gender"] = st.selectbox("Biological Sex", gender_opts, index=gender_opts.index(data.get("gender", "Female")))
            with c3:
                feel_opts = ["Feeling Good", "Mild Discomfort", "Fatigued / Unwell", "Need Clinical Guidance"]
                data["feeling"] = st.selectbox("Overall Wellbeing Today", feel_opts, index=feel_opts.index(data.get("feeling", "Mild Discomfort")))

            if st.button("Next: 2. Symptoms →", type="primary"):
                st.session_state.assess_step = 2
                st.rerun()

        elif step == 2:
            st.markdown('<div class="card-box"><h4>Step 2: Symptom Selection</h4><p>Choose one or more symptoms you are currently experiencing.</p></div>', unsafe_allow_html=True)
            symptom_options = ["Headache", "Fatigue", "Sore Throat", "Mild Fever", "Cough", "Acidity / Bloating", "Back or Neck Pain", "Joint Stiffness", "Dizziness"]
            data["symptoms"] = st.multiselect("Select Symptoms *", symptom_options, default=data.get("symptoms", ["Headache", "Fatigue"]))
            data["notes"] = st.text_area("Additional Symptom Description", value=data.get("notes", ""), placeholder="Describe any triggers, sleep changes, or medications taken...")

            b1, b2, _ = st.columns([1.1, 1.5, 3.4])
            with b1:
                if st.button("← Previous"):
                    st.session_state.assess_step = 1
                    st.rerun()
            with b2:
                if st.button("Next: 3. Duration & Severity →", type="primary"):
                    if not data["symptoms"]:
                        st.error("Please select at least one symptom to continue.")
                    else:
                        st.session_state.assess_step = 3
                        st.rerun()

        elif step == 3:
            st.markdown('<div class="card-box"><h4>Step 3: Duration & Severity</h4><p>Help frame how long symptoms have lasted and their intensity.</p></div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                dur_opts = ["Today (Less than 24 hrs)", "1 – 3 Days", "4 – 7 Days", "More than 1 Week"]
                data["duration"] = st.selectbox("Symptom Duration", dur_opts, index=dur_opts.index(data.get("duration", "1 – 3 Days")))
            with c2:
                data["severity"] = st.select_slider("Symptom Severity (1 = Very Mild, 10 = Severe)", options=list(range(1, 11)), value=int(data.get("severity", 4)))

            b1, b2, _ = st.columns([1.1, 1.5, 3.4])
            with b1:
                if st.button("← Previous"):
                    st.session_state.assess_step = 2
                    st.rerun()
            with b2:
                if st.button("Next: 4. Review & Submit →", type="primary"):
                    st.session_state.assess_step = 4
                    st.rerun()

        elif step == 4:
            st.markdown(f"""
            <div class="card-box">
                <span class="badge-green">STEP 4: REVIEW YOUR ASSESSMENT</span>
                <h4 style="margin-top:10px;">Summary of Entered Details</h4>
                <p><b>Age & Sex:</b> {data['age']} yrs • {data['gender']}</p>
                <p><b>Overall Status:</b> {data['feeling']}</p>
                <p><b>Selected Symptoms:</b> {', '.join(data['symptoms']) if data['symptoms'] else 'None selected'}</p>
                <p><b>Duration & Severity:</b> {data['duration']} • Severity {data['severity']}/10</p>
                <p><b>Notes:</b> {data['notes'] if data['notes'] else 'None provided'}</p>
            </div>
            """, unsafe_allow_html=True)

            b1, b2, _ = st.columns([1.1, 1.5, 3.4])
            with b1:
                if st.button("← Previous"):
                    st.session_state.assess_step = 3
                    st.rerun()
            with b2:
                if st.button("Submit Assessment ✓", type="primary"):
                    if not data["symptoms"]:
                        st.error("Please go back to Step 2 and select at least one symptom.")
                    else:
                        st.session_state.assessments.insert(0, {
                            "date": date.today().strftime("%d %b %Y"),
                            "symptoms": ", ".join(data["symptoms"]),
                            "severity": f"{data['severity']}/10",
                            "duration": data["duration"]
                        })
                        st.session_state.assess_submitted = True
                        st.rerun()

            if st.session_state.get("assess_submitted"):
                st.success("Assessment saved to your demo Health History! (Note: No clinical diagnosis is performed in this frontend prototype.)")
                if st.button("Start New Assessment"):
                    st.session_state.assess_step = 1
                    st.session_state.assess_submitted = False
                    st.session_state.assess_data = {
                        "age": 19,
                        "gender": "Female",
                        "feeling": "Feeling Good",
                        "symptoms": [],
                        "duration": "Today (Less than 24 hrs)",
                        "severity": 1,
                        "notes": ""
                    }
                    st.rerun()

    
    # =====================================
    # 4. LAB REPORT UPLOAD
    # =====================================
    elif page == "Lab Report Upload":

        st.markdown(
            '<h1 class="page-title">Lab Report Upload</h1>',
            unsafe_allow_html=True
        )

        st.write(
            "Upload your actual lab report. It will be saved in your "
            "MediSense demo health vault for patient and doctor access."
        )

        c_left, c_right = st.columns([1.2, 1], gap="large")

        with c_left:

            uploaded = st.file_uploader(
                "Choose PDF or Image Lab Report",
                type=["pdf", "png", "jpg", "jpeg"],
                key="lab_report_uploader"
            )

            rpt_title = st.text_input(
                "Report Title",
                value=(
                    uploaded.name.rsplit(".", 1)[0].replace("_", " ").title()
                    if uploaded else ""
                ),
                placeholder="e.g. Thyroid Function Profile"
            )

            rpt_cat = st.selectbox(
                "Category",
                ["Blood Test", "Nutrition", "Cardiac", "Radiology", "General"]
            )

            rpt_lab = st.text_input(
                "Diagnostic Lab Name",
                value="MediSense Diagnostics Lab"
            )

            if uploaded is not None:
                file_bytes = uploaded.getvalue()

                st.success(
                    f"File selected: {uploaded.name} "
                    f"({round(len(file_bytes) / 1024, 1)} KB)"
                )

                if st.button("Add Report to Vault →", type="primary"):
                    if not rpt_title.strip():
                        st.error("Please enter a report title.")
                    else:
                        existing_ids = [
                            int(r["id"].split("-")[1])
                            for r in st.session_state.reports
                            if str(r.get("id", "")).startswith("RPT-")
                            and r["id"].split("-")[1].isdigit()
                        ]
                        new_number = max(existing_ids, default=100) + 1
                        new_id = f"RPT-{new_number}"
                        new_report = {
                            "id": new_id,
                            "title": rpt_title.strip(),
                            "category": rpt_cat,
                            "date": date.today().strftime("%d %b %Y"),
                            "lab": rpt_lab.strip() or "Uploaded Lab",
                            "status": "Uploaded — Pending Review",
                            "summary": (
                                f"Original file: {uploaded.name}. "
                                "Report uploaded successfully. "
                                "Clinical extraction is not yet connected."
                            ),
                            "notes": "Awaiting doctor review.",
                            "file_name": uploaded.name,
                            "file_type": uploaded.type,
                            "file_data": file_bytes,
                            "patient": user_name,
                        }
                        st.session_state.reports.insert(0, new_report)
                        st.success(f"{rpt_title} uploaded successfully!")
                        st.rerun()

        with c_right:
            st.markdown(
                '<div class="card-box"><h4>Document Preview</h4>'
                '<p>Your selected document will appear here.</p></div>',
                unsafe_allow_html=True
            )

            if uploaded is not None:

                if uploaded.type.startswith("image/"):
                    st.image(
                        uploaded.getvalue(),
                        caption=uploaded.name,
                        use_container_width=True
                    )

                elif uploaded.type == "application/pdf":
                    st.info(
                        f"📄 {uploaded.name} — "
                        f"{round(uploaded.size / 1024, 1)} KB"
                    )

                    st.download_button(
                        "Open / Download PDF",
                        data=uploaded.getvalue(),
                        file_name=uploaded.name,
                        mime="application/pdf",
                        key="preview_uploaded_pdf"
                    )

            else:
                st.markdown("""
                <div class="map-box">
                    <div style="font-size:34px;">⬆</div>
                    <b>No File Selected Yet</b>
                    <p>Upload a PDF, PNG or JPG report to preview it.</p>
                </div>
                """, unsafe_allow_html=True)

        st.markdown(
            '<h3 class="section-heading">Recently Uploaded Reports</h3>',
            unsafe_allow_html=True
        )

        for rpt in st.session_state.reports[:5]:

            st.markdown(f"""
            <div class="item-card">
                <div class="item-icon">🧪</div>
                <div class="item-info">
                    <b>{rpt.get('title', 'Report')} ({rpt.get('id', '')})</b>
                    <p>{rpt.get('category', '')} • {rpt.get('date', '')} • {rpt.get('lab', '')}</p>
                </div>
                <span class="item-status">{rpt.get('status', '')}</span>
            </div>
            """, unsafe_allow_html=True)


    # =====================================
    # 5. MY HEALTH REPORTS
    # =====================================
    elif page == "My Health Reports":
        st.markdown('<h1 class="page-title">My Health Reports</h1>', unsafe_allow_html=True)

        f1, f2 = st.columns([2, 1])
        with f1:
            q_rpt = st.text_input("Search reports by title or lab...", placeholder="Type 'Blood', 'Vitamin', or 'Lipid'...")
        with f2:
            cat_filter = st.selectbox("Filter by Category", ["All", "Blood Test", "Nutrition", "Cardiac", "Radiology", "General"])

        filtered = [
            r for r in st.session_state.reports
            if (cat_filter == "All" or r["category"] == cat_filter)
            and (q_rpt.lower() in r["title"].lower() or q_rpt.lower() in r["lab"].lower())
        ]

        if not filtered:
            st.warning("No matching reports found. Try clearing your search or category filter.")

        for rpt in filtered:
            st.markdown(f"""
            <div class="card-box">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span class="badge-green">{rpt['category'].upper()}</span>
                        <h4 style="margin-top:8px;">{rpt['title']} ({rpt['id']})</h4>
                        <p>{rpt['lab']} • {rpt['date']}</p>
                    </div>
                    <span class="item-status">{rpt['status']}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            b1, b2, _ = st.columns([1.1, 1.2, 3.7])
            with b1:
                if st.button("View Details", key=f"view_{rpt['id']}", use_container_width=True):
                    st.session_state.active_report_id = rpt["id"]
            with b2:
                st.download_button(
                    "Download Summary",
                    data=f"MediSense AI Demo Report\nTitle: {rpt['title']}\nDate: {rpt['date']}\nLab: {rpt['lab']}\nSummary: {rpt['summary']}\nNotes: {rpt['notes']}",
                    file_name=f"{rpt['id']}_{rpt['title'].replace(' ', '_')}.txt",
                    mime="text/plain",
                    key=f"dl_{rpt['id']}",
                    use_container_width=True
                )

            if st.session_state.get("active_report_id") == rpt["id"]:
                st.info(f"**{rpt['title']} — Demo Summary:** {rpt['summary']}  \n*{rpt['notes']}*")

# =====================================
    # 6. HEALTH HISTORY
    # =====================================
    elif page == "Health History":
        st.markdown('<h1 class="page-title">Health History</h1>', unsafe_allow_html=True)
        st.write("Your chronological wellness timeline across assessments, lab reports, and consultations.")

        tab1, tab2, tab3 = st.tabs(["Full Timeline", "Previous Assessments", "Consultations & Reports"])

        with tab1:
            for dt, title, desc, icon in DEMO_TIMELINE:
                st.markdown(f"""
                <div class="item-card">
                    <div class="item-icon">{icon}</div>
                    <div class="item-info">
                        <b>{dt} — {title}</b>
                        <p>{desc}</p>
                    </div>
                    <span class="item-status">Demo Record</span>
                </div>
                """, unsafe_allow_html=True)

        with tab2:
            for item in st.session_state.assessments:
                st.markdown(f"""
                <div class="card-box">
                    <span class="badge-green">ASSESSMENT • {item['date']}</span>
                    <h4 style="margin-top:8px;">Symptoms: {item['symptoms']}</h4>
                    <p>Duration: {item['duration']} • Severity: {item['severity']}</p>
                </div>
                """, unsafe_allow_html=True)

        with tab3:
            for rpt in st.session_state.reports:
                st.markdown(f"""
                <div class="item-card">
                    <div class="item-icon">🧪</div>
                    <div class="item-info">
                        <b>{rpt['title']} ({rpt['date']})</b>
                        <p>{rpt['summary']}</p>
                    </div>
                    <span class="item-status">{rpt['status']}</span>
                </div>
                """, unsafe_allow_html=True)

    # =====================================
    # 7. FIND HOSPITALS
    # =====================================
    
    elif page in {"Find Hospitals", "Nearby Hospitals"}:
        st.markdown('<h1 class="page-title">Find Hospitals</h1>', unsafe_allow_html=True)

        c1, c2 = st.columns([2, 1])
        with c1:
            h_query = st.text_input(
                "Search hospitals by name or locality...",
                placeholder="Search hospital or area..."
            )
        with c2:
            radius = st.selectbox("Search Radius", [5, 10, 15, 20, 30], index=1)

        city = st.session_state.get("user_city", "Bhopal")
        if st.button("Refresh Nearby Hospitals", key="refresh_hospitals"):
            st.session_state.pop("hospital_osm_data", None)

        try:
            if "hospital_osm_data" not in st.session_state:
                st.session_state.hospital_osm_data = fetch_nearby_facilities(
                    city=city, kind="hospitals_and_clinics", radius_km=float(radius)
                )

            result = st.session_state.hospital_osm_data
            places = result.get("places", [])

            matched = [
                p for p in places
                if p.get("category") in {"hospital", "clinic"}
                and (
                    h_query.lower() in p.get("name", "").lower()
                    or h_query.lower() in p.get("address", "").lower()
                )
            ]

            st.caption(
                f"{result.get('data_freshness_label', 'OSM DATA')} • "
                f"{result.get('verification_label', 'UNVERIFIED DATA')}"
            )

            map_points = [
                {"lat": p["lat"], "lon": p["lon"]}
                for p in matched
                if p.get("lat") is not None and p.get("lon") is not None
            ]

            if map_points:
                st.map(pd.DataFrame(map_points), use_container_width=True)
            else:
                st.info("No hospital map locations found for this search.")

            st.caption("OpenStreetMap community listings are unverified. Confirm details before visiting.")

            if not matched:
                st.warning("No hospitals or clinics found. Try another search.")
            else:
                st.success(f"{len(matched)} nearby facilities found.")

            for hosp in matched:
                st.markdown(f"""
                <div class="card-box">
                    <h4>{hosp.get('name', 'Healthcare Facility')}</h4>
                    <p>{hosp.get('category', '').title()} •
                    {hosp.get('distance_km', 0):.1f} km away</p>
                    <p>{hosp.get('address', 'Address not available')}</p>
                    <p>Phone: {hosp.get('phone') or 'Not listed'}</p>
                    <p>Hours: {hosp.get('opening_hours') or 'Not listed'}</p>
                </div>
                """, unsafe_allow_html=True)

        except Exception as exc:
            st.error(f"Could not load nearby hospitals: {exc}")

   
    # =====================================
    # 8. FIND SPECIALISTS
    # =====================================
    elif page == "Find Specialists":
        st.markdown('<h1 class="page-title">Find Specialists</h1>', unsafe_allow_html=True)

        c1, c2 = st.columns([2, 1])
        with c1:
            doc_search = st.text_input("Search doctor by name or hospital...", placeholder="e.g. Dr. Ananya, Emerald Grove...")
        with c2:
            spec_filter = st.selectbox("Filter Specialization", ["All", "General Physician", "Cardiologist", "Dermatologist", "Orthopedist"])

        filtered_docs = [
            d for d in DEMO_DOCTORS
            if (spec_filter == "All" or d["specialty"] == spec_filter)
            and (doc_search.lower() in d["name"].lower() or doc_search.lower() in d["hospital"].lower())
        ]

        if not filtered_docs:
            st.warning("No specialists match your current filter.")

        for doc in filtered_docs:
            st.markdown(f"""
            <div class="card-box">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span class="badge-green">{doc['specialty'].upper()} • {doc['rating']}</span>
                        <h4 style="margin-top:8px;">{doc['name']} ({doc['experience']} exp.)</h4>
                        <p>🏥 {doc['hospital']} • Fee: <b>{doc['fee']}</b></p>
                        <p>🕒 {doc['availability']}</p>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            b1, b2, _ = st.columns([1.2, 1.4, 3.4])
            with b1:
                if st.button("View Profile", key=f"vp_{doc['id']}", use_container_width=True):
                    st.session_state.selected_doc_profile = doc["id"]
            with b2:
                if st.button("Book Appointment →", key=f"bk_{doc['id']}", type="primary", use_container_width=True):
                    st.session_state.preselected_doctor = doc["name"]
                    navigate("Appointment Booking")
                    st.rerun()

            if st.session_state.get("selected_doc_profile") == doc["id"]:
                st.info(f"**About {doc['name']}:** {doc['bio']}  \n**Clinic Location:** {doc['hospital']} • **Schedule:** {doc['availability']}")

    # =====================================
    # 9. APPOINTMENT BOOKING (CASCADE FLOW)
    # =====================================
    elif page == "Appointment Booking":
        st.markdown('<h1 class="page-title">Appointment Booking</h1>', unsafe_allow_html=True)
        st.write("Step 1: Choose Specialist → Step 2: Select Hospital → Step 3: Check Open Days & Available Slots")

        left_b, right_b = st.columns([1.35, 1], gap="large")

        with left_b:
            # STEP 1: Choose Specialist
            st.markdown('<div class="card-box"><span class="badge-green">STEP 1</span><h4 style="margin-top:6px;">Choose a Specialist</h4></div>', unsafe_allow_html=True)
            doc_map = {f"{d['name']} — {d['specialty']} ({d['rating']})": d for d in DEMO_DOCTORS}
            doc_labels = list(doc_map.keys())

            default_idx = 0
            if st.session_state.get("preselected_doctor"):
                for i, lbl in enumerate(doc_labels):
                    if st.session_state.preselected_doctor in lbl:
                        default_idx = i
                        break

            chosen_label = st.selectbox("Select Doctor / Specialist", doc_labels, index=default_idx, key="book_doc_select")
            selected_doc = doc_map[chosen_label]

            # STEP 2: Show Hospitals where this Specialist practices
            st.markdown(f"""
            <div class="card-box" style="margin-top:12px;">
                <span class="badge-green">STEP 2</span>
                <h4 style="margin-top:6px;">Hospitals Where {selected_doc['name']} is Available</h4>
                <p>{selected_doc['bio']}</p>
            </div>
            """, unsafe_allow_html=True)

            hosp_schedules = selected_doc["schedules"]
            hosp_names = [s["hospital"] for s in hosp_schedules]

            # Show summary cards of all hospitals for this doctor
            for sc in hosp_schedules:
                st.markdown(f"""
                <div class="item-card">
                    <div class="item-icon">🏥</div>
                    <div class="item-info">
                        <b>{sc['hospital']}</b>
                        <p>Open Days: <b>{', '.join(sc['open_days'])}</b> • Consultation Fee: <b>{sc['fee']}</b></p>
                    </div>
                    <span class="item-status">{len(sc['open_slots'])} Slots Open</span>
                </div>
                """, unsafe_allow_html=True)

            chosen_hosp_name = st.radio("Select Hospital for Your Visit:", hosp_names, key=f"hosp_radio_{selected_doc['id']}")
            active_schedule = next(s for s in hosp_schedules if s["hospital"] == chosen_hosp_name)

            # STEP 3: Open Days & Available (Khali) Time Slots at that Hospital
            open_days_str = ", ".join(active_schedule["open_days"])
            st.markdown(f"""
            <div class="card-box" style="margin-top:12px;">
                <span class="badge-green">STEP 3 • OPEN FOR REVIEW DAYS & KHALI SLOTS</span>
                <h4 style="margin-top:8px;">{active_schedule['hospital']}</h4>
                <p>📅 <b>Open for Review Days:</b> {open_days_str}</p>
                <p>💵 <b>Consultation Fee:</b> {active_schedule['fee']}</p>
            </div>
            """, unsafe_allow_html=True)

            chosen_date = st.date_input("Select Preferred Date", min_value=date.today(), key="book_date_picker")
            day_name = chosen_date.strftime("%A")
            is_open_day = day_name in active_schedule["open_days"]

            if is_open_day:
                st.success(f"✓ **{day_name} ({chosen_date.strftime('%d %b %Y')})** — Doctor is **OPEN for review** at this hospital!")
            else:
                st.warning(f"⚠ **{day_name}** is not a regular review day here. Doctor is open on: **{open_days_str}**.")

            st.markdown("**Available (Khali) Time Slots — Click to Select:**")
            all_slots = active_schedule["open_slots"] + active_schedule["booked_slots"]
            if st.session_state.selected_slot not in active_schedule["open_slots"]:
                st.session_state.selected_slot = active_schedule["open_slots"][0]

            slot_cols = st.columns(3)
            for idx, sl in enumerate(all_slots):
                with slot_cols[idx % 3]:
                    is_booked = sl in active_schedule["booked_slots"]
                    is_selected = (st.session_state.selected_slot == sl) and not is_booked
                    if is_booked:
                        st.button(f"✕ {sl} (Full)", key=f"slot_full_{selected_doc['id']}_{sl}", disabled=True, use_container_width=True)
                    else:
                        if st.button(
                            f"{'✓ ' if is_selected else '🟢 '}{sl}",
                            key=f"slot_open_{selected_doc['id']}_{sl}",
                            type="primary" if is_selected else "secondary",
                            use_container_width=True
                        ):
                            st.session_state.selected_slot = sl
                            st.rerun()

            visit_mode = st.radio("Consultation Mode", ["In-Person Clinic Visit", "Video Tele-Consultation"], horizontal=True)
            reason = st.text_area("Reason / Symptoms for Appointment Request", placeholder="Briefly describe your concern...")

            if st.button("Send Appointment Request →", type="primary", use_container_width=True):
                new_appt = {
                    "id": f"APT-{301 + len(st.session_state.appointments)}",
                    "doctor": selected_doc["name"],
                    "specialty": selected_doc["specialty"],
                    "hospital": active_schedule["hospital"],
                    "date": f"{chosen_date.strftime('%d %b %Y')} ({day_name})",
                    "slot": st.session_state.selected_slot,
                    "mode": visit_mode,
                    "status": "Requested (Demo)"
                }
                st.session_state.appointments.insert(0, new_appt)
                st.session_state.last_booked_appt = new_appt
                st.rerun()

            if st.session_state.get("last_booked_appt"):
                b = st.session_state.last_booked_appt
                st.success(f"Appointment Request Sent ({b['id']})! **{b['doctor']}** at **{b.get('hospital', '')}** on **{b['date']}** at **{b['slot']}**.")

        with right_b:
            st.markdown('<h3 class="section-heading" style="margin-top:0;">Your Appointment Requests</h3>', unsafe_allow_html=True)
            for appt in st.session_state.appointments:
                st.markdown(f"""
                <div class="card-box">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <span class="badge-green">{appt.get('id', 'APT-DEMO')}</span>
                        <span class="item-status">{appt['status']}</span>
                    </div>
                    <h4 style="margin-top:8px;">{appt['doctor']}</h4>
                    <p>{appt['specialty']} • {appt.get('mode', 'In-Person Clinic Visit')}</p>
                    <p>🏥 {appt.get('hospital', 'Emerald Grove Multi-Specialty Hospital')}</p>
                    <p>📅 <b>{appt['date']}</b> at <b>{appt['slot']}</b></p>
                </div>
                """, unsafe_allow_html=True)

    # =====================================
    # 10. MEDICAL SHOP LOCATOR
    # =====================================
    
    elif page in {"Medical Shop Locator", "Pharmacy & Medicines"}:
        st.markdown('<h1 class="page-title">Medical Shop Locator</h1>', unsafe_allow_html=True)

        c1, c2 = st.columns([2, 1])
        with c1:
            shop_q = st.text_input(
                "Search pharmacy or locality...",
                placeholder="Search pharmacy or area..."
            )
        with c2:
            only_247 = st.checkbox("Show 24-hour pharmacies only")

        city = st.session_state.get("user_city", "Bhopal")

        if st.button("Refresh Nearby Pharmacies", key="refresh_pharmacies"):
            st.session_state.pop("pharmacy_osm_data", None)

        try:
            if "pharmacy_osm_data" not in st.session_state:
                st.session_state.pharmacy_osm_data = fetch_nearby_facilities(
                    city=city, kind="pharmacy", radius_km=10.0
                )

            result = st.session_state.pharmacy_osm_data
            places = result.get("places", [])

            shops = [
                p for p in places
                if p.get("category") == "pharmacy"
                and (
                    shop_q.lower() in p.get("name", "").lower()
                    or shop_q.lower() in p.get("address", "").lower()
                )
                and (
                    not only_247
                    or "24" in p.get("opening_hours", "").lower()
                )
            ]

            st.caption(
                f"{result.get('data_freshness_label', 'OSM DATA')} • "
                f"{result.get('verification_label', 'UNVERIFIED DATA')}"
            )

            map_points = [
                {"lat": p["lat"], "lon": p["lon"]}
                for p in shops
                if p.get("lat") is not None and p.get("lon") is not None
            ]

            if map_points:
                st.map(pd.DataFrame(map_points), use_container_width=True)
            else:
                st.info("No pharmacy map locations found.")

            st.caption("OpenStreetMap community listings are unverified. Pharmacy stock, prices and delivery are not connected.")

            if not shops:
                st.warning("No pharmacies found for this filter.")

            for shop in shops:
                st.markdown(f"""
                <div class="card-box">
                    <h4>{shop.get('name', 'Pharmacy')}</h4>
                    <p>{shop.get('distance_km', 0):.1f} km away</p>
                    <p>{shop.get('address', 'Address not available')}</p>
                    <p>Phone: {shop.get('phone') or 'Not listed'}</p>
                    <p>Hours: {shop.get('opening_hours') or 'Not listed'}</p>
                </div>
                """, unsafe_allow_html=True)

        except Exception as exc:
            st.error(f"Could not load nearby pharmacies: {exc}")

    
    # =====================================
    # 11. PROFILE & SETTINGS
    # =====================================
    elif page == "Profile & Settings":
        st.markdown('<h1 class="page-title">Profile & Settings</h1>', unsafe_allow_html=True)

        with st.form("profile_settings_form"):
            c1, c2 = st.columns(2)
            with c1:
                p_name = st.text_input("Full Name", value=st.session_state.get("user_name", "Mahek Mankar"))
                p_age = st.number_input("Age", min_value=1, max_value=120, value=19)
                p_blood = st.selectbox("Blood Group", ["O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"], index=4)
            with c2:
                p_email = st.text_input("Email", value="mahek@medisense.demo")
                p_city = st.text_input("City", value="Bhopal, India")
                p_lang = st.selectbox("Preferred Language", ["English", "Hindi", "Hinglish"], index=["English", "Hindi", "Hinglish"].index(st.session_state.get("language", "English")))

            st.checkbox("Enable demo appointment reminder alerts", value=True)
            if st.form_submit_button("Save Profile Changes ✓", type="primary"):
                st.session_state.user_name = p_name.strip() or "Mahek"
                st.session_state.demo_lang = p_lang
                st.success("Profile preferences updated in current session!")               