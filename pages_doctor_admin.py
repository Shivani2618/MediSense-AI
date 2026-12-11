import streamlit as st
from mock_data import DEMO_DOCTORS, DEMO_HOSPITALS


def render_doctor_admin_page(page: str, navigate):
    # =====================================
    # DOCTOR PORTAL PAGES
    # =====================================
    if page == "Doctor Dashboard":
        st.markdown('<h1 class="page-title">Doctor Clinical Dashboard</h1>', unsafe_allow_html=True)
        st.write(f"Welcome back, **{st.session_state.get('user_name', 'Dr. Ananya Sharma')}** — Review patient cases, lab reports, and clinic schedules.")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="metric-card"><h4>Today\'s Appointments</h4><h2>6 Patients</h2><p>Emerald Grove Hospital</p></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="metric-card"><h4>Pending Lab Reviews</h4><h2>3 Reports</h2><p>CBC & Lipid Panels</p></div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="metric-card"><h4>Active Screening Alerts</h4><h2>2 Cases</h2><p>Moderate Severity</p></div>', unsafe_allow_html=True)

        st.markdown('<h3 class="section-heading">Upcoming Patient Appointments</h3>', unsafe_allow_html=True)
        for appt in st.session_state.get("appointments", []):
            st.markdown(f"""
            <div class="card-box">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span class="badge-green">{appt.get('id', 'APT-301')}</span>
                    <span class="item-status">{appt.get('status', 'Confirmed')}</span>
                </div>
                <h4 style="margin-top:8px;">Patient: {st.session_state.get('user_name', 'Mahek Mankar')}</h4>
                <p>🏥 {appt.get('hospital', '')} • 📅 <b>{appt.get('date', '')}</b> at <b>{appt.get('slot', '')}</b></p>
            </div>
            """, unsafe_allow_html=True)

    elif page == "Patient Cases":
        st.markdown('<h1 class="page-title">Patient Symptom & Screening Cases</h1>', unsafe_allow_html=True)
        for idx, item in enumerate(st.session_state.get("assessments", []), 1):
            st.markdown(f"""
            <div class="card-box">
                <span class="badge-green">CASE #{idx} • {item['date']}</span>
                <h4 style="margin-top:8px;">Reported Symptoms: {item['symptoms']}</h4>
                <p><b>Duration:</b> {item['duration']} • <b>Severity:</b> {item['severity']}</p>
            </div>
            """, unsafe_allow_html=True)

    elif page == "Review Reports":
        st.markdown('<h1 class="page-title">Patient Lab Reports Review</h1>', unsafe_allow_html=True)
        for rep in st.session_state.get("reports", []):
            st.markdown(f"""
            <div class="card-box">
                <span class="badge-green">{rep['status']}</span>
                <h4 style="margin-top:8px;">{rep['name']}</h4>
                <p>Lab: {rep['lab']} • Date: {rep['date']}</p>
            </div>
            """, unsafe_allow_html=True)

    elif page == "Schedule & Slots":
        st.markdown('<h1 class="page-title">Doctor Hospital Schedule & Slots</h1>', unsafe_allow_html=True)
        doc = DEMO_DOCTORS[0]
        for sc in doc.get("schedules", []):
            st.markdown(f"""
            <div class="card-box">
                <h4>🏥 {sc['hospital']}</h4>
                <p><b>Open Days:</b> {', '.join(sc['open_days'])} • <b>Fee:</b> {sc['fee']}</p>
                <p><b>Available Slots:</b> {', '.join(sc['open_slots'])}</p>
            </div>
            """, unsafe_allow_html=True)

    # =====================================
    # ADMIN PORTAL PAGES
    # =====================================
    elif page == "User Management":
        st.markdown('<h1 class="page-title">Admin — User & Specialist Management</h1>', unsafe_allow_html=True)
        st.markdown('<h3 class="section-heading">Registered Specialists</h3>', unsafe_allow_html=True)
        for doc in DEMO_DOCTORS:
            st.markdown(f"""
            <div class="card-box">
                <span class="badge-green">{doc['id']} • VERIFIED</span>
                <h4 style="margin-top:8px;">{doc['name']} ({doc['specialty']})</h4>
                <p>Experience: {doc['experience']} • Rating: {doc['rating']}</p>
            </div>
            """, unsafe_allow_html=True)

    elif page == "Hospital & Pharmacy Registry":
        st.markdown('<h1 class="page-title">Hospital & Pharmacy Registry</h1>', unsafe_allow_html=True)
        for h in DEMO_HOSPITALS:
            st.markdown(f"""
            <div class="card-box">
                <h4>🏥 {h['name']}</h4>
                <p>{h.get('address', 'Bhopal, MP')} • Emergency: {h.get('emergency', '24x7 Available')}</p>
            </div>
            """, unsafe_allow_html=True)

    elif page == "System Analytics":
        st.markdown('<h1 class="page-title">MediSense AI — System Analytics</h1>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown('<div class="metric-card"><h4>Total Active Users</h4><h2>1,240</h2><p>+18% this month</p></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="metric-card"><h4>Screenings Completed</h4><h2>3,890</h2><p>Symptom & Anatomy Checks</p></div>', unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="metric-card"><h4>Partner Hospitals</h4><h2>14</h2><p>Across Bhopal</p></div>', unsafe_allow_html=True)