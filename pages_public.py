
import streamlit as st
import re
from services.api_client import login_account, register_account, complete_patient_profile


def render_public_page(page: str, navigate):

    # =====================================
    # SESSION INITIALIZATION
    # =====================================
    if "registered_accounts" not in st.session_state:
        st.session_state.registered_accounts = {}

    # =====================================
    # DEMO ACCOUNTS
    # =====================================
    demo_accounts = {
        "mahek@medisense.demo": {
            "password": "medisense-patient-demo",
            "role": "Patient",
            "name": "Mahek Mankar"
        },
        "doctor@medisense.demo": {
            "password": "medisense-doctor-demo",
            "role": "Doctor",
            "name": "Dr. Ananya Sharma"
        }
    }

    # =====================================
    # EMAIL VALIDATION
    # =====================================
    def valid_email(email):
        pattern = r"^[\w\.-]+@[\w\.-]+\.\w{2,}$"
        return re.match(pattern, email) is not None

    # =====================================
    # PORTAL REDIRECT
    # =====================================
    def open_portal(role):
        if role == "Patient":
            st.session_state.page = "Dashboard"

        elif role == "Doctor":
            st.session_state.page = "Doctor Dashboard"

        elif role == "Admin":
            st.session_state.page = "User Management"

        st.rerun()

    # =====================================
    # 0. WELCOME PAGE
    # =====================================
    if page == "Welcome":

        st.markdown("""
        <div class="card-box" style="text-align:center; padding:38px 24px; max-width:780px; margin:20px auto; border-top:6px solid #294B38;">
            <span class="badge-green">WELCOME TO MEDISENSE AI</span>
            <h1 style="margin:14px 0 8px 0; font-size:32px;">
                Intelligent Healthcare & Clinical Screening
            </h1>
            <p style="font-size:15px; max-width:560px; margin:0 auto 24px auto;">
                Track symptoms with interactive anatomy insights, analyze lab reports,
                locate nearby pharmacies, and book verified specialists.
            </p>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2, gap="large")

        with c1:
            st.markdown("""
            <div class="card-box" style="text-align:center; padding:28px 20px;">
                <div style="font-size:34px;">🌱</div>
                <h3>First Time Visiting?</h3>
                <p>Create a free account to access your personal health portal.</p>
            </div>
            """, unsafe_allow_html=True)

            if st.button(
                "Create New Account (Signup) →",
                type="primary",
                use_container_width=True
            ):
                navigate("Signup")
                st.rerun()

        with c2:
            st.markdown("""
            <div class="card-box" style="text-align:center; padding:28px 20px;">
                <div style="font-size:34px;">🔐</div>
                <h3>Already Have an Account?</h3>
                <p>Sign in to access your Patient, Doctor, or Admin workspace.</p>
            </div>
            """, unsafe_allow_html=True)

            if st.button(
                "Sign In to Your Portal →",
                type="secondary",
                use_container_width=True
            ):
                navigate("Login")
                st.rerun()

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        _, mid_btn, _ = st.columns([1.2, 1.6, 1.2])

        with mid_btn:
            if st.button(
                "Explore Public Website First (About & How It Works)",
                use_container_width=True
            ):
                navigate("Landing Page")
                st.rerun()

    # =====================================
    # 1. LANDING PAGE
    # =====================================
    elif page == "Landing Page":

        st.markdown("""
        <div class="card-box" style="padding:32px; border-left:6px solid #294B38;">
            <span class="badge-green">NEXT-GEN PREVENTIVE HEALTHCARE</span>
            <h1 style="margin:10px 0;">Your Complete Digital Health Companion</h1>
            <p style="font-size:15px;">
                From multi-symptom AI screening and lab report analysis
                to pharmacy services and specialist booking.
            </p>
        </div>
        """, unsafe_allow_html=True)

        b1, b2, _ = st.columns([1.2, 1.2, 2.6])

        with b1:
            if st.button(
                "Get Started (Signup)",
                type="primary",
                use_container_width=True
            ):
                navigate("Signup")
                st.rerun()

        with b2:
            if st.button("Member Login", use_container_width=True):
                navigate("Login")
                st.rerun()

    # =====================================
    # 2. ABOUT MEDISENSE
    # =====================================
    elif page == "About MediSense":

        st.markdown(
            '<h1 class="page-title">About MediSense AI</h1>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="card-box">
            <h4>Bridging Patients, Doctors & Pharmacies</h4>
            <p>
                MediSense AI empowers patients with early symptom awareness,
                structured health assessments, and access to specialists
                and local pharmacies.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # =====================================
    # 3. HOW IT WORKS
    # =====================================
    elif page == "How It Works":

        st.markdown(
            '<h1 class="page-title">How MediSense AI Works</h1>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("""
            <div class="card-box">
                <h4>1. Screen Symptoms</h4>
                <p>Use the interactive body map or guided assessment
                to log symptoms and severity.</p>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown("""
            <div class="card-box">
                <h4>2. Upload Lab Reports</h4>
                <p>Store blood test PDFs or images and track
                key health metrics.</p>
            </div>
            """, unsafe_allow_html=True)

        with c3:
            st.markdown("""
            <div class="card-box">
                <h4>3. Book & Connect</h4>
                <p>Find specialists, view available slots,
                and book appointments.</p>
            </div>
            """, unsafe_allow_html=True)

    # =====================================
    # 4. LOGIN
    # =====================================
    elif page == "Login":

        st.markdown(
            '<h1 class="page-title">Sign In to MediSense AI</h1>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns([1.3, 1], gap="large")

        with col1:

            with st.form("login_form"):

                email = st.text_input(
                    "Email Address",
                    placeholder="Enter your registered email"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                role = st.selectbox(
                    "Login As (Select Portal)",
                    ["Patient", "Doctor"]
                )

                submitted = st.form_submit_button(
                    "Login & Open Portal →",
                    type="primary",
                    use_container_width=True
                )

            if submitted:

                clean_email = email.strip().lower()

                if not clean_email or not password:
                    st.error("Please enter both email and password.")

                elif not valid_email(clean_email):
                    st.error("Please enter a valid email address.")

                else:
                    result = login_account(
                        clean_email,
                        password,
                        requested_role=role.lower()
                    )

                    if result.get("status") == "success":
                        api_role = str(result.get("role", "")).lower()
                        role_name = {
                            "patient": "Patient",
                            "doctor": "Doctor",
                            "admin": "Admin"
                        }.get(api_role)

                        if not role_name:
                            st.error("The backend returned an unsupported account role.")
                        else:
                            st.session_state.is_logged_in = True
                            st.session_state.user_role = role_name
                            st.session_state.user_name = result.get("full_name") or clean_email
                            st.session_state.user_email = result.get("email") or clean_email
                            st.session_state.auth_token = result.get("access_token")
                            st.session_state.patient_id = result.get("patient_id")
                            st.session_state.doctor_id = result.get("doctor_id")
                            st.session_state.profile_complete = bool(result.get("profile_complete"))
                            st.session_state.is_demo_account = bool(result.get("is_demo_account", False))

                            if role_name == "Patient" and (
                                not st.session_state.profile_complete
                                or not st.session_state.patient_id
                            ):
                                st.session_state.page = "Profile Setup"
                            elif role_name == "Doctor":
                                st.session_state.page = "Doctor Dashboard"
                            elif role_name == "Admin":
                                st.session_state.page = "User Management"
                            else:
                                st.session_state.page = "Dashboard"

                            st.rerun()
                    else:
                        st.error(result.get("message", "Login failed. Please check your details."))

            if st.button("New user? Create an Account instead →"):
                navigate("Signup")
                st.rerun()

        with col2:

            with st.container(border=True):

                st.markdown("### DEMO ACCOUNT ACCESS")
                st.markdown("#### Test Credentials")

                st.markdown("""
                **Patient**

                Email: `mahek@medisense.demo`

                Password: `medisense-patient-demo`

                ---

                **Doctor**

                Email: `doctor@medisense.demo`

                Password: `medisense-doctor-demo`

                ---

                **Admin**

                Email: `Admin access is restricted`

                Password: `not available`
                """)

        st.markdown(
            "<center>MediSense AI — Interactive Healthcare Screening & Wellness Platform</center>",
            unsafe_allow_html=True
        )

    elif page == "Profile Setup":

        st.markdown(
            '<h1 class="page-title">Complete Your Patient Profile</h1>',
            unsafe_allow_html=True
        )
        st.markdown("Complete this step to continue to your patient dashboard.")

        with st.form("patient_profile_setup_form"):
            age = st.number_input(
                "Age",
                min_value=0,
                max_value=120,
                value=0,
                step=1,
                help="Enter your age. This is required to create your patient profile."
            )
            gender_choice = st.selectbox(
                "Gender (Optional)",
                ["Prefer not to say", "Female", "Male", "Other"]
            )
            profile_submitted = st.form_submit_button(
                "Save Profile & Continue",
                type="primary",
                use_container_width=True
            )

        if profile_submitted:
            if age < 1 or age > 120:
                st.error("Please enter a valid age.")
            elif not st.session_state.get("auth_token"):
                st.error("Your login session is missing. Please log in again.")
            else:
                gender_value = "" if gender_choice == "Prefer not to say" else gender_choice
                result = complete_patient_profile(
                    age=int(age),
                    gender=gender_value,
                    auth_token=st.session_state.auth_token
                )

                if result.get("status") == "success":
                    st.session_state.auth_token = result.get(
                        "access_token", st.session_state.auth_token
                    )
                    st.session_state.patient_id = result.get("patient_id")
                    st.session_state.record_uid = result.get("record_uid")
                    st.session_state.profile_complete = bool(
                        result.get("profile_complete")
                    )

                    if st.session_state.profile_complete and st.session_state.patient_id:
                        st.session_state.page = "Dashboard"
                        st.rerun()
                    else:
                        st.error("The profile could not be confirmed. Please try again.")
                else:
                    st.error(result.get("message", "Profile setup failed. Please try again."))

    # =====================================
    # 5. SIGNUP
    # =====================================
    elif page == "Signup":

        st.markdown(
            '<h1 class="page-title">Create Your MediSense AI Account</h1>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns([1.3, 1], gap="large")

        with col1:

            with st.form("signup_form"):

                full_name = st.text_input(
                    "Full Name",
                    placeholder="Enter your full name"
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="you@example.com"
                )

                password = st.text_input(
                    "Create Password",
                    type="password",
                    placeholder="Minimum 8 characters"
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password"
                )

                st.selectbox(
                    "Register As",
                    ["Patient"],
                    help="Doctor and Admin accounts are managed separately."
                )

                submitted = st.form_submit_button(
                    "Create Account & Continue →",
                    type="primary",
                    use_container_width=True
                )

            if submitted:

                clean_name = full_name.strip()
                clean_email = email.strip().lower()

                if not clean_name:
                    st.error("Please enter your full name.")

                elif not valid_email(clean_email):
                    st.error("Please enter a valid email address.")

                elif len(password) < 8:
                    st.error("Password must contain at least 8 characters.")

                elif password != confirm_password:
                    st.error("Passwords do not match.")

                else:
                    result = register_account(
                        full_name=clean_name,
                        email=clean_email,
                        password=password,
                        role="patient"
                    )

                    if result.get("status") == "success":
                        st.session_state.is_logged_in = True
                        st.session_state.user_role = "Patient"
                        st.session_state.user_name = result.get("full_name") or clean_name
                        st.session_state.user_email = result.get("email") or clean_email
                        st.session_state.auth_token = result.get("access_token")
                        st.session_state.patient_id = result.get("patient_id")
                        st.session_state.doctor_id = result.get("doctor_id")
                        st.session_state.profile_complete = bool(
                            result.get("profile_complete", False)
                        )
                        st.session_state.is_demo_account = False
                        st.session_state.record_uid = None
                        st.session_state.page = "Profile Setup"
                        st.rerun()
                    else:
                        st.error(result.get("message", "Account registration failed."))

            if st.button("Already have an account? Sign In →"):
                navigate("Login")
                st.rerun()

        with col2:

            with st.container(border=True):

                st.markdown("### FREE PATIENT ACCOUNT")
                st.markdown("#### Why Join MediSense AI?")

                st.markdown("""
                - Save your Guided Health Assessments
                - Store and review Lab Reports anytime
                - Request specialist appointments
                - Access your personal health dashboard
                """)
