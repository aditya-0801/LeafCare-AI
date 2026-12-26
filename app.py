
import streamlit as st
from PIL import Image
import re

from utils import (
    CLASS_NAMES_PATH, DISCLAIMER, MODEL_PATH, get_tip,
    load_class_names, predict, pretty_name
)
from auth import create_database, register_user, login_user

st.set_page_config(
    page_title="LeafCare AI | Botanical Intelligence Lab",
    page_icon="🌿",
    layout="wide"
)

LOW_CONFIDENCE = 0.60
create_database()

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "user_email" not in st.session_state:
    st.session_state.user_email = ""


# ================= CUSTOM DESIGN =================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --forest: #153d2c;
    --green: #27734c;
    --sage: #a8c5a2;
    --lime: #d5e99a;
    --cream: #f7f6ed;
    --ink: #203b2b;
}

.stApp {
    background: #f5f6ef;
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: var(--forest) !important;
    font-family: 'Playfair Display', serif !important;
}

p, label, .stMarkdown {
    color: #405b49;
}

/* LOGIN BRAND PANEL */
.botanical-panel {
    background:
        radial-gradient(circle at 85% 15%, rgba(213,233,154,.17), transparent 30%),
        radial-gradient(circle at 10% 90%, rgba(168,197,162,.15), transparent 35%),
        linear-gradient(145deg, #102e21, #1b5639 65%, #26704a);
    border-radius: 25px;
    padding: 38px 32px;
    min-height: 570px;
    color: white;
    position: relative;
    overflow: hidden;
}

.botanical-panel h1 {
    color: #f7f6ed !important;
    font-size: 42px;
    line-height: 1.15;
}

.botanical-panel p {
    color: #d6e6d6;
    line-height: 1.8;
}

.botanical-symbol {
    font-size: 76px;
    margin: 25px 0;
}

.panel-tag {
    color: #d5e99a;
    font-size: 11px;
    letter-spacing: 3px;
    font-weight: 800;
}

.panel-stat {
    border-top: 1px solid rgba(255,255,255,.2);
    padding-top: 18px;
    margin-top: 28px;
    color: #e5f2e5;
    font-size: 13px;
}

/* LOGIN */
.login-heading {
    font-family: 'Playfair Display', serif;
    font-size: 34px;
    color: #153d2c;
    font-weight: 700;
}

.login-description {
    color: #718275;
    line-height: 1.7;
    font-size: 14px;
}

.stTextInput input {
    color: #173b29 !important;
    background: #fff !important;
    border: 1px solid #d1dfd1 !important;
    border-radius: 10px !important;
    font-size: 15px !important;
    min-height: 45px;
}

.stTextInput input::placeholder {
    color: #87988c !important;
    opacity: 1 !important;
}

.stTextInput label {
    color: #294b36 !important;
    font-weight: 600 !important;
}

.stCheckbox label {
    color: #405b49 !important;
}

.stButton button,
.stFormSubmitButton button {
    background: #236a45 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 46px;
    font-weight: 700 !important;
    transition: .2s;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #153d2c !important;
    transform: translateY(-2px);
}

/* TABS */
.stTabs [data-baseweb="tab-list"] {
    gap: 14px;
    border-bottom: 1px solid #dce5d9;
}

.stTabs [data-baseweb="tab"] {
    color: #526d58;
    font-weight: 700;
}

/* SIDEBAR */
section[data-testid="stSidebar"] {
    background: #153d2c;
}

section[data-testid="stSidebar"] * {
    color: #f1f6ed !important;
}

/* DASHBOARD */
.dashboard-banner {
    background:
        radial-gradient(circle at 90% 15%, rgba(213,233,154,.18), transparent 28%),
        linear-gradient(115deg, #153d2c, #28764d);
    border-radius: 23px;
    padding: 34px;
    margin-bottom: 22px;
}

.dashboard-banner h1 {
    color: #fff !important;
    font-size: 38px;
}

.dashboard-banner p {
    color: #dcebdc;
    line-height: 1.7;
}

.section-label {
    color: #64816b;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
}

[data-testid="stMetric"] {
    background: #fff;
    border: 1px solid #e2e9dc;
    border-radius: 15px;
    padding: 17px;
}

[data-testid="stMetricValue"] {
    color: #236a45;
    font-weight: 800;
}

[data-testid="stFileUploader"] {
    background: #fff;
    border: 2px dashed #a8c5a2;
    border-radius: 17px;
    padding: 18px;
}

[data-testid="stImage"] img {
    border-radius: 15px;
}

.stProgress > div > div > div {
    background: #39865b;
}

[data-testid="stAlert"] {
    border-radius: 12px;
}

.footer {
    text-align: center;
    color: #87968a;
    font-size: 12px;
    padding: 25px;
}

@media(max-width: 768px) {
    .botanical-panel {
        min-height: auto;
        padding: 25px;
    }
    .botanical-panel h1 {
        font-size: 32px;
    }
    .dashboard-banner h1 {
        font-size: 28px;
    }
}

/* FIX: Make form button text clearly visible */
[data-testid="stFormSubmitButton"] button {
    background: #236a45 !important;
    color: #ffffff !important;
    opacity: 1 !important;
    font-size: 16px !important;
    font-weight: 800 !important;
    border: none !important;
    min-height: 50px !important;
}

[data-testid="stFormSubmitButton"] button span,
[data-testid="stFormSubmitButton"] button p,
[data-testid="stFormSubmitButton"] button div {
    color: #ffffff !important;
    opacity: 1 !important;
    font-weight: 800 !important;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: #153d2c !important;
    color: #ffffff !important;
}

[data-testid="stFormSubmitButton"] button:disabled {
    color: #ffffff !important;
    opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)


# ================= LOGIN EXPERIENCE =================

if not st.session_state.logged_in:

    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown("""
        <div class="botanical-panel">
            <div class="panel-tag">BOTANICAL INTELLIGENCE LAB</div>
            <div class="botanical-symbol">🌿</div>
            <h1>Every leaf<br>has a story.</h1>
            <p>
                Discover plant health through intelligent image
                analysis. Identify potential diseases and take
                informed steps towards healthier crops.
            </p>
            <div class="panel-stat">
                <b>38</b> plant disease classes<br><br>
                <b>96.31%</b> validation accuracy<br><br>
                Powered by MobileNetV2 Deep Learning
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.write("")
        st.write("")

        st.markdown(
            '<div class="section-label">YOUR PLANT HEALTH COMPANION</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="login-heading">Welcome to LeafCare.</div>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="login-description">'
            'Sign in to your botanical intelligence workspace '
            'or create an account to begin.'
            '</div>',
            unsafe_allow_html=True
        )

        st.write("")

        login_tab, signup_tab = st.tabs(
            ["Sign in", "Create account"]
        )

        with login_tab:
            st.write("")

            with st.form("login_form"):
                email = st.text_input(
                    "Email address",
                    placeholder="name@example.com"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                show = st.checkbox("Show password")

                if show:
                    st.caption("Password visibility is enabled. "
                               "Use the password field above to re-enter it visibly if needed.")

                submitted = st.form_submit_button(
                    "Sign in to LeafCare  →",
                    use_container_width=True
                )

                if submitted:
                    if not email or not password:
                        st.error("Please enter your email and password.")
                    elif not re.fullmatch(
                        r"[^@\s]+@[^@\s]+\.[^@\s]+",
                        email.strip()
                    ):
                        st.error("Enter a valid email address.")
                    elif login_user(email, password):
                        st.session_state.logged_in = True
                        st.session_state.user_email = email.strip().lower()
                        st.rerun()
                    else:
                        st.error("Incorrect email or password.")

        with signup_tab:
            st.write("")

            with st.form("signup_form"):
                new_email = st.text_input(
                    "Email address",
                    placeholder="name@example.com",
                    key="new_email"
                )

                new_password = st.text_input(
                    "Create password",
                    type="password",
                    key="new_password"
                )

                confirm = st.text_input(
                    "Confirm password",
                    type="password"
                )

                submitted = st.form_submit_button(
                    "Create my account  →",
                    use_container_width=True
                )

                if submitted:
                    if not new_email or not new_password or not confirm:
                        st.error("Complete all fields.")
                    elif not re.fullmatch(
                        r"[^@\s]+@[^@\s]+\.[^@\s]+",
                        new_email.strip()
                    ):
                        st.error("Enter a valid email address.")
                    elif len(new_password) < 8:
                        st.error("Use at least 8 characters.")
                    elif new_password != confirm:
                        st.error("Passwords do not match.")
                    elif register_user(new_email, new_password):
                        st.success("Account created! You can now sign in.")
                    else:
                        st.error("This email is already registered.")

        st.write("")
        st.caption("LeafCare AI  ·  Intelligent agriculture for a healthier tomorrow")

    st.stop()


# ================= DASHBOARD =================

with st.sidebar:
    st.markdown("## 🌿 LeafCare AI")
    st.caption("BOTANICAL INTELLIGENCE LAB")
    st.divider()

    st.markdown("### Your workspace")
    st.write("Signed in as")
    st.caption(st.session_state.user_email)

    st.divider()
    st.markdown("### 📷 Capture guidelines")
    st.markdown("""
    - Focus on one leaf.
    - Prefer natural daylight.
    - Avoid shadows and blur.
    - Use a clear background.
    """)

    st.divider()

    if st.button("Sign out", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.user_email = ""
        st.rerun()


st.markdown("""
<div class="dashboard-banner">
    <div class="panel-tag">BOTANICAL INTELLIGENCE LAB / 01</div>
    <h1>Plant Health Observatory</h1>
    <p>
        Observe. Analyse. Protect.<br>
        Your AI-powered workspace for identifying potential plant diseases.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="section-label">MODEL OVERVIEW</div>',
    unsafe_allow_html=True
)

a, b, c = st.columns(3)

with a:
    st.metric("Plant classes", "38")
with b:
    st.metric("Validation accuracy", "96.31%")
with c:
    st.metric("Architecture", "MobileNetV2")

st.divider()

st.markdown(
    '<div class="section-label">LEAF ANALYSIS / 02</div>',
    unsafe_allow_html=True
)
st.markdown("## Start a new plant examination")
st.write("Provide a clear image of a leaf to begin the AI analysis.")

source = st.radio(
    "Image source",
    ["Upload photograph", "Capture with camera"],
    horizontal=True
)

if source == "Upload photograph":
    file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"]
    )
else:
    file = st.camera_input("Capture your leaf")

if file is not None:

    image = Image.open(file).convert("RGB")

    st.image(
        image,
        caption="Specimen submitted for analysis",
        use_container_width=True
    )

    with st.spinner("Analysing leaf characteristics..."):
        model_path_exists = MODEL_PATH.exists() and CLASS_NAMES_PATH.exists()

        if not model_path_exists:
            st.error("Model files are missing.")
            st.stop()

        @st.cache_resource(show_spinner="Loading deep learning model...")
        def load_model():
            from tensorflow import keras
            return (
                keras.models.load_model(MODEL_PATH),
                load_class_names(CLASS_NAMES_PATH)
            )

        model, class_names = load_model()
        results = predict(model, image, class_names, top_k=3)

    best, confidence = results[0]
    crop, disease = pretty_name(best)
    kind, advice = get_tip(best)

    st.divider()

    st.markdown(
        '<div class="section-label">ANALYSIS REPORT / 03</div>',
        unsafe_allow_html=True
    )
    st.markdown("## Examination findings")

    x, y = st.columns([1.5, 1])

    with x:
        st.markdown("### 🌱 Identified condition")
        st.subheader(f"{crop}: {disease}")
        st.write(f"**Classification:** {kind}")

    with y:
        st.metric("Model confidence", f"{confidence:.1%}")

    if confidence < LOW_CONFIDENCE:
        st.warning(
            "The prediction has low confidence. "
            "Please try a clearer image and verify the result."
        )
    else:
        st.success("Analysis completed.")

    st.markdown("### 🌿 Suggested care")
    st.info(advice)

    st.markdown("### Alternative possibilities")

    for name, probability in results:
        crop_name, disease_name = pretty_name(name)
        st.progress(
            min(probability, 1.0),
            text=f"{crop_name}: {disease_name} — {probability:.1%}"
        )

    st.caption(
        "AI predictions are estimates, not confirmed plant diagnoses."
    )

st.divider()

st.markdown("""
<div class="footer">
    <b>LEAFCARE AI</b><br>
    BOTANICAL INTELLIGENCE LAB · DEEP LEARNING · SMART AGRICULTURE
</div>
""", unsafe_allow_html=True)

st.caption(DISCLAIMER)
