import streamlit as st
import numpy as np
from PIL import Image, ImageEnhance
import io
import hashlib
import pandas as pd

from database import (
    create_database,
    save_history,
    get_history,
    delete_old_history
)

from ml_engine import (
    smart_auto_enhance,
    recover_image_details,
    detect_blur
)


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="NEXORA | Smart Image Lab",
    page_icon="assets/nexora_logo.jpg",
    layout="wide",
    initial_sidebar_state="expanded"
)
# ==========================================
# NEXORA ANIMATED SPLASH SCREEN
# ==========================================

import base64
import os

if "splash_shown" not in st.session_state:

    logo_path = "assets/nexora_logo.jpg"

    if os.path.exists(logo_path):

        with open(logo_path, "rb") as logo_file:
            logo_data = base64.b64encode(
                logo_file.read()
            ).decode()

        st.markdown(f"""
        <style>

        .nexora-splash {{
            position: fixed;
            inset: 0;
            z-index: 999999;
            background: #06132E;
            display: flex;
            align-items: center;
            justify-content: center;
            animation: splashFade 1.25s ease forwards;
            pointer-events: none;
        }}

        .nexora-splash img {{
            width: 230px;
            max-width: 65vw;
            border-radius: 28px;
            animation: logoZoom 1.25s ease forwards;
            box-shadow: 0 0 45px #247BFF;
        }}

        @keyframes logoZoom {{
            0% {{
                opacity: 0;
                transform: scale(0.65);
            }}
            40% {{
                opacity: 1;
                transform: scale(1.08);
            }}
            75% {{
                opacity: 1;
                transform: scale(1);
            }}
            100% {{
                opacity: 0;
                transform: scale(1.12);
            }}
        }}

        @keyframes splashFade {{
            0%, 70% {{
                opacity: 1;
                visibility: visible;
            }}
            100% {{
                opacity: 0;
                visibility: hidden;
            }}
        }}

        </style>

        <div class="nexora-splash">
            <img
                src="data:image/jpeg;base64,{logo_data}"
                alt="NEXORA Smart Image Lab"
            />
        </div>
        """, unsafe_allow_html=True)

    st.session_state.splash_shown = True
# Initialize database and remove expired records
create_database()
delete_old_history()


# ==========================================
# 2. SESSION STATE
# ==========================================

if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Home"

if "current_image_hash" not in st.session_state:
    st.session_state.current_image_hash = None


# ==========================================
# 3. CUSTOM DARK THEME
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #0B1020;
    color: #F5F3FF;
}

[data-testid="stSidebar"] {
    background: #11182A;
    border-right: 1px solid #28334B;
}

.main-title {
    font-size: 38px;
    font-weight: 850;
    color: #A78BFA;
    letter-spacing: 1px;
}

.subtitle {
    color: #AAB6D3;
    font-size: 15px;
}

.hero-card {
    background: linear-gradient(135deg, #211B43, #14243E);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #473C78;
    margin-bottom: 22px;
}

.hero-title {
    font-size: 35px;
    font-weight: 800;
    color: #FFFFFF;
}

.hero-text {
    color: #C4B5FD;
    font-size: 16px;
}

.section-card {
    background: #151E33;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #293B5B;
}

.feature-card {
    background: #151E33;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #293B5B;
    min-height: 115px;
}

.feature-title {
    color: #C4B5FD;
    font-size: 17px;
    font-weight: 700;
}

.feature-description {
    color: #AAB6D3;
    font-size: 13px;
}

div[data-testid="stFileUploader"] {
    background: #151E33;
    padding: 15px;
    border-radius: 15px;
    border: 1px dashed #8B5CF6;
}

.stButton > button {
    background: linear-gradient(90deg, #7048E8, #8B5CF6);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 43px;
    transition: 0.2s;
}

.stButton > button:hover {
    background: #9B7AFF;
    color: white;
    border: none;
}

div[data-testid="stMetric"] {
    background: #151E33;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #293B5B;
}

h1, h2, h3 {
    color: #FFFFFF;
}

hr {
    border-color: #293B5B;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center;padding:15px 0;">
        <div style="font-size:38px;">✨</div>
        <div style="font-size:27px;font-weight:850;color:#A78BFA;">
            NEXORA
        </div>
        <div style="font-size:11px;color:#AAB6D3;letter-spacing:2px;">
            SMART IMAGE LAB
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.caption("MAIN MENU")

    st.radio(
        "Navigation",
        [
            "Home",
            "Enhance Image",
            "History",
            "Settings"
        ],
        key="nav_page",
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown(
        "<p style='color:#AAB6D3;font-size:12px;'>"
        "AI IMAGE ENHANCEMENT PLATFORM"
        "</p>",
        unsafe_allow_html=True
    )

    st.caption("NEXORA © 2026")


page = st.session_state.nav_page


# ==========================================
# 5. HOME PAGE
# ==========================================

if page == "Home":

    st.markdown(
        """
    <div class="hero-card">
    <div style="color:#C4B5FD;font-size:13px;letter-spacing:2px;font-weight:bold;">
    WELCOME TO NEXORA
    </div>
    <div class="hero-title">
    Make Every Photo Shine.
    </div>
    <p class="hero-text">
    Restore details. Improve image quality.
    Bring your memories back to life with NEXORA.
    </p>
    </div>
    """,
        unsafe_allow_html=True
    )
    


      
    col1, col2 = st.columns([1.2, 1])

    with col1:

        st.subheader("Your Smart Image Studio")

        st.write(
            "Upload your photograph and let NEXORA "
            "analyze its quality and recommend improvements."
        )

        if st.button(
            "✨ Open Enhancement Studio",
            use_container_width=True
        ):

            st.session_state.nav_page = "Enhance Image"
            st.rerun()

    with col2:

        st.markdown("""
        <div class="section-card">
            <div style="font-size:45px;text-align:center;">
                🖼️
            </div>
            <h3 style="text-align:center;">
                Smart Image Enhancement
            </h3>
            <p style="text-align:center;color:#AAB6D3;">
                JPG · JPEG · PNG · WEBP
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Explore Enhancement Tools")

    features = [
        ("✨", "Smart Auto Enhance",
         "Automatically improve image quality."),
        ("🔍", "Detail Recovery",
         "Improve perceived image sharpness."),
        ("🎯", "Blur Detection",
         "Analyze image sharpness."),
        ("☀️", "Image Analysis",
         "Measure brightness and contrast.")
    ]

    cols = st.columns(4)

    for col, feature in zip(cols, features):

        with col:

            st.markdown(f"""
            <div class="feature-card">
                <div style="font-size:27px;">
                    {feature[0]}
                </div>
                <div class="feature-title">
                    {feature[1]}
                </div>
                <div class="feature-description">
                    {feature[2]}
                </div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    records = get_history()

    st.subheader("Your Activity")

    c1, c2 = st.columns(2)

    c1.metric("Saved Analyses", len(records))

    c2.metric("Available Tools", 4)


# ==========================================
# 6. ENHANCEMENT WORKSPACE
# ==========================================

elif page == "Enhance Image":

    st.markdown(
        '<div class="main-title">Enhancement Studio</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload your image and discover its enhancement possibilities.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Choose your photograph",
        type=["jpg", "jpeg", "png", "webp"],
        key="nexora_upload"
    )

    if uploaded_file is not None:

        try:

            image_bytes = uploaded_file.getvalue()

            image_hash = hashlib.sha256(
                image_bytes
            ).hexdigest()

            image = Image.open(
                io.BytesIO(image_bytes)
            ).convert("RGB")

            image_array = np.array(image)

            # Reset old results when a new image is uploaded
            if st.session_state.current_image_hash != image_hash:

                st.session_state.current_image_hash = image_hash

                for key in [
                    "enhanced_image",
                    "detail_result",
                    "history_saved_hash"
                ]:

                    st.session_state.pop(key, None)

            st.success("Your image is ready!")

            # ==================================
            # IMAGE PREVIEW
            # ==================================

            st.subheader("Original Photograph")

            col1, col2 = st.columns([1.2, 1])

            with col1:

                st.image(
                    image,
                    caption="Original Image",
                    use_container_width=True
                )

            with col2:

                st.markdown("### Image Information")

                st.write("**Filename:**", uploaded_file.name)

                st.write(
                    "**Dimensions:**",
                    f"{image.width} × {image.height}"
                )

                st.write(
                    "**Format:**",
                    uploaded_file.type
                )

                st.write(
                    "**File Size:**",
                    f"{uploaded_file.size / 1024:.2f} KB"
                )

            # ==================================
            # IMAGE QUALITY ANALYSIS
            # ==================================

            st.divider()

            st.subheader("📊 Image Quality Analysis")

            brightness = float(np.mean(image_array))

            contrast = float(np.std(image_array))

            gray = np.mean(image_array, axis=2)

            sharpness = float(
                np.var(np.diff(gray, axis=0))
                + np.var(np.diff(gray, axis=1))
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Brightness",
                f"{brightness:.2f}"
            )

            c2.metric(
                "Contrast",
                f"{contrast:.2f}"
            )

            c3.metric(
                "Sharpness",
                f"{sharpness:.2f}"
            )

            # ==================================
            # SMART RECOMMENDATIONS
            # ==================================

            st.divider()

            st.subheader("💡 Smart Recommendations")

            if brightness < 100:

                recommendation = "Brightness Enhancement"

            elif contrast < 40:

                recommendation = "Contrast Enhancement"

            elif sharpness < 100:

                recommendation = "Sharpening"

            else:

                recommendation = "Image Quality Looks Good"

            st.info(
                f"Recommended Action: {recommendation}"
            )

            # ==================================
            # BLUR DETECTION
            # ==================================

            st.divider()

            st.subheader("🔍 Blur Detection")

            blur_score, blur_status = detect_blur(
                image_array
            )

            c1, c2 = st.columns(2)

            c1.metric(
                "Blur Detection Score",
                f"{blur_score:.2f}"
            )

            c2.metric(
                "Image Condition",
                blur_status
            )

            if blur_status == "Very Blurry":

                st.warning(
                    "Your image is very blurry. "
                    "Try Detail Recovery."
                )

            elif blur_status == "Moderately Blurry":

                st.info(
                    "Your image may benefit from sharpening."
                )

            else:

                st.success(
                    "Your image has good sharpness."
                )

            # ==================================
            # ENHANCEMENT TOOLS
            # ==================================

            st.divider()

            st.subheader("✨ Enhancement Tools")

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "✨ Smart Auto Enhance",
                    use_container_width=True
                ):

                    with st.spinner(
                        "NEXORA is enhancing your photograph..."
                    ):

                        result = smart_auto_enhance(
                            image_array
                        )

                        st.session_state.enhanced_image = result

            with col2:

                if st.button(
                    "🔍 Recover Image Details",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Recovering image details..."
                    ):

                        result = recover_image_details(
                            image_array
                        )

                        st.session_state.detail_result = result

            # ==================================
            # SMART ENHANCEMENT RESULT
            # ==================================

            if "enhanced_image" in st.session_state:

                st.divider()

                st.subheader("✨ Smart Enhancement Result")

                result = st.session_state.enhanced_image

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        image_array,
                        caption="Before Enhancement",
                        use_container_width=True
                    )

                with col2:

                    st.image(
                        result,
                        caption="After Enhancement",
                        use_container_width=True
                    )

                output = io.BytesIO()

                Image.fromarray(result).save(
                    output,
                    format="PNG"
                )

                st.download_button(
                    "⬇️ Download Enhanced Image",
                    data=output.getvalue(),
                    file_name="NEXORA_Enhanced.png",
                    mime="image/png",
                    use_container_width=True,
                    key="download_auto"
                )

            # ==================================
            # DETAIL RECOVERY RESULT
            # ==================================

            if "detail_result" in st.session_state:

                st.divider()

                st.subheader("🔍 Detail Recovery Result")

                result = st.session_state.detail_result

                col1, col2 = st.columns(2)

                with col1:

                    st.image(
                        image_array,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:

                    st.image(
                        result,
                        caption="Recovered Image",
                        use_container_width=True
                    )

                output = io.BytesIO()

                Image.fromarray(result).save(
                    output,
                    format="PNG"
                )

                st.download_button(
                    "⬇️ Download Recovered Image",
                    data=output.getvalue(),
                    file_name="NEXORA_Detail_Recovered.png",
                    mime="image/png",
                    use_container_width=True,
                    key="download_detail"
                )

            # ==================================
            # SAVE HISTORY
            # ==================================

            st.divider()

            st.subheader("🗂️ Save Your Analysis")

            if st.button(
                "Save Analysis to History",
                use_container_width=True
            ):

                if st.session_state.get(
                    "history_saved_hash"
                ) == image_hash:

                    st.info(
                        "This image analysis is already saved."
                    )

                else:

                    save_history(
                        uploaded_file.name,
                        recommendation
                    )

                    st.session_state.history_saved_hash = image_hash

                    st.success(
                        "Analysis saved successfully!"
                    )

        except Exception as e:

            st.error(
                f"Something went wrong: {e}"
            )


# ==========================================
# 7. HISTORY PAGE
# ==========================================

elif page == "History":

    st.markdown(
        '<div class="main-title">Image History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Your saved image analysis records.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    # Remove records older than 48 hours
    delete_old_history()

    records = get_history()

    if records:

        df = pd.DataFrame(
            records,
            columns=[
                "ID",
                "Filename",
                "Recommendation",
                "Date"
            ]
        )

        st.metric(
            "Saved Analysis Records",
            len(records)
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Analysis records are automatically removed "
            "after 48 hours."
        )

    else:

        st.info(
            "No saved image analysis records yet."
        )

    if st.button("Refresh History"):

        st.rerun()


# ==========================================
# 8. SETTINGS PAGE
# ==========================================

elif page == "Settings":

    st.markdown(
        '<div class="main-title">Settings</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'NEXORA application information and preferences.'
        '</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Application Information")

    st.write("**Application:** NEXORA Smart Image Lab")

    st.write("**Version:** 1.0")

    st.write("**Platform:** Python + Streamlit")

    st.write("**Image Processing:** OpenCV + NumPy + Pillow")

    st.write("**Database:** SQLite")

    st.divider()

    st.subheader("Supported Image Formats")

    st.write("JPG, JPEG, PNG and WEBP")

    st.divider()

    st.subheader("About NEXORA")

    st.write(
        "NEXORA is an AI-based smart image enhancement "
        "and processing platform developed as a BSCS "
        "Final Year Project."
    )

    st.divider()

    st.caption(
        "NEXORA SMART IMAGE LAB | Developed as a BSCS Final Year Project"
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown("""
<div style="
    text-align:center;
    padding:25px 0;
    color:#8492AD;
    font-size:12px;
">
    ✨ NEXORA SMART IMAGE LAB<br>
    AI-Based Smart Image Enhancement & Processing Platform<br>
    Developed as a BSCS Final Year Project
</div>
""", unsafe_allow_html=True)