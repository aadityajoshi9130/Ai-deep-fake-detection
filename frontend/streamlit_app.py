"""DeepGuard AI - Streamlit Cyber-Forensics Web Application."""

import json
import os
import tempfile
import time
from typing import Any, Dict, Optional
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# Import DeepGuard AI core services
from preprocessing.image import ImagePreprocessor
from preprocessing.video import VideoPreprocessor
from backend.services.image_service import ImageAnalysisService
from backend.services.video_service import VideoAnalysisService
from samples.sample_generator import (
    generate_sample_authentic_image,
    generate_sample_synthetic_image,
    generate_sample_video,
)

# Page configuration
st.set_page_config(
    page_title="DeepGuard AI | Tri-View Deepfake Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Figma-Aligned CSS
st.markdown("""
<style>
    /* Dark cyber-forensics theme */
    .stApp {
        background-color: #0c1017;
        color: #f8fafc;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    /* Clean Figma headers */
    .brand-tag {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #64748b;
    }
    
    .brand-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }
    
    .brand-subtitle {
        color: #94a3b8;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    
    /* Figma cards */
    .forensic-card {
        background: #11161f;
        border: 1px solid #1a2332;
        border-radius: 16px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    .verdict-fake {
        background: #11161f;
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 16px;
        padding: 1.75rem;
    }

    .verdict-real {
        background: #11161f;
        border: 1px solid rgba(25, 211, 181, 0.4);
        border-radius: 16px;
        padding: 1.75rem;
    }

    .verdict-inconclusive {
        background: #11161f;
        border: 1px solid rgba(245, 158, 11, 0.4);
        border-radius: 16px;
        padding: 1.75rem;
    }

    .verdict-heading {
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.3rem;
    }

    .verdict-sub {
        font-size: 1.05rem;
        color: #cbd5e1;
    }

    .stream-pill {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_services():
    """Cache service instances to avoid reloading models on each rerun."""
    return ImageAnalysisService(), VideoAnalysisService()


image_service, video_service = get_services()

# App Header
col_header, col_status = st.columns([3, 1])
with col_header:
    st.markdown('<div class="brand-tag">DEEPGUARD AI FORENSIC LAB</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-title">DeepGuard AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-subtitle">Tri-View Evidence Fusion (Spatial + Temporal + Frequency) • Prediction Stability Verification</div>', unsafe_allow_html=True)

with col_status:
    st.markdown("""
    <div style="text-align: right; padding-top: 15px;">
        <span style="background: rgba(25, 211, 181, 0.12); color: #2dd4bf; border: 1px solid rgba(25, 211, 181, 0.3); padding: 5px 14px; border-radius: 9999px; font-size: 0.85rem; font-weight: 600;">
            ● Tri-View Engine Active
        </span>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# Sidebar: Controls & Presets
with st.sidebar:
    st.markdown("### 🎛️ Media Control Center")
    st.caption("Upload images/videos or load seminar test fixtures:")

    preset_choice = st.radio(
        "Choose Source:",
        ["Upload File", "Preset: Authentic Portrait", "Preset: Synthetic Deepfake", "Preset: Manipulated Video"],
        index=0,
    )

    st.markdown("---")
    st.markdown("### 🔬 Detection Parameters")
    st.caption("Calibrated Fusion Weights (PRD Sec. 12)")
    w_spatial = st.slider("Spatial Weight", 0.0, 1.0, 0.40, 0.05)
    w_temporal = st.slider("Temporal Weight (Video)", 0.0, 1.0, 0.35, 0.05)
    w_frequency = st.slider("Frequency Weight", 0.0, 1.0, 0.25, 0.05)

    st.markdown("---")
    st.markdown("### 📌 Academic Seminar Info")
    st.markdown("""
    **Core Innovation:**  
    Tri-View Evidence Fusion + Explainable Heatmaps + Perturbation Stability Testing.  
    **Principle:**  
    Returns *"Possibly Fake — 87% confidence"* with evidence, not misleading absolutes.
    """)

# Media Acquisition
target_file_path: Optional[str] = None
media_type: str = "image"
is_temp_file = False

if preset_choice == "Upload File":
    uploaded_file = st.file_uploader(
        "Upload image or video for deepfake analysis:",
        type=["jpg", "jpeg", "png", "webp", "mp4", "mov", "avi", "mkv"],
        help="Supported formats: JPG, PNG, WEBP, MP4, MOV, AVI, MKV",
    )
    if uploaded_file is not None:
        file_ext = os.path.splitext(uploaded_file.name)[1].lower()
        media_type = "video" if file_ext in [".mp4", ".mov", ".avi", ".mkv"] else "image"

        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
            tmp.write(uploaded_file.read())
            target_file_path = tmp.name
            is_temp_file = True

elif preset_choice == "Preset: Authentic Portrait":
    target_file_path = generate_sample_authentic_image()
    media_type = "image"
    st.info("Loaded authentic portrait test fixture (natural skin grain & continuous 1/f spectral slope).")

elif preset_choice == "Preset: Synthetic Deepfake":
    target_file_path = generate_sample_synthetic_image()
    media_type = "image"
    st.warning("Loaded synthetic deepfake test fixture (boundary seams, plastic skin & frequency grid spikes).")

elif preset_choice == "Preset: Manipulated Video":
    target_file_path = generate_sample_video()
    media_type = "video"
    st.warning("Loaded multi-frame video fixture (intermittent inter-frame motion jitter on frames 14-18).")

# Main Execution Flow
if target_file_path and os.path.exists(target_file_path):
    col_preview, col_action = st.columns([1, 2])

    with col_preview:
        st.markdown("#### Input Media Preview")
        if media_type == "image":
            preview_img = Image.open(target_file_path)
            st.image(preview_img, caption="Input Media", use_container_width=True)
        else:
            st.video(target_file_path)

    with col_action:
        st.markdown("#### Forensic Inspection Trigger")
        st.write(f"**Target File:** `{os.path.basename(target_file_path)}`")
        st.write(f"**Detected Type:** `{media_type.upper()}`")
        analyze_btn = st.button("🚀 Run DeepGuard Tri-View Forensics", type="primary", use_container_width=True)

    if analyze_btn:
        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_ui_progress(pct: int, msg: str):
            progress_bar.progress(pct)
            status_text.markdown(f"**Step {pct}%:** {msg}")

        try:
            start_time = time.time()
            if media_type == "image":
                update_ui_progress(10, "Validating image integrity and color channels...")
                image_rgb = ImagePreprocessor.load_image_rgb(target_file_path)
                update_ui_progress(30, "Detecting face and standardizing alignment (224x224)...")
                time.sleep(0.1)
                update_ui_progress(50, "Executing Spatial stream (boundary seam & texture analysis)...")
                time.sleep(0.1)
                update_ui_progress(70, "Executing Frequency stream (2D FFT power spectrum & radial decay)...")
                time.sleep(0.1)
                update_ui_progress(85, "Synthesizing Tri-View Feature Fusion...")
                results = image_service.analyze_image(
                    image_rgb=image_rgb,
                    job_id="demo_img",
                    media_name=os.path.basename(target_file_path),
                )
                update_ui_progress(100, "Analysis complete!")
            else:
                results = video_service.analyze_video(
                    video_path=target_file_path,
                    job_id="demo_vid",
                    progress_callback=update_ui_progress,
                )

            elapsed = round(time.time() - start_time, 2)
            progress_bar.empty()
            status_text.empty()

            st.success(f"Forensic analysis completed in {elapsed}s.")

            # -------------------------------------------------------------
            # 1. Executive Verdict Banner & 3-Class Decision Hierarchy
            # -------------------------------------------------------------
            pred = results["prediction"]
            label = results["label"]
            raw_score = results.get("raw_score")
            if raw_score is None:
                raw_score = results.get("analysis", {}).get("composite")
            raw_score_display = f"{raw_score:.3f}" if isinstance(raw_score, (int, float)) else "N/A"
            cal_conf = results.get("calibrated_confidence")
            conf_status = results.get("confidence_status", "UNAVAILABLE — MODEL UNCALIBRATED (RAW MODEL SCORE DISPLAYED)")
            category = results.get("decision_category", "NON-AUTHENTIC" if label == "fake" else ("AUTHENTIC" if label == "real" else "INCONCLUSIVE"))
            sub_category = results.get("sub_category")

            if label == "fake":
                card_class = "verdict-fake"
                color_hex = "#ef4444"
                icon = "⚠️"
                badge_bg = "rgba(239, 68, 68, 0.2)"
            elif label == "real":
                card_class = "verdict-real"
                color_hex = "#10b981"
                icon = "✅"
                badge_bg = "rgba(16, 185, 129, 0.2)"
            else:
                card_class = "verdict-inconclusive"
                color_hex = "#f59e0b"
                icon = "❓"
                badge_bg = "rgba(245, 158, 11, 0.2)"

            # Sub-category badge HTML if available
            sub_cat_badge = ""
            if sub_category:
                sub_cat_badge = f"""
                <div style="margin-top: 8px;">
                    <span style="background: rgba(147, 51, 234, 0.25); color: #c084fc; border: 1px solid #a855f7; padding: 4px 12px; border-radius: 9999px; font-size: 0.85rem; font-weight: 700; text-transform: uppercase;">
                        Sub-Classification: {sub_category}
                    </span>
                </div>
                """

            face_meta = results.get("face_metadata", {})
            face_detector_tag = face_meta.get("detector_used", "Central ROI Fallback" if results.get("evidence", {}).get("is_fallback_face") else "OpenCV Haar")
            alignment_tag = face_meta.get("alignment_status", "Standard")
            tilt_angle = face_meta.get("tilt_angle", 0.0)

            st.markdown(f"""
            <div class="{card_class}">
                <div style="font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; margin-bottom: 4px;">
                    Primary Decision Category
                </div>
                <div class="verdict-heading" style="color: {color_hex};">
                    {icon} {category}
                </div>
                {sub_cat_badge}
                <div class="verdict-sub" style="margin-top: 10px;">
                    Raw Fusion Anomaly Score: <strong>{raw_score_display}</strong> / 1.000
                </div>
                <div style="margin-top: 6px; font-size: 0.82rem; color: #cbd5e1; background: rgba(0, 0, 0, 0.25); display: inline-block; padding: 4px 12px; border-radius: 6px; border: 1px dashed rgba(255, 255, 255, 0.2);">
                    ⚠️ Calibration Status: <em>{conf_status}</em>
                </div>
                <p style="margin-top: 12px; font-size: 0.95rem; color: #94a3b8;">
                    {results['summary_explanation']}
                </p>
                <div style="margin-top: 10px; font-size: 0.78rem; color: #64748b;">
                    Face Preprocessing: <code>{face_detector_tag}</code> • Alignment: <code>{alignment_tag}</code> (tilt: {tilt_angle:.1f}°)
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.write("")

            # -------------------------------------------------------------
            # 2. Tri-View Stream Breakdown Cards
            # -------------------------------------------------------------
            st.markdown("### 🔬 Tri-View Forensic Stream Breakdown")
            c1, c2, c3 = st.columns(3)

            analysis = results["analysis"]
            spatial_score = analysis.get("spatial")
            frequency_score = analysis.get("frequency")
            spatial_pct = int(spatial_score * 100) if isinstance(spatial_score, (int, float)) else None
            freq_pct = int(frequency_score * 100) if isinstance(frequency_score, (int, float)) else None
            temporal_score = analysis.get("temporal")
            temporal_pct = int(temporal_score * 100) if isinstance(temporal_score, (int, float)) else None

            with c1:
                st.markdown("""
                <div class="forensic-card">
                    <h4>🔍 Spatial Stream</h4>
                    <p style="color: #94a3b8; font-size: 0.85rem;">Boundary seams, texture irregularity, facial blending.</p>
                </div>
                """, unsafe_allow_html=True)
                st.metric("Spatial Anomaly Score", f"{spatial_pct}%" if spatial_pct is not None else "N/A")
                if spatial_pct is not None:
                    st.progress(spatial_pct / 100.0)

            with c2:
                st.markdown("""
                <div class="forensic-card">
                    <h4>⚡ Frequency Stream (FFT)</h4>
                    <p style="color: #94a3b8; font-size: 0.85rem;">2D Fourier spectrum, radial power decay, synthetic grid.</p>
                </div>
                """, unsafe_allow_html=True)
                st.metric("Frequency Anomaly Score", f"{freq_pct}%" if freq_pct is not None else "N/A")
                if freq_pct is not None:
                    st.progress(freq_pct / 100.0)

            with c3:
                st.markdown("""
                <div class="forensic-card">
                    <h4>⏱️ Temporal Stream</h4>
                    <p style="color: #94a3b8; font-size: 0.85rem;">Inter-frame optical flow, motion jitter, identity drift.</p>
                </div>
                """, unsafe_allow_html=True)
                if temporal_pct is not None:
                    st.metric("Temporal Inconsistency", f"{temporal_pct}%")
                    st.progress(temporal_pct / 100.0)
                else:
                    st.metric("Temporal Inconsistency", "N/A")
                    st.caption("Temporal modeling activates on multi-frame video inputs.")

            # -------------------------------------------------------------
            # 3. Visual Explainability & Evidence Inspector
            # -------------------------------------------------------------
            st.markdown("### 🧭 Visual Explainability & Forensic Evidence")

            tabs = st.tabs(["Visual Heatmap & FFT Spectrum", "Suspicious Timeline & Ranking", "Perturbation Stability Check", "Audit Findings"])

            with tabs[0]:
                image_assets = results.get("vis_assets", {})
                if media_type == "image" and image_assets.get("boxed_image") is not None:
                    v_col1, v_col2, v_col3 = st.columns(3)
                    with v_col1:
                        st.markdown("**Face Detection & Boundary**")
                        st.image(image_assets["boxed_image"], caption="Standardized Alignment", use_container_width=True)
                    with v_col2:
                        st.markdown("**Spatial Anomaly Heatmap**")
                        st.image(image_assets["heatmap_crop"], caption="Jet Colormap Overlaid (Red = High Artifact)", use_container_width=True)
                    with v_col3:
                        st.markdown("**2D FFT Magnitude Spectrum**")
                        st.image(image_assets["magnitude_spectrum"], caption="Log-Power Frequency Spectrum (dB)", use_container_width=True)

                    if "radial_profile" in image_assets:
                        st.markdown("##### Azimuthal Radial Power Spectrum (1D Profile)")
                        st.line_chart(pd.DataFrame({"Radial Frequency Power (dB)": image_assets["radial_profile"]}))

                elif media_type == "video" and "vis_assets" in results:
                    st.markdown("**Peak Suspicious Frame Heatmap**")
                    if results["vis_assets"]["top_heatmap"] is not None:
                        st.image(results["vis_assets"]["top_heatmap"], caption="Anomaly Heatmap on Peak Suspicious Frame", width=360)

            with tabs[1]:
                if media_type == "video":
                    st.markdown("#### Frame-by-Frame Anomaly Timeline")
                    timeline_df = pd.DataFrame(results["evidence"]["timeline"])
                    if not timeline_df.empty:
                        st.line_chart(
                            timeline_df.set_index("timestamp_sec")[["composite_score", "spatial_score", "temporal_jitter", "frequency_score"]]
                        )

                    st.markdown("#### Top Suspicious Frames Ranking (PRD Sec. 37)")
                    susp_frames = results["vis_assets"]["suspicious_frames_objs"]
                    s_cols = st.columns(min(3, len(susp_frames)))
                    for idx, sf in enumerate(susp_frames[:3]):
                        with s_cols[idx]:
                            st.markdown(f"**Rank #{sf.rank} — Frame #{sf.frame_index} (t={sf.timestamp_sec}s)**")
                            if sf.heatmap_overlay is not None:
                                st.image(sf.heatmap_overlay, caption=f"Anomaly: {round(sf.composite_score * 100, 1)}%", use_container_width=True)
                            elif sf.face_crop is not None:
                                st.image(sf.face_crop, caption=f"Score: {round(sf.composite_score * 100, 1)}%", use_container_width=True)
                            st.caption(f"**Trigger:** {sf.reason}")
                else:
                    st.info("Video frame timeline and ranking activates when analyzing multi-frame video clips.")

            with tabs[2]:
                st.markdown("#### Perturbation Prediction Stability Verification (PRD Sec. 16)")
                stability = results["stability"]
                stat_col1, stat_col2 = st.columns([1, 2])

                with stat_col1:
                    status_str = stability.get("status", "NOT AVAILABLE")
                    if status_str == "STABLE":
                        st.success(f"STATUS: {status_str}")
                    elif status_str == "MODERATELY STABLE":
                        st.warning(f"STATUS: {status_str}")
                    elif status_str == "UNSTABLE":
                        st.error(f"STATUS: {status_str}")
                    else:
                        st.info(f"STATUS: {status_str}")

                    max_delta = stability.get("max_delta")
                    score_variance = stability.get("score_variance")
                    st.write(f"**Max Score Delta:** `{round(max_delta * 100, 1)}%`" if isinstance(max_delta, (int, float)) else "**Max Score Delta:** `N/A`")
                    st.write(f"**Score Variance:** `{score_variance}`" if isinstance(score_variance, (int, float)) else "**Score Variance:** `N/A`")

                with stat_col2:
                    st.info(f"**Forensic Note:** {stability['recommendation']}")

                st.markdown("##### Multi-Scale Perturbation Breakdown")
                variants = stability.get("variants", [])
                if variants:
                    var_df = pd.DataFrame(variants)
                    st.dataframe(var_df, use_container_width=True)
                else:
                    st.caption("No stability variants were available.")

            with tabs[3]:
                st.markdown("#### Forensic Key Findings")
                for finding in results["evidence"]["key_findings"]:
                    st.markdown(f"- 📌 {finding}")

            # -------------------------------------------------------------
            # 4. Report Download
            # -------------------------------------------------------------
            st.divider()
            st.markdown("### 📄 Export Forensic Audit Report")
            clean_export = {k: v for k, v in results.items() if k != "vis_assets"}
            report_str = json.dumps(clean_export, indent=2)

            st.download_button(
                label="📥 Download JSON Forensic Audit Report",
                data=report_str,
                file_name=f"DeepGuard_Audit_{results['job_id']}.json",
                mime="application/json",
                use_container_width=True,
            )

        except Exception as e:
            st.error(f"Analysis error: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

        finally:
            if is_temp_file and target_file_path and os.path.exists(target_file_path):
                try:
                    os.remove(target_file_path)
                except Exception:
                    pass
else:
    st.info("👈 Please select a test preset from the sidebar or upload an image/video to begin.")
