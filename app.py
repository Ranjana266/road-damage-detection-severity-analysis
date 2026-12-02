"""Streamlit Web Application: Road Damage Detection and Severity Analysis.

Classical Digital Image Processing (no deep learning, no external APIs).
Provides photo and video analysis, transparent physical measurements, multi-frame
tracking deduplication, downloadable reports, and prominent scientific disclaimers.
"""

import os
import io
import cv2
import numpy as np
from PIL import Image
import streamlit as st
import matplotlib.pyplot as plt

import config
from modules.validators import validate_image_file, validate_video_file, safe_remove_temp_file
from modules.image_processor import process_photo
from modules.video_processor import process_video
from modules.visualization import (
    plot_severity_distribution,
    plot_frame_detection_timeline,
    create_pipeline_stages_grid,
)
from modules.report import generate_txt_report, generate_csv_report, generate_json_report

# ==============================================================================
# STREAMLIT PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Road Damage Detection & Severity Analysis",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for high-contrast, clean professional layout
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #f0f6fc;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #8b949e;
        margin-bottom: 1.2rem;
    }
    .disclaimer-box {
        background-color: #2b1d0c;
        border-left: 5px solid #d29922;
        padding: 12px 16px;
        border-radius: 4px;
        margin-bottom: 20px;
        color: #e6edf3;
        font-size: 0.92rem;
    }
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 14px 18px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.9rem;
        font-weight: 700;
        color: #58a6ff;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# HEADER & ETHICAL HONESTY BANNER
# ==============================================================================
st.markdown('<div class="main-title">🛣️ Road Damage Detection & Severity Analysis</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Classical Digital Image Processing (DIP) Pipeline | Pure OpenCV & NumPy | '
    'Deterministic Mathematical Scoring | No Deep Learning</div>',
    unsafe_allow_html=True,
)

# Mandatory scientific disclaimer
st.markdown(
    f'<div class="disclaimer-box">⚠️ <b>MANDATORY SCIENTIFIC DISCLAIMER:</b> {config.DISCLAIMER_TEXT}</div>',
    unsafe_allow_html=True,
)


# ==============================================================================
# SIDEBAR CONTROLS & SETTINGS
# ==============================================================================
st.sidebar.header("⚙️ Processing Settings")

# 1. Image Resize Width
target_width = st.sidebar.slider(
    "Target Analysis Width (px)",
    min_value=config.MIN_RESIZE_WIDTH,
    max_value=config.MAX_RESIZE_WIDTH,
    value=config.DEFAULT_IMAGE_RESIZE_WIDTH,
    step=50,
    help="Images are resized to this width preserving aspect ratio for consistent spatial filtering.",
)

# 2. Sensitivity Preset
sensitivity_name = st.sidebar.selectbox(
    "Detection Sensitivity Preset",
    options=list(config.SENSITIVITY_PRESETS.keys()),
    index=0,
    help=(
        "Balanced: Standard contrast & edge thresholds.\n"
        "High Sensitivity: Detects subtle fractures, higher risk of false positives.\n"
        "Conservative: Stricter contrast & solidity criteria, fewer false detections."
    ),
)

# 3. Video Frame Skip
frame_skip = st.sidebar.slider(
    "Video Frame Sampling Rate",
    min_value=1,
    max_value=8,
    value=2,
    help="Process 1 out of every N frames. Value of 2 processes alternate frames, speeding up video analysis by ~2x.",
)

# 4. Optional Real-World Scale Calibration
st.sidebar.markdown("---")
st.sidebar.subheader("📏 Scale Calibration (Optional)")
enable_scale = st.sidebar.checkbox(
    "Enable Real-World Scale",
    value=False,
    help="Convert pixel measurements into approximate real-world centimeters. Requires known ground calibration.",
)

cm_per_pixel = None
if enable_scale:
    cm_per_pixel = st.sidebar.number_input(
        "Centimeters per pixel (cm/px)",
        min_value=0.001,
        max_value=10.0,
        value=0.10,
        step=0.01,
        format="%.3f",
    )
    st.sidebar.caption(
        "ℹ️ *Note: Real-world sizes are strictly approximate. Calibration depends on camera tilt, "
        "distance to road, and lens distortion.*"
    )

# 5. Quick Sample Data Loaders
st.sidebar.markdown("---")
st.sidebar.subheader("🧪 Built-in Test Media")
st.sidebar.caption("Load synthetic test assets without uploading external files:")
sample_choice = st.sidebar.radio(
    "Select Sample Asset:",
    options=["None", "Sample Pothole (JPG)", "Sample Crack (JPG)", "Sample Combined (PNG)", "Sample Video Clip (MP4)"],
    index=0,
)


# ==============================================================================
# MAIN NAVIGATION TABS
# ==============================================================================
tab_photo, tab_video, tab_methodology = st.tabs([
    "📷 Photo Analysis",
    "🎥 Video Analysis",
    "🔬 Methodology & Formulas",
])


# ==============================================================================
# TAB 1: PHOTO ANALYSIS
# ==============================================================================
with tab_photo:
    st.subheader("Still Photograph & Live Camera Inspection")
    st.write(
        "Upload a road surface photograph or capture a live frame directly using your device camera "
        "to extract candidate potholes and cracks, calculate physical shape parameters, and estimate relative surface severity."
    )

    input_mode = st.radio(
        "Select Image Input Method:",
        ["📁 Upload File", "📷 Live Camera Snapshot", "🧪 Built-in Test Sample"],
        horizontal=True,
        key="photo_input_mode",
    )

    photo_col1, photo_col2 = st.columns([2, 1])
    uploaded_photo = None
    photo_bytes = None
    photo_name = ""

    if input_mode == "📁 Upload File":
        with photo_col1:
            uploaded_photo = st.file_uploader(
                "Choose a road photo file:",
                type=["jpg", "jpeg", "png"],
                key="photo_uploader",
            )
            if uploaded_photo is not None:
                photo_bytes = uploaded_photo.getvalue()
                photo_name = uploaded_photo.name

    elif input_mode == "📷 Live Camera Snapshot":
        with photo_col1:
            cam_shot = st.camera_input("Capture live road photograph with your camera:", key="live_cam_input")
            if cam_shot is not None:
                photo_bytes = cam_shot.getvalue()
                photo_name = f"live_camera_{cam_shot.name if hasattr(cam_shot, 'name') else 'snap.jpg'}"

    elif input_mode == "🧪 Built-in Test Sample":
        with photo_col1:
            selected_s = st.selectbox(
                "Select Test Sample:",
                ["Sample Combined (PNG)", "Sample Pothole (JPG)", "Sample Crack (JPG)"],
            )
            sample_map = {
                "Sample Pothole (JPG)": "sample_data/sample_pothole.jpg",
                "Sample Crack (JPG)": "sample_data/sample_crack.jpg",
                "Sample Combined (PNG)": "sample_data/sample_combined.png",
            }
            s_path = sample_map[selected_s]
            if os.path.exists(s_path):
                with open(s_path, "rb") as f:
                    photo_bytes = f.read()
                photo_name = os.path.basename(s_path)
                st.info(f"Loaded built-in test sample: `{photo_name}` ({len(photo_bytes)/1024:.1f} KB)")

    if uploaded_photo is not None:
        photo_bytes = uploaded_photo.getvalue()
        photo_name = uploaded_photo.name

    analyze_photo_btn = st.button("🚀 Analyze Photograph", type="primary", disabled=(photo_bytes is None))

    if photo_bytes is not None and analyze_photo_btn:
        # 1. Validation & Error Handling
        validation_res, decoded_img = validate_image_file(photo_bytes, photo_name)

        if not validation_res.is_valid:
            st.error(f"❌ Validation Failed: {validation_res.error_message}")
        else:
            with st.spinner("Processing image through Digital Image Processing pipeline..."):
                try:
                    results = process_photo(
                        image=decoded_img,
                        file_name=photo_name,
                        file_size_bytes=len(photo_bytes),
                        target_width=target_width,
                        sensitivity_name=sensitivity_name,
                        cm_per_pixel=cm_per_pixel if enable_scale else None,
                    )
                    st.session_state["photo_results"] = results
                    st.success(f"Analysis completed in {results['processing_time_sec']} seconds!")
                except Exception as exc:
                    st.error(f"An unexpected error occurred during image processing: {str(exc)}")

    # Display Photo Results
    if "photo_results" in st.session_state:
        res = st.session_state["photo_results"]

        # Summary Metric Cards
        st.markdown("---")
        st.markdown("### 📊 Inspection Summary")

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("Total Candidates", res["total_candidates_count"])
        with m2:
            st.metric("Candidate Potholes", res["candidate_potholes_count"])
        with m3:
            st.metric("Candidate Cracks", res["candidate_cracks_count"])
        with m4:
            st.metric("Damage Index (RSDI)", f"{res['road_surface_damage_index']:.1f} / 100")
        with m5:
            st.metric("Surface Condition", res["rsdi_status"].split(" ")[0])

        # Side-by-side Visual Inspection
        st.markdown("---")
        st.markdown("### 🖼️ Visual Comparison")
        img_col1, img_col2 = st.columns(2)

        with img_col1:
            st.markdown("**Original Image (Resized)**")
            orig_rgb = cv2.cvtColor(res["original_resized_bgr"], cv2.COLOR_BGR2RGB)
            st.image(orig_rgb, use_container_width=True)

        with img_col2:
            st.markdown("**Annotated Candidates (Color: Type, Border: Severity)**")
            annotated_rgb = cv2.cvtColor(res["annotated_bgr"], cv2.COLOR_BGR2RGB)
            st.image(annotated_rgb, use_container_width=True)
            st.caption("🟠 Orange: Candidate Pothole | 🔵 Cyan: Candidate Crack | 🟢 Green: Low | 🟠 Amber: Mod | 🔴 Red: High")

        # Detailed breakdown tabs
        st.markdown("---")
        sub_tab1, sub_tab2, sub_tab3 = st.tabs([
            "📋 Candidate Region Measurements",
            "📈 Severity Distribution Chart",
            "🔬 DIP Pipeline Diagnostic Stages",
        ])

        with sub_tab1:
            regions = res["candidate_regions"]
            if not regions:
                st.info("No candidate damage regions were identified under the current sensitivity thresholds.")
            else:
                table_rows = []
                for r in regions:
                    row = {
                        "ID": f"#{r.id}",
                        "Candidate Type": "Pothole" if r.damage_type == "candidate_pothole" else "Crack",
                        "Area (px)": f"{r.area_px:.0f}",
                        "Solidity": f"{r.solidity:.2f}",
                        "Circularity": f"{r.circularity:.2f}",
                        "Aspect Ratio": f"{r.aspect_ratio:.2f}",
                        "Contrast vs Road": f"{r.intensity_contrast:+.1f}",
                        "Estimated Severity": f"{r.severity_score:.1f} ({r.severity_level})",
                        "Confidence": r.confidence,
                        "Reason": r.confidence_reason,
                    }
                    if enable_scale and r.approx_real_area_cm2 is not None:
                        row["Area (~cm²)"] = r.approx_real_area_cm2
                        if r.approx_real_length_cm:
                            row["Length (~cm)"] = r.approx_real_length_cm
                        if r.approx_real_width_mm:
                            row["Width (~mm)"] = r.approx_real_width_mm
                    table_rows.append(row)

                st.dataframe(table_rows, use_container_width=True)
                if enable_scale:
                    st.caption("⚠️ Real-world measurements (~cm, ~mm) are approximate and depend on user-supplied scale.")

        with sub_tab2:
            s_dist = res["severity_distribution"]
            fig_sev = plot_severity_distribution(
                low_count=s_dist["Low"],
                mod_count=s_dist["Moderate"],
                high_count=s_dist["High"],
                title="Candidate Severity Level Distribution",
            )
            st.pyplot(fig_sev)
            plt.close(fig_sev)

        with sub_tab3:
            st.markdown("Intermediate stages computed during deterministic processing:")
            fig_stages = create_pipeline_stages_grid(res["preprocessed_stages"])
            st.pyplot(fig_stages)
            plt.close(fig_stages)

        # Downloadable Reports Section
        st.markdown("---")
        st.markdown("### 📥 Download Inspection Reports")
        rep_col1, rep_col2, rep_col3, rep_col4 = st.columns(4)

        # 1. Annotated Image
        with rep_col1:
            is_success, buffer = cv2.imencode(".png", res["annotated_bgr"])
            if is_success:
                st.download_button(
                    label="📷 Download Annotated Image",
                    data=buffer.tobytes(),
                    file_name=f"annotated_{res['file_name']}.png",
                    mime="image/png",
                )

        # 2. Text Report
        with rep_col2:
            txt_report = generate_txt_report(res, is_video=False)
            st.download_button(
                label="📄 Download Technical Report (TXT)",
                data=txt_report,
                file_name=f"report_{res['file_name']}.txt",
                mime="text/plain",
            )

        # 3. CSV Tabular Report
        with rep_col3:
            csv_report = generate_csv_report(res, is_video=False)
            st.download_button(
                label="📊 Download Measurements (CSV)",
                data=csv_report,
                file_name=f"measurements_{res['file_name']}.csv",
                mime="text/csv",
            )

        # 4. JSON Report
        with rep_col4:
            json_report = generate_json_report(res, is_video=False)
            st.download_button(
                label="💾 Download Structured (JSON)",
                data=json_report,
                file_name=f"data_{res['file_name']}.json",
                mime="application/json",
            )


# ==============================================================================
# TAB 2: VIDEO ANALYSIS
# ==============================================================================
with tab_video:
    st.subheader("Video Sequence Inspection & Multi-Object Tracking")
    st.write(
        "Upload a road video clip (MP4, AVI, MOV) to track candidate damage across frames, "
        "eliminate double-counting via IoU/centroid tracking, and generate an annotated video."
    )

    vid_col1, vid_col2 = st.columns([2, 1])

    uploaded_video = None
    video_bytes = None
    video_name = ""

    with vid_col1:
        uploaded_video = st.file_uploader(
            "Choose a road video file:",
            type=["mp4", "avi", "mov"],
            key="video_uploader",
        )

    # Check if sample video was selected from sidebar
    if not uploaded_video and sample_choice == "Sample Video Clip (MP4)":
        sample_vid_path = "sample_data/sample_road_clip.mp4"
        if os.path.exists(sample_vid_path):
            with open(sample_vid_path, "rb") as f:
                video_bytes = f.read()
            video_name = os.path.basename(sample_vid_path)
            st.info(f"Loaded built-in test sample: `{video_name}` ({len(video_bytes)/1024:.1f} KB)")

    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        video_name = uploaded_video.name

    analyze_vid_btn = st.button("🚀 Analyze Video Stream", type="primary", disabled=(video_bytes is None))

    if video_bytes is not None and analyze_vid_btn:
        # Validate video integrity
        valid_res, temp_input_path = validate_video_file(video_bytes, video_name)

        if not valid_res.is_valid:
            st.error(f"❌ Video Validation Failed: {valid_res.error_message}")
        else:
            prog_bar = st.progress(0.0)
            status_text = st.empty()

            def update_progress(ratio: float, msg: str):
                prog_bar.progress(min(1.0, max(0.0, ratio)))
                status_text.text(msg)

            try:
                with st.spinner("Analyzing video frames and tracking candidate defects..."):
                    v_results = process_video(
                        video_path=temp_input_path,
                        file_name=video_name,
                        file_size_bytes=len(video_bytes),
                        target_width=target_width,
                        frame_skip=frame_skip,
                        sensitivity_name=sensitivity_name,
                        cm_per_pixel=cm_per_pixel if enable_scale else None,
                        progress_callback=update_progress,
                    )
                    st.session_state["video_results"] = v_results
                    prog_bar.progress(1.0)
                    status_text.text(f"Processing complete in {v_results['processing_time_sec']}s!")
            except Exception as exc:
                st.error(f"An error occurred during video processing: {str(exc)}")
            finally:
                safe_remove_temp_file(temp_input_path)

    # Display Video Results
    if "video_results" in st.session_state:
        vres = st.session_state["video_results"]

        st.markdown("---")
        st.markdown("### 📊 Video Inspection Summary")

        vm1, vm2, vm3, vm4, vm5 = st.columns(5)
        with vm1:
            st.metric("Total Frames", vres["total_video_frames"])
        with vm2:
            st.metric("Frames Analyzed", f"{vres['frames_analyzed']} (skip: {vres['frame_skip']})")
        with vm3:
            st.metric("Raw Detections", vres["total_raw_detections"])
        with vm4:
            st.metric("Unique Tracked Defect", vres["unique_tracked_count"])
        with vm5:
            st.metric("Video Damage Index", f"{vres['road_surface_damage_index']:.1f} / 100")

        # Deduplication explanation note
        st.info(f"💡 **Tracking Deduplication Logic:** {vres['tracking_explanation']}")

        # Video Player and Download
        st.markdown("---")
        st.markdown("### 🎬 Processed Video Output")

        out_path = vres.get("output_video_path")
        if out_path and os.path.exists(out_path):
            with open(out_path, "rb") as vf:
                out_bytes = vf.read()

            codec_used = vres.get("codec_used", "mp4v")
            is_playable = vres.get("is_browser_playable", False)

            if is_playable:
                st.video(out_bytes)
            else:
                st.warning(
                    f"⚠️ Output encoded with `{codec_used}` codec. Web browsers natively require H.264/avc1 "
                    "for inline playback. If your browser displays a black screen or unsupported codec icon, "
                    "please download the video below to play smoothly in VLC, Windows Media Player, or QuickTime."
                )
                try:
                    # Attempt rendering in case browser supports it
                    st.video(out_bytes)
                except Exception:
                    pass

            st.download_button(
                label="📥 Download Annotated Video (.mp4)",
                data=out_bytes,
                file_name=f"tracked_{vres['file_name']}.mp4",
                mime="video/mp4",
            )

        # Video Detail Tabs
        st.markdown("---")
        vtab1, vtab2, vtab3 = st.tabs([
            "🎯 Unique Tracked Defects",
            "📈 Frame-by-Frame Detection Timeline",
            "📋 Frame Detections Log",
        ])

        with vtab1:
            tracks = vres.get("unique_tracks", [])
            if not tracks:
                st.info("No unique road damage candidates tracked across video frames.")
            else:
                track_rows = []
                for t in tracks:
                    row = {
                        "Track ID": f"T{t.track_id}",
                        "Candidate Type": "Pothole" if t.damage_type == "candidate_pothole" else "Crack",
                        "Frames Observed": f"{t.total_observations} (Frames {t.first_frame}–{t.last_frame})",
                        "Median Severity": f"{t.median_severity_score:.1f}",
                        "Max Severity": f"{t.max_severity_score:.1f}",
                        "Severity Level": t.severity_level,
                        "Confidence": t.confidence,
                    }
                    if enable_scale and t.approx_real_area_cm2:
                        row["Approx Area (~cm²)"] = t.approx_real_area_cm2
                        if t.approx_real_length_cm:
                            row["Approx Length (~cm)"] = t.approx_real_length_cm
                    track_rows.append(row)

                st.dataframe(track_rows, use_container_width=True)

        with vtab2:
            frame_recs = vres.get("frame_records", [])
            if frame_recs:
                f_indices = [r["frame_idx"] for r in frame_recs]
                p_counts = [r["pothole_candidates"] for r in frame_recs]
                c_counts = [r["crack_candidates"] for r in frame_recs]

                fig_timeline = plot_frame_detection_timeline(f_indices, p_counts, c_counts)
                st.pyplot(fig_timeline)
                plt.close(fig_timeline)

        with vtab3:
            st.dataframe(vres.get("frame_records", []), use_container_width=True)

        # Video Reports
        st.markdown("---")
        st.markdown("### 📥 Download Video Inspection Reports")
        vrep1, vrep2, vrep3 = st.columns(3)

        with vrep1:
            v_txt = generate_txt_report(vres, is_video=True)
            st.download_button(
                label="📄 Download Video Report (TXT)",
                data=v_txt,
                file_name=f"video_report_{vres['file_name']}.txt",
                mime="text/plain",
            )

        with vrep2:
            v_csv = generate_csv_report(vres, is_video=True)
            st.download_button(
                label="📊 Download Video Data (CSV)",
                data=v_csv,
                file_name=f"video_tracks_{vres['file_name']}.csv",
                mime="text/csv",
            )

        with vrep3:
            v_json = generate_json_report(vres, is_video=True)
            st.download_button(
                label="💾 Download Video Data (JSON)",
                data=v_json,
                file_name=f"video_data_{vres['file_name']}.json",
                mime="application/json",
            )


# ==============================================================================
# TAB 3: METHODOLOGY, FORMULAS & HONESTY
# ==============================================================================
with tab_methodology:
    st.subheader("🔬 Digital Image Processing Pipeline & Mathematical Severity Model")

    st.markdown("""
### 1. Fundamental Principles
This system is constructed exclusively upon **deterministic Digital Image Processing (DIP)** algorithms.
No deep learning, neural networks, pre-trained weights, or external cloud APIs are used.

### 2. Multi-Stage DIP Pipeline
1. **Resolution Normalization**: Standardizes width preserving aspect ratio.
2. **Grayscale Conversion**: Reduces 3-channel color data to 8-bit luminance intensity.
3. **Gaussian Smoothing & Bilateral Filtering**: Attenuates sensor noise while preserving sharp crack boundary gradients.
4. **Contrast Limited Adaptive Histogram Equalization (CLAHE)**: Amplifies localized contrast under overcast or uneven pavement lighting.
5. **Canny Multi-Stage Edge Detection**: Pinpoints intensity gradient discontinuities using hysteresis thresholds.
6. **Adaptive Binarization & Morphology**: Isolates dark depressions and closes small aggregate gravel reflections.
7. **Contour Extraction & Shape Analysis**: Computes Area, Perimeter, Convex Hull, Solidity, Circularity, Extent, and Aspect Ratio.

---

### 3. Classification Criteria
- **Candidate Pothole**:
  $$\\text{Solidity} \\ge 0.58, \\quad \\text{Circularity} \\ge 0.18, \\quad 0.30 \\le \\text{Aspect Ratio} \\le 3.20$$
  Must exhibit positive contrast (darker than adjacent surrounding pavement ring).
- **Candidate Crack**:
  $$\\text{Solidity} \\le 0.62, \\quad \\text{Circularity} \\le 0.28, \\quad \\text{Elongation} \\ge 2.0$$
  Characterized by high perimeter-to-area ratio and tortuous linear medial axis.

---

### 4. Mathematical Severity Formulas (Score 0 to 100)
All scores are derived strictly from measurable 2D image quantities:

#### A) Candidate Potholes:
$$\\text{Score}_{\\text{pothole}} = 0.35 S_{\\text{area}} + 0.25 S_{\\text{contrast}} + 0.20 S_{\\text{edges}} + 0.20 S_{\\text{irreg}}$$
- $S_{\\text{area}}$: Relative footprint area percentage of the analyzed road surface.
- $S_{\\text{contrast}}$: Mean intensity drop between cavity interior and surrounding asphalt.
- $S_{\\text{edges}}$: Density of internal Canny edge pixels (indicating fractured rubble).
- $S_{\\text{irreg}}$: Shape irregularity penalty derived from $(1 - \\text{Circularity})$ and $(1 - \\text{Solidity})$.

#### B) Candidate Cracks:
$$\\text{Score}_{\\text{crack}} = 0.35 S_{\\text{len}} + 0.25 S_{\\text{width}} + 0.20 S_{\\text{density}} + 0.20 S_{\\text{spread}}$$
- $S_{\\text{len}}$: Skeleton length computed via Zhang-Suen morphological thinning.
- $S_{\\text{width}}$: Estimated average transverse width using the Euclidean Distance Transform ($2 \\times \\text{medial axis distance}$).
- $S_{\\text{density}}$: Crack area concentration within its bounding envelope.
- $S_{\\text{spread}}$: Spatial diagonal span and topological junction branch count.

#### C) Road Surface Damage Index (RSDI):
$$\\text{RSDI} = 0.50 \\times \\min(100, \\text{Area\\%} \\times 4.0) + 0.50 \\times \\text{Mean Severity}$$
- **0–25**: Good (Candidate minor wear)
- **26–50**: Fair (Candidate moderate wear)
- **51–75**: Poor (Candidate substantial damage)
- **76–100**: Critical (Candidate severe degradation)

---

### 5. Scientific Limitations & Ethical Honesty
- **Candidate Nature**: Classical 2D computer vision segments contrast anomalies. It cannot distinguish true potholes from benign shadows, oil spills, asphalt patches, manhole covers, or tire skid marks.
- **Depth Measurement Impossibility**: 3D cavity depth cannot be measured from a single monocular 2D photograph.
- **Real-World Size**: Without physical camera calibration, real-world metrics are approximate and strictly relative.
- **Confidence Rating**: Classical DIP cannot achieve certified confidence; all regions are classified as **Medium** or **Low** confidence based on geometric consistency.
    """)
