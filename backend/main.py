"""FastAPI Backend Server for Road Damage Detection & Severity Analysis.

Exposes RESTful endpoints for photo analysis, video frame tracking, technical report
generation, sample file streaming, and static website hosting.
"""

import os
import time
import uuid
import base64
from typing import Optional, Dict, Any
import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from modules.validators import validate_image_file, validate_video_file, safe_remove_temp_file
from modules.image_processor import process_photo
from modules.video_processor import process_video
from modules.report import generate_txt_report, generate_csv_report, generate_json_report

# ==============================================================================
# FASTAPI APP INITIALIZATION
# ==============================================================================
app = FastAPI(
    title="Road Damage Detection & Relative Severity API",
    description="Deterministic Digital Image Processing API for Road Pavement Analysis (No Deep Learning).",
    version="1.0.0",
)

# Enable CORS for web browser clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache for generated output video files: {video_id: file_path}
VIDEO_CACHE: Dict[str, str] = {}

# In-memory storage for active real-time live inspection camera sessions
# Structure: {session_id: {"tracker": RegionTracker, "frame_idx": int, "start_time": float, ...}}
LIVE_SESSIONS: Dict[str, Dict[str, Any]] = {}


def bgr_to_base64_data_url(bgr_image: np.ndarray, format: str = ".jpg", quality: int = 85) -> str:
    """Encodes an OpenCV BGR image into a Base64 data URL string."""
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if format == ".jpg" else []
    success, buffer = cv2.imencode(format, bgr_image, params)
    if not success:
        return ""
    b64_str = base64.b64encode(buffer).decode("utf-8")
    mime = "image/jpeg" if format == ".jpg" else "image/png"
    return f"data:{mime};base64,{b64_str}"


# ==============================================================================
# API ENDPOINTS
# ==============================================================================
@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Health status and methodology confirmation."""
    return {
        "status": "online",
        "methodology": "Classical Digital Image Processing (Deterministic)",
        "deep_learning_used": False,
        "models_used": "None (Pure DIP)",
        "disclaimer": config.DISCLAIMER_TEXT,
    }


@app.post("/api/analyze-photo")
def api_analyze_photo(
    file: UploadFile = File(...),
    target_width: int = Form(default=config.DEFAULT_IMAGE_RESIZE_WIDTH),
    sensitivity: str = Form(default="Balanced"),
    cm_per_pixel: Optional[float] = Form(default=None),
) -> Dict[str, Any]:
    """Analyzes an uploaded road photograph and returns detection metrics and annotated imagery.

    Args:
        file: Uploaded image file (JPG, JPEG, PNG).
        target_width: Analysis resize width in pixels.
        sensitivity: Sensitivity preset name ("Balanced", "High Sensitivity", "Conservative (Fewer False Positives)").
        cm_per_pixel: Optional real-world scale factor.

    Returns:
        Structured JSON response with candidate detections, physical measurements,
        severity scores, Road Surface Damage Index, and base64-encoded annotated images.
    """
    contents = file.file.read()
    file_name = file.filename or "uploaded_photo.jpg"

    # Safely convert scale parameter if passed as Form or string
    safe_scale: Optional[float] = None
    if cm_per_pixel is not None:
        try:
            val = float(cm_per_pixel)
            if val > 0:
                safe_scale = val
        except (ValueError, TypeError):
            safe_scale = None

    safe_target_width = config.DEFAULT_IMAGE_RESIZE_WIDTH
    try:
        safe_target_width = int(target_width)
    except (ValueError, TypeError):
        pass

    safe_sensitivity = str(sensitivity) if isinstance(sensitivity, str) else "Balanced"

    # 1. Validation
    val_res, decoded_img = validate_image_file(contents, file_name)
    if not val_res.is_valid:
        raise HTTPException(status_code=400, detail=val_res.error_message)

    # 2. Process photo
    try:
        results = process_photo(
            image=decoded_img,
            file_name=file_name,
            file_size_bytes=len(contents),
            target_width=safe_target_width,
            sensitivity_name=safe_sensitivity,
            cm_per_pixel=safe_scale,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image processing failed: {str(exc)}")

    # 3. Format regions for JSON response
    regions_payload = []
    for r in results["candidate_regions"]:
        regions_payload.append({
            "id": r.id,
            "damage_type": r.damage_type,
            "display_name": "Candidate Pothole" if r.damage_type == "candidate_pothole" else "Candidate Crack",
            "area_px": round(r.area_px, 1),
            "perimeter_px": round(r.perimeter_px, 1),
            "aspect_ratio": round(r.aspect_ratio, 2),
            "circularity": round(r.circularity, 3),
            "solidity": round(r.solidity, 3),
            "extent": round(r.extent, 3),
            "intensity_contrast": round(r.intensity_contrast, 1),
            "severity_score": r.severity_score,
            "severity_level": r.severity_level,
            "confidence": r.confidence,
            "confidence_reason": r.confidence_reason,
            "approx_real_area_cm2": r.approx_real_area_cm2,
            "approx_real_length_cm": r.approx_real_length_cm,
            "approx_real_width_mm": r.approx_real_width_mm,
        })

    # Encode images to Base64 data URLs for seamless web display
    annotated_b64 = bgr_to_base64_data_url(results["annotated_bgr"], format=".jpg", quality=88)
    original_b64 = bgr_to_base64_data_url(results["original_resized_bgr"], format=".jpg", quality=88)

    # Encode intermediate pipeline stages
    prep = results["preprocessed_stages"]
    stages_b64 = {
        "gray": bgr_to_base64_data_url(prep["gray"], format=".jpg"),
        "clahe": bgr_to_base64_data_url(prep["clahe"], format=".jpg"),
        "canny": bgr_to_base64_data_url(prep["canny_edges"], format=".png"),
        "thresh": bgr_to_base64_data_url(prep["adaptive_thresh"], format=".png"),
        "morph": bgr_to_base64_data_url(prep["morph_closed"], format=".png"),
    }

    return {
        "success": True,
        "file_name": results["file_name"],
        "file_size_bytes": results["file_size_bytes"],
        "dimensions": results["processed_dimensions"],
        "processing_time_sec": results["processing_time_sec"],
        "counts": {
            "potholes": results["candidate_potholes_count"],
            "cracks": results["candidate_cracks_count"],
            "total": results["total_candidates_count"],
        },
        "severity_distribution": results["severity_distribution"],
        "confidence_distribution": results["confidence_distribution"],
        "road_surface_damage_index": results["road_surface_damage_index"],
        "rsdi_status": results["rsdi_status"],
        "candidate_regions": regions_payload,
        "images": {
            "original": original_b64,
            "annotated": annotated_b64,
            "stages": stages_b64,
        },
        "disclaimer": config.DISCLAIMER_TEXT,
    }


@app.post("/api/analyze-video")
def api_analyze_video(
    file: UploadFile = File(...),
    target_width: int = Form(default=config.DEFAULT_IMAGE_RESIZE_WIDTH),
    frame_skip: int = Form(default=2),
    sensitivity: str = Form(default="Balanced"),
    cm_per_pixel: Optional[float] = Form(default=None),
) -> Dict[str, Any]:
    """Processes video clip, tracks defects to prevent double counting, and returns metrics & video link."""
    contents = file.file.read()
    file_name = file.filename or "uploaded_video.mp4"

    safe_scale: Optional[float] = None
    if cm_per_pixel is not None:
        try:
            val = float(cm_per_pixel)
            if val > 0:
                safe_scale = val
        except (ValueError, TypeError):
            safe_scale = None

    safe_target_width = config.DEFAULT_IMAGE_RESIZE_WIDTH
    try:
        safe_target_width = int(target_width)
    except (ValueError, TypeError):
        pass

    safe_frame_skip = 2
    try:
        safe_frame_skip = max(1, int(frame_skip))
    except (ValueError, TypeError):
        pass

    safe_sensitivity = str(sensitivity) if isinstance(sensitivity, str) else "Balanced"

    # Validate video
    val_res, temp_video_path = validate_video_file(contents, file_name)
    if not val_res.is_valid:
        raise HTTPException(status_code=400, detail=val_res.error_message)

    try:
        results = process_video(
            video_path=temp_video_path,
            file_name=file_name,
            file_size_bytes=len(contents),
            target_width=safe_target_width,
            frame_skip=safe_frame_skip,
            sensitivity_name=safe_sensitivity,
            cm_per_pixel=safe_scale,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video processing failed: {str(exc)}")
    finally:
        safe_remove_temp_file(temp_video_path)

    # Register output video file in cache for download
    video_id = str(uuid.uuid4())
    out_video_path = results.get("output_video_path")
    if out_video_path and os.path.exists(out_video_path):
        VIDEO_CACHE[video_id] = out_video_path

    # Format unique tracks payload
    tracks_payload = []
    for t in results.get("unique_tracks", []):
        tracks_payload.append({
            "track_id": t.track_id,
            "damage_type": t.damage_type,
            "display_name": "Candidate Pothole" if t.damage_type == "candidate_pothole" else "Candidate Crack",
            "first_frame": t.first_frame,
            "last_frame": t.last_frame,
            "total_observations": t.total_observations,
            "median_severity": t.median_severity_score,
            "max_severity": t.max_severity_score,
            "severity_level": t.severity_level,
            "confidence": t.confidence,
            "approx_real_area_cm2": t.approx_real_area_cm2,
            "approx_real_length_cm": t.approx_real_length_cm,
        })

    return {
        "success": True,
        "video_id": video_id,
        "video_download_url": f"/api/download-video/{video_id}",
        "file_name": results["file_name"],
        "file_size_bytes": results["file_size_bytes"],
        "total_video_frames": results["total_video_frames"],
        "frames_analyzed": results["frames_analyzed"],
        "frame_skip": results["frame_skip"],
        "fps": results["fps"],
        "processing_time_sec": results["processing_time_sec"],
        "codec_used": results["codec_used"],
        "is_browser_playable": results["is_browser_playable"],
        "total_raw_detections": results["total_raw_detections"],
        "unique_tracked_count": results["unique_tracked_count"],
        "unique_potholes_count": results["unique_potholes_count"],
        "unique_cracks_count": results["unique_cracks_count"],
        "severity_distribution": results["severity_distribution"],
        "road_surface_damage_index": results["road_surface_damage_index"],
        "rsdi_status": results["rsdi_status"],
        "unique_tracks": tracks_payload,
        "frame_records": results.get("frame_records", []),
        "tracking_explanation": results["tracking_explanation"],
        "disclaimer": config.DISCLAIMER_TEXT,
    }


@app.get("/api/download-video/{video_id}")
def download_processed_video(video_id: str):
    """Streams the processed video file for download."""
    if video_id not in VIDEO_CACHE or not os.path.exists(VIDEO_CACHE[video_id]):
        raise HTTPException(status_code=404, detail="Video file expired or not found.")
    video_path = VIDEO_CACHE[video_id]
    return FileResponse(
        video_path,
        media_type="video/mp4",
        filename="analyzed_road_damage.mp4",
    )


class ReportRequest(BaseModel):
    results_data: Dict[str, Any]
    report_format: str  # "txt", "csv", "json"
    is_video: bool = False


@app.post("/api/download-report")
def download_technical_report(req: ReportRequest):
    """Generates and downloads a technical report in TXT, CSV, or JSON format."""
    fmt = req.report_format.lower()
    data = req.results_data
    is_vid = req.is_video

    if fmt == "txt":
        content = generate_txt_report(data, is_video=is_vid)
        media_type = "text/plain"
        ext = "txt"
    elif fmt == "csv":
        content = generate_csv_report(data, is_video=is_vid)
        media_type = "text/csv"
        ext = "csv"
    elif fmt == "json":
        content = generate_json_report(data, is_video=is_vid)
        media_type = "application/json"
        ext = "json"
    else:
        raise HTTPException(status_code=400, detail="Invalid format. Supported: txt, csv, json.")

    filename = f"road_damage_report.{ext}"
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.get("/api/samples/{sample_name}")
def get_sample_file(sample_name: str):
    """Provides access to built-in sample test media."""
    allowed_samples = {
        "pothole": "sample_data/sample_pothole.jpg",
        "crack": "sample_data/sample_crack.jpg",
        "combined": "sample_data/sample_combined.png",
        "video": "sample_data/sample_road_clip.mp4",
    }
    key = sample_name.lower()
    if key not in allowed_samples or not os.path.exists(allowed_samples[key]):
        raise HTTPException(status_code=404, detail="Sample asset not found.")

    file_path = allowed_samples[key]
    media_type = "video/mp4" if key == "video" else "image/jpeg"
    return FileResponse(file_path, media_type=media_type, filename=os.path.basename(file_path))


# ==============================================================================
# REAL-TIME LIVE CAMERA INSPECTION ENDPOINTS
# ==============================================================================
@app.post("/api/live/start-session")
def start_live_session() -> Dict[str, Any]:
    """Initializes a new real-time camera inspection session."""
    session_id = str(uuid.uuid4())
    from modules.tracker import RegionTracker

    LIVE_SESSIONS[session_id] = {
        "tracker": RegionTracker(max_missed_frames=6, max_centroid_dist=75.0),
        "frame_idx": 0,
        "start_time": time.time(),
        "last_frame_time": time.time(),
        "total_frame_pixels": 640 * 480,
        "frame_records": [],
        "final_results": None,
    }
    return {
        "success": True,
        "session_id": session_id,
        "message": "Live camera inspection session initialized.",
    }


@app.post("/api/live/process-frame")
def process_live_frame(
    session_id: str = Form(...),
    file: UploadFile = File(...),
    target_width: int = Form(default=640),
    sensitivity: str = Form(default="Balanced"),
    cm_per_pixel: Optional[float] = Form(default=None),
) -> Dict[str, Any]:
    """Processes a single live camera frame in real time, tracking defects across frames.

    Draws high-contrast bounding boxes, track IDs, and a Heads-Up Display (HUD) banner,
    updating real-time telemetry metrics.
    """
    if session_id not in LIVE_SESSIONS:
        # Auto-initialize session if not already registered
        from modules.tracker import RegionTracker
        LIVE_SESSIONS[session_id] = {
            "tracker": RegionTracker(max_missed_frames=6, max_centroid_dist=75.0),
            "frame_idx": 0,
            "start_time": time.time(),
            "last_frame_time": time.time(),
            "total_frame_pixels": 640 * 480,
            "frame_records": [],
            "final_results": None,
        }

    session = LIVE_SESSIONS[session_id]
    session["frame_idx"] += 1
    frame_idx = session["frame_idx"]

    now = time.time()
    dt = max(0.001, now - session["last_frame_time"])
    fps = round(1.0 / dt, 1)
    session["last_frame_time"] = now

    contents = file.file.read()
    val_res, decoded_img = validate_image_file(contents, "live_frame.jpg")
    if not val_res.is_valid or decoded_img is None:
        raise HTTPException(status_code=400, detail="Invalid frame image received.")

    # Safe parameter parsing
    safe_scale: Optional[float] = None
    if cm_per_pixel is not None:
        try:
            v = float(cm_per_pixel)
            if v > 0:
                safe_scale = v
        except (ValueError, TypeError):
            pass

    safe_width = 640
    try:
        safe_width = int(target_width)
    except (ValueError, TypeError):
        pass

    sensitivity_params = config.SENSITIVITY_PRESETS.get(
        str(sensitivity), config.SENSITIVITY_PRESETS["Balanced"]
    )

    # 1. Preprocess frame
    from modules.preprocessing import run_preprocessing_pipeline
    from modules.detection import detect_candidate_regions
    from modules.severity import (
        calculate_pothole_severity,
        calculate_crack_severity,
        compute_road_surface_damage_index,
        apply_scale_calibration,
    )
    from modules.visualization import annotate_image

    prep = run_preprocessing_pipeline(
        decoded_img,
        target_width=safe_width,
        canny_low=sensitivity_params.get("canny_low", config.CANNY_LOW_THRESHOLD),
        canny_high=sensitivity_params.get("canny_high", config.CANNY_HIGH_THRESHOLD),
    )

    h_proc, w_proc = prep["gray"].shape[:2]
    session["total_frame_pixels"] = h_proc * w_proc

    # 2. Candidate detection
    candidates = detect_candidate_regions(prep, sensitivity_params)

    # 3. Severity scoring
    for c in candidates:
        if c.damage_type == "candidate_pothole":
            score, lvl, comps = calculate_pothole_severity(c, prep["canny_edges"], (h_proc, w_proc))
        else:
            score, lvl, comps = calculate_crack_severity(c, (h_proc, w_proc))
        c.severity_score = score
        c.severity_level = lvl
        c.severity_components = comps

    if safe_scale:
        apply_scale_calibration(candidates, safe_scale)

    # 4. Multi-object tracking across frames
    tracker = session["tracker"]
    matches = tracker.update(frame_idx, candidates)
    assigned_track_ids = {cand.id: t_id for cand, t_id in matches}

    # 5. Annotate frame
    annotated = annotate_image(prep["resized_bgr"], candidates, assigned_track_ids=assigned_track_ids)

    # Calculate instantaneous frame RSDI
    frame_rsdi, rsdi_status, _ = compute_road_surface_damage_index(candidates, h_proc * w_proc)

    potholes_in_frame = sum(1 for c in candidates if c.damage_type == "candidate_pothole")
    cracks_in_frame = sum(1 for c in candidates if c.damage_type == "candidate_crack")

    # Draw real-time HUD (Heads-Up Display) header on frame
    hud_bg_h = 32
    cv2.rectangle(annotated, (0, 0), (w_proc, hud_bg_h), (15, 23, 42), -1)
    hud_text = f"LIVE | FPS: {fps:.1f} | Frame #{frame_idx} | RSDI: {frame_rsdi:.1f} ({rsdi_status.split(' ')[0]}) | Unique Tracked: {len(tracker.active_tracks) + len(tracker.closed_tracks)}"
    cv2.putText(annotated, hud_text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    session["frame_records"].append({
        "frame_idx": frame_idx,
        "timestamp_sec": round(now - session["start_time"], 2),
        "pothole_candidates": potholes_in_frame,
        "crack_candidates": cracks_in_frame,
        "total_candidates": len(candidates),
        "frame_rsdi": frame_rsdi,
    })

    # Encode annotated frame to JPEG base64 for fast streaming transmission
    annotated_b64 = bgr_to_base64_data_url(annotated, format=".jpg", quality=80)

    # Active candidates formatting
    cands_summary = []
    for cand in candidates:
        t_id = assigned_track_ids.get(cand.id, cand.id)
        cands_summary.append({
            "track_id": f"T{t_id}",
            "type": "Pothole" if cand.damage_type == "candidate_pothole" else "Crack",
            "severity_score": cand.severity_score,
            "severity_level": cand.severity_level,
            "confidence": cand.confidence,
        })

    return {
        "success": True,
        "frame_idx": frame_idx,
        "fps": fps,
        "annotated_frame": annotated_b64,
        "live_metrics": {
            "potholes": potholes_in_frame,
            "cracks": cracks_in_frame,
            "total_in_frame": len(candidates),
            "frame_rsdi": frame_rsdi,
            "rsdi_status": rsdi_status,
            "cumulative_raw_detections": tracker.total_raw_detections,
            "unique_tracked_count": len(tracker.active_tracks) + len(tracker.closed_tracks),
        },
        "active_candidates": cands_summary,
    }


@app.post("/api/live/end-session")
def end_live_session(session_id: str = Form(...)) -> Dict[str, Any]:
    """Finalizes a live camera inspection session and prepares full technical inspection reports."""
    if session_id not in LIVE_SESSIONS:
        raise HTTPException(status_code=404, detail="Live inspection session not found.")

    session = LIVE_SESSIONS[session_id]
    tracker = session["tracker"]
    unique_tracks = tracker.finalize()

    duration_sec = round(time.time() - session["start_time"], 2)
    frames_count = session["frame_idx"]

    # Compute aggregate session Road Surface Damage Index from unique tracked defects
    from modules.detection import CandidateRegion
    from modules.severity import compute_road_surface_damage_index

    mock_regions = []
    for t in unique_tracks:
        rep_area = float(np.median(t.history_areas)) if t.history_areas else 200.0
        mr = CandidateRegion(
            id=t.track_id,
            damage_type=t.damage_type,
            contour=np.array([]),
            bounding_box=t.last_bbox,
            centroid=t.last_centroid,
            area_px=rep_area,
            perimeter_px=0.0,
            aspect_ratio=1.0,
            circularity=0.5,
            solidity=0.5,
            extent=0.5,
            intensity_contrast=0.0,
            confidence=t.confidence,
            confidence_reason="Live real-time tracked candidate",
            mask=np.zeros((1, 1), dtype=np.uint8),
            severity_score=t.median_severity_score,
            severity_level=t.severity_level,
        )
        mock_regions.append(mr)

    session_rsdi, rsdi_status, rsdi_breakdown = compute_road_surface_damage_index(
        mock_regions, session["total_frame_pixels"]
    )

    unique_potholes = sum(1 for t in unique_tracks if t.damage_type == "candidate_pothole")
    unique_cracks = sum(1 for t in unique_tracks if t.damage_type == "candidate_crack")

    low_count = sum(1 for t in unique_tracks if t.severity_level == "Low")
    mod_count = sum(1 for t in unique_tracks if t.severity_level == "Moderate")
    high_count = sum(1 for t in unique_tracks if t.severity_level == "High")

    # Format report-ready results dictionary
    final_results = {
        "file_name": f"Live_Inspection_Session_{session_id[:8]}",
        "file_size_bytes": frames_count * 50000,
        "original_dimensions": ("Live Camera Feed", "640x480"),
        "processed_dimensions": (640, 480),
        "fps": round(frames_count / max(1.0, duration_sec), 1),
        "total_video_frames": frames_count,
        "frames_analyzed": frames_count,
        "frame_skip": 1,
        "processing_time_sec": duration_sec,
        "codec_used": "Live WebRTC / HTTP Stream",
        "is_browser_playable": True,
        "total_raw_detections": tracker.total_raw_detections,
        "unique_tracked_count": len(unique_tracks),
        "unique_potholes_count": unique_potholes,
        "unique_cracks_count": unique_cracks,
        "severity_distribution": {
            "Low": low_count,
            "Moderate": mod_count,
            "High": high_count,
        },
        "road_surface_damage_index": session_rsdi,
        "rsdi_status": rsdi_status,
        "rsdi_breakdown": rsdi_breakdown,
        "unique_tracks": unique_tracks,
        "frame_records": session["frame_records"],
        "tracking_explanation": tracker.tracking_explanation,
        "disclaimer": config.DISCLAIMER_TEXT,
    }

    session["final_results"] = final_results

    # Format unique tracks for JSON client response
    tracks_payload = []
    for t in unique_tracks:
        tracks_payload.append({
            "track_id": t.track_id,
            "damage_type": t.damage_type,
            "display_name": "Candidate Pothole" if t.damage_type == "candidate_pothole" else "Candidate Crack",
            "first_frame": t.first_frame,
            "last_frame": t.last_frame,
            "total_observations": t.total_observations,
            "median_severity": t.median_severity_score,
            "max_severity": t.max_severity_score,
            "severity_level": t.severity_level,
            "confidence": t.confidence,
        })

    return {
        "success": True,
        "session_id": session_id,
        "duration_sec": duration_sec,
        "frames_inspected": frames_count,
        "total_raw_detections": tracker.total_raw_detections,
        "unique_tracked_defects": len(unique_tracks),
        "unique_potholes": unique_potholes,
        "unique_cracks": unique_cracks,
        "road_surface_damage_index": session_rsdi,
        "rsdi_status": rsdi_status,
        "severity_distribution": {
            "Low": low_count,
            "Moderate": mod_count,
            "High": high_count,
        },
        "unique_tracks": tracks_payload,
        "disclaimer": config.DISCLAIMER_TEXT,
    }


@app.get("/api/live/download-report/{session_id}/{format}")
def download_live_session_report(session_id: str, format: str):
    """Downloads technical inspection report (TXT, CSV, JSON) for a completed live inspection session."""
    if session_id not in LIVE_SESSIONS or LIVE_SESSIONS[session_id].get("final_results") is None:
        raise HTTPException(status_code=404, detail="Live session report not found or session still active.")

    data = LIVE_SESSIONS[session_id]["final_results"]
    fmt = format.lower()

    if fmt == "txt":
        content = generate_txt_report(data, is_video=True)
        media_type = "text/plain"
        ext = "txt"
    elif fmt == "csv":
        content = generate_csv_report(data, is_video=True)
        media_type = "text/csv"
        ext = "csv"
    elif fmt == "json":
        content = generate_json_report(data, is_video=True)
        media_type = "application/json"
        ext = "json"
    else:
        raise HTTPException(status_code=400, detail="Invalid format. Supported: txt, csv, json.")

    filename = f"live_inspection_report_{session_id[:8]}.{ext}"
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


# ==============================================================================
# STATIC FRONTEND SERVING
# ==============================================================================
# Mount frontend folder for CSS, JS, and images
frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_frontend_index():
        """Serves the main website homepage."""
        index_file = os.path.join(frontend_dir, "index.html")
        if os.path.exists(index_file):
            with open(index_file, "r", encoding="utf-8") as f:
                return HTMLResponse(content=f.read())
        return HTMLResponse(content="<h1>Frontend index.html not found.</h1>", status_code=404)
