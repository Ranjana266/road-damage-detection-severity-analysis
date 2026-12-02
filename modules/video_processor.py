"""End-to-End Video Processing Pipeline.

Processes video frames with configurable frame skipping, tracks candidate regions
across frames to avoid double-counting, encodes annotated output videos with browser
codec fallback (avc1 -> H264 -> mp4v), and computes aggregated road surface damage indices.
"""

import os
import time
import tempfile
from typing import Dict, Any, List, Optional, Callable, Tuple
import cv2
import numpy as np

import config
from modules.preprocessing import run_preprocessing_pipeline
from modules.detection import detect_candidate_regions, CandidateRegion
from modules.severity import (
    calculate_pothole_severity,
    calculate_crack_severity,
    apply_scale_calibration,
    compute_road_surface_damage_index,
)
from modules.tracker import RegionTracker, TrackedRegion
from modules.visualization import annotate_image


def select_video_writer(
    output_path: str,
    fps: float,
    width: int,
    height: int,
) -> Tuple[Optional[cv2.VideoWriter], str, bool]:
    """Attempts to initialize a VideoWriter with browser-compatible H.264 codec.

    Falls back to 'mp4v' if H.264/avc1 encoder is unavailable on the host system.

    Returns:
        Tuple of (VideoWriter_or_None, codec_fourcc_str, is_browser_playable).
    """
    codecs_to_try = [
        ("avc1", True),
        ("H264", True),
        ("mp4v", False),
    ]

    for codec_str, is_browser in codecs_to_try:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec_str)
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            if writer.isOpened():
                return writer, codec_str, is_browser
            writer.release()
        except Exception:
            pass

    return None, "none", False


def process_video(
    video_path: str,
    file_name: str,
    file_size_bytes: int,
    target_width: int = config.DEFAULT_IMAGE_RESIZE_WIDTH,
    frame_skip: int = 2,
    sensitivity_name: str = "Balanced",
    cm_per_pixel: Optional[float] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Analyzes a road surface video clip frame-by-frame.

    Args:
        video_path: Absolute path to the validated source video file.
        file_name: Original uploaded file name.
        file_size_bytes: Size of original video in bytes.
        target_width: Resized processing width in pixels.
        frame_skip: Process 1 out of every N frames (1 = all frames, 2 = alternate).
        sensitivity_name: Preset sensitivity name.
        cm_per_pixel: Optional user-provided scale factor.
        progress_callback: Optional UI callback (progress_float, status_message).

    Returns:
        Dictionary containing video metrics, tracking logs, frame stats, and output video path.
    """
    start_time = time.time()
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Failed to open video file for processing.")

    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = max(1.0, fps if (fps and fps > 0) else 30.0)

    # Calculate resized dimensions preserving aspect ratio
    scale = target_width / float(orig_width)
    proc_width = target_width
    proc_height = max(1, int(round(orig_height * scale)))
    total_frame_pixels = proc_width * proc_height

    # Setup output video destination
    output_fd, output_video_path = tempfile.mkstemp(suffix=".mp4")
    os.close(output_fd)

    writer, codec_used, is_browser_playable = select_video_writer(
        output_video_path, fps, proc_width, proc_height
    )

    if writer is None:
        cap.release()
        raise RuntimeError("Could not initialize video encoder on the system.")

    tracker = RegionTracker()
    sensitivity_params = config.SENSITIVITY_PRESETS.get(
        sensitivity_name, config.SENSITIVITY_PRESETS["Balanced"]
    )

    frame_idx = 0
    analyzed_frames_count = 0
    frame_records: List[Dict[str, Any]] = []

    last_annotated_frame = None
    last_frame_detections: List[CandidateRegion] = []
    last_assigned_track_ids: Dict[int, int] = {}

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        frame_idx += 1
        is_analysis_frame = (frame_idx % frame_skip == 0) or (frame_idx == 1)

        if is_analysis_frame:
            analyzed_frames_count += 1

            # 1. Preprocess frame
            prep_data = run_preprocessing_pipeline(
                frame,
                target_width=proc_width,
                canny_low=sensitivity_params.get("canny_low", config.CANNY_LOW_THRESHOLD),
                canny_high=sensitivity_params.get("canny_high", config.CANNY_HIGH_THRESHOLD),
            )

            # 2. Candidate detection
            candidates = detect_candidate_regions(prep_data, sensitivity_params)

            # 3. Severity scoring for each candidate in this frame
            for cand in candidates:
                if cand.damage_type == "candidate_pothole":
                    score, level, comps = calculate_pothole_severity(
                        cand, prep_data["canny_edges"], (proc_height, proc_width)
                    )
                else:
                    score, level, comps = calculate_crack_severity(
                        cand, (proc_height, proc_width)
                    )
                cand.severity_score = score
                cand.severity_level = level
                cand.severity_components = comps

            # 4. Multi-object tracking across frames
            matches = tracker.update(frame_idx, candidates)
            assigned_track_ids = {cand.id: t_id for cand, t_id in matches}

            # 5. Annotate frame
            annotated_frame = annotate_image(
                prep_data["resized_bgr"],
                candidates,
                assigned_track_ids=assigned_track_ids,
            )

            # Cache for skipped frames
            last_annotated_frame = annotated_frame
            last_frame_detections = candidates
            last_assigned_track_ids = assigned_track_ids

            pothole_f_count = sum(1 for c in candidates if c.damage_type == "candidate_pothole")
            crack_f_count = sum(1 for c in candidates if c.damage_type == "candidate_crack")

            frame_records.append({
                "frame_idx": frame_idx,
                "timestamp_sec": round(frame_idx / fps, 2),
                "pothole_candidates": pothole_f_count,
                "crack_candidates": crack_f_count,
                "total_candidates": len(candidates),
            })

            writer.write(annotated_frame)
        else:
            # For skipped frames, write previously annotated frame or resize original
            if last_annotated_frame is not None:
                writer.write(last_annotated_frame)
            else:
                resized_skip = cv2.resize(frame, (proc_width, proc_height))
                writer.write(resized_skip)

        # Notify progress callback periodically
        if progress_callback and total_frames > 0 and (frame_idx % max(1, frame_skip * 2) == 0):
            prog = min(1.0, frame_idx / float(total_frames))
            progress_callback(
                prog,
                f"Analyzing video frame {frame_idx}/{total_frames} (processed: {analyzed_frames_count})...",
            )

    cap.release()
    writer.release()

    # 6. Finalize unique tracks across all video frames
    unique_tracks = tracker.finalize()

    # Apply optional scale calibration to tracked unique items
    if cm_per_pixel and cm_per_pixel > 0.0:
        for t in unique_tracks:
            if t.history_areas:
                median_area = float(np.median(t.history_areas))
                t.approx_real_area_cm2 = round(median_area * (cm_per_pixel ** 2), 2)
                if t.damage_type == "candidate_pothole":
                    t.approx_real_length_cm = round(
                        2.0 * np.sqrt(median_area / np.pi) * cm_per_pixel, 2
                    )

    # 7. Aggregate video metrics over unique tracked regions
    unique_potholes = [t for t in unique_tracks if t.damage_type == "candidate_pothole"]
    unique_cracks = [t for t in unique_tracks if t.damage_type == "candidate_crack"]

    low_tracks = sum(1 for t in unique_tracks if t.severity_level == "Low")
    mod_tracks = sum(1 for t in unique_tracks if t.severity_level == "Moderate")
    high_tracks = sum(1 for t in unique_tracks if t.severity_level == "High")

    # Convert unique tracks into mock candidate regions for RSDI calculation
    mock_regions: List[CandidateRegion] = []
    for t in unique_tracks:
        rep_area = float(np.median(t.history_areas)) if t.history_areas else 100.0
        mock_r = CandidateRegion(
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
            confidence_reason="Aggregated across multi-frame track",
            mask=np.zeros((1, 1), dtype=np.uint8),
            severity_score=t.median_severity_score,
            severity_level=t.severity_level,
        )
        mock_regions.append(mock_r)

    video_rsdi, rsdi_status, rsdi_breakdown = compute_road_surface_damage_index(
        mock_regions, total_frame_pixels
    )

    elapsed_sec = round(time.time() - start_time, 2)

    return {
        "file_name": file_name,
        "file_size_bytes": file_size_bytes,
        "original_dimensions": (orig_width, orig_height),
        "processed_dimensions": (proc_width, proc_height),
        "fps": fps,
        "total_video_frames": total_frames,
        "frames_analyzed": analyzed_frames_count,
        "frame_skip": frame_skip,
        "processing_time_sec": elapsed_sec,
        "codec_used": codec_used,
        "is_browser_playable": is_browser_playable,
        "output_video_path": output_video_path,
        "total_raw_detections": tracker.total_raw_detections,
        "unique_tracked_count": len(unique_tracks),
        "unique_potholes_count": len(unique_potholes),
        "unique_cracks_count": len(unique_cracks),
        "severity_distribution": {
            "Low": low_tracks,
            "Moderate": mod_tracks,
            "High": high_tracks,
        },
        "road_surface_damage_index": video_rsdi,
        "rsdi_status": rsdi_status,
        "rsdi_breakdown": rsdi_breakdown,
        "unique_tracks": unique_tracks,
        "frame_records": frame_records,
        "tracking_explanation": tracker.tracking_explanation,
        "disclaimer": config.DISCLAIMER_TEXT,
    }
