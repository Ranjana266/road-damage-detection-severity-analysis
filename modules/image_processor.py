"""End-to-End Photo Processing Pipeline.

Coordinates preprocessing, candidate extraction, shape analysis, severity scoring,
scale calibration, annotation, and damage index calculation for single static images.
"""

import time
from typing import Dict, Any, Optional
import numpy as np

import config
from modules.preprocessing import run_preprocessing_pipeline
from modules.detection import detect_candidate_regions
from modules.severity import (
    calculate_pothole_severity,
    calculate_crack_severity,
    apply_scale_calibration,
    compute_road_surface_damage_index,
)
from modules.visualization import annotate_image


def process_photo(
    image: np.ndarray,
    file_name: str,
    file_size_bytes: int,
    target_width: int = config.DEFAULT_IMAGE_RESIZE_WIDTH,
    sensitivity_name: str = "Balanced",
    cm_per_pixel: Optional[float] = None,
) -> Dict[str, Any]:
    """Analyzes a single road surface photograph using classical Digital Image Processing.

    Args:
        image: Decoded BGR image from cv2.imdecode.
        file_name: Name of uploaded file.
        file_size_bytes: Size in bytes.
        target_width: Analysis resolution width.
        sensitivity_name: Name of preset in config.SENSITIVITY_PRESETS.
        cm_per_pixel: Optional user-supplied scale factor for real-world approximations.

    Returns:
        Structured results dictionary with detections, metrics, and visualization images.
    """
    start_time = time.time()
    orig_h, orig_w = image.shape[:2]

    sensitivity_params = config.SENSITIVITY_PRESETS.get(
        sensitivity_name, config.SENSITIVITY_PRESETS["Balanced"]
    )

    # 1. Run deterministic preprocessing pipeline
    prep_data = run_preprocessing_pipeline(
        image,
        target_width=target_width,
        canny_low=sensitivity_params.get("canny_low", config.CANNY_LOW_THRESHOLD),
        canny_high=sensitivity_params.get("canny_high", config.CANNY_HIGH_THRESHOLD),
    )

    # 2. Extract candidate regions
    candidate_regions = detect_candidate_regions(prep_data, sensitivity_params)

    # 3. Compute real physical measurements & severity for each candidate
    h_proc, w_proc = prep_data["gray"].shape[:2]
    proc_shape = (h_proc, w_proc)
    total_pixels = h_proc * w_proc

    for region in candidate_regions:
        if region.damage_type == "candidate_pothole":
            score, level, components = calculate_pothole_severity(
                region, prep_data["canny_edges"], proc_shape
            )
        else:
            score, level, components = calculate_crack_severity(region, proc_shape)

        region.severity_score = score
        region.severity_level = level
        region.severity_components = components

    # 4. Optional user scale calibration
    if cm_per_pixel and cm_per_pixel > 0.0:
        apply_scale_calibration(candidate_regions, cm_per_pixel)

    # 5. Compute Road Surface Damage Index (RSDI)
    rsdi_score, rsdi_status, rsdi_breakdown = compute_road_surface_damage_index(
        candidate_regions, total_pixels
    )

    # 6. Render annotated visualization
    annotated_bgr = annotate_image(prep_data["resized_bgr"], candidate_regions)

    # 7. Aggregate statistics
    pothole_count = sum(1 for r in candidate_regions if r.damage_type == "candidate_pothole")
    crack_count = sum(1 for r in candidate_regions if r.damage_type == "candidate_crack")

    low_count = sum(1 for r in candidate_regions if r.severity_level == "Low")
    mod_count = sum(1 for r in candidate_regions if r.severity_level == "Moderate")
    high_count = sum(1 for r in candidate_regions if r.severity_level == "High")

    med_conf_count = sum(1 for r in candidate_regions if r.confidence == "Medium")
    low_conf_count = sum(1 for r in candidate_regions if r.confidence == "Low")

    elapsed_sec = round(time.time() - start_time, 3)

    return {
        "file_name": file_name,
        "file_size_bytes": file_size_bytes,
        "original_dimensions": (orig_w, orig_h),
        "processed_dimensions": (w_proc, h_proc),
        "scale_factor": prep_data["scale_factor"],
        "processing_time_sec": elapsed_sec,
        "parameters": {
            "target_width": target_width,
            "sensitivity": sensitivity_name,
            "cm_per_pixel": cm_per_pixel,
        },
        "candidate_potholes_count": pothole_count,
        "candidate_cracks_count": crack_count,
        "total_candidates_count": len(candidate_regions),
        "severity_distribution": {
            "Low": low_count,
            "Moderate": mod_count,
            "High": high_count,
        },
        "confidence_distribution": {
            "Medium": med_conf_count,
            "Low": low_conf_count,
        },
        "road_surface_damage_index": rsdi_score,
        "rsdi_status": rsdi_status,
        "rsdi_breakdown": rsdi_breakdown,
        "candidate_regions": candidate_regions,
        "annotated_bgr": annotated_bgr,
        "original_resized_bgr": prep_data["resized_bgr"],
        "preprocessed_stages": prep_data,
        "disclaimer": config.DISCLAIMER_TEXT,
    }
