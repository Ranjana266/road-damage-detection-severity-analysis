"""Candidate Road Damage Detection and Morphological Shape Analysis.

Extracts candidate potholes and candidate cracks using classical digital image
processing methods: contour extraction, convex hull computation, moment-based metrics,
solidity, circularity, aspect ratio, and intensity contrast.
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np

import config


@dataclass
class CandidateRegion:
    """Represents an unverified candidate road damage region."""
    id: int
    damage_type: str                     # "candidate_pothole" or "candidate_crack"
    contour: np.ndarray                  # OpenCV contour array
    bounding_box: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid: Tuple[int, int]            # (cx, cy)
    area_px: float
    perimeter_px: float
    aspect_ratio: float
    circularity: float
    solidity: float
    extent: float
    intensity_contrast: float            # Contrast against surrounding pavement
    confidence: str                      # "Medium" or "Low" (Classical DIP cannot claim "High")
    confidence_reason: str
    mask: np.ndarray = field(repr=False) # Local or full binary mask of the region

    # Physical measurements (set by severity / scale module)
    skeleton_length_px: float = 0.0
    estimated_width_px: float = 0.0
    edge_density: float = 0.0
    branch_points_count: int = 0
    severity_score: float = 0.0          # 0.0 to 100.0
    severity_level: str = "Low"          # "Low", "Moderate", "High"
    severity_components: Dict[str, float] = field(default_factory=dict)
    approx_real_area_cm2: Optional[float] = None
    approx_real_length_cm: Optional[float] = None
    approx_real_width_mm: Optional[float] = None


def find_contours(binary_mask: np.ndarray) -> List[np.ndarray]:
    """Finds external and child contours in a binary mask using cv2.findContours.

    Args:
        binary_mask: Single-channel uint8 binary image.

    Returns:
        List of contours (each contour is a NumPy array of points).
    """
    if binary_mask is None or binary_mask.size == 0:
        return []

    # cv2.RETR_EXTERNAL retrieves outermost contours, avoiding nested duplicates
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)


def compute_shape_metrics(
    contour: np.ndarray,
    image_shape: Tuple[int, int],
    gray_image: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Computes geometric, morphological, and photometric metrics for a contour.

    Args:
        contour: Contour point array.
        image_shape: (height, width) of the image.
        gray_image: Optional grayscale image to measure photometric contrast.

    Returns:
        Dictionary of calculated shape and contrast metrics.
    """
    h_img, w_img = image_shape[:2]
    total_img_area = float(h_img * w_img)

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, closed=True))

    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / float(max(1, h))

    # Extent = area / bounding box area
    bbox_area = float(w * h)
    extent = area / bbox_area if bbox_area > 0 else 0.0

    # Convex Hull & Solidity
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0 else 0.0

    # Circularity = 4 * pi * Area / (Perimeter^2)
    circularity = (4.0 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    circularity = min(1.0, circularity)  # Guard against numerical discretization artifacts

    # Centroid from spatial moments
    moments = cv2.moments(contour)
    if moments["m00"] != 0:
        cx = int(round(moments["m10"] / moments["m00"]))
        cy = int(round(moments["m01"] / moments["m00"]))
    else:
        cx = x + w // 2
        cy = y + h // 2

    # Surrounding pavement contrast calculation
    intensity_contrast = 0.0
    if gray_image is not None:
        intensity_contrast = measure_local_contrast(contour, gray_image)

    return {
        "area": area,
        "perimeter": perimeter,
        "bounding_box": (x, y, w, h),
        "centroid": (cx, cy),
        "aspect_ratio": aspect_ratio,
        "extent": extent,
        "hull": hull,
        "hull_area": hull_area,
        "solidity": solidity,
        "circularity": circularity,
        "intensity_contrast": intensity_contrast,
        "relative_area_ratio": area / total_img_area if total_img_area > 0 else 0.0,
    }


def measure_local_contrast(contour: np.ndarray, gray_image: np.ndarray) -> float:
    """Measures photometric intensity difference between the region and surrounding pavement.

    Creates an interior mask and an outer surrounding ring mask by dilation.
    Potholes and deep cracks are typically darker than surrounding asphalt.

    Args:
        contour: Contour point array.
        gray_image: Grayscale image.

    Returns:
        Intensity contrast (surrounding mean - interior mean). Positive means region is darker.
    """
    h, w = gray_image.shape[:2]
    interior_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(interior_mask, [contour], -1, 255, thickness=-1)

    # Dilate by 9x9 kernel to create surrounding neighborhood ring
    dilated_mask = cv2.dilate(interior_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)), iterations=2)
    surrounding_ring = cv2.subtract(dilated_mask, interior_mask)

    interior_pixels = gray_image[interior_mask > 0]
    surrounding_pixels = gray_image[surrounding_ring > 0]

    if len(interior_pixels) == 0 or len(surrounding_pixels) == 0:
        return 0.0

    mean_interior = float(np.mean(interior_pixels))
    mean_surrounding = float(np.mean(surrounding_pixels))

    # Potholes / deep voids absorb light, making mean_surrounding > mean_interior
    return float(mean_surrounding - mean_interior)


def classify_candidate(
    metrics: Dict[str, Any],
    pothole_min_solidity: float = config.POTHOLE_MIN_SOLIDITY,
    pothole_min_circularity: float = config.POTHOLE_MIN_CIRCULARITY,
    crack_max_solidity: float = config.CRACK_MAX_SOLIDITY,
    crack_max_circularity: float = config.CRACK_MAX_CIRCULARITY,
    contrast_threshold: float = config.POTHOLE_MIN_INTENSITY_CONTRAST,
) -> Tuple[Optional[str], str, str]:
    """Classifies a segmented contour into a candidate category based on geometric rules.

    Classification Rules (documented in config.py):
    - Candidate Pothole:
      * Solidity >= pothole_min_solidity (moderately filled, compact shape)
      * Circularity >= pothole_min_circularity
      * Aspect ratio between 0.30 and 3.20 (not heavily elongated)
      * Extent >= 0.30
      * Intensity contrast >= contrast_threshold (darker than pavement)
    - Candidate Crack:
      * Low solidity <= crack_max_solidity (concave, tortuous outline)
      * Low circularity <= crack_max_circularity
      * High elongation (aspect ratio > 2.2 or < 0.45, or large diagonal relative to area)

    Returns:
        Tuple of (damage_type_or_None, confidence, confidence_reason).
    """
    solidity = metrics["solidity"]
    circularity = metrics["circularity"]
    aspect_ratio = metrics["aspect_ratio"]
    extent = metrics["extent"]
    contrast = metrics["intensity_contrast"]

    # Rule 1: Check Pothole candidate criteria
    is_pothole_solidity = solidity >= pothole_min_solidity
    is_pothole_circularity = circularity >= pothole_min_circularity
    is_pothole_aspect = config.POTHOLE_MIN_ASPECT_RATIO <= aspect_ratio <= config.POTHOLE_MAX_ASPECT_RATIO
    is_pothole_extent = extent >= config.POTHOLE_MIN_EXTENT
    is_darker_than_road = contrast >= contrast_threshold

    if is_pothole_solidity and is_pothole_circularity and is_pothole_aspect and is_pothole_extent and is_darker_than_road:
        # Pothole candidate matched
        if solidity >= 0.72 and circularity >= 0.32 and contrast >= (contrast_threshold * 1.5):
            confidence = "Medium"
            reason = "High solidity, moderate circularity, and pronounced dark contrast with pavement."
        else:
            confidence = "Low"
            reason = "Matches candidate pothole thresholds, but near boundary; may be shadow or patch."
        return "candidate_pothole", confidence, reason

    # Rule 2: Check Crack candidate criteria
    is_crack_solidity = solidity <= crack_max_solidity
    is_crack_circularity = circularity <= crack_max_circularity
    is_elongated = (aspect_ratio > config.CRACK_MIN_ELONGATION) or (aspect_ratio < (1.0 / config.CRACK_MIN_ELONGATION))

    # Also check if perimeter-to-area ratio is very high (characteristic of thin lines)
    perim_to_area = (metrics["perimeter"] / max(1.0, metrics["area"]))

    if (is_crack_solidity and is_crack_circularity) or (is_elongated and perim_to_area > 0.15):
        if is_elongated and solidity <= 0.45:
            confidence = "Medium"
            reason = "High elongation, low solidity, and jagged thin boundary consistent with fracture."
        else:
            confidence = "Low"
            reason = "Meets crack elongation/solidity criteria, but could be lane marking boundary or joint."
        return "candidate_crack", confidence, reason

    # Not classified as candidate damage (e.g. general texture noise, broad uniform patch)
    return None, "Low", "Does not satisfy candidate damage geometric profile."


def detect_candidate_regions(
    preprocessed_data: Dict[str, Any],
    sensitivity_params: Optional[Dict[str, Any]] = None,
) -> List[CandidateRegion]:
    """Extracts and classifies all candidate road damage regions from preprocessed image stages.

    Uses a dual-stream digital image processing approach:
    Stream A: Adaptive dark depression extraction (potholes)
    Stream B: High-gradient ridge/crack extraction (cracks)

    Args:
        preprocessed_data: Output dictionary from run_preprocessing_pipeline.
        sensitivity_params: Optional parameter overrides from selected sensitivity preset.

    Returns:
        List of CandidateRegion objects.
    """
    gray = preprocessed_data["gray"]
    clahe_img = preprocessed_data["clahe"]
    canny_edges = preprocessed_data["canny_edges"]
    h, w = gray.shape[:2]
    total_area = float(h * w)

    # Resolve threshold overrides from sensitivity preset if provided
    params = config.SENSITIVITY_PRESETS["Balanced"].copy()
    if sensitivity_params:
        params.update(sensitivity_params)

    min_area = params.get("min_area", config.MIN_CANDIDATE_AREA_PX)
    contrast_thresh = params.get("contrast_threshold", config.POTHOLE_MIN_INTENSITY_CONTRAST)
    pothole_min_solidity = params.get("pothole_min_solidity", config.POTHOLE_MIN_SOLIDITY)
    crack_max_solidity = params.get("crack_max_solidity", config.CRACK_MAX_SOLIDITY)

    candidate_regions: List[CandidateRegion] = []
    region_id_counter = 1

    # Track covered pixels to prevent duplicate detection across dual streams
    occupied_mask = np.zeros((h, w), dtype=np.uint8)

    # --------------------------------------------------------------------------
    # STREAM A: Dark Depressions (Candidate Potholes)
    # --------------------------------------------------------------------------
    # Adaptive threshold on CLAHE image isolates regions significantly darker than local context
    dark_mask = cv2.adaptiveThreshold(
        clahe_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8
    )
    # Morphological closing bridges small gravel reflections within potholes
    dark_closed = cv2.morphologyEx(
        dark_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, config.MORPH_POTHOLE_CLOSE_KERNEL)
    )

    pothole_contours = find_contours(dark_closed)
    for cnt in pothole_contours:
        area = cv2.contourArea(cnt)
        if area < min_area or (area / total_area) > config.MAX_CANDIDATE_AREA_RATIO:
            continue

        metrics = compute_shape_metrics(cnt, (h, w), gray_image=clahe_img)
        dtype, confidence, reason = classify_candidate(
            metrics,
            pothole_min_solidity=pothole_min_solidity,
            pothole_min_circularity=config.POTHOLE_MIN_CIRCULARITY,
            crack_max_solidity=crack_max_solidity,
            crack_max_circularity=config.CRACK_MAX_CIRCULARITY,
            contrast_threshold=contrast_thresh,
        )

        if dtype == "candidate_pothole":
            # Create individual binary mask for this region
            reg_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(reg_mask, [cnt], -1, 255, thickness=-1)

            # Avoid heavy overlap with already accepted candidate regions
            overlap = cv2.bitwise_and(reg_mask, occupied_mask)
            if np.count_nonzero(overlap) / max(1.0, area) > 0.40:
                continue

            cv2.drawContours(occupied_mask, [cnt], -1, 255, thickness=-1)

            cand = CandidateRegion(
                id=region_id_counter,
                damage_type="candidate_pothole",
                contour=cnt,
                bounding_box=metrics["bounding_box"],
                centroid=metrics["centroid"],
                area_px=metrics["area"],
                perimeter_px=metrics["perimeter"],
                aspect_ratio=metrics["aspect_ratio"],
                circularity=metrics["circularity"],
                solidity=metrics["solidity"],
                extent=metrics["extent"],
                intensity_contrast=metrics["intensity_contrast"],
                confidence=confidence,
                confidence_reason=reason,
                mask=reg_mask,
            )
            candidate_regions.append(cand)
            region_id_counter += 1

    # --------------------------------------------------------------------------
    # STREAM B: Linear Gradient Ridges (Candidate Cracks)
    # --------------------------------------------------------------------------
    # Combine Canny edges with Black Hat transform (isolates dark valleys/crevices)
    blackhat = cv2.morphologyEx(
        clahe_img, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    )
    _, bh_thresh = cv2.threshold(blackhat, 18, 255, cv2.THRESH_BINARY)

    # Intersect or combine edge map with dark crevices
    crack_features = cv2.bitwise_or(canny_edges, bh_thresh)
    # Remove pixels already claimed by candidate potholes
    crack_features = cv2.bitwise_and(crack_features, cv2.bitwise_not(occupied_mask))

    # Dilate slightly to connect fractured crack segments
    crack_dilated = cv2.dilate(
        crack_features, cv2.getStructuringElement(cv2.MORPH_RECT, config.MORPH_CRACK_DILATE_KERNEL), iterations=1
    )

    crack_contours = find_contours(crack_dilated)
    for cnt in crack_contours:
        area = cv2.contourArea(cnt)
        if area < (min_area * 0.7) or (area / total_area) > config.MAX_CANDIDATE_AREA_RATIO:
            continue

        metrics = compute_shape_metrics(cnt, (h, w), gray_image=clahe_img)
        dtype, confidence, reason = classify_candidate(
            metrics,
            pothole_min_solidity=pothole_min_solidity,
            pothole_min_circularity=config.POTHOLE_MIN_CIRCULARITY,
            crack_max_solidity=crack_max_solidity,
            crack_max_circularity=config.CRACK_MAX_CIRCULARITY,
            contrast_threshold=contrast_thresh,
        )

        if dtype == "candidate_crack":
            reg_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(reg_mask, [cnt], -1, 255, thickness=-1)

            overlap = cv2.bitwise_and(reg_mask, occupied_mask)
            if np.count_nonzero(overlap) / max(1.0, area) > 0.40:
                continue

            cv2.drawContours(occupied_mask, [cnt], -1, 255, thickness=-1)

            cand = CandidateRegion(
                id=region_id_counter,
                damage_type="candidate_crack",
                contour=cnt,
                bounding_box=metrics["bounding_box"],
                centroid=metrics["centroid"],
                area_px=metrics["area"],
                perimeter_px=metrics["perimeter"],
                aspect_ratio=metrics["aspect_ratio"],
                circularity=metrics["circularity"],
                solidity=metrics["solidity"],
                extent=metrics["extent"],
                intensity_contrast=metrics["intensity_contrast"],
                confidence=confidence,
                confidence_reason=reason,
                mask=reg_mask,
            )
            candidate_regions.append(cand)
            region_id_counter += 1

    return candidate_regions
