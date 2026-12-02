"""Severity Analysis and Road Surface Damage Index (RSDI) Computation.

Computes mathematically transparent severity scores (0 to 100) exclusively from real
physical 2D measurements:
- Candidate Potholes: relative area, intensity contrast, interior edge density, irregularity.
- Candidate Cracks: skeleton length (morphological thinning), estimated average width
  (Euclidean distance transform), crack density, branching & spatial spread.

All outputs are labeled as 'estimated relative severity (unverified)'.
"""

import math
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np

import config
from modules.detection import CandidateRegion


def compute_morphological_skeleton(binary_mask: np.ndarray) -> np.ndarray:
    """Computes a 1-pixel thin skeleton using the classic Zhang-Suen morphological thinning.

    Vectorized with NumPy and OpenCV on a tight foreground ROI for high performance.
    Preserves 8-connectivity and medial topology without requiring opencv-contrib or deep learning.

    Args:
        binary_mask: Single-channel uint8 binary image (255 foreground, 0 background).

    Returns:
        Skeleton binary mask with 1-pixel thin lines (uint8, 0 and 255).
    """
    if binary_mask is None or cv2.countNonZero(binary_mask) == 0:
        return np.zeros_like(binary_mask)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(binary_mask)

    # Compute bounding box of foreground with 2px margin for border preservation
    x, y, w, h = cv2.boundingRect(np.vstack(contours))
    H, W = binary_mask.shape[:2]
    x1 = max(0, x - 2)
    y1 = max(0, y - 2)
    x2 = min(W, x + w + 2)
    y2 = min(H, y + h + 2)

    im = (binary_mask[y1:y2, x1:x2] > 0).astype(np.uint8)
    prev = np.zeros_like(im)
    max_iters = 60
    it = 0

    while it < max_iters:
        it += 1
        # Step 1
        p2 = np.pad(im[:-1, :], ((1, 0), (0, 0)))
        p3 = np.pad(im[:-1, 1:], ((1, 0), (0, 1)))
        p4 = np.pad(im[:, 1:], ((0, 0), (0, 1)))
        p5 = np.pad(im[1:, 1:], ((0, 1), (0, 1)))
        p6 = np.pad(im[1:, :], ((0, 1), (0, 0)))
        p7 = np.pad(im[1:, :-1], ((0, 1), (1, 0)))
        p8 = np.pad(im[:, :-1], ((0, 0), (1, 0)))
        p9 = np.pad(im[:-1, :-1], ((1, 0), (1, 0)))

        b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        a = (
            ((p2 == 0) & (p3 == 1)).astype(int)
            + ((p3 == 0) & (p4 == 1)).astype(int)
            + ((p4 == 0) & (p5 == 1)).astype(int)
            + ((p5 == 0) & (p6 == 1)).astype(int)
            + ((p6 == 0) & (p7 == 1)).astype(int)
            + ((p7 == 0) & (p8 == 1)).astype(int)
            + ((p8 == 0) & (p9 == 1)).astype(int)
            + ((p9 == 0) & (p2 == 1)).astype(int)
        )

        c1 = (im == 1) & (b >= 2) & (b <= 6) & (a == 1) & (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
        im[c1] = 0

        # Step 2
        p2 = np.pad(im[:-1, :], ((1, 0), (0, 0)))
        p3 = np.pad(im[:-1, 1:], ((1, 0), (0, 1)))
        p4 = np.pad(im[:, 1:], ((0, 0), (0, 1)))
        p5 = np.pad(im[1:, 1:], ((0, 1), (0, 1)))
        p6 = np.pad(im[1:, :], ((0, 1), (0, 0)))
        p7 = np.pad(im[1:, :-1], ((0, 1), (1, 0)))
        p8 = np.pad(im[:, :-1], ((0, 0), (1, 0)))
        p9 = np.pad(im[:-1, :-1], ((1, 0), (1, 0)))

        b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        a = (
            ((p2 == 0) & (p3 == 1)).astype(int)
            + ((p3 == 0) & (p4 == 1)).astype(int)
            + ((p4 == 0) & (p5 == 1)).astype(int)
            + ((p5 == 0) & (p6 == 1)).astype(int)
            + ((p6 == 0) & (p7 == 1)).astype(int)
            + ((p7 == 0) & (p8 == 1)).astype(int)
            + ((p8 == 0) & (p9 == 1)).astype(int)
            + ((p9 == 0) & (p2 == 1)).astype(int)
        )

        c2 = (im == 1) & (b >= 2) & (b <= 6) & (a == 1) & (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
        im[c2] = 0

        if np.array_equal(im, prev):
            break
        prev = im.copy()

    skeleton = np.zeros_like(binary_mask)
    skeleton[y1:y2, x1:x2] = (im * 255).astype(np.uint8)
    return skeleton


def estimate_crack_width(binary_mask: np.ndarray, skeleton: np.ndarray) -> float:
    """Estimates average crack width using the Euclidean Distance Transform.

    The distance transform assigns each foreground pixel its distance to the nearest
    background pixel (representing half-width along the medial axis / skeleton).

    Args:
        binary_mask: Binary mask of the crack.
        skeleton: 1-pixel skeleton mask.

    Returns:
        Estimated average width in pixels.
    """
    if cv2.countNonZero(binary_mask) == 0:
        return 0.0

    # cv2.DIST_L2 computes exact Euclidean distance
    dist_map = cv2.distanceTransform(binary_mask, cv2.DIST_L2, 5)

    skeleton_pixels = skeleton > 0
    if np.any(skeleton_pixels):
        avg_half_width = float(np.mean(dist_map[skeleton_pixels]))
        # Multiply by 2 for full transverse diameter/width
        return max(1.0, float(avg_half_width * 2.0))
    else:
        # Fallback if skeleton has no pixels: area / perimeter approximation
        area = float(cv2.countNonZero(binary_mask))
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perim = float(cv2.arcLength(contours[0], True)) if contours else 1.0
        return max(1.0, float((2.0 * area) / max(1.0, perim)))


def count_skeleton_branch_points(skeleton: np.ndarray) -> int:
    """Counts topological junction/branch points on a 1-pixel skeleton.

    A skeleton pixel with 3 or more 8-connected neighbors indicates a fracture fork.
    Adjacent branch pixels are clustered via connected components so each fork is counted once.

    Args:
        skeleton: Single-pixel skeleton mask.

    Returns:
        Count of branch junctions.
    """
    if cv2.countNonZero(skeleton) == 0:
        return 0

    # 3x3 convolution kernel with 0 at center counts 8-neighbors
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32)
    skel_binary = (skeleton > 0).astype(np.float32)
    neighbor_count = cv2.filter2D(skel_binary, -1, kernel)

    branch_pixels = ((skel_binary > 0) & (neighbor_count >= 3)).astype(np.uint8)
    num_labels, _ = cv2.connectedComponents(branch_pixels)
    return max(0, num_labels - 1)


def calculate_pothole_severity(
    region: CandidateRegion,
    canny_edges: np.ndarray,
    image_shape: Tuple[int, int],
) -> Tuple[float, str, Dict[str, float]]:
    """Calculates transparent severity score (0 to 100) for a candidate pothole.

    Inputs (from real physical measurements):
    1. Relative Area (% of image): Larger depression indicates greater hazard.
    2. Intensity Contrast: Deeper cavities cause darker shadows vs pavement.
    3. Internal Edge Density: Rough rubble/loose aggregate inside cavity.
    4. Irregularity: Combination of (1 - circularity) and (1 - solidity).

    Returns:
        Tuple of (score_0_to_100, severity_level, components_dict).
    """
    h_img, w_img = image_shape[:2]
    total_img_area = float(h_img * w_img)

    # 1. Relative area score (0 to 100, capped at 5% of total road surface)
    area_pct = (region.area_px / total_img_area) * 100.0
    score_area = min(100.0, (area_pct / 5.0) * 100.0)

    # 2. Contrast score (0 to 100, mapped up to 45 intensity difference)
    score_contrast = min(100.0, (max(0.0, region.intensity_contrast) / 45.0) * 100.0)

    # 3. Internal edge density (0 to 100)
    # Extract edges only inside the region's mask
    inside_edges = cv2.bitwise_and(canny_edges, region.mask)
    edge_px_count = float(np.count_nonzero(inside_edges))
    edge_density = edge_px_count / max(1.0, region.area_px)
    region.edge_density = edge_density
    score_edge_density = min(100.0, (edge_density / 0.20) * 100.0)

    # 4. Irregularity score (0 to 100)
    # Circularity and solidity in [0, 1]
    circ_penalty = max(0.0, 1.0 - region.circularity)
    solidity_penalty = max(0.0, 1.0 - region.solidity)
    score_irregularity = min(100.0, ((circ_penalty * 0.5) + (solidity_penalty * 0.5)) * 100.0)

    # Weighted sum
    total_score = (
        config.POTHOLE_WEIGHT_AREA * score_area
        + config.POTHOLE_WEIGHT_CONTRAST * score_contrast
        + config.POTHOLE_WEIGHT_EDGE_DENSITY * score_edge_density
        + config.POTHOLE_WEIGHT_IRREGULARITY * score_irregularity
    )
    total_score = max(0.0, min(100.0, round(total_score, 1)))

    if total_score < config.SEVERITY_THRESHOLD_LOW:
        level = "Low"
    elif total_score < config.SEVERITY_THRESHOLD_MODERATE:
        level = "Moderate"
    else:
        level = "High"

    components = {
        "area_pct": round(area_pct, 3),
        "score_area": round(score_area, 1),
        "contrast_val": round(region.intensity_contrast, 1),
        "score_contrast": round(score_contrast, 1),
        "edge_density": round(edge_density, 3),
        "score_edge_density": round(score_edge_density, 1),
        "score_irregularity": round(score_irregularity, 1),
    }

    return total_score, level, components


def calculate_crack_severity(
    region: CandidateRegion,
    image_shape: Tuple[int, int],
) -> Tuple[float, str, Dict[str, float]]:
    """Calculates transparent severity score (0 to 100) for a candidate crack.

    Inputs (from real physical measurements):
    1. Skeleton Length: 1-pixel morphological thinning length vs image diagonal.
    2. Estimated Average Width: Euclidean distance transform along medial axis.
    3. Crack Density: Crack area / bounding box area.
    4. Branching & Spread: Junction points and spatial bounding box diagonal span.

    Returns:
        Tuple of (score_0_to_100, severity_level, components_dict).
    """
    h_img, w_img = image_shape[:2]
    img_diagonal = math.hypot(w_img, h_img)

    # 1. Morphological thinning to compute skeleton
    skeleton = compute_morphological_skeleton(region.mask)
    skeleton_len = float(np.count_nonzero(skeleton))
    region.skeleton_length_px = skeleton_len

    # Normalized skeleton length score (mapped up to 35% of image diagonal)
    score_length = min(100.0, (skeleton_len / (img_diagonal * 0.35)) * 100.0)

    # 2. Estimated average width via distance transform
    avg_width = estimate_crack_width(region.mask, skeleton)
    region.estimated_width_px = avg_width
    score_width = min(100.0, (avg_width / 18.0) * 100.0)

    # 3. Crack density within bounding box
    bx, by, bw, bh = region.bounding_box
    bbox_area = float(max(1, bw * bh))
    crack_density = region.area_px / bbox_area
    score_density = min(100.0, (crack_density / 0.40) * 100.0)

    # 4. Branching & Spatial spread
    branch_count = count_skeleton_branch_points(skeleton)
    region.branch_points_count = branch_count

    bbox_diagonal = math.hypot(bw, bh)
    spread_ratio = bbox_diagonal / max(1.0, img_diagonal)
    score_spread = min(100.0, (spread_ratio / 0.45) * 80.0 + min(20.0, branch_count * 4.0))

    # Weighted sum
    total_score = (
        config.CRACK_WEIGHT_LENGTH * score_length
        + config.CRACK_WEIGHT_WIDTH * score_width
        + config.CRACK_WEIGHT_DENSITY * score_density
        + config.CRACK_WEIGHT_SPREAD * score_spread
    )
    total_score = max(0.0, min(100.0, round(total_score, 1)))

    if total_score < config.SEVERITY_THRESHOLD_LOW:
        level = "Low"
    elif total_score < config.SEVERITY_THRESHOLD_MODERATE:
        level = "Moderate"
    else:
        level = "High"

    components = {
        "skeleton_length_px": round(skeleton_len, 1),
        "score_length": round(score_length, 1),
        "estimated_width_px": round(avg_width, 1),
        "score_width": round(score_width, 1),
        "crack_density": round(crack_density, 3),
        "score_density": round(score_density, 1),
        "branch_count": branch_count,
        "score_spread": round(score_spread, 1),
    }

    return total_score, level, components


def apply_scale_calibration(
    regions: List[CandidateRegion],
    cm_per_pixel: Optional[float],
) -> None:
    """Converts 2D pixel measurements into estimated real-world metrics if scale is provided.

    Limits & Honesty:
    - Without multi-view geometry or calibrated fiducials, sizes are purely approximate.
    - Labeled 'approximate, depends on user-supplied scale'.

    Args:
        regions: List of CandidateRegion objects.
        cm_per_pixel: User-provided scale factor (centimeters per pixel).
    """
    if cm_per_pixel is None or cm_per_pixel <= 0.0:
        for r in regions:
            r.approx_real_area_cm2 = None
            r.approx_real_length_cm = None
            r.approx_real_width_mm = None
        return

    for r in regions:
        # Area in cm^2 = pixels * (scale^2)
        r.approx_real_area_cm2 = round(r.area_px * (cm_per_pixel ** 2), 2)

        if r.damage_type == "candidate_pothole":
            # For potholes, length can be represented by equivalent circular diameter
            equiv_diam_px = 2.0 * math.sqrt(r.area_px / math.pi)
            r.approx_real_length_cm = round(equiv_diam_px * cm_per_pixel, 2)
            r.approx_real_width_mm = None
        else:
            # For cracks, length is skeleton length, width is distance transform width
            r.approx_real_length_cm = round(r.skeleton_length_px * cm_per_pixel, 2)
            # Width in mm = width_px * scale * 10
            r.approx_real_width_mm = round(r.estimated_width_px * cm_per_pixel * 10.0, 2)


def compute_road_surface_damage_index(
    regions: List[CandidateRegion],
    total_image_pixels: int,
) -> Tuple[float, str, Dict[str, float]]:
    """Computes the overall Road Surface Damage Index (RSDI) from 0 to 100.

    Formula:
    RSDI = (w_area * Area_Component) + (w_severity * Severity_Component)
    - Area_Component: Scaled damaged surface percentage.
    - Severity_Component: Mean severity score of detected candidate regions.

    Args:
        regions: Detected candidate damage regions.
        total_image_pixels: Total pixel count of the analyzed area.

    Returns:
        Tuple of (rsdi_score, status_category, breakdown_dict).
    """
    if not regions or total_image_pixels <= 0:
        return 0.0, "Good (No candidate damage detected)", {
            "total_damaged_pixels": 0,
            "damage_area_pct": 0.0,
            "area_component": 0.0,
            "severity_component": 0.0,
        }

    total_damage_px = sum(r.area_px for r in regions)
    damage_area_pct = (total_damage_px / float(total_image_pixels)) * 100.0

    # Area component scaled by RSDI_AREA_SCALING_FACTOR
    area_component = min(100.0, (damage_area_pct / 100.0) * config.RSDI_AREA_SCALING_FACTOR)

    # Average severity score
    mean_severity = float(np.mean([r.severity_score for r in regions]))

    rsdi = (config.RSDI_AREA_WEIGHT * area_component) + (config.RSDI_SEVERITY_WEIGHT * mean_severity)
    rsdi = max(0.0, min(100.0, round(rsdi, 1)))

    if rsdi <= 25.0:
        status = "Good (Candidate minor wear)"
    elif rsdi <= 50.0:
        status = "Fair (Candidate moderate wear)"
    elif rsdi <= 75.0:
        status = "Poor (Candidate substantial damage)"
    else:
        status = "Critical (Candidate severe degradation)"

    breakdown = {
        "total_damaged_pixels": int(total_damage_px),
        "damage_area_pct": round(damage_area_pct, 3),
        "area_component": round(area_component, 1),
        "severity_component": round(mean_severity, 1),
        "rsdi": rsdi,
    }

    return rsdi, status, breakdown
