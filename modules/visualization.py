"""Visualization, Annotation, and Matplotlib Plotting utilities.

Draws high-contrast bounding boxes, contours, and severity badges on images and frames,
and renders Matplotlib diagnostic charts for severity distribution, pipeline stages,
and video timeline progression.
"""

import os
import tempfile
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()

from typing import List, Tuple, Dict, Any, Optional
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless backend for web app compatibility
import matplotlib.pyplot as plt

import config
from modules.detection import CandidateRegion


def get_severity_color_bgr(severity_level: str) -> Tuple[int, int, int]:
    """Returns BGR color tuple corresponding to severity level."""
    if severity_level == "High":
        return config.COLOR_SEVERITY_HIGH_BGR
    elif severity_level == "Moderate":
        return config.COLOR_SEVERITY_MOD_BGR
    else:
        return config.COLOR_SEVERITY_LOW_BGR


def annotate_image(
    image: np.ndarray,
    candidate_regions: List[CandidateRegion],
    assigned_track_ids: Optional[Dict[int, int]] = None,
    show_boxes: bool = True,
    show_contours: bool = True,
    show_labels: bool = True,
    alpha_mask: float = 0.25,
) -> np.ndarray:
    """Draws candidate contours, bounding boxes, and severity labels onto an image.

    Args:
        image: Source BGR image.
        candidate_regions: List of CandidateRegion instances.
        assigned_track_ids: Optional mapping from region.id -> track_id (for videos).
        show_boxes: Whether to draw bounding rectangles.
        show_contours: Whether to draw contour outlines and transparent fill.
        show_labels: Whether to render text badges with type, severity score, and confidence.
        alpha_mask: Transparency factor for filled contour highlighting.

    Returns:
        Annotated BGR image copy.
    """
    annotated = image.copy()
    overlay = image.copy()

    for region in candidate_regions:
        # Determine base colors
        if region.damage_type == "candidate_pothole":
            base_color = config.COLOR_POTHOLE_BGR
            type_label = "Pothole"
        else:
            base_color = config.COLOR_CRACK_BGR
            type_label = "Crack"

        sev_color = get_severity_color_bgr(region.severity_level)

        # 1. Fill contour on overlay for semi-transparent highlight
        if show_contours and region.contour is not None:
            cv2.drawContours(overlay, [region.contour], -1, base_color, thickness=-1)

    # Blend overlay with original
    if show_contours:
        cv2.addWeighted(overlay, alpha_mask, annotated, 1.0 - alpha_mask, 0, annotated)

    # 2. Draw solid boundaries, bounding boxes, and badges
    for region in candidate_regions:
        if region.damage_type == "candidate_pothole":
            base_color = config.COLOR_POTHOLE_BGR
            type_label = "Pothole"
        else:
            base_color = config.COLOR_CRACK_BGR
            type_label = "Crack"

        sev_color = get_severity_color_bgr(region.severity_level)

        # Draw contour boundary line
        if show_contours and region.contour is not None:
            cv2.drawContours(annotated, [region.contour], -1, base_color, thickness=2)

        # Draw bounding rectangle
        bx, by, bw, bh = region.bounding_box
        if show_boxes:
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), sev_color, thickness=2)

        # Render label badge
        if show_labels:
            track_prefix = ""
            if assigned_track_ids and region.id in assigned_track_ids:
                track_prefix = f"T{assigned_track_ids[region.id]} "
            else:
                track_prefix = f"#{region.id} "

            label_text = f"{track_prefix}{type_label} [{region.severity_level[0]}:{region.severity_score:.0f}] ({region.confidence[0]})"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.45
            thickness = 1
            (txt_w, txt_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

            # Position pill above box or inside if near top border
            pill_y1 = max(0, by - txt_h - 6)
            pill_y2 = pill_y1 + txt_h + 6
            pill_x1 = max(0, bx)
            pill_x2 = min(annotated.shape[1], pill_x1 + txt_w + 8)

            # Draw dark pill background
            cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x2, pill_y2), (20, 20, 20), thickness=-1)
            # Draw color-coded severity left border
            cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x1 + 4, pill_y2), sev_color, thickness=-1)

            # Draw white text
            text_pos = (pill_x1 + 7, pill_y2 - 4)
            cv2.putText(annotated, label_text, text_pos, font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return annotated


def plot_severity_distribution(
    low_count: int,
    mod_count: int,
    high_count: int,
    title: str = "Estimated Severity Distribution",
) -> plt.Figure:
    """Generates a clean Matplotlib bar chart showing severity distribution."""
    fig, ax = plt.subplots(figsize=(6, 3.5), dpi=100)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")

    categories = ["Low", "Moderate", "High"]
    counts = [low_count, mod_count, high_count]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]

    bars = ax.bar(categories, counts, color=colors, width=0.55, edgecolor="#ffffff", linewidth=0.5)

    ax.set_ylabel("Candidate Count", color="#e6edf3", fontsize=10)
    ax.set_title(title, color="#e6edf3", fontsize=11, fontweight="bold", pad=12)
    ax.tick_params(colors="#e6edf3", labelsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.25, color="#ffffff")

    # Add numeric count label on top of each bar
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.05,
            f"{int(h)}",
            ha="center",
            va="bottom",
            color="#e6edf3",
            fontsize=9,
            fontweight="bold",
        )

    # Set integer y-ticks
    max_count = max(counts) if counts else 1
    ax.set_ylim(0, max(4, max_count + 1))
    fig.tight_layout()
    return fig


def plot_frame_detection_timeline(
    frame_indices: List[int],
    pothole_counts: List[int],
    crack_counts: List[int],
) -> plt.Figure:
    """Plots candidate detections over video frames timeline."""
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=100)
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#161b22")

    ax.plot(
        frame_indices,
        pothole_counts,
        label="Candidate Potholes",
        color="#ff8c00",
        linewidth=2,
        marker="o",
        markersize=4,
    )
    ax.plot(
        frame_indices,
        crack_counts,
        label="Candidate Cracks",
        color="#00c8ff",
        linewidth=2,
        marker="s",
        markersize=4,
    )

    ax.set_xlabel("Video Frame Index", color="#e6edf3", fontsize=10)
    ax.set_ylabel("Detections / Frame", color="#e6edf3", fontsize=10)
    ax.set_title("Frame-Wise Candidate Detections", color="#e6edf3", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors="#e6edf3", labelsize=9)
    ax.grid(True, linestyle="--", alpha=0.2, color="#ffffff")
    legend = ax.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=9)
    fig.tight_layout()
    return fig


def create_pipeline_stages_grid(preprocessed_data: Dict[str, Any]) -> plt.Figure:
    """Creates a 2x3 diagnostic grid of intermediate digital image processing stages."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), dpi=100)
    fig.patch.set_facecolor("#0e1117")

    stages = [
        ("1. Original Resized", cv2.cvtColor(preprocessed_data["resized_bgr"], cv2.COLOR_BGR2RGB), None),
        ("2. Grayscale & Blur", preprocessed_data["gaussian_blur"], "gray"),
        ("3. CLAHE Contrast", preprocessed_data["clahe"], "gray"),
        ("4. Canny Edge Map", preprocessed_data["canny_edges"], "gray"),
        ("5. Adaptive Threshold", preprocessed_data["adaptive_thresh"], "gray"),
        ("6. Morphology (Closed)", preprocessed_data["morph_closed"], "gray"),
    ]

    for ax, (title, img, cmap) in zip(axes.flat, stages):
        ax.set_facecolor("#161b22")
        if cmap:
            ax.imshow(img, cmap=cmap)
        else:
            ax.imshow(img)
        ax.set_title(title, color="#e6edf3", fontsize=9, fontweight="bold", pad=5)
        ax.axis("off")

    fig.tight_layout()
    return fig
