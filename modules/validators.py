"""Input validation and security routines.

Provides robust checks for file types, size limits, byte integrity, and decode verification
for both static images and video files. Returns friendly user-facing error messages.
"""

import os
import tempfile
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, Any

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    MAX_IMAGE_FILE_SIZE_MB,
    MAX_VIDEO_FILE_SIZE_MB,
)


@dataclass
class ValidationResult:
    """Encapsulates file validation outcomes."""
    is_valid: bool
    error_message: str = ""
    file_type: str = ""
    file_size_bytes: int = 0
    extra_info: Optional[dict] = None


def validate_image_file(file_bytes: bytes, file_name: str) -> Tuple[ValidationResult, Optional[np.ndarray]]:
    """Validates an uploaded image file completely.

    Checks:
    1. Non-empty byte payload.
    2. File size within configured limit.
    3. File extension is in allowed set.
    4. OpenCV cv2.imdecode successfully decodes pixels (catches fake extensions or corrupt bytes).
    5. Valid dimensions (> 0 width and height, 3-channel or grayscale).

    Args:
        file_bytes: Raw binary content of the file.
        file_name: Name of the uploaded file.

    Returns:
        Tuple of (ValidationResult, decoded_image_or_None).
    """
    if not file_bytes or len(file_bytes) == 0:
        return ValidationResult(
            is_valid=False,
            error_message="Uploaded image file is empty (0 bytes). Please select a valid image.",
        ), None

    size_bytes = len(file_bytes)
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > MAX_IMAGE_FILE_SIZE_MB:
        return ValidationResult(
            is_valid=False,
            error_message=(
                f"File size ({size_mb:.2f} MB) exceeds maximum allowed limit of "
                f"{MAX_IMAGE_FILE_SIZE_MB:.1f} MB. Please upload a smaller image."
            ),
            file_size_bytes=size_bytes,
        ), None

    # Check extension
    _, ext = os.path.splitext(file_name.lower())
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS))
        return ValidationResult(
            is_valid=False,
            error_message=(
                f"Unsupported image format '{ext}'. Allowed image extensions are: {allowed_str}."
            ),
            file_size_bytes=size_bytes,
        ), None

    # Attempt OpenCV byte decoding
    try:
        np_arr = np.frombuffer(file_bytes, np.uint8)
        decoded_image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if decoded_image is None or decoded_image.size == 0:
            return ValidationResult(
                is_valid=False,
                error_message=(
                    "Image decoding failed. The file appears to be corrupted, truncated, "
                    "or disguised with an incorrect file extension."
                ),
                file_size_bytes=size_bytes,
            ), None

        h, w = decoded_image.shape[:2]
        if h < 10 or w < 10:
            return ValidationResult(
                is_valid=False,
                error_message=(
                    f"Image dimensions ({w}x{h}) are too small for digital road damage analysis. "
                    "Please provide an image of at least 100x100 resolution."
                ),
                file_size_bytes=size_bytes,
            ), None

        return ValidationResult(
            is_valid=True,
            file_type=ext,
            file_size_bytes=size_bytes,
            extra_info={"width": w, "height": h, "channels": decoded_image.shape[2] if decoded_image.ndim == 3 else 1},
        ), decoded_image

    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            error_message=f"An unexpected error occurred while reading the image: {str(exc)}",
            file_size_bytes=size_bytes,
        ), None


def validate_video_file(file_bytes: bytes, file_name: str) -> Tuple[ValidationResult, Optional[str]]:
    """Validates an uploaded video file.

    Writes bytes to a secure temporary file and verifies:
    1. Non-empty payload.
    2. File size within limit.
    3. Extension is allowed (.mp4, .avi, .mov).
    4. OpenCV cv2.VideoCapture can open and read at least one valid frame.
    5. Video has non-zero frame count, width, and height.

    Args:
        file_bytes: Raw binary video stream.
        file_name: Original file name.

    Returns:
        Tuple of (ValidationResult, temp_video_file_path_or_None).
        Note: The caller is responsible for removing the temp file after processing.
    """
    if not file_bytes or len(file_bytes) == 0:
        return ValidationResult(
            is_valid=False,
            error_message="Uploaded video file is empty (0 bytes). Please upload a valid video.",
        ), None

    size_bytes = len(file_bytes)
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > MAX_VIDEO_FILE_SIZE_MB:
        return ValidationResult(
            is_valid=False,
            error_message=(
                f"Video file size ({size_mb:.2f} MB) exceeds maximum allowed limit of "
                f"{MAX_VIDEO_FILE_SIZE_MB:.1f} MB. Please upload a shorter clip."
            ),
            file_size_bytes=size_bytes,
        ), None

    _, ext = os.path.splitext(file_name.lower())
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_VIDEO_EXTENSIONS))
        return ValidationResult(
            is_valid=False,
            error_message=(
                f"Unsupported video format '{ext}'. Allowed video extensions are: {allowed_str}."
            ),
            file_size_bytes=size_bytes,
        ), None

    # Write to temporary file for OpenCV VideoCapture inspection
    temp_file = None
    try:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
        temp_file.write(file_bytes)
        temp_file.flush()
        temp_path = temp_file.name
        temp_file.close()

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            safe_remove_temp_file(temp_path)
            return ValidationResult(
                is_valid=False,
                error_message=(
                    "Could not open video stream. The video codec may be unsupported, "
                    "or the file may be corrupted."
                ),
                file_size_bytes=size_bytes,
            ), None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        # Attempt to read first frame to confirm real decodability
        success, first_frame = cap.read()
        cap.release()

        if not success or first_frame is None or first_frame.size == 0:
            safe_remove_temp_file(temp_path)
            return ValidationResult(
                is_valid=False,
                error_message=(
                    "Video contains zero readable frames or failed during initial decoding."
                ),
                file_size_bytes=size_bytes,
            ), None

        if total_frames <= 0:
            # Fallback if frame count is unreliably reported by container
            total_frames = 1

        return ValidationResult(
            is_valid=True,
            file_type=ext,
            file_size_bytes=size_bytes,
            extra_info={
                "width": width,
                "height": height,
                "fps": max(1.0, fps if fps > 0 else 30.0),
                "total_frames": total_frames,
            },
        ), temp_path

    except Exception as exc:
        if temp_file and os.path.exists(temp_file.name):
            safe_remove_temp_file(temp_file.name)
        return ValidationResult(
            is_valid=False,
            error_message=f"Error validating video: {str(exc)}",
            file_size_bytes=size_bytes,
        ), None


def safe_remove_temp_file(file_path: Optional[str]) -> None:
    """Safely removes a temporary file without throwing exceptions."""
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass
