"""Digital Image Preprocessing Pipeline.

Each step in the classical computer vision pipeline is implemented as an independent,
reusable, well-typed, and documented function. Intermediate stages can be inspected
for educational and diagnostic purposes.
"""

from typing import Tuple, Dict, Any, Optional
import cv2
import numpy as np

from config import (
    DEFAULT_IMAGE_RESIZE_WIDTH,
    GAUSSIAN_BLUR_KERNEL,
    GAUSSIAN_BLUR_SIGMA,
    BILATERAL_FILTER_D,
    BILATERAL_SIGMA_COLOR,
    BILATERAL_SIGMA_SPACE,
    MEDIAN_BLUR_KSIZE,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    CANNY_LOW_THRESHOLD,
    CANNY_HIGH_THRESHOLD,
)


def resize_image(image: np.ndarray, target_width: int = DEFAULT_IMAGE_RESIZE_WIDTH) -> Tuple[np.ndarray, float]:
    """Resizes an image while preserving the aspect ratio.

    Args:
        image: Source image as a NumPy array (H x W x C or H x W).
        target_width: Desired width in pixels. If image is smaller or equal,
                      or target_width <= 0, returns original copy.

    Returns:
        Tuple of (resized_image, scale_factor).
        scale_factor = new_dimension / original_dimension.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot resize an empty or None image.")

    h, w = image.shape[:2]
    if target_width <= 0 or w == target_width:
        return image.copy(), 1.0

    scale = target_width / float(w)
    target_height = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC

    resized = cv2.resize(image, (target_width, target_height), interpolation=interpolation)
    return resized, scale


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Converts a BGR or RGB image to single-channel 8-bit grayscale.

    Args:
        image: Input image array.

    Returns:
        Grayscale image (uint8, shape H x W).
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot convert an empty image to grayscale.")

    if image.ndim == 2:
        return image.copy()
    elif image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def apply_gaussian_blur(
    gray: np.ndarray,
    kernel_size: Tuple[int, int] = GAUSSIAN_BLUR_KERNEL,
    sigma: float = GAUSSIAN_BLUR_SIGMA,
) -> np.ndarray:
    """Applies Gaussian smoothing to suppress high-frequency sensor noise.

    Args:
        gray: Single-channel grayscale image.
        kernel_size: Width and height of Gaussian kernel (must be odd, positive).
        sigma: Gaussian kernel standard deviation in X and Y directions.

    Returns:
        Smoothed grayscale image.
    """
    kx = kernel_size[0] if kernel_size[0] % 2 == 1 else kernel_size[0] + 1
    ky = kernel_size[1] if kernel_size[1] % 2 == 1 else kernel_size[1] + 1
    return cv2.GaussianBlur(gray, (kx, ky), sigmaX=sigma, sigmaY=sigma)


def apply_noise_removal(
    gray: np.ndarray,
    method: str = "bilateral",
    diameter: int = BILATERAL_FILTER_D,
    sigma_color: float = BILATERAL_SIGMA_COLOR,
    sigma_space: float = BILATERAL_SIGMA_SPACE,
    median_ksize: int = MEDIAN_BLUR_KSIZE,
) -> np.ndarray:
    """Applies edge-preserving or rank-based noise removal.

    Bilateral filtering smooths pavement grain while preserving sharp crack boundaries.
    Median filtering removes salt-and-pepper artifacts.

    Args:
        gray: Grayscale image.
        method: 'bilateral' or 'median'.
        diameter: Diameter of pixel neighborhood for bilateral filter.
        sigma_color: Filter sigma in color space for bilateral filter.
        sigma_space: Filter sigma in coordinate space for bilateral filter.
        median_ksize: Aperture linear size for median filter (must be odd).

    Returns:
        Filtered grayscale image.
    """
    if method.lower() == "bilateral":
        return cv2.bilateralFilter(gray, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    elif method.lower() == "median":
        k = median_ksize if median_ksize % 2 == 1 else median_ksize + 1
        return cv2.medianBlur(gray, k)
    else:
        # Default fallback to bilateral
        return cv2.bilateralFilter(gray, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE,
) -> np.ndarray:
    """Enhances local contrast using Contrast Limited Adaptive Histogram Equalization.

    Prevents over-amplification of noise while bringing out subtle fractures and
    dark road depression boundaries under uneven lighting conditions.

    Args:
        gray: Grayscale image.
        clip_limit: Threshold for contrast limiting.
        tile_grid_size: Number of contextual tiles in row and column.

    Returns:
        Contrast-enhanced grayscale image.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def detect_edges_canny(
    image: np.ndarray,
    low_threshold: int = CANNY_LOW_THRESHOLD,
    high_threshold: int = CANNY_HIGH_THRESHOLD,
) -> np.ndarray:
    """Detects intensity gradient discontinuities using the multi-stage Canny operator.

    Args:
        image: Grayscale or filtered image.
        low_threshold: First hysteresis threshold for edge linking.
        high_threshold: Second hysteresis threshold for strong edge segments.

    Returns:
        Binary edge mask (255 for edges, 0 for background).
    """
    return cv2.Canny(image, threshold1=low_threshold, threshold2=high_threshold)


def apply_thresholding(
    gray: np.ndarray,
    method: str = "otsu",
    invert: bool = True,
    block_size: int = 19,
    c_val: int = 5,
) -> np.ndarray:
    """Applies global or adaptive binarization to segment candidate road damage regions.

    Inverts by default so dark road anomalies (potholes/cracks) become white (255) foreground.

    Args:
        gray: Grayscale image.
        method: 'otsu', 'adaptive_gaussian', or 'adaptive_mean'.
        invert: Whether to invert (dark regions -> white foreground).
        block_size: Size of pixel neighborhood for adaptive thresholding.
        c_val: Constant subtracted from mean/weighted mean.

    Returns:
        Binarized uint8 mask.
    """
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY

    if method.lower() == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, thresh_type | cv2.THRESH_OTSU)
        return binary
    elif method.lower() == "adaptive_gaussian":
        bs = block_size if block_size % 2 == 1 else block_size + 1
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, bs, c_val
        )
    elif method.lower() == "adaptive_mean":
        bs = block_size if block_size % 2 == 1 else block_size + 1
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, thresh_type, bs, c_val
        )
    else:
        # Default to Otsu
        _, binary = cv2.threshold(gray, 0, 255, thresh_type | cv2.THRESH_OTSU)
        return binary


def apply_morphology(
    binary_mask: np.ndarray,
    operation: str = "close",
    kernel_size: Tuple[int, int] = (5, 5),
    iterations: int = 1,
) -> np.ndarray:
    """Performs mathematical morphology operations to refine candidate masks.

    - 'close': Dilation followed by erosion (bridges small interior gaps and holes).
    - 'open': Erosion followed by dilation (eliminates small isolated noise specs).
    - 'dilate': Expands white foreground boundaries.
    - 'erode': Shrinks white foreground boundaries.

    Args:
        binary_mask: Binarized uint8 mask (0 and 255).
        operation: 'open', 'close', 'dilate', or 'erode'.
        kernel_size: (width, height) of morphological structuring element.
        iterations: Repetition count.

    Returns:
        Refined binary mask.
    """
    kx = max(1, kernel_size[0])
    ky = max(1, kernel_size[1])
    element = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))

    op_map = {
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
        "dilate": cv2.MORPH_DILATE,
        "erode": cv2.MORPH_ERODE,
    }

    morph_op = op_map.get(operation.lower(), cv2.MORPH_CLOSE)
    return cv2.morphologyEx(binary_mask, morph_op, element, iterations=iterations)


def run_preprocessing_pipeline(
    image: np.ndarray,
    target_width: int = DEFAULT_IMAGE_RESIZE_WIDTH,
    canny_low: int = CANNY_LOW_THRESHOLD,
    canny_high: int = CANNY_HIGH_THRESHOLD,
    clahe_clip: float = CLAHE_CLIP_LIMIT,
) -> Dict[str, Any]:
    """Executes the full deterministic DIP preprocessing pipeline.

    Returns all intermediate image states in a structured dictionary so they can
    be inspected, displayed side-by-side, or audited.

    Args:
        image: Input BGR image array.
        target_width: Desired analysis width.
        canny_low: Lower Canny threshold.
        canny_high: Upper Canny threshold.
        clahe_clip: CLAHE contrast clip limit.

    Returns:
        Dictionary containing:
        - 'resized_bgr': Resized color image.
        - 'scale_factor': Resolution scale factor.
        - 'gray': Initial grayscale.
        - 'gaussian_blur': Gaussian filtered grayscale.
        - 'bilateral': Edge-preserving bilateral filtered image.
        - 'clahe': Contrast equalized image.
        - 'canny_edges': Canny edge map.
        - 'adaptive_thresh': Inverted adaptive thresholding (for dark areas).
        - 'morph_closed': Morphologically closed binary mask.
    """
    resized_bgr, scale = resize_image(image, target_width)
    gray = convert_to_grayscale(resized_bgr)
    gblur = apply_gaussian_blur(gray)
    bilateral = apply_noise_removal(gblur, method="bilateral")
    clahe_img = apply_clahe(bilateral, clip_limit=clahe_clip)
    edges = detect_edges_canny(clahe_img, low_threshold=canny_low, high_threshold=canny_high)
    adaptive_thresh = apply_thresholding(clahe_img, method="adaptive_gaussian", invert=True, block_size=21, c_val=7)
    morph_closed = apply_morphology(adaptive_thresh, operation="close", kernel_size=(5, 5))

    return {
        "resized_bgr": resized_bgr,
        "scale_factor": scale,
        "gray": gray,
        "gaussian_blur": gblur,
        "bilateral": bilateral,
        "clahe": clahe_img,
        "canny_edges": edges,
        "adaptive_thresh": adaptive_thresh,
        "morph_closed": morph_closed,
    }
