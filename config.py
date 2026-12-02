"""Configuration settings, thresholds, severity weights, and constants.

All parameters for classical digital image processing, candidate classification,
severity scoring, and reporting are consolidated here.
"""

from typing import Dict, Any, Tuple

# ==============================================================================
# MANDATORY HONESTY & ETHICAL DISCLAIMER
# ==============================================================================
DISCLAIMER_TEXT = (
    "Results are unverified candidate regions and estimated relative severity "
    "from classical image processing. They may include false positives (shadows, "
    "patches, stains) or miss real damage. Depth and real-world size cannot be "
    "measured reliably without calibration. Manual inspection is required."
)

METHODOLOGY_NOTE = (
    "This system uses deterministic Digital Image Processing (DIP) techniques: "
    "grayscale transformation, bilateral filtering, CLAHE equalization, Canny edge "
    "detection, morphological filtering, and contour shape analysis. No deep learning, "
    "pre-trained models, or external cloud APIs are employed. All detections represent "
    "geometric candidates based on physical contrast and morphology."
)

# ==============================================================================
# FILE VALIDATION LIMITS
# ==============================================================================
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}

MAX_IMAGE_FILE_SIZE_MB = 25.0
MAX_VIDEO_FILE_SIZE_MB = 150.0

DEFAULT_IMAGE_RESIZE_WIDTH = 800
MIN_RESIZE_WIDTH = 400
MAX_RESIZE_WIDTH = 1920

# ==============================================================================
# PREPROCESSING PARAMETERS
# ==============================================================================
GAUSSIAN_BLUR_KERNEL = (5, 5)
GAUSSIAN_BLUR_SIGMA = 0.0

# Bilateral filter preserves sharp edges while smoothing asphalt noise
BILATERAL_FILTER_D = 9
BILATERAL_SIGMA_COLOR = 75
BILATERAL_SIGMA_SPACE = 75

MEDIAN_BLUR_KSIZE = 5

# Contrast Limited Adaptive Histogram Equalization
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID_SIZE = (8, 8)

# Edge Detection
CANNY_LOW_THRESHOLD = 50
CANNY_HIGH_THRESHOLD = 150

# ==============================================================================
# CANDIDATE DETECTION & CLASSIFICATION THRESHOLDS
# ==============================================================================
# Minimum and maximum area constraints (in pixels, scaled relative to 800px width)
MIN_CANDIDATE_AREA_PX = 200
MAX_CANDIDATE_AREA_RATIO = 0.35  # Ignore contours occupying >35% of image (e.g. sky/full road)

# Pothole Candidate Criteria:
# Typically dark, localized, relatively compact, moderately solid depressions
POTHOLE_MIN_SOLIDITY = 0.58
POTHOLE_MIN_CIRCULARITY = 0.18
POTHOLE_MIN_ASPECT_RATIO = 0.30
POTHOLE_MAX_ASPECT_RATIO = 3.20
POTHOLE_MIN_EXTENT = 0.30
POTHOLE_MIN_INTENSITY_CONTRAST = 10.0  # Must be darker than surrounding pavement

# Crack Candidate Criteria:
# Narrow, linear, tortuous, low solidity, elongated branching structures
CRACK_MAX_SOLIDITY = 0.62
CRACK_MAX_CIRCULARITY = 0.28
CRACK_MIN_ELONGATION = 2.00           # Major axis / Minor axis or aspect ratio deviation
CRACK_MIN_SKELETON_LENGTH_PX = 30.0
CRACK_MAX_AVG_WIDTH_PX = 30.0

# Morphological Kernels
MORPH_POTHOLE_CLOSE_KERNEL = (7, 7)
MORPH_CRACK_DILATE_KERNEL = (3, 3)

# ==============================================================================
# SENSITIVITY PRESETS
# ==============================================================================
# Allows the user to select high/balanced/conservative sensitivity in Streamlit
SENSITIVITY_PRESETS: Dict[str, Dict[str, Any]] = {
    "Balanced": {
        "canny_low": 50,
        "canny_high": 150,
        "min_area": 200,
        "contrast_threshold": 10.0,
        "pothole_min_solidity": 0.58,
        "crack_max_solidity": 0.62,
    },
    "High Sensitivity": {
        "canny_low": 35,
        "canny_high": 120,
        "min_area": 100,
        "contrast_threshold": 6.0,
        "pothole_min_solidity": 0.52,
        "crack_max_solidity": 0.68,
    },
    "Conservative (Fewer False Positives)": {
        "canny_low": 75,
        "canny_high": 180,
        "min_area": 350,
        "contrast_threshold": 15.0,
        "pothole_min_solidity": 0.65,
        "crack_max_solidity": 0.55,
    },
}

# ==============================================================================
# SEVERITY WEIGHTS & FORMULA PARAMETERS
# ==============================================================================
# Candidate Pothole Severity Factors (Sum of weights = 1.0):
# 1. Relative area (% of image/road area): larger depression = higher severity
# 2. Intensity contrast: deeper shadows usually create stronger contrast
# 3. Internal edge density: rough interior texture / loose aggregate inside hole
# 4. Irregularity: non-uniform contour perimeter indicating jagged fracture
POTHOLE_WEIGHT_AREA = 0.35
POTHOLE_WEIGHT_CONTRAST = 0.25
POTHOLE_WEIGHT_EDGE_DENSITY = 0.20
POTHOLE_WEIGHT_IRREGULARITY = 0.20

# Candidate Crack Severity Factors (Sum of weights = 1.0):
# 1. Skeleton length: longer fracture path = higher structural concern
# 2. Estimated average width: wider crack = deeper pavement deterioration
# 3. Crack density: concentration of fracture within bounding area
# 4. Spatial spread: distribution/span across the road surface
CRACK_WEIGHT_LENGTH = 0.35
CRACK_WEIGHT_WIDTH = 0.25
CRACK_WEIGHT_DENSITY = 0.20
CRACK_WEIGHT_SPREAD = 0.20

# Severity Level Score Boundaries (0 to 100)
SEVERITY_THRESHOLD_LOW = 35.0
SEVERITY_THRESHOLD_MODERATE = 65.0

# Road Surface Damage Index (RSDI) Normalization Constants
# RSDI combines total damaged surface area ratio with weighted average severity
RSDI_AREA_WEIGHT = 0.50
RSDI_SEVERITY_WEIGHT = 0.50
RSDI_AREA_SCALING_FACTOR = 400.0  # Scales damage area ratio (e.g. 10% damage = 40.0 component)

# ==============================================================================
# VIDEO TRACKING CONFIGURATION
# ==============================================================================
TRACKER_MAX_MISSED_FRAMES = 5
TRACKER_CENTROID_MAX_DISTANCE_PX = 65.0
TRACKER_MIN_IOU = 0.15

# Supported browser video codecs to attempt (in order of preference)
BROWSER_VIDEO_CODECS = ["avc1", "H264", "mp4v"]

# ==============================================================================
# VISUALIZATION & COLOR PALETTE
# ==============================================================================
# BGR Colors for OpenCV rendering
COLOR_POTHOLE_BGR = (0, 140, 255)       # Amber / Orange
COLOR_CRACK_BGR = (255, 200, 0)         # Cyan / Yellowish
COLOR_SEVERITY_LOW_BGR = (46, 204, 113) # Green
COLOR_SEVERITY_MOD_BGR = (24, 156, 243) # Orange-Yellow
COLOR_SEVERITY_HIGH_BGR = (40, 40, 235) # Red

# RGB Colors for Matplotlib and Streamlit charts
PALETTE_RGB = {
    "Pothole": (255, 140, 0),
    "Crack": (0, 200, 255),
    "Low": (46, 204, 113),
    "Moderate": (243, 156, 24),
    "High": (235, 40, 40),
}
