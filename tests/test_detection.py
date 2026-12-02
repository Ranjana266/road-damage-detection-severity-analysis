"""Unit tests for modules.detection."""

import unittest
import numpy as np
import cv2

from modules.detection import (
    find_contours,
    compute_shape_metrics,
    classify_candidate,
    detect_candidate_regions,
)
from modules.preprocessing import run_preprocessing_pipeline


class TestDetection(unittest.TestCase):

    def setUp(self):
        # Create a 200x200 binary image with a circular blob
        self.blob_mask = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(self.blob_mask, (100, 100), 30, 255, -1)

        # Create a 200x200 binary image with an elongated line
        self.line_mask = np.zeros((200, 200), dtype=np.uint8)
        cv2.line(self.line_mask, (20, 20), (180, 180), 255, 4)

    def test_find_contours(self):
        contours = find_contours(self.blob_mask)
        self.assertGreater(len(contours), 0)
        area = cv2.contourArea(contours[0])
        # Expected area of circle with r=30 is ~2827
        self.assertAlmostEqual(area, np.pi * 30 * 30, delta=100)

    def test_compute_shape_metrics(self):
        contours = find_contours(self.blob_mask)
        metrics = compute_shape_metrics(contours[0], (200, 200))
        self.assertIn("solidity", metrics)
        self.assertIn("circularity", metrics)
        self.assertIn("aspect_ratio", metrics)
        # Circle should have high circularity (> 0.70) and high solidity (> 0.90)
        self.assertGreater(metrics["circularity"], 0.70)
        self.assertGreater(metrics["solidity"], 0.90)

    def test_classify_pothole_vs_crack(self):
        # Mock pothole metrics
        pothole_metrics = {
            "area": 1200.0,
            "perimeter": 130.0,
            "solidity": 0.88,
            "circularity": 0.75,
            "aspect_ratio": 1.1,
            "extent": 0.65,
            "intensity_contrast": 25.0,
        }
        dtype, conf, reason = classify_candidate(pothole_metrics)
        self.assertEqual(dtype, "candidate_pothole")
        self.assertIn(conf, ["Medium", "Low"])

        # Mock crack metrics
        crack_metrics = {
            "area": 400.0,
            "perimeter": 320.0,
            "solidity": 0.35,
            "circularity": 0.08,
            "aspect_ratio": 4.5,
            "extent": 0.15,
            "intensity_contrast": 10.0,
        }
        dtype_c, conf_c, reason_c = classify_candidate(crack_metrics)
        self.assertEqual(dtype_c, "candidate_crack")

    def test_detect_candidate_regions(self):
        # Create realistic synthetic pavement image
        img = np.full((300, 400, 3), 130, dtype=np.uint8)
        # Draw dark pothole
        cv2.circle(img, (200, 150), 30, (30, 30, 30), -1)

        prep_data = run_preprocessing_pipeline(img, target_width=400)
        candidates = detect_candidate_regions(prep_data)
        # We should find at least 1 candidate region
        self.assertGreaterEqual(len(candidates), 1)
        # Check that honesty rules hold: confidence is never "High"
        for c in candidates:
            self.assertIn(c.confidence, ["Medium", "Low"])
            self.assertIn(c.damage_type, ["candidate_pothole", "candidate_crack"])


if __name__ == "__main__":
    unittest.main()
