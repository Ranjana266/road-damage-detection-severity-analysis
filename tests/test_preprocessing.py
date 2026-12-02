"""Unit tests for modules.preprocessing."""

import unittest
import numpy as np
import cv2

from modules.preprocessing import (
    resize_image,
    convert_to_grayscale,
    apply_gaussian_blur,
    apply_noise_removal,
    apply_clahe,
    detect_edges_canny,
    apply_thresholding,
    apply_morphology,
    run_preprocessing_pipeline,
)


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        # Create a synthetic 200x300 BGR test image
        self.bgr_img = np.full((200, 300, 3), 120, dtype=np.uint8)
        # Add a dark circular spot (simulated pothole)
        cv2.circle(self.bgr_img, (150, 100), 25, (40, 40, 40), -1)
        # Add a dark line (simulated crack)
        cv2.line(self.bgr_img, (50, 50), (90, 160), (30, 30, 30), 3)

    def test_resize_image(self):
        resized, scale = resize_image(self.bgr_img, target_width=150)
        self.assertEqual(resized.shape[1], 150)
        self.assertEqual(resized.shape[0], 100)
        self.assertAlmostEqual(scale, 0.5)

    def test_convert_to_grayscale(self):
        gray = convert_to_grayscale(self.bgr_img)
        self.assertEqual(gray.ndim, 2)
        self.assertEqual(gray.shape, (200, 300))

    def test_gaussian_blur(self):
        gray = convert_to_grayscale(self.bgr_img)
        blurred = apply_gaussian_blur(gray, kernel_size=(5, 5))
        self.assertEqual(blurred.shape, gray.shape)
        self.assertEqual(blurred.dtype, np.uint8)

    def test_noise_removal_bilateral_and_median(self):
        gray = convert_to_grayscale(self.bgr_img)
        bilat = apply_noise_removal(gray, method="bilateral")
        self.assertEqual(bilat.shape, gray.shape)

        med = apply_noise_removal(gray, method="median")
        self.assertEqual(med.shape, gray.shape)

    def test_clahe(self):
        gray = convert_to_grayscale(self.bgr_img)
        clahe_res = apply_clahe(gray, clip_limit=2.0)
        self.assertEqual(clahe_res.shape, gray.shape)
        self.assertEqual(clahe_res.dtype, np.uint8)

    def test_canny_edges(self):
        gray = convert_to_grayscale(self.bgr_img)
        edges = detect_edges_canny(gray, low_threshold=30, high_threshold=100)
        self.assertEqual(edges.shape, gray.shape)
        # Edges should be binary (0 or 255)
        unique_vals = set(np.unique(edges))
        self.assertTrue(unique_vals.issubset({0, 255}))

    def test_thresholding(self):
        gray = convert_to_grayscale(self.bgr_img)
        otsu = apply_thresholding(gray, method="otsu", invert=True)
        self.assertEqual(otsu.shape, gray.shape)
        self.assertTrue(set(np.unique(otsu)).issubset({0, 255}))

        adaptive = apply_thresholding(gray, method="adaptive_gaussian", invert=True)
        self.assertEqual(adaptive.shape, gray.shape)

    def test_morphology(self):
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[40:60, 40:60] = 255
        closed = apply_morphology(mask, operation="close", kernel_size=(3, 3))
        self.assertEqual(closed.shape, mask.shape)

    def test_full_pipeline(self):
        stages = run_preprocessing_pipeline(self.bgr_img, target_width=150)
        expected_keys = [
            "resized_bgr", "scale_factor", "gray", "gaussian_blur",
            "bilateral", "clahe", "canny_edges", "adaptive_thresh", "morph_closed"
        ]
        for key in expected_keys:
            self.assertIn(key, stages)


if __name__ == "__main__":
    unittest.main()
