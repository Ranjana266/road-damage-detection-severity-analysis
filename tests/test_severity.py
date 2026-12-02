"""Unit tests for modules.severity."""

import unittest
import numpy as np
import cv2

from modules.detection import CandidateRegion
from modules.severity import (
    compute_morphological_skeleton,
    estimate_crack_width,
    count_skeleton_branch_points,
    calculate_pothole_severity,
    calculate_crack_severity,
    compute_road_surface_damage_index,
    apply_scale_calibration,
)


class TestSeverity(unittest.TestCase):

    def setUp(self):
        # Create a synthetic crack mask (line with a branch)
        self.crack_mask = np.zeros((150, 150), dtype=np.uint8)
        cv2.line(self.crack_mask, (20, 75), (130, 75), 255, 6)
        cv2.line(self.crack_mask, (75, 75), (75, 120), 255, 6)

        # Create a synthetic pothole candidate region
        mask_pot = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(mask_pot, (100, 100), 25, 255, -1)
        cnts, _ = cv2.findContours(mask_pot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        self.pothole_region = CandidateRegion(
            id=1,
            damage_type="candidate_pothole",
            contour=cnts[0],
            bounding_box=(75, 75, 50, 50),
            centroid=(100, 100),
            area_px=float(cv2.contourArea(cnts[0])),
            perimeter_px=float(cv2.arcLength(cnts[0], True)),
            aspect_ratio=1.0,
            circularity=0.85,
            solidity=0.95,
            extent=0.78,
            intensity_contrast=30.0,
            confidence="Medium",
            confidence_reason="Valid test pothole",
            mask=mask_pot,
        )

    def test_morphological_skeleton(self):
        skel = compute_morphological_skeleton(self.crack_mask)
        self.assertEqual(skel.shape, self.crack_mask.shape)
        # Skeleton should be strictly thinner than original mask
        self.assertLess(np.count_nonzero(skel), np.count_nonzero(self.crack_mask))

    def test_estimate_crack_width(self):
        skel = compute_morphological_skeleton(self.crack_mask)
        width = estimate_crack_width(self.crack_mask, skel)
        # We drew a line with thickness 6, so measured width should be close to ~6px
        self.assertGreaterEqual(width, 3.0)
        self.assertLessEqual(width, 10.0)

    def test_skeleton_branch_points(self):
        skel = compute_morphological_skeleton(self.crack_mask)
        branches = count_skeleton_branch_points(skel)
        # A T-junction has 1 branch point
        self.assertGreaterEqual(branches, 1)

    def test_calculate_pothole_severity(self):
        canny_edges = np.zeros((200, 200), dtype=np.uint8)
        # Put some edges inside pothole
        cv2.circle(canny_edges, (100, 100), 10, 255, 1)

        score, level, comps = calculate_pothole_severity(
            self.pothole_region, canny_edges, (200, 200)
        )
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)
        self.assertIn(level, ["Low", "Moderate", "High"])
        self.assertIn("score_area", comps)
        self.assertIn("score_contrast", comps)

    def test_calculate_crack_severity(self):
        cnts, _ = cv2.findContours(self.crack_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        crack_region = CandidateRegion(
            id=2,
            damage_type="candidate_crack",
            contour=cnts[0],
            bounding_box=(20, 75, 110, 50),
            centroid=(75, 80),
            area_px=float(cv2.contourArea(cnts[0])),
            perimeter_px=float(cv2.arcLength(cnts[0], True)),
            aspect_ratio=2.2,
            circularity=0.20,
            solidity=0.45,
            extent=0.25,
            intensity_contrast=15.0,
            confidence="Medium",
            confidence_reason="Valid test crack",
            mask=self.crack_mask,
        )

        score, level, comps = calculate_crack_severity(crack_region, (150, 150))
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 100.0)
        self.assertIn(level, ["Low", "Moderate", "High"])
        self.assertIn("skeleton_length_px", comps)
        self.assertIn("estimated_width_px", comps)

    def test_damage_index(self):
        self.pothole_region.severity_score = 55.0
        rsdi, status, breakdown = compute_road_surface_damage_index([self.pothole_region], 40000)
        self.assertGreaterEqual(rsdi, 0.0)
        self.assertLessEqual(rsdi, 100.0)
        self.assertIn("rsdi", breakdown)

    def test_scale_calibration(self):
        self.pothole_region.area_px = 1000.0
        apply_scale_calibration([self.pothole_region], cm_per_pixel=0.1)
        # 1000 px * (0.1 cm/px)^2 = 10.0 cm^2
        self.assertAlmostEqual(self.pothole_region.approx_real_area_cm2, 10.0)


if __name__ == "__main__":
    unittest.main()
