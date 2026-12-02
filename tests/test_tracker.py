"""Unit tests for modules.tracker."""

import unittest
import numpy as np

from modules.detection import CandidateRegion
from modules.tracker import RegionTracker, compute_bbox_iou


class TestTracker(unittest.TestCase):

    def setUp(self):
        self.tracker = RegionTracker(max_missed_frames=3, max_centroid_dist=50.0, min_iou=0.15)

    def _create_mock_candidate(self, cid: int, cx: int, cy: int, score: float = 40.0) -> CandidateRegion:
        return CandidateRegion(
            id=cid,
            damage_type="candidate_pothole",
            contour=np.array([]),
            bounding_box=(cx - 15, cy - 15, 30, 30),
            centroid=(cx, cy),
            area_px=700.0,
            perimeter_px=100.0,
            aspect_ratio=1.0,
            circularity=0.8,
            solidity=0.9,
            extent=0.7,
            intensity_contrast=20.0,
            confidence="Medium",
            confidence_reason="Tracker test",
            mask=np.zeros((10, 10), dtype=np.uint8),
            severity_score=score,
            severity_level="Moderate",
        )

    def test_compute_bbox_iou(self):
        box1 = (10, 10, 20, 20)
        box2 = (10, 10, 20, 20)
        # Identical boxes -> IoU = 1.0
        self.assertAlmostEqual(compute_bbox_iou(box1, box2), 1.0)

        # Disjoint boxes -> IoU = 0.0
        box3 = (100, 100, 20, 20)
        self.assertAlmostEqual(compute_bbox_iou(box1, box3), 0.0)

    def test_tracking_across_frames_avoids_double_counting(self):
        # Frame 1: Defect appears at (50, 50)
        c1 = self._create_mock_candidate(1, 50, 50, score=40.0)
        matches_f1 = self.tracker.update(frame_idx=1, detected_regions=[c1])
        self.assertEqual(len(matches_f1), 1)
        track_id_1 = matches_f1[0][1]

        # Frame 2: Same defect moves slightly to (53, 52) due to camera movement
        c2 = self._create_mock_candidate(1, 53, 52, score=45.0)
        matches_f2 = self.tracker.update(frame_idx=2, detected_regions=[c2])
        self.assertEqual(len(matches_f2), 1)
        track_id_2 = matches_f2[0][1]

        # The tracker MUST assign the exact same track ID!
        self.assertEqual(track_id_1, track_id_2)

        # Finalize and verify exactly 1 unique tracked region, NOT 2
        unique = self.tracker.finalize()
        self.assertEqual(len(unique), 1)
        self.assertEqual(unique[0].total_observations, 2)
        # Median severity should be (40 + 45) / 2 = 42.5
        self.assertAlmostEqual(unique[0].median_severity_score, 42.5)

    def test_distinct_defects_get_different_tracks(self):
        tracker = RegionTracker()
        c1 = self._create_mock_candidate(1, 50, 50)
        c2 = self._create_mock_candidate(2, 250, 250)
        matches = tracker.update(frame_idx=1, detected_regions=[c1, c2])
        self.assertEqual(len(matches), 2)
        self.assertNotEqual(matches[0][1], matches[1][1])


if __name__ == "__main__":
    unittest.main()
