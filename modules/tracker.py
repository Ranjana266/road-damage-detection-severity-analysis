"""Video Region Tracker for Deduplicating Candidate Road Damage.

Implements spatial IoU and centroid-distance matching across adjacent video frames
to avoid double-counting moving or static road defects. Tracks maintain lifetime
histories, aggregating median and maximum severity metrics per unique defect.
"""

import math
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import numpy as np

import config
from modules.detection import CandidateRegion


@dataclass
class TrackedRegion:
    """Represents a unique candidate damage region tracked across multiple video frames."""
    track_id: int
    damage_type: str                         # "candidate_pothole" or "candidate_crack"
    first_frame: int
    last_frame: int
    total_observations: int = 1
    missed_frames: int = 0
    last_centroid: Tuple[int, int] = (0, 0)
    last_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)

    # Historical observations
    history_scores: List[float] = field(default_factory=list)
    history_areas: List[float] = field(default_factory=list)
    history_confidences: List[str] = field(default_factory=list)

    # Aggregated metrics over lifetime
    median_severity_score: float = 0.0
    max_severity_score: float = 0.0
    severity_level: str = "Low"
    confidence: str = "Low"
    approx_real_area_cm2: Optional[float] = None
    approx_real_length_cm: Optional[float] = None
    approx_real_width_mm: Optional[float] = None


def compute_bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Computes Intersection over Union (IoU) between two bounding boxes (x, y, w, h).

    Args:
        box_a: (xa, ya, wa, ha)
        box_b: (xb, yb, wb, hb)

    Returns:
        IoU value in [0.0, 1.0].
    """
    xa, ya, wa, ha = box_a
    xb, yb, wb, hb = box_b

    x1 = max(xa, xb)
    y1 = max(ya, yb)
    x2 = min(xa + wa, xb + wb)
    y2 = min(ya + ha, yb + hb)

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = float(inter_w * inter_h)

    area_a = float(wa * ha)
    area_b = float(wb * hb)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


class RegionTracker:
    """Multi-object candidate tracker for road damage video analysis.

    Matches detected candidate regions from each processed frame against active
    tracks using centroid Euclidean distance and bounding box IoU.
    """

    def __init__(
        self,
        max_missed_frames: int = config.TRACKER_MAX_MISSED_FRAMES,
        max_centroid_dist: float = config.TRACKER_CENTROID_MAX_DISTANCE_PX,
        min_iou: float = config.TRACKER_MIN_IOU,
    ) -> None:
        self.max_missed_frames = max_missed_frames
        self.max_centroid_dist = max_centroid_dist
        self.min_iou = min_iou
        self.next_track_id = 1

        self.active_tracks: List[TrackedRegion] = []
        self.closed_tracks: List[TrackedRegion] = []
        self.total_raw_detections = 0

    def update(self, frame_idx: int, detected_regions: List[CandidateRegion]) -> List[Tuple[CandidateRegion, int]]:
        """Updates tracks with newly detected regions in the current frame.

        Args:
            frame_idx: Index of current video frame.
            detected_regions: List of CandidateRegion objects detected in current frame.

        Returns:
            List of tuples: (CandidateRegion, assigned_track_id).
        """
        self.total_raw_detections += len(detected_regions)
        matched_pairs: List[Tuple[CandidateRegion, int]] = []

        if not self.active_tracks:
            # Initialize tracks for all current detections
            for cand in detected_regions:
                new_track = self._create_new_track(frame_idx, cand)
                self.active_tracks.append(new_track)
                matched_pairs.append((cand, new_track.track_id))
            return matched_pairs

        # Build distance / matching cost matrix
        unmatched_tracks = set(range(len(self.active_tracks)))
        unmatched_cands = set(range(len(detected_regions)))

        matches: List[Tuple[int, int]] = []  # (track_idx, cand_idx)

        # Greedy best-match based on composite score: IoU and centroid distance
        candidate_match_scores: List[Tuple[float, int, int]] = []
        for t_idx, track in enumerate(self.active_tracks):
            for c_idx, cand in enumerate(detected_regions):
                if track.damage_type != cand.damage_type:
                    continue  # Only match same defect type

                cx, cy = cand.centroid
                tx, ty = track.last_centroid
                dist = math.hypot(cx - tx, cy - ty)
                iou = compute_bbox_iou(track.last_bbox, cand.bounding_box)

                # Matching conditions
                if dist <= self.max_centroid_dist or iou >= self.min_iou:
                    # Score combines IoU (higher better) and normalized distance (closer better)
                    norm_dist = max(0.0, 1.0 - (dist / self.max_centroid_dist))
                    match_score = (iou * 0.6) + (norm_dist * 0.4)
                    candidate_match_scores.append((match_score, t_idx, c_idx))

        # Sort candidate matches by highest composite score
        candidate_match_scores.sort(key=lambda x: x[0], reverse=True)

        for _, t_idx, c_idx in candidate_match_scores:
            if t_idx in unmatched_tracks and c_idx in unmatched_cands:
                matches.append((t_idx, c_idx))
                unmatched_tracks.remove(t_idx)
                unmatched_cands.remove(c_idx)

        # Update matched tracks
        for t_idx, c_idx in matches:
            track = self.active_tracks[t_idx]
            cand = detected_regions[c_idx]

            track.last_frame = frame_idx
            track.last_centroid = cand.centroid
            track.last_bbox = cand.bounding_box
            track.missed_frames = 0
            track.total_observations += 1

            track.history_scores.append(cand.severity_score)
            track.history_areas.append(cand.area_px)
            track.history_confidences.append(cand.confidence)

            self._update_track_aggregates(track)
            matched_pairs.append((cand, track.track_id))

        # Create new tracks for unmatched detections
        for c_idx in unmatched_cands:
            cand = detected_regions[c_idx]
            new_track = self._create_new_track(frame_idx, cand)
            self.active_tracks.append(new_track)
            matched_pairs.append((cand, new_track.track_id))

        # Handle unmatched active tracks (increment missed frames)
        surviving_active: List[TrackedRegion] = []
        for t_idx in unmatched_tracks:
            track = self.active_tracks[t_idx]
            track.missed_frames += 1
            if track.missed_frames <= self.max_missed_frames:
                surviving_active.append(track)
            else:
                self.closed_tracks.append(track)

        # Keep tracks that were matched in active list as well
        for t_idx, _ in matches:
            surviving_active.append(self.active_tracks[t_idx])

        self.active_tracks = surviving_active
        return matched_pairs

    def finalize(self) -> List[TrackedRegion]:
        """Closes all active tracks at the end of the video and returns all unique tracked regions.

        Returns:
            List of all unique TrackedRegion objects across the video.
        """
        all_tracks = self.closed_tracks + self.active_tracks
        self.active_tracks = []
        self.closed_tracks = all_tracks
        # Sort by first frame then track_id
        all_tracks.sort(key=lambda t: (t.first_frame, t.track_id))
        return all_tracks

    def _create_new_track(self, frame_idx: int, cand: CandidateRegion) -> TrackedRegion:
        track = TrackedRegion(
            track_id=self.next_track_id,
            damage_type=cand.damage_type,
            first_frame=frame_idx,
            last_frame=frame_idx,
            total_observations=1,
            missed_frames=0,
            last_centroid=cand.centroid,
            last_bbox=cand.bounding_box,
            history_scores=[cand.severity_score],
            history_areas=[cand.area_px],
            history_confidences=[cand.confidence],
        )
        self.next_track_id += 1
        self._update_track_aggregates(track)
        return track

    def _update_track_aggregates(self, track: TrackedRegion) -> None:
        """Computes lifetime median and maximum severity scores for a track."""
        if not track.history_scores:
            return

        # Median severity is resistant to momentary single-frame lighting glitches
        track.median_severity_score = float(round(float(np.median(track.history_scores)), 1))
        track.max_severity_score = float(round(float(np.max(track.history_scores)), 1))

        score = track.median_severity_score
        if score < config.SEVERITY_THRESHOLD_LOW:
            track.severity_level = "Low"
        elif score < config.SEVERITY_THRESHOLD_MODERATE:
            track.severity_level = "Moderate"
        else:
            track.severity_level = "High"

        # Overall confidence: "Medium" if observed with Medium confidence at least 40% of time
        medium_count = track.history_confidences.count("Medium")
        if (medium_count / float(len(track.history_confidences))) >= 0.40:
            track.confidence = "Medium"
        else:
            track.confidence = "Low"

    @property
    def tracking_explanation(self) -> str:
        """Returns a simple, clear human-readable explanation of the tracking algorithm."""
        return (
            "Deduplication Logic: Candidate regions are matched across consecutive frames "
            "using spatial proximity (Euclidean centroid distance ≤ 65 px) and bounding box "
            "overlap (IoU ≥ 0.15). If a defect is temporarily obscured (e.g. lighting variation) "
            "for up to 5 frames, its track identity is preserved. Final reported severity "
            "uses the median score across its active observation lifetime to eliminate single-frame "
            "flicker or camera shake artifacts."
        )
