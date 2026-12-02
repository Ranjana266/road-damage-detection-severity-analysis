"""Report Generation Utilities (TXT, CSV, JSON).

Exports structured technical inspection reports documenting candidate detection metrics,
severity analysis breakdown, tracking statistics, physical measurements, and mandatory
scientific disclaimers. Compatible with both CandidateRegion/TrackedRegion objects and
JSON dictionary payloads.
"""

import io
import csv
import json
from typing import Dict, Any

import config


def get_val(item: Any, key: str, default: Any = None) -> Any:
    """Safely retrieves an attribute or dictionary key value."""
    if item is None:
        return default
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def generate_txt_report(results: Dict[str, Any], is_video: bool = False) -> str:
    """Generates a comprehensive, human-readable text report."""
    lines = []
    lines.append("=" * 80)
    lines.append("ROAD DAMAGE DETECTION & SEVERITY ANALYSIS REPORT")
    lines.append("DIGITAL IMAGE PROCESSING (CLASSICAL COMPUTER VISION - NO DEEP LEARNING)")
    lines.append("=" * 80)
    lines.append("")

    # Section 1: File & Processing Metadata
    lines.append("1. FILE & PROCESSING METADATA")
    lines.append("-" * 40)
    lines.append(f"File Name:            {get_val(results, 'file_name', 'Unknown')}")
    lines.append(f"Media Type:           {'Video Clip' if is_video else 'Still Photograph'}")
    file_size_kb = float(get_val(results, "file_size_bytes", 0)) / 1024.0
    lines.append(f"File Size:            {file_size_kb:.1f} KB ({file_size_kb / 1024.0:.2f} MB)")
    lines.append(f"Original Resolution:  {get_val(results, 'original_dimensions', ('N/A', 'N/A'))}")
    lines.append(f"Processed Resolution: {get_val(results, 'processed_dimensions', get_val(results, 'dimensions', ('N/A', 'N/A')))}")
    lines.append(f"Processing Time:      {float(get_val(results, 'processing_time_sec', 0.0)):.2f} seconds")

    if is_video:
        lines.append(f"Total Video Frames:   {get_val(results, 'total_video_frames', 0)}")
        lines.append(f"Frames Analyzed:      {get_val(results, 'frames_analyzed', 0)} (Frame Skip: {get_val(results, 'frame_skip', 1)})")
        lines.append(f"Frame Rate:           {float(get_val(results, 'fps', 30.0)):.1f} FPS")
        lines.append(f"Video Codec Used:     {get_val(results, 'codec_used', 'N/A')}")
        lines.append(f"Browser Playable:     {'Yes' if get_val(results, 'is_browser_playable') else 'Requires local player/transcode'}")
    lines.append("")

    # Section 2: Executive Summary & Damage Index
    lines.append("2. DAMAGE SUMMARY & ROAD SURFACE DAMAGE INDEX (RSDI)")
    lines.append("-" * 40)
    lines.append(f"Road Surface Damage Index (RSDI): {float(get_val(results, 'road_surface_damage_index', 0.0)):.1f} / 100.0")
    lines.append(f"Qualitative Surface Condition:   {get_val(results, 'rsdi_status', 'N/A')}")

    counts_dict = get_val(results, "counts", {})
    if not is_video:
        p_count = get_val(results, "candidate_potholes_count", get_val(counts_dict, "potholes", 0))
        c_count = get_val(results, "candidate_cracks_count", get_val(counts_dict, "cracks", 0))
        tot_count = get_val(results, "total_candidates_count", get_val(counts_dict, "total", 0))
        lines.append(f"Candidate Potholes Found:        {p_count}")
        lines.append(f"Candidate Cracks Found:          {c_count}")
        lines.append(f"Total Candidate Regions:         {tot_count}")
    else:
        lines.append(f"Total Frame-Wise Detections:     {get_val(results, 'total_raw_detections', 0)}")
        lines.append(f"Unique Tracked Regions:          {get_val(results, 'unique_tracked_count', 0)}")
        lines.append(f"Unique Candidate Potholes:       {get_val(results, 'unique_potholes_count', 0)}")
        lines.append(f"Unique Candidate Cracks:         {get_val(results, 'unique_cracks_count', 0)}")

    sev_dist = get_val(results, "severity_distribution", {})
    lines.append(f"Severity Breakdown:              Low: {get_val(sev_dist, 'Low', 0)} | "
                 f"Moderate: {get_val(sev_dist, 'Moderate', 0)} | High: {get_val(sev_dist, 'High', 0)}")
    lines.append("")

    # Section 3: Region-by-Region Breakdown
    lines.append("3. DETAILED REGION-BY-REGION MEASUREMENTS")
    lines.append("-" * 40)

    if not is_video:
        regions = get_val(results, "candidate_regions", [])
        if not regions:
            lines.append("No candidate damage regions detected.")
        else:
            fmt_header = "{:<5} {:<18} {:<10} {:<10} {:<10} {:<12} {:<12} {:<10}"
            lines.append(fmt_header.format("ID", "Type", "Area(px)", "Solidity", "Circularity", "Score(0-100)", "Severity", "Confidence"))
            lines.append("-" * 90)
            for r in regions:
                rid = get_val(r, "id", 0)
                dtype = get_val(r, "damage_type", "")
                type_name = "Pothole" if (dtype == "candidate_pothole" or "pothole" in dtype.lower()) else "Crack"
                area = float(get_val(r, "area_px", 0.0))
                solidity = float(get_val(r, "solidity", 0.0))
                circularity = float(get_val(r, "circularity", 0.0))
                score = float(get_val(r, "severity_score", 0.0))
                level = str(get_val(r, "severity_level", "Low"))
                conf = str(get_val(r, "confidence", "Low"))

                lines.append(fmt_header.format(
                    f"#{rid}",
                    type_name,
                    f"{area:.0f}",
                    f"{solidity:.2f}",
                    f"{circularity:.2f}",
                    f"{score:.1f}",
                    level,
                    conf,
                ))

                real_area = get_val(r, "approx_real_area_cm2")
                real_len = get_val(r, "approx_real_length_cm")
                real_wid = get_val(r, "approx_real_width_mm")

                if real_area is not None:
                    scale_info = f"    [Scaled: Area ~{real_area} cm²"
                    if real_len:
                        scale_info += f", Length ~{real_len} cm"
                    if real_wid:
                        scale_info += f", Width ~{real_wid} mm"
                    scale_info += " (approximate, depends on user-supplied scale)]"
                    lines.append(scale_info)
    else:
        tracks = get_val(results, "unique_tracks", [])
        if not tracks:
            lines.append("No unique candidate damage tracks detected.")
        else:
            fmt_header = "{:<6} {:<18} {:<12} {:<14} {:<14} {:<12} {:<10}"
            lines.append(fmt_header.format("Track", "Type", "Frames Seen", "Median Score", "Max Score", "Severity", "Confidence"))
            lines.append("-" * 90)
            for t in tracks:
                tid = get_val(t, "track_id", 0)
                dtype = get_val(t, "damage_type", "")
                type_name = "Pothole" if (dtype == "candidate_pothole" or "pothole" in dtype.lower()) else "Crack"
                total_obs = get_val(t, "total_observations", 1)
                first_f = get_val(t, "first_frame", 1)
                last_f = get_val(t, "last_frame", 1)
                med_score = float(get_val(t, "median_severity_score", get_val(t, "median_severity", 0.0)))
                max_score = float(get_val(t, "max_severity_score", get_val(t, "max_severity", 0.0)))
                level = str(get_val(t, "severity_level", "Low"))
                conf = str(get_val(t, "confidence", "Low"))

                lines.append(fmt_header.format(
                    f"T{tid}",
                    type_name,
                    f"{total_obs} ({first_f}-{last_f})",
                    f"{med_score:.1f}",
                    f"{max_score:.1f}",
                    level,
                    conf,
                ))
    lines.append("")

    # Section 4: Mathematical Severity Formulas
    lines.append("4. SEVERITY SCORING FORMULA SUMMARY")
    lines.append("-" * 40)
    lines.append("All severity ratings are calculated deterministically from physical 2D measurements:")
    lines.append("A) Candidate Potholes (Score 0-100):")
    lines.append("   - Relative Area (35%): Ratio of cavity pixels to total road surface.")
    lines.append("   - Intensity Contrast (25%): Mean luminance difference vs surrounding asphalt.")
    lines.append("   - Internal Edge Density (20%): High-frequency gradient edges inside cavity.")
    lines.append("   - Irregularity (20%): Contour circularity and solidity penalties.")
    lines.append("B) Candidate Cracks (Score 0-100):")
    lines.append("   - Skeleton Length (35%): Morphological thinning 1-pixel medial axis length.")
    lines.append("   - Estimated Average Width (25%): Euclidean distance transform across fracture.")
    lines.append("   - Crack Density (20%): Foreground crack pixels per bounding box area.")
    lines.append("   - Branching & Spread (20%): Skeleton junction forks and diagonal spatial span.")
    lines.append("Score Mapping: Low (< 35) | Moderate (35 to 64.9) | High (≥ 65)")
    lines.append("")

    # Section 5: Mandatory Scientific & Ethical Disclaimer
    lines.append("5. MANDATORY SCIENTIFIC DISCLAIMER")
    lines.append("-" * 40)
    lines.append(config.DISCLAIMER_TEXT)
    lines.append("=" * 80)

    return "\n".join(lines)


def generate_csv_report(results: Dict[str, Any], is_video: bool = False) -> str:
    """Generates a comma-separated values (CSV) string for tabular export."""
    output = io.StringIO()
    writer = csv.writer(output)

    if not is_video:
        writer.writerow([
            "Region_ID",
            "Candidate_Type",
            "Area_Pixels",
            "Perimeter_Pixels",
            "Aspect_Ratio",
            "Circularity",
            "Solidity",
            "Extent",
            "Intensity_Contrast",
            "Severity_Score_0_100",
            "Severity_Level",
            "Confidence",
            "Confidence_Reason",
            "Approx_Real_Area_cm2",
            "Approx_Real_Length_cm",
            "Approx_Real_Width_mm",
            "Scale_Note",
        ])

        regions = get_val(results, "candidate_regions", [])
        for r in regions:
            rid = get_val(r, "id", 0)
            dtype = get_val(r, "damage_type", "")
            area = float(get_val(r, "area_px", 0.0))
            perim = float(get_val(r, "perimeter_px", 0.0))
            aspect = float(get_val(r, "aspect_ratio", 1.0))
            circ = float(get_val(r, "circularity", 0.0))
            solidity = float(get_val(r, "solidity", 0.0))
            extent = float(get_val(r, "extent", 0.0))
            contrast = float(get_val(r, "intensity_contrast", 0.0))
            score = float(get_val(r, "severity_score", 0.0))
            level = str(get_val(r, "severity_level", "Low"))
            conf = str(get_val(r, "confidence", "Low"))
            reason = str(get_val(r, "confidence_reason", ""))
            real_area = get_val(r, "approx_real_area_cm2", "")
            real_len = get_val(r, "approx_real_length_cm", "")
            real_wid = get_val(r, "approx_real_width_mm", "")

            writer.writerow([
                rid,
                dtype,
                round(area, 1),
                round(perim, 1),
                round(aspect, 2),
                round(circ, 3),
                round(solidity, 3),
                round(extent, 3),
                round(contrast, 1),
                round(score, 1),
                level,
                conf,
                reason,
                real_area or "",
                real_len or "",
                real_wid or "",
                "approximate, depends on user-supplied scale" if real_area else "",
            ])
    else:
        writer.writerow([
            "Track_ID",
            "Candidate_Type",
            "First_Frame",
            "Last_Frame",
            "Total_Observations",
            "Median_Severity_Score",
            "Max_Severity_Score",
            "Severity_Level",
            "Confidence",
            "Approx_Real_Area_cm2",
            "Approx_Real_Length_cm",
            "Scale_Note",
        ])

        tracks = get_val(results, "unique_tracks", [])
        for t in tracks:
            tid = get_val(t, "track_id", 0)
            dtype = get_val(t, "damage_type", "")
            f1 = get_val(t, "first_frame", 1)
            f2 = get_val(t, "last_frame", 1)
            obs = get_val(t, "total_observations", 1)
            med_score = float(get_val(t, "median_severity_score", get_val(t, "median_severity", 0.0)))
            max_score = float(get_val(t, "max_severity_score", get_val(t, "max_severity", 0.0)))
            level = str(get_val(t, "severity_level", "Low"))
            conf = str(get_val(t, "confidence", "Low"))
            real_area = get_val(t, "approx_real_area_cm2", "")
            real_len = get_val(t, "approx_real_length_cm", "")

            writer.writerow([
                tid,
                dtype,
                f1,
                f2,
                obs,
                round(med_score, 1),
                round(max_score, 1),
                level,
                conf,
                real_area or "",
                real_len or "",
                "approximate, depends on user-supplied scale" if real_area else "",
            ])

    return output.getvalue()


def generate_json_report(results: Dict[str, Any], is_video: bool = False) -> str:
    """Generates a structured JSON string of inspection findings."""
    clean_dict = {
        "file_name": get_val(results, "file_name", "inspection_target"),
        "file_size_bytes": get_val(results, "file_size_bytes", 0),
        "media_type": "video" if is_video else "photo",
        "processing_time_sec": get_val(results, "processing_time_sec", 0.0),
        "road_surface_damage_index": get_val(results, "road_surface_damage_index", 0.0),
        "rsdi_status": get_val(results, "rsdi_status", "N/A"),
        "severity_distribution": get_val(results, "severity_distribution", {}),
        "disclaimer": config.DISCLAIMER_TEXT,
    }

    if not is_video:
        counts = get_val(results, "counts", {})
        clean_dict["candidate_counts"] = {
            "potholes": get_val(results, "candidate_potholes_count", get_val(counts, "potholes", 0)),
            "cracks": get_val(results, "candidate_cracks_count", get_val(counts, "cracks", 0)),
            "total": get_val(results, "total_candidates_count", get_val(counts, "total", 0)),
        }
        regions_list = []
        for r in get_val(results, "candidate_regions", []):
            regions_list.append({
                "id": get_val(r, "id", 0),
                "type": get_val(r, "damage_type", ""),
                "area_px": get_val(r, "area_px", 0.0),
                "aspect_ratio": get_val(r, "aspect_ratio", 1.0),
                "circularity": get_val(r, "circularity", 0.0),
                "solidity": get_val(r, "solidity", 0.0),
                "contrast": get_val(r, "intensity_contrast", 0.0),
                "severity_score": get_val(r, "severity_score", 0.0),
                "severity_level": get_val(r, "severity_level", "Low"),
                "confidence": get_val(r, "confidence", "Low"),
                "confidence_reason": get_val(r, "confidence_reason", ""),
                "approx_real_area_cm2": get_val(r, "approx_real_area_cm2"),
                "approx_real_length_cm": get_val(r, "approx_real_length_cm"),
                "approx_real_width_mm": get_val(r, "approx_real_width_mm"),
            })
        clean_dict["candidate_regions"] = regions_list
    else:
        clean_dict["video_stats"] = {
            "total_frames": get_val(results, "total_video_frames", 0),
            "frames_analyzed": get_val(results, "frames_analyzed", 0),
            "total_raw_detections": get_val(results, "total_raw_detections", 0),
            "unique_tracked_count": get_val(results, "unique_tracked_count", 0),
            "unique_potholes": get_val(results, "unique_potholes_count", 0),
            "unique_cracks": get_val(results, "unique_cracks_count", 0),
        }
        tracks_list = []
        for t in get_val(results, "unique_tracks", []):
            tracks_list.append({
                "track_id": get_val(t, "track_id", 0),
                "type": get_val(t, "damage_type", ""),
                "first_frame": get_val(t, "first_frame", 1),
                "last_frame": get_val(t, "last_frame", 1),
                "total_observations": get_val(t, "total_observations", 1),
                "median_severity_score": get_val(t, "median_severity_score", get_val(t, "median_severity", 0.0)),
                "max_severity_score": get_val(t, "max_severity_score", get_val(t, "max_severity", 0.0)),
                "severity_level": get_val(t, "severity_level", "Low"),
                "confidence": get_val(t, "confidence", "Low"),
                "approx_real_area_cm2": get_val(t, "approx_real_area_cm2"),
                "approx_real_length_cm": get_val(t, "approx_real_length_cm"),
            })
        clean_dict["unique_tracks"] = tracks_list

    return json.dumps(clean_dict, indent=2)
