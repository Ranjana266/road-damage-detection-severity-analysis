"""Unit tests for backend REST API routes."""

import unittest
import io
from fastapi import UploadFile
from backend.main import (
    health_check,
    serve_frontend_index,
    get_sample_file,
    api_analyze_photo,
    download_technical_report,
    start_live_session,
    process_live_frame,
    end_live_session,
    download_live_session_report,
    ReportRequest,
)


class TestBackendAPI(unittest.TestCase):

    def test_health_check(self):
        res = health_check()
        self.assertEqual(res["status"], "online")
        self.assertFalse(res["deep_learning_used"])
        self.assertIn("disclaimer", res)

    def test_serve_frontend_index(self):
        res = serve_frontend_index()
        self.assertEqual(res.status_code, 200)
        self.assertIn("Road Damage Detection", res.body.decode("utf-8"))
        self.assertIn("MANDATORY SCIENTIFIC DISCLAIMER", res.body.decode("utf-8"))

    def test_sample_files(self):
        for s in ["pothole", "crack", "combined", "video"]:
            resp = get_sample_file(s)
            self.assertTrue(resp.path.endswith((".jpg", ".png", ".mp4")))

    def test_api_analyze_photo(self):
        with open("sample_data/sample_combined.png", "rb") as f:
            buf = io.BytesIO(f.read())
        uf = UploadFile(file=buf, filename="sample_combined.png")
        res = api_analyze_photo(file=uf, target_width=800, sensitivity="Balanced", cm_per_pixel=0.1)

        self.assertTrue(res["success"])
        self.assertIn("counts", res)
        self.assertIn("road_surface_damage_index", res)
        self.assertIn("images", res)
        self.assertTrue(res["images"]["annotated"].startswith("data:image/"))

    def test_download_technical_report(self):
        req = ReportRequest(
            results_data={
                "file_name": "test_road.jpg",
                "file_size_bytes": 10000,
                "candidate_potholes_count": 1,
                "candidate_cracks_count": 0,
                "total_candidates_count": 1,
                "road_surface_damage_index": 20.0,
                "rsdi_status": "Good",
                "severity_distribution": {"Low": 1, "Moderate": 0, "High": 0},
                "candidate_regions": [],
            },
            report_format="txt",
            is_video=False,
        )
        resp = download_technical_report(req)
        body = resp.body.decode("utf-8")
        self.assertIn("ROAD DAMAGE DETECTION", body)
        self.assertIn("MANDATORY SCIENTIFIC DISCLAIMER", body)
        self.assertIn("attachment", resp.headers["content-disposition"])
        self.assertEqual(resp.headers["cache-control"], "no-store")

    def test_download_technical_report_formats(self):
        results_data = {
            "file_name": "test_road.jpg",
            "file_size_bytes": 10000,
            "candidate_potholes_count": 1,
            "candidate_cracks_count": 0,
            "total_candidates_count": 1,
            "road_surface_damage_index": 20.0,
            "rsdi_status": "Good",
            "severity_distribution": {"Low": 1, "Moderate": 0, "High": 0},
            "candidate_regions": [],
        }

        for fmt, filename_ext in (("txt", "txt"), ("csv", "csv"), ("json", "json")):
            with self.subTest(fmt=fmt):
                resp = download_technical_report(ReportRequest(
                    results_data=results_data,
                    report_format=fmt,
                    is_video=False,
                ))
                self.assertEqual(resp.status_code, 200)
                self.assertIn(f"road_damage_report.{filename_ext}", resp.headers["content-disposition"])
                self.assertGreater(len(resp.body), 0)


    def test_live_session_lifecycle_and_reports(self):
        # 1. Start live session
        start_res = start_live_session()
        self.assertTrue(start_res["success"])
        session_id = start_res["session_id"]

        # 2. Process a live frame
        with open("sample_data/sample_combined.png", "rb") as f:
            buf = io.BytesIO(f.read())
        uf = UploadFile(file=buf, filename="frame1.jpg")

        frame_res = process_live_frame(
            session_id=session_id,
            file=uf,
            target_width=640,
            sensitivity="Balanced",
        )
        self.assertTrue(frame_res["success"])
        self.assertEqual(frame_res["frame_idx"], 1)
        self.assertIn("live_metrics", frame_res)
        self.assertIn("annotated_frame", frame_res)

        # 3. End live session
        end_res = end_live_session(session_id=session_id)
        self.assertTrue(end_res["success"])
        self.assertEqual(end_res["frames_inspected"], 1)
        self.assertIn("road_surface_damage_index", end_res)

        # 4. Download live session technical report
        rep_resp = download_live_session_report(session_id=session_id, format="txt")
        self.assertEqual(rep_resp.status_code, 200)
        self.assertIn("ROAD DAMAGE DETECTION", rep_resp.body.decode("utf-8"))
        self.assertIn("MANDATORY SCIENTIFIC DISCLAIMER", rep_resp.body.decode("utf-8"))


if __name__ == "__main__":
    unittest.main()
