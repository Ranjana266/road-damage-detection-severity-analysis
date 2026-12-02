"""Unit tests for modules.validators."""

import unittest
import numpy as np
import cv2

from modules.validators import (
    validate_image_file,
    validate_video_file,
    safe_remove_temp_file,
)


class TestValidators(unittest.TestCase):

    def setUp(self):
        # Create a valid encoded JPEG image byte stream
        img = np.full((120, 120, 3), 150, dtype=np.uint8)
        success, encoded = cv2.imencode(".jpg", img)
        self.valid_jpg_bytes = encoded.tobytes()

    def test_validate_valid_image(self):
        res, decoded = validate_image_file(self.valid_jpg_bytes, "road_surface.jpg")
        self.assertTrue(res.is_valid)
        self.assertIsNotNone(decoded)
        self.assertEqual(decoded.shape, (120, 120, 3))

    def test_validate_empty_image(self):
        res, decoded = validate_image_file(b"", "empty.jpg")
        self.assertFalse(res.is_valid)
        self.assertIn("empty", res.error_message.lower())

    def test_validate_unsupported_extension(self):
        res, decoded = validate_image_file(self.valid_jpg_bytes, "test.gif")
        self.assertFalse(res.is_valid)
        self.assertIn("unsupported", res.error_message.lower())

    def test_validate_corrupted_image(self):
        # Fake header with corrupted garbage bytes
        corrupted_bytes = b"\xFF\xD8\xFF\xE0\x00\x10JFIF" + b"random_corrupted_garbage_bytes" * 50
        res, decoded = validate_image_file(corrupted_bytes, "corrupt.jpg")
        self.assertFalse(res.is_valid)
        self.assertIn("failed", res.error_message.lower())

    def test_validate_oversized_image(self):
        # 30 MB dummy byte buffer
        huge_bytes = b"0" * (30 * 1024 * 1024)
        res, decoded = validate_image_file(huge_bytes, "huge.png")
        self.assertFalse(res.is_valid)
        self.assertIn("exceeds", res.error_message.lower())


if __name__ == "__main__":
    unittest.main()
