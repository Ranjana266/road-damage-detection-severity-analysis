"""Utility script to generate synthetic test road images and a video clip.

Produces realistic asphalt pavement textures with candidate potholes and cracks
to facilitate immediate verification, automated testing, and interactive demonstrations.
"""

import os
import cv2
import numpy as np


def generate_asphalt_texture(width: int = 800, height: int = 600) -> np.ndarray:
    """Generates synthetic asphalt texture using realistic fine-grain noise."""
    base_gray = 145.0
    # Fine aggregate noise
    fine_noise = np.random.normal(0, 6, (height, width))
    # Subtle road shading
    gradient = np.linspace(0, 8, height)[:, np.newaxis]

    asphalt = base_gray + fine_noise + gradient
    asphalt = np.clip(asphalt, 70, 220).astype(np.uint8)
    asphalt = cv2.bilateralFilter(asphalt, d=5, sigmaColor=30, sigmaSpace=30)

    # Convert to 3-channel BGR with slate roadway tone
    b = np.clip(asphalt.astype(float) * 0.98, 0, 255).astype(np.uint8)
    g = np.clip(asphalt.astype(float) * 1.00, 0, 255).astype(np.uint8)
    r = np.clip(asphalt.astype(float) * 1.02, 0, 255).astype(np.uint8)
    img = cv2.merge([b, g, r])

    # Add subtle white lane marking on the right edge
    lane_x = int(width * 0.92)
    cv2.line(img, (lane_x, 0), (lane_x, height), (220, 220, 220), 8)
    return img


def add_pothole(
    image: np.ndarray,
    center: tuple[int, int],
    radius: int = 40,
) -> None:
    """Draws an irregular, dark candidate pothole cavity into an asphalt image."""
    cx, cy = center
    # Create irregular polygon outline
    num_pts = 16
    angles = np.linspace(0, 2 * np.pi, num_pts, endpoint=False)
    radii = radius + np.random.randint(-int(radius * 0.25), int(radius * 0.25), num_pts)

    pts = []
    for a, r in zip(angles, radii):
        px = int(cx + r * np.cos(a))
        py = int(cy + r * np.sin(a))
        pts.append([px, py])
    poly = np.array([pts], dtype=np.int32)

    # Dark cavity fill
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, poly, 255)

    # Darken cavity pixels significantly
    dark_cavity = np.random.normal(45, 12, image.shape).astype(np.uint8)
    image[mask > 0] = dark_cavity[mask > 0]

    # Add interior jagged edges / rubble
    for _ in range(5):
        rx1 = cx + np.random.randint(-radius // 2, radius // 2)
        ry1 = cy + np.random.randint(-radius // 2, radius // 2)
        rx2 = rx1 + np.random.randint(-15, 15)
        ry2 = ry1 + np.random.randint(-15, 15)
        cv2.line(image, (rx1, ry1), (rx2, ry2), (20, 20, 20), 2)


def add_crack(
    image: np.ndarray,
    start_pt: tuple[int, int],
    length: int = 250,
    angle_deg: float = 35.0,
) -> None:
    """Draws a jagged, branching fracture line into an asphalt image."""
    x, y = start_pt
    rad = np.radians(angle_deg)
    dx = np.cos(rad)
    dy = np.sin(rad)

    curr_x, curr_y = float(x), float(y)
    steps = length // 8

    for i in range(steps):
        jitter_x = np.random.uniform(-4, 4)
        jitter_y = np.random.uniform(-4, 4)
        next_x = curr_x + (dx * 8) + jitter_x
        next_y = curr_y + (dy * 8) + jitter_y

        thickness = np.random.randint(2, 5)
        cv2.line(
            image,
            (int(curr_x), int(curr_y)),
            (int(next_x), int(next_y)),
            (25, 25, 25),
            thickness,
        )

        # Occasional branch
        if i % 7 == 0 and i > 5:
            b_angle = rad + np.radians(np.random.choice([-45, 45]))
            bx = next_x + np.cos(b_angle) * 35
            by = next_y + np.sin(b_angle) * 35
            cv2.line(
                image,
                (int(next_x), int(next_y)),
                (int(bx), int(by)),
                (30, 30, 30),
                2,
            )

        curr_x, curr_y = next_x, next_y


def create_all_samples(output_dir: str = "sample_data") -> None:
    """Generates sample test images and video file."""
    os.makedirs(output_dir, exist_ok=True)
    np.random.seed(42)

    # 1. Sample Pothole Image
    img_pothole = generate_asphalt_texture(800, 600)
    add_pothole(img_pothole, (350, 320), radius=55)
    pothole_path = os.path.join(output_dir, "sample_pothole.jpg")
    cv2.imwrite(pothole_path, img_pothole)
    print(f"Created: {pothole_path}")

    # 2. Sample Crack Image
    img_crack = generate_asphalt_texture(800, 600)
    add_crack(img_crack, (200, 150), length=320, angle_deg=40.0)
    crack_path = os.path.join(output_dir, "sample_crack.jpg")
    cv2.imwrite(crack_path, img_crack)
    print(f"Created: {crack_path}")

    # 3. Sample Combined Image
    img_combined = generate_asphalt_texture(800, 600)
    add_pothole(img_combined, (280, 260), radius=48)
    add_crack(img_combined, (450, 180), length=260, angle_deg=75.0)
    combined_path = os.path.join(output_dir, "sample_combined.png")
    cv2.imwrite(combined_path, img_combined)
    print(f"Created: {combined_path}")

    # 4. Sample Video Clip (Simulating vehicle motion along road)
    video_path = os.path.join(output_dir, "sample_road_clip.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_vid = cv2.VideoWriter(video_path, fourcc, 20.0, (640, 480))

    num_frames = 40
    for f in range(num_frames):
        frame = generate_asphalt_texture(640, 480)
        # Shift pothole vertically to simulate camera driving forward
        y_pos = int(100 + (f * 7))
        if 50 < y_pos < 430:
            add_pothole(frame, (280, y_pos), radius=38)

        # Transverse crack entering field of view later
        y_crack = int(-50 + (f * 9))
        if 50 < y_crack < 420:
            add_crack(frame, (180, y_crack), length=220, angle_deg=15.0)

        out_vid.write(frame)

    out_vid.release()
    print(f"Created: {video_path}")


if __name__ == "__main__":
    create_all_samples()
