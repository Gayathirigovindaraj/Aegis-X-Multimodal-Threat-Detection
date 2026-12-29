import os
import shutil
import cv2
import numpy as np

BASE_DIR = "./dataset"
REAL_DIR = os.path.join(BASE_DIR, "real")
FAKE_DIR = os.path.join(BASE_DIR, "fake")

# Clean old corrupted files completely
if os.path.exists(BASE_DIR):
    shutil.rmtree(BASE_DIR)

os.makedirs(REAL_DIR, exist_ok=True)
os.makedirs(FAKE_DIR, exist_ok=True)

NUM_VIDEOS = 20
NUM_FRAMES = 16
IMG_SIZE = (128, 128)
FPS = 15

def create_benchmark_video(file_path, is_fake=False, seed=42):
    np.random.seed(seed)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(file_path, fourcc, FPS, IMG_SIZE)

    cx, cy, r = 64, 64, 32

    for f in range(NUM_FRAMES):
        frame = np.full((IMG_SIZE[1], IMG_SIZE[0], 3), 35, dtype=np.uint8)

        # Smooth natural facial movement
        shift_x = int(3 * np.sin(f * 0.3))
        shift_y = int(2 * np.cos(f * 0.3))
        face_center = (cx + shift_x, cy + shift_y)

        # Base organic face rendering
        cv2.circle(frame, face_center, r, (185, 195, 220), -1)
        cv2.circle(frame, (face_center[0] - 10, face_center[1] - 8), 3, (30, 30, 30), -1)
        cv2.circle(frame, (face_center[0] + 10, face_center[1] - 8), 3, (30, 30, 30), -1)
        cv2.ellipse(frame, (face_center[0], face_center[1] + 12), (8, 3), 0, 0, 180, (40, 40, 160), -1)

        if is_fake:
            # Synthetic artifacts: boundary warping, irregular jitter & spectral edge noise
            jitter = np.random.randint(-5, 6, size=2)
            cv2.circle(frame, (face_center[0] + jitter[0], face_center[1] + jitter[1]), 18, (110, 130, 200), 2)
            # High-frequency blending discontinuity
            noise = np.random.normal(0, 15, (IMG_SIZE[1], IMG_SIZE[0], 3)).astype(np.uint8)
            frame = cv2.add(frame, noise)

        out.write(frame)

    out.release()

print("--- Generating Clean, High-Fidelity Benchmark Videos ---")
for i in range(NUM_VIDEOS):
    create_benchmark_video(os.path.join(REAL_DIR, f"real_{i:03d}.mp4"), is_fake=False, seed=100 + i)
    create_benchmark_video(os.path.join(FAKE_DIR, f"fake_{i:03d}.mp4"), is_fake=True, seed=300 + i)

print(f"[DONE] Created 20 Real and 20 Fake intact videos in {os.path.abspath(BASE_DIR)}")