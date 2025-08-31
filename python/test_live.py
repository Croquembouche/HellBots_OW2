# test_live.py
import os, sys, time
from pathlib import Path

# Adjust paths to your machine:
ROOT = Path(r"C:\Users\William He\PycharmProjects\HellBots")
ORB = ROOT / r"third_party\ORB_SLAM3"
VCPKG_BIN = Path(r"C:\vcpkg\installed\x64-windows\bin")

# Add DLL dirs so Windows can resolve ORB_SLAM3 + OpenCV/Pangolin/GLEW
os.add_dll_directory(str(ORB / r"build\Release"))
os.add_dll_directory(str(VCPKG_BIN))

# Where the .pyd lives
sys.path.insert(0, r"C:\Users\William He\PycharmProjects\HellBots\slam_bridge\build\Release")

import slam_bridge
print("loaded:", slam_bridge)

from slam_bridge import SlamSystem
import cv2
import numpy as np

# continue in test_live.py

# Paths to vocabulary and settings:
VOC = str(ORB / r"Vocabulary\ORBvoc.txt")  # adjust if your file lives elsewhere
SET = str(ROOT / r"configs\camera.yaml")

# Build SLAM (no Pangolin viewer from our C++ bridge)
slam = SlamSystem(VOC, SET, False)

# --- Choose a source ---
USE_OBS_VCAM = False   # set True after you set up OBS Virtual Camera
CAM_INDEX = 0          # your webcam index; OBS virtual cam is often 1 or 2

if USE_OBS_VCAM:
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)

# If you know the size, enforce it:
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 60)

if not cap.isOpened():
    print("Failed to open camera")
    sys.exit(1)

print("Press 'q' to quit.")
t0 = time.perf_counter()
while True:
    ok, frame_bgr = cap.read()
    if not ok:
        print("Capture failed")
        break

    ts = time.perf_counter() - t0  # seconds, monotonically increasing

    # Ensure contiguous HxWx3 uint8 BGR
    if frame_bgr.dtype != np.uint8:
        frame_bgr = frame_bgr.astype(np.uint8, copy=False)
    frame_bgr = np.ascontiguousarray(frame_bgr)

    pose, state = slam.track_monocular(frame_bgr, ts)  # returns (4x4 np.array, state int)

    # Minimal HUD
    txt = f"state={state} | t(0:3) = {pose[0:3,3]}"
    cv2.putText(frame_bgr, txt, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
    cv2.imshow("live", frame_bgr)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
slam.shutdown()
cv2.destroyAllWindows()
