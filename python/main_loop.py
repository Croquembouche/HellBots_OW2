# python/main_loop.py
from __future__ import annotations
import time
from typing import Optional, Tuple

import numpy as np
import cv2

from capture import DxCapture
from preprocess import resize_keep_aspect_center_crop, crop_roi  # no weapon/HUD 
from slam_bridge import SlamSystem



# --------------------------- Config (edit here) -------------------------------

# SLAM input size (keep small for real-time; matches preprocess default)
SLAM_SIZE: Tuple[int, int] = (640, 360)     # (width, height)

# If your game window has letterbox/pillar UI, you can crop a clean ROI here.
# ROI = (x, y, w, h) in screen pixels, or None to use the full frame.
CAPTURE_REGION: Optional[Tuple[int, int, int, int]] = None
ROI_CROP: Optional[Tuple[int, int, int, int]] = None

# Capture & control rates
CAPTURE_FPS = 60
CONTROL_HZ = 30

# ORB-SLAM3 configs (used once you switch from DummySlam to the real bridge)
ORB_VOCAB_PATH = "configs/ORBvoc.txt"
ORB_SETTINGS_YAML = "configs/orbslam3.yaml"
USE_VIEWER = False  # True for Pangolin viewer (debug), False for headless


# --------------------------- SLAM bridge hook ---------------------------------

class DummySlam:
    """Placeholder SLAM that returns identity pose & 'tracking' state."""
    def __init__(self, *_args, **_kwargs):
        self._t0 = time.time()

    def track_monocular(self, frame_bgr_u8: np.ndarray, timestamp_s: float) -> tuple[np.ndarray, int]:
        # Return Twc = identity 4x4, state=1 (OK). Keeps the loop running.
        pose = np.eye(4, dtype=np.float64)
        return pose, 1

    def reset(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


def make_slam():
    """
    Swap this to the real bridge once built:
        from slam_bridge import SlamSystem
        return SlamSystem(ORB_VOCAB_PATH, ORB_SETTINGS_YAML, USE_VIEWER)
    """
    return SlamSystem(ORB_VOCAB_PATH, ORB_SETTINGS_YAML, USE_VIEWER)




# --------------------------- Utilities ----------------------------------------

class Rate:
    """Fixed-rate loop helper (like ROS Rate)."""
    def __init__(self, hz: float):
        assert hz > 0
        self._period = 1.0 / hz
        self._next = time.perf_counter()

    def sleep(self):
        self._next += self._period
        delay = self._next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            # overrun; reset schedule to now
            self._next = time.perf_counter()


class FpsMeter:
    """Lightweight FPS meter; prints every interval_sec."""
    def __init__(self, name: str, interval_sec: float = 2.0):
        self.name = name
        self.interval = interval_sec
        self.t0 = time.time()
        self.n = 0

    def tick(self):
        self.n += 1
        now = time.time()
        if now - self.t0 >= self.interval:
            fps = self.n / (now - self.t0)
            print(f"[{self.name}] {fps:.1f} FPS")
            self.t0 = now
            self.n = 0


# --------------------------- Main loop ----------------------------------------

def main():
    # 1) Start capture
    cap = DxCapture(target_fps=CAPTURE_FPS, region=CAPTURE_REGION)
    cap.start()
    print(f"Capture started @ {CAPTURE_FPS} FPS target. Press Ctrl+C to stop.")

    # 2) Init SLAM (dummy for now)
    slam = make_slam()
    print("SLAM initialized (DummySlam). Replace with slam_bridge.SlamSystem when ready.")

    rate = Rate(CONTROL_HZ)
    cap_meter = FpsMeter("capture")
    ctrl_meter = FpsMeter("control")

    try:
        while True:
            item = cap.get_latest()
            if item is None:
                # No new frame yet; keep control cadence anyway
                rate.sleep()
                continue

            frame_bgr, ts = item  # frame is HxWx3 uint8 BGR
            cap_meter.tick()

            # Optional ROI crop (useful to remove letterbox/pillars if present)
            if ROI_CROP is not None:
                try:
                    frame_bgr = crop_roi(frame_bgr, ROI_CROP)
                except Exception as e:
                    print("ROI_CROP invalid or out of bounds:", e)

            # Downscale to SLAM input size (keep aspect, center-crop)
            frame_bgr_slam = resize_keep_aspect_center_crop(frame_bgr, SLAM_SIZE)

            # 3) SLAM track step (replace DummySlam with real bridge when ready)
            pose_4x4, state = slam.track_monocular(frame_bgr_slam, ts)

            # --- Example visualization (tiny overlay) -----------------------
            # Draw a small status LED + state text to confirm the loop is alive.
            vis = frame_bgr_slam.copy()
            color = (0, 255, 0) if state == 1 else (0, 0, 255)
            cv2.circle(vis, (14, 14), 6, color, -1)
            cv2.putText(vis, f"state={state}", (28, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.imshow("ow-agent main loop (to SLAM)", vis)
            if cv2.waitKey(1) == 27:  # ESC for quick exit
                break
            # ----------------------------------------------------------------

            # 4) Control tick (30 Hz fixed cadence)
            ctrl_meter.tick()
            rate.sleep()

    except KeyboardInterrupt:
        print("Stopping...")

    finally:
        # Clean shutdown
        try:
            slam.shutdown()
        except Exception:
            pass
        cap.stop()
        cv2.destroyAllWindows()
        print("Stopped cleanly.")


if __name__ == "__main__":
    main()
