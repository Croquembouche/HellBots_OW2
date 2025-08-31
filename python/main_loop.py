# python/main_loop.py
from __future__ import annotations
import time, math, csv, os, sys
from typing import Optional, Tuple
from pathlib import Path

import cv2  # import first so it binds to pip's GUI-enabled OpenCV
import numpy as np

# --------------------------- Config (edit here) -------------------------------
ROOT = Path(r"C:\Users\William He\PycharmProjects\HellBots")  # adjust if different
ORB  = ROOT / r"third_party\ORB_SLAM3"

# SLAM input size (keep small for real-time; matches preprocess default)
SLAM_SIZE: Tuple[int, int] = (640, 360)     # (width, height)

# If your game window has letterbox/pillar UI, crop a clean ROI here: (x, y, w, h)
CAPTURE_REGION: Optional[Tuple[int, int, int, int]] = None
ROI_CROP:      Optional[Tuple[int, int, int, int]] = None

# Rates
CAPTURE_FPS = 60
CONTROL_HZ  = 30

# ORB-SLAM3 configs
ORB_VOCAB_PATH = "configs/ORBvoc.txt" 
ORB_SETTINGS_YAML = "configs/orbslam3.yaml"
USE_VIEWER = True          # turn the built-in ORB-SLAM3 viewer on
ENABLE_CV_UI = False       # disable OpenCV windows to avoid HighGUI issues
if USE_VIEWER:
    os.add_dll_directory(r"C:\vcpkg\installed\x64-windows\bin")


# Logging (outputs written on clean shutdown)
LOG_DIR            = ROOT / "logs"
WRITE_TUM_TXT      = False
WRITE_POSE_CSV     = False

# Mini-map overlay scale (pixels per SLAM length unit)
MINIMAP_SCALE      = 40.0
MINIMAP_SIZE       = (220, 220)  # (h,w)

# --------------------------- DLL search & module path -------------------------
# Let Windows find ORB_SLAM3.dll (do NOT add vcpkg/bin here while using OpenCV UI)
os.add_dll_directory(str(ORB / r"build\Release"))

# Find the built extension (slam_bridge*.pyd)
sys.path.insert(0, str(ROOT / r"slam_bridge\build\Release"))

from capture import DxCapture
from preprocess import resize_keep_aspect_center_crop, crop_roi  # no weapon/HUD
from slam_bridge import SlamSystem

# --------------------------- Utilities ----------------------------------------
class Rate:
    def __init__(self, hz: float):
        assert hz > 0
        self._period = 1.0 / hz
        self._next = time.perf_counter()
    def sleep(self):
        self._next += self._period
        delay = self._next - time.perf_counter()
        if delay > 0: time.sleep(delay)
        else: self._next = time.perf_counter()

class FpsMeter:
    def __init__(self, name: str, interval_sec: float = 2.0):
        self.name, self.interval = name, interval_sec
        self.t0, self.n = time.time(), 0
    def tick(self):
        self.n += 1
        now = time.time()
        if now - self.t0 >= self.interval:
            fps = self.n / (now - self.t0)
            print(f"[{self.name}] {fps:.1f} FPS")
            self.t0, self.n = now, 0

def rpy_zyx_deg(R: np.ndarray) -> Tuple[float,float,float]:
    # ZYX (yaw-pitch-roll)
    yaw   = math.degrees(math.atan2(R[1,0], R[0,0]))
    pitch = math.degrees(math.asin(-R[2,0]))
    roll  = math.degrees(math.atan2(R[2,1], R[2,2]))
    return roll, pitch, yaw

def rotmat_to_quat_xyzw(R: np.ndarray) -> Tuple[float,float,float,float]:
    tr = R[0,0] + R[1,1] + R[2,2]
    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2,1] - R[1,2]) / S
        qy = (R[0,2] - R[2,0]) / S
        qz = (R[1,0] - R[0,1]) / S
    elif (R[0,0] > R[1,1]) and (R[0,0] > R[2,2]):
        S = math.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2]) * 2.0
        qw = (R[2,1] - R[1,2]) / S
        qx = 0.25 * S
        qy = (R[0,1] + R[1,0]) / S
        qz = (R[0,2] + R[2,0]) / S
    elif R[1,1] > R[2,2]:
        S = math.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2]) * 2.0
        qw = (R[0,2] - R[2,0]) / S
        qx = (R[0,1] + R[1,0]) / S
        qy = 0.25 * S
        qz = (R[1,2] + R[2,1]) / S
    else:
        S = math.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1]) * 2.0
        qw = (R[1,0] - R[0,1]) / S
        qx = (R[0,2] + R[2,0]) / S
        qy = (R[1,2] + R[2,1]) / S
        qz = 0.25 * S
    return (qx, qy, qz, qw)

def draw_minimap(dst: np.ndarray, traj_xyz: list, scale: float = MINIMAP_SCALE):
    h, w = MINIMAP_SIZE
    mini = np.zeros((h, w, 3), np.uint8); mini[:] = 30
    cx, cy = w // 2, h // 2
    pts = []
    for x, _, z in traj_xyz:
        px = int(cx + x * scale)
        py = int(cy - z * scale)
        pts.append([px, py])
    if len(pts) >= 2:
        cv2.polylines(mini, [np.array(pts, dtype=np.int32)], False, (200,200,200), 2)
    if pts:
        cv2.circle(mini, tuple(pts[-1]), 3, (0,255,0), -1)
    cv2.putText(mini, "top view x-z", (10, h-8), cv2.FONT_HERSHEY_PLAIN, 1.0, (180,180,180), 1)
    # paste mini at (10,10)
    H, W = dst.shape[:2]
    y0, x0 = 10, 10
    y1, x1 = y0 + h, x0 + w
    if y1 <= H and x1 <= W:
        dst[y0:y1, x0:x1] = mini

# --------------------------- Main ---------------------------------------------
def make_slam():
    return SlamSystem(ORB_VOCAB_PATH, ORB_SETTINGS_YAML, USE_VIEWER)

def main():
    # Capture
    cap = DxCapture(target_fps=CAPTURE_FPS, region=CAPTURE_REGION)
    cap.start()
    print(f"Capture started @ {CAPTURE_FPS} FPS target. Press Ctrl+C to stop.")

    # SLAM
    slam = make_slam()
    print("SLAM initialized (ORB-SLAM3 bridge).")

    # Logging buffers
    traj_xyz: list[Tuple[float,float,float]] = []
    pose_log: list[Tuple[float,float,float,float,float,float,float,float]] = []  # ts, tx,ty,tz, qx,qy,qz,qw

    rate = Rate(CONTROL_HZ)
    cap_meter = FpsMeter("capture")
    ctrl_meter = FpsMeter("control")

    try:
        while True:
            item = cap.get_latest()
            if item is None:
                rate.sleep()
                continue

            frame_bgr, ts = item  # HxWx3 uint8 BGR
            cap_meter.tick()

            # Optional ROI crop
            if ROI_CROP is not None:
                try:
                    frame_bgr = crop_roi(frame_bgr, ROI_CROP)
                except Exception as e:
                    print("ROI_CROP invalid or out of bounds:", e)

            # Resize to SLAM input
            frame_bgr_slam = resize_keep_aspect_center_crop(frame_bgr, SLAM_SIZE)

            # SLAM step
            pose_4x4, state = slam.track_monocular(frame_bgr_slam, ts)

            # Log pose if tracking
            if state > 0 and isinstance(pose_4x4, np.ndarray) and pose_4x4.shape == (4,4):
                R = pose_4x4[:3,:3]
                t = pose_4x4[:3, 3]
                traj_xyz.append((float(t[0]), float(t[1]), float(t[2])))
                qx,qy,qz,qw = rotmat_to_quat_xyzw(R)
                pose_log.append((float(ts), float(t[0]), float(t[1]), float(t[2]), qx,qy,qz,qw))
            if ENABLE_CV_UI:
                # --- HUD + mini-map (Option A) ---------------------------------
                vis = frame_bgr_slam.copy()
                color = (0, 255, 0) if state == 1 else (0, 0, 255)
                cv2.circle(vis, (604, 14), 6, color, -1)
                cv2.putText(vis, f"state={state}", (608, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                if state > 0:
                    roll,pitch,yaw = rpy_zyx_deg(pose_4x4[:3,:3])
                    tx,ty,tz = traj_xyz[-1]
                    cv2.putText(vis, f"t=({tx:+.2f},{ty:+.2f},{tz:+.2f})", (600, 45),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                    cv2.putText(vis, f"rpy=({roll:+.1f},{pitch:+.1f},{yaw:+.1f})", (600, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                draw_minimap(vis, traj_xyz, scale=MINIMAP_SCALE)

                cv2.imshow("ow-agent main loop (to SLAM)", vis)
                if cv2.waitKey(1) == 27:  # ESC to exit
                    break
                # ----------------------------------------------------------------
            ctrl_meter.tick()
            rate.sleep()

    except KeyboardInterrupt:
        print("Stopping...")

    finally:
        # Save logs
        try:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")

            if WRITE_TUM_TXT and pose_log:
                tum_path = LOG_DIR / f"traj_{stamp}.tum.txt"
                with open(tum_path, "w", encoding="utf-8") as f:
                    for (ts, tx, ty, tz, qx,qy,qz,qw) in pose_log:
                        f.write(f"{ts:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")
                print(f"Saved TUM trajectory: {tum_path}")

            if WRITE_POSE_CSV and pose_log:
                csv_path = LOG_DIR / f"traj_{stamp}.csv"
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["timestamp","tx","ty","tz","qx","qy","qz","qw"])
                    w.writerows(pose_log)
                print(f"Saved CSV trajectory: {csv_path}")
        except Exception as e:
            print("Log save failed:", e)

        # Clean shutdown
        try:
            # If your bridge later exposes native save calls, you can add:
            # if hasattr(slam, "save_trajectory_tum"): slam.save_trajectory_tum(str(LOG_DIR / f"orbslam3_{stamp}.tum.txt"))
            # if hasattr(slam, "save_keyframe_trajectory_tum"): slam.save_keyframe_trajectory_tum(str(LOG_DIR / f"orbslam3_kf_{stamp}.tum.txt"))
            # if hasattr(slam, "save_map"): slam.save_map(str(LOG_DIR / f"map_{stamp}.bin"))
            slam.shutdown()
        except Exception:
            pass

        cap.stop()
        # cv2.destroyAllWindows()
        print("Stopped cleanly.")

if __name__ == "__main__":
    main()
