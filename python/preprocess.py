# python/preprocess.py
from __future__ import annotations
import math
from typing import Optional, Tuple

import cv2
import numpy as np

Size = Tuple[int, int]           # (width, height)
ROI  = Tuple[int, int, int, int] # (x, y, w, h)


def to_gray_u8_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Convert BGR uint8 HxWx3 to GRAY uint8 HxW (contiguous).
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("Expected BGR frame with shape HxWx3.")
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if not gray.flags["C_CONTIGUOUS"]:
        gray = np.ascontiguousarray(gray)
    return gray


def crop_roi(frame: np.ndarray, roi: ROI) -> np.ndarray:
    """
    Crop a rectangular ROI from a frame. ROI=(x,y,w,h).
    """
    x, y, w, h = roi
    H, W = frame.shape[:2]
    if not (0 <= x < W and 0 <= y < H and w > 0 and h > 0 and x + w <= W and y + h <= H):
        raise ValueError(f"ROI {roi} out of bounds for frame {W}x{H}.")
    sub = frame[y:y+h, x:x+w]
    return sub if sub.flags["C_CONTIGUOUS"] else np.ascontiguousarray(sub)


def resize_keep_aspect_center_crop(frame: np.ndarray, out_size: Size) -> np.ndarray:
    """
    Resize while preserving aspect, then center-crop/pad to exactly out_size.
    Returns contiguous uint8.
    """
    out_w, out_h = out_size
    if out_w <= 0 or out_h <= 0:
        raise ValueError("out_size must be positive.")
    in_h, in_w = frame.shape[:2]

    # scale to cover (like a 'fill' resize), then center-crop
    scale = max(out_w / in_w, out_h / in_h)
    new_w = max(1, int(round(in_w * scale)))
    new_h = max(1, int(round(in_h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    # center-crop to target
    x0 = (new_w - out_w) // 2
    y0 = (new_h - out_h) // 2
    cropped = resized[y0:y0+out_h, x0:x0+out_w]
    return cropped if cropped.flags["C_CONTIGUOUS"] else np.ascontiguousarray(cropped)


def maybe_gamma(gray: np.ndarray, gamma: Optional[float]) -> np.ndarray:
    """
    Optional gamma correction on uint8 gray image.
    gamma=1.0 -> no change. Typical useful range ~[0.8, 1.2].
    """
    if gamma is None or abs(gamma - 1.0) < 1e-6:
        return gray
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    # LUT-based fast gamma
    inv = 1.0 / gamma
    lut = np.clip(np.round(((np.arange(256) / 255.0) ** inv) * 255.0), 0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def maybe_clahe(gray: np.ndarray, enable: bool, clip: float = 2.0, tiles: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    Optional CLAHE (contrast-limited adaptive histogram equalization).
    Disabled by default. Turn on if the scene is low-contrast; may add noise.
    """
    if not enable:
        return gray
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
    return clahe.apply(gray)


def preprocess_for_slam(
    frame_bgr: np.ndarray,
    out_size: Size = (640, 360),
    roi: Optional[ROI] = None,
    use_clahe: bool = False,
    gamma: Optional[float] = None,
) -> np.ndarray:
    """
    End-to-end preprocessing for ORB-SLAM3 monocular:
      - optional ROI crop (e.g., to remove letterbox bars)
      - resize with aspect preserved + center crop to out_size
      - BGR->GRAY uint8
      - optional gamma and/or CLAHE

    Returns: GRAY uint8 image of shape (out_h, out_w), contiguous.
    """
    img = frame_bgr
    if roi is not None:
        img = crop_roi(img, roi)

    img = resize_keep_aspect_center_crop(img, out_size)
    gray = to_gray_u8_bgr(img)

    if gamma is not None:
        gray = maybe_gamma(gray, gamma)
    if use_clahe:
        gray = maybe_clahe(gray, True)

    return gray


# --- simple interactive test (press ESC to quit) ------------------------------
if __name__ == "__main__":
    # Quick preview pipeline using DxCapture if available.
    try:
        from capture import DxCapture
        import time
        import cv2

        cap = DxCapture(target_fps=60, region=None)
        cap.start()
        print("Preprocess preview running. ESC to exit.")
        try:
            while True:
                item = cap.get_latest()
                if item is None:
                    continue
                frame, ts = item
                # frame = frame[:700, :, :]  # drop alpha if present
                proc = preprocess_for_slam(frame, out_size=(640, 360), roi=None, use_clahe=False, gamma=None)

                # show side-by-side for sanity
                vis = np.hstack((cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR), frame[:proc.shape[0], :proc.shape[1]]))
                cv2.imshow("preprocess (left=to SLAM, right=cropped src)", vis)
                if cv2.waitKey(1) == 27:
                    break
        finally:
            cap.stop()
            cv2.destroyAllWindows()
    except Exception as e:
        print("Optional preview requires capture.DxCapture and OpenCV GUI. Error:", e)
