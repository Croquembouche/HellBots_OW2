# python/capture.py
from __future__ import annotations
import threading
import time
from typing import Optional, Tuple

import numpy as np
try:
    import dxcam  # pip install dxcam
except ImportError as e:
    raise RuntimeError("dxcam is required. Install with: pip install dxcam") from e


BBox = Tuple[int, int, int, int]  # (left, top, right, bottom)


class DxCapture:
    """
    Threaded 'latest-frame' screen capture using Desktop Duplication (DXGI).
    - Frames are BGR uint8 HxWx3 (contiguous).
    - get_latest() returns (frame, timestamp) or None if nothing captured yet.
    - Use region to crop to your game window/center area.
    """
    def __init__(
        self,
        target_fps: int = 60,
        region: Optional[BBox] = None,
        output_color: str = "BGR",
        output_idx: int = 0,
    ) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be > 0")
        self._target_fps = int(target_fps)
        self._region = region
        self._cam = dxcam.create(output_idx=output_idx, output_color=output_color)

        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest: Optional[Tuple[np.ndarray, float]] = None

    def start(self) -> None:
        """
        Starts the Desktop Duplication capture thread.
        Note: If your game is in exclusive fullscreen and capture fails,
        switch Overwatch to borderless-windowed.
        """
        # dxcam starts its own producer; we also keep a reader loop to stamp timestamps.
        self._cam.start(target_fps=self._target_fps, region=self._region)
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        # Pull the latest frame as fast as possible, store only the newest.
        while not self._stop_evt.is_set():
            frame = self._cam.get_latest_frame()
            if frame is None:
                # No new frame yet; yield briefly to avoid a tight spin.
                time.sleep(0.001)
                continue

            # Ensure numpy contiguous BGR uint8 (dxcam already provides uint8)
            if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
                # Defensive check: enforce HxWx3
                frame = np.ascontiguousarray(frame).reshape(frame.shape[0], frame.shape[1], 3)
            elif not frame.flags['C_CONTIGUOUS']:
                frame = np.ascontiguousarray(frame)

            ts = time.time()
            with self._lock:
                self._latest = (frame, ts)

    def get_latest(self) -> Optional[Tuple[np.ndarray, float]]:
        """
        Returns the most recent (frame, timestamp) or None if nothing captured yet.
        Caller must treat the returned frame as read-only (no in-place edits).
        """
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._cam.stop()


# Optional: quick manual test (ESC to quit).
if __name__ == "__main__":
    import cv2  # for test display only

    cap = DxCapture(target_fps=60, region=None)  # set region=(L,T,R,B) later
    cap.start()
    print("Capture started. Press ESC in the window to exit.")
    try:
        while True:
            item = cap.get_latest()
            if item is not None:
                frame, ts = item
                # Draw a tiny FPS estimate
                cv2.putText(frame, time.strftime("%H:%M:%S", time.localtime(ts)),
                            (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.imshow("dxcam capture (BGR)", frame)
            # 1 ms GUI pump; ESC to quit
            if cv2.waitKey(1) == 27:
                break
    finally:
        cap.stop()
        cv2.destroyAllWindows()
