# python/intrinsics.py
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Literal, Tuple


FOVAxis = Literal["horizontal", "vertical", "diagonal"]


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    # We assume a perfect pinhole projection from the game renderer.
    # Distortion is zero.
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    def as_matrix(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        """Return the 3x3 camera matrix K in row-major order."""
        return (
            (self.fx, 0.0,      self.cx),
            (0.0,      self.fy, self.cy),
            (0.0,      0.0,     1.0),
        )

    def to_yaml_dict(self, fov_value_deg: float, fov_axis: FOVAxis) -> Dict:
        """Serialize to a simple YAML-able dict for configs/camera.yaml."""
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "distortion": {"k1": self.k1, "k2": self.k2, "p1": self.p1, "p2": self.p2, "k3": self.k3},
            "fov_degrees": {"value": float(fov_value_deg), "axis": fov_axis},
            "notes": [
                "Pinhole intrinsics derived from resolution + FOV.",
                "Game renderers typically have zero lens distortion; we store zeros.",
            ],
        }


def _f_from_fov(size_px: float, fov_deg: float) -> float:
    """
    Given a size in pixels along an axis (W, H, or diagonal) and the FOV along that axis,
    return focal length in pixels: f = (size/2) / tan(FOV/2).
    """
    if size_px <= 0:
        raise ValueError("size_px must be > 0")
    if not (0.0 < fov_deg < 179.9):
        raise ValueError("fov_deg must be in (0, 179.9)")
    fov_rad = math.radians(fov_deg)
    return (size_px / 2.0) / math.tan(fov_rad / 2.0)


def intrinsics_from_fov(
    width: int,
    height: int,
    fov_deg: float,
    axis: FOVAxis = "horizontal",
) -> CameraIntrinsics:
    """
    Compute camera intrinsics for a pinhole model from resolution and FOV.

    axis='horizontal'  -> use width for f
    axis='vertical'    -> use height for f
    axis='diagonal'    -> use diagonal for f (assumes square pixels)

    Returns CameraIntrinsics with:
      fx, fy in pixels
      cx = W/2, cy = H/2
      zero distortion
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be > 0")

    if axis == "horizontal":
        fx = _f_from_fov(width, fov_deg)
        fy = fx * (height / width)
    elif axis == "vertical":
        fy = _f_from_fov(height, fov_deg)
        fx = fy * (width / height)
    elif axis == "diagonal":
        diag = math.hypot(width, height)  # sqrt(W^2 + H^2)
        f = _f_from_fov(diag, fov_deg)
        fx = f
        fy = f
    else:
        raise ValueError("axis must be 'horizontal', 'vertical', or 'diagonal'")

    cx = width / 2.0
    cy = height / 2.0

    # Basic sanity checks
    if not (fx > 0 and fy > 0):
        raise AssertionError("Computed focal lengths must be positive.")

    return CameraIntrinsics(width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)


def infer_fov_from_intrinsics(width: int, height: int, fx: float, fy: float) -> Dict[str, float]:
    """Helper to round-trip FOVs from intrinsics (useful for validation)."""
    fov_x = 2.0 * math.degrees(math.atan((width / 2.0) / fx))
    fov_y = 2.0 * math.degrees(math.atan((height / 2.0) / fy))
    diag = math.hypot(width, height)
    # For diagonal FOV, assume square pixels (fx ≈ fy). Use average f in pixels.
    f_avg = 0.5 * (fx + fy)
    fov_d = 2.0 * math.degrees(math.atan((diag / 2.0) / f_avg))
    return {"horizontal_deg": fov_x, "vertical_deg": fov_y, "diagonal_deg": fov_d}


def write_camera_yaml(path: str, cam: CameraIntrinsics, fov_value_deg: float, fov_axis: FOVAxis) -> None:
    """
    Write a minimal configs/camera.yaml using only stdlib (no PyYAML).
    This keeps the project dependency-light.
    """
    d = cam.to_yaml_dict(fov_value_deg, fov_axis)
    lines = []
    lines.append(f"width: {d['width']}")
    lines.append(f"height: {d['height']}")
    lines.append(f"fx: {d['fx']:.9f}")
    lines.append(f"fy: {d['fy']:.9f}")
    lines.append(f"cx: {d['cx']:.9f}")
    lines.append(f"cy: {d['cy']:.9f}")
    lines.append("distortion:")
    lines.append(f"  k1: {d['distortion']['k1']}")
    lines.append(f"  k2: {d['distortion']['k2']}")
    lines.append(f"  p1: {d['distortion']['p1']}")
    lines.append(f"  p2: {d['distortion']['p2']}")
    lines.append(f"  k3: {d['distortion']['k3']}")
    lines.append("fov_degrees:")
    lines.append(f"  value: {d['fov_degrees']['value']}")
    lines.append(f"  axis: {d['fov_degrees']['axis']}")
    lines.append("notes:")
    for s in d["notes"]:
        lines.append(f"  - {s}")
    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


# --- CLI-style usage for convenience -----------------------------------------
if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Compute pinhole intrinsics from resolution + FOV.")
    parser.add_argument("--width", type=int, required=True, help="Image width in pixels")
    parser.add_argument("--height", type=int, required=True, help="Image height in pixels")
    parser.add_argument("--fov", type=float, required=True, help="FOV value in degrees")
    parser.add_argument("--axis", type=str, choices=["horizontal", "vertical", "diagonal"], default="horizontal",
                        help="Which FOV axis the value refers to")
    parser.add_argument("--out", type=str, default=os.path.join("configs", "camera.yaml"),
                        help="Output YAML path (default: configs/camera.yaml)")
    args = parser.parse_args()

    cam = intrinsics_from_fov(args.width, args.height, args.fov, axis=args.axis)

    # Round-trip validation
    rt = infer_fov_from_intrinsics(cam.width, cam.height, cam.fx, cam.fy)
    # Check the axis you specified matches within a small tolerance.
    tol_deg = 1e-3
    if args.axis == "horizontal":
        assert abs(rt["horizontal_deg"] - args.fov) < tol_deg, f"Horizontal FOV mismatch: {rt['horizontal_deg']} vs {args.fov}"
    elif args.axis == "vertical":
        assert abs(rt["vertical_deg"] - args.fov) < tol_deg, f"Vertical FOV mismatch: {rt['vertical_deg']} vs {args.fov}"
    else:
        assert abs(rt["diagonal_deg"] - args.fov) < tol_deg, f"Diagonal FOV mismatch: {rt['diagonal_deg']} vs {args.fov}"

    # Write YAML
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_camera_yaml(args.out, cam, fov_value_deg=args.fov, fov_axis=args.axis)

    # Print a quick summary
    print(f"W,H = {cam.width} x {cam.height}")
    print(f"fx, fy = {cam.fx:.6f}, {cam.fy:.6f}")
    print(f"cx, cy = {cam.cx:.6f}, {cam.cy:.6f}")
    print(f"Round-trip FOVs (deg): H={rt['horizontal_deg']:.6f}, V={rt['vertical_deg']:.6f}, D={rt['diagonal_deg']:.6f}")
    print(f"Written: {args.out}")
