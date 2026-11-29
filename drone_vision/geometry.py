from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_UNDISTORT_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)

def wrap_deg(a):
    return -((-np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0)

def ned_to_enu(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    
    return np.stack([v[..., 1], v[..., 0], -v[..., 2]], axis=-1)

def enu_to_azel(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(v, dtype=float)
    e, n, u = v[..., 0], v[..., 1], v[..., 2]
    az = np.degrees(np.arctan2(e, n)) % 360.0
    el = np.degrees(np.arctan2(u, np.hypot(e, n)))

    return az, el

def azel_to_enu(az_deg, el_deg) -> np.ndarray:
    az = np.radians(np.asarray(az_deg, dtype=float))
    el = np.radians(np.asarray(el_deg, dtype=float))

    return np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], axis=-1)

def angular_distance_deg(az1, el1, az2, el2) -> np.ndarray:
    d1 = azel_to_enu(az1, el1)
    d2 = azel_to_enu(az2, el2)
    dot = np.clip(np.sum(d1 * d2, axis=-1), -1.0, 1.0)

    return np.degrees(np.arccos(dot))

def look_at_pose(center: np.ndarray, az_deg: float, el_deg: float, roll_deg: float = 0.0):
    fwd = azel_to_enu(az_deg, el_deg)
    up_w = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up_w)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])

    if roll_deg:
        r = np.radians(roll_deg)
        Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        R = Rz @ R

    rvec = cv2.Rodrigues(R)[0].ravel()
    tvec = -R @ np.asarray(center, dtype=float)

    return rvec, tvec


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    image_size: tuple[int, int] = (1920, 1080)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=float).reshape(3, 3)
        self.dist = np.asarray(self.dist, dtype=float).ravel()
        self.rvec = np.asarray(self.rvec, dtype=float).reshape(3)
        self.tvec = np.asarray(self.tvec, dtype=float).reshape(3)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))

    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.tvec

    @property
    def optical_axis(self) -> np.ndarray:
        return self.R[2].copy()

    @property
    def fov_deg(self) -> tuple[float, float]:
        w, h = self.image_size
        fx, fy = self.K[0, 0], self.K[1, 1]

        return (float(np.degrees(2 * np.arctan(w / (2 * fx)))),
                float(np.degrees(2 * np.arctan(h / (2 * fy)))))

    def project(self, pts_world: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_world, dtype=float).reshape(-1, 3)
        out = np.full((pts.shape[0], 2), np.nan)
        z = (self.R @ pts.T).T[:, 2] + self.tvec[2]
        ok = np.isfinite(pts).all(axis=1) & (z > 1e-3)
        if ok.any():
            img, _ = cv2.projectPoints(pts[ok], self.rvec, self.tvec, self.K, self.dist)
            out[ok] = img.reshape(-1, 2)

        return out

    def azel_to_pixel(self, az_deg, el_deg) -> np.ndarray:
        d = azel_to_enu(np.atleast_1d(az_deg), np.atleast_1d(el_deg)).reshape(-1, 3)

        return self.project(self.center + 1000.0 * d)

    def pixel_to_ray_cam(self, px: np.ndarray) -> np.ndarray:
        px = np.asarray(px, dtype=float).reshape(-1, 1, 2)
        norm = cv2.undistortPointsIter(px, self.K, self.dist, None, None,
                                       _UNDISTORT_CRITERIA).reshape(-1, 2)
        rays = np.hstack([norm, np.ones((norm.shape[0], 1))])

        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    def pixel_to_direction(self, px: np.ndarray) -> np.ndarray:
        return (self.R.T @ self.pixel_to_ray_cam(px).T).T

    def pixel_to_azel(self, px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return enu_to_azel(self.pixel_to_direction(px))

    def pixel_angular_size(self, px: np.ndarray) -> np.ndarray:
        px = np.asarray(px, dtype=float).reshape(-1, 2)
        r0 = self.pixel_to_ray_cam(px)
        rx = self.pixel_to_ray_cam(px + [1.0, 0.0])
        ry = self.pixel_to_ray_cam(px + [0.0, 1.0])
        ax = np.arccos(np.clip(np.sum(r0 * rx, axis=1), -1, 1))
        ay = np.arccos(np.clip(np.sum(r0 * ry, axis=1), -1, 1))

        return np.degrees(0.5 * (ax + ay))

    def undistort(self, frame: np.ndarray, alpha: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        w, h = self.image_size
        new_K, _ = cv2.getOptimalNewCameraMatrix(self.K, self.dist, (w, h), alpha, (w, h))

        return cv2.undistort(frame, self.K, self.dist, None, new_K), new_K

    def to_dict(self) -> dict:
        az, el = enu_to_azel(self.optical_axis)
        return {
            "image_size": list(self.image_size),
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "rvec": self.rvec.tolist(),
            "tvec": self.tvec.tolist(),
            "center_enu": self.center.tolist(),
            "optical_axis_azel_deg": [float(az), float(el)],
            "fov_deg": list(self.fov_deg),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(K=d["K"], dist=d["dist"], rvec=d["rvec"], tvec=d["tvec"],
                   image_size=tuple(d.get("image_size", (1920, 1080))),
                   meta=dict(d.get("meta", {})))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Camera":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
