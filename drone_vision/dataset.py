from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from . import config
from .geometry import Camera

@dataclass(frozen=True)
class Flight:
    id: int
    key: str
    description: str
    offset_s: float
    takeoff_s: float
    landing_s: float
    duration_s: float

    @property
    def video_path(self) -> Path:
        return config.VIDEO_DIR / f"{self.key}.mp4"

    @property
    def audio_path(self) -> Path:
        return config.AUDIO_DIR / f"{self.key}.wav"

    @property
    def log_path(self) -> Path:
        return config.LOG_DIR / f"{self.key}.ulg"

    @property
    def split(self) -> str:
        if self.id in config.TEST_FLIGHTS:
            return "test"
        if self.id in config.VAL_FLIGHTS:
            return "val"
        return "train"

@lru_cache(maxsize=1)
def load_flights() -> dict[int, Flight]:
    session = json.loads(config.SESSION_JSON.read_text(encoding="utf-8"))
    sync = json.loads(config.SYNC_JSON.read_text(encoding="utf-8"))["flights"]
    flights: dict[int, Flight] = {}

    for f in session["flights"]:
        key = Path(f["wav"]).stem
        s = sync[key]
        flights[f["id"]] = Flight(
            id=f["id"],
            key=key,
            description=f["description"],
            offset_s=float(s["offset_s"]),
            takeoff_s=float(f["takeoff_audio_s"]),
            landing_s=float(f["landing_audio_s"]),
            duration_s=float(s["audio_duration_s"]),
        )

    return flights

def get_flight(fid: int) -> Flight:
    return load_flights()[int(fid)]

@dataclass
class Trajectory:
    t: np.ndarray
    enu: np.ndarray
    vel: np.ndarray
    pad_ref: np.ndarray
    drift_end: np.ndarray | None = None

    def _interp(self, values: np.ndarray, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        tt = np.atleast_1d(t).ravel()
        out = np.stack([np.interp(tt, self.t, values[:, k], left=np.nan, right=np.nan)
                        for k in range(3)], axis=-1)
        return out.reshape(t.shape + (3,))

    def at(self, t) -> np.ndarray:
        return self._interp(self.enu, t)

    def velocity_at(self, t) -> np.ndarray:
        return self._interp(self.vel, t)

    def speed_at(self, t) -> np.ndarray:
        return np.linalg.norm(self.velocity_at(t), axis=-1)


def _cache_path(flight: Flight, drift_correction: bool) -> Path:
    suffix = "_drift" if drift_correction else ""

    return config.CACHE_DIR / "trajectories" / f"{flight.id}{suffix}.npz"

def load_trajectory(flight: Flight, drift_correction: bool = False, use_cache: bool = True) -> Trajectory:
    cache = _cache_path(flight, drift_correction)
    if use_cache and cache.exists():
        d = np.load(cache)
        drift = d["drift_end"] if d["drift_end"].size else None

        return Trajectory(d["t"], d["enu"], d["vel"], d["pad_ref"], drift)

    from pyulog import ULog

    ulog = ULog(str(flight.log_path), ["vehicle_local_position"])
    lp = ulog.get_dataset("vehicle_local_position").data
    t_log = (lp["timestamp"] - ulog.start_timestamp) / 1e6
    t = t_log + flight.offset_s
    # NED -> ENU
    enu = np.stack([lp["y"], lp["x"], -lp["z"]], axis=1).astype(float)
    vel = np.stack([lp["vy"], lp["vx"], -lp["vz"]], axis=1).astype(float)

    before = t < max(flight.takeoff_s - 0.5, t[0] + 0.5)
    pad = np.median(enu[before], axis=0)
    enu = enu - pad
    drift = None
    after = t > flight.landing_s + 1.0

    if drift_correction and after.sum() >= 5:
        drift = np.median(enu[after], axis=0)
        ramp = np.clip((t - flight.takeoff_s) / (flight.landing_s - flight.takeoff_s), 0.0, 1.0)
        enu = enu - ramp[:, None] * drift

    traj = Trajectory(t=t, enu=enu, vel=vel, pad_ref=pad, drift_end=drift)
    config.ensure_dir(cache.parent)
    np.savez(cache, t=traj.t, enu=traj.enu, vel=traj.vel, pad_ref=traj.pad_ref,
             drift_end=np.zeros(0) if drift is None else drift)
    
    return traj

class VideoReader:
    def __init__(self, path: Path | str, step: int = 1, start_frame: int = 0,
                 end_frame: int | None = None):
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))

        if not self.cap.isOpened():
            raise IOError(f"cannot open video {self.path}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or config.VIDEO_FPS
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.step = max(1, int(step))
        self.start_frame = max(0, int(start_frame))
        self.end_frame = self.n_frames if end_frame is None else min(int(end_frame), self.n_frames)

    @classmethod
    def for_flight(cls, flight: Flight, **kw) -> "VideoReader":
        return cls(flight.video_path, **kw)

    def frame_time(self, idx) -> np.ndarray:
        return np.asarray(idx, dtype=float) / self.fps

    def time_to_frame(self, t: float) -> int:
        return int(round(t * self.fps))

    def __len__(self) -> int:
        return max(0, (self.end_frame - self.start_frame + self.step - 1) // self.step)

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        if self.start_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)

        idx = self.start_frame

        while idx < self.end_frame:
            if (idx - self.start_frame) % self.step == 0:
                ok, frame = self.cap.read()
                if not ok:
                    break
                yield idx, idx / self.fps, frame
            else:
                if not self.cap.grab():
                    break
            idx += 1

    def read_at(self, idx: int) -> np.ndarray | None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

@dataclass
class FlightCamera:
    camera: Camera
    setup: str
    video_shift_s: float
    antenna_up_m: float
    rtk_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def target_position(self, traj: Trajectory, t) -> np.ndarray:
        p = traj.at(np.asarray(t, float) - self.video_shift_s)
        p[..., 2] -= self.antenna_up_m
        return p + self.rtk_offset

    def project_target(self, traj: Trajectory, t) -> np.ndarray:
        return self.camera.project(self.target_position(traj, t).reshape(-1, 3))


def load_flight_camera(fid: int, path: Path | None = None, use_rtk_offset: bool = True) -> FlightCamera:
    path = Path(path) if path is not None else config.CAMERAS_JSON
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run stage 1 calibration first")
    data = json.loads(path.read_text(encoding="utf-8"))

    for name, setup in data["setups"].items():
        if int(fid) in [int(x) for x in setup["flights"]]:
            offsets = data.get("rtk_offset_m", {})
            off = offsets.get(str(fid)) if use_rtk_offset else None
            
            return FlightCamera(
                camera=Camera.from_dict(setup["camera"]),
                setup=name,
                video_shift_s=float(setup.get("video_shift_s", 0.0)),
                antenna_up_m=float(setup.get("antenna_up_m", data.get("antenna_up_m", 0.0))),
                rtk_offset=np.zeros(3) if off is None else np.asarray(off, dtype=float),
            )
    raise KeyError(f"flight {fid} is not assigned to any camera setup in {path}")