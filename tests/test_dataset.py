import numpy as np
import pytest

from drone_vision import config
from drone_vision.dataset import FlightCamera, Trajectory, load_flight_camera, load_flights
from drone_vision.geometry import Camera, look_at_pose

def make_traj():
    t = np.arange(0.0, 10.0, 0.1)
    enu = np.stack([t, 2 * t, np.full_like(t, 5.0)], axis=1)
    vel = np.tile([1.0, 2.0, 0.0], (t.size, 1))
    return Trajectory(t=t, enu=enu, vel=vel, pad_ref=np.zeros(3))

def test_trajectory_interpolation():
    tr = make_traj()
    np.testing.assert_allclose(tr.at(2.05), [2.05, 4.1, 5.0])
    assert tr.at(np.array([1.0, 2.0])).shape == (2, 3)
    assert np.isnan(tr.at(-1.0)).all() and np.isnan(tr.at(20.0)).all()
    assert tr.speed_at(3.0) == pytest.approx(np.sqrt(5.0))

def test_flight_camera_target_position():
    tr = make_traj()
    rvec, tvec = look_at_pose(np.zeros(3), 0.0, 0.0)
    cam = Camera(K=np.eye(3), dist=np.zeros(5), rvec=rvec, tvec=tvec)
    fc = FlightCamera(camera=cam, setup="A", video_shift_s=0.5, antenna_up_m=0.2,
                      rtk_offset=np.array([0.1, 0.0, 0.0]))
    np.testing.assert_allclose(fc.target_position(tr, 3.0), [2.6, 5.0, 4.8])

needs_data = pytest.mark.skipif(not config.SESSION_JSON.exists(), reason="data/ not available")

@needs_data
def test_load_flights():
    flights = load_flights()
    assert sorted(flights) == [100, 101, 102, 103, 104, 105, 106]
    for f in flights.values():
        assert f.video_path.exists() and f.audio_path.exists() and f.log_path.exists()
        assert 0 < f.takeoff_s < f.landing_s <= f.duration_s + 1e-6
        assert abs(f.offset_s) < 2.0
    assert flights[103].split == "test" and flights[102].split == "val"

@pytest.mark.skipif(not config.CAMERAS_JSON.exists(), reason="no cameras.json")
def test_load_flight_camera():
    fc = load_flight_camera(103)
    assert fc.setup == "A"
    assert fc.camera.fov_deg[0] == pytest.approx(101.4, abs=1.0)