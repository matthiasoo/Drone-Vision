import numpy as np
import pytest

from drone_vision.geometry import (
    Camera, angular_distance_deg, azel_to_enu, enu_to_azel, look_at_pose, ned_to_enu, wrap_deg,
)

def make_camera(dist=(0.0, 0.0, 0.0, 0.0, 0.0), center=(1.0, -2.0, 1.5), az=350.0, el=5.0, roll=0.0):
    K = np.array([[786.0, 0, 960.0], [0, 786.0, 540.0], [0, 0, 1]])
    rvec, tvec = look_at_pose(np.array(center), az, el, roll)
    return Camera(K=K, dist=np.array(dist), rvec=rvec, tvec=tvec)

@pytest.mark.parametrize("az,el", [(0, 0), (45, 10), (90, -5), (180, 30), (270, 60), (359.5, -80), (123.4, 0.1)])
def test_azel_roundtrip(az, el):
    az2, el2 = enu_to_azel(azel_to_enu(az, el))
    assert abs(wrap_deg(az2 - az)) < 1e-9
    assert abs(el2 - el) < 1e-9

def test_compass_convention():
    assert enu_to_azel(np.array([1.0, 0, 0]))[0] == pytest.approx(90.0)
    assert enu_to_azel(np.array([0, 1.0, 0]))[0] == pytest.approx(0.0)
    assert enu_to_azel(np.array([0, -1.0, 0]))[0] == pytest.approx(180.0)
    assert enu_to_azel(np.array([-1.0, 0, 0]))[0] == pytest.approx(270.0)
    assert enu_to_azel(np.array([1.0, 0, 1.0]))[1] == pytest.approx(45.0)

def test_ned_to_enu():
    np.testing.assert_allclose(ned_to_enu(np.array([1.0, 2.0, 3.0])), [2.0, 1.0, -3.0])

def test_wrap_and_angular_distance():
    assert wrap_deg(340) == pytest.approx(-20)
    assert wrap_deg(180) == pytest.approx(180)
    assert wrap_deg(-180) == pytest.approx(180)
    assert wrap_deg(359.0 - 1.0) == pytest.approx(-2.0)
    assert angular_distance_deg(355, 0, 5, 0) == pytest.approx(10.0)
    assert angular_distance_deg(10, 89, 190, 89) == pytest.approx(2.0, abs=1e-9)

def test_look_at_pose():
    center = np.array([1.0, -2.0, 1.5])
    cam = make_camera(center=center, az=350.0, el=5.0)
    np.testing.assert_allclose(cam.center, center, atol=1e-9)
    az, el = enu_to_azel(cam.optical_axis)
    assert wrap_deg(az - 350.0) == pytest.approx(0.0, abs=1e-9)
    assert el == pytest.approx(5.0, abs=1e-9)
    paz, pel = cam.pixel_to_azel(np.array([[960.0, 540.0]]))
    assert wrap_deg(paz[0] - 350.0) == pytest.approx(0.0, abs=1e-6)
    assert pel[0] == pytest.approx(5.0, abs=1e-6)
    px = cam.azel_to_pixel([355.0, 350.0], [5.0, 10.0])
    assert px[0, 0] > 960.0 and abs(px[0, 1] - 540.0) < 30
    assert px[1, 1] < 540.0

def test_project_behind_camera_is_nan():
    cam = make_camera(center=(0, 0, 0), az=0.0, el=0.0)
    px = cam.project(np.array([[0.0, 10.0, 0.0], [0.0, -10.0, 0.0], [np.nan, 1.0, 0.0]]))
    assert np.isfinite(px[0]).all()
    assert np.isnan(px[1]).all() and np.isnan(px[2]).all()

@pytest.mark.parametrize("dist", [(0, 0, 0, 0, 0), (-0.015, 0.005, 0, 0, 0), (-0.10, 0.01, 0, 0, 0.0)])
def test_pixel_azel_roundtrip(dist):
    cam = make_camera(dist=dist, roll=3.0)
    xs, ys = np.meshgrid(np.linspace(20, 1900, 9), np.linspace(20, 1060, 7))
    px = np.stack([xs.ravel(), ys.ravel()], axis=1)
    az, el = cam.pixel_to_azel(px)
    back = cam.azel_to_pixel(az, el)
    np.testing.assert_allclose(back, px, atol=1e-3)

def test_pixel_angular_size_and_fov():
    cam = make_camera()
    hfov, vfov = cam.fov_deg
    assert hfov == pytest.approx(101.3, abs=0.2)
    s = cam.pixel_angular_size(np.array([[960.0, 540.0]]))[0]
    assert s == pytest.approx(np.degrees(1 / 786.0), rel=1e-3)

def test_serialisation_roundtrip(tmp_path):
    cam = make_camera(dist=(-0.02, 0.01, 0, 0, 0))
    cam.meta = {"method": "test"}
    p = tmp_path / "cam.json"
    cam.save(p)
    cam2 = Camera.load(p)
    np.testing.assert_allclose(cam2.K, cam.K)
    np.testing.assert_allclose(cam2.rvec, cam.rvec)
    np.testing.assert_allclose(cam2.center, cam.center)
    assert cam2.meta == {"method": "test"}
    pts = np.array([[10.0, 100.0, 20.0], [-30.0, 200.0, 5.0]])
    np.testing.assert_allclose(cam2.project(pts), cam.project(pts))