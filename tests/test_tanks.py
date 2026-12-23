import numpy as np
import pytest

from tankshadows.measure import Tank, barrels, detect, estimate_sun_azimuth, measure, shadow_vector, site_fill
from tankshadows.render import farm


def test_shadow_points_away_from_the_sun():
    assert np.allclose(shadow_vector(180), [0, -1])  # sun in the south, shadow falls north (up)
    assert np.allclose(shadow_vector(90), [-1, 0])   # sun in the east, shadow falls west (left)


@pytest.mark.parametrize("azimuth,elevation", [(110, 35), (180, 50), (245, 42)])
def test_measures_known_tanks(azimuth, elevation):
    img, truth = farm(7, sun_azimuth=azimuth, sun_elevation=elevation)
    for t in truth:
        got = measure(img, Tank(t.x + 1, t.y - 1, t.r), azimuth)
        # Shadows thinner than the rim line cannot be seen, so allow 3 pixels.
        # The circle is nudged off centre because real detections never land exactly.
        assert abs(got.inside - t.inside) < 3
        assert abs(got.outside - t.outside) < 3


def test_finds_tanks_and_sun():
    img, truth = farm(3, sun_azimuth=150)
    found = detect(img, 30, 60)
    hits = sum(any(np.hypot(f.x - t.x, f.y - t.y) < 4 for f in found) for t in truth)
    assert hits >= len(truth) - 1
    assert len(found) <= len(truth) + 1
    assert estimate_sun_azimuth(img, found) == pytest.approx(150, abs=6)


def test_blank_image_has_no_tanks():
    assert detect(np.full((300, 300, 3), 128, np.uint8), 20, 60) == []


def test_site_fill_weights_big_tanks_more():
    small, big = Tank(0, 0, 10, inside=10, outside=10), Tank(0, 0, 30, inside=0, outside=10)
    assert site_fill([small, big]) == pytest.approx(0.9)


def test_barrels():
    t = Tank(0, 0, 50, inside=10, outside=20)
    held, cap = barrels(t, 0.6, 45)  # 30 m radius, 12 m wall
    assert cap == pytest.approx(np.pi * 900 * 12 * 6.28981)
    assert held == pytest.approx(cap / 2)


def test_naip_crop_reads_the_right_place(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    from tankshadows.naip import crop

    (x,), (y,) = transform("EPSG:4326", "EPSG:32614", [-96.75], [35.94])
    data = np.zeros((4, 400, 400), np.uint8)
    data[0, 200, 200] = 255  # one red pixel at the target
    with rasterio.open(tmp_path / "a.tif", "w", driver="GTiff", width=400, height=400, count=4, dtype="uint8",
                       crs="EPSG:32614", transform=from_origin(x - 120.3, y + 120.3, 0.6, 0.6)) as f:
        f.write(data)
    img, mpp = crop(str(tmp_path / "a.tif"), -96.75, 35.94, metres=60)
    assert mpp == pytest.approx(0.6)
    assert img.shape == (100, 100, 3)
    r, c = np.argwhere(img[..., 2] == 255)[0]
    assert abs(r - 50) <= 1 and abs(c - 50) <= 1
