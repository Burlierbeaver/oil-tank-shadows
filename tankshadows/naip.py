"""Download real aerial images (USDA NAIP, 0.3 to 1 m) from Microsoft Planetary Computer."""
import numpy as np

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"


def search(lon, lat, session=None):
    """NAIP images covering a point, newest first."""
    import requests

    r = (session or requests).post(STAC, json={
        "collections": ["naip"], "intersects": {"type": "Point", "coordinates": [lon, lat]}, "limit": 50}, timeout=60)
    r.raise_for_status()
    return sorted(r.json()["features"], key=lambda f: f["properties"]["datetime"], reverse=True)


def crop(url, lon, lat, metres=600):
    """Read a square around a point. Returns (BGR image, metres per pixel)."""
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import from_bounds

    with rasterio.open(url) as src:
        (x,), (y,) = transform("EPSG:4326", src.crs, [lon], [lat])
        h = metres / 2
        win = from_bounds(x - h, y - h, x + h, y + h, src.transform)
        rgb = src.read([1, 2, 3], window=win, boundless=True, fill_value=0)
        return np.moveaxis(rgb[::-1], 0, -1).copy(), abs(src.transform.a)


def fetch(lon, lat, metres=600):
    import requests

    items = search(lon, lat)
    if not items:
        raise SystemExit("No NAIP image covers that point (NAIP is United States only).")
    signed = requests.get(SIGN, params={"href": items[0]["assets"]["image"]["href"]}, timeout=60)
    signed.raise_for_status()
    img, mpp = crop(signed.json()["href"], lon, lat, metres)
    return img, mpp, items[0]["properties"]["datetime"][:10]
