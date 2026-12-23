"""Draw a tank farm with known fill levels, so the measurement can be scored."""
import cv2
import numpy as np

from .measure import Tank, shadow_vector


def _texture(rng, shape, scale, amount):
    small = rng.standard_normal((shape[0] // scale + 2, shape[1] // scale + 2)).astype(np.float32)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC) * amount


def farm(seed=0, size=(760, 1000), sun_azimuth=135.0, sun_elevation=42.0, count=14, noise=5.0,
         metres_per_pixel=0.6, wall=14.6):
    """Return (BGR image, tanks). Each tank carries its true shadow lengths."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grass = np.array([72, 112, 104], np.float32)
    img = grass + (_texture(rng, size, 60, 9) + _texture(rng, size, 6, 5))[..., None]
    outside = wall / np.tan(np.radians(sun_elevation)) / metres_per_pixel
    s = shadow_vector(sun_azimuth)
    tanks = []
    for _ in range(4000):
        if len(tanks) == count:
            break
        r = rng.uniform(34, 56)
        x, y = rng.uniform(r * 1.9, w - r * 1.9), rng.uniform(r * 1.9, h - r * 1.9)
        if all(np.hypot(x - t.x, y - t.y) > 1.15 * (r + t.r) + outside for t in tanks):
            fill = rng.uniform(0.05, 0.97)
            tanks.append(Tank(x, y, r, inside=(1 - fill) * outside, outside=outside))

    def blend(mask, colour):
        img[:] = img * (1 - mask[..., None]) + np.float32(colour) * mask[..., None]

    soft = lambda d: np.clip(d + 0.5, 0, 1)  # antialiased edge from a signed distance
    for t in tanks:  # pads first, so no pad covers a neighbour's shadow
        d = np.hypot(xx - t.x, yy - t.y)
        blend(soft(t.r * 1.75 - d), np.array([168, 180, 188]) + rng.normal(0, 5))
    for t in tanks:
        dx, dy = xx - t.x, yy - t.y
        u, v = dx * s[0] + dy * s[1], -dx * s[1] + dy * s[0]
        d = np.hypot(dx, dy)
        half = np.sqrt(np.clip(t.r**2 - v**2, 0, None))
        ground = soft(half + t.outside - u) * (u > 0) * (np.abs(v) < t.r)
        img *= (1 - 0.72 * ground)[..., None]
        disc = soft(t.r - d)
        roof = np.float32([214, 220, 222]) + (_texture(rng, size, 5, 6))[..., None]
        shade = soft(t.inside - (u + half))
        roof *= (1 - 0.74 * shade)[..., None]
        img[:] = img * (1 - disc[..., None]) + roof * disc[..., None]
        blend(soft(0.9 - np.abs(d - t.r)) * 0.8, (225, 228, 230))
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), tanks
