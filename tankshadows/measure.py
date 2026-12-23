"""Shadow geometry.

A floating roof sits on the oil. The tank wall casts two shadows:

  outside, on the ground   length = wall height          / tan(sun elevation)
  inside, on the roof      length = wall above the roof  / tan(sun elevation)

Dividing them cancels the sun angle and the wall height:

  fill = 1 - inside / outside

Coordinates: u runs in the direction shadows point, v across it.
"""
from dataclasses import dataclass

import cv2
import numpy as np


# The lit top edge of the wall hides about this many pixels of each shadow.
# Calibrated on rendered scenes 1 to 8, which the evaluation does not use.
RIM = 1.8


@dataclass
class Tank:
    x: float
    y: float
    r: float
    inside: float = np.nan
    outside: float = np.nan

    @property
    def fill(self):
        return float(np.clip(1 - self.inside / self.outside, 0, 1))


def shadow_vector(sun_azimuth):
    """Unit image vector (x right, y down) for shadows, sun azimuth clockwise from north."""
    a = np.radians(sun_azimuth)
    return np.array([-np.sin(a), np.cos(a)])


def to_gray(image):
    g = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32)


def sample(gray, x, y):
    return cv2.remap(gray, np.float32(x), np.float32(y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _ring(tank_xyr, radii, angles):
    x, y, r = tank_xyr
    rr = (r * np.asarray(radii))[:, None]
    return x + rr * np.cos(angles), y + rr * np.sin(angles)


def detect(image, min_radius, max_radius, limit=200, sensitivity=24):
    """Find circular tanks: Hough proposals, then a fit of each rim to the edges."""
    gray = to_gray(image)
    soft = cv2.GaussianBlur(gray, (0, 0), 1.2)
    found = cv2.HoughCircles(soft.astype(np.uint8), cv2.HOUGH_GRADIENT, 1.2, min_radius * 0.5,
                             param1=90, param2=sensitivity, minRadius=min_radius, maxRadius=max_radius)
    if found is None:
        return []
    angles = np.linspace(0, 2 * np.pi, 120, endpoint=False).astype(np.float32)

    def edge(x, y, r):
        a = sample(soft, *_ring((x, y, 1), [r - 1.5, r + 1.5], angles))
        return float(np.minimum(np.abs(a[1] - a[0]), 60).mean())

    def climb(x, y, r):
        best = (edge(x, y, r), x, y, r)
        for step in (3, 1.5, 0.75, 0.4):
            moved = True
            while moved:
                moved = False
                _, x0, y0, r0 = best
                for dx, dy, dr in ((step, 0, 0), (-step, 0, 0), (0, step, 0), (0, -step, 0), (0, 0, step), (0, 0, -step)):
                    if min_radius * 0.8 <= r0 + dr <= max_radius * 1.2:
                        c = (edge(x0 + dx, y0 + dy, r0 + dr), x0 + dx, y0 + dy, r0 + dr)
                        if c[0] > best[0] + 1e-6:
                            best, moved = c, True
        return best

    fitted = [climb(*c) for c in np.atleast_2d(found[0])[:limit]]
    # The far end of each ground shadow is a circle too, the same size as the tank,
    # and so is the lit part of the roof. Both sit on the sun line through the rim.
    # Only the real rim has shadow on one side and lit ground on the other, so work
    # out the sun line, slide each circle along it and keep the most lopsided spot.
    if not fitted:
        return []
    sides = np.array([_dark_side(gray, x, y, r) for _, x, y, r in fitted])
    s = sides[np.hypot(*sides.T) > np.quantile(np.hypot(*sides.T), 0.6)].sum(axis=0)
    s = s / max(np.hypot(*s), 1e-9)
    scored = []
    for _, x, y, r in fitted:
        spots = [(x + k * s[0], y + k * s[1]) for k in np.arange(-r, r + 1, 2.0)]
        value = [_dark_side(gray, *c, r) @ s + edge(*c, r) for c in spots]
        best = climb(*spots[int(np.argmax(value))], r)
        lopsided = _dark_side(gray, *best[1:]) @ s
        scored.append((lopsided + best[0], lopsided, *best[1:]))
    keep = []
    for _, lopsided, x, y, r in sorted(scored, reverse=True):
        whole = r < x < gray.shape[1] - r and r < y < gray.shape[0] - r
        if lopsided < 12 or not whole:
            continue
        if all(np.hypot(x - t.x, y - t.y) > 0.9 * (r + t.r) for t in keep):
            keep.append(Tank(float(x), float(y), float(r)))
    return keep


def _dark_side(gray, x, y, r):
    """Vector towards the darker ground around a rim. Its length is the contrast."""
    ang = np.linspace(0, 2 * np.pi, 180, endpoint=False).astype(np.float32)
    ring = sample(gray, *_ring((x, y, r), np.linspace(1.08, 1.2, 4), ang)).mean(axis=0)
    dark = np.median(np.sort(ring)[-60:]) - ring
    return np.array([np.mean(dark * np.cos(ang)), np.mean(dark * np.sin(ang))])


def estimate_sun_azimuth(image, tanks):
    """The ground just outside each rim is dark on the side shadows fall."""
    gray = to_gray(image)
    total = np.sum([_dark_side(gray, t.x, t.y, t.r) for t in tanks], axis=0)
    return float(np.degrees(np.arctan2(-total[0], total[1])) % 360)


def _jumps(profile, step):
    """Change in log brightness across each point, using 1.25 pixels either side.

    Shadow dims every surface by about the same ratio, so its edges look alike in
    log brightness on pale concrete and on dark grass.
    """
    w = int(1.25 / step)
    total = np.r_[0, np.cumsum(np.log(np.maximum(profile, 1)))]
    i = np.arange(w, len(profile) - w)
    out = np.zeros(len(profile))
    out[i] = (total[i + w] - total[i]) / w - (total[i] - total[i - w]) / w
    return out


def _shadow_length(profile, step, slack, min_ratio=1.35):
    """Length of the shadow that starts within `slack` pixels of the rim.

    Both ends are read from the picture, so a rim fitted a pixel off does not
    matter. Returns (length, start was seen, end was seen).
    """
    j = _jumps(profile, step)
    near = int(2 * slack / step)
    start = int(np.argmin(j[:near]))
    seen = j[start] < -np.log(min_ratio)
    if not seen:
        start = near // 2
    rest = j[start + 1 :]
    if rest.max() < np.log(min_ratio):
        return np.nan, seen, False
    first = int(np.flatnonzero(rest > 0.7 * rest.max())[0])  # skip a neighbour's shadow further out
    peak = first + int(np.argmax(rest[first : first + int(2.5 / step)]))
    return (peak + 1) * step, seen, True


def measure(image, tank, sun_azimuth, chords=25, step=0.25, slack=5.0):
    """Fill in tank.inside and tank.outside, in pixels.

    Along any line parallel to the sun, each shadow has the same length measured
    from the rim. Lining those profiles up and taking the median removes noise.
    """
    gray = cv2.GaussianBlur(to_gray(image), (0, 0), 0.5)
    s = shadow_vector(sun_azimuth)
    across = np.array([-s[1], s[0]])
    r = tank.r
    v = np.linspace(-0.55, 0.55, chords) * r
    half = np.sqrt(r**2 - v**2)

    def profile(start, length):
        u = (start - slack)[:, None] + np.arange(0, length + slack, step)
        x = tank.x + u * s[0] + v[:, None] * across[0]
        y = tank.y + u * s[1] + v[:, None] * across[1]
        return np.median(sample(gray, x, y), axis=0)

    tank.outside, _, ok = _shadow_length(profile(half, 1.9 * r), step, slack)
    if not ok:
        return tank
    tank.outside += RIM
    length, seen, ended = _shadow_length(profile(-half, min(tank.outside + 4, 1.6 * r)), step, slack)
    if not seen:
        tank.inside = 0.0  # the roof is lit right up to the wall: full
    else:
        tank.inside = min(length + RIM, tank.outside) if ended else tank.outside
    return tank


def site_fill(tanks):
    """Average fill weighted by floor area, which assumes equal wall heights."""
    ok = [t for t in tanks if np.isfinite(t.fill)]
    if not ok:
        return np.nan
    return float(np.average([t.fill for t in ok], weights=[t.r**2 for t in ok]))


def barrels(tank, metres_per_pixel, sun_elevation):
    """(oil held, capacity) in barrels, using the outside shadow to get wall height."""
    height = tank.outside * metres_per_pixel * np.tan(np.radians(sun_elevation))
    capacity = np.pi * (tank.r * metres_per_pixel) ** 2 * height * 6.28981
    return tank.fill * capacity, capacity
