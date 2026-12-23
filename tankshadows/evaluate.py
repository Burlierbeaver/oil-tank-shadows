import numpy as np

from .measure import detect, estimate_sun_azimuth, measure
from .render import farm


def run(farms=30, seed=100):
    """Score the full pipeline (find tanks, find the sun, measure) on unseen scenes."""
    true, got, missed, false, sun = [], [], 0, 0, []
    rng = np.random.default_rng(seed)
    for i in range(farms):
        az, el = rng.uniform(100, 260), rng.uniform(32, 60)
        img, truth = farm(seed + i, sun_azimuth=az, sun_elevation=el, noise=rng.uniform(2, 10))
        found = detect(img, 30, 60)
        guess = estimate_sun_azimuth(img, found)
        sun.append(abs((guess - az + 180) % 360 - 180))
        used = set()
        for t in truth:
            near = [(np.hypot(f.x - t.x, f.y - t.y), j) for j, f in enumerate(found)]
            d, j = min(near, default=(np.inf, -1))
            if d > t.r * 0.3:
                missed += 1
                continue
            used.add(j)
            f = measure(img, found[j], guess).fill
            if not np.isfinite(f):
                missed += 1
                continue
            true.append(t.fill)
            got.append(f)
        false += len(found) - len(used)
    true, got = np.array(true), np.array(got)
    return {"true": true, "got": got, "missed": missed, "false": false, "sun_error": np.array(sun)}
