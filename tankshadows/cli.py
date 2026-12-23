import argparse
from pathlib import Path

import cv2
import numpy as np

from .measure import barrels, detect, estimate_sun_azimuth, measure, shadow_vector, site_fill
from .render import farm


def annotate(img, tanks, sun):
    out = img.copy()
    s = shadow_vector(sun)
    for t in tanks:
        c = (int(round(t.x)), int(round(t.y)))
        cv2.circle(out, c, int(round(t.r)), (0, 214, 255), 2, cv2.LINE_AA)
        a = np.array([t.x, t.y]) - s * t.r
        cv2.line(out, tuple(np.intp(a)), tuple(np.intp(a + s * t.inside)), (80, 80, 255), 3, cv2.LINE_AA)
        b = np.array([t.x, t.y]) + s * t.r
        cv2.line(out, tuple(np.intp(b)), tuple(np.intp(b + s * t.outside)), (255, 180, 60), 3, cv2.LINE_AA)
        text = f"{t.fill:.0%}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
        x, y = c[0] - w // 2, c[1] + h // 2
        cv2.rectangle(out, (x - 5, y - h - 5), (x + w + 5, y + 6), (25, 20, 20), -1)
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.6, (90, 225, 255), 1, cv2.LINE_AA)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Estimate oil tank levels from shadows.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="measure a rendered tank farm with known levels")
    d.add_argument("--seed", type=int, default=4)
    d.add_argument("--out", default="out")
    e = sub.add_parser("evaluate", help="score on many rendered farms")
    e.add_argument("--farms", type=int, default=30)
    e.add_argument("--out", default="out")
    m = sub.add_parser("measure", help="measure your own overhead image")
    m.add_argument("image")
    m.add_argument("--min-radius", type=int, required=True, help="smallest tank radius in pixels")
    m.add_argument("--max-radius", type=int, required=True)
    m.add_argument("--sun-azimuth", type=float, help="degrees clockwise from north; estimated if omitted")
    m.add_argument("--sun-elevation", type=float, help="with --mpp, also reports barrels")
    m.add_argument("--mpp", type=float, help="metres per pixel")
    m.add_argument("--sensitivity", type=int, default=24, help="lower finds more circles, and more false ones")
    m.add_argument("--out", default="out")
    f = sub.add_parser("fetch", help="download a NAIP aerial image (needs the 'live' extra)")
    f.add_argument("--lon", type=float, required=True)
    f.add_argument("--lat", type=float, required=True)
    f.add_argument("--metres", type=float, default=600)
    f.add_argument("--out", default="out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.cmd == "fetch":
        from .naip import fetch

        img, mpp, date = fetch(a.lon, a.lat, a.metres)
        cv2.imwrite(str(out / "naip.png"), img)
        print(f"wrote {out}/naip.png, taken {date}, {mpp:.2f} metres per pixel")
        return
    if a.cmd == "evaluate":
        from .evaluate import run
        from .plot import scatter

        r = run(a.farms)
        err = np.abs(r["true"] - r["got"])
        print(f"{len(err)} tanks measured, {r['missed']} missed, {r['false']} false detections")
        print(f"fill error: mean {err.mean():.1%}, 95th percentile {np.quantile(err, 0.95):.1%} of capacity")
        print(f"sun direction error: median {np.median(r['sun_error']):.1f} degrees")
        scatter(r["true"], r["got"], out / "accuracy.png")
        return

    truth = None
    if a.cmd == "demo":
        img, truth = farm(a.seed)
        tanks = detect(img, 30, 60)
        sun = None
    else:
        img = cv2.imread(a.image)
        if img is None:
            ap.error(f"cannot read {a.image}")
        tanks = detect(img, a.min_radius, a.max_radius, sensitivity=a.sensitivity)
        sun = a.sun_azimuth
    if not tanks:
        raise SystemExit("No tanks found. Check the radius range.")
    sun = estimate_sun_azimuth(img, tanks) if sun is None else sun
    tanks = [t for t in (measure(img, t, sun) for t in tanks) if np.isfinite(t.fill)]
    print(f"{len(tanks)} tanks, sun azimuth {sun:.0f} degrees, site {site_fill(tanks):.0%} full")
    if truth:
        print(f"true site level {site_fill(truth):.0%}")
    if a.cmd == "measure" and a.mpp and a.sun_elevation:
        held, cap = np.sum([barrels(t, a.mpp, a.sun_elevation) for t in tanks], axis=0)
        print(f"about {held / 1e6:.2f} of {cap / 1e6:.2f} million barrels")
    cv2.imwrite(str(out / "tanks.png"), annotate(img, tanks, sun))
    print(f"wrote {out}/tanks.png")


if __name__ == "__main__":
    main()
