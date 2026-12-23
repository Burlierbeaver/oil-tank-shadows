# oil-tank-shadows

Estimates how full oil storage tanks are from the shadows in an overhead image.

![Measured tanks](docs/tanks.png)

> **The image above is rendered, not a photo**, so the true levels are known and the method can be scored. The downloader for real aerial photos is included, but has not yet been run against the live service, and accuracy on real photos is untested.

## The idea

Many large tanks have a roof that floats on the oil. The tank wall casts one shadow on the ground (blue) and another on the roof inside (red). The lower the oil, the longer the inside shadow.

```
fill = 1 - inside shadow / outside shadow
```

The sun's height and the wall's height cancel out, so neither is needed.

## Run it

```bash
pip install -e .
oil-tank-shadows demo
oil-tank-shadows evaluate      # score on 30 rendered tank farms
```

On your own image, give the tank size range in pixels:

```bash
oil-tank-shadows measure image.png --min-radius 30 --max-radius 60
```

Add `--mpp` (metres per pixel) and `--sun-elevation` to get barrels. To download a US aerial photo:

```bash
pip install -e ".[live]"
oil-tank-shadows fetch --lon -96.75 --lat 35.94    # near Cushing, Oklahoma
```

## How it works

1. Propose circles with a Hough transform and fit each to its rim.
2. Work out the sun direction from which side of the tanks the ground is dark.
3. Slide each circle along that direction to the real rim. Shadow tips are circles too, and fool a plain detector.
4. Line up brightness profiles across the tank, take the median, and read where each shadow starts and ends.

## Accuracy on rendered scenes

30 scenes with varied sun and noise, 420 tanks:

| | |
|---|---|
| Tanks measured | 416 |
| Missed / false detections | 4 / 2 |
| Mean error | 2.1% of capacity |
| 95th percentile error | 8.9% of capacity |
| Sun direction, median error | 0.1 degrees |

![Accuracy](docs/accuracy.png)

The renderer and the measurement share the same geometry, so treat this as a best case.

## Limits

- Above roughly 85% full, the inside shadow can be too thin to see and the tank reads 100%.
- Fixed-roof tanks have no inside shadow and will also read as full.
- It assumes the camera looks straight down.
- One constant, the width of the wall's bright top edge, was calibrated on eight separate rendered scenes. Real images will need their own.

## Tests

`pip install -e ".[dev,live]" && pytest`
