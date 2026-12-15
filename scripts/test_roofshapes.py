#!/usr/bin/env python3
"""
Check scripts/roofshapes.py on roofs whose answer is known: build a roof of
a given shape, read it in cells as the laser would, with noise, gaps and a
tree, and see that the same shape and numbers come back.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_roofshapes.py
"""
import numpy as np
import shapely

from roofshapes import Outline, fit, height

RECTANGLE = shapely.box(0, 0, 16, 9)
ELL = shapely.Polygon([(0, 0), (18, 0), (18, 8), (8, 8), (8, 20), (0, 20)])


def scanned(polygon, shape, rng, noise=0.12, gaps=0.25, tree=True):
    """The cells a scan of this roof would give."""
    outline = Outline(polygon)
    west, south, east, north = polygon.bounds
    gx, gy = np.meshgrid(np.arange(west + 0.5, east), np.arange(south + 0.5, north))
    inside = shapely.contains_xy(polygon.buffer(-0.5), gx, gy)
    xy = np.column_stack([gx[inside], gy[inside]])
    xy = xy[rng.random(len(xy)) > gaps]
    z = height(shape, outline, xy) + rng.normal(0, noise, len(xy))
    if tree:
        over = np.hypot(*(xy - xy[0]).T) < 2.5
        z[over] += 4.0
    return outline, xy, z


def check(name, polygon, shape, expect, slope=None):
    rng = np.random.default_rng(7)
    outline, xy, z = scanned(polygon, shape, rng)
    found = fit(outline, xy, z)
    assert found["type"] == expect, f"{name}: expected {expect}, got {found['type']} ({found})"
    if slope is not None:
        assert abs(found["slope"] - slope) <= 2.5, f"{name}: slope {found['slope']}, expected {slope}"
    again = height(found, outline, xy)
    true = height(shape, outline, xy)
    assert np.sqrt(np.mean((again - true) ** 2)) < 0.25, f"{name}: the fitted roof is not the one built"
    print(f"ok  {name:28} {found['type']:8} rmse {found['rmse']:.2f} confidence {found['confidence']:.2f}")


check("gable 27°", RECTANGLE, {"type": "gable", "eaves": 20.0, "slope": 27.0}, "gable", 27)
check("gable 45°", RECTANGLE, {"type": "gable", "eaves": 20.0, "slope": 45.0}, "gable", 45)
check("gable 31°, not a common slope", RECTANGLE, {"type": "gable", "eaves": 20.0, "slope": 31.0}, "gable", 31)
check("hip 22°", RECTANGLE, {"type": "hip", "eaves": 20.0, "slope": 22.0}, "hip", 22)
check("flat", RECTANGLE, {"type": "flat", "height": 23.0}, "flat")
check("shed 14°", RECTANGLE, {"type": "shed", "height": 23.0, "at": [8.0, 4.5], "rise": [0.0, 0.25]}, "shed", 14)
check("mansard 65° then 20°", shapely.box(0, 0, 20, 12),
      {"type": "mansard", "eaves": 20.0, "slope": 65.0, "upper": 20.0, "break": 2.0}, "mansard")
check("gable on an L", ELL, {"type": "gable", "eaves": 20.0, "slope": 38.0}, "gable", 38)

# Too few cells: a marked guess, not a crash.
outline = Outline(shapely.box(0, 0, 3, 2))
guess = fit(outline, np.zeros((0, 2)), np.zeros(0), block_height=3.0, ground=10.0)
assert guess["type"] == "gable" and guess["confidence"] <= 0.1 and guess["assumed"]
print("ok  too few cells: a marked guess")
