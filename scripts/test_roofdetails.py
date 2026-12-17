#!/usr/bin/env python3
"""
Check scripts/roofdetails.py on a made-up scan: an aisle roof with three
buttresses across it and a chimney, a step in the roof, and a tree's
branches over one end. The buttresses and the chimney must be found, and
nothing else.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_roofdetails.py
"""
import numpy as np
import shapely

from roofdetails import find, wall_creases, wall_height

rng = np.random.default_rng(3)

# A roof 40 x 16 m, sloping up northwards, with a step of 4 m up at y = 10.
ROOF = shapely.box(0, 0, 40, 16)
BUTTRESSES = [8.0, 16.0, 24.0]      # walls 1 m thick along y, from y = 1 to 9, rising from 2 to 5 m over the roof
CHIMNEY = (33.0, 5.0)               # 1.6 m square, 3 m tall


def bare(xy):
    return 30.0 + 0.4 * xy[:, 1] + np.where(xy[:, 1] > 10, 4.0, 0.0)


def true(xy):
    z = bare(xy)
    for x in BUTTRESSES:
        on = (np.abs(xy[:, 0] - x) < 0.5) & (xy[:, 1] > 1) & (xy[:, 1] < 9)
        z = np.where(on, bare(xy) + 2 + 3 * (xy[:, 1] - 1) / 8, z)
    on = np.maximum(np.abs(xy[:, 0] - CHIMNEY[0]), np.abs(xy[:, 1] - CHIMNEY[1])) < 0.8
    return np.where(on, 32.0 + 3.0, z)


# The scan as in Uppsala: lines two metres apart, points 0.4 m apart along them.
xs, ys = np.meshgrid(np.arange(0.2, 40, 0.4), np.arange(0.7, 16, 2.1))
xy = np.column_stack([xs.ravel(), ys.ravel()]) + rng.normal(0, 0.15, (xs.size, 2))
xy = xy[shapely.contains_xy(ROOF, xy[:, 0], xy[:, 1])]
points = np.column_stack([xy, true(xy) + rng.normal(0, 0.05, len(xy))])
single = np.ones(len(points), bool)
# A tree's branches over the west end: first returns of several, at any height.
branches = np.column_stack([rng.uniform(0, 4, 25), rng.uniform(2, 8, 25), rng.uniform(33, 39, 25)])
points, single = np.vstack([points, branches]), np.concatenate([single, np.zeros(25, bool)])

# The roof as fitted: its step lies half a metre off where it was built.
walls = find(points, single, lambda spots: 30.0 + 0.4 * spots[:, 1] + np.where(spots[:, 1] > 10.5, 4.0, 0.0), ROOF)
long = sorted((w for w in walls if np.hypot(w["to"][0] - w["from"][0], w["to"][1] - w["from"][1]) > 4), key=lambda w: w["from"][0])
short = [w for w in walls if w not in long]

assert len(long) == 3, f"expected the three buttresses, found {len(long)} walls: {long}"
for x, wall in zip(BUTTRESSES, long):
    low, high = sorted([wall["from"], wall["to"]], key=lambda end: end[1])
    assert abs(low[0] - x) < 0.5 and abs(high[0] - x) < 0.5, f"buttress at x = {x} found at {low[0]}, {high[0]}"
    assert low[1] < 3.5 and high[1] > 6.5, f"buttress from y = 1 to 9 found from {low[1]} to {high[1]}"
    middle = np.array([[x, 5.0]])
    off = float(wall_height(wall, middle)[0] - true(middle)[0])
    assert abs(off) < 0.6, f"buttress top {off:+.2f} m off at its middle"
    assert wall["half"] <= 1.0 and np.isfinite(wall_height(wall, wall_creases(wall))).sum() > 10
print("ok  three buttresses, each a wall rising along its length")

assert len(short) == 1, f"expected one block, the chimney, found {len(short)}: {short}"
top = float(wall_height(short[0], np.array([CHIMNEY]))[0])
assert abs(top - 35.0) < 0.3, f"chimney top at {top:.2f} m, built at 35 m"
print(f"ok  the chimney, a block {top - bare(np.array([CHIMNEY]))[0]:.1f} m over the roof")

print("ok  nothing on the step in the roof, nothing from the tree")
