#!/usr/bin/env python3
"""
Check scripts/roofspires.py on made-up scans: a tower with a spire on it, a
spire on a church roof, and a tree over a shed, which is no spire.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_roofspires.py
"""
import numpy as np
import shapely

from roofspires import find, height

rng = np.random.default_rng(5)


def scan(polygon, roof, density=1.3):
    """Laser points on a roof given as height at each spot, as sparse as in Uppsala."""
    west, south, east, north = polygon.bounds
    count = rng.poisson(density * (east - west) * (north - south))
    xy = np.column_stack([rng.uniform(west, east, count), rng.uniform(south, north, count)])
    xy = xy[shapely.contains_xy(polygon, xy[:, 0], xy[:, 1])]
    return np.column_stack([xy, roof(xy) + rng.normal(0, 0.05, len(xy))])


# A tower 12 m square and 50 m high, an eight-sided spire 45 m tall on it, 4 m from axis to side at its foot.
TOWER = shapely.box(0, 0, 12, 12)
SPIRE = {"at": [6.0, 6.0], "base": 50.0, "top": 95.0, "half": 4.0, "sides": 8, "turn": 0.0}
tower = scan(TOWER, lambda xy: np.maximum(50.0, height(SPIRE, xy)), density=3.0)
spires, taken = find(tower, TOWER, ground=0.0)
assert len(spires) == 1, f"expected one spire on the tower, found {len(spires)}"
found = spires[0]
assert abs(found["base"] - 50) <= 2 and abs(found["top"] - 95) <= 3, f"spire from {found['base']} to {found['top']} m"
assert abs(found["half"] - 4) <= 1.2 and np.hypot(*(np.array(found["at"]) - 6)) <= 1.0, f"spire {found}"
assert not taken[tower[:, 2] < 49].any(), "points on the tower top taken as the spire"
print(f"ok  spire on a tower: {found['base']:.0f} to {found['top']:.0f} m, {found['half']:.1f} m to its side, "
      f"{found['sides']} sides")

# A thin spire on the ridge of a church roof.
CHURCH = shapely.box(0, 0, 40, 14)
RIDGE = {"at": [20.0, 7.0], "base": 26.0, "top": 50.0, "half": 1.5, "sides": 4, "turn": 0.0}
church = scan(CHURCH, lambda xy: np.maximum(19.0 + np.minimum(xy[:, 1], 14 - xy[:, 1]), height(RIDGE, xy)), density=8)
spires, _ = find(church, CHURCH, ground=0.0)
assert len(spires) == 1 and abs(spires[0]["top"] - 50) <= 3, f"ridge spire: {spires}"
print(f"ok  spire on a ridge: {spires[0]['base']:.0f} to {spires[0]['top']:.0f} m")

# A shed with a gable roof: nothing.
SHED = shapely.box(0, 0, 8, 5)
shed = scan(SHED, lambda xy: 2.5 + 0.5 * np.minimum(xy[:, 1], 5 - xy[:, 1]), density=4)
assert not find(shed, SHED, ground=0.0)[0], "a spire on a plain shed"
print("ok  no spire on a plain shed")

# A conifer over the shed, its crown spreading out past the walls: a tree, not a spire.
TREE = {"at": [7.0, 2.5], "base": 3.5, "top": 15.0, "half": 3.0, "sides": 0, "turn": 0.0}
crown = shapely.Point(7.0, 2.5).buffer(3.0)
both = scan(shapely.box(-2, -2, 12, 9), lambda xy: np.maximum(
    np.where(shapely.contains_xy(SHED, xy[:, 0], xy[:, 1]), 2.5 + 0.5 * np.minimum(xy[:, 1], 5 - xy[:, 1]), -np.inf),
    height(TREE, xy)), density=4)
both = both[np.isfinite(both[:, 2])]
inside = shapely.contains_xy(SHED, both[:, 0], both[:, 1])
spires, _ = find(both[inside], SHED, ground=0.0, around=both[~inside])
assert not spires, f"a tree taken for a spire: {spires}"
print("ok  a tree over a shed is no spire")
