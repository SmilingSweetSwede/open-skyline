#!/usr/bin/env python3
"""
Check scripts/roofplanes.py on a roof whose answer is known: a small church,
a steep gabled nave with a lower aisle along one side and a tower at one
end, scanned as sparse laser points with noise. The planes found must give
the roof back, its ridge straight and its drop to the aisle sharp.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_roofplanes.py
"""
import numpy as np
import shapely

from roofplanes import Planes, build

# Nave 40 x 12 m along x, aisle 40 x 6 m south of it, tower 8 x 8 m at the west end.
NAVE = shapely.box(8, 0, 48, 12)
AISLE = shapely.box(8, -6, 48, 0)
TOWER = shapely.box(0, -2, 8, 10)
CHURCH = shapely.union_all([NAVE, AISLE, TOWER])
SLOPE = np.tan(np.radians(45))


def roof(xy):
    """The church's true roof height at each spot."""
    x, y = xy[:, 0], xy[:, 1]
    nave = 20.0 + SLOPE * np.minimum(y, 12 - y)            # eaves 20 m, ridge 26 m on y = 6
    aisle = 14.0 + 0.3 * (y + 6)                            # a shed rising north to 15.8 m
    tower = np.full(len(xy), 40.0)
    return np.where(x < 8, tower, np.where(y < 0, aisle, nave))


rng = np.random.default_rng(11)
area = CHURCH.area
xy = np.column_stack([rng.uniform(0, 48, int(4 * area)), rng.uniform(-6, 12, int(4 * area))])
xy = xy[shapely.contains_xy(CHURCH.buffer(-0.3), xy[:, 0], xy[:, 1])]
xy = xy[rng.random(len(xy)) < 1.3 / 4]                       # 1.3 points per square metre, as in Uppsala
points = np.column_stack([xy, roof(xy) + rng.normal(0, 0.05, len(xy))])

shape = build(CHURCH, points)
assert shape is not None and shape["type"] == "planes", "no planes found"
planes = Planes(shape)
print(f"ok  {len(shape['planes'])} planes, {len(shape['pairs'])} lines between them")

# Away from the lines where parts meet, the roof is given back to within centimetres.
gx, gy = np.meshgrid(np.arange(0.25, 48, 0.5), np.arange(-5.75, 12, 0.5))
spots = np.column_stack([gx.ravel(), gy.ravel()])
spots = spots[shapely.contains_xy(CHURCH.buffer(-0.5), spots[:, 0], spots[:, 1])]
off = planes.height(spots) - roof(spots)
inner = (np.abs(spots[:, 1]) > 1.0) & (np.abs(spots[:, 1] - 6) > 1.0) & (np.abs(spots[:, 0] - 8) > 1.0)
typical = float(np.sqrt(np.mean(off[inner] ** 2)))
assert typical < 0.15, f"planes off the roof by {typical:.2f} m"
print(f"ok  roof given back to {typical:.2f} m")

# The ridge: half a metre either side of it the roof is 0.5 m lower, not rounded off.
along = np.column_stack([np.arange(12, 46, 2.0), np.full(17, 6.0)])
ridge = planes.height(along)
assert np.all(np.abs(ridge - 26.0) < 0.3), f"ridge at {ridge.min():.2f} to {ridge.max():.2f} m, built at 26 m"
side = planes.height(along + [0, 0.5])
assert np.all(np.abs(ridge - side - 0.5) < 0.2), "the ridge is rounded off"
print("ok  ridge straight and sharp")

# The drop from nave to aisle lies on the wall between them, within half a metre.
for x in (14.0, 26.0, 40.0):
    across = np.column_stack([np.full(41, x), np.linspace(-2, 2, 41)])
    z = planes.height(across)
    jump = across[np.argmax(np.abs(np.diff(z))), 1]
    assert abs(jump) <= 0.5 and np.abs(np.diff(z)).max() > 3, f"drop to the aisle at y = {jump:.2f}, built at 0"
print("ok  drop from nave to aisle on its wall")

# The tower keeps its height.
top = planes.height(np.array([[4.0, 4.0]]))[0]
assert abs(top - 40.0) < 0.5, f"tower at {top:.1f} m, built at 40 m"
print("ok  tower at its height")

# Creases: spots on the ridge and on both sides of the drop.
outline_grid = np.meshgrid(np.arange(0.25, 48, 0.5), np.arange(-5.75, 12, 0.5))
inside = shapely.contains_xy(CHURCH, *outline_grid)
bends = planes.creases((*outline_grid, inside), 0.5)
assert len(bends) and np.sum(np.abs(bends[:, 1] - 6) < 0.3) > 30, "no creases along the ridge"
print(f"ok  {len(bends)} spots on the lines where planes meet")

# Hits down a wall are not a roof: a porch at the east end with no roof points of its own,
# and the laser's hits down the gable wall above it, from 3 to 19 m.
PORCH = shapely.box(48, 3, 53, 9)
wall = np.column_stack([50.5 + rng.normal(0, 0.1, 30), rng.uniform(4, 8, 30), rng.uniform(3, 19, 30)])
with_wall = build(shapely.union_all([CHURCH, PORCH]), np.vstack([points, wall]))
flat = [p for p in with_wall["planes"] if p[1] == 0 and p[2] == 0 and p[0] < 19]
assert not flat, f"hits down a wall made a flat roof at {flat[0][0]:.1f} m"
assert len(with_wall["planes"]) == len(shape["planes"]), "hits down a wall changed the planes"
print("ok  hits down a wall are not a roof")

# One plane alone: a shed that slopes askew to its walls.
SHED = shapely.box(0, 0, 12, 8)
sxy = np.column_stack([rng.uniform(0, 12, 130), rng.uniform(0, 8, 130)])
tilt = lambda q: 10.0 + 0.2 * q[:, 0] + 0.15 * q[:, 1]
one = build(SHED, np.column_stack([sxy, tilt(sxy) + rng.normal(0, 0.05, len(sxy))]))
assert one is not None and len(one["planes"]) == 1, "no single plane found"
spots = np.column_stack([rng.uniform(0, 12, 50), rng.uniform(0, 8, 50)])
off = float(np.abs(Planes(one).height(spots) - tilt(spots)).max())
assert off < 0.15, f"single plane off by {off:.2f} m"
assert len(Planes(one).creases((*np.meshgrid(np.arange(0.25, 12, 0.5), np.arange(0.25, 8, 0.5)), np.ones((16, 24), bool)), 0.5)) == 0
print(f"ok  one plane alone, askew, to {off:.2f} m")
