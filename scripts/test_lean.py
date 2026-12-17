#!/usr/bin/env python3
"""
Check scripts/lean.py on a photo whose lean is known: a made-up town of
houses of different heights on mottled ground, each roof drawn where a
photo taken from one side would show it, with the wall it was seen from.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_lean.py
"""
import tempfile
from pathlib import Path

import numpy as np
import rasterio
import shapely
import shapely.affinity
from rasterio.features import rasterize
from rasterio.transform import from_origin

import lean

LEAN = np.array([0.25, -0.1])          # metres east and north per metre of height
SIDE, PIXEL = 400.0, 0.16
rng = np.random.default_rng(5)

houses, heights = [], []
for gx in range(6):
    for gy in range(6):
        x, y = 30 + gx * 60 + rng.uniform(-8, 8), 30 + gy * 60 + rng.uniform(-8, 8)
        box = shapely.box(x - rng.uniform(6, 12), y - rng.uniform(5, 9), x + rng.uniform(6, 12), y + rng.uniform(5, 9))
        houses.append(shapely.affinity.rotate(box, rng.uniform(0, 90)))
        heights.append(rng.uniform(6, 20))

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    # The surface: ground at 10 m, each house a block.
    surface = np.full((int(SIDE), int(SIDE)), 10.0, np.float32)
    grid = from_origin(0, SIDE, 1, 1)
    for house, height in zip(houses, heights):
        surface[rasterize([house], out_shape=surface.shape, transform=grid).astype(bool)] = 10 + height
    with rasterio.open(folder / "surface.tif", "w", driver="GTiff", width=surface.shape[1], height=surface.shape[0],
                       count=1, dtype="float32", transform=grid) as out:
        out.write(surface, 1)
    # The photo: mottled ground, then per house its wall (the footprint swept along the lean) and its roof.
    count = int(SIDE / PIXEL)
    fine = from_origin(0, SIDE, PIXEL, PIXEL)
    photo = np.repeat(np.repeat(rng.integers(70, 130, (count // 25, count // 25)), 25, axis=0), 25, axis=1).astype(np.uint8)
    for house, height in zip(houses, heights):
        move = LEAN * height
        ring = shapely.get_coordinates(house.exterior)
        wall = [shapely.Polygon([a, b, b + move, a + move]) for a, b in zip(ring[:-1], ring[1:])]
        photo[rasterize(wall, out_shape=photo.shape, transform=fine).astype(bool)] = 200
        roof = shapely.affinity.translate(house, *move)
        photo[rasterize([roof], out_shape=photo.shape, transform=fine).astype(bool)] = rng.integers(20, 60)
    with rasterio.open(folder / "photo.tif", "w", driver="GTiff", width=count, height=count, count=3,
                       dtype="uint8", transform=fine) as out:
        out.write(np.stack([photo] * 3))

    lean.FOOTPRINTS = np.array(houses)
    lean.SURFACE = folder / "surface.tif"
    lean.PHOTOS = [(folder / "photo.tif", (0, 0, SIDE, SIDE))]
    high = [lean.eaves(house) for house in houses]
    off = max(abs(a - b) for a, b in zip(high, heights))
    assert off < 0.5, f"eaves off by {off:.1f} m"
    print(f"ok  eaves' heights from the surface, to {off:.1f} m")

    maps = [lean.fits(n) for n in range(len(houses))]
    inner = [n for n, m in enumerate(maps) if m is not None]
    assert len(inner) >= 12, f"only {len(inner)} houses measured"
    own = np.array([lean.best(maps[n]) for n in inner])
    right = np.abs(own - LEAN).max(axis=1) <= lean.SAME
    assert right.mean() > 0.8, f"only {right.mean():.0%} of houses lean as drawn"
    print(f"ok  {right.mean():.0%} of {len(inner)} houses lean as drawn, each on its own")

    centres = shapely.centroid(lean.FOOTPRINTS[inner])
    places = np.column_stack([shapely.get_x(centres), shapely.get_y(centres)])
    believed, own = lean.sure(places, np.array([maps[n] for n in inner]))
    assert believed.sum() >= 10 and (np.abs(own[believed] - LEAN).max(axis=1) <= lean.SAME).all(), "a wrong lean is believed"
    print(f"ok  {int(believed.sum())} believed, none of them wrong")
