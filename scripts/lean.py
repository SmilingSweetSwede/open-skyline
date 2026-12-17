#!/usr/bin/env python3
"""
Measure how the aerial photo leans, so that a roof gets its own picture.

The orthophoto is laid right on the ground, not on the roofs: each of the
photos it is pieced together from saw a house from a little to one side, so
its roof lies beside its footprint in the picture, further the taller the
house: so many metres per metre of height, the same for all houses near each
other, and changing from one photo to the next.

  1. For each house of some height, the outline of its footprint is moved
     about over the photo. Where it lies along the roof's edge, the photo
     changes most across it. How well each move fits is kept, per metre of
     the eaves' height.
  2. One house says little: a shadow or the next house's edge fits as well.
     A house's best lean is believed only where the houses near it, their
     fits added together, say the same.
  3. Each building gets the typical lean of the believed houses round it,
     or none where they are too few or do not lean alike: a roof left where
     it was is better than one moved wrong.

Input:  out/<area>/buildings.geojson, out/<area>/surface.tif,
        data/<area>/ortho/*.tif.
Output: out/<area>/lean.json: per building [east, north], the metres its
        roof lies off in the photo per metre it stands above the ground.
        scripts/mesh.py reads it.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/lean.py --area uppsala

License of the data: CC BY 4.0, ©Lantmäteriet.
"""
import argparse
import json
import multiprocessing
import os
import sys
from pathlib import Path

import cv2
import laspy
import numpy as np
import rasterio
import shapely
from rasterio.windows import from_bounds

from surface import read_footprints

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

SMALLEST = 100.0    # square metres: smaller footprints are not measured
LOWEST = 5.0        # metres from ground to eaves: lower houses lean too little to tell
MOST = 0.45         # metres per metre: the most a photo is taken to lean (24° from straight down)
STEPS = 37          # leans tried each way, from -MOST to MOST
ALONG = 0.3         # metres between the spots on an outline
BLUR = float(os.environ.get('BLUR', 2.5))  # pixels the photo is smoothed by: eaves reach a little past the footprint
NEAR = 100.0        # metres: the houses within this of a house are asked whether they lean as it does
FEWEST = 4          # houses that must be there to ask
SAME = 0.05         # metres per metre: leans this close are the same
AROUND = 150.0      # metres: a building leans as the believed houses within this of it,
ANCHORS = 3         # if there are this many,
AGREEING = 0.6      # and this share of them lean alike

FOOTPRINTS = SURFACE = PHOTOS = None


def eaves(polygon):
    """How high the roof's edge stands over the ground beside the house, from the surface model; None if unknown."""
    west, south, east, north = polygon.bounds
    with rasterio.open(SURFACE) as src:
        window = from_bounds(west - 4, south - 4, east + 4, north + 4, src.transform).round_offsets().round_lengths()
        z = src.read(1, window=window, boundless=True, fill_value=np.nan)
        grid = src.window_transform(window)
    x, y = np.meshgrid(grid.c + (np.arange(z.shape[1]) + 0.5) * grid.a, grid.f + (np.arange(z.shape[0]) + 0.5) * grid.e)
    off = shapely.distance(polygon.exterior, shapely.points(x.ravel(), y.ravel())).reshape(z.shape)
    inside = shapely.contains_xy(polygon, x.ravel(), y.ravel()).reshape(z.shape)
    roof, ground = z[inside & (off > 0.7) & (off < 2.5)], z[~inside & (off > 1) & (off < 4)]
    roof, ground = roof[np.isfinite(roof)], ground[np.isfinite(ground)]
    if len(roof) < 10 or len(ground) < 10:
        return None
    return float(np.median(roof) - np.percentile(ground, 15))


def fits(index):
    """
    One house: how well its outline lies on the photo's edges at each lean
    tried (rows from south to north, columns from west to east), as how far each
    stands out from the rest. None if the house cannot be measured.
    """
    polygon = FOOTPRINTS[index]
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda g: g.area)
    if polygon.geom_type != "Polygon" or polygon.area < SMALLEST:
        return None
    height = eaves(polygon)
    if height is None or height < LOWEST:
        return None
    reach = MOST * height + 2
    west, south, east, north = polygon.bounds
    for path, (w, s, e, n) in PHOTOS:
        if w <= west - reach and e >= east + reach and s <= south - reach and n >= north + reach:
            break
    else:
        return None
    with rasterio.open(path) as src:
        window = from_bounds(west - reach, south - reach, east + reach, north + reach, src.transform).round_offsets().round_lengths()
        picture = src.read([1, 2, 3], window=window).astype(np.float32).mean(axis=0)
        grid = src.window_transform(window)
    if not picture.any():
        return None
    # The change across the outline, not along it: a roof's edge runs with the outline,
    # shadows and rows of tiles run any way.
    picture = cv2.GaussianBlur(picture, (0, 0), BLUR)
    east, south_ = cv2.Sobel(picture, cv2.CV_32F, 1, 0), cv2.Sobel(picture, cv2.CV_32F, 0, 1)
    line = shapely.get_coordinates(shapely.segmentize(polygon.exterior, ALONG))
    spots, ahead = (line[:-1] + line[1:]) / 2, line[1:] - line[:-1]
    ahead /= np.maximum(np.hypot(*ahead.T), 1e-9)[:, None]
    leans = np.linspace(-MOST, MOST, STEPS) * height
    cols = ((spots[:, 0][None, :] + leans[:, None] - grid.c) / grid.a).astype(int).clip(0, picture.shape[1] - 1)
    rows = ((spots[:, 1][None, :] + leans[:, None] - grid.f) / grid.e).astype(int).clip(0, picture.shape[0] - 1)
    rows, cols = rows[:, None, :], cols[None, :, :]                   # fit[n, e]: lean n to the north, e to the east
    # across the outline: (ahead_y, -ahead_x) in the grid, and the picture's rows run south
    fit = np.abs(east[rows, cols] * ahead[:, 1] + south_[rows, cols] * ahead[:, 0]).mean(axis=2)
    return ((fit - fit.mean()) / (fit.std() + 1e-6)).astype(np.float32)


def best(fit):
    """The lean a fit is best at: east, north."""
    row, col = np.unravel_index(fit.argmax(), fit.shape)
    leans = np.linspace(-MOST, MOST, STEPS)
    return np.array([leans[col], leans[row]])


def sure(places, maps):
    """
    Which houses' own leans can be believed, and those leans. A house's own
    best lean is believed where the other houses near it, their fits added
    together, say the same: two readings that agree by chance are rare.
    """
    own = np.array([best(m) for m in maps])
    believed = np.zeros(len(maps), bool)
    for i, place in enumerate(places):
        near = np.hypot(*(places - place).T) < NEAR
        near[i] = False
        if near.sum() >= FEWEST:
            believed[i] = np.abs(best(maps[near].mean(axis=0)) - own[i]).max() <= SAME
    return believed, own


def main():
    global FOOTPRINTS, SURFACE, PHOTOS
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    args = p.parse_args()
    folder = SOURCE / args.area
    SURFACE = OUT / args.area / "surface.tif"
    buildings = OUT / args.area / "buildings.geojson"
    tiles = sorted((folder / "laser").glob("*.laz"))
    if not SURFACE.exists() or not buildings.exists() or not tiles:
        sys.exit("Run scripts/fetch_sweden.py, heights.py and surface.py first.")
    with laspy.open(tiles[0]) as reader:
        crs = reader.header.parse_crs().to_2d()
    FOOTPRINTS, properties = read_footprints(buildings, crs)
    PHOTOS = []
    for tif in sorted((folder / "ortho").glob("*.tif")):
        with rasterio.open(tif) as src:
            PHOTOS.append((tif, tuple(src.bounds)))

    tried = [i for i, q in enumerate(properties) if q.get("measured") and q["height"] >= LOWEST]
    fork = multiprocessing.get_context("fork")
    with fork.Pool(min(8, os.cpu_count() or 1)) as pool:
        found = pool.map(fits, tried, chunksize=64)
    measured = np.array([i for i, m in zip(tried, found) if m is not None])
    maps = np.array([m for m in found if m is not None])
    print(f"{len(measured)} of {len(FOOTPRINTS)} buildings tall and large enough to measure")

    centres = shapely.centroid(FOOTPRINTS)
    places = np.column_stack([shapely.get_x(centres), shapely.get_y(centres)])
    believed, own = sure(places[measured], maps)
    anchors, own = places[measured][believed], own[believed]
    print(f"{len(anchors)} of them lean as the houses round them say: believed")
    lean = np.zeros((len(FOOTPRINTS), 2))
    known = 0
    for i, place in enumerate(places):
        if not len(anchors) or not np.isfinite(place).all():
            continue
        near = own[np.hypot(*(anchors - place).T) < AROUND]
        if len(near) < ANCHORS:
            continue
        typical = np.median(near, axis=0)
        if np.mean(np.abs(near - typical).max(axis=1) <= 1.5 * SAME) >= AGREEING:
            lean[i] = typical
            known += 1
    size = np.hypot(*lean.T)
    print(f"{known} buildings get a lean; typically {np.median(size[size > 0]) if known else 0:.2f} m per metre of height, "
          f"at most {size.max():.2f}; {int((size >= 0.1).sum())} lean 0.1 or more")
    target = OUT / args.area / "lean.json"
    target.write_text(json.dumps([[round(float(a), 3), round(float(b), 3)] for a, b in lean]))
    print(f"to out/{args.area}/lean.json")


if __name__ == "__main__":
    main()
