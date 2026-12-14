#!/usr/bin/env python3
"""
Measure one height per building from Lantmäteriet's laser points, and write the
footprints with that height as GeoJSON for the 3D view.

Lantmäteriet's free building data is flat: footprints without heights. The
free laser scan has one to two points per square metre, which is enough for a
reliable height per house but not for the shape of its roof. So each
footprint gets one number:
how high its roof points lie above the ground model.

How a height is measured:

  1. Each footprint is shrunk by half a metre, so that points on the wall, on
     the neighbour's roof or in a tree at the eaves are left out.
  2. Of the laser points inside it, noise (class 7 and 18), ground (2) and
     water (9) are dropped, and only the last return of each pulse is kept: a
     pulse through a tree that leans over the house ends on the roof.
  3. Each point's height above ground is its height minus the ground model
     (Markhöjdmodell, 1 m) at the same spot.
  4. The building's height is the 70th percentile of those, the same
     convention as the Dutch 3DBAG: above the eaves, below chimneys and masts.

A building with too few points (newer than the scan, or very small) gets a
height typical of its kind and "measured": false, so the view can tell.

The laser points have no building class (houses and trees are both class 1),
which is why the footprints decide what is a house.

The output carries no identifiers from the source: the footprint, the height,
the number of points behind it and the building's kind.

Input:  data/<area>/ as fetched by scripts/fetch_sweden.py
Output: out/<area>/buildings.geojson (not in git)

License of the data: CC BY 4.0, ©Lantmäteriet (Byggnad Nedladdning, vektor;
Laserdata Nedladdning, skog; Markhöjdmodell Nedladdning). The output is a
processed product and must say so where it is shown.

Usage, from the repository root (the tools live in a small Docker image):
  docker build -t open-skyline .
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/heights.py --area uppsala
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import laspy
import numpy as np
import pyogrio
import rasterio
import shapely
from pyproj import Transformer
from rasterio import features
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

SHRINK = 0.5        # metres taken off each footprint before points are counted
CELL = 0.25         # metres per cell in the grid that says which house a point is in
DROP = (2, 7, 9, 18)  # ground, low noise, water, high noise
MIN_POINTS = 5      # fewer roof points than this is not a measurement
MIN_HEIGHT = 2.0    # a roof lower than this is not drawn lower
PERCENTILE = 70

# Height in metres for a building without enough points, by Lantmäteriet's
# kind of building (objekttyp). A guess that keeps the house on the map.
TYPICAL = {"Komplementbyggnad": 3.0}
TYPICAL_OTHER = 7.0


def read_buildings(folder, bounds):
    archive = next((folder / "buildings").glob("*.zip"))
    gpkg = next(n for n in zipfile.ZipFile(archive).namelist() if n.endswith(".gpkg"))
    meta, _, geometry, fields = pyogrio.raw.read(
        f"/vsizip/{archive}/{gpkg}", bbox=bounds, columns=["objekttyp", "andamal1"]
    )
    kinds = dict(zip(meta["fields"], fields))
    return shapely.from_wkb(geometry), kinds["objekttyp"], kinds["andamal1"]


def ground_under(tifs, bounds):
    """The ground model over one laser tile, as an array and its top-left corner."""
    west, south, east, north = bounds
    for path in tifs:
        with rasterio.open(path) as src:
            b = src.bounds
            if b.left <= west and b.bottom <= south and b.right >= east and b.top >= north:
                window = from_bounds(west, south, east, north, src.transform).round_offsets().round_lengths()
                data = src.read(1, window=window)
                return np.where(data == src.nodata, np.nan, data), src.window_transform(window)
    sys.exit(f"No ground model file covers {bounds}.")


def points_per_building(laz, tifs, inner):
    """Building index and height above ground for every roof point in one laser tile."""
    with laspy.open(laz) as reader:
        h = reader.header
        west, south = np.floor(h.mins[:2])
        east, north = np.ceil(h.maxs[:2])
        las = reader.read()

    keep = ~np.isin(np.asarray(las.classification), DROP)
    keep &= np.asarray(las.return_number) == np.asarray(las.number_of_returns)
    x, y, z = np.asarray(las.x)[keep], np.asarray(las.y)[keep], np.asarray(las.z)[keep]

    # Which house each point is in: the shrunken footprints drawn into a grid
    # of building numbers, looked up by the point's cell.
    tree = shapely.STRtree(inner)
    here = tree.query(shapely.box(west, south, east, north))
    if len(here) == 0:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    width, height = int((east - west) / CELL), int((north - south) / CELL)
    labels = features.rasterize(
        ((inner[i], int(i) + 1) for i in here),
        out_shape=(height, width),
        transform=from_origin(west, north, CELL, CELL),
        fill=0,
        dtype="int32",
    )
    col = np.clip(((x - west) / CELL).astype(np.int64), 0, width - 1)
    row = np.clip(((north - y) / CELL).astype(np.int64), 0, height - 1)
    building = labels[row, col]
    inside = building > 0
    x, y, z, building = x[inside], y[inside], z[inside], building[inside] - 1

    ground, transform = ground_under(tifs, (west, south, east, north))
    gcol = np.clip(((x - transform.c) / transform.a).astype(np.int64), 0, ground.shape[1] - 1)
    grow = np.clip(((transform.f - y) / -transform.e).astype(np.int64), 0, ground.shape[0] - 1)
    above = z - ground[grow, gcol]
    ok = np.isfinite(above)
    return building[ok].astype(np.int32), above[ok].astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    args = p.parse_args()

    folder = SOURCE / args.area
    tiles = sorted((folder / "laser").glob("*.laz"))
    tifs = sorted((folder / "ground").glob("*.tif"))
    if not tiles or not tifs:
        sys.exit(f"No laser or ground files in {folder}: run scripts/fetch_sweden.py first.")

    # The area is what the laser tiles cover; only buildings there are measured.
    boxes = []
    for laz in tiles:
        with laspy.open(laz) as reader:
            h = reader.header
            boxes.append(shapely.box(*np.floor(h.mins[:2]), *np.ceil(h.maxs[:2])))
    area = shapely.union_all(boxes)

    footprints, kinds, purposes = read_buildings(folder, area.bounds)
    within = shapely.intersects(footprints, area) & ~shapely.is_empty(footprints)
    footprints, kinds, purposes = footprints[within], kinds[within], purposes[within]
    footprints = shapely.make_valid(footprints)
    inner = shapely.buffer(footprints, -SHRINK)
    # A house too narrow to shrink keeps its whole footprint.
    inner = np.where(shapely.is_empty(inner), footprints, inner)
    print(f"{len(footprints)} buildings, {len(tiles)} laser tiles")

    who, above = [], []
    for laz in tiles:
        b, a = points_per_building(laz, tifs, inner)
        who.append(b)
        above.append(a)
        print(f"  {laz.name}: {len(b)} roof points", flush=True)
    who, above = np.concatenate(who), np.concatenate(above)

    order = np.argsort(who, kind="stable")
    who, above = who[order], above[order]
    starts = np.searchsorted(who, np.arange(len(footprints) + 1))

    to_wgs84 = Transformer.from_crs(3006, 4326, always_xy=True)

    def lonlat(coords):
        lon, lat = to_wgs84.transform(coords[:, 0], coords[:, 1])
        return np.round(np.column_stack([lon, lat]), 6)

    shapes = shapely.transform(footprints, lonlat)

    out, measured = [], 0
    for i, shape in enumerate(shapes):
        roof = above[starts[i]:starts[i + 1]]
        roof = roof[roof > MIN_HEIGHT / 2]
        kind = kinds[i]
        if len(roof) >= MIN_POINTS:
            height = max(float(np.percentile(roof, PERCENTILE)), MIN_HEIGHT)
            measured += 1
        else:
            height = TYPICAL.get(kind, TYPICAL_OTHER)
        out.append({
            "type": "Feature",
            "geometry": json.loads(shapely.to_geojson(shape)),
            "properties": {
                "height": round(height, 1),
                "measured": len(roof) >= MIN_POINTS,
                "points": int(len(roof)),
                "kind": kind,
                "purpose": (purposes[i] or "").rstrip(";") or None,
            },
        })

    target = OUT / args.area / "buildings.geojson"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w") as f:
        json.dump({"type": "FeatureCollection", "features": out}, f, ensure_ascii=False, separators=(",", ":"))

    heights = np.array([f["properties"]["height"] for f in out if f["properties"]["measured"]])
    print(f"measured {measured} of {len(out)} buildings")
    print(f"heights: median {np.median(heights):.1f} m, 95 % under {np.percentile(heights, 95):.1f} m, highest {heights.max():.1f} m")
    print(f"wrote {target.relative_to(REPO)} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
