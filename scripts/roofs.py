#!/usr/bin/env python3
"""
Give each building the colour of its own roof, read from the orthophoto.

scripts/heights.py writes the buildings as blocks with a height. Next to an
aerial photo, blocks of one colour look pasted on. The photo already shows
every roof from above, so this script reads each roof's colour out of it and
adds it to the building as "roof": "#rrggbb". The viewer paints the top of
the block in that colour.

How a roof colour is read:

  1. The footprint is shrunk by one metre, to stay clear of the eaves, the
     ground beside the house and the neighbour's roof.
  2. The colour is the median of the photo's pixels inside it, per channel.
     A median ignores what covers a small part of the roof: chimneys,
     skylights, a tree's edge, a solar panel on one side.

A building too small to shrink, a shed or a garage, is read over its whole
footprint instead. If even that holds no pixel it keeps no roof colour, and
the viewer draws it in its plain colour.

The orthophoto is not a true orthophoto. It is corrected for the ground, not
for buildings, so a tall building leans away from the camera and its roof
lies beside its footprint in the picture. Where scripts/lean.py has measured
that (out/<area>/lean.json), the colour is read where the roof is shown.
Without it a high-rise can get the colour of its own wall or of the street.

The photo is read at a quarter of its resolution (0.64 m per pixel), which
is plenty for one colour per roof and sixteen times less to read.

Input:  out/<area>/buildings.geojson from scripts/heights.py
        data/<area>/ortho/*.tif as fetched by scripts/fetch_sweden.py
Output: the same buildings.geojson, with "roof" added (not in git)

License of the data: CC BY 4.0, ©Lantmäteriet (Ortofoto Nedladdning). The
colours are a processed product and must say so where they are shown.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/roofs.py --area uppsala
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import shapely
import shapely.affinity
from pyproj import Transformer
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

SHRINK = 1.0      # metres taken off each footprint before pixels are counted
REDUCE = 4        # read every fourth pixel of the photo, each way
MIN_PIXELS = 6    # fewer pixels than this is not a colour


def pixels_per_building(tif, inner, only=None, touched=False):
    """Building index and red, green, blue for every roof pixel in one photo.

    `only` limits the reading to some buildings. `touched` counts every pixel a
    footprint reaches, not just those whose middle lies inside it.
    """
    with rasterio.open(tif) as src:
        b = src.bounds
        height, width = src.height // REDUCE, src.width // REDUCE
        here = shapely.STRtree(inner).query(shapely.box(*b))
        if only is not None:
            here = here[only[here]]
        if len(here) == 0:
            return np.empty(0, np.int32), np.empty((0, 3), np.uint8)
        # Averaged down, so each cell is the mean of the pixels it replaces.
        rgb = src.read([1, 2, 3], out_shape=(3, height, width), resampling=Resampling.average)
        cell = (b.right - b.left) / width
    labels = features.rasterize(
        ((inner[i], int(i) + 1) for i in here),
        out_shape=(height, width),
        transform=from_origin(b.left, b.top, cell, cell),
        fill=0,
        all_touched=touched,
        dtype="int32",
    )
    on_roof = labels > 0
    return labels[on_roof] - 1, rgb[:, on_roof].T


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    args = p.parse_args()

    target = OUT / args.area / "buildings.geojson"
    photos = sorted((SOURCE / args.area / "ortho").glob("*.tif"))
    if not target.exists():
        sys.exit(f"No {target.relative_to(REPO)}: run scripts/heights.py first.")
    if not photos:
        sys.exit(f"No orthophotos in data/{args.area}/ortho: run scripts/fetch_sweden.py first.")

    buildings = json.loads(target.read_text())
    footprints = shapely.from_geojson([json.dumps(f["geometry"]) for f in buildings["features"]])

    # The buildings are stored in WGS84; the photo is in its own grid, in metres.
    with rasterio.open(photos[0]) as src:
        to_photo = Transformer.from_crs(4326, src.crs, always_xy=True)
    footprints = shapely.transform(
        footprints, lambda c: np.column_stack(to_photo.transform(c[:, 0], c[:, 1]))
    )
    # The photo shows a roof beside its footprint, further the higher the house
    # (scripts/lean.py). Where that is known the colour is read where the roof is shown.
    lean = OUT / args.area / "lean.json"
    if lean.exists():
        moves = np.array(json.loads(lean.read_text()))
        if len(moves) == len(footprints):
            heights = np.array([float(f["properties"].get("height") or 0.0) for f in buildings["features"]])
            moves = moves * heights[:, None]
            moved = np.flatnonzero(moves.any(axis=1))
            footprints[moved] = [shapely.affinity.translate(footprints[i], *moves[i]) for i in moved]
            print(f"{len(moved)} roofs read where the photo shows them, from out/{args.area}/lean.json")
    inner = shapely.buffer(shapely.make_valid(footprints), -SHRINK)
    print(f"{len(footprints)} buildings, {len(photos)} orthophotos")

    def read(shapes, only=None, touched=False):
        """The roof pixels of every building, grouped: pixels and where each building's start."""
        who, colours = [], []
        for tif in photos:
            w, c = pixels_per_building(tif, shapes, only, touched)
            who.append(w)
            colours.append(c)
        who, colours = np.concatenate(who), np.concatenate(colours)
        order = np.argsort(who, kind="stable")
        return colours[order], np.searchsorted(who[order], np.arange(len(shapes) + 1))

    colours, starts = read(inner)
    enough = np.diff(starts) >= MIN_PIXELS
    # The small ones again, over the whole footprint.
    small_colours, small_starts = read(footprints, only=~enough, touched=True)
    print(f"{int(enough.sum())} read inside the shrunken footprint, {int((~enough).sum())} over the whole one")

    coloured, spread = 0, []
    for i, feature in enumerate(buildings["features"]):
        if enough[i]:
            roof = colours[starts[i]:starts[i + 1]]
        else:
            roof = small_colours[small_starts[i]:small_starts[i + 1]]
        feature["properties"].pop("roof", None)
        if len(roof):
            r, g, b = np.median(roof, axis=0).astype(int)
            spread.append(float(roof.std(axis=0).mean()))
            feature["properties"]["roof"] = f"#{r:02x}{g:02x}{b:02x}"
            coloured += 1

    with open(target, "w") as f:
        json.dump(buildings, f, ensure_ascii=False, separators=(",", ":"))
    print(f"coloured {coloured} of {len(footprints)} roofs; a roof's pixels are typically {np.median(spread):.1f} of 255 apart")
    print(f"wrote {target.relative_to(REPO)} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
