#!/usr/bin/env python3
"""
Cut Lantmäteriet's orthophotos into map tiles, so the viewer can drape the
aerial photo over the ground.

The orthophotos come as large GeoTIFF files in the Swedish grid (SWEREF 99 TM),
2.5 km a side at 0.16 m per pixel, with a fourth, infrared band. A web map
wants small square images in web mercator, one set per zoom level. This script
makes them: red, green and blue only, 256 pixels a side, as WebP.

Every tile is warped straight from the source files, at every zoom level. The
files carry their own reduced copies (overviews), so a far-out tile is as
quick to make as a close one, and the tiles can be made in parallel.

Zoom 18 is 0.30 m per pixel at Swedish latitudes and about 5 MB per square
kilometre. --maxzoom 19 gives the photo's full 0.16 m at four times the size.

Input:  data/<area>/ortho/*.tif as fetched by scripts/fetch_sweden.py
Output: out/<area>/ortho/{z}/{x}/{y}.webp and out/<area>/ortho/tiles.json
        (not in git)

License of the data: CC BY 4.0, ©Lantmäteriet (Ortofoto Nedladdning). The
tiles are a processed product and must say so where they are shown.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/ortho.py --area uppsala
"""
import argparse
import json
import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

SIZE = 256
MINZOOM = 12
QUALITY = 80
HALF_WORLD = 20037508.342789244  # metres from the middle of web mercator to its edge

# A tile image has no position of its own, which rasterio remarks on for each one.
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

ATTRIBUTION = "Ortofoto: ©Lantmäteriet (Ortofoto Nedladdning), processed, CC BY 4.0"


def tile_bounds(z, x, y):
    """A tile's edges in web mercator metres: west, south, east, north."""
    side = 2 * HALF_WORLD / 2**z
    return (
        -HALF_WORLD + x * side,
        HALF_WORLD - (y + 1) * side,
        -HALF_WORLD + (x + 1) * side,
        HALF_WORLD - y * side,
    )


def tiles_over(z, west, south, east, north):
    """The tiles at one zoom that touch a box given in web mercator metres."""
    side = 2 * HALF_WORLD / 2**z
    x0, x1 = int((west + HALF_WORLD) // side), int((east + HALF_WORLD) // side)
    y0, y1 = int((HALF_WORLD - north) // side), int((HALF_WORLD - south) // side)
    return [(z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]


def make_tile(job):
    """Warp one tile from the source files that reach it. Returns its size in bytes."""
    (z, x, y), sources, folder = job
    west, south, east, north = tile_bounds(z, x, y)
    grid = from_bounds(west, south, east, north, SIZE, SIZE)
    image = np.zeros((3, SIZE, SIZE), np.uint8)
    filled = np.zeros((SIZE, SIZE), bool)
    for path in sources:
        with rasterio.open(path) as src, WarpedVRT(
            src, crs="EPSG:3857", transform=grid, width=SIZE, height=SIZE,
            add_alpha=True, resampling=Resampling.bilinear,
        ) as vrt:
            data = vrt.read()
        # Where two files meet, the first one to cover a pixel keeps it.
        take = (data[-1] > 0) & ~filled
        image[:, take] = data[:3][:, take]
        filled |= take
    if not filled.any():
        return 0
    target = folder / str(z) / str(x) / f"{y}.webp"
    target.parent.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "WEBP", "width": SIZE, "height": SIZE, "dtype": "uint8", "QUALITY": QUALITY}
    if filled.all():
        with rasterio.open(target, "w", count=3, **profile) as out:
            out.write(image)
    else:
        # At the edge of the area the rest of the tile is see-through.
        with rasterio.open(target, "w", count=4, **profile) as out:
            out.write(np.concatenate([image, (filled * 255).astype(np.uint8)[None]]))
    return target.stat().st_size


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--maxzoom", type=int, default=18)
    args = p.parse_args()

    files = sorted((SOURCE / args.area / "ortho").glob("*.tif"))
    attribution = ATTRIBUTION
    other = SOURCE / args.area / "ortho" / "source.json"
    if other.exists():
        # The photo is somebody else's (scripts/fetch_wms.py): they are named for it.
        source = json.loads(other.read_text())
        attribution = f"Ortofoto: {source['by']}, processed, {source['licence']}"
    if not files:
        sys.exit(f"No orthophotos in data/{args.area}/ortho: run scripts/fetch_sweden.py first.")

    # Each file's box in web mercator, to know which tiles it reaches.
    boxes = {}
    for path in files:
        with rasterio.open(path) as src:
            to_mercator = Transformer.from_crs(src.crs, 3857, always_xy=True)
            b = src.bounds
            xs, ys = to_mercator.transform(
                [b.left, b.left, b.right, b.right], [b.bottom, b.top, b.bottom, b.top]
            )
            boxes[path] = (min(xs), min(ys), max(xs), max(ys))
    west = min(b[0] for b in boxes.values())
    south = min(b[1] for b in boxes.values())
    east = max(b[2] for b in boxes.values())
    north = max(b[3] for b in boxes.values())

    folder = OUT / args.area / "ortho"
    jobs = []
    for z in range(MINZOOM, args.maxzoom + 1):
        for tile in tiles_over(z, west, south, east, north):
            w, s, e, n = tile_bounds(*tile)
            reach = [str(f) for f, b in boxes.items() if b[0] < e and b[2] > w and b[1] < n and b[3] > s]
            if reach:
                jobs.append((tile, reach, folder))
    print(f"{len(files)} orthophotos, {len(jobs)} tiles at zoom {MINZOOM} to {args.maxzoom}", flush=True)

    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        sizes = list(pool.map(make_tile, jobs, chunksize=16))

    to_wgs84 = Transformer.from_crs(3857, 4326, always_xy=True)
    lon0, lat0 = to_wgs84.transform(west, south)
    lon1, lat1 = to_wgs84.transform(east, north)
    (folder / "tiles.json").write_text(json.dumps({
        "tiles": "{z}/{x}/{y}.webp",
        "tileSize": SIZE,
        "minzoom": MINZOOM,
        "maxzoom": args.maxzoom,
        "bounds": [round(v, 6) for v in (lon0, lat0, lon1, lat1)],
        "attribution": attribution,
    }, indent=2, ensure_ascii=False) + "\n")

    written = sum(1 for s in sizes if s)
    print(f"wrote {written} tiles, {sum(sizes) / 1e6:.0f} MB, to {folder.relative_to(REPO)}")


if __name__ == "__main__":
    main()
