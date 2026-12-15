#!/usr/bin/env python3
"""
Build a surface model from the laser points: the height of whatever the laser
hit first, roofs, treetops and bridges included, as terrain tiles.

scripts/heights.py reduces each house to one block. This is the other way to
use the same laser scan, and it needs no building footprints: every square
metre gets the height of the highest thing on it. Shown as terrain with the
aerial photo draped over it, houses, trees and bridges all rise out of the
ground at once, with their real shapes as far as the scan resolves them.

What it cannot do: a height map holds one height per spot, so it has no
vertical walls. A house becomes a steep hill with the photo smeared down its
sides.

How the surface is made:

  1. Noise points (class 7 and 18) are dropped. Everything else counts:
     ground, water, bridges and the unclassified points that are houses and
     trees.
  2. The area is divided into cells of one metre, and each cell gets its
     highest point. One metre matches the scan's one to two points per square
     metre.
  3. A cell without points takes the highest of its neighbours, three times
     over, which closes the gaps between scan lines without pulling roof
     edges down to the ground.
  4. What is still empty, and everything outside the scanned area, is the
     ground model (Markhöjdmodell).

The tiles are 512 pixel squares in Terrarium encoding, lossless WebP, zoom 12
to 16: the same form as Mapterhorn's terrain tiles, so the viewer can use
these where they exist and Mapterhorn's bare ground everywhere else. A tile
is only written if it is whole, since the two sets meet tile by tile.

Input:  data/<area>/laser/*.laz and data/<area>/ground/*.tif
        as fetched by scripts/fetch_sweden.py
Output: out/<area>/surface.tif, out/<area>/surface/{z}/{x}/{y}.webp and
        out/<area>/surface/tiles.json (not in git)

License of the data: CC BY 4.0, ©Lantmäteriet (Laserdata Nedladdning, skog;
Markhöjdmodell Nedladdning). The tiles are a processed product and must say
so where they are shown.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/surface.py --area uppsala
"""
import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import laspy
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_bounds, from_origin
from rasterio.vrt import WarpedVRT

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

CELL = 1.0           # metres per cell of the surface model
NOISE = (7, 18)      # low and high noise
FILL_ROUNDS = 3      # how many cells a gap may be closed from its neighbours
SIZE = 512
MINZOOM, MAXZOOM = 12, 16
HALF_WORLD = 20037508.342789244

# A tile image has no position of its own, which rasterio remarks on for each one.
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

ATTRIBUTION = (
    "Surface model: ©Lantmäteriet (Laserdata Nedladdning, skog; "
    "Markhöjdmodell Nedladdning), processed, CC BY 4.0"
)


def highest_per_cell(tiles):
    """The laser's highest point in every cell of the area, NaN where it has none."""
    headers = []
    for laz in tiles:
        with laspy.open(laz) as reader:
            headers.append((np.floor(reader.header.mins[:2]), np.ceil(reader.header.maxs[:2])))
    west = min(h[0][0] for h in headers)
    south = min(h[0][1] for h in headers)
    east = max(h[1][0] for h in headers)
    north = max(h[1][1] for h in headers)
    width, height = int((east - west) / CELL), int((north - south) / CELL)
    surface = np.full((height, width), np.nan, np.float32)

    for laz in tiles:
        las = laspy.read(laz)
        keep = ~np.isin(np.asarray(las.classification), NOISE)
        x, y, z = np.asarray(las.x)[keep], np.asarray(las.y)[keep], np.asarray(las.z)[keep]
        col = np.clip(((x - west) / CELL).astype(np.int64), 0, width - 1)
        row = np.clip(((north - y) / CELL).astype(np.int64), 0, height - 1)
        # Written lowest first, so the last one to land in a cell is its highest.
        order = np.argsort(z)
        cells = row[order] * width + col[order]
        flat = surface.ravel()
        tile = np.full(flat.shape, np.nan, np.float32)
        tile[cells] = z[order]
        flat[:] = np.fmax(flat, tile)
        print(f"  {laz.name}: {len(z)} points", flush=True)
    return surface, from_origin(west, north, CELL, CELL)


def close_gaps(surface):
    """Give each empty cell the highest of its eight neighbours, a few times over."""
    for _ in range(FILL_ROUNDS):
        empty = np.isnan(surface)
        if not empty.any():
            break
        padded = np.pad(surface, 1, constant_values=np.nan)
        around = np.stack([
            padded[1 + dy:padded.shape[0] - 1 + dy, 1 + dx:padded.shape[1] - 1 + dx]
            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # cells with no neighbour at all
            highest = np.nanmax(around, axis=0)
        surface[empty] = highest[empty]
    return surface


def tile_bounds(z, x, y):
    side = 2 * HALF_WORLD / 2**z
    return (-HALF_WORLD + x * side, HALF_WORLD - (y + 1) * side,
            -HALF_WORLD + (x + 1) * side, HALF_WORLD - y * side)


def tiles_over(z, west, south, east, north):
    side = 2 * HALF_WORLD / 2**z
    x0, x1 = int((west + HALF_WORLD) // side), int((east + HALF_WORLD) // side)
    y0, y1 = int((HALF_WORLD - north) // side), int((HALF_WORLD - south) // side)
    return [(z, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]


def warped(path, grid, resampling):
    """One source as heights on a tile's grid, NaN where the source has nothing."""
    with rasterio.open(path) as src, WarpedVRT(
        src, crs="EPSG:3857", transform=grid, width=SIZE, height=SIZE,
        resampling=resampling, nodata=np.nan, dtype="float32",
    ) as vrt:
        return vrt.read(1)


def make_tile(job):
    """One terrain tile: the surface model, with the ground model where it ends."""
    (z, x, y), surface_tif, ground_tifs, folder = job
    grid = from_bounds(*tile_bounds(z, x, y), SIZE, SIZE)
    # Far out, a pixel covers many cells and takes their mean. Close in, the
    # cells are larger than the pixels and are smoothed between.
    resampling = Resampling.bilinear if z >= MAXZOOM else Resampling.average
    heights = warped(surface_tif, grid, resampling)
    for tif in ground_tifs:
        if not np.isnan(heights).any():
            break
        ground = warped(tif, grid, resampling)
        heights = np.where(np.isnan(heights), ground, heights)
    if np.isnan(heights).any():
        return 0  # not whole: left to Mapterhorn

    # Terrarium: height = red * 256 + green + blue / 256 - 32768.
    v = heights.astype(np.float64) + 32768
    rgb = np.stack([v // 256, v % 256, (v * 256) % 256]).astype(np.uint8)
    target = folder / str(z) / str(x) / f"{y}.webp"
    target.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(target, "w", driver="WEBP", width=SIZE, height=SIZE, count=3,
                       dtype="uint8", LOSSLESS="YES") as out:
        out.write(rgb)
    return target.stat().st_size


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    args = p.parse_args()

    folder = SOURCE / args.area
    tiles = sorted((folder / "laser").glob("*.laz"))
    ground_tifs = [str(t) for t in sorted((folder / "ground").glob("*.tif"))]
    if not tiles or not ground_tifs:
        sys.exit(f"No laser or ground files in {folder}: run scripts/fetch_sweden.py first.")

    print(f"{len(tiles)} laser tiles")
    surface, transform = highest_per_cell(tiles)
    empty = float(np.isnan(surface).mean())
    surface = close_gaps(surface)
    print(f"cells without points: {empty:.1%}, after closing gaps: {float(np.isnan(surface).mean()):.1%}")

    with laspy.open(tiles[0]) as reader:
        crs = reader.header.parse_crs().to_2d()  # the grid on the ground, without the height system
    out = OUT / args.area
    out.mkdir(parents=True, exist_ok=True)
    surface_tif = out / "surface.tif"
    with rasterio.open(
        surface_tif, "w", driver="GTiff", width=surface.shape[1], height=surface.shape[0],
        count=1, dtype="float32", crs=crs, transform=transform, nodata=np.nan,
        compress="deflate", predictor=3, tiled=True,
    ) as dst:
        dst.write(surface, 1)
        dst.build_overviews([2, 4, 8, 16], Resampling.average)

    to_mercator = Transformer.from_crs(crs, 3857, always_xy=True)
    west, north = transform * (0, 0)
    east, south = transform * (surface.shape[1], surface.shape[0])
    xs, ys = to_mercator.transform([west, west, east, east], [south, north, south, north])
    box = (min(xs), min(ys), max(xs), max(ys))

    tile_folder = out / "surface"
    jobs = [
        (tile, str(surface_tif), ground_tifs, tile_folder)
        for z in range(MINZOOM, MAXZOOM + 1)
        for tile in tiles_over(z, *box)
    ]
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        sizes = list(pool.map(make_tile, jobs, chunksize=4))

    to_wgs84 = Transformer.from_crs(3857, 4326, always_xy=True)
    lon0, lat0 = to_wgs84.transform(box[0], box[1])
    lon1, lat1 = to_wgs84.transform(box[2], box[3])
    (tile_folder / "tiles.json").write_text(json.dumps({
        "tiles": "{z}/{x}/{y}.webp",
        "encoding": "terrarium",
        "tileSize": SIZE,
        "minzoom": MINZOOM,
        "maxzoom": MAXZOOM,
        "bounds": [round(v, 6) for v in (lon0, lat0, lon1, lat1)],
        "attribution": ATTRIBUTION,
    }, indent=2, ensure_ascii=False) + "\n")

    written = sum(1 for s in sizes if s)
    print(f"wrote {written} of {len(jobs)} tiles, {sum(sizes) / 1e6:.0f} MB, to {tile_folder.relative_to(REPO)}")


if __name__ == "__main__":
    main()
