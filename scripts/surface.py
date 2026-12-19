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
truly vertical walls. Left to the laser alone, a house becomes a hill with
the photo smeared down its sides, because the scan does not say where a roof
ends. The building footprints do. Where out/<area>/buildings.geojson exists,
the surface is therefore sharpened along every footprint: roof height right
up to the edge, ground right outside it, and the drop between the two within
half a metre. No building is added, the ground just gets a cliff where the
wall stands.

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
  5. With footprints: inside a footprint, a cell lower than a door takes the
     height of the roof around it, so the roof reaches the footprint's edge.
     Within a metre outside a footprint the surface is the ground model, so
     the roof's edge does not spill over. Outside the houses, things too
     narrow to be a tree (cars, lamp posts, wires) are put back on the
     ground. The result is laid on a grid of half a metre, where each cell
     is roof or not by the footprint itself.

The tiles are 512 pixel squares in Terrarium encoding, lossless WebP, zoom 12
to 16: the same form as Mapterhorn's terrain tiles, so the viewer can use
these where they exist and Mapterhorn's bare ground everywhere else. A tile
is only written if it is whole, since the two sets meet tile by tile.

Input:  data/<area>/laser/*.laz and data/<area>/ground/*.tif
        as fetched by scripts/fetch_sweden.py, and out/<area>/buildings.geojson
        from scripts/heights.py if it exists (--no-footprints to leave it out)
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

import cv2
import laspy
import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds, from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import shape

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

CELL = 1.0           # metres per cell of the surface model
NOISE = (7, 18)      # low and high noise
WATER, BRIDGE = 9, 17  # the classes of water and of bridge decks
BRIDGE_EDGE = 3      # cells round a bridge's deck that go with it: railings, lamp posts, cables
WATER_BLOCK = 64     # cells: the side of the blocks the water's level is found in
WATER_FEWEST = 20    # cells with water in a block for it to have a level
WATER_ABOVE = 0.5    # metres above the water's level that the ground model may lie and still be water
FILL_ROUNDS = 3      # how many cells a gap may be closed from its neighbours
FINE = 0.5           # metres per cell once walls are straightened: the width of a wall's drop
MIN_ROOF = 2.0       # metres above ground: lower than this inside a footprint is not its roof
EDGE = 1.0           # metres outside a footprint where the laser may still have hit its roof
TREE_LOWEST = 2.0    # metres above ground: lower than this is not rounded as a tree
LEAFY = 0.08         # share of the hits round a cell that went on through: more is a tree
LEAF_AROUND = 5      # cells: the side of the square that share is counted in
CROWN_GAP = 5        # cells: gaps in a crown narrower than this are closed
CROWN_EVEN = 1.5     # cells: how far a crown's heights are evened out before its top is looked for
TREES_APART = 2      # cells: two tops nearer than this are one tree
CROWN_FULL = 1.15    # a crown is this much wider than a circle of its cells: a ball narrows above and below
CROWN_NARROWEST = 1.2  # metres: the least radius of a crown
CROWN_WIDEST = 0.5   # a crown's radius is at most this share of the tree's height
CLUTTER = 2          # cells: what is no wider than twice this is clutter, not a tree
CLUTTER_HEIGHT = 0.5 # metres above ground below which nothing is cleared
SIZE = 512
MINZOOM, MAXZOOM = 12, 16
HALF_WORLD = 20037508.342789244

# A tile image has no position of its own, which rasterio remarks on for each one.
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

ATTRIBUTION = (
    "Surface model: ©Lantmäteriet (Laserdata Nedladdning, skog; "
    "Markhöjdmodell Nedladdning), processed, CC BY 4.0"
)


def highest_per_cell(tiles, drop=NOISE, last_only=False):
    """
    The laser's highest point in every cell of the area, NaN where it has none.
    drop names the point classes left out. With last_only, only the last return
    of each pulse counts: a pulse through a tree ends on what is under it.
    """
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
        keep = ~np.isin(np.asarray(las.classification), drop)
        if last_only:
            keep &= np.asarray(las.return_number) == np.asarray(las.number_of_returns)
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


def put_down(tiles, transform, ground):
    """
    The cells where nothing is drawn standing: bridges, and whatever stands
    in water. As heights a bridge becomes a curtain from its deck down to the
    river, and a ship, a crane on a quay's edge or a mast a clump of spikes,
    with the photo smeared down them. The laser points say which cells these
    are: bridge decks have a class of their own, and so has water, which
    gives the water's level. Where the ground model lies at that level, the
    ground is water and what stands there is not a tree.
    """
    high, wide = ground.shape
    west, north = transform.c, transform.f
    bridge = np.zeros(ground.shape, np.float32)
    water = np.full(ground.shape, np.nan, np.float32)
    for laz in tiles:
        las = laspy.read(laz)
        kind = np.asarray(las.classification)
        for wanted in (BRIDGE, WATER):
            chosen = kind == wanted
            col = np.clip(((np.asarray(las.x)[chosen] - west) / CELL).astype(np.int64), 0, wide - 1)
            row = np.clip(((north - np.asarray(las.y)[chosen]) / CELL).astype(np.int64), 0, high - 1)
            if wanted == BRIDGE:
                bridge[row, col] = 1
            else:
                tile = np.full(ground.size, np.nan, np.float32)
                tile[row * wide + col] = np.asarray(las.z)[chosen]
                np.fmin(water.ravel(), tile, out=water.ravel())
    for _ in range(BRIDGE_EDGE):
        bridge = spread(bridge, np.fmax)
    # The water's level block by block, and in the blocks next to those: a ship hides the water under it.
    rows, cols = -(-high // WATER_BLOCK), -(-wide // WATER_BLOCK)
    padded = np.full((rows * WATER_BLOCK, cols * WATER_BLOCK), np.nan, np.float32)
    padded[:high, :wide] = water
    blocks = padded.reshape(rows, WATER_BLOCK, cols, WATER_BLOCK).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    enough = np.isfinite(blocks).sum(axis=2) >= WATER_FEWEST
    with np.errstate(all="ignore"):
        level = np.where(enough, np.nanmedian(blocks, axis=2), np.nan).astype(np.float32)
    level = np.where(np.isnan(level), highest_around(level), level)
    level = level.repeat(WATER_BLOCK, axis=0).repeat(WATER_BLOCK, axis=1)[:high, :wide]
    return (bridge > 0) | (ground <= level + WATER_ABOVE)


def seen_through(tiles, transform, size):
    """
    The share of the laser's hits round each cell that were not the last of
    their pulse: the pulse went on through. Foliage and twigs let it; a roof,
    a wall or the ground does not, but at its very edge.
    """
    high, wide = size
    west, north = transform.c, transform.f
    hits, through = np.zeros(high * wide, np.float32), np.zeros(high * wide, np.float32)
    for laz in tiles:
        las = laspy.read(laz)
        keep = ~np.isin(np.asarray(las.classification), NOISE)
        col = np.clip(((np.asarray(las.x)[keep] - west) / CELL).astype(np.int64), 0, wide - 1)
        row = np.clip(((north - np.asarray(las.y)[keep]) / CELL).astype(np.int64), 0, high - 1)
        on = (np.asarray(las.return_number) < np.asarray(las.number_of_returns))[keep]
        hits += np.bincount(row * wide + col, minlength=high * wide)
        through += np.bincount(row * wide + col, weights=on, minlength=high * wide)
    around = (LEAF_AROUND, LEAF_AROUND)
    hits, through = (cv2.blur(v.reshape(size), around) for v in (hits, through))
    return through / np.maximum(hits, 1e-6)


def trees(rest, ground, through, transform):
    """
    The trees taken out of the surface, one by one: the surface with ground
    where they stood, and for each tree its place, the ground's height there,
    how tall it is and how wide its crown.

    As heights in cells of a metre a tree is a clump of spikes, full height
    in one cell and the ground in the next, where the laser slipped through;
    drawn as a grid of a few metres it is a cone with the photo smeared down
    it. Trees are what stands above the ground and lets the laser through:
    a shed with no footprint, a wall or a rock does not, and stays as it is.
    Each top of the evened-out crowns is a tree, and the cells nearest to it
    are its crown.
    """
    above = np.nan_to_num(rest - ground, nan=0.0).astype(np.float32)
    # Between the twigs the laser reached the ground: a crown is as high there as beside.
    wide, narrow = np.ones((CROWN_GAP, CROWN_GAP), np.uint8), np.ones((3, 3), np.uint8)
    above = np.maximum(above, cv2.erode(cv2.dilate(above, wide), wide))
    tree = ((above > TREE_LOWEST) & (through > LEAFY)).astype(np.uint8)
    tree = cv2.dilate(cv2.erode(tree, narrow), narrow) & tree      # a cell or two alone is no tree
    evened = cv2.GaussianBlur(above * tree, (0, 0), CROWN_EVEN) / np.maximum(
        cv2.GaussianBlur(tree.astype(np.float32), (0, 0), CROWN_EVEN), 1e-6)
    evened *= tree
    # Where a crown is level, its middle is the top: a hair is added the further in a cell lies.
    evened += 1e-3 * cv2.GaussianBlur(cv2.distanceTransform(tree, cv2.DIST_L2, 5), (0, 0), CROWN_EVEN)
    apart = np.ones((2 * TREES_APART + 1, 2 * TREES_APART + 1), np.uint8)
    top = (tree > 0) & (evened >= cv2.dilate(evened, apart)) & (evened > TREE_LOWEST)
    rows, cols = np.nonzero(top)
    if len(rows) == 0:
        return rest, np.zeros((0, 5))
    # Every cell of tree goes to the top nearest to it.
    _, nearest = cv2.distanceTransformWithLabels((~top).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of_label = np.zeros(nearest.max() + 1, np.int64)
    of_label[nearest[rows, cols]] = np.arange(len(rows))
    whose = of_label[nearest[tree > 0]]
    cells = np.bincount(whose, minlength=len(rows))
    tall = above[rows, cols].copy()
    np.maximum.at(tall, whose, above[tree > 0])
    radius = np.clip(CROWN_FULL * np.sqrt(cells * CELL * CELL / np.pi), CROWN_NARROWEST, CROWN_WIDEST * tall)
    x = transform.c + (cols + 0.5) * CELL
    y = transform.f - (rows + 0.5) * CELL
    without = np.where((tree > 0) & np.isfinite(ground), ground, rest).astype(np.float32)
    return without, np.column_stack([x, y, ground[rows, cols], tall, radius])


def highest_around(values):
    """The highest of each cell's eight neighbours, NaN where none has a value."""
    padded = np.pad(values, 1, constant_values=np.nan)
    highest = np.full(values.shape, np.nan, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (dy, dx) != (0, 0):
                np.fmax(highest, padded[1 + dy:padded.shape[0] - 1 + dy, 1 + dx:padded.shape[1] - 1 + dx], out=highest)
    return highest


def spread(values, pick):
    """Each cell and its eight neighbours reduced to one value by pick (np.fmin or np.fmax)."""
    padded = np.pad(values, 1, mode="edge")
    result = values.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if (dy, dx) != (0, 0):
                pick(result, padded[1 + dy:padded.shape[0] - 1 + dy, 1 + dx:padded.shape[1] - 1 + dx], out=result)
    return result


def clear_clutter(surface, ground):
    """
    Put narrow things back on the ground: cars, lamp posts, wires across a
    street, a single stray point. As a height each becomes a spike with the
    photo smeared down it. What is left standing after its edges are worn
    away by CLUTTER cells is wide enough to be a tree or a bridge and is kept
    as measured; the rest becomes ground.
    """
    above = np.nan_to_num(surface - ground, nan=0.0).astype(np.float32)
    worn = above
    for _ in range(CLUTTER):
        worn = spread(worn, np.fmin)
    for _ in range(CLUTTER):
        worn = spread(worn, np.fmax)
    wide = worn > CLUTTER_HEIGHT
    return np.where(wide | (above <= CLUTTER_HEIGHT) | np.isnan(ground), surface, ground)


def close_gaps(surface, where=None, rounds=FILL_ROUNDS):
    """Give each empty cell the highest of its eight neighbours, a few times over."""
    for _ in range(rounds):
        empty = np.isnan(surface) if where is None else np.isnan(surface) & where
        if not empty.any():
            break
        surface[empty] = highest_around(surface)[empty]
    return surface


def ground_under(tifs, crs, transform, size):
    """The ground model on the surface's own grid, NaN where it has nothing."""
    ground = np.full(size, np.nan, np.float32)
    for tif in tifs:
        with rasterio.open(tif) as src, WarpedVRT(
            src, crs=crs, transform=transform, width=size[1], height=size[0],
            resampling=Resampling.bilinear, nodata=np.nan, dtype="float32",
        ) as vrt:
            part = vrt.read(1)
        ground = np.where(np.isnan(ground), part, ground)
    return ground


def read_footprints(buildings, crs):
    """The footprints written by scripts/heights.py, on the surface's grid, with their properties."""
    features = json.loads(buildings.read_text())["features"]
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    footprints = shapely.make_valid(shapely.transform(
        np.array([shape(f["geometry"]) for f in features]),
        lambda lonlat: np.column_stack(to_grid.transform(lonlat[:, 0], lonlat[:, 1])),
    ))
    return footprints, [f["properties"] for f in features]


def roofs_and_rest(surface, transform, ground, footprints, down=None):
    """
    The surface split in two along the footprints: the roofs, reaching a
    little past every footprint's edge and NaN elsewhere, and everything
    else, with ground model where the houses stand and in the cells of down.
    """
    # Roofs: what the laser measured on cells whose middle is inside a
    # footprint. Cells there that saw the ground, through a gap or because the
    # footprint and the scan disagree by a step, are raised to the roof beside
    # them. Two more cells outward make sure a roof height is found all the
    # way to the footprint's edge.
    inside = rasterize(list(footprints), out_shape=surface.shape, transform=transform, dtype="uint8").astype(bool)
    roof = np.where(inside & (surface - ground >= MIN_ROOF), surface, np.nan).astype(np.float32)
    close_gaps(roof, where=inside)
    close_gaps(roof, rounds=2)

    # Everything else: the surface as it is, but ground model close to a
    # house, where the highest point in a cell is often the roof's edge.
    near = rasterize(list(shapely.buffer(footprints, EDGE)), out_shape=surface.shape,
                     transform=transform, all_touched=True, dtype="uint8").astype(bool)
    rest = clear_clutter(np.where(near | np.isnan(surface), ground, surface), ground)
    if down is not None:
        rest = np.where(down & np.isfinite(ground), ground, rest)   # bridges and what stands in water: see put_down
    return roof, rest


def straighten_walls(surface, transform, crs, ground, buildings):
    """
    The surface on a finer grid, with a clean drop along every footprint:
    roof inside it, ground just outside it.
    """
    footprints, _ = read_footprints(buildings, crs)
    roof, rest = roofs_and_rest(surface, transform, ground, footprints)

    times = round(CELL / FINE)
    fine = from_origin(transform.c, transform.f, FINE, FINE)
    size = (surface.shape[0] * times, surface.shape[1] * times)
    finer = lambda values: np.repeat(np.repeat(values, times, axis=0), times, axis=1)
    house = rasterize(list(footprints), out_shape=size, transform=fine, dtype="uint8").astype(bool)
    roof, result = finer(roof), finer(rest)
    house &= np.isfinite(roof)
    result[house] = roof[house]
    return result, fine, float(house.mean())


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
    p.add_argument("--no-footprints", action="store_true",
                   help="the laser alone: do not straighten walls along the building footprints")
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
    buildings = out / "buildings.geojson"
    if args.no_footprints:
        print("walls left as the laser saw them")
    elif not buildings.exists():
        print(f"no {buildings.relative_to(REPO)}: walls left as the laser saw them")
    else:
        ground = ground_under(ground_tifs, crs, transform, surface.shape)
        surface, transform, share = straighten_walls(surface, transform, crs, ground, buildings)
        print(f"walls straightened along {buildings.relative_to(REPO)}: {share:.1%} of the area is roof")
    surface_tif = out / "surface.tif"
    with rasterio.open(
        surface_tif, "w", driver="GTiff", width=surface.shape[1], height=surface.shape[0],
        count=1, dtype="float32", crs=crs, transform=transform, nodata=np.nan,
        compress="deflate", predictor=3, tiled=True,
    ) as dst:
        dst.write(surface, 1)
        dst.build_overviews([2, 4, 8, 16, 32], Resampling.average)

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
