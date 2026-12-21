#!/usr/bin/env python3
"""
Give each building a roof made of flat planes: fit simple roof shapes to the
laser scan.

The scan is sparse and noisy: one or two points per square metre, gaps, and
trees in the way. Taken point by point it gives a lumpy roof with a ragged
edge. But roofs are built from straight timber. Almost every one is a few
flat planes that meet in straight lines, and a handful of numbers describes
it. So instead of trusting the points, a shape is chosen from a short list
and its numbers are fitted to them.

The shapes, tried in this order, the commonest first:

  gable    two planes rising from the eaves along the long walls to a ridge
  shed     one sloping plane
  flat     one height
  hip      planes rising from every wall
  mansard  as a gable, but steep at the bottom and gentler above a break
  levels   flat parts at different heights, for what is none of the above

Where none of them fits well (a church, wings at different heights), the
roof is cut into the planes the laser shows instead: see scripts/roofplanes.py.
Spires, too thin for any of this, are found on their own and the roof under
them fitted to what is left: see scripts/roofspires.py. Last, what stands on
the finished roof is looked for, buttresses, chimneys and housings: see
scripts/roofdetails.py.

All but the shed are described the same way: the roof's height at a spot is
the eaves' height plus a slope times the spot's distance in from the wall.
For a hip that is the distance to the nearest wall of any kind, for a gable
and a mansard the distance to the nearest eaves wall, the short end walls not
counted. This holds for a footprint of any outline, so an L or a T needs no
cutting into rectangles: its wings get their ridges and the valley between
them falls out by itself.

How one building is fitted:

  1. The roof's height is read in every cell of one metre inside the
     footprint, half a metre in from the walls: the highest last-return
     laser point that is not ground, water or noise.
  2. Each shape is fitted by least squares, twice over: after the first fit
     the cells far off it (a tree, a chimney, a dormer) are left out.
  3. The shape with the smallest error wins, after a charge of PENALTY for
     every number it needs. A mansard has to be clearly better than a gable
     to be chosen: noise alone must not buy a more complicated roof.
  4. A slope within SNAP degrees of a common one (14, 22, 27, 38, 45) is set
     to it. A slope under FLAT_BELOW degrees is a flat roof.

Assumed where the data cannot say: both sides of a roof slope the same, the
ridge is level and midway, and the eaves are at one height all round. A
building with too few cells gets a gable at a standard slope around its one
measured height, and is marked as a guess.

Not done yet: overhanging eaves, arched roofs, and the aerial photo as a
second opinion on where ridges and valleys run.

Input:  out/<area>/buildings.geojson from scripts/heights.py,
        data/<area>/laser/*.laz and data/<area>/ground/*.tif
Output: out/<area>/roofs.json (not in git): for each building, in the order
        of buildings.geojson, one entry per part of its footprint:
          type         gable, shed, flat, hip, mansard, levels or planes
          spires       where there are any: the spires standing on it, see scripts/roofspires.py
          walls        where there are any: the walls and blocks standing on it, see scripts/roofdetails.py
          the shape's own numbers, heights in metres above sea level
          slope        degrees, where the shape has one
          rmse         metres between the shape and the cells it was fitted to
          confidence   0 to 1: the share of cells that fit, less for a large rmse
          assumed      what was taken for granted
        scripts/mesh.py builds the roofs from this file.

License of the data: CC BY 4.0, ©Lantmäteriet (Byggnad Nedladdning, vektor;
Laserdata Nedladdning, skog; Markhöjdmodell Nedladdning).

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/roofshapes.py --area uppsala
"""
import argparse
import collections
import json
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry.polygon import orient

from settings import PARAMS, load, take_on

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

DROP = (2, 7, 9, 18)        # ground, low noise, water, high noise
INSET = 0.5                 # metres in from the walls that cells are read
MIN_ROOF = 2.0              # metres above ground: lower is not the roof
FEWEST = 8                  # cells a building needs to be fitted at all
SLOPES = (14, 22, 27, 38, 45)
SNAP = 2.0                  # degrees
FLAT_BELOW = 3.0            # degrees
STEEPEST = 70.0             # degrees
STANDARD = 27.0             # degrees: the slope of a roof that could not be measured
PENALTY = 0.05              # metres of error each number of a shape costs
NUMBERS = {"flat": 1, "gable": 2, "hip": 2, "shed": 3, "mansard": 4}
END_WALL = 2.4              # a wall no longer than this many half-widths of the house is an end wall
BREAKS = (1.0, 1.5, 2.0, 2.5, 3.0)  # metres in from the eaves where a mansard may break
STEP_GAP = 1.5              # metres between two heights that are separate levels
CREASE = 0.5                # metres between the spots where ridges and valleys are looked for
ON_ROOF = 0.5               # metres: a cell this close to a roof is explained by it
TALLEST = 5.0               # metres above the roof's typical height where spires are looked for
UNDER_SPIRE = 0.5           # a part with this share of its cells under spires is flat at their foot
PLANES_FROM = 40            # cells a part of a building needs before planes are tried for it
FITS_SHARE = 0.85           # planes are tried where a simple shape explains less than this share of cells,
FITS_RMSE = 0.3             # or where the cells it explains lie further off it than this, in metres
BETTER_SHARE = 0.1          # planes are kept if they explain this much larger a share of cells,
BETTER_RMSE = 0.7           # or as many, with at most this share of the error
DETAILS_FROM = 40           # cells a part of a building needs before walls and blocks are looked for on it
DETAILS_INSET = 1.0         # metres in from the walls that they are looked for: at the edge, a neighbour's wall shows

# Filled in by main() and read by the worker processes, which are forks of it.
ROOF = GROUND = TRANSFORM = None
FOOTPRINTS = HEIGHTS = None
ROOFS = POINTS = STARTS = AROUND = None


class Outline:
    """A footprint, with what the shapes need to know about it."""

    def __init__(self, polygon):
        self.polygon = polygon
        self.boundary = polygon.boundary
        west, south, east, north = polygon.bounds
        gx, gy = np.meshgrid(np.arange(west + CREASE / 2, east, CREASE), np.arange(south + CREASE / 2, north, CREASE))
        inside = shapely.contains_xy(polygon, gx, gy)
        self.fine = np.column_stack([gx[inside], gy[inside]])
        self.fine_grid = (gx, gy, inside)
        self.half = float(self.to_walls(self.fine).max()) if len(self.fine) else 0.0

        # Eaves walls: the long ones, and every wall round a courtyard.
        plain = orient(polygon.simplify(0.3), 1.0)
        if plain.is_empty or plain.geom_type != "Polygon":
            plain = orient(polygon, 1.0)
        ring = shapely.get_coordinates(plain.exterior)
        a, b = ring[:-1], ring[1:]
        length = np.hypot(*(b - a).T)
        eaves = length > END_WALL * self.half
        if not eaves.any():
            # No wall stands out as long: those along the house's long side.
            box = shapely.get_coordinates(plain.minimum_rotated_rectangle)
            sides = box[1:3] - box[0:2]
            long_side = sides[np.argmax(np.hypot(*sides.T))]
            along = np.abs((b - a) @ long_side) / (np.maximum(length, 1e-9) * np.hypot(*long_side))
            eaves = (along > 0.87) & (length > 0.5)
        lines = [[a[n], b[n]] for n in np.flatnonzero(eaves)]
        for inner in plain.interiors:
            xy = shapely.get_coordinates(inner)
            lines += [[xy[n], xy[n + 1]] for n in range(len(xy) - 1)]
        self.eaves = shapely.multilinestrings(lines) if lines else self.boundary

    def to_walls(self, xy):
        return shapely.distance(self.boundary, shapely.points(xy))

    def to_eaves(self, xy):
        return shapely.distance(self.eaves, shapely.points(xy))


PLANES = {}  # planes shapes read once: by the id of their dictionary, the dictionary and what was read


def planes_of(shape):
    from roofplanes import Planes
    known = PLANES.get(id(shape))
    if known is None or known[0] is not shape:
        # Held with the dictionary, so its id cannot pass to another while it is here.
        known = PLANES[id(shape)] = (shape, Planes(shape))
    return known[1]


def height(shape, outline, xy):
    """The roof's height at each spot, by the shape's own rule, with what stands on it."""
    z = roof_height(shape, outline, xy)
    return raised(shape, xy, z)


def raised(shape, xy, z):
    """Heights raised to what stands on a roof: its spires, walls and blocks."""
    from roofdetails import wall_height
    from roofspires import height as spire_height
    for spire in shape.get("spires", ()):
        z = np.maximum(z, spire_height(spire, xy))
    for wall in shape.get("walls", ()):
        z = np.maximum(z, wall_height(wall, xy))
    return z


def roof_height(shape, outline, xy):
    """The roof's height at each spot, by the shape's own rule."""
    kind = shape["type"]
    if kind == "planes":
        return planes_of(shape).height(xy)
    if kind == "flat":
        return np.full(len(xy), shape["height"])
    if kind == "shed":
        return shape["height"] + (xy - shape["at"]) @ np.array(shape["rise"])
    if kind == "hip":
        return shape["eaves"] + np.tan(np.radians(shape["slope"])) * outline.to_walls(xy)
    if kind == "gable":
        return shape["eaves"] + np.tan(np.radians(shape["slope"])) * outline.to_eaves(xy)
    if kind == "mansard":
        inward = outline.to_eaves(xy)
        return (shape["eaves"] + np.tan(np.radians(shape["slope"])) * np.minimum(inward, shape["break"])
                + np.tan(np.radians(shape["upper"])) * np.maximum(inward - shape["break"], 0))
    raise ValueError(kind)


def creases(shape, outline):
    """Spots on the ridges, valleys and breaks of a roof, where its planes meet, and on what stands on it."""
    from roofdetails import wall_creases
    from roofspires import creases as spire_creases
    found = [roof_creases(shape, outline)]
    found += [spire_creases(spire) for spire in shape.get("spires", ())]
    found += [wall_creases(wall) for wall in shape.get("walls", ())]
    return np.vstack(found)


def roof_creases(shape, outline):
    """Spots on the ridges, valleys and breaks of a roof: where its planes meet."""
    if shape["type"] in ("flat", "shed", "levels") or not len(outline.fine):
        return np.zeros((0, 2))
    if shape["type"] == "planes":
        return planes_of(shape).creases(outline.fine_grid, CREASE)
    gx, gy, inside = outline.fine_grid
    z = np.full(gx.shape, np.nan)
    z[inside] = roof_height(shape, outline, outline.fine)
    bend = np.zeros(gx.shape, bool)
    # On a plane the height midway between two neighbours is their mean.
    bend[:, 1:-1] |= np.abs(z[:, :-2] - 2 * z[:, 1:-1] + z[:, 2:]) > 0.05
    bend[1:-1, :] |= np.abs(z[:-2, :] - 2 * z[1:-1, :] + z[2:, :]) > 0.05
    return np.column_stack([gx[bend], gy[bend]])


def least_squares(columns, z):
    """Fit z as a sum of the columns, leaving out the cells far off after a first try."""
    use = np.ones(len(z), bool)
    for _ in range(2):
        numbers, *_ = np.linalg.lstsq(columns[use], z[use], rcond=None)
        off = z - columns @ numbers
        spread = 1.48 * np.median(np.abs(off[use] - np.median(off[use])))
        use = np.abs(off) <= max(0.5, 2.5 * spread)
        if use.sum() < FEWEST:
            use[:] = True
            break
    numbers, *_ = np.linalg.lstsq(columns[use], z[use], rcond=None)
    off = z - columns @ numbers
    return numbers, float(np.sqrt(np.mean(off[use] ** 2))), float(use.mean())


def degrees(rise):
    return float(np.degrees(np.arctan(rise)))


def snap(slope):
    for common in SLOPES:
        if abs(slope - common) <= SNAP:
            return float(common), True
    return round(slope, 1), False


def fit(outline, xy, z, block_height=None, ground=None):
    """The roof shape that best explains the cells, as a dictionary ready for the output file."""
    assumed = []
    if len(z) < FEWEST:
        # Too little to go on: a standard gable around the one height known.
        inward = outline.to_eaves(outline.fine) if len(outline.fine) else np.zeros(1)
        rise = np.tan(np.radians(STANDARD))
        middle = (float(np.median(z)) if len(z) else (ground or 0.0) + (block_height or 3.0))
        return {"type": "gable", "eaves": round(middle - rise * float(np.mean(inward)), 2), "slope": STANDARD,
                "rmse": None, "confidence": 0.1, "cells": int(len(z)),
                "assumed": ["too few laser cells: a gable at a standard slope around the one height known"]}

    ones = np.ones(len(z))
    to_walls, to_eaves = outline.to_walls(xy), outline.to_eaves(xy)
    at = xy.mean(axis=0)
    tries = {}

    numbers, rmse, share = least_squares(ones[:, None], z)
    tries["flat"] = ({"type": "flat", "height": float(numbers[0])}, rmse, share)

    numbers, rmse, share = least_squares(np.column_stack([ones, xy - at]), z)
    tries["shed"] = ({"type": "shed", "height": float(numbers[0]), "at": [float(v) for v in at],
                      "rise": [float(numbers[1]), float(numbers[2])],
                      "slope": degrees(np.hypot(numbers[1], numbers[2]))}, rmse, share)

    for kind, inward in (("gable", to_eaves), ("hip", to_walls)):
        numbers, rmse, share = least_squares(np.column_stack([ones, inward]), z)
        if numbers[1] > 0:
            tries[kind] = ({"type": kind, "eaves": float(numbers[0]), "slope": degrees(numbers[1])}, rmse, share)

    for where in BREAKS:
        if where >= to_eaves.max() - 0.5:
            break
        columns = np.column_stack([ones, np.minimum(to_eaves, where), np.maximum(to_eaves - where, 0)])
        numbers, rmse, share = least_squares(columns, z)
        # A mansard is steep below its break and clearly gentler above it.
        if numbers[1] > 0 and numbers[2] >= 0 and degrees(numbers[1]) - degrees(numbers[2]) > 15:
            if "mansard" not in tries or rmse < tries["mansard"][1]:
                tries["mansard"] = ({"type": "mansard", "eaves": float(numbers[0]), "slope": degrees(numbers[1]),
                                     "upper": degrees(numbers[2]), "break": where}, rmse, share)

    # Flat parts at different heights: the heights that many cells share.
    ordered = np.sort(z)
    groups = np.split(ordered, np.flatnonzero(np.diff(ordered) > STEP_GAP) + 1)
    steps = [float(np.median(g)) for g in groups if len(g) >= max(6, 0.04 * len(z))]
    if len(steps) > 1:
        nearest = np.array(steps)[np.abs(z[:, None] - np.array(steps)[None, :]).argmin(axis=1)]
        off = z - nearest
        use = np.abs(off) <= 1.0
        if use.sum() >= FEWEST:
            tries["levels"] = ({"type": "levels", "heights": [round(v, 2) for v in steps]},
                               float(np.sqrt(np.mean(off[use] ** 2))), float(use.mean()))

    def cost(kind):
        shape, rmse, share = tries[kind]
        numbers = 1 + len(shape["heights"]) if kind == "levels" else NUMBERS[kind]
        return rmse + PENALTY * numbers + 0.5 * (1 - share)

    kind = min(tries, key=cost)
    shape, rmse, share = tries[kind]
    if kind != "flat" and kind != "levels" and shape["slope"] < FLAT_BELOW:
        kind = "flat"
        shape, rmse, share = tries[kind]
    if "slope" in shape and shape["slope"] > STEEPEST:
        kind = "levels" if "levels" in tries else "flat"
        shape, rmse, share = tries[kind]

    if kind in ("gable", "hip"):
        slope, snapped = snap(shape["slope"])
        if snapped:
            inward = to_eaves if kind == "gable" else to_walls
            shape["eaves"] = float(np.median(z - np.tan(np.radians(slope)) * inward))
            assumed.append(f"slope set to the common {slope:.0f}°, measured {shape['slope']:.1f}°")
        shape["slope"] = slope
        assumed.append("both sides slope the same, the ridge is level and midway, the eaves are at one height")
    elif kind == "mansard":
        shape["slope"], shape["upper"] = round(shape["slope"], 1), round(shape["upper"], 1)
        assumed.append("both sides are alike, the eaves are at one height")
    elif kind == "shed":
        shape["slope"] = round(shape["slope"], 1)
    for key in ("height", "eaves"):
        if key in shape:
            shape[key] = round(shape[key], 2)
    shape.update({"rmse": round(rmse, 2), "confidence": round(share * float(np.clip(1 - rmse / 1.0, 0, 1)), 2),
                  "cells": int(len(z)), "assumed": assumed})
    return shape


def polygons(geometry):
    if geometry.geom_type == "Polygon":
        return [] if geometry.is_empty else [geometry]
    return [p for g in getattr(geometry, "geoms", []) for p in polygons(g)]


def cells_of(polygon):
    """The roof heights read inside a footprint: where, how high, and the ground under the house."""
    west, south, east, north = polygon.bounds
    col0, col1 = int((west - TRANSFORM.c) // 1), int((east - TRANSFORM.c) // 1) + 1
    row0, row1 = int((TRANSFORM.f - north) // 1), int((TRANSFORM.f - south) // 1) + 1
    if col0 < 0 or row0 < 0 or row1 > ROOF.shape[0] or col1 > ROOF.shape[1]:
        return np.zeros((0, 2)), np.zeros(0), None
    cols, rows = np.meshgrid(np.arange(col0, col1), np.arange(row0, row1))
    x, y = TRANSFORM.c + cols + 0.5, TRANSFORM.f - rows - 0.5
    top, under = ROOF[rows, cols], GROUND[rows, cols]
    inner = polygon.buffer(-INSET)
    keep = shapely.contains_xy(inner if not inner.is_empty else polygon, x, y)
    floor = float(np.nanmedian(under[shapely.contains_xy(polygon, x, y)])) if keep.any() else None
    keep &= np.isfinite(top) & np.isfinite(under) & (top - under >= MIN_ROOF)
    return np.column_stack([x[keep], y[keep]]), top[keep].astype(float), floor


def fit_building(index):
    parts = []
    for polygon in polygons(FOOTPRINTS[index]):
        xy, z, floor = cells_of(polygon)
        parts.append(fit(Outline(polygon), xy, z, HEIGHTS[index], floor))
    return parts


def judge(shape, outline, xy, z):
    """How well a roof explains its cells: the share within ON_ROOF of it, and the error of those."""
    if shape["type"] == "levels":
        steps = np.array(shape["heights"])
        off = z - steps[np.abs(z[:, None] - steps[None, :]).argmin(axis=1)]
    else:
        off = z - height(shape, outline, xy)
    use = np.abs(off) <= ON_ROOF
    return float(use.mean()), float(np.sqrt(np.mean(off[use] ** 2))) if use.any() else ON_ROOF


def needs_more(job):
    """
    What more a part of a building may need than its simple shape: planes,
    where that shape fits badly, a look for spires, where something stands
    well above the rest of the roof, and a look for what else stands on it,
    where it is large enough.
    """
    index, part, polygon = job
    shape = ROOFS[index][part]
    xy, z, _ = cells_of(polygon)
    planes = len(z) >= PLANES_FROM and shape["rmse"] is not None
    if planes:
        share, rmse = judge(shape, Outline(polygon), xy, z)
        planes = share < FITS_SHARE or rmse > FITS_RMSE
    tall = len(z) >= FEWEST and float(z.max() - np.median(z)) >= TALLEST
    return planes, tall, len(z) >= DETAILS_FROM and shape["rmse"] is not None


def refine(job):
    """
    The roof of one part of a building, made better than its simple shape
    where it can be: spires found and the roof under them fitted again,
    planes where no simple shape fits, and what stands on the roof. None
    where nothing changes.
    """
    from roofdetails import find as find_details
    from roofplanes import build
    from roofspires import find, height as spire_height
    index, part, polygon, n, planes, tall, details = job
    points = POINTS[STARTS[n]:STARTS[n + 1]]
    points = points[shapely.contains_xy(polygon, points[:, 0], points[:, 1])]
    rows = ((TRANSFORM.f - points[:, 1]) // 1).astype(int)
    cols = ((points[:, 0] - TRANSFORM.c) // 1).astype(int)
    points = points[points[:, 2] - GROUND[rows, cols] >= MIN_ROOF]
    every = points
    outline = Outline(polygon)
    xy, z, floor = cells_of(polygon)
    shape = ROOFS[index][part]
    changed = False

    spires = []
    if tall:
        west, south, east, north = polygon.bounds
        lo, hi = np.searchsorted(AROUND[:, 0], [west - 3, east + 3])
        near = AROUND[lo:hi]
        near = near[(near[:, 1] > south - 3) & (near[:, 1] < north + 3)]
        spires, taken = find(points[:, :3], polygon, single=points[:, 4] > 0, ground=floor, around=near)
        if spires:
            # The roof under the spires is fitted to what is left: cells under a spire's
            # foot that stand above it are the spire's own.
            under = np.zeros(len(z), bool)
            for spire in spires:
                under |= np.isfinite(spire_height(spire, xy)) & (z > spire["base"] + 0.5)
            covered = float(under.mean()) if len(under) else 0.0
            xy, z = xy[~under], z[~under]
            points = points[~taken]
            if covered >= UNDER_SPIRE or len(z) < FEWEST:
                # A tower with little but the spire on it: what shows round the spire's
                # foot is a parapet and pinnacles, too little to fit a roof to. Flat.
                level = min(spire["base"] for spire in spires)
                near = np.abs(z - level) <= ON_ROOF
                shape = {"type": "flat", "height": round(level, 2), "rmse": round(float(np.sqrt(np.mean((z[near] - level) ** 2))), 2) if near.any() else 0.0,
                         "confidence": 0.5, "cells": int(len(z)), "assumed": ["flat at the foot of the spire that covers it"]}
            else:
                shape = fit(outline, xy, z, HEIGHTS[index], floor)
            changed = True
            share, rmse = judge(shape, outline, xy, z) if shape["rmse"] is not None else (1.0, 0.0)
            planes = covered < UNDER_SPIRE and len(z) >= PLANES_FROM and (share < FITS_SHARE or rmse > FITS_RMSE)

    if planes:
        last = points[points[:, 3] > 0]
        inner = polygon.buffer(-0.3)
        last = last[shapely.contains_xy(inner if not inner.is_empty else polygon, last[:, 0], last[:, 1])]
        cut = build(polygon, last[:, :3])
        if cut is not None:
            share, rmse = judge(cut, outline, xy, z)
            simple_share, simple_rmse = judge(shape, outline, xy, z)
            if share >= simple_share + BETTER_SHARE or (share >= simple_share - 0.02 and rmse <= BETTER_RMSE * simple_rmse):
                cut.update({"rmse": round(rmse, 2), "confidence": round(share * float(np.clip(1 - rmse / 1.0, 0, 1)), 2),
                            "cells": int(len(z)), "points": int(len(last)),
                            "assumed": [f"no simple shape fits: {simple_share:.0%} of cells within {ON_ROOF} m of it, "
                                        f"{share:.0%} of the planes"]})
                shape, changed = cut, True
    if spires:
        shape["spires"] = spires
    if details and shape["type"] != "levels":
        inner = polygon.buffer(-DETAILS_INSET)
        first = every[every[:, 5] > 0]
        first = first[shapely.contains_xy(inner, first[:, 0], first[:, 1])] if not inner.is_empty else first[:0]
        for spire in spires:                      # nothing stands on a spire
            first = first[~np.isfinite(spire_height(spire, first[:, :2]))]
        walls = find_details(first[:, :3], first[:, 4] > 0, lambda spots: height(shape, outline, spots), polygon)
        if walls:
            shape = {**shape, "walls": walls}
            changed = True
    return shape if changed else None


def roof_points(tiles, jobs):
    """
    The laser points that may lie on the roofs of the given parts of buildings,
    as x, y, z, whether it is its pulse's last return, whether its only
    one, and whether its first; sorted by job, and where each job's points start. Also the points
    round the parts with something tall on them, outside every part asked
    about, as x, y, z sorted by x: where a tree's crown would show.
    """
    import laspy
    owner = np.full(ROOF.shape, -1, np.int32)
    for n, (_, _, polygon, *_) in enumerate(jobs):
        west, south, east, north = polygon.bounds
        col0, col1 = max(int((west - TRANSFORM.c) // 1), 0), min(int((east - TRANSFORM.c) // 1) + 1, ROOF.shape[1])
        row0, row1 = max(int((TRANSFORM.f - north) // 1), 0), min(int((TRANSFORM.f - south) // 1) + 1, ROOF.shape[0])
        cols, rows = np.meshgrid(np.arange(col0, col1), np.arange(row0, row1))
        inside = shapely.contains_xy(polygon.buffer(0.75), TRANSFORM.c + cols + 0.5, TRANSFORM.f - rows - 0.5)
        owner[rows[inside], cols[inside]] = n
    ring = np.zeros(ROOF.shape, bool)
    for _, _, polygon, _, _, tall, _ in jobs:
        if not tall:
            continue
        west, south, east, north = polygon.buffer(3.0).bounds
        col0, col1 = max(int((west - TRANSFORM.c) // 1), 0), min(int((east - TRANSFORM.c) // 1) + 1, ROOF.shape[1])
        row0, row1 = max(int((TRANSFORM.f - north) // 1), 0), min(int((TRANSFORM.f - south) // 1) + 1, ROOF.shape[0])
        ring[row0:row1, col0:col1] = True
    ring &= owner < 0
    found, whose, outside = [], [], []
    for laz in tiles:
        las = laspy.read(laz)
        keep = ~np.isin(np.asarray(las.classification), DROP)
        x, y, z = np.asarray(las.x)[keep], np.asarray(las.y)[keep], np.asarray(las.z)[keep]
        number, count = np.asarray(las.return_number)[keep], np.asarray(las.number_of_returns)[keep]
        cols = ((x - TRANSFORM.c) // 1).astype(np.int64)
        rows = ((TRANSFORM.f - y) // 1).astype(np.int64)
        on = (cols >= 0) & (rows >= 0) & (cols < ROOF.shape[1]) & (rows < ROOF.shape[0])
        who = np.full(len(x), -1, np.int32)
        who[on] = owner[rows[on], cols[on]]
        mine = who >= 0
        beside = np.zeros(len(x), bool)
        beside[on] = ring[rows[on], cols[on]]
        outside.append(np.column_stack([x[beside], y[beside], z[beside]]))
        found.append(np.column_stack([x[mine], y[mine], z[mine], number[mine] == count[mine], count[mine] == 1, number[mine] == 1]))
        whose.append(who[mine])
    points, whose = np.vstack(found), np.concatenate(whose)
    order = np.argsort(whose, kind="stable")
    outside = np.vstack(outside)
    return points[order], np.searchsorted(whose[order], np.arange(len(jobs) + 1)), outside[np.argsort(outside[:, 0])]


def main():
    global ROOF, GROUND, TRANSFORM, FOOTPRINTS, HEIGHTS, ROOFS, POINTS, STARTS, AROUND
    import laspy
    from surface import ground_under, highest_per_cell, read_footprints

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--no-planes", action="store_true", help="simple shapes only: no planes where they fit badly, no spires, nothing standing on the roofs")
    p.add_argument("--params", default=str(PARAMS), help="settings chosen by scripts/loop.py: its \"roofs\" section")
    p.add_argument("--out", help="where to write the shapes, in place of out/<area>/roofs.json")
    args = p.parse_args()
    import roofplanes
    chosen = load(args.params).get("roofs", {})
    take_on(chosen, sys.modules[__name__], roofplanes, *(sys.modules[m] for m in ("roofshapes",) if m in sys.modules))
    if chosen:
        print(f"settings from {args.params}: {chosen}")

    folder = SOURCE / args.area
    tiles = sorted((folder / "laser").glob("*.laz"))
    ground_tifs = sorted((folder / "ground").glob("*.tif"))
    buildings = OUT / args.area / "buildings.geojson"
    if not tiles or not ground_tifs:
        sys.exit(f"No laser or ground files in {folder}: run scripts/fetch_sweden.py first.")
    if not buildings.exists():
        sys.exit(f"{buildings.relative_to(REPO)} is missing: run scripts/heights.py first.")

    print(f"{len(tiles)} laser tiles")
    ROOF, TRANSFORM = highest_per_cell(tiles, drop=DROP, last_only=True)
    with laspy.open(tiles[0]) as reader:
        crs = reader.header.parse_crs().to_2d()
    GROUND = ground_under(ground_tifs, crs, TRANSFORM, ROOF.shape)
    FOOTPRINTS, properties = read_footprints(buildings, crs)
    HEIGHTS = [float(q["height"]) for q in properties]

    fork = multiprocessing.get_context("fork")
    with fork.Pool(min(8, os.cpu_count() or 1)) as pool:
        roofs = pool.map(fit_building, range(len(FOOTPRINTS)), chunksize=200)

    # Spires are looked for where something stands well above the roof, the roof
    # is cut into the planes the laser shows where no simple shape fits, and
    # walls and blocks are looked for on every roof large enough.
    if not args.no_planes:
        ROOFS = roofs
        jobs = [(i, k, polygon) for i in range(len(FOOTPRINTS)) for k, polygon in enumerate(polygons(FOOTPRINTS[i]))]
        with fork.Pool(min(8, os.cpu_count() or 1)) as pool:
            wanted = pool.map(needs_more, jobs, chunksize=200)
        jobs = [(*job, n, *w) for n, (job, w) in enumerate((job, w) for job, w in zip(jobs, wanted) if any(w))]
        print(f"{sum(1 for j in jobs if j[4])} parts of buildings fit no simple shape well, "
              f"{sum(1 for j in jobs if j[5])} have something standing well above their roof")
        POINTS, STARTS, AROUND = roof_points(tiles, jobs)
        with fork.Pool(min(8, os.cpu_count() or 1)) as pool:
            tried = pool.map(refine, jobs, chunksize=20)
        for (i, k, *_), shape in zip(jobs, tried):
            if shape:
                roofs[i][k] = shape
        print(f"{sum(1 for t in tried if t and t['type'] == 'planes')} of them are made of planes now, "
              f"{sum(len(t.get('spires', [])) for t in tried if t)} spires on {sum(1 for t in tried if t and t.get('spires'))}")
        print(f"{sum(len(t.get('walls', [])) for t in tried if t)} walls and blocks on {sum(1 for t in tried if t and t.get('walls'))} roofs")

    target = Path(args.out) if args.out else OUT / args.area / "roofs.json"
    target.write_text(json.dumps(roofs, separators=(",", ":")) + "\n")
    parts = [part for building in roofs for part in building]
    kinds = collections.Counter(part["type"] for part in parts)
    sure = np.array([part["confidence"] for part in parts])
    print(f"{len(roofs)} buildings, to {target}")
    for kind, count in kinds.most_common():
        print(f"  {kind:8} {count:6}  {count / len(parts):5.1%}")
    print(f"confidence: median {np.median(sure):.2f}; {int((sure < 0.3).sum())} roofs under 0.3, "
          f"of which {sum(1 for q in parts if q['cells'] < FEWEST)} had too few cells to fit")


if __name__ == "__main__":
    main()
