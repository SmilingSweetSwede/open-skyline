#!/usr/bin/env python3
"""
Build the city as a real 3D model: a mesh of triangles with the aerial photo
on it, cut into 3D Tiles.

A map engine's terrain holds one height per spot and cannot stand a wall
straight (see scripts/surface.py). A mesh can. This builds one from the same
three sources, each used for what it knows:

  laser scan   the height of every roof, tree and patch of ground
  footprints   where each house's walls stand
  orthophoto   what it all looks like from above

The model has three kinds of surface:

  ground  a regular grid over the surface model with the houses taken out, so
          trees and bridges rise from it. The photo is laid on it.
  roofs   each footprint filled with triangles that follow its fitted roof
          shape: a gable, a hip, a flat roof and so on. The photo is laid on it.
  walls   a straight drop along every edge of every footprint, from the roof
          down into the ground. Nothing from the air sees a wall, so a wall
          is one plain colour, unless scripts/facades.py has made a picture
          of it from street-level photos (out/<area>/facades.npz). That
          picture is then painted straight onto the wall, and the house's
          other walls take its typical colour.

3D Tiles is the open standard for large 3D models (OGC). The area is cut into
squares at three levels of detail, so a viewer fetches coarse squares far
away and fine ones close by. Each square is one glTF file (.glb) with its
piece of the photo inside. CesiumJS, deck.gl and three.js can all show it.

  level  square   grid   photo             houses
  0      4096 m   32 m   8 m per pixel     part of the ground, as in surface.py
  1      2048 m   16 m   4 m per pixel     part of the ground
  2      1024 m   8 m    2 m per pixel     part of the ground
  3       512 m   4 m    1 m per pixel     roofs and walls, outlines simplified
  4       256 m   2 m    0.5 m per pixel   roofs and walls
  5       128 m   1 m    0.2 m per pixel   roofs and walls

Levels 0 and 1 are there for the first second: a whole town in a file or two
of some hundred kilobytes, so there is something to look at while the rest
arrives. By default levels 0 to 4 are built. --levels 6 adds the finest one,
which is more than three times the size of all the others together.

Roofs are built from the shapes scripts/roofshapes.py has fitted
(out/<area>/roofs.json): flat planes that meet in straight ridges and
valleys, with eaves at one height. Without that file a roof follows the
laser's cells as they are, lumps and ragged edges included.

The files are kept small, since a viewer shows nothing until the first ones
have arrived: positions are stored as 16-bit steps of a centimetre or two
within each square (KHR_mesh_quantization), and the coarsest level is a bare
height grid.

Positions are metres east, north and up from the middle of the area, and the
tileset places that point on the globe. Heights are RH2000 used as they are,
which is some 24 m off a globe's own heights in Uppsala: fine for a model
shown alone, to be corrected before it is laid on someone else's terrain.

Input:  data/<area>/laser/*.laz, data/<area>/ground/*.tif and
        data/<area>/ortho/*.tif as fetched by scripts/fetch_sweden.py, and
        out/<area>/buildings.geojson from scripts/heights.py
Output: out/<area>/tiles3d/tileset.json and its .glb files (not in git)

License of the model: CC BY-SA 4.0. That is the licence of the Panoramax
photos on its walls, and it is used for every model built here, with or
without facades, so that all of them can be mixed and built on under one set
of terms. The Swedish data in it is ©Lantmäteriet (Byggnad Nedladdning,
vektor; Laserdata Nedladdning, skog; Markhöjdmodell Nedladdning; Ortofoto
Nedladdning), CC BY 4.0, processed here; the photographers are named in the
tileset. Whoever shows the model must show what the tileset says.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/mesh.py --area uppsala --bbox 17.615,59.850,17.652,59.867
"""
import argparse
import json
import multiprocessing
import os
import shutil
import struct
import sys
from pathlib import Path

import cv2
import laspy
import numpy as np
import rasterio
import shapely
import shapely.affinity
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from shapely.geometry.polygon import orient

from roofdetails import wall_inside
from roofshapes import Outline, creases, height, raised
from roofspires import EDGE as SPIRE_EDGE, distance as spire_distance
from walls import drawn
from surface import CELL, close_gaps, ground_under, highest_per_cell, put_down, read_footprints, roofs_and_rest, seen_through, trees

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

# Square side, grid step and photo pixel in metres, the error in metres a
# viewer may accept before it fetches the level below, and whether houses are
# built on their own or left as bumps in the ground. Coarsest first.
LEVELS = [
    (4096.0, 32.0, 8.0, 128.0, False),
    (2048.0, 16.0, 4.0, 64.0, False),
    (1024.0, 8.0, 2.0, 32.0, False),
    (512.0, 4.0, 1.0, 16.0, True),
    (256.0, 2.0, 0.5, 8.0, True),
    (128.0, 1.0, 0.2, 0.0, True),
]
ROOT_ERROR = 256.0
DEPTH = 5            # how many of the levels are built, set by --levels
TOGETHER = 2         # the level whose squares are built side by side, each with all below it
EDGE = 256.0         # metres: the area built is widened to whole multiples of this
MODEL_LICENCE = "CC BY-SA 4.0"
WALL_COLOUR = (204, 196, 181)  # a wall nobody has photographed
WALL_SHRINK = (1, 3, 6)  # how much smaller the wall pictures are on the finest level built, the one above it, and the rest
SHEET = 2048         # pixels: width of the sheet a square's wall pictures are gathered on
GROUND_EDGE = 0.6    # metres round a house lying in the photo that are drawn over too: eaves, and the lean is not exact
TREE_COLOUR = (72, 96, 62)     # a tree where no photo shows it
TRUNK_COLOUR = (92, 78, 62)
GREENER = 1.02       # times greener than red and blue the photo is at a tree in leaf
TRUNK_SHARE = 0.18   # share of a tree's height that is bare trunk under its crown
BUSH = 4.0           # metres: lower than this a tree has no trunk to see
OVER = 128.0         # metres: the most a square's photo reaches past it, for houses that do
STRAIGHT = 0.999     # cosine of the angle between two stretches of an outline that are still one wall
WALL_FOOT = 1.0      # metres a wall continues below the ground, so no gap shows on a slope
A, F = 6378137.0, 1 / 298.257223563  # the WGS84 ellipsoid

# Filled in by main() and read by the worker processes, which are forks of it.
ROOF = REST = WHOLE = GROUND = TRANSFORM = CRS = TO_LONLAT = ORIGIN = AXES = TREE = FOLDER = None
FOOTPRINTS = HEIGHTS = POINTS = PHOTOS = TREES = None
BOUNDS = None        # west, south, east, north of the area built
SHAPES = None        # the roof shape of each part of each building, from scripts/roofshapes.py
DRAWN_WALLS = True   # walls without a photo are drawn with windows; --plain-walls leaves them one colour
FACADES = None       # the walls that have a picture: their places, heights and pictures
FACADES_OF = {}      # for each building, which of them are its own
COLOUR_OF = {}       # for each building with a picture, its typical wall colour
ROOF_COLOURS = None  # for each building, the typical colour of its roof in the aerial photo
LEAN = None          # for each building, how far its roof lies off in the aerial photo per metre of height, from scripts/lean.py


def cell_of(x, y):
    col = np.clip(((x - TRANSFORM.c) / CELL).astype(np.int64), 0, ROOF.shape[1] - 1)
    row = np.clip(((TRANSFORM.f - y) / CELL).astype(np.int64), 0, ROOF.shape[0] - 1)
    return row, col


def ecef(lon, lat, h):
    lon, lat = np.radians(lon), np.radians(lat)
    e2 = F * (2 - F)
    n = A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.column_stack([
        (n + h) * np.cos(lat) * np.cos(lon),
        (n + h) * np.cos(lat) * np.sin(lon),
        (n * (1 - e2) + h) * np.sin(lat),
    ])


def local(x, y, z):
    """Grid coordinates and heights as metres east, north and up from the origin."""
    lon, lat = TO_LONLAT.transform(x, y)
    return (ecef(lon, lat, z) - ORIGIN) @ AXES


def polygons(geometry):
    if geometry.geom_type == "Polygon":
        return [] if geometry.is_empty else [geometry]
    return [p for g in getattr(geometry, "geoms", []) for p in polygons(g)]


def building(index, step):
    """
    One house: its roof as corners and triangles, its walls as four-cornered
    faces. For each face, which wall picture it shows (-1: none) and where in
    that picture each of its corners is.
    """
    roof_points, wall_points, wall_pictures, wall_places, spire_points, wall_sizes = [], [], [], [], [], []
    for part, polygon in enumerate(polygons(FOOTPRINTS[index])):
        whole = polygon
        if step > 1:
            polygon = polygon.simplify(step / 8)  # far away, a straighter outline will do
            if polygon.is_empty or polygon.geom_type != "Polygon":
                continue
        polygon = orient(polygon.segmentize(step), 1.0)
        edge = shapely.get_coordinates(polygon)
        west, south, east, north = polygon.bounds
        # Inner points sit in the middle of cells, where the laser's height applies.
        xs = np.arange(np.floor(west) + CELL / 2, east, step)
        ys = np.arange(np.floor(south) + CELL / 2, north, step)
        gx, gy = np.meshgrid(xs, ys)
        inner = shapely.contains_xy(polygon.buffer(-0.3 * step), gx.ravel(), gy.ravel())
        points = np.vstack([edge, np.column_stack([gx.ravel()[inner], gy.ravel()[inner]])])

        row, col = cell_of(points[:, 0], points[:, 1])
        ground = GROUND[row, col]
        known = np.isfinite(ROOF[row, col])
        if not np.isfinite(ground).all():
            continue
        # No laser on this roof (newer than the scan): the block's one height.
        flat = float(np.nanmedian(ground)) + HEIGHTS[index]

        def top(xy):
            r, c = cell_of(xy[:, 0], xy[:, 1])
            z = ROOF[r, c] if known.any() else np.full(len(xy), flat, np.float32)
            return np.where(np.isfinite(z), z, flat)

        # With a fitted shape, the roof is that shape and nothing else: its
        # height at any spot follows from the shape's few numbers. Spots on
        # its ridges and valleys are added, so the planes meet in sharp lines.
        shape = SHAPES[index][part] if SHAPES and part < len(SHAPES[index]) else None
        if shape:
            outline = Outline(whole)
            if shape["type"] == "levels":
                steps = np.array(shape["heights"])

                def top_or_edge(xy):
                    z = top(xy)
                    return raised(shape, xy, steps[np.abs(z[:, None] - steps[None, :]).argmin(axis=1)])
            else:
                def top_or_edge(xy):
                    return height(shape, outline, xy)
            bends = creases(shape, outline)
            if len(bends):
                points = np.vstack([points, bends[shapely.contains_xy(polygon.buffer(-0.1), bends[:, 0], bends[:, 1])]])
        else:
            top_or_edge = top

        triangles = shapely.get_coordinates(
            shapely.get_parts(shapely.delaunay_triangles(shapely.multipoints(points)))
        ).reshape(-1, 4, 2)[:, :3]
        middle = triangles.mean(axis=1)
        triangles = triangles[shapely.contains_xy(polygon, middle[:, 0], middle[:, 1])].reshape(-1, 2)
        if len(triangles):
            # Each corner once, and the triangles as numbers into that list.
            corners, which = np.unique(triangles, axis=0, return_inverse=True)
            corners = np.column_stack([corners, top_or_edge(corners)])
            which = which.reshape(-1, 3)
            # Spires, and walls and blocks on a roof, are too steep for the aerial photo,
            # which sees them from above: they are drawn in one colour instead.
            steep, masonry = np.zeros(len(which), bool), np.zeros(len(which), bool)
            middle = corners[which, :2].mean(axis=1)
            for wall in (shape or {}).get("walls", ()):
                masonry |= wall_inside(wall, middle, 0.05)[0]
            for spire in (shape or {}).get("spires", ()):
                # with the drop at its foot, whose triangles have their middles on the foot itself
                steep |= spire_distance(middle, spire["at"], spire["turn"], spire["sides"]) < spire["half"] + 2 * SPIRE_EDGE
            masonry &= ~steep
            roof_points.append((corners, which[~steep & ~masonry].ravel()))
            for chosen, of_wall in ((steep, False), (masonry, True)):
                if chosen.any():
                    spire_points.append((corners[which[chosen]].reshape(-1, 3), of_wall))

        for ring in [polygon.exterior, *polygon.interiors]:
            xy = shapely.get_coordinates(ring)
            a, b = xy[:-1], xy[1:]
            za, zb = top_or_edge(a), top_or_edge(b)
            ra, ca = cell_of(a[:, 0], a[:, 1])
            rb, cb = cell_of(b[:, 0], b[:, 1])
            ga, gb = GROUND[ra, ca] - WALL_FOOT, GROUND[rb, cb] - WALL_FOOT
            quads = np.stack([
                np.column_stack([a, za]), np.column_stack([b, zb]),
                np.column_stack([b, gb]), np.column_stack([a, ga]),
            ], axis=1)
            picture = np.full(len(a), -1)
            place = np.zeros((len(a), 4, 2))
            middle = (a + b) / 2
            for g in FACADES_OF.get(index, []):
                start, end, high, low = FACADES["start"][g], FACADES["end"][g], FACADES["top"][g], FACADES["bottom"][g]
                run = end - start
                length = float(run @ run)
                along = ((middle - start) @ run) / length
                beside = np.abs(run[0] * (middle[:, 1] - start[1]) - run[1] * (middle[:, 0] - start[0])) / np.sqrt(length)
                on = (picture < 0) & (along > 0) & (along < 1) & (beside < 0.75)
                if not on.any():
                    continue
                ua = np.clip(((a - start) @ run) / length, 0, 1)
                ub = np.clip(((b - start) @ run) / length, 0, 1)
                down = lambda z: np.clip((high - z) / (high - low), 0, 1)
                corners = np.stack([
                    np.column_stack([ua, down(za)]), np.column_stack([ub, down(zb)]),
                    np.column_stack([ub, down(gb)]), np.column_stack([ua, down(ga)]),
                ], axis=1)
                picture[on] = g
                place[on] = corners[on]
            # A wall without a photo is drawn (scripts/walls.py): one picture for each straight run of
            # the outline, from the ground at its lowest to its top at its highest.
            along = b - a
            long = np.hypot(along[:, 0], along[:, 1])
            ahead = along / np.maximum(long, 1e-9)[:, None]
            turns = np.r_[True, (ahead[1:] * ahead[:-1]).sum(axis=1) < STRAIGHT]
            run = np.cumsum(turns) - 1
            first = np.nonzero(turns)[0]
            before = np.cumsum(long) - long
            before -= before[first][run]
            whole = np.maximum(np.add.reduceat(long, first)[run], 1e-6)
            high = np.maximum.reduceat(np.maximum(za, zb), first)[run]
            low = np.minimum.reduceat(np.minimum(ga, gb), first)[run] + WALL_FOOT
            # A house with a spire is a church or a tower: no rows of windows on those.
            spired = any((each or {}).get("spires") for each in (SHAPES[index] if SHAPES else ()))
            size = np.column_stack([np.zeros_like(whole) if spired else whole, high - low])
            down = np.clip((high[:, None] - np.column_stack([za, zb, gb, ga])) / np.maximum(high - low, 0.1)[:, None], 0, 1)
            across = np.column_stack([before, before + long, before + long, before]) / whole[:, None]
            bare = picture < 0
            place[bare] = np.stack([across, down], axis=2)[bare]
            wall_points.append(quads.reshape(-1, 3))
            wall_pictures.append(picture)
            wall_places.append(place)
            wall_sizes.append(size)
    return roof_points, wall_points, wall_pictures, wall_places, spire_points, wall_sizes


def shaded(triangles, colour):
    """A colour per corner of each triangle, lit from the south-west and above, as the photos mostly are."""
    a, b, c = triangles[0::3], triangles[1::3], triangles[2::3]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    normal[normal[:, 2] < 0] *= -1
    light = np.array([-0.5, -0.6, 0.62]) / np.linalg.norm([-0.5, -0.6, 0.62])
    bright = np.clip(0.5 + 0.45 * (normal @ light), 0.35, 1.0)
    rgb = np.clip(np.array(colour)[None, :] * bright[:, None], 0, 255)
    rgba = np.column_stack([rgb, np.full(len(rgb), 255)]).astype(np.uint8)
    return np.repeat(rgba, 3, axis=0)


def ball(around, bands):
    """A ball of radius one as triangles: its corners, three by three."""
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    rise = np.linspace(-np.pi / 2, np.pi / 2, bands + 1)
    ring = lambda k, shift: np.column_stack([np.cos(turn + shift) * np.cos(rise[k]), np.sin(turn + shift) * np.cos(rise[k]),
                                             np.full(around, np.sin(rise[k]))])
    corners = []
    for k in range(bands):
        low, high = ring(k, 0.0), ring(k + 1, 0.0)
        for j in range(around):
            a, b, c, d = low[j], low[(j + 1) % around], high[(j + 1) % around], high[j]
            if k > 0:
                corners += [a, b, d]
            if k < bands - 1:
                corners += [b, c, d]
    return np.array(corners)


BALLS = {True: ball(5, 3), False: ball(8, 5)}
TRUNK = np.array([[np.cos(t), np.sin(t)] for t in np.linspace(0, 2 * np.pi, 4, endpoint=False)])


def as_stored(colour):
    """A colour of the photo as a mesh's corner holds it: a viewer takes a corner's colour for an
    amount of light, not for the number in a picture, and shows the photo's own numbers far too pale."""
    return (np.asarray(colour, float) / 255.0) ** 2.2 * 255.0


def tree_shapes(chosen, picture, west, north, pixel, coarse):
    """
    The trees of one square as triangles and a colour for every corner. A
    tree is a crown, a ball as wide as the laser found the crown and reaching
    from a quarter of the tree's height to its top, on a trunk. Its colour
    is the photo's where it stands, darker below and on the side away from
    the sun. No two are alike: each is turned and flattened a little by
    where it stands.
    """
    unit = BALLS[coarse]
    points, colours = [], []
    light = np.array([-0.5, -0.6, 0.62]) / np.linalg.norm([-0.5, -0.6, 0.62])
    for x, y, foot, tall, radius in chosen:
        own = np.random.default_rng(int(x * 7 + y * 13) & 0xFFFFFF)     # the same tree every time it is built
        turn, wider = own.uniform(0, 2 * np.pi), own.uniform(0.9, 1.15, 2)
        low = TRUNK_SHARE * tall if tall > BUSH else 0.0
        half = (tall - low) / 2
        c, s_ = np.cos(turn), np.sin(turn)
        crown = unit * np.array([radius * wider[0], radius * wider[1], half])
        crown = np.column_stack([crown[:, 0] * c - crown[:, 1] * s_, crown[:, 0] * s_ + crown[:, 1] * c, crown[:, 2]])
        colour = TREE_COLOUR
        if picture is not None:
            col, row = int((x - west) / pixel), int((north - y) / pixel)
            reach = max(int(radius * 0.6 / pixel), 1)
            patch = picture[:3, max(row - reach, 0):row + reach + 1, max(col - reach, 0):col + reach + 1]
            if patch.size and patch.any():
                seen = patch.reshape(3, -1).mean(axis=1)
                # A photo taken before the leaves are out shows twigs and the ground through them,
                # grey: the tree is drawn in leaf, as light or dark as the photo has it.
                in_leaf = seen[1] > GREENER * max(seen[0], seen[2])
                colour = seen if in_leaf else np.array(TREE_COLOUR) * np.clip(seen.mean() / np.mean(TREE_COLOUR), 0.75, 1.25)
        # Lit from above and from the sun's side; a crown is darker inside than a wall is.
        normal = unit / np.maximum(np.linalg.norm(unit, axis=1, keepdims=True), 1e-9)
        normal = np.column_stack([normal[:, 0] * c - normal[:, 1] * s_, normal[:, 0] * s_ + normal[:, 1] * c, normal[:, 2]])
        bright = np.clip(0.85 + 0.25 * normal[:, 2] + 0.3 * (normal @ light), 0.5, 1.4) * own.uniform(0.92, 1.05)
        points.append(crown + [x, y, foot + low + half])
        colours.append(np.clip(as_stored(colour)[None, :] * bright[:, None], 0, 255))
        if low and not coarse:
            thick = np.clip(tall * 0.02, 0.15, 0.5)
            ring = np.column_stack([x + TRUNK[:, 0] * thick, y + TRUNK[:, 1] * thick])
            up = low + half * 0.5
            for j in range(4):
                a, b = ring[j], ring[(j + 1) % 4]
                quad = np.array([[*a, foot], [*b, foot], [*b, foot + up], [*a, foot], [*b, foot + up], [*a, foot + up]])
                points.append(quad)
                colours.append(np.tile(as_stored(TRUNK_COLOUR) * (0.7 + 0.1 * j), (6, 1)))
    if not points:
        return None, None
    rgb = np.vstack(colours)
    return np.vstack(points), np.column_stack([rgb, np.full(len(rgb), 255)]).astype(np.uint8)


def jpeg(image):
    with MemoryFile() as memory:
        with memory.open(driver="JPEG", width=image.shape[2], height=image.shape[1], count=3,
                         dtype="uint8", QUALITY=85) as out:
            out.write(image)
        return memory.read()


def drawn_wall(n, colours, sizes):
    """What tells one drawn wall from another: its colour, and its length and height to half a metre."""
    return ("drawn", tuple(colours[n]), round(sizes[n, 0] * 2) / 2, round(sizes[n, 1] * 2) / 2)


def wall_sheet(pictures, places, colours, sizes, coarse):
    """
    The pictures a square's walls need, gathered on one sheet, and each wall
    corner's place on it. A wall without a photo gets a drawn picture, rows
    of windows on its house's colour (scripts/walls.py), or with --plain-walls
    a small patch of that colour.
    """
    shrink = coarse     # times smaller than made
    items = {}
    for g in np.unique(pictures[pictures >= 0]):
        items[("picture", int(g))] = FACADES["pictures"][g][:, ::shrink, ::shrink]
    for n in np.nonzero(pictures < 0)[0]:
        if not DRAWN_WALLS:
            items[("colour", tuple(colours[n]))] = np.array(colours[n], np.uint8)[:, None, None].repeat(4, 1).repeat(4, 2)
        elif drawn_wall(n, colours, sizes) not in items:
            _, colour, length, height = drawn_wall(n, colours, sizes)
            image = drawn(max(length, 0.5), max(height, 0.5), colour)
            # Made smaller by evening out, not by leaving out: a window is only a few pixels.
            tall, wide = max(1, image.shape[1] // shrink), max(1, image.shape[2] // shrink)
            if shrink > 1 and image.shape[1] >= shrink and image.shape[2] >= shrink:
                image = image[:, :tall * shrink, :wide * shrink].reshape(3, tall, shrink, wide, shrink).mean(axis=(2, 4)).astype(np.uint8)
            items[drawn_wall(n, colours, sizes)] = image
    spot, x, y, row = {}, 0, 0, 0
    for key, image in items.items():
        tall, wide = image.shape[1:]
        if x + wide > SHEET:
            x, y, row = 0, y + row, 0
        spot[key] = (x, y, wide, tall)
        x, row = x + wide, max(row, tall)
    height = max(8, -(-(y + row) // 8) * 8)
    sheet = np.zeros((3, height, SHEET), np.uint8)
    for key, image in items.items():
        x, y, wide, tall = spot[key]
        sheet[:, y:y + tall, x:x + wide] = image
    uv = np.zeros((len(pictures), 4, 2), np.float32)
    for n, g in enumerate(pictures):
        whole = g >= 0 or DRAWN_WALLS
        x, y, wide, tall = spot[("picture", int(g)) if g >= 0 else drawn_wall(n, colours, sizes) if DRAWN_WALLS
                                else ("colour", tuple(colours[n]))]
        # Half a pixel in from the picture's edge, so its neighbour on the sheet does not show.
        uv[n, :, 0] = (x + 0.5 + places[n][..., 0] * (wide - 1)) / SHEET if whole else (x + 2) / SHEET
        uv[n, :, 1] = (y + 0.5 + places[n][..., 1] * (tall - 1)) / height if whole else (y + 2) / height
    return jpeg(sheet), uv.reshape(-1, 2)


def photo(west, south, east, north, pixel):
    """The orthophoto over one square as a JPEG, or None where there is none."""
    wide, tall = int(round((east - west) / pixel)), int(round((north - south) / pixel))
    grid = from_origin(west, north, pixel, pixel)
    image = np.zeros((3, tall, wide), np.uint8)
    for path, (w, s, e, n) in PHOTOS:
        if e <= west or w >= east or n <= south or s >= north:
            continue
        with rasterio.open(path) as src, WarpedVRT(
            src, crs=CRS, transform=grid, width=wide, height=tall,
            resampling=Resampling.average if pixel > 0.3 else Resampling.bilinear,
        ) as vrt:
            part = vrt.read([1, 2, 3])
        image = np.where(image.any(axis=0), image, part)
    return image if image.any() else None


def without_houses(image, west, north, pixel):
    """
    The aerial photo as the ground should show it: where it shows a house
    lying on the ground beside its footprint (its roof and the wall it was
    seen from), the ground around is drawn on instead. What was under there
    the photo never saw. None if the photo shows no house so.
    """
    east, south = west + image.shape[2] * pixel, north - image.shape[1] * pixel
    lying, standing = [], []
    for i in TREE.query(shapely.box(west - 30, south - 30, east + 30, north + 30)):
        if not LEAN[i].any() or not np.isfinite(HEIGHTS[i]):
            continue
        move = LEAN[i] * HEIGHTS[i]
        for polygon in polygons(FOOTPRINTS[i]):
            ring = shapely.get_coordinates(polygon.exterior)
            # the footprint swept along the lean: each side with itself moved
            lying += [shapely.Polygon([a, b, b + move, a + move]) for a, b in zip(ring[:-1], ring[1:])]
            lying.append(shapely.affinity.translate(polygon, *move))
            standing.append(polygon)
    lying = [q for q in lying if q.is_valid and not q.is_empty and q.area > 0]
    if not lying:
        return None
    grid = from_origin(west, north, pixel, pixel)
    shape = image.shape[1:]
    mask = rasterize(lying + standing, out_shape=shape, transform=grid, all_touched=True).astype(np.uint8)
    if not mask.any() or mask.all():
        return None
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=max(int(round(GROUND_EDGE / pixel)), 1))
    filled = cv2.inpaint(np.ascontiguousarray(image.transpose(1, 2, 0)), mask, 3, cv2.INPAINT_TELEA)
    return np.ascontiguousarray(filled.transpose(2, 0, 1))


def glb(surface, uv, surface_index, walls, wall_uv, wall_index, image, wall_image, spires=None, spire_colour=None):
    """
    One glTF file: the ground and roofs with the aerial photo on them, the
    walls with their sheet of pictures, and spires in one colour per corner.
    Positions are whole steps between the file's lowest and highest corner,
    65535 each way.
    """
    chunks, views, accessors = [], [], []
    spires = np.zeros((0, 3), np.float32) if spires is None else spires
    both = np.vstack([surface, *([walls] if len(walls) else []), *([spires] if len(spires) else [])])
    low = both.min(axis=0).astype(np.float64)
    scale = np.maximum(both.max(axis=0) - low, 1e-3) / 65535

    def add(array, component, kind, target=None, bounds=False, normalized=False, stride=None):
        data = array.tobytes()
        offset = sum(len(c) for c in chunks)
        chunks.append(data + b"\0" * (-len(data) % 4))
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            view["target"] = target
        if stride:
            view["byteStride"] = stride
        views.append(view)
        accessor = {"bufferView": len(views) - 1, "componentType": component, "count": len(array), "type": kind}
        if normalized:
            accessor["normalized"] = True
        if bounds:
            accessor["min"] = [int(v) for v in array[:, :3].min(axis=0)]
            accessor["max"] = [int(v) for v in array[:, :3].max(axis=0)]
        accessors.append(accessor)
        return len(accessors) - 1

    def part(points, places, index, material):
        steps = np.zeros((len(points), 4), np.uint16)  # the fourth fills each corner out to eight bytes
        steps[:, :3] = np.rint((points - low) / scale)
        small = len(points) <= 65535
        return {
            "attributes": {
                "POSITION": add(steps, 5123, "VEC3", 34962, bounds=True, stride=8),
                "TEXCOORD_0": add(np.rint(np.clip(places, 0, 1) * 65535).astype(np.uint16), 5123, "VEC2", 34962,
                                  normalized=True, stride=4),
            },
            "indices": add(index.astype(np.uint16 if small else np.uint32), 5123 if small else 5125, "SCALAR", 34963),
            "material": material,
        }

    document = {"asset": {"version": "2.0", "generator": "open-skyline"},
                "extensionsUsed": ["KHR_materials_unlit", "KHR_mesh_quantization"],
                "extensionsRequired": ["KHR_mesh_quantization"]}
    primitives = [part(surface, uv, surface_index, 0)]
    if len(walls):
        primitives.append(part(walls, wall_uv, wall_index, 1))
    if len(spires):
        steps = np.zeros((len(spires), 4), np.uint16)
        steps[:, :3] = np.rint((spires - low) / scale)
        primitives.append({
            "attributes": {
                "POSITION": add(steps, 5123, "VEC3", 34962, bounds=True, stride=8),
                "COLOR_0": add(spire_colour, 5121, "VEC4", 34962, normalized=True, stride=4),
            },
            "material": 2,
        })

    # Everything is shown as it is, unlit: the photos carry their own light.
    materials, images = [], []
    for picture, plain in ((image, [0.45, 0.5, 0.42, 1.0]), (wall_image, [0.8, 0.77, 0.71, 1.0])):
        colour = {"metallicFactor": 0, "roughnessFactor": 1}
        if picture:
            offset = sum(len(c) for c in chunks)
            chunks.append(picture + b"\0" * (-len(picture) % 4))
            views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(picture)})
            images.append({"bufferView": len(views) - 1, "mimeType": "image/jpeg"})
            colour["baseColorTexture"] = {"index": len(images) - 1}
        else:
            colour["baseColorFactor"] = plain
        materials.append({"doubleSided": True, "extensions": {"KHR_materials_unlit": {}}, "pbrMetallicRoughness": colour})
    # Spires: the colour of each corner as it is.
    materials.append({"doubleSided": True, "extensions": {"KHR_materials_unlit": {}},
                      "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1}})
    if images:
        document["images"] = images
        document["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        document["textures"] = [{"source": n, "sampler": 0} for n in range(len(images))]

    binary = b"".join(chunks)
    document.update({
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "translation": [float(v) for v in low], "scale": [float(v) for v in scale]}],
        "meshes": [{"primitives": primitives}], "materials": materials,
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(binary)}],
    })
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(binary))
            + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


def y_up(points):
    """East, north, up as glTF wants it: x east, y up, z south."""
    return np.column_stack([points[:, 0], points[:, 2], -points[:, 1]]).astype(np.float32)


def square(level, west, south, children=None):
    """
    One square of the model as a tileset entry, with all finer squares inside
    it: the ones given, or else built here.
    """
    side, step, pixel, error, houses = LEVELS[level]
    if level + 1 == DEPTH:
        error = 0.0  # nothing finer to fetch
    east, north = west + side, south + side
    # Only the part of the square that lies in the area is built.
    left, low_edge = max(west, BOUNDS[0]), max(south, BOUNDS[1])
    right, high_edge = min(east, BOUNDS[2]), min(north, BOUNDS[3])
    if right <= left or high_edge <= low_edge:
        return None

    xs = np.arange(left, right + step / 2, step)
    ys = np.arange(low_edge, high_edge + step / 2, step)
    gx, gy = np.meshgrid(xs, ys)
    row, col = cell_of(gx.ravel(), gy.ravel())
    gz = (REST if houses else WHOLE)[row, col]
    if not np.isfinite(gz).any():
        return None
    gz = np.where(np.isfinite(gz), gz, np.nanmin(gz))
    points = [np.column_stack([gx.ravel(), gy.ravel(), gz])]
    width = len(xs)
    corner = (np.arange(len(ys) - 1)[:, None] * width + np.arange(width - 1)[None, :]).ravel()
    index = [np.column_stack([corner, corner + 1, corner + width + 1,
                              corner, corner + width + 1, corner + width]).ravel()]
    count = len(points[0])

    wall_points, wall_pictures, wall_places, wall_colours, wall_sizes = [], [], [], [], []
    spire_points, spire_colours = [], []
    moved = []     # where roofs' corners start, and how far from them the photo shows them
    box = shapely.box(west, south, east, north)
    for i in (TREE.query(box) if houses else []):
        # A house belongs to the square its inner point is in, whole.
        if not (west <= POINTS[i, 0] < east and south <= POINTS[i, 1] < north):
            continue
        roofs, walls, pictures, places, steep, sizes = building(i, step)
        for triangles, of_wall in steep:
            spire_points.append(triangles)
            # A wall on a roof has the colour of the house's walls where a photo has shown it.
            spire_colours.append(shaded(triangles, COLOUR_OF.get(i, ROOF_COLOURS[i]) if of_wall else ROOF_COLOURS[i]))
        for roof, which in roofs:
            points.append(roof)
            index.append(which + count)
            count += len(roof)
            if LEAN is not None and len(roof) and LEAN[i].any():
                # The aerial photo shows this roof beside its footprint, further the higher it stands.
                row, col = cell_of(roof[:, 0], roof[:, 1])
                above = np.maximum(roof[:, 2] - np.nanmedian(GROUND[row, col]), 0.0)
                moved.append((count - len(roof), above[:, None] * LEAN[i]))
        wall_points += walls
        wall_pictures += pictures
        wall_places += places
        wall_sizes += sizes
        wall_colours += [np.tile(COLOUR_OF.get(i, WALL_COLOUR), (len(q), 1)) for q in pictures]

    of_ground = len(points[0])
    points = np.vstack(points)
    shown = points[:, :2].copy()           # where in the photo each corner is
    for start, off in moved:
        shown[start:start + len(off)] += off
    # The photo reaches as far as the houses of the square do, in whole pixels.
    reach = [min(int(np.ceil(max(v, 0.0) / pixel)) * pixel, OVER) for v in
             (left - shown[:, 0].min(), low_edge - shown[:, 1].min(), shown[:, 0].max() - right, shown[:, 1].max() - high_edge)]
    photo_west, photo_south, photo_east, photo_north = left - reach[0], low_edge - reach[1], right + reach[2], high_edge + reach[3]
    uv = np.column_stack([(shown[:, 0] - photo_west) / (photo_east - photo_west),
                          (photo_north - shown[:, 1]) / (photo_north - photo_south)]).astype(np.float32)
    picture = photo(photo_west, photo_south, photo_east, photo_north, pixel)
    if picture is not None and houses and LEAN is not None:
        ground = without_houses(picture, photo_west, photo_north, pixel)
        if ground is not None:
            # Two pictures side by side: the photo as taken, for the roofs, and the ground without houses lying on it.
            picture = np.concatenate([picture, ground], axis=2)
            uv[:, 0] /= 2
            uv[:of_ground, 0] += 0.5
    if houses and TREES is not None and len(TREES):
        here = TREES[(TREES[:, 0] >= max(west, BOUNDS[0])) & (TREES[:, 0] < min(east, BOUNDS[2]))
                     & (TREES[:, 1] >= max(south, BOUNDS[1])) & (TREES[:, 1] < min(north, BOUNDS[3]))]
        crowns, crown_colours = tree_shapes(here, picture, photo_west, photo_north, pixel, coarse=level + 2 < DEPTH or step > 2)
        if crowns is not None:
            spire_points.append(crowns)
            spire_colours.append(crown_colours)
    picture = jpeg(picture) if picture is not None else None
    surface = local(points[:, 0], points[:, 1], points[:, 2])
    everything = [surface]
    if wall_points:
        walls = np.vstack(wall_points)
        wall_image, wall_uv = wall_sheet(np.concatenate(wall_pictures), np.concatenate(wall_places),
                                         np.concatenate(wall_colours), np.concatenate(wall_sizes), WALL_SHRINK[min(DEPTH - 1 - level, len(WALL_SHRINK) - 1)])
        walls = local(walls[:, 0], walls[:, 1], walls[:, 2])
        quad = np.arange(0, len(walls), 4)[:, None]
        wall_index = (quad + np.array([0, 1, 2, 0, 2, 3])[None, :]).ravel()
        everything.append(walls)
    else:
        walls, wall_uv, wall_index, wall_image = np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0), None
    if spire_points:
        spires = np.vstack(spire_points)
        spires = local(spires[:, 0], spires[:, 1], spires[:, 2])
        spire_colour = np.vstack(spire_colours)
        everything.append(spires)
    else:
        spires, spire_colour = np.zeros((0, 3)), np.zeros((0, 4), np.uint8)

    name = f"{level}/{int(west)}_{int(south)}.glb"
    target = FOLDER / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(glb(
        y_up(surface), uv, np.concatenate(index),
        y_up(walls), wall_uv, wall_index,
        picture, wall_image,
        y_up(spires), spire_colour,
    ))

    everything = np.vstack(everything)
    low, high = everything.min(axis=0), everything.max(axis=0)
    if children is None:
        children = []
        if level + 1 < DEPTH:
            half = side / 2
            children = [c for dx in (0, half) for dy in (0, half)
                        if (c := square(level + 1, west + dx, south + dy))]
    for child in children:
        low = np.minimum(low, child["low"])
        high = np.maximum(high, child["high"])
    return {"uri": name, "error": error, "low": low, "high": high, "children": children,
            "bytes": target.stat().st_size + sum(c["bytes"] for c in children),
            "files": 1 + sum(c["files"] for c in children)}


def side_by_side(corner):
    return corner, square(TOGETHER, *corner)


def box_of(low, high):
    centre, half = (low + high) / 2, (high - low) / 2
    return [round(float(v), 2) for v in (*centre, half[0], 0, 0, 0, half[1], 0, 0, 0, half[2])]


def entry(tile):
    out = {"boundingVolume": {"box": box_of(tile["low"], tile["high"])},
           "geometricError": tile["error"], "refine": "REPLACE", "content": {"uri": tile["uri"]}}
    if tile["children"]:
        out["children"] = [entry(c) for c in tile["children"]]
    return out


def main():
    global TREES, ROOF, REST, WHOLE, GROUND, TRANSFORM, CRS, TO_LONLAT, ORIGIN, AXES, TREE, FOLDER
    global FOOTPRINTS, HEIGHTS, POINTS, PHOTOS, DEPTH, FACADES, BOUNDS, SHAPES, ROOF_COLOURS, LEAN, DRAWN_WALLS
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", help="west,south,east,north in WGS84: build only this part of the area")
    p.add_argument("--levels", type=int, default=DEPTH, choices=range(TOGETHER + 1, len(LEVELS) + 1),
                   help="how many levels of detail to build, from the coarsest: 5 is quick, 6 is sharpest")
    p.add_argument("--no-facades", action="store_true",
                   help="plain walls, also where scripts/facades.py has made pictures")
    p.add_argument("--plain-walls", action="store_true",
                   help="one colour on walls without a photo, in place of drawn windows (scripts/walls.py)")
    p.add_argument("--drawn-facades", action="store_true",
                   help="use the facades drawn by scripts/facade_read.py (a trial) in place of the photos")
    args = p.parse_args()
    DRAWN_WALLS = not args.plain_walls
    DEPTH = args.levels

    folder = SOURCE / args.area
    tiles = sorted((folder / "laser").glob("*.laz"))
    ground_tifs = sorted((folder / "ground").glob("*.tif"))
    buildings = OUT / args.area / "buildings.geojson"
    if not tiles or not ground_tifs:
        sys.exit(f"No laser or ground files in {folder}: run scripts/fetch_sweden.py first.")
    if not buildings.exists():
        sys.exit(f"{buildings.relative_to(REPO)} is missing: run scripts/heights.py first.")

    print(f"{len(tiles)} laser tiles")
    surface, TRANSFORM = highest_per_cell(tiles)
    surface = close_gaps(surface)
    with laspy.open(tiles[0]) as reader:
        CRS = reader.header.parse_crs().to_2d()
    GROUND = ground_under(ground_tifs, CRS, TRANSFORM, surface.shape)
    FOOTPRINTS, properties = read_footprints(buildings, CRS)
    HEIGHTS = [float(q["height"]) for q in properties]
    ROOF_COLOURS = [tuple(int(str(q.get("roof") or "#5a5f66")[k:k + 2], 16) for k in (1, 3, 5)) for q in properties]
    down = put_down(tiles, TRANSFORM, GROUND)
    ROOF, REST = roofs_and_rest(surface, TRANSFORM, GROUND, FOOTPRINTS, down)
    REST, TREES = trees(REST, GROUND, seen_through(tiles, TRANSFORM, surface.shape), TRANSFORM)
    print(f"{len(TREES)} trees")
    WHOLE = np.where(np.isnan(surface) | (down & np.isfinite(GROUND)), GROUND, surface)
    POINTS = shapely.get_coordinates(shapely.point_on_surface(FOOTPRINTS))
    TREE = shapely.STRtree(FOOTPRINTS)

    notice = (f"{MODEL_LICENCE}. Made from: ©Lantmäteriet (Byggnad Nedladdning, vektor; Laserdata Nedladdning, skog; "
              "Markhöjdmodell Nedladdning; Ortofoto Nedladdning), processed, CC BY 4.0")
    other = folder / "ortho" / "source.json"
    if other.exists():
        # The photo is somebody else's (scripts/fetch_wms.py): they are named for it.
        source = json.loads(other.read_text())
        notice = (notice.replace("; Ortofoto Nedladdning", "")
                  + f" | Aerial photo: {source['by']}, processed, {source['licence']}")
    shapes = OUT / args.area / "roofs.json"
    if shapes.exists():
        SHAPES = json.loads(shapes.read_text())
        if len(SHAPES) != len(FOOTPRINTS):
            sys.exit(f"{shapes.relative_to(REPO)} does not match buildings.geojson: run scripts/roofshapes.py again.")
        print(f"roof shapes from {shapes.relative_to(REPO)}")
    else:
        print("no roofs.json: roofs follow the laser cells as they are (scripts/roofshapes.py makes it)")
    # The photos themselves (scripts/facades.py), or on request facades
    # drawn from what was read in them (scripts/facade_read.py, a trial).
    facades = OUT / args.area / ("facades-drawn.npz" if args.drawn_facades else "facades.npz")
    if facades.exists() and not args.no_facades:
        with np.load(facades) as stored:
            table, pixels = stored["walls"], stored["pixels"]
            notice += " | " + str(stored["notice"])
        sizes = table[:, 7:9].astype(int)
        ends = np.concatenate([[0], np.cumsum(3 * sizes[:, 0] * sizes[:, 1])])
        FACADES = {
            "start": table[:, 1:3], "end": table[:, 3:5], "top": table[:, 5], "bottom": table[:, 6],
            "pictures": [pixels[ends[n]:ends[n + 1]].reshape(3, *sizes[n]) for n in range(len(table))],
        }
        for n, owner in enumerate(table[:, 0].astype(int)):
            FACADES_OF.setdefault(int(owner), []).append(n)
        for owner, own in FACADES_OF.items():
            typical = np.median([np.median(FACADES["pictures"][n].reshape(3, -1), axis=1) for n in own], axis=0)
            COLOUR_OF[owner] = tuple(int(v) for v in typical)
        print(f"{len(table)} walls have a picture, from out/{args.area}/{facades.name}")

    lean = OUT / args.area / "lean.json"
    if lean.exists():
        LEAN = np.array(json.loads(lean.read_text()))
        print(f"{int(LEAN.any(axis=1).sum())} roofs take their picture from where the aerial photo shows them, from out/{args.area}/lean.json")
    PHOTOS = []
    for tif in sorted((folder / "ortho").glob("*.tif")):
        with rasterio.open(tif) as src:
            PHOTOS.append((tif, transform_bounds(src.crs, CRS, *src.bounds)))

    west, north = TRANSFORM.c, TRANSFORM.f
    east, south = west + surface.shape[1] * CELL, north - surface.shape[0] * CELL
    if args.bbox:
        w, s, e, n = (float(v) for v in args.bbox.split(","))
        xs, ys = Transformer.from_crs(4326, CRS, always_xy=True).transform([w, w, e, e], [s, n, s, n])
        west, south, east, north = max(west, min(xs)), max(south, min(ys)), min(east, max(xs)), min(north, max(ys))
    BOUNDS = (np.floor(west / EDGE) * EDGE, np.floor(south / EDGE) * EDGE,
              np.ceil(east / EDGE) * EDGE, np.ceil(north / EDGE) * EDGE)

    TO_LONLAT = Transformer.from_crs(CRS, 4326, always_xy=True)
    lon, lat = TO_LONLAT.transform((west + east) / 2, (south + north) / 2)
    ORIGIN = ecef(np.array([lon]), np.array([lat]), np.array([0.0]))[0]
    rl, rp = np.radians(lon), np.radians(lat)
    # Columns: which way east, north and up point from the origin.
    AXES = np.array([
        [-np.sin(rl), -np.sin(rp) * np.cos(rl), np.cos(rp) * np.cos(rl)],
        [np.cos(rl), -np.sin(rp) * np.sin(rl), np.cos(rp) * np.sin(rl)],
        [0.0, np.cos(rp), np.sin(rp)],
    ])

    FOLDER = OUT / args.area / "tiles3d"
    if FOLDER.exists():
        shutil.rmtree(FOLDER)
    FOLDER.mkdir(parents=True)

    side = LEVELS[TOGETHER][0]
    corners = [
        (x, y)
        for x in np.arange(np.floor(BOUNDS[0] / side) * side, BOUNDS[2], side)
        for y in np.arange(np.floor(BOUNDS[1] / side) * side, BOUNDS[3], side)
    ]
    fork = multiprocessing.get_context("fork")
    with fork.Pool(min(8, os.cpu_count() or 1)) as pool:
        tops = {corner: tile for corner, tile in pool.map(side_by_side, corners, chunksize=1) if tile}
    # The coarser squares above them, each over the four it covers.
    for level in range(TOGETHER - 1, -1, -1):
        side = LEVELS[level][0]
        groups = {}
        for (x, y), tile in tops.items():
            groups.setdefault((np.floor(x / side) * side, np.floor(y / side) * side), []).append(tile)
        tops = {corner: square(level, *corner, children=inside) for corner, inside in groups.items()}
    tops = [tile for tile in tops.values() if tile]
    if not tops:
        sys.exit("Nothing to build in that area.")

    low = np.min([t["low"] for t in tops], axis=0)
    high = np.max([t["high"] for t in tops], axis=0)
    placement = np.eye(4)
    placement[:3, :3] = AXES
    placement[:3, 3] = ORIGIN
    (FOLDER / "tileset.json").write_text(json.dumps({
        "asset": {"version": "1.1", "generator": "open-skyline", "copyright": notice},
        "geometricError": ROOT_ERROR,
        "root": {
            "transform": [float(v) for v in placement.T.ravel()],
            "boundingVolume": {"box": box_of(low, high)},
            "geometricError": ROOT_ERROR,
            "refine": "REPLACE",
            "children": [entry(t) for t in tops],
        },
    }, ensure_ascii=False) + "\n")
    print(f"{sum(t['files'] for t in tops)} squares, {sum(t['bytes'] for t in tops) / 1e6:.0f} MB, "
          f"to {FOLDER.relative_to(REPO)}")


if __name__ == "__main__":
    main()
