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
  roofs   each footprint filled with triangles that follow the laser heights
          inside it. The photo is laid on it.
  walls   a straight drop along every edge of every footprint, from the roof
          down into the ground. One plain colour: no source here sees a wall.

3D Tiles is the open standard for large 3D models (OGC). The area is cut into
squares at three levels of detail, so a viewer fetches coarse squares far
away and fine ones close by. Each square is one glTF file (.glb) with its
piece of the photo inside. CesiumJS, deck.gl and three.js can all show it.

  level  square   grid   photo             houses
  0      1024 m   8 m    2 m per pixel     part of the ground, as in surface.py
  1       512 m   4 m    1 m per pixel     roofs and walls, outlines simplified
  2       256 m   2 m    0.5 m per pixel   roofs and walls
  3       128 m   1 m    0.2 m per pixel   roofs and walls

By default only levels 0 to 2 are built: a third of the size, and quick to
build and to load. --levels 4 adds the finest one.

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

License of the data: CC BY 4.0, ©Lantmäteriet (Byggnad Nedladdning, vektor;
Laserdata Nedladdning, skog; Markhöjdmodell Nedladdning; Ortofoto
Nedladdning). The model is a processed product and must say so where it is
shown.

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

import laspy
import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from shapely.geometry.polygon import orient

from surface import CELL, close_gaps, ground_under, highest_per_cell, read_footprints, roofs_and_rest

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

# Square side, grid step and photo pixel in metres, the error in metres a
# viewer may accept before it fetches the level below, and whether houses are
# built on their own or left as bumps in the ground. Coarsest first.
LEVELS = [
    (1024.0, 8.0, 2.0, 32.0, False),
    (512.0, 4.0, 1.0, 16.0, True),
    (256.0, 2.0, 0.5, 8.0, True),
    (128.0, 1.0, 0.2, 0.0, True),
]
ROOT_ERROR = 128.0
DEPTH = 3            # how many of the levels are built, set by --levels
WALL_COLOUR = [0.80, 0.77, 0.71, 1.0]
WALL_FOOT = 1.0      # metres a wall continues below the ground, so no gap shows on a slope
A, F = 6378137.0, 1 / 298.257223563  # the WGS84 ellipsoid

# Filled in by main() and read by the worker processes, which are forks of it.
ROOF = REST = WHOLE = GROUND = TRANSFORM = CRS = TO_LONLAT = ORIGIN = AXES = TREE = FOLDER = None
FOOTPRINTS = HEIGHTS = POINTS = PHOTOS = None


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
    """One house: its roof as corners and triangles, its walls as four-cornered faces."""
    roof_points, wall_points, wall_normals = [], [], []
    for polygon in polygons(FOOTPRINTS[index]):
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

        triangles = shapely.get_coordinates(
            shapely.get_parts(shapely.delaunay_triangles(shapely.multipoints(points)))
        ).reshape(-1, 4, 2)[:, :3]
        middle = triangles.mean(axis=1)
        triangles = triangles[shapely.contains_xy(polygon, middle[:, 0], middle[:, 1])].reshape(-1, 2)
        if len(triangles):
            # Each corner once, and the triangles as numbers into that list.
            corners, which = np.unique(triangles, axis=0, return_inverse=True)
            roof_points.append((np.column_stack([corners, top(corners)]), which.ravel()))

        for ring in [polygon.exterior, *polygon.interiors]:
            xy = shapely.get_coordinates(ring)
            a, b = xy[:-1], xy[1:]
            za, zb = top(a), top(b)
            ra, ca = cell_of(a[:, 0], a[:, 1])
            rb, cb = cell_of(b[:, 0], b[:, 1])
            ga, gb = GROUND[ra, ca] - WALL_FOOT, GROUND[rb, cb] - WALL_FOOT
            quads = np.stack([
                np.column_stack([a, za]), np.column_stack([b, zb]),
                np.column_stack([b, gb]), np.column_stack([a, ga]),
            ], axis=1)
            along = b - a
            length = np.maximum(np.hypot(along[:, 0], along[:, 1]), 1e-9)
            outward = np.column_stack([along[:, 1] / length, -along[:, 0] / length, np.zeros(len(a))])
            wall_points.append(quads.reshape(-1, 3))
            wall_normals.append(np.repeat(outward, 4, axis=0))
    return roof_points, wall_points, wall_normals


def photo(west, south, east, north, pixel):
    """The orthophoto over one square as a JPEG, or None where there is none."""
    size = int(round((east - west) / pixel))
    grid = from_origin(west, north, pixel, pixel)
    image = np.zeros((3, size, size), np.uint8)
    for path, (w, s, e, n) in PHOTOS:
        if e <= west or w >= east or n <= south or s >= north:
            continue
        with rasterio.open(path) as src, WarpedVRT(
            src, crs=CRS, transform=grid, width=size, height=size,
            resampling=Resampling.average if pixel > 0.3 else Resampling.bilinear,
        ) as vrt:
            part = vrt.read([1, 2, 3])
        image = np.where(image.any(axis=0), image, part)
    if not image.any():
        return None
    with MemoryFile() as memory:
        with memory.open(driver="JPEG", width=size, height=size, count=3, dtype="uint8", QUALITY=85) as out:
            out.write(image)
        return memory.read()


def glb(surface, uv, surface_index, walls, normals, wall_index, image):
    """
    One glTF file: the photographed surface and the plain walls. Positions are
    whole steps between the file's lowest and highest corner, 65535 each way.
    """
    chunks, views, accessors = [], [], []
    both = np.vstack([surface, walls]) if len(walls) else surface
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

    def positions(points):
        steps = np.zeros((len(points), 4), np.uint16)  # the fourth fills each corner out to eight bytes
        steps[:, :3] = np.rint((points - low) / scale)
        return add(steps, 5123, "VEC3", 34962, bounds=True, stride=8)

    def numbers(index, count):
        if count <= 65535:
            return add(index.astype(np.uint16), 5123, "SCALAR", 34963)
        return add(index.astype(np.uint32), 5125, "SCALAR", 34963)

    seen = {"KHR_materials_unlit": {}}
    materials = [{"doubleSided": True, "extensions": seen,
                  "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1}}]
    used = ["KHR_materials_unlit", "KHR_mesh_quantization"]
    document = {"asset": {"version": "2.0", "generator": "open-skyline",
                          "copyright": "©Lantmäteriet, processed, CC BY 4.0"},
                "extensionsUsed": used, "extensionsRequired": ["KHR_mesh_quantization"]}
    primitives = [{
        "attributes": {
            "POSITION": positions(surface),
            "TEXCOORD_0": add(np.rint(np.clip(uv, 0, 1) * 65535).astype(np.uint16), 5123, "VEC2", 34962,
                              normalized=True, stride=4),
        },
        "indices": numbers(surface_index, len(surface)),
        "material": 0,
    }]
    if len(walls):
        materials.append({"doubleSided": True, "pbrMetallicRoughness": {
            "baseColorFactor": WALL_COLOUR, "metallicFactor": 0, "roughnessFactor": 1}})
        facing = np.zeros((len(normals), 4), np.int8)
        facing[:, :3] = np.rint(normals * 127)
        primitives.append({
            "attributes": {
                "POSITION": positions(walls),
                "NORMAL": add(facing, 5120, "VEC3", 34962, normalized=True, stride=4),
            },
            "indices": numbers(wall_index, len(walls)),
            "material": 1,
        })
    if image:
        offset = sum(len(c) for c in chunks)
        chunks.append(image + b"\0" * (-len(image) % 4))
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(image)})
        document["images"] = [{"bufferView": len(views) - 1, "mimeType": "image/jpeg"}]
        document["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        document["textures"] = [{"source": 0, "sampler": 0}]
        materials[0]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    else:
        materials[0]["pbrMetallicRoughness"]["baseColorFactor"] = [0.45, 0.5, 0.42, 1.0]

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


def square(level, west, south):
    """One square of the model and all finer squares inside it, as a tileset entry."""
    side, step, pixel, error, houses = LEVELS[level]
    if level + 1 == DEPTH:
        error = 0.0  # nothing finer to fetch
    east, north = west + side, south + side

    xs = np.arange(west, east + step / 2, step)
    ys = np.arange(south, north + step / 2, step)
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

    wall_points, wall_normals = [], []
    box = shapely.box(west, south, east, north)
    for i in (TREE.query(box) if houses else []):
        # A house belongs to the square its inner point is in, whole.
        if not (west <= POINTS[i, 0] < east and south <= POINTS[i, 1] < north):
            continue
        roofs, walls, normals = building(i, step)
        for roof, which in roofs:
            points.append(roof)
            index.append(which + count)
            count += len(roof)
        wall_points += walls
        wall_normals += normals

    points = np.vstack(points)
    uv = np.column_stack([(points[:, 0] - west) / side, (north - points[:, 1]) / side]).astype(np.float32)
    surface = local(points[:, 0], points[:, 1], points[:, 2])
    everything = [surface]
    if wall_points:
        walls = np.vstack(wall_points)
        normals = np.vstack(wall_normals)
        walls = local(walls[:, 0], walls[:, 1], walls[:, 2])
        quad = np.arange(0, len(walls), 4)[:, None]
        wall_index = (quad + np.array([0, 1, 2, 0, 2, 3])[None, :]).ravel()
        everything.append(walls)
    else:
        walls, normals, wall_index = np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)

    name = f"{level}/{int(west)}_{int(south)}.glb"
    target = FOLDER / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(glb(
        y_up(surface), uv, np.concatenate(index),
        y_up(walls), y_up(normals), wall_index,
        photo(west, south, east, north, pixel),
    ))

    everything = np.vstack(everything)
    low, high = everything.min(axis=0), everything.max(axis=0)
    children = []
    if level + 1 < DEPTH:
        half = side / 2
        for dx in (0, half):
            for dy in (0, half):
                child = square(level + 1, west + dx, south + dy)
                if child:
                    children.append(child)
                    low = np.minimum(low, child["low"])
                    high = np.maximum(high, child["high"])
    return {"uri": name, "error": error, "low": low, "high": high, "children": children,
            "bytes": target.stat().st_size + sum(c["bytes"] for c in children),
            "files": 1 + sum(c["files"] for c in children)}


def top_square(corner):
    return square(0, *corner)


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
    global ROOF, REST, WHOLE, GROUND, TRANSFORM, CRS, TO_LONLAT, ORIGIN, AXES, TREE, FOLDER
    global FOOTPRINTS, HEIGHTS, POINTS, PHOTOS, DEPTH
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", help="west,south,east,north in WGS84: build only this part of the area")
    p.add_argument("--levels", type=int, default=DEPTH, choices=range(1, len(LEVELS) + 1),
                   help="how many levels of detail to build: 3 is quick, 4 is sharpest")
    args = p.parse_args()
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
    ROOF, REST = roofs_and_rest(surface, TRANSFORM, GROUND, FOOTPRINTS)
    WHOLE = np.where(np.isnan(surface), GROUND, surface)
    POINTS = shapely.get_coordinates(shapely.point_on_surface(FOOTPRINTS))
    TREE = shapely.STRtree(FOOTPRINTS)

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

    side = LEVELS[0][0]
    corners = [
        (x, y)
        for x in np.arange(np.floor(west / side) * side, east, side)
        for y in np.arange(np.floor(south / side) * side, north, side)
    ]
    fork = multiprocessing.get_context("fork")
    with fork.Pool(min(8, os.cpu_count() or 1)) as pool:
        tops = [t for t in pool.map(top_square, corners, chunksize=1) if t]
    if not tops:
        sys.exit("Nothing to build in that area.")

    low = np.min([t["low"] for t in tops], axis=0)
    high = np.max([t["high"] for t in tops], axis=0)
    placement = np.eye(4)
    placement[:3, :3] = AXES
    placement[:3, 3] = ORIGIN
    (FOLDER / "tileset.json").write_text(json.dumps({
        "asset": {"version": "1.1", "generator": "open-skyline", "copyright":
                  "©Lantmäteriet (Byggnad Nedladdning, vektor; Laserdata Nedladdning, skog; "
                  "Markhöjdmodell Nedladdning; Ortofoto Nedladdning), processed, CC BY 4.0"},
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
