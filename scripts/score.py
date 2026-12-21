#!/usr/bin/env python3
"""
How much the model looks like the street: one number, from photos it was
not built from.

Mapillary reads every photo it has and says, pixel by pixel, what it shows:
house, sky, tree, road. It also says where each photo was taken from and
which way the camera looked. So the model can be looked at from that same
spot, in that same direction, and asked the same question. The share of
pixels where the two agree is the score: 1 is a model the street photos
cannot tell from the street.

  1. The photos: one in five of Mapillary's in the area, chosen by their
     number, and never used for a facade (facades.held_out). The model is
     not built from what it is measured by.
  2. What each photo shows: Mapillary's reading of it, kept as a small
     picture of four kinds: house, sky, ground (road, pavement, grass) and
     tree. Cars, people, signs and the rest are not counted.
  3. What the model shows: from the photo's spot, a line is followed out
     in each direction until it meets a wall or a roof (house), something
     standing on the ground outside the houses (tree), the ground, or
     nothing (sky). The model is the one scripts/mesh.py builds: roofs by
     their fitted shapes (out/<area>/roofs.json), walls where
     scripts/wallfit.py puts them, the trees as surface.rounded() makes
     them, all with the settings being tried.
  4. The share of the counted pixels where the two say the same.

Lines are followed every degree, in steps of 0.2 m.

What the laser gives (the highest hit per cell, the ground, what the laser
went through) is read once per area and kept in out/<area>/score-cache.npz.

Input:  out/<area>/buildings.geojson, roofs.json, wallcheck.json (if any),
        the laser and ground model files, and a Mapillary token as for
        scripts/facades.py. Mapillary's readings are kept in
        data/<area>/panoramax/<id>.kinds.png.
Output: on the screen, and as a dictionary for scripts/loop.py.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -e MAPILLARY_TOKEN_FILE=/run/mly \\
      -v ~/.mapillary_token:/run/mly:ro -v "$PWD":/repo open-skyline \\
      python scripts/score.py --area goteborg --bbox 11.900,57.686,11.934,57.701
"""
import argparse
import base64
import json
import multiprocessing
import os
import sys
import urllib.request
import zlib
from pathlib import Path

import cv2
import laspy
import numpy as np
import shapely
from pyproj import Proj, Transformer
from rasterio.features import rasterize
from rasterio.transform import Affine
from shapely.geometry.polygon import orient

import surface
from facades import AGENT, CAMERA_HEIGHT, MAPILLARY_THINGS, held_out, in_frame, mapillary_photos, mapillary_token, outlines
from mesh import polygons
from roofshapes import Outline, height, raised
from settings import load, take_on
from wallfit import Walls

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

MOST = 600             # photos measured by, at most, per area
LABEL_PIXELS = 512     # across Mapillary's reading of a photo, as kept
FINE = 0.25            # metres per cell where walls are drawn into the model's map
ROOF_CELL = 0.5        # metres per cell where the roofs' heights are worked out
STEP = 0.2             # metres between the spots a line is looked at
FAR = 80.0             # metres: further than this a line meets nothing
NEAR = 3.0             # metres: closer than this a line is not looked at (the car the camera is on)
DEGREE = 1.0           # degrees between lines
EAVES = 0.6            # metres: how thick a roof is where it reaches past its walls
STANDING = 2.0         # metres above the ground: a tree, and a photo taken under it is not used
MARGIN = 100.0         # metres from the area's edge within which photos are not used
AROUND = 200.0         # metres of the laser's model kept round the area
HOUSE, SKYWARD, GROUND, TREE = 1, 2, 3, 4
KIND_NAMES = {HOUSE: "house", SKYWARD: "sky", GROUND: "ground", TREE: "tree"}
# Mapillary's names for the four kinds, the later drawn over the earlier.
KINDS = [
    (GROUND, ("construction--flat--", "nature--terrain", "nature--sand", "marking--")),
    (TREE, ("nature--vegetation",)),
    (HOUSE, ("construction--structure--building",)),
    (SKYWARD, ("nature--sky",)),
]


def kinds_seen(photo, folder, token):
    """Mapillary's reading of a photo, kept: house, sky, ground, tree, 0 anything else; None without a house in it."""
    path = folder / f"{photo['id']}.kinds.png"
    if not path.exists():
        request = urllib.request.Request(f"{MAPILLARY_THINGS.format(photo['id'][1:])}?fields=value,geometry",
                                         headers={"User-Agent": AGENT, "Authorization": f"OAuth {token}"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                things = json.loads(response.read())["data"]
        except OSError:
            return None
        width, high = photo.get("size") or (4, 3)
        seen = np.zeros((max(int(LABEL_PIXELS * high / width), 1), LABEL_PIXELS), np.uint8)
        for code, names in KINDS:
            for thing in things:
                if thing["value"].startswith(names):
                    for rings in outlines(base64.b64decode(thing["geometry"])):
                        cv2.fillPoly(seen, [np.round(ring * [seen.shape[1], seen.shape[0]]).astype(np.int32) for ring in rings], code)
        path.write_bytes(cv2.imencode(".png", seen if things else seen[:1, :1])[1].tobytes())
    seen = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return seen if seen.size > 1 and (seen == HOUSE).any() else None


def laser(area, box, crs):
    """What the laser gives round the area, on scripts/mesh.py's grid: read once and kept."""
    cache = OUT / area / "score-cache.npz"
    if cache.exists():
        with np.load(cache) as kept:
            if tuple(kept["box"]) == tuple(box):
                return kept["highest"], kept["ground"], kept["down"], kept["through"], Affine(*kept["transform"])
    folder = SOURCE / area
    tiles = sorted((folder / "laser").glob("*.laz"))
    tifs = sorted((folder / "ground").glob("*.tif"))
    highest, transform = surface.highest_per_cell(tiles)
    highest = surface.close_gaps(highest)
    ground = surface.ground_under(tifs, crs, transform, highest.shape)
    down = surface.put_down(tiles, transform, ground)
    through = surface.seen_through(tiles, transform, highest.shape)
    # Only round the area: the rest is never looked at.
    c0 = max(int((box[0] - AROUND - transform.c) / transform.a), 0)
    r0 = max(int((transform.f - box[3] - AROUND) / -transform.e), 0)
    c1 = min(int((box[2] + AROUND - transform.c) / transform.a) + 1, highest.shape[1])
    r1 = min(int((transform.f - box[1] + AROUND) / -transform.e) + 1, highest.shape[0])
    cut = (slice(r0, r1), slice(c0, c1))
    transform = transform * Affine.translation(c0, r0)
    highest, ground, down, through = highest[cut], ground[cut], down[cut], through[cut]
    np.savez_compressed(cache, highest=highest, ground=ground, down=down, through=through,
                        transform=np.array(transform)[:6], box=np.array(box))
    return highest, ground, down, through, transform


# Filled in before the worker processes are forked: they work out the roofs.
JOB = {}


def roof_part(job):
    """The heights of one part of one building's roof, as scripts/mesh.py builds it, on the fine roof cells."""
    i, k = job
    polygon = JOB["polygons"][i][k]
    west, south, east, north = polygon.bounds
    t = JOB["roof_grid"]
    c0, c1 = int((west - t.c) / ROOF_CELL), int((east - t.c) / ROOF_CELL) + 1
    r0, r1 = int((t.f - north) / ROOF_CELL), int((t.f - south) / ROOF_CELL) + 1
    cols, rows = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    x, y = t.c + (cols.ravel() + 0.5) * ROOF_CELL, t.f - (rows.ravel() + 0.5) * ROOF_CELL
    inside = shapely.contains_xy(polygon, x, y)
    if not inside.any():
        return None
    xy = np.column_stack([x[inside], y[inside]])
    g = JOB["grid"]
    r = np.clip(((g.f - xy[:, 1]) / -g.e).astype(int), 0, JOB["roof"].shape[0] - 1)
    c = np.clip(((xy[:, 0] - g.c) / g.a).astype(int), 0, JOB["roof"].shape[1] - 1)
    measured = JOB["roof"][r, c]
    flat = float(np.nanmedian(JOB["ground"][r, c])) + JOB["heights"][i]
    z = np.where(np.isfinite(measured), measured, flat) if np.isfinite(measured).any() else np.full(len(xy), flat)
    shapes = JOB["shapes"]
    shape = shapes[i][k] if shapes and k < len(shapes[i]) else None
    if shape:
        if shape["type"] == "levels":
            steps = np.array(shape["heights"])
            z = raised(shape, xy, steps[np.abs(z[:, None] - steps[None, :]).argmin(axis=1)])
        else:
            z = height(shape, Outline(polygon), xy)
    return rows.ravel()[inside], cols.ravel()[inside], z.astype(np.float32)


class Model:
    """The model as the lines see it: roofs, walls, trees and the ground, for one area."""

    def __init__(self, area, bbox, crs="EPSG:3006"):
        out = OUT / area
        self.area, self.crs = area, crs
        to_grid = Transformer.from_crs(4326, crs, always_xy=True)
        xs, ys = to_grid.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
        self.box = (min(xs), min(ys), max(xs), max(ys))
        self.highest, ground, self.down, self.through, self.grid = laser(area, self.box, crs)
        self.ground = np.where(np.isfinite(ground), ground, np.nanmedian(ground)).astype(np.float32)
        self.raw_ground = ground
        footprints, properties = surface.read_footprints(out / "buildings.geojson", crs)
        self.footprints = footprints
        self.heights = [float(q["height"]) for q in properties]
        self.keep = np.nonzero(shapely.intersects(footprints, shapely.box(*self.box).buffer(AROUND / 2)))[0]
        self.shapes_file = out / "roofs.json"
        measured = out / "wallcheck.json"
        self.measured = json.loads(measured.read_text()) if measured.exists() else []
        self.turn = Proj(crs).get_factors((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2).meridian_convergence
        g = self.grid
        north, west = g.f, g.c
        self.fine = Affine(FINE, 0, west, 0, -FINE, north)
        self.fine_shape = (int(self.highest.shape[0] * g.a / FINE), int(self.highest.shape[1] * g.a / FINE))
        self.roof_grid = Affine(ROOF_CELL, 0, west, 0, -ROOF_CELL, north)
        self.roof_shape = (int(self.highest.shape[0] * g.a / ROOF_CELL), int(self.highest.shape[1] * g.a / ROOF_CELL))
        self.under_roof = self._draw(footprints[self.keep], self.fine_shape, self.fine)
        self.built = {}

    @staticmethod
    def _draw(shapes, shape, transform):
        return rasterize([(s, 1) for s in shapes if not s.is_empty], out_shape=shape, transform=transform,
                         dtype="uint8").astype(bool) if len(shapes) else np.zeros(shape, bool)

    def build(self, trial):
        """The model with these settings: what the lines meet. Parts not changed since the last build are kept."""
        ground_settings = json.dumps(trial.get("ground", {}), sort_keys=True)
        if self.built.get("ground") != ground_settings:
            saved = {name: getattr(surface, name) for name in trial.get("ground", {})}
            take_on(trial.get("ground"), surface)
            try:
                roof, rest = surface.roofs_and_rest(self.highest, self.grid, self.raw_ground, self.footprints[self.keep], self.down)
                rest = surface.rounded(rest, self.raw_ground, self.through)
            finally:
                take_on(saved, surface)
            self.rest = np.where(np.isfinite(rest), rest, self.ground).astype(np.float32)
            self.roof_laser = roof
            self.built["ground"] = ground_settings
            self.built.pop("roofs", None)
        shapes_file = str(trial.get("roofs_file") or self.shapes_file)
        if self.built.get("roofs") != shapes_file:
            self.roofs = self._roofs(json.loads(Path(shapes_file).read_text()) if Path(shapes_file).exists() else None)
            self.built["roofs"] = shapes_file
        walls = json.dumps(trial.get("walls", {}), sort_keys=True)
        if self.built.get("walls") != walls:
            self.walls = self._walls(trial.get("walls", {}))
            self.built["walls"] = walls

    def _roofs(self, shapes):
        """Each roof's height on the fine roof cells, as built; roofs reach 2 m past their footprint for walls moved out."""
        near = set(self.keep.tolist())
        JOB.update(polygons=[polygons(self.footprints[i]) if i in near else [] for i in range(len(self.footprints))],
                   roof_grid=self.roof_grid, grid=self.grid, roof=self.roof_laser, ground=self.ground,
                   heights=self.heights, shapes=shapes)
        jobs = [(i, k) for i in self.keep for k in range(len(JOB["polygons"][i]))]
        top = np.full(self.roof_shape, -1e4, np.float32)
        with multiprocessing.get_context("fork").Pool(min(8, os.cpu_count() or 1)) as pool:
            for found in pool.imap_unordered(roof_part, jobs, chunksize=50):
                if found is not None:
                    rows, cols, z = found
                    ok = (rows >= 0) & (rows < top.shape[0]) & (cols >= 0) & (cols < top.shape[1])
                    np.maximum.at(top, (rows[ok], cols[ok]), z[ok])
        return np.maximum(top, cv2.dilate(top, np.ones((9, 9), np.uint8)))

    def _walls(self, settings):
        moves = Walls(self.footprints, self.measured, settings)
        if not moves.moving:
            return self.under_roof
        moved = []
        for i in self.keep:
            for polygon in polygons(self.footprints[i]):
                polygon = orient(polygon, 1.0)
                rings = [moves.ring(i, shapely.get_coordinates(r)) for r in [polygon.exterior, *polygon.interiors]]
                shape = shapely.make_valid(shapely.Polygon(rings[0], rings[1:]))
                if not shape.is_empty:
                    moved.append(shape)
        return self._draw(moved, self.fine_shape, self.fine)

    def cell(self, x, y):
        g = self.grid
        return (np.clip(((g.f - y) / -g.e).astype(np.int32), 0, self.highest.shape[0] - 1),
                np.clip(((x - g.c) / g.a).astype(np.int32), 0, self.highest.shape[1] - 1))

    def look(self, x, y, eye, bearing, rise):
        """What the model shows along lines from (x, y, eye): a kind for each. Bearings from the grid's north, in degrees."""
        reach = np.arange(NEAR, FAR, STEP, dtype=np.float32)
        b, r = np.radians(bearing).astype(np.float32), np.radians(rise).astype(np.float32)
        flat = np.cos(r)[:, None] * reach[None, :]
        px = x + np.sin(b)[:, None] * flat
        py = y + np.cos(b)[:, None] * flat
        pz = eye + np.sin(r)[:, None] * reach[None, :]
        row, col = self.cell(px, py)
        frow = np.clip(((self.fine.f - py) / FINE).astype(np.int32), 0, self.fine_shape[0] - 1)
        fcol = np.clip(((px - self.fine.c) / FINE).astype(np.int32), 0, self.fine_shape[1] - 1)
        rrow = np.clip(((self.roof_grid.f - py) / ROOF_CELL).astype(np.int32), 0, self.roof_shape[0] - 1)
        rcol = np.clip(((px - self.roof_grid.c) / ROOF_CELL).astype(np.int32), 0, self.roof_shape[1] - 1)
        top = self.roofs[rrow, rcol]
        wall = self.walls[frow, fcol]
        under = self.under_roof[frow, fcol]
        house = (wall & (pz <= top)) | (under & ~wall & (pz <= top) & (pz >= top - EAVES))
        ground = self.ground[row, col]
        rest = self.rest[row, col]
        outside = ~wall & ~under
        tree = outside & (pz <= rest) & (rest - ground > STANDING)
        low = pz <= np.where(outside, np.maximum(rest, ground), ground)
        kind = np.where(house, HOUSE, np.where(tree, TREE, np.where(low, GROUND, 0)))
        hit = kind > 0
        first = hit.argmax(axis=1)
        seen = kind[np.arange(len(first)), first]
        return np.where(hit.any(axis=1), seen, SKYWARD).astype(np.uint8)


def photo_directions(photo, seen, turn):
    """The directions to look in for a photo, and the pixel of its reading each one lands on."""
    high, across = seen.shape
    if photo["lens"]:
        bearing, rise = np.meshgrid(photo["azimuth"] + np.arange(-75, 75, DEGREE), np.arange(-30, 70, DEGREE))
        bearing, rise = bearing.ravel(), rise.ravel()
        u, v, inside = in_frame(photo["lens"], photo["azimuth"], bearing, rise, high, across)
    else:
        bearing, rise = np.meshgrid(photo["azimuth"] + np.arange(-180, 180, DEGREE), np.arange(-30, 70, DEGREE))
        bearing, rise = bearing.ravel(), rise.ravel()
        off = (bearing - photo["azimuth"] + 180) % 360 - 180
        u = np.clip(((off / 360 + 0.5) * across).astype(int), 0, across - 1)
        v = np.clip(((0.5 - rise / 180) * high).astype(int), 0, high - 1)
        inside = np.ones(len(u), bool)
    return bearing[inside] - turn, rise[inside], seen[v[inside], u[inside]]


class Bench:
    """One area's photos and model, ready to measure any settings by."""

    def __init__(self, area, bbox, most=MOST, quiet=False):
        self.model = Model(area, bbox)
        token = mapillary_token()
        if not token:
            sys.exit("No Mapillary token: put one in ~/.mapillary_token, or name its file in MAPILLARY_TOKEN_FILE.")
        folder = SOURCE / area / "panoramax"
        folder.mkdir(parents=True, exist_ok=True)
        listed = OUT / area / "score-photos.json"
        if listed.exists():
            photos = json.loads(listed.read_text())
        else:
            photos = [q for q in mapillary_photos(bbox, None, token) if held_out(q)]
            listed.write_text(json.dumps(photos))
        to_grid = Transformer.from_crs(4326, self.model.crs, always_xy=True)
        west, south, east, north = self.model.box
        m = self.model
        laser_inside = self.model._draw(m.footprints[m.keep], m.highest.shape, m.grid)
        self.views = []
        for q in sorted(photos, key=lambda q: zlib.crc32(q["id"][::-1].encode())):
            if len(self.views) >= most:
                break
            x, y = to_grid.transform(q["lon"], q["lat"])
            if not (west + MARGIN < x < east - MARGIN and south + MARGIN < y < north - MARGIN):
                continue
            r, c = m.cell(np.array(x), np.array(y))
            if laser_inside[r, c] or m.highest[r, c] - m.ground[r, c] > STANDING:
                continue   # inside a house, or under a bridge or a crown: its place is wrong, or nothing shows from there
            seen = kinds_seen(q, folder, token)
            if seen is None:
                continue
            bearing, rise, photo_says = photo_directions(q, seen, m.turn)
            counted = photo_says > 0
            self.views.append((q["id"], x, y, float(m.ground[r, c]) + CAMERA_HEIGHT,
                               bearing[counted], rise[counted], photo_says[counted]))
        if not quiet:
            print(f"{area}: {len(self.views)} held-out photos with Mapillary's reading of them", flush=True)

    def measure(self, trial):
        """The share of pixels where the model and the photos show the same kind, all told, per kind and per photo."""
        self.model.build(trial)
        agree, counted, each = 0, 0, {}
        by_kind = np.zeros((5, 5), np.int64)
        for name, x, y, eye, bearing, rise, photo_says in self.views:
            model_says = self.model.look(x, y, eye, bearing, rise)
            same = int((photo_says == model_says).sum())
            agree += same
            counted += len(photo_says)
            each[name] = (same, len(photo_says))
            np.add.at(by_kind, (photo_says, model_says), 1)
        # Of the pixels the photos show as each kind, the share the model shows as that kind too.
        kinds = {KIND_NAMES[k]: round(float(by_kind[k, k] / max(by_kind[k].sum(), 1)), 4) for k in KIND_NAMES}
        return {"agree": agree / max(counted, 1), "pixels": counted, "photos": len(self.views), "kinds": kinds, "each": each}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", required=True, help="west,south,east,north in WGS84")
    p.add_argument("--most", type=int, default=MOST)
    args = p.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]
    trial = load()
    trial.pop("areas", None)
    bench = Bench(args.area, bbox, args.most)
    result = bench.measure(trial)
    print(f"{args.area}: model and photos agree on {result['agree']:.4f} of {result['pixels']} pixels, "
          f"{result['photos']} photos; per kind {result['kinds']}")


if __name__ == "__main__":
    main()
