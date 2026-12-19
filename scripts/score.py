#!/usr/bin/env python3
"""
How much the model looks like the street: one number, from photos it was
not built from.

Mapillary reads every photo it has and says, pixel by pixel, what it shows:
house, sky, tree, road. It also says where each photo was taken from and
which way the camera looked. So the model can be looked at from that same
spot, in that same direction, and asked the same question: house or sky?
Where both answer, they should agree. The share of pixels where they do is
the score: 1 is a model the street photos cannot tell from the street.

  1. The photos: one in five of Mapillary's in the area, chosen by their
     number, and never used for a facade (scripts/facades.py leaves them
     out). The model is not built from what it is measured by.
  2. What each photo shows: Mapillary's reading of it, kept as a small
     picture: house, sky, or anything else.
  3. What the model shows: from the photo's spot, a line is followed out
     in each direction until it meets a wall or a roof (house), the ground
     (anything else), or nothing (sky). Trees are looked through: a pixel
     the photo shows a tree in is not counted. The roofs are the
     laser's; the walls are where scripts/wallfit.py puts them.
  4. Pixels that only one of the two calls house or sky (a tree, a car)
     are left out: neither the photo nor the model can say there.

Lines are followed every degree, in steps of 0.2 m: a wall moved by a few
decimetres changes where the house ends in the picture by a pixel or two,
on hundreds of photos.

Input:  out/<area>/buildings.geojson, surface.tif, wallcheck.json (if any),
        the ground model, and a Mapillary token as for scripts/facades.py.
        Mapillary's readings are kept in data/<area>/panoramax/<id>.labels.png.
Output: on the screen, and as a dictionary for scripts/loop.py.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -e MAPILLARY_TOKEN_FILE=/run/mly \\
      -v ~/.mapillary_token:/run/mly:ro -v "$PWD":/repo open-skyline \\
      python scripts/score.py --area goteborg --bbox 11.900,57.686,11.934,57.701 --set inset=0.3
"""
import argparse
import base64
import json
import sys
import urllib.request
import zlib
from pathlib import Path

import cv2
import numpy as np
import rasterio
import rasterio.windows
import shapely
from pyproj import Proj, Transformer
from rasterio.features import rasterize

from facades import AGENT, CAMERA_HEIGHT, MAPILLARY_HOUSE, held_out, MAPILLARY_THINGS, in_frame, mapillary_photos, mapillary_token, outlines
from mesh import polygons
from shapely.geometry.polygon import orient
from surface import ground_under, read_footprints
from wallfit import Walls, params

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

MOST = 600             # photos measured by, at most, per area
SKY = "nature--sky"
LABEL_PIXELS = 512     # across Mapillary's reading of a photo, as kept
FINE = 0.25            # metres per cell where walls are drawn into the model's map
STEP = 0.2             # metres between the spots a line is looked at
FAR = 80.0             # metres: further than this a line meets nothing
NEAR = 3.0             # metres: closer than this a line is not looked at (the car the camera is on)
DEGREE = 1.0           # degrees between lines
EAVES = 0.6            # metres: how thick a roof is where it reaches past its walls
STANDING = 2.0         # metres above the ground: a photo taken under anything taller is not used
MARGIN = 100.0         # metres from the area's edge within which photos are not used
HOUSE, SKYWARD, OTHER = 1, 2, 3


def labels(photo, folder, token):
    """Mapillary's reading of a photo, kept: 1 house, 2 sky, 0 anything else; None if it has none."""
    path = folder / f"{photo['id']}.labels.png"
    if not path.exists():
        request = urllib.request.Request(f"{MAPILLARY_THINGS.format(photo['id'][1:])}?fields=value,geometry",
                                         headers={"User-Agent": AGENT, "Authorization": f"OAuth {token}"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                things = json.loads(response.read())["data"]
        except OSError:
            return None
        width, height = photo.get("size") or (4, 3)
        seen = np.zeros((max(int(LABEL_PIXELS * height / width), 1), LABEL_PIXELS), np.uint8)
        for value, code in ((SKY, SKYWARD), (MAPILLARY_HOUSE, HOUSE)):
            for thing in things:
                if thing["value"] == value:
                    for rings in outlines(base64.b64decode(thing["geometry"])):
                        cv2.fillPoly(seen, [np.round(ring * [seen.shape[1], seen.shape[0]]).astype(np.int32) for ring in rings], code)
        path.write_bytes(cv2.imencode(".png", seen if things else seen[:1, :1])[1].tobytes())
    seen = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return seen if seen.size > 1 and (seen == HOUSE).any() else None


class Model:
    """The model as the lines see it: the laser's surface, the ground, and where the walls stand."""

    def __init__(self, area, bbox, crs="EPSG:3006"):
        out = OUT / area
        self.crs = crs
        to_grid = Transformer.from_crs(4326, crs, always_xy=True)
        xs, ys = to_grid.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
        self.box = (min(xs), min(ys), max(xs), max(ys))
        with rasterio.open(out / "surface.tif") as src:
            window = rasterio.windows.from_bounds(*self.box, src.transform).round_offsets().round_lengths()
            self.surface = src.read(1, window=window).astype(np.float32)
            self.grid = src.window_transform(window)
        tifs = sorted((SOURCE / area / "ground").glob("*.tif"))
        self.ground = ground_under(tifs, crs, self.grid, self.surface.shape)
        self.ground = np.where(np.isfinite(self.ground), self.ground, np.nanmedian(self.ground))
        self.surface = np.where(np.isfinite(self.surface), self.surface, self.ground)
        self.footprints, _ = read_footprints(out / "buildings.geojson", crs)
        inside = shapely.intersects(self.footprints, shapely.box(*self.box))
        self.keep = np.nonzero(inside)[0]
        # Roof heights reach 2 m past each footprint: a wall moved out still finds its roof.
        self.inside = self._draw(self.footprints[self.keep], self.surface.shape, self.grid)
        roof = np.where(self.inside, self.surface, -1e4)
        self.roof = np.maximum(roof, cv2.dilate(roof, np.ones((9, 9), np.uint8)))
        self.fine = rasterio.Affine(FINE, 0, self.grid.c, 0, -FINE, self.grid.f)
        self.fine_shape = (int(self.surface.shape[0] * self.grid.a / FINE), int(self.surface.shape[1] * self.grid.a / FINE))
        self.under_roof = self._draw(self.footprints[self.keep], self.fine_shape, self.fine)
        measured = out / "wallcheck.json"
        self.measured = json.loads(measured.read_text()) if measured.exists() else []
        self.turn = Proj(crs).get_factors((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2).meridian_convergence

    @staticmethod
    def _draw(shapes, shape, transform):
        return rasterize([(s, 1) for s in shapes if not s.is_empty], out_shape=shape, transform=transform,
                         dtype="uint8").astype(bool) if len(shapes) else np.zeros(shape, bool)

    def walls(self, settings):
        """Where the walls stand with these settings, on the fine map."""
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

    def look(self, walls, x, y, eye, bearing, rise):
        """
        What the model shows along lines from (x, y, eye): HOUSE, SKYWARD or
        OTHER for each. Bearings from the grid's north, in degrees.
        """
        reach = np.arange(NEAR, FAR, STEP, dtype=np.float32)
        b, r = np.radians(bearing).astype(np.float32), np.radians(rise).astype(np.float32)
        flat = np.cos(r)[:, None] * reach[None, :]
        px = x + np.sin(b)[:, None] * flat
        py = y + np.cos(b)[:, None] * flat
        pz = eye + np.sin(r)[:, None] * reach[None, :]
        row = np.clip(((self.grid.f - py) / self.grid.a).astype(np.int32), 0, self.surface.shape[0] - 1)
        col = np.clip(((px - self.grid.c) / self.grid.a).astype(np.int32), 0, self.surface.shape[1] - 1)
        frow = np.clip(((self.fine.f - py) / FINE).astype(np.int32), 0, self.fine_shape[0] - 1)
        fcol = np.clip(((px - self.fine.c) / FINE).astype(np.int32), 0, self.fine_shape[1] - 1)
        top = self.roof[row, col]
        wall = walls[frow, fcol]
        eaves = self.under_roof[frow, fcol] & ~wall
        house = (wall & (pz <= top)) | (eaves & (pz <= top) & (pz >= top - EAVES))
        # Trees are looked through: the laser's crowns are rounded, the photos' leaves let the
        # houses behind show, and a pixel of tree is left out of the count anyway.
        other = pz <= self.ground[row, col]
        hit = house | other
        first = hit.argmax(axis=1)
        any_hit = hit.any(axis=1)
        seen = np.where(house[np.arange(len(first)), first], HOUSE, OTHER)
        return np.where(any_hit, seen, SKYWARD).astype(np.uint8)


def photo_directions(photo, labels_seen, turn):
    """The directions to look in for a photo, and the pixel of its reading each one lands on."""
    high, across = labels_seen.shape
    if photo["lens"]:
        bearing, rise = np.meshgrid(photo["azimuth"] + np.arange(-75, 75, DEGREE), np.arange(-15, 70, DEGREE))
        bearing, rise = bearing.ravel(), rise.ravel()
        u, v, inside = in_frame(photo["lens"], photo["azimuth"], bearing, rise, high, across)
    else:
        bearing, rise = np.meshgrid(photo["azimuth"] + np.arange(-180, 180, DEGREE), np.arange(-15, 70, DEGREE))
        bearing, rise = bearing.ravel(), rise.ravel()
        off = (bearing - photo["azimuth"] + 180) % 360 - 180
        u = np.clip(((off / 360 + 0.5) * across).astype(int), 0, across - 1)
        v = np.clip(((0.5 - rise / 180) * high).astype(int), 0, high - 1)
        inside = np.ones(len(u), bool)
    return bearing[inside] - turn, rise[inside], labels_seen[v[inside], u[inside]]


class Bench:
    """One area's photos and model, ready to measure any setting of the walls by."""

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
        self.views = []
        for q in sorted(photos, key=lambda q: zlib.crc32(q["id"][::-1].encode())):
            if len(self.views) >= most:
                break
            x, y = to_grid.transform(q["lon"], q["lat"])
            if not (west + MARGIN < x < east - MARGIN and south + MARGIN < y < north - MARGIN):
                continue
            seen = labels(q, folder, token)
            if seen is None:
                continue
            r = int((self.model.grid.f - y) / self.model.grid.a)
            c = int((x - self.model.grid.c) / self.model.grid.a)
            if self.model.inside[r, c] or self.model.surface[r, c] - self.model.ground[r, c] > STANDING:
                continue   # inside a house, or under a bridge or a crown: nothing to see from there
            bearing, rise, photo_says = photo_directions(q, seen, self.model.turn)
            self.views.append((q["id"], x, y, float(self.model.ground[r, c]) + CAMERA_HEIGHT, bearing, rise, photo_says))
        if not quiet:
            print(f"{area}: {len(self.views)} held-out photos with Mapillary's reading of them", flush=True)

    def measure(self, settings):
        """The share of pixels where the model and the photos agree on house or sky, and per photo."""
        walls = self.model.walls(settings)
        agree, counted, each = 0, 0, {}
        for name, x, y, eye, bearing, rise, photo_says in self.views:
            model_says = self.model.look(walls, x, y, eye, bearing, rise)
            both = ((photo_says == HOUSE) | (photo_says == SKYWARD)) & (model_says != OTHER)
            same = int((photo_says[both] == model_says[both]).sum())
            agree += same
            counted += int(both.sum())
            each[name] = (same, int(both.sum()))
        return {"agree": agree / max(counted, 1), "pixels": counted, "photos": len(self.views), "each": each}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", required=True, help="west,south,east,north in WGS84")
    p.add_argument("--most", type=int, default=MOST)
    p.add_argument("--set", action="append", default=[], help="a wall setting to try, as name=value (scripts/wallfit.py)")
    args = p.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]
    settings = params()
    for pair in args.set:
        name, value = pair.split("=")
        settings[name] = float(value)
    bench = Bench(args.area, bbox, args.most)
    result = bench.measure(settings)
    print(f"{args.area} with {settings}: model and photos agree on {result['agree']:.4f} of "
          f"{result['pixels']} pixels, {result['photos']} photos")


if __name__ == "__main__":
    main()
