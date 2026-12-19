#!/usr/bin/env python3
"""
Check where the walls stand, by Mapillary's point clouds: how far each
footprint's walls lie from the facades the street photos show.

The footprints come from a map, drawn from aerial photos, and a wall can be
drawn a metre or two from where it stands. The laser sees roofs, and a roof
reaches past its walls, so it cannot say. Photos taken from the street see
the walls themselves. Mapillary matches the photos of a ride to each other
and works out a cloud of points on what they show (OpenSfM); the photos of
a 360° camera give a cloud firm enough to tell a wall by.

This script does not change the model. It measures, and writes down:

  1. Each cloud is fetched once and kept. Its points are in metres east,
     north and up from a spot it names, placed by the ride's GPS, which is
     metres off. Only points 2.5 m or more above the cloud's ground are
     used: the street and the cars are no wall.
  2. The cloud is moved and turned, as a whole, until most of its points
     lie on the footprints' walls. One cloud is one rigid thing: moving it
     says nothing about any one wall, only where the cloud as a whole is.
  3. Then for each wall with enough points in front of or behind it, the
     typical distance of those points from it: the wall stands that far out
     from its footprint (or, less than zero, that far in).

Only 360° rides are used: the clouds from phone photos lie no closer to the
walls than chance (bench/log.md).

Input:  out/<area>/buildings.geojson from scripts/heights.py; a Mapillary
        token in ~/.mapillary_token or the file MAPILLARY_TOKEN_FILE names.
        Clouds are kept in data/<area>/clouds/.
Output: out/<area>/wallcheck.json (not in git): per wall measured its
        building, its two ends, how many points told, and how far out the
        facade stands, in metres.

License of the clouds: CC BY-SA 4.0, Mapillary's contributors.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -e MAPILLARY_TOKEN_FILE=/run/mly \\
      -v ~/.mapillary_token:/run/mly:ro -v "$PWD":/repo open-skyline \\
      python scripts/wallcheck.py --area goteborg --bbox 11.900,57.686,11.934,57.701
"""
import argparse
import json
import sys
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import shapely
from pyproj import Proj, Transformer
from shapely.geometry.polygon import orient

from facades import AGENT, mapillary_photos, mapillary_token
from mesh import polygons
from surface import read_footprints

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

RAISED = 2.5          # metres above the cloud's ground that a point must stand to be on a wall
FEWEST = 500          # raised points a cloud needs to be placed
MOVE = 6.0            # metres a cloud may be moved, each way
TURN = 6.0            # degrees it may be turned
ON_WALL = 0.5         # metres from a wall that a point counts as on it, when placing a cloud
PLACED = 0.2          # share of its raised points that must lie on walls once a cloud is placed
REACH = 3.0           # metres in front of or behind a wall that its points are looked for
WALL_FEWEST = 40      # points a wall needs to be measured
WALL_SHORTEST = 4.0   # metres: shorter walls are not measured


def cloud(url, cache, name):
    """A cloud's reconstructions, fetched once and kept."""
    path = cache / f"{name}.json"
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(zlib.decompress(response.read()))
    return json.loads(path.read_text())


def cloud_of(photo_id, token):
    """The id and address of the cloud a Mapillary photo is part of, or None."""
    request = urllib.request.Request(f"https://graph.mapillary.com/{photo_id}?fields=sfm_cluster",
                                     headers={"User-Agent": AGENT, "Authorization": f"OAuth {token}"})
    with urllib.request.urlopen(request, timeout=60) as response:
        found = json.loads(response.read()).get("sfm_cluster")
    return (found["id"], found["url"]) if found else None


def raised_points(reconstruction, to_grid, crs):
    """A reconstruction's points that stand on walls, in the grid: x and y."""
    points = np.array([q["coordinates"] for q in reconstruction.get("points", {}).values()]).reshape(-1, 3)
    if len(points) == 0:
        return points[:, :2]
    where = reconstruction["reference_lla"]
    x0, y0 = to_grid.transform(where["longitude"], where["latitude"])
    # East and north from the cloud's spot are turned a little from the grid's.
    turn = np.radians(Proj(crs).get_factors(where["longitude"], where["latitude"]).meridian_convergence)
    up = points[:, 2] > np.percentile(points[:, 2], 10) + RAISED
    e, n = points[up, 0], points[up, 1]
    return np.column_stack([x0 + e * np.cos(turn) - n * np.sin(turn), y0 + e * np.sin(turn) + n * np.cos(turn)])


def place(xy, walls, tree):
    """The cloud moved and turned until most of its points lie on walls; None where it fits nowhere well."""
    middle = xy.mean(axis=0)

    def moved(dx, dy, degrees):
        t = np.radians(degrees)
        rel = xy - middle
        return middle + np.column_stack([rel[:, 0] * np.cos(t) - rel[:, 1] * np.sin(t) + dx,
                                         rel[:, 0] * np.sin(t) + rel[:, 1] * np.cos(t) + dy])

    def share(spots):
        sample = spots[:: max(1, len(spots) // 1500)]
        points = shapely.points(sample)
        return float((shapely.distance(points, walls[tree.nearest(points)]) < ON_WALL).mean())

    best = max(((share(moved(dx, dy, t)), dx, dy, t)
                for dx in np.arange(-MOVE, MOVE + 0.1, 1.0) for dy in np.arange(-MOVE, MOVE + 0.1, 1.0)
                for t in np.arange(-TURN, TURN + 0.1, 1.5)), key=lambda q: q[0])
    # Half as far round the best.
    _, bx, by, bt = best
    best = max(((share(moved(dx, dy, t)), dx, dy, t)
                for dx in bx + np.arange(-0.5, 0.6, 0.25) for dy in by + np.arange(-0.5, 0.6, 0.25)
                for t in bt + np.arange(-0.75, 0.8, 0.375)), key=lambda q: q[0])
    if best[0] < PLACED:
        return None, best
    return moved(*best[1:]), best


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", required=True, help="west,south,east,north in WGS84")
    args = p.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]
    token = mapillary_token()
    if not token:
        sys.exit("No Mapillary token: put one in ~/.mapillary_token, or name its file in MAPILLARY_TOKEN_FILE.")
    out = OUT / args.area
    cache = SOURCE / args.area / "clouds"
    cache.mkdir(parents=True, exist_ok=True)

    crs = "EPSG:3006"
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    footprints, _ = read_footprints(out / "buildings.geojson", crs)
    edges = []
    for i, footprint in enumerate(footprints):
        for polygon in polygons(footprint):
            ring = shapely.get_coordinates(orient(polygon.simplify(0.05), 1.0).exterior)
            for a, b in zip(ring[:-1], ring[1:]):
                if np.hypot(*(b - a)) >= WALL_SHORTEST:
                    edges.append((i, a, b))
    walls = np.array([shapely.LineString([a, b]) for _, a, b in edges])
    tree = shapely.STRtree(walls)

    # One photo of each 360° ride names the cloud the ride is part of.
    rides = {}
    for photo in mapillary_photos(bbox, None, token):
        if not photo["lens"]:
            rides.setdefault(photo["ride"], photo["id"][1:])
    clouds = {}
    for photo_id in rides.values():
        found = cloud_of(photo_id, token)
        if found:
            clouds[found[0]] = found[1]
    print(f"{len(rides)} rides of 360° photos, in {len(clouds)} clouds")

    near = [[] for _ in edges]
    placed = 0
    for name, url in clouds.items():
        for reconstruction in cloud(url, cache, name):
            xy = raised_points(reconstruction, to_grid, crs)
            if len(xy) < FEWEST:
                continue
            xy, (share, dx, dy, turned) = place(xy, walls, tree)
            if xy is None:
                print(f"cloud {name}: fits nowhere, {share:.0%} on walls at best")
                continue
            placed += 1
            print(f"cloud {name}: moved {dx:+.1f} m east, {dy:+.1f} m north, turned {turned:+.1f}°; {share:.0%} of its points on walls")
            points = shapely.points(xy)
            for k, n in zip(*tree.query(points, predicate="dwithin", distance=REACH)):
                near[n].append(xy[k])

    measured = []
    for n, (building, a, b) in enumerate(edges):
        if len(near[n]) < WALL_FEWEST:
            continue
        spots = np.array(near[n])
        along = (b - a) / np.hypot(*(b - a))
        outward = np.array([along[1], -along[0]])
        reach = (spots - a) @ along
        inside = (reach > 0) & (reach < np.hypot(*(b - a)))
        if inside.sum() < WALL_FEWEST:
            continue
        off = (spots[inside] - a) @ outward
        # The facade is where the points crowd: the middle of the densest metre.
        counts, starts = np.histogram(off, bins=np.arange(-REACH, REACH + 0.01, 0.25))
        dense = np.convolve(counts, np.ones(4), mode="valid")
        top = int(dense.argmax())
        here = off[(off >= starts[top]) & (off < starts[top + 4])]
        measured.append({"building": int(building), "start": [round(float(v), 2) for v in a], "end": [round(float(v), 2) for v in b],
                         "points": int(len(here)), "out": round(float(np.median(here)), 2)})
    target = out / "wallcheck.json"
    target.write_text(json.dumps(measured, separators=(",", ":")) + "\n")
    if measured:
        offs = np.abs([m["out"] for m in measured])
        print(f"{placed} clouds placed; {len(measured)} walls measured: the facade stands {np.median(offs):.2f} m from its "
              f"footprint (median), {np.percentile(offs, 90):.2f} m for one in ten, more than 1 m off: {int((offs > 1).sum())}")
    print(f"to out/{args.area}/wallcheck.json")


if __name__ == "__main__":
    main()
