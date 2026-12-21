#!/usr/bin/env python3
"""
A trial: one street built from street photos alone, by MapAnything, as a
cloud of coloured points, beside the laser's model.

MapAnything (Meta) works out the depth of every pixel of a set of photos at
once. Given each photo's lens and where it was taken from, which Mapillary
has worked out for its photos, it places the photos of one ride within
decimetres of each other and gives each pixel a place in 3D: the street,
its facades, everything the camera saw.

  prepare  The photos of one ride, in runs of CHUNK with OVERLAP shared
           between runs, straightened (the lens's bending taken out), with
           Mapillary's lens and pose. Only upright ordinary photos.
  infer    MapAnything on each run (in Dockerfile.mapanything, on a
           graphics card: about 35 s and 13 GB for 60 photos).
  build    Each run laid on the map:
             1. all its cameras fitted to Mapillary's places (move, turn, size);
             2. lowered until the open ground it sees lies on the laser's ground
                (the camera is seldom at the 2 m taken): per square of open
                ground the lowest point, not a car or a wall;
             3. moved and turned onto the footprints' walls by the smallest move
                that fits nearly as well as the best: along a straight street a
                run may slide far and fit as well, and runs that slide apart
                show every facade twice.
           Each photo is used in one run only, the one it is nearest the
           middle of, and the moves shade over photo by photo from one run's
           middle to the next: no step where runs meet. Pixels where the
           depth jumps (edges, smeared between near and far) and the least
           sure fifth are left out by infer. Then one point per POINT_CELL,
           in squares, as 3D Tiles with a coarser level for afar. The laser's
           model of the area is shown with it, for comparison.

Input:  data/<area>/... as for scripts/facades.py, out/<area>/buildings.geojson
        and tiles3d (scripts/mesh.py), a Mapillary token.
Output: data/<area>/streets/<ride>/ (photos, runs), out/<area>-street/tiles3d/
        (not in git). Shown by viewer/cesium.html?area=<area>-street.

Usage, from the repository root:
  R="docker run --rm -u $(id -u):$(id -g) -e MAPILLARY_TOKEN_FILE=/run/mly -v ~/.mapillary_token:/run/mly:ro -v $PWD:/repo open-skyline"
  $R python scripts/streetcloud.py prepare --area goteborg --bbox 11.900,57.686,11.934,57.701 --ride mmWDwQsjUevrbY7KkJSBoIT
  docker run --rm --gpus all -u $(id -u):$(id -g) -e HOME=/tmp -e USER=me -v $PWD:/repo -v ~/.cache/hf:/cache/hf \\
      mapanything python scripts/streetcloud.py infer --area goteborg --ride mmWDwQsjUevrbY7KkJSBoIT
  $R python scripts/streetcloud.py build --area goteborg --ride mmWDwQsjUevrbY7KkJSBoIT

License: the points are made from photos on Mapillary, CC BY-SA 4.0; MapAnything's
Apache 2.0 weights (facebook/map-anything-apache).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

CHUNK = 60            # photos MapAnything works on at once: about 13 GB on the card
OVERLAP = 10          # photos two runs share
GAP = 20.0            # metres between two photos beyond which the ride is in two pieces
FEWEST = 15           # photos a piece needs
NEAREST = 3.0         # metres from its camera that a pixel must be: closer is the car, the bonnet, the hand
FARTHEST = 25.0       # metres: further, the depth is too rough
RAISED = 3.0          # metres above the ground: points higher are on walls, mostly
EDGE = 0.04          # share of its depth a pixel's depth may differ from its neighbours': more is an edge, smeared
SURE_SHARE = 0.2      # the least sure share of each photo's pixels is left out
POINT_CELL = 0.07     # metres: one point kept in each cube of this side
SQUARE = 40.0         # metres: the side of a tile's square
COARSE_CELL = 0.3     # metres: the same, for the squares seen from afar
COARSE_SQUARE = 120.0 # metres: their side
MOVE_MOST = 5.0       # metres a run may be moved onto the walls, each way
TURN_MOST = 3.0       # degrees it may be turned
KEEP_SHARE = 0.2      # share of a ride's raised points that must lie on walls for it to be shown
FIT_SLACK = 0.02      # share of points on walls a smaller move may lose against the best
MODEL = "facebook/map-anything-apache"


def runs_of(folder):
    return sorted(p for p in folder.glob("run*") if p.is_dir())


def prepare(args):
    import cv2
    from pyproj import Proj, Transformer
    sys.path.insert(0, str(REPO / "scripts"))
    from facades import CAMERA_HEIGHT, ground_heights, mapillary_photos, mapillary_token, picture

    bbox = [float(v) for v in args.bbox.split(",")]
    photos = [q for q in mapillary_photos(bbox, None, mapillary_token())
              if q["ride"] == args.ride and q["lens"] and q["lens"]["kind"] == "perspective"]
    photos.sort(key=lambda q: q["time"])
    to_grid = Transformer.from_crs(4326, "EPSG:3006", always_xy=True)
    if args.around:
        # Only where it passes another ride: its photos round that ride's way, the rest left out.
        import shapely
        other = sorted((q for q in mapillary_photos(bbox, None, mapillary_token()) if q["ride"] == args.around),
                       key=lambda q: q["time"])
        way = shapely.LineString([to_grid.transform(q["lon"], q["lat"]) for q in other]).buffer(args.reach)
        photos = [q for q in photos if way.contains(shapely.Point(*to_grid.transform(q["lon"], q["lat"])))]
    tifs = sorted((SOURCE / args.area / "ground").glob("*.tif"))
    cache = SOURCE / args.area / "panoramax"
    folder = SOURCE / args.area / "streets" / args.ride
    usable = []
    for q in photos:
        held = cv2.Rodrigues(np.array(q["lens"]["held"], float))[0]
        if held[1, 2] < -0.7:      # held upright: the sensor's down is the world's down
            usable.append((q, held))
    print(f"{len(photos)} ordinary photos in the ride, {len(usable)} held upright")
    xy = np.array([to_grid.transform(q["lon"], q["lat"]) for q, _ in usable])
    ground = ground_heights(tifs, xy[:, 0], xy[:, 1])
    origin = [float(xy[:, 0].mean()), float(xy[:, 1].mean()), float(np.nanmedian(ground))]
    # A run never spans a gap: where the ride leaves and comes back, a new piece begins.
    breaks = [0, *(np.flatnonzero(np.hypot(*np.diff(xy, axis=0).T) > GAP) + 1), len(usable)]
    spans = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        if b - a >= FEWEST:
            spans += [(s, min(s + CHUNK, b)) for s in range(a, max(b - OVERLAP, a + 1), CHUNK - OVERLAP)]
    for n, (start, end) in enumerate(spans):
        run = folder / f"run{n:02d}"
        run.mkdir(parents=True, exist_ok=True)
        views = []
        for k in range(start, end):
            q, held = usable[k]
            name = f"{k:04d}.jpg"
            image = np.transpose(picture(q, cache), (1, 2, 0))[:, :, ::-1].copy()
            high, across = image.shape[:2]
            focal = q["lens"]["focal"] * max(across, high)
            lens = np.array([[focal, 0, across / 2], [0, focal, high / 2], [0, 0, 1.0]])
            if not (run / name).exists():
                straight = cv2.undistort(image, lens, np.array([*q["lens"]["bend"], 0, 0.0]))
                cv2.imwrite(str(run / name), straight, [cv2.IMWRITE_JPEG_QUALITY, 95])
            # Mapillary's pose: from the camera to east, north, up; turned onto the grid's north.
            turn = np.radians(Proj("EPSG:3006").get_factors(q["lon"], q["lat"]).meridian_convergence)
            onto_grid = np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
            pose = np.eye(4)
            pose[:3, :3] = onto_grid @ held.T
            z = ground[k] if np.isfinite(ground[k]) else origin[2]
            pose[:3, 3] = [xy[k, 0] - origin[0], xy[k, 1] - origin[1], z + CAMERA_HEIGHT - origin[2]]
            views.append({"file": name, "id": q["id"], "lens": lens.tolist(), "pose": pose.tolist(), "by": q["by"]})
        (run / "views.json").write_text(json.dumps({"origin": origin, "views": views}))
    print(f"{len(spans)} runs of up to {CHUNK} photos in {folder.relative_to(REPO)}")


def infer(args):
    import cv2
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    folder = SOURCE / args.area / "streets" / args.ride
    model = None
    for run in runs_of(folder):
        target = run / "points.npz"
        if target.exists():
            continue
        if model is None:
            model = MapAnything.from_pretrained(MODEL).to("cuda")
        views = json.loads((run / "views.json").read_text())["views"]
        inputs = []
        for v in views:
            image = cv2.cvtColor(cv2.imread(str(run / v["file"])), cv2.COLOR_BGR2RGB)
            inputs.append({"img": torch.from_numpy(image), "intrinsics": torch.tensor(v["lens"], dtype=torch.float32),
                           "camera_poses": torch.tensor(v["pose"], dtype=torch.float32),
                           "is_metric_scale": torch.tensor([True])})
        found = model.infer(preprocess_inputs(inputs), memory_efficient_inference=True, use_amp=True,
                            amp_dtype="bf16", apply_mask=True, mask_edges=True)
        poses = np.stack([f["camera_poses"][0].float().cpu().numpy() for f in found])
        points, colours, which, depths = [], [], [], []
        for n, f in enumerate(found):
            depth = f["depth_z"][0, ..., 0].float().cpu().numpy()
            sure = f["conf"][0].float().cpu().numpy()
            # Where the depth jumps (an edge), the pixels between are smeared from the near to the far side.
            jump = np.maximum(np.abs(cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)),
                              np.abs(cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3))) / 8
            edge = cv2.dilate((jump > EDGE * depth).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            keep = (f["mask"][0, ..., 0].cpu().numpy().astype(bool) & (depth > NEAREST) & (depth < FARTHEST)
                    & ~edge & (sure > np.percentile(sure, 100 * SURE_SHARE)))
            points.append(f["pts3d"][0].float().cpu().numpy()[keep])
            colours.append((np.clip(f["img_no_norm"][0].cpu().numpy()[keep], 0, 1) * 255).astype(np.uint8))
            which.append(np.full(keep.sum(), n, np.int16))
            depths.append(depth[keep])
        np.savez_compressed(target, points=np.concatenate(points), colours=np.concatenate(colours),
                            which=np.concatenate(which), depths=np.concatenate(depths), poses=poses)
        print(f"{run.name}: {len(views)} photos, {sum(len(p) for p in points)} points", flush=True)
        torch.cuda.empty_cache()


def fitted(found, given):
    """Move, turn and size that lay MapAnything's cameras on the given ones, all at once."""
    a, b = found[:, :3, 3], given[:, :3, 3]
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    u, s, vt = np.linalg.svd((a - ma).T @ (b - mb))
    d = np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))])
    turn = vt.T @ d @ u.T
    size = (s * np.diag(d)).sum() / ((a - ma) ** 2).sum()
    off = np.linalg.norm((size * (turn @ (a - ma).T)).T + mb - b, axis=1)
    return lambda p: (size * (turn @ (p - ma).T)).T + mb, size, float(np.median(off))


def lay_ride(args):
    """One ride's points laid on the map: places, colours, and whose photos they are from."""
    import rasterio
    import rasterio.windows
    import shapely
    from shapely.geometry.polygon import orient
    sys.path.insert(0, str(REPO / "scripts"))
    from mesh import polygons
    from surface import read_footprints
    from wallcheck import WALL_SHORTEST

    folder = SOURCE / args.area / "streets" / args.ride
    footprints, _ = read_footprints(OUT / args.area / "buildings.geojson", "EPSG:3006")
    surface_tif = OUT / args.area / "surface.tif"
    tifs = sorted((SOURCE / args.area / "ground").glob("*.tif"))
    credit = set()
    runs = [r for r in runs_of(folder) if (r / "points.npz").exists()]
    if not runs:
        sys.exit("No runs with points: run prepare and infer first.")
    # Each photo is used in one run only, the one it is nearest the middle of:
    # a facade seen from it is then drawn once, not once per run.
    numbers = [[int(v["file"][:4]) for v in json.loads((r / "views.json").read_text())["views"]] for r in runs]
    middles = [np.mean(n) for n in numbers]
    owner = {}
    for k, n in enumerate(numbers):
        for g in n:
            if g not in owner or abs(g - middles[k]) < abs(g - middles[owner[g]]):
                owner[g] = k

    laid = []   # per run: its points, colours, the photo each came from, and where its raised points are
    for k, run in enumerate(runs):
        views = json.loads((run / "views.json").read_text())
        x0, y0, z0 = views["origin"]
        given = np.array([v["pose"] for v in views["views"]])
        credit |= {v["by"] for v in views["views"]}
        with np.load(run / "points.npz") as s:
            points, colours, which, poses = s["points"].astype(float), s["colours"], s["which"], s["poses"]
        # 1. On Mapillary's cameras, all at once.
        move, size, off = fitted(poses, given)
        points = move(points) + [x0, y0, z0]
        photo = np.array(numbers[k])[which]
        mine = np.array([owner[g] == k for g in photo])
        laid.append({"points": points[mine], "colours": colours[mine], "photo": photo[mine], "middle": middles[k]})
        print(f"{run.name}: cameras on Mapillary's within {off:.2f} m (size {size:.3f}); "
              f"{mine.mean():.0%} of its points from photos it is the middle of", flush=True)

    # The laser's surface and ground round the ride, and the walls.
    every = np.concatenate([r["points"][::50] for r in laid])
    west, south = every[:, :2].min(axis=0) - 20
    east, north = every[:, :2].max(axis=0) + 20
    with rasterio.open(surface_tif) as src:
        window = rasterio.windows.from_bounds(west, south, east, north, src.transform).round_offsets().round_lengths()
        surface = src.read(1, window=window)
        grid = src.window_transform(window)
    from surface import ground_under
    ground = ground_under(tifs, "EPSG:3006", grid, surface.shape)

    def cells(p):
        return (np.clip(((grid.f - p[:, 1]) / -grid.e).astype(int), 0, surface.shape[0] - 1),
                np.clip(((p[:, 0] - grid.c) / grid.a).astype(int), 0, surface.shape[1] - 1))
    walls = []
    for f in footprints[shapely.intersects(footprints, shapely.box(west, south, east, north))]:
        for polygon in polygons(f):
            ring = shapely.get_coordinates(orient(polygon.simplify(0.05), 1.0).exterior)
            walls += [shapely.LineString([a, b]) for a, b in zip(ring[:-1], ring[1:]) if np.hypot(*(b - a)) >= WALL_SHORTEST]
    walls = np.array(walls)
    tree = shapely.STRtree(walls)

    def on_walls(xy):
        spots = shapely.points(xy)
        return float((shapely.distance(spots, walls[tree.nearest(spots)]) < 0.5).mean())

    for r in laid:
        points = r["points"]
        row, col = cells(points)
        # 2. Down onto the laser's ground: per square of two cells of open ground (the
        # laser sees nothing standing there), the lowest point is the ground, not a car or a wall.
        flat = (surface[row, col] - ground[row, col] < 0.3) & np.isfinite(ground[row, col])
        square = (row[flat] // 2) * 100000 + col[flat] // 2
        above = points[flat, 2] - ground[row[flat], col[flat]]
        order = np.lexsort([above, square])
        _, lowest = np.unique(square[order], return_index=True)
        r["lift"] = float(np.median(above[order][lowest])) if len(lowest) > 50 else 0.0
        # 3. Onto the walls: the smallest move that fits nearly as well as the best one.
        # Along a straight street a run may slide far and fit as well; it is not let.
        raised = points[points[:, 2] - r["lift"] - ground[row, col] > RAISED][::40, :2]
        r["centre"] = raised.mean(axis=0) if len(raised) else points[:, :2].mean(axis=0)
        r["move"] = (0.0, 0.0, 0.0)
        if len(raised) < 500:
            continue
        sample = raised[:: max(1, len(raised) // 1500)] - r["centre"]
        tries = []
        for degrees in np.arange(-TURN_MOST, TURN_MOST + 0.1, 1.0):
            t = np.radians(degrees)
            turned = np.column_stack([sample[:, 0] * np.cos(t) - sample[:, 1] * np.sin(t),
                                      sample[:, 0] * np.sin(t) + sample[:, 1] * np.cos(t)]) + r["centre"]
            for dx in np.arange(-MOVE_MOST, MOVE_MOST + 0.1, 0.5):
                for dy in np.arange(-MOVE_MOST, MOVE_MOST + 0.1, 0.5):
                    tries.append((on_walls(turned + [dx, dy]), dx, dy, degrees))
        tries = np.array(tries)
        best = tries[:, 0].max()
        good = tries[tries[:, 0] >= best - FIT_SLACK]
        cost = np.hypot(good[:, 1], good[:, 2]) + np.abs(good[:, 3]) * 0.5
        r["move"] = tuple(good[cost.argmin(), 1:])
        r["share"] = (tries[(tries[:, 1] == 0) & (tries[:, 2] == 0) & (tries[:, 3] == 0), 0][0], good[cost.argmin(), 0])
    for n, r in enumerate(laid):
        print(f"run {n}: lowered {r['lift']:.2f} m; moved {r['move'][0]:+.1f} m east, {r['move'][1]:+.1f} m north, "
              f"turned {r['move'][2]:+.1f}°" + (f": {r['share'][0]:.0%} of raised points on walls, then {r['share'][1]:.0%}"
                                                 if "share" in r else ""))

    # The moves, from one run's middle photo to the next, shade over photo by photo: no step between runs.
    at = np.array([r["middle"] for r in laid])
    table = np.array([[*r["move"], r["lift"], *r["centre"]] for r in laid])
    kept_points, kept_colours = [], []
    for r in laid:
        shade = np.column_stack([np.interp(r["photo"], at, table[:, j]) for j in range(table.shape[1])])
        dx, dy, degrees, lift, cx, cy = shade.T
        t = np.radians(degrees)
        p = r["points"]
        rx, ry = p[:, 0] - cx, p[:, 1] - cy
        p = np.column_stack([cx + rx * np.cos(t) - ry * np.sin(t) + dx, cy + rx * np.sin(t) + ry * np.cos(t) + dy, p[:, 2] - lift])
        kept_points.append(p)
        kept_colours.append(r["colours"])
    points, colours = np.concatenate(kept_points), np.concatenate(kept_colours)
    row, col = cells(points)
    raised = points[points[:, 2] - ground[row, col] > RAISED][::200, :2]
    share = on_walls(raised)
    print(f"the ride: {share:.0%} of its raised points within 0.5 m of a wall", flush=True)
    return points, colours, credit, share


def build(args):
    """All the rides given, laid on the map each on its own, as one set of 3D Tiles."""
    from pyproj import Transformer
    sys.path.insert(0, str(REPO / "scripts"))
    from mesh import ecef, y_up
    parts, tints, credit = [], [], set()
    for ride in args.ride:
        print(f"== {ride}", flush=True)
        points, colours, whose, share = lay_ride(argparse.Namespace(**{**vars(args), "ride": ride}))
        if share < KEEP_SHARE:
            print(f"left out: too few of its points on walls to tell where it is")
            continue
        parts.append(points)
        tints.append(colours)
        credit |= whose
    points, colours = np.concatenate(parts), np.concatenate(tints)
    # One point per small cube: where runs overlap, not twice as thick.
    cube = np.floor(points / POINT_CELL).astype(np.int64)
    _, first = np.unique(cube, axis=0, return_index=True)
    points, colours = points[first], colours[first]
    print(f"{len(points)} points after thinning to one per {POINT_CELL * 100:.0f} cm")

    # As 3D Tiles: metres east, north, up from the street's middle; squares of SQUARE metres.
    to_lonlat = Transformer.from_crs("EPSG:3006", 4326, always_xy=True)
    mx, my = points[:, :2].mean(axis=0)
    mz = float(np.median(points[:, 2]))
    lon0, lat0 = to_lonlat.transform(mx, my)
    origin = ecef(lon0, lat0, mz)[0]
    lo, la = np.radians(lon0), np.radians(lat0)
    axes = np.array([[-np.sin(lo), np.cos(lo), 0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]]).T
    lon, lat = to_lonlat.transform(points[:, 0], points[:, 1])
    enu = (ecef(np.asarray(lon), np.asarray(lat), points[:, 2]) - origin) @ axes
    target = OUT / f"{args.area}-street" / "tiles3d"
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("*.glb"):
        old.unlink()
    def square_of(part, name, error, children=None):
        low, high = part.min(axis=0), part.max(axis=0)
        middle, half = (low + high) / 2, (high - low) / 2 + 0.01
        tile = {"boundingVolume": {"box": [*middle, half[0], 0, 0, 0, half[1], 0, 0, 0, half[2]]},
                "geometricError": error, "content": {"uri": name}}
        if children:
            tile["children"], tile["refine"] = children, "REPLACE"
        return tile

    # From afar, squares of COARSE_SQUARE with a point per COARSE_CELL; near, the full squares.
    coarse = np.floor(enu[:, :2] / COARSE_SQUARE).astype(int)
    fine = np.floor(enu[:, :2] / SQUARE).astype(int)
    children = []
    for key in np.unique(coarse, axis=0):
        inside = (coarse == key).all(axis=1)
        part, tint, keys = enu[inside], colours[inside], fine[inside]
        near = []
        for small in np.unique(keys, axis=0):
            here = (keys == small).all(axis=1)
            name = f"p{small[0]}_{small[1]}.glb"
            (target / name).write_bytes(point_glb(y_up(part[here]), tint[here]))
            near.append(square_of(part[here], name, 0))
        _, first = np.unique(np.floor(part / COARSE_CELL).astype(np.int64), axis=0, return_index=True)
        name = f"c{key[0]}_{key[1]}.glb"
        (target / name).write_bytes(point_glb(y_up(part[first]), tint[first]))
        children.append(square_of(part[first], name, 2 * COARSE_CELL, near))
    low, high = enu.min(axis=0), enu.max(axis=0)
    middle, half = (low + high) / 2, (high - low) / 2 + 1
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = axes, origin
    laser = json.loads((OUT / args.area / "tiles3d" / "tileset.json").read_text())
    copyright = ("Points: MapAnything (Meta, Apache 2.0) from photos by " + ", ".join(sorted(credit))
                 + " via Mapillary, CC BY-SA 4.0 | Laser model: " + laser["asset"].get("copyright", ""))
    # The laser's model is its own tileset, with its own place on the globe: the root here has none.
    west, south = np.radians(to_lonlat.transform(points[:, 0].min() - 3000, points[:, 1].min() - 3000))
    east, north = np.radians(to_lonlat.transform(points[:, 0].max() + 3000, points[:, 1].max() + 3000))
    everywhere = {"region": [float(west), float(south), float(east), float(north), -100.0, 500.0]}
    tileset = {
        "asset": {"version": "1.1", "generator": "open-skyline streetcloud.py", "copyright": copyright,
                  "extras": {"middle": [lon0, lat0, mz]}},
        "geometricError": 500,
        "root": {
            "boundingVolume": everywhere, "geometricError": 500, "refine": "ADD",
            "children": [
                {"boundingVolume": everywhere, "geometricError": 256,
                 "content": {"uri": f"../../{args.area}/tiles3d/tileset.json"}},
                {"boundingVolume": {"box": [*middle, half[0], 0, 0, 0, half[1], 0, 0, 0, half[2]]},
                 "transform": transform.T.ravel().tolist(),
                 "geometricError": 60, "refine": "ADD", "children": children},  # noqa: E501
            ],
        },
    }
    (target / "tileset.json").write_text(json.dumps(tileset))
    print(f"{len(children)} squares of points, to {target.relative_to(REPO)}; "
          f"viewer/cesium.html?area={args.area}-street")


def point_glb(positions, colours):
    """
    A glTF of points, shown as they are, without light. Places are whole
    numbers from 0 to 65535 across the square (KHR_mesh_quantization):
    half the bytes of floats, finer than a millimetre over 40 m.
    """
    import struct
    low = positions.min(axis=0)
    step = np.maximum(positions.max(axis=0) - low, 1e-3) / 65535
    places = np.zeros((len(positions), 4), np.uint16)
    places[:, :3] = np.round((positions - low) / step)
    rgba = np.zeros((len(colours), 4), np.uint8)
    rgba[:, :3] = colours
    binary = places.tobytes() + rgba.tobytes()
    document = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_unlit", "KHR_mesh_quantization"],
        "extensionsRequired": ["KHR_mesh_quantization"],
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "translation": low.tolist(), "scale": step.tolist()}],
        "materials": [{"extensions": {"KHR_materials_unlit": {}},
                       "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 1}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "mode": 0, "material": 0}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": places.nbytes, "byteStride": 8, "target": 34962},
                        {"buffer": 0, "byteOffset": places.nbytes, "byteLength": rgba.nbytes, "byteStride": 4, "target": 34962}],
        "accessors": [
            {"bufferView": 0, "componentType": 5123, "count": len(places), "type": "VEC3",
             "min": places[:, :3].min(axis=0).tolist(), "max": places[:, :3].max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5121, "normalized": True, "count": len(rgba), "type": "VEC3"},
        ],
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(binary))
            + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("prepare", "infer", "build"))
    p.add_argument("--area", default="goteborg")
    p.add_argument("--bbox", help="west,south,east,north in WGS84 (prepare)")
    p.add_argument("--ride", required=True, action="append",
                   help="the ride as scripts/facades.py names it: m and Mapillary's sequence; may be given more than once")
    p.add_argument("--around", help="prepare: only the photos within --reach metres of this ride's way")
    p.add_argument("--reach", type=float, default=60.0)
    args = p.parse_args()
    if args.step == "build":
        return build(args)
    for ride in args.ride:
        {"prepare": prepare, "infer": infer}[args.step](argparse.Namespace(**{**vars(args), "ride": ride}))


if __name__ == "__main__":
    main()
