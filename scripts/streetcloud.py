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
VIEWS_360 = [(-90, 15), (-90, 40), (90, 15), (90, 40)]   # degrees round from ahead, and up: the sides, high
CUT_WIDE = 90.0       # degrees across a view cut from a 360° photo
CUT_SIZE = (768, 576) # its pixels
CAMERA_HEIGHT_360 = 2.0  # metres above the ground: on a helmet or a pole on a bike
VOXEL = 0.1           # metres: the side of the cubes the photos' depths are woven in (weave)
TRUNCATE = 0.8        # metres before and behind a surface that a depth counts towards it: neighbouring
                      # photos' depths of the same wall differ by 0.2 to 1 m
PAINT_PIXELS = 10     # per metre of wall, painted from the points (paint)
WALL_NEAR = 0.4       # metres before or behind the wall's plane a point may be and still be on it
WALL_SEARCH = 2.0     # metres before or behind the laser's wall that the plane is looked for
PAINT_SEEN = 0.3      # share of a wall the points must cover for it to be painted: less, and it is
                      # drawn (scripts/walls.py), in the colour the photos give its house
PIECE_LEAST = 2.0     # square metres: a photo's smaller pieces of wall are left out
COVER = 15            # pixels (of PAINT_PIXELS) across which gaps between a photo's points on a wall are closed
SHARP = 20            # pixels per metre of wall in the painted picture, from the photos at full size
FACING_LEAST = 0.35   # a photo is used for a wall only seen from in front of it, not along it
DARKEST = 45          # a painted wall darker than this, as a mean of its colours, is left drawn
HOUSE_KIND = 1        # Mapillary's reading of a pixel as a building (scripts/score.py HOUSE)
PAINT_LEAST = 0.01    # share of a wall a further photo must add to be painted in
WEIGHT_LEAST = 2.0    # photos that must have seen a spot for it to be woven
WEAVE_FARTHEST = 18.0 # metres: depths further than this are left out of the weave
SMALLEST_PIECE = 2000 # triangles: smaller loose pieces of the woven surface are left out
TRIANGLES_PER_SQUARE = 400000  # the woven surface, thinned to at most this many triangles a square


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


def prepare_360(args):
    """
    A ride of 360° photos as ordinary ones: from each, VIEWS_360 views cut out sideways and
    tilted up, where the upper storeys are that phone photos miss. Each view with its lens and
    its pose, as prepare() gives them, and Mapillary's reading of it (kinds) cut the same way.
    """
    import cv2
    from pyproj import Proj, Transformer
    sys.path.insert(0, str(REPO / "scripts"))
    from facades import CAMERA_HEIGHT, ground_heights, mapillary_photos, mapillary_token, picture
    from score import kinds_seen

    bbox = [float(v) for v in args.bbox.split(",")]
    token = mapillary_token()
    photos = sorted((q for q in mapillary_photos(bbox, None, token)
                     if q["ride"] == args.ride and q["lens"] is None and q.get("held")), key=lambda q: q["time"])
    to_grid = Transformer.from_crs(4326, "EPSG:3006", always_xy=True)
    if args.within:
        import shapely
        w, s_, e, n = (float(v) for v in args.within.split(","))
        box = shapely.box(*to_grid.transform(w, s_), *to_grid.transform(e, n))
        photos = [q for q in photos if box.contains(shapely.Point(*to_grid.transform(q["lon"], q["lat"])))]
    held = [cv2.Rodrigues(np.array(q["held"], float))[0] for q in photos]
    photos = [(q, h) for q, h in zip(photos, held) if h[1, 2] < -0.7]
    print(f"{len(photos)} 360° photos in the ride held upright")
    if not photos:
        return
    tifs = sorted((SOURCE / args.area / "ground").glob("*.tif"))
    cache = SOURCE / args.area / "panoramax"
    folder = SOURCE / args.area / "streets" / args.ride
    xy = np.array([to_grid.transform(q["lon"], q["lat"]) for q, _ in photos])
    ground = ground_heights(tifs, xy[:, 0], xy[:, 1])
    origin = [float(xy[:, 0].mean()), float(xy[:, 1].mean()), float(np.nanmedian(ground))]
    focal = CUT_SIZE[0] / 2 / np.tan(np.radians(CUT_WIDE / 2))
    lens = np.array([[focal, 0, CUT_SIZE[0] / 2], [0, focal, CUT_SIZE[1] / 2], [0, 0, 1.0]])
    # The rays of a cut-out view, in the view's own frame (x right, y down, z ahead).
    u, v = np.meshgrid(np.arange(CUT_SIZE[0]) + 0.5, np.arange(CUT_SIZE[1]) + 0.5)
    rays = np.stack([(u - lens[0, 2]) / focal, (v - lens[1, 2]) / focal, np.ones_like(u)], axis=-1)
    per_run = CHUNK // len(VIEWS_360) * len(VIEWS_360)
    views, number = [], 0
    for k, (q, h) in enumerate(photos):
        whole = np.transpose(picture(q, cache), (1, 2, 0))[:, :, ::-1].copy()
        kinds = kinds_seen(q, cache, token)
        high, across = whole.shape[:2]
        turn = np.radians(Proj("EPSG:3006").get_factors(q["lon"], q["lat"]).meridian_convergence)
        onto_grid = np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
        for yaw, tilt in VIEWS_360:
            # The view turned from the photo's ahead: first round (yaw), then up (tilt).
            a, b = np.radians(yaw), np.radians(tilt)
            round_ = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            up = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
            within = round_ @ up
            d = rays @ within.T
            lon = np.arctan2(d[..., 0], d[..., 2])
            lat = np.arcsin(-d[..., 1] / np.linalg.norm(d, axis=-1))
            mx = ((lon / (2 * np.pi) + 0.5) * across).astype(np.float32)
            my = ((0.5 - lat / np.pi) * high).astype(np.float32)
            run = folder / f"run{number // per_run:02d}"
            run.mkdir(parents=True, exist_ok=True)
            name = f"{number:04d}.jpg"
            if not (run / name).exists():
                cv2.imwrite(str(run / name), cv2.remap(whole, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP),
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
                if kinds is not None:
                    scale = kinds.shape[1] / across
                    cv2.imwrite(str(run / f"{number:04d}.kinds.png"),
                                cv2.remap(kinds, mx * scale, my * scale, cv2.INTER_NEAREST, borderMode=cv2.BORDER_WRAP))
            pose = np.eye(4)
            pose[:3, :3] = onto_grid @ h.T @ within
            z = ground[k] if np.isfinite(ground[k]) else origin[2]
            pose[:3, 3] = [xy[k, 0] - origin[0], xy[k, 1] - origin[1], z + CAMERA_HEIGHT_360 - origin[2]]
            views.append((run, {"file": name, "id": q["id"], "lens": lens.tolist(), "pose": pose.tolist(), "by": q["by"]}))
            number += 1
    for run in dict.fromkeys(r for r, _ in views):
        (run / "views.json").write_text(json.dumps({"origin": origin, "views": [v for r, v in views if r == run]}))
    print(f"{number} views cut from {len(photos)} 360° photos, in {folder.relative_to(REPO)}")


def infer(args):
    import cv2
    import torch
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    folder = SOURCE / args.area / "streets" / args.ride
    model = None
    for run in runs_of(folder):
        target = run / "points.npz"
        if target.exists() and (run / "frames.npz").exists():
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
        frames = {"depth": [], "image": [], "lens": []}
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
            # The photo as MapAnything saw it: its depth (0 where left out), colours and lens, to weave surfaces from.
            frames["depth"].append(np.where(keep, depth, 0).astype(np.float16))
            frames["image"].append((np.clip(f["img_no_norm"][0].cpu().numpy(), 0, 1) * 255).astype(np.uint8))
            frames["lens"].append(f["intrinsics"][0].float().cpu().numpy())
        np.savez_compressed(target, points=np.concatenate(points), colours=np.concatenate(colours),
                            which=np.concatenate(which), depths=np.concatenate(depths), poses=poses)
        np.savez_compressed(run / "frames.npz", poses=poses, **{k: np.stack(v) for k, v in frames.items()})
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
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = size * turn, mb - size * turn @ ma
    return lambda p: (size * (turn @ (p - ma).T)).T + mb, size, float(np.median(off)), matrix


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
        move, size, off, matrix = fitted(poses, given)
        points = move(points) + [x0, y0, z0]
        photo = np.array(numbers[k])[which]
        mine = np.array([owner[g] == k for g in photo])
        # Each photo this run owns: where its camera is, on the map (MapAnything's pose, laid as the run is).
        onto_map = np.eye(4)
        onto_map[:3, 3] = [x0, y0, z0]
        cameras = {g: (run, n, onto_map @ matrix @ poses[n], size) for n, g in enumerate(numbers[k]) if owner[g] == k}
        laid.append({"points": points[mine], "colours": colours[mine], "photo": photo[mine], "middle": middles[k],
                     "cameras": cameras})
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
    photo = np.concatenate([r["photo"] for r in laid])
    row, col = cells(points)
    raised = points[points[:, 2] - ground[row, col] > RAISED][::200, :2]
    share = on_walls(raised)
    print(f"the ride: {share:.0%} of its raised points within 0.5 m of a wall", flush=True)
    # The same shading for each photo's camera: from the map as laid to the map as moved.
    frames = []
    for r in laid:
        for g, (run, n, pose, size) in r["cameras"].items():
            dx, dy, degrees, lift, cx, cy = [float(np.interp(g, at, table[:, j])) for j in range(table.shape[1])]
            t = np.radians(degrees)
            shade = np.eye(4)
            shade[:2, :2] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
            shade[:3, 3] = [cx + dx - (np.cos(t) * cx - np.sin(t) * cy), cy + dy - (np.sin(t) * cx + np.cos(t) * cy), -lift]
            frames.append((run, n, shade @ pose, size))
    return points, colours, credit, share, frames, photo


def build(args):
    """All the rides given, laid on the map each on its own, as one set of 3D Tiles."""
    from pyproj import Transformer
    sys.path.insert(0, str(REPO / "scripts"))
    from mesh import ecef, y_up
    parts, tints, credit = [], [], set()
    for ride in args.ride:
        print(f"== {ride}", flush=True)
        points, colours, whose, share, frames, _ = lay_ride(argparse.Namespace(**{**vars(args), "ride": ride}))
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


def weave(args):
    """
    The rides' photos woven into one coloured surface (Open3D's TSDF): each photo's
    depths, laid on the map as the points are, vote for where a surface is. Where
    photos disagree a little, the surface lies between them, not twice.
    """
    import open3d as o3d
    sys.path.insert(0, str(REPO / "scripts"))
    from mesh import y_up
    import pickle
    import cv2
    import open3d.core as o3c
    cameras, credit, points, colours, _ = laid_rides(args)
    around = points[::100]
    middle = np.round(np.median(around, axis=0))
    photos = {}
    for run in dict.fromkeys(c[0] for c in cameras):
        with np.load(run / "frames.npz") as f, np.load(run / "points.npz") as s:
            photos[run] = {"image": f["image"], "lens": f["lens"], "poses": s["poses"],
                           "points": s["points"], "which": s["which"]}

    def depth_of(frame, k):
        """
        The photo's depth, from its points. MapAnything's own depth map does not lie
        where its points do (its rays are not quite the lens's): the points are what is shown.
        """
        height, width = frame["image"].shape[1:3]
        pose, lens = frame["poses"][k].astype(float), frame["lens"][k]
        seen = (frame["points"][frame["which"] == k].astype(float) - pose[:3, 3]) @ pose[:3, :3]
        u = np.round(lens[0, 0] * seen[:, 0] / seen[:, 2] + lens[0, 2]).astype(int)
        v = np.round(lens[1, 1] * seen[:, 1] / seen[:, 2] + lens[1, 2]).astype(int)
        ok = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (seen[:, 2] > 0)
        depth = np.full((height, width), np.inf, np.float32)
        np.minimum.at(depth, (v[ok], u[ok]), seen[ok, 2].astype(np.float32))
        depth[~np.isfinite(depth)] = 0
        # Pixels left out between points that were kept: filled from their neighbours.
        filled = cv2.morphologyEx(depth, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return np.where(depth > 0, depth, filled)
    seats = np.array([c[2][:3, 3] for c in cameras]) - middle
    device = o3c.Device("CUDA:0") if o3c.cuda.is_available() else o3c.Device("CPU:0")

    # Square by square, so the card's memory is enough: each from the photos taken near enough to see into it.
    places, tints, corners, count = [], [], [], 0
    keys = np.unique(np.floor((around[:, :2] - middle[:2]) / SQUARE).astype(int), axis=0)
    for key in keys:
        low = key * SQUARE
        near = np.flatnonzero((seats[:, :2] > low - WEAVE_FARTHEST).all(axis=1)
                              & (seats[:, :2] < low + SQUARE + WEAVE_FARTHEST).all(axis=1))
        if not len(near):
            continue
        volume = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"), attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
            attr_channels=((1), (1), (3)), voxel_size=VOXEL, block_resolution=16, block_count=50000, device=device)
        for n in near:
            run, k, pose, size = cameras[n]
            frame = photos[run]
            # The pose holds the size MapAnything's metres are scaled by: taken out of the turn, put into the depth.
            cam = pose.copy()
            cam[:3, :3] /= size
            cam[:3, 3] -= middle
            depth = o3d.t.geometry.Image(o3c.Tensor((depth_of(frame, k) * size).astype(np.float32))).to(device)
            image = o3d.t.geometry.Image(o3c.Tensor(frame["image"][k].astype(np.float32) / 255)).to(device)
            lens, seen_from = o3c.Tensor(frame["lens"][k].astype(np.float64)), o3c.Tensor(np.linalg.inv(cam))
            blocks = volume.compute_unique_block_coordinates(depth, lens, seen_from, 1.0, WEAVE_FARTHEST)
            volume.integrate(blocks, depth, image, lens, lens, seen_from, 1.0, WEAVE_FARTHEST, TRUNCATE / VOXEL)
        piece = volume.extract_triangle_mesh(weight_threshold=WEIGHT_LEAST).to_legacy()
        v, t = np.asarray(piece.vertices), np.asarray(piece.triangles)
        if not len(t):
            continue
        inside = ((v[t].mean(axis=1)[:, :2] >= low) & (v[t].mean(axis=1)[:, :2] < low + SQUARE)).all(axis=1)
        places.append(v)
        tints.append(np.asarray(piece.vertex_colors))
        corners.append(t[inside] + count)
        count += len(v)
        print(f"square {key}: {len(near)} photos, {inside.sum()} triangles", flush=True)
        del volume
    surface = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.concatenate(places)),
                                        o3d.utility.Vector3iVector(np.concatenate(corners)))
    surface.vertex_colors = o3d.utility.Vector3dVector(np.concatenate(tints))
    surface.remove_unreferenced_vertices()
    surface.merge_close_vertices(VOXEL / 10)
    print(f"woven: {len(surface.triangles)} triangles", flush=True)
    pieces, sizes, _ = surface.cluster_connected_triangles()
    pieces, sizes = np.asarray(pieces), np.asarray(sizes)
    surface.remove_triangles_by_mask(sizes[pieces] < SMALLEST_PIECE)
    surface.remove_unreferenced_vertices()
    print(f"without small loose pieces: {len(surface.triangles)} triangles", flush=True)

    places = np.asarray(surface.vertices) + middle
    tints = (np.clip(np.asarray(surface.vertex_colors), 0, 1) * 255).astype(np.uint8)
    corners = np.asarray(surface.triangles)
    frame = east_north_up(places)
    enu = frame["enu"](places)
    target = OUT / f"{args.area}-street" / "tiles3d"
    target.mkdir(parents=True, exist_ok=True)
    for old in target.glob("*.glb"):
        old.unlink()
    centre = enu[corners].mean(axis=1)
    square = np.floor(centre[:, :2] / SQUARE).astype(int)
    children = []
    for key in np.unique(square, axis=0):
        part = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(enu),
                                         o3d.utility.Vector3iVector(corners[(square == key).all(axis=1)]))
        part.vertex_colors = o3d.utility.Vector3dVector(tints / 255.0)
        part.remove_unreferenced_vertices()
        if len(part.triangles) > TRIANGLES_PER_SQUARE:
            part = part.simplify_quadric_decimation(TRIANGLES_PER_SQUARE)
        p = np.asarray(part.vertices)
        name = f"w{key[0]}_{key[1]}.glb"
        (target / name).write_bytes(surface_glb(y_up(p), (np.asarray(part.vertex_colors) * 255).round().astype(np.uint8),
                                                np.asarray(part.triangles)))
        low, high = p.min(axis=0), p.max(axis=0)
        mid, half = (low + high) / 2, (high - low) / 2 + 0.01
        children.append({"boundingVolume": {"box": [*mid, half[0], 0, 0, 0, half[1], 0, 0, 0, half[2]]},
                         "geometricError": 0, "content": {"uri": name}})
    write_tileset(args, target, frame, enu, places, children, credit,
                  "Surface: woven from MapAnything (Meta, Apache 2.0) depths of photos by ")
    print(f"{len(children)} squares of woven surface, to {target.relative_to(REPO)}")


def laid_rides(args):
    """
    The rides that fit, laid on the map: each photo's camera, who took them, and
    the points with their colours. Laying takes minutes: kept for the next time.
    """
    import pickle
    laid = OUT / f"{args.area}-street" / "laid.pickle"
    if laid.exists():
        kept = pickle.loads(laid.read_bytes())
        if kept["rides"] == args.ride:
            return kept["cameras"], kept["credit"], kept["points"], kept["colours"], kept["photos"]
    cameras, credit, points, colours, photos = [], set(), [], [], []
    for ride in args.ride:
        print(f"== {ride}", flush=True)
        p, c, whose, share, frames, photo = lay_ride(argparse.Namespace(**{**vars(args), "ride": ride}))
        if share < KEEP_SHARE:
            print("left out: too few of its points on walls to tell where it is")
            continue
        cameras += frames
        credit |= whose
        points.append(p)
        colours.append(c)
        photos.append(photo + 100000 * len(photos))   # one number per photo, over all rides
    points, colours, photos = np.concatenate(points), np.concatenate(colours), np.concatenate(photos)
    laid.parent.mkdir(parents=True, exist_ok=True)
    laid.write_bytes(pickle.dumps({"rides": args.ride, "cameras": cameras, "credit": credit,
                                   "points": points, "colours": colours, "photos": photos}))
    return cameras, credit, points, colours, photos


def paint(args):
    """
    The laser's walls painted with the rides' points: every point that lies on a
    wall (within WALL_NEAR of it) colours the wall there. The shape stays the
    laser's; the photos, all of them together, give only the colour. Written as
    out/<area>/facades-street.npz, for scripts/mesh.py --facades facades-street.npz.
    """
    import cv2
    import rasterio
    import shapely
    from shapely.geometry.polygon import orient
    sys.path.insert(0, str(REPO / "scripts"))
    from mesh import polygons
    from surface import ground_under, read_footprints
    from walls import drawn
    from wallcheck import WALL_SHORTEST
    cameras, credit, points, colours, photos = laid_rides(args)
    footprints, _ = read_footprints(OUT / args.area / "buildings.geojson", "EPSG:3006")
    # Each photo by its number (as in photos): its camera on the map, its lens at full size, its file.
    rides = list(dict.fromkeys(run.parent.name for run, *_ in cameras))
    views_of, cams = {}, {}
    for run, n, pose, size in cameras:
        if run not in views_of:
            views_of[run] = json.loads((run / "views.json").read_text())["views"]
        view = views_of[run][n]
        number = int(view["file"][:4]) + 100000 * rides.index(run.parent.name)
        cams[number] = (run / view["file"], pose[:3, :3] / size, pose[:3, 3].copy(), np.array(view["lens"]))
    kept = {}

    def photo_of(number):
        """The photo at full size, Mapillary's reading of it, and where it was taken from."""
        if number not in kept:
            if len(kept) > 30:
                kept.pop(next(iter(kept)))
            path, turn, seat, lens = cams[number]
            image = cv2.imread(str(path))
            kinds = path.with_suffix(".kinds.png")
            kinds = cv2.imread(str(kinds), cv2.IMREAD_GRAYSCALE) if kinds.exists() else None
            kept[number] = (None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB), kinds, turn, seat, lens)
        return kept[number]
    west, south = points[:, :2].min(axis=0) - 5
    east, north = points[:, :2].max(axis=0) + 5
    with rasterio.open(OUT / args.area / "surface.tif") as src:
        window = rasterio.windows.from_bounds(west, south, east, north, src.transform).round_offsets().round_lengths()
        surface = src.read(1, window=window)
        grid = src.window_transform(window)
    ground = ground_under(sorted((SOURCE / args.area / "ground").glob("*.tif")), "EPSG:3006", grid, surface.shape)

    def at(raster, xy):
        row = np.clip(((grid.f - xy[:, 1]) / -grid.e).astype(int), 0, raster.shape[0] - 1)
        col = np.clip(((xy[:, 0] - grid.c) / grid.a).astype(int), 0, raster.shape[1] - 1)
        return raster[row, col]

    # The points, sorted into squares of BIN metres, to find those near a wall fast.
    BIN = 2.0
    key = np.floor((points[:, :2] - [west, south]) / BIN).astype(np.int64)
    code = key[:, 0] * 100000 + key[:, 1]
    order = np.argsort(code)
    code = code[order]

    walls, pictures, painted = [], [], 0
    skipped = {"few points near": 0, "few points on it": 0, "no height": 0, "too little seen": 0, "too dark": 0}
    shares = []
    for index in np.flatnonzero(shapely.intersects(footprints, shapely.box(west, south, east, north))):
        for polygon in polygons(footprints[index]):
            ring = shapely.get_coordinates(orient(polygon, 1.0).exterior)
            for a, b in zip(ring[:-1], ring[1:]):
                long = float(np.hypot(*(b - a)))
                if long < WALL_SHORTEST:
                    continue
                ahead = (b - a) / long
                out = np.array([ahead[1], -ahead[0]])  # the outline goes round anticlockwise: outside is right
                low = np.floor((np.minimum(a, b) - WALL_NEAR - [west, south]) / BIN).astype(int)
                high = np.floor((np.maximum(a, b) + WALL_NEAR - [west, south]) / BIN).astype(int)
                near = []
                for i in range(low[0], high[0] + 1):
                    first = np.searchsorted(code, i * 100000 + low[1])
                    last = np.searchsorted(code, i * 100000 + high[1] + 1)
                    near.append(order[first:last])
                near = np.concatenate(near)
                if len(near) < 200:
                    skipped["few points near"] += 1
                    continue
                d = points[near, :2] - a
                along, before = d @ ahead, d @ out
                # The rides lie up to a metre or two off the laser's walls: the wall in the points is
                # where most of them stand in one plane, within WALL_SEARCH of the laser's.
                close = (along >= 0) & (along < long) & (np.abs(before) < WALL_SEARCH)
                if close.sum() < 200:
                    skipped["few points on it"] += 1
                    continue
                counts, edges = np.histogram(before[close], bins=np.arange(-WALL_SEARCH, WALL_SEARCH + 0.01, 0.1))
                plane = edges[np.convolve(counts, np.ones(5), "same").argmax()] + 0.05
                on = close & (np.abs(before - plane) < WALL_NEAR)
                if on.sum() < 200:
                    skipped["few points on it"] += 1
                    continue
                # From the ground at its lowest to the roof's edge at its highest, as scripts/mesh.py stands it.
                spots = a + np.outer(np.linspace(0.05, 0.95, 20) * long, ahead)
                bottom = float(np.nanmin(at(ground, spots + out * 0.5))) - 0.5
                top = float(np.nanmax(at(surface, spots - out * 0.5)))
                if not np.isfinite(top - bottom) or top - bottom < 2:
                    skipped["no height"] += 1
                    continue
                rows, cols = int(np.ceil((top - bottom) * PAINT_PIXELS)), int(np.ceil(long * PAINT_PIXELS))
                tall, wide = rows * SHARP // PAINT_PIXELS, cols * SHARP // PAINT_PIXELS
                p = points[near[on]]
                r = np.clip(((top - p[:, 2]) * PAINT_PIXELS).astype(int), 0, rows - 1)
                c = np.clip((along[on] * PAINT_PIXELS).astype(int), 0, cols - 1)
                inside = (p[:, 2] <= top) & (p[:, 2] >= bottom)
                r, c, whose = r[inside], c[inside], photos[near[on]][inside]
                # The wall, a spot per pixel of the picture, where the points say its plane is.
                across = (np.arange(wide) + 0.5) / SHARP
                down = (np.arange(tall) + 0.5) / SHARP
                spots = np.empty((tall, wide, 3))
                spots[..., :2] = a + np.multiply.outer(across, ahead)[None] + out * plane
                spots[..., 2] = (top - down)[:, None]
                # Photo by photo, the one with most points on the wall first (nearest, most from in front).
                # The points say where this photo sees the wall and nothing in front of it; the colour is
                # then taken from the photo itself at full size, where Mapillary reads it as a building.
                picture = np.zeros((tall, wide, 3))
                seen = np.zeros((tall, wide), bool)
                numbers, counts = np.unique(whose, return_counts=True)
                for number in numbers[np.argsort(-counts)]:
                    if number not in cams:
                        continue
                    mine = whose == number
                    count = np.zeros((rows, cols), np.uint8)
                    count[r[mine], c[mine]] = 1
                    # Where the points are, roughly: the edges are drawn by Mapillary's reading, not by them.
                    has = cv2.dilate(cv2.morphologyEx(count, cv2.MORPH_CLOSE, np.ones((COVER, COVER), np.uint8)),
                                     np.ones((5, 5), np.uint8))
                    has = cv2.resize(has, (wide, tall), interpolation=cv2.INTER_NEAREST).astype(bool)
                    image, kinds, turn, seat, lens = photo_of(number)
                    if image is None:
                        continue
                    seen_from = (spots - seat) @ turn
                    depth = seen_from[..., 2]
                    u = (lens[0, 0] * seen_from[..., 0] / np.maximum(depth, 1e-3) + lens[0, 2]).astype(np.float32)
                    v = (lens[1, 1] * seen_from[..., 1] / np.maximum(depth, 1e-3) + lens[1, 2]).astype(np.float32)
                    facing = -((spots[..., :2] - seat[:2]) @ out) / np.linalg.norm(spots - seat, axis=-1)
                    ok = (has & (depth > NEAREST) & (u >= 0) & (u < image.shape[1] - 1) & (v >= 0)
                          & (v < image.shape[0] - 1) & (facing > FACING_LEAST))
                    if kinds is not None:
                        ok &= cv2.remap(kinds, u, v, cv2.INTER_NEAREST, borderValue=0) == HOUSE_KIND
                    colour = cv2.remap(image, u, v, cv2.INTER_LINEAR).astype(float)
                    # Photos are lit and exposed each their own way: brought to the colours painted already.
                    both = ok & seen
                    if both.sum() > 400:
                        gain = np.median(picture[both], axis=0) / np.maximum(np.median(colour[both], axis=0), 1)
                        colour *= np.clip(gain, 0.75, 1.33)
                    # Only what this photo adds in pieces of its own, not crumbs round what is painted already.
                    new = (ok & ~seen).astype(np.uint8)
                    _, label, stats, _ = cv2.connectedComponentsWithStats(new, connectivity=4)
                    big = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= PIECE_LEAST * SHARP ** 2)
                    new = np.isin(label, big[big > 0])
                    if new.sum() < PAINT_LEAST * new.size:
                        continue
                    picture[new] = colour[new]
                    seen |= new
                shares.append(seen.mean())
                if seen.mean() < PAINT_SEEN:
                    skipped["too little seen"] += 1
                    continue
                picture = np.clip(picture, 0, 255).astype(np.uint8)
                if np.median(picture[seen].mean(axis=1)) < DARKEST:
                    skipped["too dark"] += 1   # in deep shadow or at dusk: the drawn wall looks better
                    continue
                rows, cols = tall, wide
                # Small gaps: from round them (worked out small, it is slow at full size).
                small = cv2.resize(picture, (cols // 4 + 1, rows // 4 + 1), interpolation=cv2.INTER_AREA)
                hole = cv2.resize((~seen).astype(np.uint8), (cols // 4 + 1, rows // 4 + 1), interpolation=cv2.INTER_NEAREST)
                small = cv2.inpaint(small, hole, 3, cv2.INPAINT_TELEA)
                picture = np.where(seen[..., None], picture, cv2.resize(small, (cols, rows), interpolation=cv2.INTER_LINEAR))
                # Large stretches no photo showed: drawn as scripts/mesh.py draws walls without a photo
                # (scripts/walls.py), in the colour the photos give this one, the seam softened.
                colour = np.median(picture[seen], axis=0)
                plan = cv2.resize(drawn(long, top - bottom, colour).transpose(1, 2, 0), (cols, rows),
                                  interpolation=cv2.INTER_NEAREST)
                blend = np.clip(cv2.distanceTransform((~seen).astype(np.uint8), cv2.DIST_L2, 3) / (SHARP * 0.5), 0, 1)
                picture = (picture * (1 - blend[..., None]) + plan * blend[..., None]).astype(np.uint8)
                walls.append((index, *a, *b, top, bottom, rows, cols))
                pictures.append(picture.transpose(2, 0, 1).ravel())
                painted += 1
    target = OUT / args.area / "facades-street.npz"
    notice = f"Facades: MapAnything (Meta, Apache 2.0) points from photos by {', '.join(sorted(credit))} via Mapillary, processed, CC BY SA 4.0"
    np.savez_compressed(target, walls=np.array(walls, float), pixels=np.concatenate(pictures), notice=notice)
    print(f"{painted} walls painted, to {target.relative_to(REPO)}; left plain: {skipped}; "
          f"share seen, quartiles: {np.percentile(shares, [25, 50, 75]).round(2) if shares else '-'}")


def east_north_up(points):
    """Metres east, north and up from the points' middle, and where that middle is on the globe."""
    from pyproj import Transformer
    from mesh import ecef
    to_lonlat = Transformer.from_crs("EPSG:3006", 4326, always_xy=True)
    mx, my = points[:, :2].mean(axis=0)
    mz = float(np.median(points[:, 2]))
    lon0, lat0 = to_lonlat.transform(mx, my)
    origin = ecef(lon0, lat0, mz)[0]
    lo, la = np.radians(lon0), np.radians(lat0)
    axes = np.array([[-np.sin(lo), np.cos(lo), 0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]]).T

    def enu(p):
        lon, lat = to_lonlat.transform(p[:, 0], p[:, 1])
        return (ecef(np.asarray(lon), np.asarray(lat), p[:, 2]) - origin) @ axes
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = axes, origin
    return {"enu": enu, "transform": transform, "middle": [lon0, lat0, mz], "to_lonlat": to_lonlat}


def write_tileset(args, target, frame, enu, points, children, credit, what):
    """The tileset: the laser's model as its own tileset, and the street's squares beside it."""
    to_lonlat = frame["to_lonlat"]
    low, high = enu.min(axis=0), enu.max(axis=0)
    middle, half = (low + high) / 2, (high - low) / 2 + 1
    laser = json.loads((OUT / args.area / "tiles3d" / "tileset.json").read_text())
    copyright = what + ", ".join(sorted(credit)) + " via Mapillary, CC BY-SA 4.0 | Laser model: " + laser["asset"].get("copyright", "")
    # The laser's model is its own tileset, with its own place on the globe: the root here has none.
    west, south = np.radians(to_lonlat.transform(points[:, 0].min() - 3000, points[:, 1].min() - 3000))
    east, north = np.radians(to_lonlat.transform(points[:, 0].max() + 3000, points[:, 1].max() + 3000))
    everywhere = {"region": [float(west), float(south), float(east), float(north), -100.0, 500.0]}
    tileset = {
        "asset": {"version": "1.1", "generator": "open-skyline streetcloud.py", "copyright": copyright,
                  "extras": {"middle": frame["middle"]}},
        "geometricError": 500,
        "root": {
            "boundingVolume": everywhere, "geometricError": 500, "refine": "ADD",
            "children": [
                {"boundingVolume": everywhere, "geometricError": 256,
                 "content": {"uri": f"../../{args.area}/tiles3d/tileset.json"}},
                {"boundingVolume": {"box": [*middle, half[0], 0, 0, 0, half[1], 0, 0, 0, half[2]]},
                 "transform": frame["transform"].T.ravel().tolist(),
                 "geometricError": 60, "refine": "ADD", "children": children},
            ],
        },
    }
    (target / "tileset.json").write_text(json.dumps(tileset))


def surface_glb(positions, colours, triangles):
    """A glTF of coloured triangles, shown as they are, without light, from both sides."""
    import struct
    places = positions.astype(np.float32)
    rgba = np.full((len(colours), 4), 255, np.uint8)
    rgba[:, :3] = colours
    corners = triangles.astype(np.uint32)
    binary = places.tobytes() + rgba.tobytes() + corners.tobytes()
    document = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "materials": [{"extensions": {"KHR_materials_unlit": {}}, "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 1}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2, "mode": 4, "material": 0}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": places.nbytes, "target": 34962},
                        {"buffer": 0, "byteOffset": places.nbytes, "byteLength": rgba.nbytes, "byteStride": 4, "target": 34962},
                        {"buffer": 0, "byteOffset": places.nbytes + rgba.nbytes, "byteLength": corners.nbytes, "target": 34963}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(places), "type": "VEC3",
             "min": places.min(axis=0).tolist(), "max": places.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5121, "normalized": True, "count": len(rgba), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5125, "count": corners.size, "type": "SCALAR"},
        ],
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(binary))
            + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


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
    p.add_argument("step", choices=("prepare", "prepare360", "infer", "build", "weave", "paint"))
    p.add_argument("--area", default="goteborg")
    p.add_argument("--bbox", help="west,south,east,north in WGS84 (prepare)")
    p.add_argument("--ride", required=True, action="append",
                   help="the ride as scripts/facades.py names it: m and Mapillary's sequence; may be given more than once")
    p.add_argument("--around", help="prepare: only the photos within --reach metres of this ride's way")
    p.add_argument("--reach", type=float, default=60.0)
    p.add_argument("--within", help="prepare360: only the photos within this west,south,east,north box")
    args = p.parse_args()
    if args.step in ("build", "weave", "paint"):
        return {"build": build, "weave": weave, "paint": paint}[args.step](args)
    for ride in args.ride:
        {"prepare": prepare, "prepare360": prepare_360, "infer": infer}[args.step](argparse.Namespace(**{**vars(args), "ride": ride}))


if __name__ == "__main__":
    main()
