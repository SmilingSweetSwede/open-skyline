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
                (the camera is seldom at the 2 m taken);
             3. moved and turned as a whole until most of its points standing
                3 m or more above the ground lie on the footprints' walls
                (scripts/wallcheck.place), where that fits well.
           Then only pixels 3-25 m from their camera, every point thinned to
           one per POINT_CELL, cut in squares, written as 3D Tiles. The
           laser's model of the area is shown with it, for comparison.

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
NEAREST = 3.0         # metres from its camera that a pixel must be: closer is the car, the bonnet, the hand
FARTHEST = 25.0       # metres: further, the depth is too rough
RAISED = 3.0          # metres above the ground: points higher are on walls, mostly
POINT_CELL = 0.05     # metres: one point kept in each cube of this side
SQUARE = 40.0         # metres: the side of a tile's square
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
    starts = list(range(0, max(len(usable) - OVERLAP, 1), CHUNK - OVERLAP))
    for n, start in enumerate(starts):
        run = folder / f"run{n:02d}"
        run.mkdir(parents=True, exist_ok=True)
        views = []
        for k in range(start, min(start + CHUNK, len(usable))):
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
    print(f"{len(starts)} runs of up to {CHUNK} photos in {folder.relative_to(REPO)}")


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
            keep = f["mask"][0, ..., 0].cpu().numpy().astype(bool) & (depth > NEAREST) & (depth < FARTHEST)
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


def build(args):
    import rasterio
    import rasterio.windows
    import shapely
    from pyproj import Transformer
    from shapely.geometry.polygon import orient
    sys.path.insert(0, str(REPO / "scripts"))
    from mesh import ecef, polygons, y_up
    from surface import read_footprints
    from wallcheck import WALL_SHORTEST, place

    folder = SOURCE / args.area / "streets" / args.ride
    footprints, _ = read_footprints(OUT / args.area / "buildings.geojson", "EPSG:3006")
    surface_tif = OUT / args.area / "surface.tif"
    tifs = sorted((SOURCE / args.area / "ground").glob("*.tif"))
    kept_points, kept_colours, credit = [], [], set()
    for run in runs_of(folder):
        stored = run / "points.npz"
        if not stored.exists():
            continue
        views = json.loads((run / "views.json").read_text())
        x0, y0, z0 = views["origin"]
        given = np.array([v["pose"] for v in views["views"]])
        credit |= {v["by"] for v in views["views"]}
        with np.load(stored) as s:
            points, colours, poses = s["points"].astype(float), s["colours"], s["poses"]
        # 1. On Mapillary's cameras, all at once.
        move, size, off = fitted(poses, given)
        points = move(points) + [x0, y0, z0]
        # The laser's surface and ground round the run.
        west, south = points[:, :2].min(axis=0) - 10
        east, north = points[:, :2].max(axis=0) + 10
        with rasterio.open(surface_tif) as src:
            window = rasterio.windows.from_bounds(west, south, east, north, src.transform).round_offsets().round_lengths()
            surface = src.read(1, window=window)
            grid = src.window_transform(window)
        from surface import ground_under
        ground = ground_under(tifs, "EPSG:3006", grid, surface.shape)
        row = np.clip(((grid.f - points[:, 1]) / -grid.e).astype(int), 0, surface.shape[0] - 1)
        col = np.clip(((points[:, 0] - grid.c) / grid.a).astype(int), 0, surface.shape[1] - 1)
        # 2. Down onto the laser's ground: the open ground it sees, the lower part of it (no cars).
        open_ground = (surface[row, col] - ground[row, col] < 0.3) & np.isfinite(ground[row, col])
        above = points[:, 2] - ground[row, col]
        low = open_ground & (above < np.nanpercentile(above[open_ground], 60))
        lift = float(np.median(above[low])) if low.sum() > 1000 else 0.0
        points[:, 2] -= lift
        # 3. As a whole onto the walls, where they show.
        near = footprints[shapely.intersects(footprints, shapely.box(west, south, east, north))]
        walls = []
        for f in near:
            for polygon in polygons(f):
                ring = shapely.get_coordinates(orient(polygon.simplify(0.05), 1.0).exterior)
                walls += [shapely.LineString([a, b]) for a, b in zip(ring[:-1], ring[1:]) if np.hypot(*(b - a)) >= WALL_SHORTEST]
        raised = points[points[:, 2] - ground[row, col] > RAISED][::20, :2]
        note = "not moved onto walls"
        if walls and len(raised) > 500:
            walls = np.array(walls)
            moved, (share, dx, dy, degrees) = place(raised, walls, shapely.STRtree(walls))
            if moved is not None:
                middle = raised.mean(axis=0)
                t = np.radians(degrees)
                rel = points[:, :2] - middle
                points[:, :2] = middle + np.column_stack([rel[:, 0] * np.cos(t) - rel[:, 1] * np.sin(t) + dx,
                                                          rel[:, 0] * np.sin(t) + rel[:, 1] * np.cos(t) + dy])
                note = f"moved {dx:+.1f} m east, {dy:+.1f} m north, turned {degrees:+.1f}°: {share:.0%} on walls"
        print(f"{run.name}: cameras on Mapillary's within {off:.2f} m (size {size:.3f}); lowered {lift:.2f} m; {note}", flush=True)
        kept_points.append(points)
        kept_colours.append(colours)
    if not kept_points:
        sys.exit("No runs with points: run prepare and infer first.")
    points, colours = np.concatenate(kept_points), np.concatenate(kept_colours)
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
    keys = np.floor(enu[:, :2] / SQUARE).astype(int)
    children = []
    for key in np.unique(keys, axis=0):
        inside = (keys == key).all(axis=1)
        part, tint = enu[inside], colours[inside]
        name = f"p{key[0]}_{key[1]}.glb"
        (target / name).write_bytes(point_glb(y_up(part), tint))
        low, high = part.min(axis=0), part.max(axis=0)
        middle, half = (low + high) / 2, (high - low) / 2 + 0.01
        children.append({"boundingVolume": {"box": [*middle, half[0], 0, 0, 0, half[1], 0, 0, 0, half[2]]},
                         "geometricError": 0, "content": {"uri": name}})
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
                 "geometricError": 60, "refine": "ADD", "children": children},
            ],
        },
    }
    (target / "tileset.json").write_text(json.dumps(tileset))
    print(f"{len(children)} squares of points, to {target.relative_to(REPO)}; "
          f"viewer/cesium.html?area={args.area}-street")


def point_glb(positions, colours):
    """A glTF of points: places (float) and colours (bytes), shown as they are, without light."""
    import struct
    rgba = np.column_stack([colours, np.full(len(colours), 255, np.uint8)]).astype(np.uint8)
    binary = positions.astype(np.float32).tobytes() + rgba.tobytes()
    document = {
        "asset": {"version": "2.0"},
        "extensionsUsed": ["KHR_materials_unlit"],
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "materials": [{"extensions": {"KHR_materials_unlit": {}},
                       "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 1}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "mode": 0, "material": 0}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": positions.size * 4},
                        {"buffer": 0, "byteOffset": positions.size * 4, "byteLength": rgba.size}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3",
             "min": positions.min(axis=0).tolist(), "max": positions.max(axis=0).tolist()},
            {"bufferView": 1, "componentType": 5121, "normalized": True, "count": len(rgba), "type": "VEC4"},
        ],
    }
    text = json.dumps(document, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    return (struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(binary))
            + struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("step", choices=("prepare", "infer", "build"))
    p.add_argument("--area", default="goteborg")
    p.add_argument("--bbox", help="west,south,east,north in WGS84 (prepare)")
    p.add_argument("--ride", required=True, help="the ride as scripts/facades.py names it: m and Mapillary's sequence")
    args = p.parse_args()
    {"prepare": prepare, "infer": infer, "build": build}[args.step](args)


if __name__ == "__main__":
    main()
