#!/usr/bin/env python3
"""
Work out exactly where each street-level photo was taken, from the photos
themselves.

A photo's recorded position comes from a phone-grade GPS, some metres off,
and its direction from a compass. But the photos of one ride show the same
houses from spots a few metres apart, and that is enough to work out where
the camera was at each of them, relative to the others, to within
centimetres: structure from motion. COLMAP does it.

What comes out has no place in the world yet: it floats, at an unknown
size and turned any way. It is laid on the recorded positions as a whole,
by one move, one turn and one size, so that the GPS errors of all the
photos even out. scripts/facades.py then settles the last metres against
the surface model, again moving the ride as one stiff piece.

Input:  the Panoramax catalogue; the photos are fetched at full size and
        kept in data/<area>/panoramax/sharp/. data/<area>/ground/*.tif.
Output: out/<area>/cameras.json: for each photo its place in the grid,
        its direction, how far it leans, and which way.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/match_photos.py --area uppsala --bbox 17.630,59.856,17.640,59.860
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import laspy
import numpy as np
import pycolmap
from pycolmap import panorama
from pyproj import Proj, Transformer

from facades import CAMERA_HEIGHT, find_photos, get, ground_heights

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

FEWEST = 10        # photos a ride needs to be worth matching
LEANING = 2.0      # degrees: a piece whose photos lean more than this, typically, is not believed
OFF = 3.0          # times the typical distance to its recorded position beyond which a photo's GPS is not trusted


def upright(ups):
    """The turn that stands the photos' typical up straight: the camera sits level on the bike,
    and a ride along one street cannot tell COLMAP which way it should roll."""
    up = ups.mean(axis=0)
    up /= np.linalg.norm(up)
    axis = np.cross(up, [0.0, 0.0, 1.0])
    s, c = np.linalg.norm(axis), up[2]
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]) / s
    return np.eye(3) + s * k + (1 - c) * k @ k


def laid_upright(points, ups, targets):
    """Like laid_on, but turning only about the vertical once the photos stand upright."""
    stand = upright(ups)
    points = points @ stand.T
    a, b = points.mean(axis=0), targets.mean(axis=0)
    u, d, vt = np.linalg.svd((targets - b)[:, :2].T @ (points - a)[:, :2] / len(points))
    sign = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    flat = u @ sign @ vt
    size = float((d * np.diag(sign)).sum() / ((points - a)[:, :2] ** 2).sum(axis=1).mean())
    turn = np.eye(3)
    turn[:2, :2] = flat
    turn = turn @ stand
    return size, turn, b - size * turn @ (stand.T @ a)


def laid_on(points, targets):
    """The move, turn and size that lay points on targets as well as can be: size, turn (3x3), move."""
    a, b = points.mean(axis=0), targets.mean(axis=0)
    u, d, vt = np.linalg.svd((targets - b).T @ (points - a) / len(points))
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    turn = u @ sign @ vt
    size = float((d * np.diag(sign)).sum() / ((points - a) ** 2).sum(axis=1).mean())
    return size, turn, b - size * turn @ a


def match(ride, photos, folder, again=True):
    """One ride's photos through COLMAP. COLMAP may split a ride into pieces
    it could not join; returns one dict per piece, largest first, with for
    each photo placed its centre, forward and up in that piece's own space."""
    work = folder / "matched" / ride
    names = work / "photos.json"
    if not again and (work / "sparse_equirectangular").exists() and names.exists() \
            and json.loads(names.read_text()) == [q["id"] for q in photos]:
        return pieces(work)
    if work.exists():
        shutil.rmtree(work)
    (work / "photos").mkdir(parents=True)
    names.write_text(json.dumps([q["id"] for q in photos]))
    sharp = folder / "sharp"
    sharp.mkdir(exist_ok=True)
    for order, q in enumerate(photos):
        source = sharp / f"{q['id']}.jpg"
        if not source.exists():
            source.write_bytes(get(q["sharp"]))
            time.sleep(0.5)  # the photos are on a volunteer's server
        # Named by the order they were taken in: neighbours are matched first.
        try:
            os.link(source, work / "photos" / f"{order:05d}.jpg")
        except OSError:
            shutil.copy(source, work / "photos" / f"{order:05d}.jpg")
    # COLMAP's own way with 360° pictures: each is cut into four ordinary
    # views that sit together as a rig round one point, the views are matched
    # and placed, and the result is turned back into one pose per picture.
    panorama.reconstruct(work / "photos", work, panorama.PanoramaReconstructionOptions(
        render_type=panorama.PanoRenderType.PERSPECTIVE_NON_OVERLAPPING, use_gpu=False, show_progress=False))
    return pieces(work)


def pieces(work):
    models = [pycolmap.Reconstruction(m) for m in sorted((work / "sparse_equirectangular").glob("*")) if m.is_dir()]
    found, taken = [], set()
    for model in sorted(models, key=lambda m: -m.num_reg_images()):
        placed = {}
        for image in model.images.values():
            n = int(image.name[:5])
            if not image.has_pose or n in taken:
                continue
            pose = image.cam_from_world() if callable(image.cam_from_world) else image.cam_from_world
            turn = pose.rotation.matrix().T          # the camera's axes in COLMAP's space: right, down, forward
            centre = -turn @ np.asarray(pose.translation).ravel()
            placed[n] = (centre, turn[:, 2], -turn[:, 1])
        taken |= set(placed)
        found.append(placed)
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", required=True, help="west,south,east,north in WGS84")
    p.add_argument("--sequence", help="match only the photos of this Panoramax sequence (collection id)")
    p.add_argument("--reuse", action="store_true", help="use COLMAP's earlier result for a ride if there is one")
    args = p.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]
    folder = SOURCE / args.area
    lasers = sorted((folder / "laser").glob("*.laz"))
    tifs = sorted((folder / "ground").glob("*.tif"))
    if not lasers or not tifs:
        sys.exit("Run scripts/fetch_sweden.py first.")
    with laspy.open(lasers[0]) as reader:
        crs = reader.header.parse_crs().to_2d()
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    north = Proj(crs).get_factors((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2).meridian_convergence

    photos = find_photos(bbox, args.sequence)
    if not photos:
        sys.exit("No usable Panoramax photos in that area.")
    target = OUT / args.area / "cameras.json"
    cameras = json.loads(target.read_text()) if target.exists() else {}
    (folder / "panoramax").mkdir(exist_ok=True)
    for ride in sorted({q["ride"] for q in photos}):
        members = sorted((q for q in photos if q["ride"] == ride), key=lambda q: q["time"])
        if len(members) < FEWEST:
            continue
        found = match(ride, members, folder / "panoramax", again=not args.reuse)
        for key in [k for k, c in cameras.items() if c.get("ride") == ride]:
            del cameras[key]  # what an earlier run said about this ride
        for number, placed in enumerate(found):
            if len(placed) < FEWEST:
                print(f"ride {ride[:8]} piece {number}: {len(placed)} photos, too few to place")
                continue
            order = sorted(placed)
            x, y = to_grid.transform([members[n]["lon"] for n in order], [members[n]["lat"] for n in order])
            recorded = np.column_stack([x, y, ground_heights(tifs, np.array(x), np.array(y)) + CAMERA_HEIGHT])
            centres = np.array([placed[n][0] for n in order])
            ups = np.array([placed[n][2] for n in order])
            trusted = np.isfinite(recorded).all(axis=1)
            for _ in range(3):  # first with all, then without the photos that land far from their GPS
                size, turn, move = laid_upright(centres[trusted], ups[trusted], recorded[trusted])
                apart = np.hypot(*(size * centres @ turn.T + move - recorded)[:, :2].T)
                trusted = np.isfinite(apart) & (apart < max(OFF * np.nanmedian(apart), 2.0))
            leans = []
            for k, n in enumerate(order):
                if not trusted[k]:
                    continue  # COLMAP put it where it cannot have been
                place = size * turn @ centres[k] + move
                forward, up = turn @ placed[n][1], turn @ placed[n][2]
                lean = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
                leans.append(lean)
                cameras[members[n]["id"]] = {
                    "x": round(float(place[0]), 3), "y": round(float(place[1]), 3), "z": round(float(place[2]), 3),
                    # as Panoramax gives it: degrees from true north
                    "azimuth": round(float(np.degrees(np.arctan2(forward[0], forward[1])) + north) % 360, 2),
                    "lean": round(lean, 2), "ride": ride, "piece": number,
                    # the whole direction, in the grid (east, north, up): the photo's middle looks along
                    # forward, and its top is towards up. What looks up at a spire needs the lean too.
                    "forward": [round(float(v), 5) for v in forward], "up": [round(float(v), 5) for v in up],
                }
            if np.median(leans) > LEANING:
                for k, n in enumerate(order):
                    cameras.pop(members[n]["id"], None)
                print(f"ride {ride[:8]} piece {number}: {len(placed)} photos leaning {np.median(leans):.1f}°, not believed")
                continue
            turned = np.array([(cameras[members[n]["id"]]["azimuth"] - members[n]["azimuth"] + 180) % 360 - 180
                               for k, n in enumerate(order) if trusted[k]])
            apart = apart[trusted]
            print(f"ride {ride[:8]} piece {number}: {int(trusted.sum())} of {len(members)} photos (nos {order[0]}-{order[-1]}); "
                  f"{np.median(apart):.1f} m from their recorded positions (typical), most {apart.max():.1f} m; "
                  f"direction {np.median(turned):+.1f}° from the recorded (typical), spread {turned.std():.1f}°; "
                  f"leaning {np.median(leans):.1f}° (typical), most {max(leans):.1f}°")
    target.write_text(json.dumps(cameras, indent=0))
    print(f"{len(cameras)} photos, to out/{args.area}/cameras.json")


if __name__ == "__main__":
    main()
