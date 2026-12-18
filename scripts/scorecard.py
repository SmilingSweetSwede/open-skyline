#!/usr/bin/env python3
"""
One line of numbers for a build, to compare it with the one before.

Looking at the model says whether it is good; these numbers say whether a
change made it better or worse, on all of it and not only where one looked.
Each run adds a line to bench/scores.jsonl:

  walls           metres of wall on the houses round the pictured walls
  pictured        share of those metres that have a picture from a photo
  sky             share of the pictures' pixels that are sky
  sky_end         share of pictures with a fifth or more sky at one end
  sky_inside      share of pictures with a strip of sky from top to bottom inside them
  roofs_sure      the middle roof's confidence in its shape, 0 to 1
  roofs_planes    roofs built from planes found in the laser points
  lean            share of houses whose roof is drawn where the aerial photo shows it

Input:  out/<area>/facades.npz, roofs.json, lean.json, buildings.geojson, surface.tif
Output: a line in bench/scores.jsonl, and the same on the screen

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/scorecard.py --area uppsala --commit $(git rev-parse --short HEAD) --label "what was changed"
"""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

import numpy as np
import rasterio
import shapely

from facades import PIXELS, is_sky
from surface import read_footprints

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "out"
SCORES = REPO / "bench" / "scores.jsonl"

END = 1.5          # metres at each end of a picture that count as its end
END_SKY = 0.2      # share of sky there that is too much
STRIP = 0.5        # metres: a strip of sky this wide, top to bottom, is a gap between houses
STRIP_SKY = 0.7    # share of a column that is sky for it to belong to such a strip


def wall_pictures(path):
    """The walls of a facades file and their pictures (colours, rows, columns)."""
    with np.load(path) as stored:
        walls, pixels = stored["walls"], stored["pixels"]
    sizes = walls[:, 7:9].astype(int)
    ends = np.concatenate([[0], np.cumsum(3 * sizes[:, 0] * sizes[:, 1])])
    return walls, [pixels[ends[n]:ends[n + 1]].reshape(3, *sizes[n]) for n in range(len(walls))]


def picture_faults(patch):
    """What is wrong with one wall's picture: its share of sky, sky at an end, a strip of sky inside."""
    sky = is_sky(patch)
    end = min(max(2, int(END * PIXELS)), sky.shape[1] // 3)
    columns = sky.mean(axis=0) > STRIP_SKY
    inner = columns[end:sky.shape[1] - end]
    run, longest = 0, 0
    for column in inner:
        run = run + 1 if column else 0
        longest = max(longest, run)
    return float(sky.mean()), bool(max(sky[:, :end].mean(), sky[:, -end:].mean()) >= END_SKY), bool(longest >= STRIP * PIXELS)


def score(area):
    out = OUT / area
    numbers = {}
    if (out / "facades.npz").exists():
        walls, pictures = wall_pictures(out / "facades.npz")
        with rasterio.open(out / "surface.tif") as src:
            crs = src.crs
        footprints, _ = read_footprints(out / "buildings.geojson", crs)
        box = shapely.box(walls[:, [1, 3]].min(), walls[:, [2, 4]].min(), walls[:, [1, 3]].max(), walls[:, [2, 4]].max())
        near = shapely.STRtree(footprints).query(box, predicate="intersects")
        total = float(shapely.length(footprints[near]).sum())
        faults = np.array([picture_faults(patch) for patch in pictures])
        numbers.update(
            walls=round(total), pictures=len(walls),
            pictured=round(float(np.hypot(walls[:, 3] - walls[:, 1], walls[:, 4] - walls[:, 2]).sum()) / total, 4),
            sky=round(float(faults[:, 0].mean()), 4), sky_end=round(float(faults[:, 1].mean()), 4),
            sky_inside=round(float(faults[:, 2].mean()), 4))
    if (out / "roofs.json").exists():
        parts = [part for roof in json.loads((out / "roofs.json").read_text()) for part in roof]
        numbers.update(roofs_sure=round(statistics.median(part["confidence"] for part in parts), 3),
                       roofs_planes=sum(part["type"] == "planes" for part in parts))
    if (out / "lean.json").exists():
        leans = np.array(json.loads((out / "lean.json").read_text()))
        numbers.update(lean=round(float(np.any(leans != 0, axis=1).mean()), 4))
    return numbers


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--label", default="", help="what was changed since the line before")
    p.add_argument("--commit", default="", help="the commit that was built, where git is not at hand (as in the image)")
    p.add_argument("--dry", action="store_true", help="only show the numbers, add no line")
    args = p.parse_args()
    try:
        commit = args.commit or subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                               capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = args.commit
    line = {"area": args.area, "commit": commit, "label": args.label, **score(args.area)}
    before = [json.loads(row) for row in SCORES.read_text().splitlines()] if SCORES.exists() else []
    before = [row for row in before if row["area"] == args.area]
    for key, value in line.items():
        was = before[-1].get(key) if before else None
        change = f"   (was {was})" if isinstance(value, (int, float)) and was is not None and was != value else ""
        print(f"{key:14}{value}{change}")
    if not args.dry:
        SCORES.parent.mkdir(exist_ok=True)
        with SCORES.open("a") as file:
            file.write(json.dumps(line) + "\n")


if __name__ == "__main__":
    main()
