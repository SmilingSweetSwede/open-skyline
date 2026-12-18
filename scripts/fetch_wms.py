#!/usr/bin/env python3
"""
Fetch an orthophoto from a map service (WMS), as GeoTIFF files.

Lantmäteriet's free orthophoto has pixels of 0.16 m. Many municipalities
publish a finer one of their own as open data, served as a WMS: a service
that draws any piece of the photo on request. This asks for the area piece
by piece at the photo's own pixel size and stores each piece as a GeoTIFF,
in the same folder and the same grid as Lantmäteriet's, so that every later
step reads it with nothing changed.

Photos already in the folder are moved aside, to data/<area>/ortho-before,
not deleted: the steps read every photo in data/<area>/ortho, and two photos
of the same place would be mixed.

Input:  data/<area>/manifest.json for the area's box (or --bbox)
Output: data/<area>/ortho/wms_<east>_<north>.tif and source.json beside them

Usage:
  docker run --rm -v "$PWD":/repo -w /repo open-skyline \\
      python scripts/fetch_wms.py --area goteborg \\
      --url https://opengeodata.goteborg.se/services/ortofoto/wms/v1 \\
      --layer orto_2025 --licence CC0-1.0 --by "Göteborgs Stad"
"""

import argparse
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.transform import from_origin

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"

PIECE = 4000      # pixels along the side of one request
TRIES = 4         # times one piece is asked for before giving up
PAUSE = 1.0       # seconds between requests: the service is shared
AGENT = "open-skyline"


def pieces(west, south, east, north, pixel):
    """The boxes to ask for: whole pieces on a fixed grid, covering the area."""
    side = PIECE * pixel
    x0, y0 = np.floor(west / side) * side, np.floor(south / side) * side
    return [
        (float(x), float(y), float(x + side), float(y + side))
        for y in np.arange(y0, north, side)
        for x in np.arange(x0, east, side)
    ]


def request(url, layer, crs, box):
    """The address that asks the service for one piece."""
    query = {
        "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap",
        "LAYERS": layer, "STYLES": "", "SRS": f"EPSG:{crs}",
        "BBOX": ",".join(f"{v:.3f}" for v in box),
        "WIDTH": PIECE, "HEIGHT": PIECE, "FORMAT": "image/jpeg",
    }
    return url + ("&" if "?" in url else "?") + urllib.parse.urlencode(query)


def fetch(address):
    """One piece as an array (3, PIECE, PIECE); tried again if the service fails."""
    for attempt in range(TRIES):
        try:
            ask = urllib.request.Request(address, headers={"User-Agent": AGENT})
            with urllib.request.urlopen(ask, timeout=180) as answer:
                data = answer.read()
            image = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            if image.shape[:2] != (PIECE, PIECE):
                raise ValueError(f"a picture of {image.shape[1]}x{image.shape[0]}")
            return image.transpose(2, 0, 1)
        except Exception as error:  # the service answers errors as text, not as a picture
            if attempt == TRIES - 1:
                raise
            print(f"  again ({error})", flush=True)
            time.sleep(5 * (attempt + 1))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", required=True)
    p.add_argument("--url", required=True, help="the service's address")
    p.add_argument("--layer", required=True, help="the photo's name in the service")
    p.add_argument("--pixel", type=float, default=0.1, help="metres per pixel to ask for")
    p.add_argument("--crs", type=int, default=3006, help="EPSG code of the grid; SWEREF 99 TM as the laser data")
    p.add_argument("--bbox", help="west,south,east,north in degrees; the area's own box if not given")
    p.add_argument("--licence", required=True, help="the licence the photo is published under")
    p.add_argument("--by", required=True, help="who to credit for the photo")
    args = p.parse_args()

    folder = SOURCE / args.area
    if args.bbox:
        w, s, e, n = (float(v) for v in args.bbox.split(","))
    elif (folder / "manifest.json").exists():
        w, s, e, n = json.loads((folder / "manifest.json").read_text())["bbox"]
    else:
        sys.exit(f"No data/{args.area}/manifest.json: give --bbox.")
    xs, ys = Transformer.from_crs(4326, args.crs, always_xy=True).transform([w, w, e, e], [s, n, s, n])
    boxes = pieces(min(xs), min(ys), max(xs), max(ys), args.pixel)

    target, before = folder / "ortho", folder / "ortho-before"
    target.mkdir(parents=True, exist_ok=True)
    others = [f for f in target.glob("*.tif") if not f.name.startswith("wms_")]
    if others:
        before.mkdir(exist_ok=True)
        for f in others:
            f.rename(before / f.name)
        print(f"{len(others)} photos moved aside to data/{args.area}/ortho-before")

    print(f"{len(boxes)} pieces of {PIECE * args.pixel:.0f} m at {args.pixel} m a pixel", flush=True)
    for k, box in enumerate(boxes):
        path = target / f"wms_{box[0]:.0f}_{box[1]:.0f}.tif"
        if path.exists():
            continue
        image = fetch(request(args.url, args.layer, args.crs, box))
        part = path.with_suffix(".part")
        with rasterio.open(
            part, "w", driver="GTiff", width=PIECE, height=PIECE, count=3, dtype="uint8",
            crs=f"EPSG:{args.crs}", transform=from_origin(box[0], box[3], args.pixel, args.pixel),
            tiled=True, blockxsize=512, blockysize=512,
            compress="JPEG", photometric="YCBCR", jpeg_quality=90,
        ) as out:
            out.write(image)
        part.rename(path)
        print(f"{k + 1}/{len(boxes)} {path.name}", flush=True)
        time.sleep(PAUSE)

    (target / "source.json").write_text(json.dumps({
        "url": args.url, "layer": args.layer, "pixel": args.pixel,
        "licence": args.licence, "by": args.by, "fetched": time.strftime("%Y-%m-%d"),
    }, ensure_ascii=False, indent=1) + "\n")
    size = sum(f.stat().st_size for f in target.glob("wms_*.tif"))
    print(f"data/{args.area}/ortho: {len(boxes)} photos, {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
