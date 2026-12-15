#!/usr/bin/env python3
"""
Put street-level photos on the walls: facades from Panoramax.

scripts/mesh.py knows where every wall stands and how high it is, but not
what it looks like: nothing from the air sees a wall. Panoramax is an open
archive of street-level photos, most of them full 360° pictures with a
position and a compass direction. Since the walls are already known, the
photos only have to supply the picture, not the shape.

How one wall gets its picture:

  1. Every straight edge of a footprint is a wall, cut into pieces of at most
     PIECE metres.
  2. For each piece, the photos in front of it are candidates: between 3 and
     30 m away, not at too flat an angle, and with no building between the
     camera and the wall. The best one is nearest to straight in front, at a
     comfortable distance.
  3. Each point on the wall is looked up in that photo. A 360° picture is a
     map of directions, so the point's direction from the camera, as compass
     bearing and angle above the horizon, says which pixel shows it.

A photo's position and direction come from a phone-grade GPS and compass,
and a few metres or degrees off is enough to put the house next door on a
wall. So every photo is first fitted to the model by its skyline:

  - In the photo, the skyline is where the sky ends, column by column.
  - From the surface model (scripts/surface.py), the skyline a camera would
    see from any spot is known too: the steepest angle up to a roof or a
    treetop in each direction.
  - The position (within FIT_REACH metres) and direction (within FIT_TURN
    degrees) at which the two agree best is taken as the photo's real one.

Trees, cars and people still end up on the walls.

Two sets are written, to compare: the photos themselves, and each piece in
the one median colour of its photo, which survives a position that is off.

The facades are a layer of their own, apart from the model: Panoramax photos
are mostly CC BY-SA 4.0, and what is made from them is share-alike too.

Input:  out/<area>/buildings.geojson from scripts/heights.py,
        out/<area>/tiles3d/tileset.json from scripts/mesh.py (for the model's
        place on the globe), out/<area>/surface.tif from scripts/surface.py
        (for the skyline) and data/<area>/ground/*.tif. Photos are fetched
        from the Panoramax catalogue and kept in data/<area>/panoramax/.
Output: out/<area>/facades/ and out/<area>/facades-colour/, each a 3D Tiles
        tileset (not in git)

License of the photos: see each photo; only CC BY-SA 4.0 and CC BY 4.0 are
used. The tileset names the photographers and the licence, and whoever shows
it must too.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/facades.py --area uppsala --bbox 17.630,59.856,17.640,59.860
"""
import argparse
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import laspy
import numpy as np
import rasterio
import rasterio.windows
import shapely
from pyproj import Proj, Transformer
from rasterio.io import MemoryFile
from shapely.geometry.polygon import orient

from mesh import ecef, glb, polygons, y_up
from surface import read_footprints

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

CATALOGUE = "https://api.panoramax.xyz/api/search"
AGENT = "open-skyline (https://github.com/smilingsweetswede/open-skyline)"
LICENCES = ("CC-BY-SA-4.0", "CC-BY-4.0")

PIECE = 8.0           # metres: the longest stretch of wall shown from one photo
NEAR, FAR = 3.0, 30.0 # metres between camera and wall
BEST = 10.0           # metres: the distance a wall is best seen from
FLATTEST = 0.45       # cosine of the angle off straight-in-front beyond which a photo is not used
CAMERA_HEIGHT = 2.0   # metres above ground: a camera on a helmet or a pole on a bike
PIXELS = 4            # per metre of wall: enough to read windows and doors, and light to load
OUTSIDE = 0.3         # metres the picture hangs in front of the model's own wall
ATLAS = 1024          # pixels: side of the sheet the pieces' pictures are gathered on

FIT_REACH = 8.0       # metres a photo's position may be moved
FIT_TURN = 20.0       # degrees its direction may be turned
FIT_BINS = 720        # directions round the horizon the skylines are compared in
FIT_FAR = 80.0        # metres: how far a roof or tree is looked for
FIT_CAP = 8.0         # degrees: a direction counts for no more than this, so one tree cannot decide
FIT_GAIN = 0.3        # degrees the fit must improve by before the photo is moved at all


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def find_photos(bbox, sequence):
    """What the Panoramax catalogue has in the area: 360° photos with a direction."""
    query = urllib.parse.urlencode({"bbox": ",".join(str(v) for v in bbox), "limit": 1000})
    photos = []
    for item in json.loads(get(f"{CATALOGUE}?{query}"))["features"]:
        p = item["properties"]
        if p.get("license") not in LICENCES or p.get("view:azimuth") is None:
            continue
        if (p.get("pers:interior_orientation") or {}).get("field_of_view") != 360:
            continue
        if sequence and item["collection"] != sequence:
            continue
        names = [q["name"] for q in item.get("providers", []) if "producer" in q.get("roles", [])]
        photos.append({
            "id": item["id"], "lon": item["geometry"]["coordinates"][0], "lat": item["geometry"]["coordinates"][1],
            "azimuth": float(p["view:azimuth"]), "url": item["assets"]["sd"]["href"],
            "licence": p["license"], "by": names[-1] if names else "unknown",
        })
    return photos


def picture(photo, folder):
    """One photo as an array, fetched once and kept."""
    path = folder / f"{photo['id']}.jpg"
    if not path.exists():
        path.write_bytes(get(photo["url"]))
        time.sleep(0.2)  # the photos are on a volunteer's server
    with MemoryFile(path.read_bytes()) as memory, memory.open() as src:
        return src.read([1, 2, 3])


def photo_skyline(image):
    """
    Where the sky ends in a 360° picture: for each direction round the
    horizon, counted from the picture's left edge, the angle above the horizon.
    """
    red, green, blue = image.astype(np.int16)
    sky = ((blue > red + 10) & (blue > green - 5) & (blue > 90)) | ((red > 215) & (green > 215) & (blue > 215))
    high = image.shape[1]
    solid = np.cumsum(~sky[:high // 2], axis=0)
    run = solid[6:] - solid[:-6]            # six rows down from each row: how many are not sky
    found = run >= 5
    first = np.where(found.any(axis=0), found.argmax(axis=0), high // 2)
    angle = (0.5 - (first + 0.5) / high) * 180
    columns = ((np.arange(FIT_BINS) + 0.5) / FIT_BINS * image.shape[2]).astype(int)
    return angle[columns]


def model_skylines(surface, grid, positions, eye, turn):
    """The skyline the surface model shows from each position: angle above the horizon per compass direction."""
    bearing = np.radians((np.arange(FIT_BINS) + 0.5) * 360 / FIT_BINS - turn)
    reach = np.arange(1.0, FIT_FAR, 0.75)
    east = np.sin(bearing)[:, None] * reach[None, :]
    north = np.cos(bearing)[:, None] * reach[None, :]
    lines = np.zeros((len(positions), FIT_BINS), np.float32)
    for n, (x, y) in enumerate(positions):
        col = np.clip(((x + east - grid.c) / grid.a).astype(int), 0, surface.shape[1] - 1)
        row = np.clip(((grid.f - (y + north)) / grid.a).astype(int), 0, surface.shape[0] - 1)
        rise = np.nan_to_num(surface[row, col] - eye[n], nan=-100.0)
        lines[n] = np.degrees(np.arctan2(rise, reach[None, :])).max(axis=1)
    return np.maximum(lines, 0)


def fit(image, x, y, azimuth, surface, grid, tifs, turn):
    """A photo's position and direction, moved to where its skyline matches the model's."""
    seen = photo_skyline(image)
    width = 360 / FIT_BINS
    # The photo's left edge looks backwards: bin 0 of the picture is azimuth - 180.
    start = int(round((azimuth - 180) / width))
    turns = np.arange(-int(FIT_TURN / width), int(FIT_TURN / width) + 1)
    rolled = np.stack([np.roll(seen, start + t) for t in turns])

    def search(centre, reach, step):
        offsets = np.arange(-reach, reach + step / 2, step)
        positions = np.array([(centre[0] + dx, centre[1] + dy) for dx in offsets for dy in offsets])
        eye = ground_heights(tifs, positions[:, 0], positions[:, 1]) + CAMERA_HEIGHT
        eye = np.where(np.isfinite(eye), eye, np.nanmedian(eye))
        model = model_skylines(surface, grid, positions, eye, turn)
        miss = np.stack([np.minimum(np.abs(model - one[None, :]), FIT_CAP).mean(axis=1) for one in rolled], axis=1)
        return positions, miss

    positions, miss = search((x, y), FIT_REACH, 1.0)
    before = float(miss[len(positions) // 2, len(turns) // 2])
    where, which = np.unravel_index(miss.argmin(), miss.shape)
    positions, miss = search(positions[where], 0.75, 0.25)
    # The finer search keeps the direction found by the first.
    where = miss[:, which].argmin()
    after = float(miss[where, which])
    if before - after < FIT_GAIN:
        return x, y, azimuth, before, before
    return float(positions[where][0]), float(positions[where][1]), azimuth + float(turns[which]) * width, before, after


def ground_heights(tifs, x, y):
    heights = np.full(len(x), np.nan)
    for tif in tifs:
        with rasterio.open(tif) as src:
            b = src.bounds
            inside = (x > b.left) & (x < b.right) & (y > b.bottom) & (y < b.top)
            if inside.any():
                values = np.array([v[0] for v in src.sample(zip(x[inside], y[inside]))], float)
                heights[inside] = np.where(values > -1000, values, np.nan)
    return heights


def jpeg(image):
    with MemoryFile() as memory:
        with memory.open(driver="JPEG", width=image.shape[2], height=image.shape[1], count=3,
                         dtype="uint8", QUALITY=85) as out:
            out.write(image)
        return memory.read()


def write_tileset(folder, sheets, placement, origin, axes, to_lonlat, notice):
    """One glTF file per sheet of pictures, and the tileset that lists them."""
    folder.mkdir(parents=True, exist_ok=True)
    children, lows, highs = [], [], []
    for number, (image, corners, uvs) in enumerate(sheets):
        corners = np.array(corners).reshape(-1, 3)
        lon, lat = to_lonlat.transform(corners[:, 0], corners[:, 1])
        points = (ecef(lon, lat, corners[:, 2]) - origin) @ axes
        quad = np.arange(0, len(points), 4)[:, None]
        index = (quad + np.array([0, 1, 2, 0, 2, 3])[None, :]).ravel()
        empty = np.zeros((0, 3))
        (folder / f"{number}.glb").write_bytes(glb(
            y_up(points), np.array(uvs, np.float32).reshape(-1, 2), index, empty, empty, np.zeros(0), jpeg(image)))
        low, high = points.min(axis=0), points.max(axis=0)
        lows.append(low)
        highs.append(high)
        children.append({"boundingVolume": {"box": box(low, high)}, "geometricError": 0,
                         "content": {"uri": f"{number}.glb"}})
    (folder / "tileset.json").write_text(json.dumps({
        "asset": {"version": "1.1", "generator": "open-skyline", "copyright": notice},
        "geometricError": 8,
        "root": {"transform": placement, "boundingVolume": {"box": box(np.min(lows, axis=0), np.max(highs, axis=0))},
                 "geometricError": 8, "refine": "ADD", "children": children},
    }, ensure_ascii=False) + "\n")


def box(low, high):
    centre, half = (low + high) / 2, np.maximum((high - low) / 2, 0.5)
    return [round(float(v), 2) for v in (*centre, half[0], 0, 0, 0, half[1], 0, 0, 0, half[2])]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", required=True, help="west,south,east,north in WGS84")
    p.add_argument("--sequence", help="use only the photos of this Panoramax sequence (collection id)")
    args = p.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]

    folder = SOURCE / args.area
    out = OUT / args.area
    model = out / "tiles3d" / "tileset.json"
    surface_tif = out / "surface.tif"
    lasers = sorted((folder / "laser").glob("*.laz"))
    tifs = sorted((folder / "ground").glob("*.tif"))
    if not model.exists() or not surface_tif.exists() or not lasers or not tifs:
        sys.exit("Run scripts/fetch_sweden.py, heights.py, surface.py and mesh.py first: "
                 "the facades hang on the model and are fitted to the surface.")
    with laspy.open(lasers[0]) as reader:
        crs = reader.header.parse_crs().to_2d()
    placement = json.loads(model.read_text())["root"]["transform"]
    matrix = np.array(placement).reshape(4, 4).T
    origin, axes = matrix[:3, 3], matrix[:3, :3]
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    to_lonlat = Transformer.from_crs(crs, 4326, always_xy=True)
    # Compass bearings are from true north, the grid's north is a little off it.
    turn = Proj(crs).get_factors((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2).meridian_convergence

    photos = find_photos(bbox, args.sequence)
    if not photos:
        sys.exit("No usable Panoramax photos in that area.")
    cx, cy = to_grid.transform([q["lon"] for q in photos], [q["lat"] for q in photos])
    cameras = np.column_stack([cx, cy])
    print(f"{len(photos)} photos in the catalogue for this area")

    # Fit every photo to the model by its skyline. Kept between runs.
    cache = folder / "panoramax"
    cache.mkdir(exist_ok=True)
    fits_file = cache / "fits.json"
    fits = json.loads(fits_file.read_text()) if fits_file.exists() else {}
    margin = FIT_REACH + FIT_FAR + 5
    with rasterio.open(surface_tif) as src:
        window = rasterio.windows.from_bounds(
            cameras[:, 0].min() - margin, cameras[:, 1].min() - margin,
            cameras[:, 0].max() + margin, cameras[:, 1].max() + margin, src.transform,
        ).round_offsets().round_lengths().intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        surface = src.read(1, window=window)
        grid = src.window_transform(window)
    for n, photo in enumerate(photos):
        if photo["id"] not in fits:
            fits[photo["id"]] = fit(picture(photo, cache), cameras[n, 0], cameras[n, 1], photo["azimuth"],
                                    surface, grid, tifs, turn)
            fits_file.write_text(json.dumps(fits))
        x, y, azimuth, _, _ = fits[photo["id"]]
        cameras[n] = (x, y)
        photo["azimuth"] = azimuth
    moved = np.array([fits[q["id"]] for q in photos])
    shift = np.hypot(moved[:, 0] - cx, moved[:, 1] - cy)
    print(f"fitted by skyline: {int((moved[:, 3] > moved[:, 4]).sum())} of {len(photos)} photos moved, "
          f"median {np.median(shift):.1f} m, skyline off by {moved[:, 3].mean():.1f}° before and {moved[:, 4].mean():.1f}° after")
    camera_z = ground_heights(tifs, cameras[:, 0], cameras[:, 1]) + CAMERA_HEIGHT

    footprints, properties = read_footprints(out / "buildings.geojson", crs)
    tree = shapely.STRtree(footprints)
    xs, ys = to_grid.transform([bbox[0], bbox[0], bbox[2], bbox[2]], [bbox[1], bbox[3], bbox[1], bbox[3]])
    area = shapely.box(min(xs), min(ys), max(xs), max(ys))

    # The walls, in pieces, each with the photo that sees it best.
    pieces = []
    for i in tree.query(area, predicate="intersects"):
        for polygon in polygons(footprints[i]):
            ring = shapely.get_coordinates(orient(polygon.simplify(0.05), 1.0).exterior)
            for a, b in zip(ring[:-1], ring[1:]):
                length = float(np.hypot(*(b - a)))
                if length < 2:
                    continue
                outward = np.array([b[1] - a[1], a[0] - b[0]]) / length
                count = math.ceil(length / PIECE)
                for k in range(count):
                    start, end = a + (b - a) * k / count, a + (b - a) * (k + 1) / count
                    middle = (start + end) / 2
                    to_camera = cameras - middle
                    distance = np.hypot(to_camera[:, 0], to_camera[:, 1])
                    facing = (to_camera @ outward) / np.maximum(distance, 1e-6)
                    score = np.where((distance >= NEAR) & (distance <= FAR) & (facing >= FLATTEST),
                                     facing - np.abs(distance - BEST) / FAR, -np.inf)
                    for best in np.argsort(-score)[:4]:
                        if not np.isfinite(score[best]):
                            break
                        sight = shapely.LineString([cameras[best], middle + outward * 0.5])
                        if not tree.query(sight, predicate="intersects").size:
                            pieces.append((start, end, outward, float(properties[i]["height"]), int(best)))
                            break
    if not pieces:
        sys.exit("No wall in that area is seen by a photo.")
    used = sorted({q[4] for q in pieces})
    print(f"{len(pieces)} pieces of wall are seen, by {len(used)} photos")

    ends = np.array([[q[0], q[1]] for q in pieces]).reshape(-1, 2)
    floor = ground_heights(tifs, ends[:, 0], ends[:, 1]).reshape(-1, 2)

    # One sheet at a time: pictures laid in rows, left to right.
    sheets, sheets_colour = [], []
    sheet = colour = None
    corners, uvs = [], []
    x = y = row = 0

    def close():
        if corners:
            sheets.append((sheet, corners.copy(), uvs.copy()))
            sheets_colour.append((colour, corners.copy(), uvs.copy()))

    by_photo = sorted(range(len(pieces)), key=lambda n: pieces[n][4])
    loaded, loaded_number = None, None
    for n in by_photo:
        start, end, outward, height, number = pieces[n]
        if not np.isfinite(floor[n]).all() or not np.isfinite(camera_z[number]):
            continue
        if number != loaded_number:
            loaded, loaded_number = picture(photos[number], cache), number
        bottom = float(floor[n].min())
        top = float(floor[n].max()) + height
        length = float(np.hypot(*(end - start)))
        wide, tall = max(4, int(length * PIXELS)), max(4, int((top - bottom) * PIXELS))
        if tall > ATLAS or wide > ATLAS:
            continue
        if sheet is None or (x + wide > ATLAS and y + row + tall > ATLAS):
            close()
            sheet, colour = np.zeros((3, ATLAS, ATLAS), np.uint8), np.zeros((3, ATLAS, ATLAS), np.uint8)
            corners, uvs = [], []
            x = y = row = 0
        if x + wide > ATLAS:
            x, y, row = 0, y + row, 0
        if y + tall > ATLAS:
            close()
            sheet, colour = np.zeros((3, ATLAS, ATLAS), np.uint8), np.zeros((3, ATLAS, ATLAS), np.uint8)
            corners, uvs = [], []
            x = y = row = 0

        # Every pixel of the wall as a direction from the camera. The picture
        # is stored from the wall's end to its start, and laid on the wall
        # the same way round.
        along = (np.arange(wide) + 0.5) / wide
        up = top - (np.arange(tall) + 0.5) / tall * (top - bottom)
        px = end[0] + (start[0] - end[0]) * along
        py = end[1] + (start[1] - end[1]) * along
        dx, dy = px - cameras[number, 0], py - cameras[number, 1]
        bearing = np.degrees(np.arctan2(dx, dy)) + turn
        flat = np.hypot(dx, dy)
        rise = np.degrees(np.arctan2(up[:, None] - camera_z[number], flat[None, :]))
        off = (bearing - photos[number]["azimuth"] + 180) % 360 - 180
        high, across = loaded.shape[1], loaded.shape[2]
        u = np.clip(((off / 360 + 0.5) * across).astype(int), 0, across - 1)
        v = np.clip(((0.5 - rise / 180) * high).astype(int), 0, high - 1)
        patch = loaded[:, v, u[None, :].repeat(tall, axis=0)]
        sheet[:, y:y + tall, x:x + wide] = patch
        colour[:, y:y + tall, x:x + wide] = np.median(patch.reshape(3, -1), axis=1).astype(np.uint8)[:, None, None]

        out_start, out_end = start + outward * OUTSIDE, end + outward * OUTSIDE
        corners += [[*out_end, top], [*out_start, top], [*out_start, bottom], [*out_end, bottom]]
        u0, u1, v0, v1 = x / ATLAS, (x + wide) / ATLAS, y / ATLAS, (y + tall) / ATLAS
        uvs += [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
        x, row = x + wide, max(row, tall)
    close()
    if not sheets:
        sys.exit("No wall could be given a picture.")

    people = sorted({photos[n]["by"] for n in used})
    licences = sorted({photos[n]["licence"] for n in used})
    notice = (f"Facades: photos by {', '.join(people)} via Panoramax, processed, "
              f"{' / '.join(licences).replace('-', ' ')}")
    write_tileset(out / "facades", sheets, placement, origin, axes, to_lonlat, notice)
    write_tileset(out / "facades-colour", sheets_colour, placement, origin, axes, to_lonlat, notice)
    size = sum(f.stat().st_size for f in (out / "facades").glob("*")) / 1e6
    print(f"{sum(len(s[1]) for s in sheets) // 4} pieces on {len(sheets)} sheets, {size:.1f} MB, to out/{args.area}/facades")
    print(notice)


if __name__ == "__main__":
    main()
