#!/usr/bin/env python3
"""
Put street-level photos on the walls: facades from Panoramax and Mapillary.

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
     camera and the piece, from one end of it to the other. The best one is
     nearest to straight in front, at a comfortable distance.
  3. Each point on the wall is looked up in that photo. A 360° picture is a
     map of directions, so the point's direction from the camera, as compass
     bearing and angle above the horizon, says which pixel shows it. The
     picture is cut from the photo at full size where scripts/match_photos.py
     has fetched it.

A photo's position and direction come from a phone-grade GPS and compass,
and a few metres or degrees off is enough to put the house next door on a
wall. So every photo is first fitted to the model by its skyline:

  - In the photo, the skyline is where the sky ends, column by column.
  - From the surface model (scripts/surface.py), the skyline a camera would
    see from any spot is known too: the steepest angle up to a roof or a
    treetop in each direction.
  - The photos of one ride are fitted together, not one by one. They were
    taken in a row by the same camera, so they are wrong in the same way:
    the position lags along the ride, sits a little to one side, and the
    compass is off by the same angle. One such correction is found for the
    whole ride, the one at which all its skylines agree best with the model.
  - Each photo may then differ a little from that, but only as far as the
    photos just before and after it agree: GPS drifts slowly, it does not
    jump. Fitted one by one, two neighbours can land at different distances
    from the same wall, and their pictures of it differ in size.

The ride's fit still leaves a photo a few metres off, which shows at every
corner. So each wall's photos, the ones used on it and their neighbours on
the ride, are fitted once more to that wall: the line where its roof meets
the sky, trees left out, is laid against the surface model. The eaves give
the distance to the wall, the corners the place along it.

A wall is shown from one photo as far as possible, since every change of
photo along a wall is a seam. Where the model's wall reaches above the real
eaves the photo shows sky, and the picture is cut there. The same at a
corner that stands free: a picture that runs a little past the house shows
a strip of sky at its end, which is cut away. A picture with blue sky far
down into it shows something else than the wall, a street or the house
behind, and is not used. Neither is one whose upright lines lean: what is
plumb on a wall is plumb in its picture wherever the camera stood, so
leaning corners and window sides mean the photo is turned wrong. Nor one
where many of the lines that should run level slant: they lie on another
wall, round the corner or behind, seen at an angle. What little sky is left, between gables and
beside dormers, is painted over in the wall's colour. Nor are pictures of walls lower than a storey and
a half, which from the street are mostly fence and hedge. Trees, cars and
people still end up on the walls.

Mapillary is a second archive, used where there is a key to its catalogue
(a free account's token, in ~/.mapillary_token or the file
MAPILLARY_TOKEN_FILE names). It has far more photos, most of them ordinary
ones from phones and dashboard cameras, and it has worked out from the
photos themselves where each was taken, which way the camera was held and
what its lens does (OpenSfM). An ordinary photo is read by those numbers
(in_frame) and is not fitted by its skyline, since it has none all the way
round. It sees some 25° upwards, so only a piece of wall that is wholly
inside its frame gets its picture from it, and a 360° photo is tried
first. Mapillary also says what each photo shows, thing by thing: where
that reading has no house on a wall, the wall gets no picture, so that
roads, cars and the dashboard in front of the camera stay off the walls.

This script only makes the pictures: one per wall, with the wall's place
and the heights its picture runs between. scripts/mesh.py, run afterwards,
paints them straight onto the model's own walls, so a facade is the surface
of the house and not something hung in front of it.

Panoramax photos are mostly CC BY-SA 4.0, and what is made from them is
share-alike too: a model with these facades on it carries that licence for
its walls. To keep a model free of it, build it without the facades file.

Input:  out/<area>/buildings.geojson from scripts/heights.py,
        out/<area>/surface.tif from scripts/surface.py (for the skyline) and
        data/<area>/ground/*.tif. Photos are fetched from the Panoramax
        and Mapillary catalogues and kept in data/<area>/panoramax/.
Output: out/<area>/facades.npz (not in git): for each wall its building, its
        two ends, the heights its picture runs between, and the picture

License of the photos: see each photo; only CC BY-SA 4.0 and CC BY 4.0 are
used. The tileset names the photographers and the licence, and whoever shows
it must too.

Usage, from the repository root:
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline \\
      python scripts/facades.py --area uppsala --bbox 17.630,59.856,17.640,59.860
"""
import argparse
import base64
import json
import os
import math
import sys
import time
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

import cv2
import laspy
import numpy as np
import rasterio
import rasterio.windows
import shapely
from pyproj import Proj, Transformer
from rasterio.io import MemoryFile
from shapely.geometry.polygon import orient

from mesh import polygons
from surface import read_footprints

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

CATALOGUE = "https://api.panoramax.xyz/api/search"
PANORAMAX_MOST = 1000   # photos the catalogue gives for one box, at most
MAPILLARY = "https://graph.mapillary.com/images"
MAPILLARY_BOX = 0.004    # degrees: the side of the boxes the catalogue is asked for
MAPILLARY_MOST = 2000   # photos the catalogue gives for one box, at most
MAPILLARY_THINGS = "https://graph.mapillary.com/{}/detections"
MAPILLARY_HOUSE = "construction--structure--building"
HOUSES_PIXELS = 1024  # across the picture of where a photo shows house
LENSES = ("perspective", "fisheye")   # the ordinary cameras whose pictures can be read
FRAMED = 0.97         # share of a piece of wall that must be inside an ordinary photo's frame
ROUND_FIRST = 0.15    # how much better placed an ordinary photo must be to be tried before a 360° one
AGENT = "open-skyline (https://github.com/smilingsweetswede/open-skyline)"
LICENCES = ("CC-BY-SA-4.0", "CC-BY-4.0")

PIECE = 25.0          # metres: the longest stretch of wall shown from one photo. Long, since
                      # every change of photo along a wall is a seam that never quite joins
NEAR, FAR = 3.0, 30.0 # metres between camera and wall
BEST = 15.0           # metres: the distance a wall is best seen from
FLATTEST = 0.45       # cosine of the angle off straight-in-front beyond which a photo is not used
CAMERA_HEIGHT = 2.0   # metres above ground: a camera on a helmet or a pole on a bike
CHOICES = 5           # photos a piece of wall is chosen among, at most
APART = 2.0           # metres between the cameras of two of them
NOT_WALL = 0.3        # share of a picture that may be sky and leaves; above it the wall is left plain
PIXELS = 12           # per metre of wall: window bars and door frames show
FINER = 2             # times finer a full-size photo is read, and evened out: no jagged lines

FIT_ALONG = 12.0      # metres a ride's positions may be moved along its own direction
FIT_ACROSS = 6.0      # metres they may be moved sideways
FIT_TURN = 20.0       # degrees its direction may be turned
FIT_LOCAL = (3.0, 3.0, 5.0)  # how far one photo may differ from its ride: along, across, turn
FIT_WINDOW = 3        # photos before and after that a photo's own correction is shared with
FIT_FEWEST = 5        # photos a ride needs to be fitted at all
FIT_BINS = 720        # directions round the horizon the skylines are compared in
FIT_FAR = 80.0        # metres: how far a roof or tree is looked for
FIT_CAP = 8.0         # degrees: a direction counts for no more than this, so one tree cannot decide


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


def panoramax_photos(bbox, sequence):
    """What the Panoramax catalogue has in the area: 360° photos with a direction."""
    photos, boxes = [], [tuple(bbox)]
    items = []
    while boxes:
        # The catalogue gives at most PANORAMAX_MOST photos for a box: a box that is full is asked for in quarters.
        w, s_, e, n = boxes.pop()
        query = urllib.parse.urlencode({"bbox": f"{w},{s_},{e},{n}", "limit": PANORAMAX_MOST})
        found = json.loads(get(f"{CATALOGUE}?{query}"))["features"]
        if len(found) >= PANORAMAX_MOST and e - w > 1e-4:
            x, y = (w + e) / 2, (s_ + n) / 2
            boxes += [(w, s_, x, y), (x, s_, e, y), (w, y, x, n), (x, y, e, n)]
        else:
            items += found
    for item in {item["id"]: item for item in items}.values():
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
            "sharp": item["assets"]["hd"]["href"],
            "licence": p["license"], "by": names[-1] if names else "unknown",
            "ride": item["collection"], "time": p.get("datetime") or "", "via": "Panoramax",
        })
    return photos


def mapillary_token():
    """The key to Mapillary's catalogue, from the file MAPILLARY_TOKEN_FILE names or ~/.mapillary_token; None without one."""
    path = Path(os.environ.get("MAPILLARY_TOKEN_FILE") or Path.home() / ".mapillary_token")
    return path.read_text().strip() if path.is_file() else None


def mapillary_photos(bbox, sequence, token):
    """
    What Mapillary has in the area, with the place and direction Mapillary
    has worked out for each photo from the photos themselves (OpenSfM), which
    is nearer than the phone's. 360° photos, and ordinary ones where it has
    worked out the lens and which way the camera was held as well (see
    in_frame). The catalogue gives at most 2000 photos for a box and no more
    pages: a box that is full is asked for in quarters.
    """
    fields = ("id,computed_geometry,geometry,computed_compass_angle,compass_angle,captured_at,sequence,creator,"
              "thumb_2048_url,thumb_original_url,is_pano,camera_type,camera_parameters,computed_rotation,width,height")
    # Asked for in small boxes: a large one the catalogue refuses.
    across = max(int(np.ceil((bbox[2] - bbox[0]) / MAPILLARY_BOX)), 1)
    up = max(int(np.ceil((bbox[3] - bbox[1]) / MAPILLARY_BOX)), 1)
    xs, ys = np.linspace(bbox[0], bbox[2], across + 1), np.linspace(bbox[1], bbox[3], up + 1)
    photos, boxes = [], [(xs[i], ys[j], xs[i + 1], ys[j + 1]) for i in range(across) for j in range(up)]
    while boxes:
        w, s_, e, n = boxes.pop()
        query = urllib.parse.urlencode({"fields": fields, "bbox": f"{w},{s_},{e},{n}", "limit": MAPILLARY_MOST})
        request = urllib.request.Request(f"{MAPILLARY}?{query}", headers={"User-Agent": AGENT, "Authorization": f"OAuth {token}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    items = json.loads(response.read())["data"]
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        if len(items) >= MAPILLARY_MOST and e - w > 1e-4:
            x, y = (w + e) / 2, (s_ + n) / 2
            boxes += [(w, s_, x, y), (x, s_, e, y), (w, y, x, n), (x, y, e, n)]
            continue
        for item in items:
            place = (item.get("computed_geometry") or item.get("geometry") or {}).get("coordinates")
            azimuth = item.get("computed_compass_angle", item.get("compass_angle"))
            if not place or azimuth is None or not item.get("thumb_2048_url"):
                continue
            if sequence and item.get("sequence") != sequence:
                continue
            lens = None
            if not item.get("is_pano"):
                # An ordinary photo is of use only with its lens and the way it was held worked out.
                numbers, held = item.get("camera_parameters") or [], item.get("computed_rotation")
                if item.get("camera_type") not in LENSES or len(numbers) < 3 or not held or item.get("computed_compass_angle") is None:
                    continue
                lens = {"kind": item["camera_type"], "focal": float(numbers[0]), "bend": [float(numbers[1]), float(numbers[2])],
                        "held": [float(v) for v in held], "azimuth": float(azimuth)}
            photos.append({
                "lens": lens,
                "id": f"m{item['id']}", "lon": place[0], "lat": place[1], "azimuth": float(azimuth),
                "url": item["thumb_2048_url"], "sharp": item.get("thumb_original_url") or item["thumb_2048_url"],
                "licence": "CC-BY-SA-4.0", "by": (item.get("creator") or {}).get("username") or "unknown",
                "ride": f"m{item.get('sequence')}", "via": "Mapillary", "size": [item.get("width"), item.get("height")],
                "held": [float(v) for v in item.get("computed_rotation") or []] or None,
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(item.get("captured_at", 0) / 1000)),
            })
    return list({q["id"]: q for q in photos}.values())


def numbers(data):
    """The whole numbers packed one after another in a run of bytes, seven bits to a byte (protobuf varints)."""
    found, value, shift = [], 0, 0
    for byte in data:
        value |= (byte & 127) << shift
        if byte & 128:
            shift += 7
        else:
            found.append(value)
            value, shift = 0, 0
    return found


def parts(data):
    """The numbered parts of a protobuf message: each part's number, and its value or its bytes."""
    at = 0

    def number():
        nonlocal at
        value, shift = 0, 0
        while True:
            byte = data[at]
            at += 1
            value |= (byte & 127) << shift
            shift += 7
            if not byte & 128:
                return value

    while at < len(data):
        key = number()
        if key & 7 == 0:
            yield key >> 3, number()
        else:
            size = number() if key & 7 == 2 else 8 if key & 7 == 1 else 4
            yield key >> 3, data[at:at + size]
            at += size


def outlines(tile):
    """
    The outlines drawn in a vector tile, which is how Mapillary hands out
    the shape of a thing it has found in a photo: for each feature its
    rings, as shares of the picture's width and height. A ring inside
    another is a hole in it.
    """
    features = []
    for part, layer in parts(tile):
        if part != 3:
            continue
        inside = list(parts(layer))
        extent = next((value for part, value in inside if part == 5), 4096)
        for part, feature in inside:
            if part != 2:
                continue
            rings, ring, x, y = [], [], 0, 0
            steps = next((numbers(value) for part, value in parts(feature) if part == 4), [])
            at = 0
            while at < len(steps):
                what, count = steps[at] & 7, steps[at] >> 3
                at += 1
                if what == 7:          # close the ring
                    rings.append(ring)
                    ring = []
                    continue
                for _ in range(count):
                    x += (steps[at] >> 1) ^ -(steps[at] & 1)
                    y += (steps[at + 1] >> 1) ^ -(steps[at + 1] & 1)
                    at += 2
                    ring.append((x / extent, y / extent))
            features.append([np.array(ring) for ring in rings if len(ring) > 2])
    return features


def houses_seen(photo, folder, token):
    """
    Where in a Mapillary photo there is house, as Mapillary's own reading
    of the photo has it: a picture of the same shape, coarser, white where
    a building is. Fetched once and kept. None for a photo that is not
    Mapillary's, or that Mapillary has found nothing in.
    """
    if photo.get("via") != "Mapillary" or not token:
        return None
    path = folder / f"{photo['id']}.houses.png"
    if not path.exists():
        request = urllib.request.Request(f"{MAPILLARY_THINGS.format(photo['id'][1:])}?fields=value,geometry",
                                         headers={"User-Agent": AGENT, "Authorization": f"OAuth {token}"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                things = json.loads(response.read())["data"]
        except OSError:
            return None
        seen = np.zeros((HOUSES_PIXELS * 3 // 4, HOUSES_PIXELS), np.uint8)
        for thing in things:
            if thing["value"] == MAPILLARY_HOUSE:
                for rings in outlines(base64.b64decode(thing["geometry"])):
                    cv2.fillPoly(seen, [np.round(ring * [seen.shape[1], seen.shape[0]]).astype(np.int32) for ring in rings], 255)
        # A photo nothing was found in is kept as a picture of one dot: asked for once only.
        path.write_bytes(cv2.imencode(".png", seen if things else seen[:1, :1])[1].tobytes())
    seen = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    return seen if seen.size > 1 else None


HELD_OUT = 5          # one Mapillary photo in this many is kept for measuring the model by (scripts/score.py)


def held_out(photo):
    """Whether a photo is kept for measuring the model by, never used to build it: decided by its number alone."""
    return photo.get("via") == "Mapillary" and zlib.crc32(photo["id"].encode()) % HELD_OUT == 0


def find_photos(bbox, sequence):
    """
    The photos of the area with a direction: Panoramax's 360° photos, and
    Mapillary's where there is a key to it, less those kept for measuring.
    """
    photos = panoramax_photos(bbox, sequence)
    token = mapillary_token()
    if token:
        more = [q for q in mapillary_photos(bbox, sequence, token) if not held_out(q)]
        print(f"{len(photos)} photos from Panoramax, {len(more)} from Mapillary "
              f"({sum(1 for q in more if q['lens'])} of them ordinary photos, not 360°)", flush=True)
        photos += more
    return photos


def picture(photo, folder):
    """One photo as an array, fetched once and kept."""
    path = folder / f"{photo['id']}.jpg"
    if not path.exists():
        path.write_bytes(get(photo["url"]))
        time.sleep(0.2)  # the photos are on a volunteer's server
    with MemoryFile(path.read_bytes()) as memory, memory.open() as src:
        return src.read([1, 2, 3])


def sharp_picture(photo, folder):
    """One photo at full size where scripts/match_photos.py has fetched it, else as picture() gives it."""
    path = folder / "sharp" / f"{photo['id']}.jpg"
    if not path.exists():
        return picture(photo, folder), False
    with MemoryFile(path.read_bytes()) as memory, memory.open() as src:
        return src.read([1, 2, 3]), True


def is_sky(image):
    """Which pixels are sky: clearly blue, or as bright as cloud and sun."""
    red, green, blue = image.astype(np.int16)
    return ((blue > red + 10) & (blue > green - 5) & (blue > 90)) | ((red > 215) & (green > 215) & (blue > 215))


def photo_skyline(image):
    """
    Where the sky ends in a 360° picture: for each direction round the
    horizon, counted from the picture's left edge, the angle above the horizon.
    """
    sky = is_sky(image)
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


def misses(image, positions, azimuth, surface, grid, tifs, turn):
    """
    How badly a photo's skyline fits the model's, in degrees, for each
    position it might have been taken from and each turn of its direction.
    """
    seen = photo_skyline(image)
    width = 360 / FIT_BINS
    # The photo's left edge looks backwards: bin 0 of the picture is azimuth - 180.
    start = int(round((azimuth - 180) / width))
    eye = ground_heights(tifs, positions[:, 0], positions[:, 1]) + CAMERA_HEIGHT
    eye = np.where(np.isfinite(eye), eye, np.nanmedian(eye))
    model = model_skylines(surface, grid, positions, eye, turn)
    return np.stack([
        np.minimum(np.abs(model - np.roll(seen, start + t)[None, :]), FIT_CAP).mean(axis=1)
        for t in fit_turns() / width
    ], axis=1).astype(np.float32)


def fit_turns():
    step = 360 / FIT_BINS
    return np.arange(-int(FIT_TURN / step), int(FIT_TURN / step) + 1) * step


def fit_ride(pictures, places, azimuths, surface, grid, tifs, turn):
    """
    One ride's photos, in the order they were taken, fitted to the model
    together. Returns their new places and directions, the correction found
    for the ride, and the skyline's error before and after.
    """
    count = len(places)
    ahead = places[np.minimum(np.arange(count) + 1, count - 1)] - places[np.maximum(np.arange(count) - 1, 0)]
    length = np.hypot(ahead[:, 0], ahead[:, 1])
    ahead = np.where(length[:, None] > 0.2, ahead / np.maximum(length, 1e-9)[:, None], [0.0, 1.0])
    right = np.column_stack([ahead[:, 1], -ahead[:, 0]])
    alongs = np.arange(-FIT_ALONG, FIT_ALONG + 0.5, 1.0)
    acrosses = np.arange(-FIT_ACROSS, FIT_ACROSS + 0.5, 1.0)
    turns = fit_turns()
    a, c = (v.ravel() for v in np.meshgrid(alongs, acrosses, indexing="ij"))

    miss = np.stack([
        misses(pictures(n), places[n] + a[:, None] * ahead[n] + c[:, None] * right[n], azimuths[n],
               surface, grid, tifs, turn).reshape(len(alongs), len(acrosses), len(turns))
        for n in range(count)
    ])
    whole = np.unravel_index(miss.mean(axis=0).argmin(), miss.shape[1:])
    # Around the ride's own correction, each photo with its neighbours.
    near = (
        (np.abs(alongs - alongs[whole[0]]) <= FIT_LOCAL[0])[:, None, None]
        & (np.abs(acrosses - acrosses[whole[1]]) <= FIT_LOCAL[1])[None, :, None]
        & (np.abs(turns - turns[whole[2]]) <= FIT_LOCAL[2])[None, None, :]
    )
    new_places, new_azimuths, after = places.copy(), np.array(azimuths, float), []
    for n in range(count):
        shared = miss[max(0, n - FIT_WINDOW):n + FIT_WINDOW + 1].mean(axis=0)
        i, j, k = np.unravel_index(np.where(near, shared, np.inf).argmin(), shared.shape)
        new_places[n] = places[n] + alongs[i] * ahead[n] + acrosses[j] * right[n]
        new_azimuths[n] = azimuths[n] + turns[k]
        after.append(miss[n, i, j, k])
    zero = (len(alongs) // 2, len(acrosses) // 2, len(turns) // 2)
    before = float(miss[:, zero[0], zero[1], zero[2]].mean())
    return new_places, new_azimuths, (alongs[whole[0]], acrosses[whole[1]], turns[whole[2]]), before, float(np.mean(after))


STIFF_REACH = 14            # metres round its place that each photo of a matched ride is tried at
STIFF_MOVE = 9              # metres the ride as a whole may be moved, each way
STIFF_TURN = 6.0            # degrees it may be turned
STIFF_SIZES = (0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03)   # and how much it may shrink or grow


def fit_stiff(pictures, places, azimuths, surface, grid, tifs, turn):
    """
    A ride whose photos have been matched to each other (scripts/match_photos.py),
    fitted to the model as one stiff piece: the photos' places relative to
    each other are right to within centimetres, so the ride is only moved,
    turned about its middle and sized as a whole, until all its skylines
    agree best with the model. Returns the new places and directions, what
    was done (east, north, turned, size), and the skyline's error before
    and after.
    """
    count = len(places)
    steps = np.arange(-STIFF_REACH, STIFF_REACH + 1.0)
    east, north = (v.ravel() for v in np.meshgrid(steps, steps, indexing="ij"))
    turns = fit_turns()
    miss = np.stack([
        misses(pictures(n), places[n] + np.column_stack([east, north]), azimuths[n], surface, grid, tifs, turn)
        .reshape(len(steps), len(steps), len(turns)) for n in range(count)
    ])
    middle = places.mean(axis=0)
    out = places - middle
    moves = np.arange(-STIFF_MOVE, STIFF_MOVE + 1.0)
    which = np.arange(count)[:, None, None]
    best = (np.inf,)
    for size in STIFF_SIZES:
        for k in np.nonzero(np.abs(turns) <= STIFF_TURN)[0]:
            angle = np.radians(turns[k])   # clockwise, as compass directions run
            turned = size * np.column_stack([out[:, 0] * np.cos(angle) + out[:, 1] * np.sin(angle),
                                             -out[:, 0] * np.sin(angle) + out[:, 1] * np.cos(angle)]) - out
            i = np.rint(turned[:, 0, None, None] + moves[None, :, None] + STIFF_REACH).astype(int)
            j = np.rint(turned[:, 1, None, None] + moves[None, None, :] + STIFF_REACH).astype(int)
            inside = (i >= 0) & (i < len(steps)) & (j >= 0) & (j < len(steps))
            cost = np.where(inside, miss[which, np.clip(i, 0, len(steps) - 1), np.clip(j, 0, len(steps) - 1), k], FIT_CAP).mean(axis=0)
            a, b = np.unravel_index(cost.argmin(), cost.shape)
            if cost[a, b] < best[0]:
                best = (float(cost[a, b]), moves[a], moves[b], k, size, turned)
    after, by_east, by_north, k, size, turned = best
    zero = len(steps) // 2
    before = float(miss[:, zero, zero, len(turns) // 2].mean())
    new = places + turned + [by_east, by_north]
    return new, np.array(azimuths, float) + turns[k], (float(by_east), float(by_north), float(turns[k]), size), before, after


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


FRAME_WIDEST = 1.6           # tangent of the angle off a lens's axis beyond which nothing is read
WALL_PIXELS = 20             # per metre, in the picture a wall's photos are fitted by
WALL_BESIDE = 8.0            # metres past each end of the wall that picture shows: the corners
WALL_OVER = 8.0              # metres above the wall it shows: the eaves and the roof
WALL_ALONG, WALL_ACROSS, WALL_TURN = 12.0, 5.0, 12.0   # how far a wall's photos may be moved (metres) and turned (degrees)
WALL_REACH = 70.0            # metres: how far a roof is looked for
WALL_CAP = 6.0               # degrees: one direction counts for no more than this
WALL_FEWEST = 40             # directions with a roof against the sky needed to fit at all
WALL_STAY = (0.03, 0.05)     # degrees of misfit a metre moved and a degree turned must earn
WALL_VIEWS = 3               # photos a wall is fitted by, at most
WALL_SHORTEST = 6.0          # metres: shorter walls are not fitted on their own


def in_frame(lens, azimuth, bearing, rise, high, across):
    """
    Where an ordinary photo shows a direction: the column and row of the
    pixel, and whether the direction is inside the frame at all. A 360°
    picture is a map of directions; an ordinary one is what a lens threw on
    a flat sensor, and where a direction lands depends on how the camera
    was held (which way, tilted how far up, rolled how far over) and on the
    lens: its focal length and how it bends straight lines. Mapillary works
    all of that out from the photos themselves and publishes it. The
    direction is a compass bearing and an angle above the horizon, in
    degrees; azimuth is the direction the photo is taken to look in now,
    which may have been turned since Mapillary's.
    """
    held = cv2.Rodrigues(np.array(lens["held"], float))[0]        # from east, north, up to right, down, ahead
    around = np.radians(bearing - (azimuth - lens["azimuth"]))
    up = np.radians(rise)
    level = np.cos(up)
    there = np.stack(np.broadcast_arrays(level * np.sin(around), level * np.cos(around), np.sin(up)), axis=-1) @ held.T
    ahead = np.maximum(there[..., 2], 1e-6)
    x, y = there[..., 0] / ahead, there[..., 1] / ahead
    off = np.hypot(x, y)
    if lens["kind"] == "fisheye":
        angle = np.arctan(off)
        bent = (1 + lens["bend"][0] * angle ** 2 + lens["bend"][1] * angle ** 4) * angle / np.maximum(off, 1e-9)
    else:
        bent = 1 + lens["bend"][0] * off ** 2 + lens["bend"][1] * off ** 4
    size = max(high, across) * lens["focal"]
    x, y = x * bent * size, y * bent * size
    # Mapillary's numbers are for the picture as the sensor took it, but the picture it hands out
    # is turned upright: a camera held upside down or on its side has its picture turned back.
    over, under = held[0, 2], held[1, 2]     # which way is up on the sensor: to the right, and downwards
    if abs(under) >= abs(over):
        x, y = (-x, -y) if under > 0 else (x, y)
    else:
        x, y = (y, -x) if over > 0 else (-y, x)
    u, v = x + across / 2, y + high / 2
    inside = (there[..., 2] > 1e-6) & (off < FRAME_WIDEST) & (u >= 0) & (u < across) & (v >= 0) & (v < high)
    return np.clip(u, 0, across - 1).astype(int), np.clip(v, 0, high - 1).astype(int), inside


def straighten(image, camera, eye, azimuth, turn, start, end, top, bottom, pixels, lens=None, frame=False):
    """
    The wall as seen from straight in front, cut out of a photo (rows,
    columns, colours): start on the left, top row first. With frame, also
    which of its pixels the photo shows at all: a 360° photo shows them
    all, an ordinary one (lens) only what was inside its frame.
    """
    length = float(np.hypot(*(end - start)))
    wide, tall = int(length * pixels), int((top - bottom) * pixels)
    along = (np.arange(wide) + 0.5) / wide
    up = top - (np.arange(tall) + 0.5) / tall * (top - bottom)
    dx = start[0] + (end[0] - start[0]) * along - camera[0]
    dy = start[1] + (end[1] - start[1]) * along - camera[1]
    bearing = np.degrees(np.arctan2(dx, dy)) + turn
    rise = np.degrees(np.arctan2(up[:, None] - eye, np.hypot(dx, dy)[None, :]))
    off = (bearing - azimuth + 180) % 360 - 180
    high, across = image.shape[:2]
    if lens:
        u, v, inside = in_frame(lens, azimuth, bearing[None, :], rise, high, across)
        cut = image[v, u]
        cut[~inside] = 0
        return (cut, inside) if frame else cut
    u = np.clip(((off / 360 + 0.5) * across).astype(int), 0, across - 1)
    v = np.clip(((0.5 - rise / 180) * high).astype(int), 0, high - 1)
    cut = image[v, u[None, :].repeat(tall, axis=0)]
    return (cut, np.ones(cut.shape[:2], bool)) if frame else cut


def sky_and_green(view):
    """
    In a straightened photo: what is sky, and what is leaves. Sky is only
    what is open to the top of the picture: white trim and sunlit plaster
    are as bright as cloud, but have house above them. Leaves are whatever
    is greener than it is red or blue.
    """
    bright = is_sky(view.transpose(2, 0, 1))
    sky = bright & (np.cumsum(~bright, axis=0) < 8)
    red, green, blue = (view[..., k].astype(np.int16) for k in range(3))
    return sky, (green >= red) & (green >= blue) & (green - np.minimum(red, blue) > 6) & ~sky


def skyline_seen(sky, hidden, camera, eye, azimuth, turn, start, end, top, bottom):
    """
    Where roof meets sky in a straightened photo, as directions from the
    camera: degrees right of the photo's own direction, and degrees above
    the horizon. Only where a house meets the sky: a tree in front (hidden)
    says nothing about where the house is.
    """
    tall, wide = sky.shape
    solid = ~sky
    first = solid.argmax(axis=0)
    open_above = ~solid[0] & solid.any(axis=0)
    below = np.clip(first[None, :] + np.arange(1, 12)[:, None], 0, tall - 1)
    house = (~hidden[below, np.arange(wide)[None, :]]).mean(axis=0) > 0.8
    columns = np.nonzero(open_above & house)[0]
    columns = columns[::max(1, len(columns) // 120)]
    along = (columns + 0.5) / wide
    dx = start[0] + (end[0] - start[0]) * along - camera[0]
    dy = start[1] + (end[1] - start[1]) * along - camera[1]
    up = top - first[columns] / tall * (top - bottom)
    off = (np.degrees(np.arctan2(dx, dy)) + turn - azimuth + 180) % 360 - 180
    return off, np.degrees(np.arctan2(up - eye, np.hypot(dx, dy)))


def fit_to_wall(seen, cameras, eyes, azimuths, turn, surface, grid, start, end):
    """
    Move and turn a wall's photos, all in the same way, until the roofs
    they show against the sky are where the surface model has them: the
    eaves give the distance to the wall, the corners the place along it.
    The photos were taken seconds apart on one ride, so they are wrong
    together, and one photo alone has too little roof to be placed by.
    Tried a metre and a degree apart first, then half as far round the best.
    Returns what was changed, and each photo's misfit before and after in
    degrees.
    """
    ahead = (end - start) / np.hypot(*(end - start))
    out = np.array([ahead[1], -ahead[0]])
    reach = np.arange(1.0, WALL_REACH, 0.75)

    def misfit(alongs, acrosses, turns):
        rays = []
        for (off, rise), azimuth in zip(seen, azimuths):
            bearing = np.radians(azimuth + turns[:, None] + off[None, :] - turn)
            rays.append((np.sin(bearing)[..., None] * reach, np.cos(bearing)[..., None] * reach, rise))
        miss = np.zeros((len(seen), len(alongs), len(acrosses), len(turns)), np.float32)
        for i, a in enumerate(alongs):
            for j, c in enumerate(acrosses):
                for n, (east, north, rise) in enumerate(rays):
                    x, y = cameras[n] + a * ahead + c * out
                    col = np.clip(((x + east - grid.c) / grid.a).astype(int), 0, surface.shape[1] - 1)
                    row = np.clip(((grid.f - (y + north)) / grid.a).astype(int), 0, surface.shape[0] - 1)
                    model = np.degrees(np.arctan2(np.nan_to_num(surface[row, col] - eyes[n], nan=-100.0), reach)).max(axis=-1)
                    miss[n, i, j] = np.minimum(np.abs(np.maximum(model, 0) - rise[None, :]), WALL_CAP).mean(axis=1)
        cost = (miss.mean(axis=0) + WALL_STAY[0] * (np.abs(alongs)[:, None, None] + np.abs(acrosses)[None, :, None])
                + WALL_STAY[1] * np.abs(turns)[None, None, :])
        i, j, k = np.unravel_index(cost.argmin(), cost.shape)
        return alongs[i], acrosses[j], turns[k], miss[:, i, j, k]

    before = misfit(np.zeros(1), np.zeros(1), np.zeros(1))[3]
    a, c, t, _ = misfit(np.arange(-WALL_ALONG, WALL_ALONG + 0.01), np.arange(-WALL_ACROSS, WALL_ACROSS + 0.01),
                        np.arange(-WALL_TURN, WALL_TURN + 0.01))
    near = np.array([-0.5, 0.0, 0.5])
    a, c, t, after = misfit(a + near, c + near, t + near)
    return (float(a), float(c), float(t), a * ahead + c * out), before, after


def fit_wall(views, photos, pictures, cameras, camera_z, turn, surface, grid, start, end, top, bottom):
    """
    A wall's photos fitted to its corners and eaves. Returns how far to
    move them and how many degrees to turn them, or nothing to change where
    too little roof shows against the sky.
    """
    ahead = (end - start) / np.hypot(*(end - start))
    ends = start - ahead * WALL_BESIDE, end + ahead * WALL_BESIDE
    seen, used = [], []
    for n in views:
        wider, shown = straighten(pictures(n).transpose(1, 2, 0), cameras[n], camera_z[n], photos[n]["azimuth"], turn,
                                  *ends, top + WALL_OVER, bottom, WALL_PIXELS, photos[n].get("lens"), True)
        sky, green = sky_and_green(wider)
        # Past the edge of an ordinary photo there is neither sky nor house.
        sky &= shown[0][None, :]
        green |= ~shown
        off, rise = skyline_seen(sky, green, cameras[n], camera_z[n], photos[n]["azimuth"], turn, *ends, top + WALL_OVER, bottom)
        if len(off) >= WALL_FEWEST:
            seen.append((off, rise)), used.append(n)
    if not used:
        return np.zeros(2), 0.0, None
    (along, across, turned, shift), before, after = fit_to_wall(
        seen, cameras[used], camera_z[used], [photos[n]["azimuth"] for n in used], turn, surface, grid, start, end)
    if after.mean() >= before.mean():
        return np.zeros(2), 0.0, None
    return shift, turned, (float(before.mean()), float(after.mean()))


def not_wall(patch):
    """
    How much of a wall's picture is not wall: sky and leaves. Sky is blue
    or bright and open to the top or a side of the picture: a window that
    mirrors the sky has wall round it, and white plaster has house above. Leaves are greener than they are
    red or blue, in shade too, and not pale: a house painted light green is
    still a house.
    """
    red, green, blue = patch.astype(np.int16)
    blue_sky = (blue > red + 10) & (blue > green - 5) & (blue > 90)
    light = blue_sky | ((red > 215) & (green > 215) & (blue > 215))
    open_sky = light & ((np.cumsum(~light, axis=0) < 2) | (np.cumsum(~light, axis=1) < 2)
                        | (np.cumsum(~light[:, ::-1], axis=1)[:, ::-1] < 2))
    leaves = (green >= red) & (green >= blue) & (green - np.minimum(red, blue) > 6) & (red + green + blue < 560)
    return float((open_sky | leaves).mean())


BESIDE_ROWS = (0.1, 0.6)    # the part of a picture's height, from the top, where sky beside the house is looked for
BESIDE_SHARE = 0.6          # share of those rows that must be open sky for a column to be beside the house
BESIDE_MOST = (3.0, 0.15)   # metres, and share of the picture's width, that may be cut from one end


def sky_beside(patch):
    """
    How many columns at the left and right end of a wall's picture
    (colours, rows, columns) show sky beside the house and not the wall.
    A photo's place is a little off, and at a corner that stands free the
    picture then runs past the house. Below the eaves a wall has no sky in
    it, so sky that reaches in from the picture's edge, row after row, is
    beside the house. A wall as pale as cloud looks the same all the way
    across, and nothing is cut from it.
    """
    tall, wide = patch.shape[1:]
    most = min(int(BESIDE_MOST[0] * PIXELS), int(BESIDE_MOST[1] * wide))
    band = is_sky(patch[:, int(tall * BESIDE_ROWS[0]):int(tall * BESIDE_ROWS[1])])
    found = []
    for rows in (band, band[:, ::-1]):
        beside = (rows & (np.cumsum(~rows, axis=1) < 2)).mean(axis=0) > BESIDE_SHARE
        count = wide if beside.all() else int(beside.argmin())
        found.append(count if 2 <= count <= most else 0)
    return found


THROUGH_DEEP = 0.35         # share of a picture's height that blue sky reaches down from its top edge...
THROUGH_WIDE = 0.5          # ...over this many metres side by side: the photo looks past the house there
WALL_LOWEST = 4.5           # metres: lower walls get no picture. From the street a shed or a garage
                            # is mostly its fence, its hedge and the cars in front of it


def blue_sky(patch):
    """Which pixels of a picture (colours, rows, columns) are clearly blue sky. Cloud is left out: plaster is as pale."""
    red, green, blue = patch.astype(np.int16)
    return (blue > red + 10) & (blue > green - 5) & (blue > 90)


def sky_through(patch):
    """
    Whether a wall's picture shows sky where the wall should be: blue from
    the top edge far down, over a stretch of the wall. The photo then looks
    down a street, past a corner or over a house lower than the model has
    it, and what it shows is not this wall. Windows mirror the sky too, but
    have wall above them.
    """
    deep = (np.cumsum(~blue_sky(patch), axis=0) < 2).sum(axis=0) > THROUGH_DEEP * patch.shape[1]
    edges = np.flatnonzero(np.diff(np.r_[0, deep.astype(np.int8), 0]))
    return bool(len(edges) and (edges[1::2] - edges[::2]).max() >= THROUGH_WIDE * PIXELS)


def without_sky(patch):
    """
    A wall's picture with the sky painted over. Between gables and dormers,
    and where the picture runs a little past the house, a photo shows sky
    that the wall on the model does not have. Blue that is open to the top
    or a side of the picture is given the wall's own colour, the middle
    colour of the rest. Blue with wall round it is a window, and stays.
    """
    blue = blue_sky(patch)
    reached = blue & ((np.cumsum(~blue, axis=0) < 2) | (np.cumsum(~blue, axis=1) < 2)
                      | (np.cumsum(~blue[:, ::-1], axis=1)[:, ::-1] < 2))
    if not reached.any() or reached.all():
        return patch
    # Once more from what was reached, downwards: sky behind a chimney or under a wire.
    reached |= blue & (np.cumsum(~(blue & reached.any(axis=0)[None, :]), axis=0) < 4)
    patch = patch.copy()
    patch[:, reached] = np.median(patch[:, ~reached], axis=1).astype(np.uint8)[:, None]
    return patch


PLUMB_LONG = 1.5            # metres: shorter lines say nothing about which way is up
PLUMB_NEAR = 25.0           # degrees off plumb within which a line is taken for an upright one
PLUMB_FEWEST = 4            # upright lines needed to tell
PLUMB_OFF = 5.0             # degrees their middle one may lean


def off_plumb(patch):
    """
    How far the upright lines of a wall's picture lean, in degrees: corners,
    window sides, drainpipes. Wherever the camera stood, what is plumb on
    the wall is plumb in its picture, as long as the photo's own sense of
    up and down is right. So a picture whose upright lines lean is from a
    photo that is turned wrong, and nothing else in it is in its place
    either. None where too few lines are found to tell.
    """
    grey = patch.mean(axis=0).astype(np.uint8)
    long = int(PLUMB_LONG * PIXELS)
    lines = cv2.HoughLinesP(cv2.Canny(grey, 40, 120), 1, np.pi / 180, threshold=long, minLineLength=long, maxLineGap=2)
    if lines is None:
        return None
    x1, y1, x2, y2 = np.asarray(lines, float).reshape(-1, 4).T
    lean = (np.degrees(np.arctan2(x2 - x1, y2 - y1)) + 90) % 180 - 90
    upright = np.abs(lean) < PLUMB_NEAR
    if upright.sum() < PLUMB_FEWEST:
        return None
    lean, length = lean[upright], np.hypot(x2 - x1, y2 - y1)[upright]
    order = np.argsort(lean)
    summed = np.cumsum(length[order])
    return float(abs(lean[order][np.searchsorted(summed, summed[-1] / 2)]))


LEVEL_NEAR = 35.0           # degrees off level within which a line is taken for a level one
LEVEL_OFF = 6.0             # degrees off level beyond which it is aslant
LEVEL_FEWEST = 8            # times PLUMB_LONG of level lines needed to tell
LEVEL_ASLANT = 0.4          # share of them that may be aslant


def aslant(patch):
    """
    How much of what runs level on a wall's picture does not: the share,
    by length, of its near-level lines (window sills, cornices, balcony
    fronts) that slant. Seen from straight in front, as the picture is,
    every level line on the wall is level wherever the camera stood. A
    line that slants lies on another plane: the house round the corner,
    or the wall of the house behind, seen at an angle. A picture with many
    of them shows something else than the wall. None where too few level
    lines are found to tell.
    """
    grey = patch.mean(axis=0).astype(np.uint8)
    long = int(PLUMB_LONG * PIXELS)
    lines = cv2.HoughLinesP(cv2.Canny(grey, 40, 120), 1, np.pi / 180, threshold=long, minLineLength=long, maxLineGap=2)
    if lines is None:
        return None
    x1, y1, x2, y2 = np.asarray(lines, float).reshape(-1, 4).T
    slant = np.abs((np.degrees(np.arctan2(y2 - y1, x2 - x1)) + 90) % 180 - 90)
    length = np.hypot(x2 - x1, y2 - y1)
    level = slant < LEVEL_NEAR
    if length[level].sum() < LEVEL_FEWEST * long:
        return None
    return float(length[level & (slant > LEVEL_OFF)].sum() / length[level].sum())


def wall_picture(image, camera, eye, azimuth, turn, start, end, top, bottom, finer=1, lens=None, houses=None):
    """
    One piece of wall cut out of a photo (colours, rows, columns), as
    it is seen from outside: from its start on the left to its end on the
    right, top row first. The model's wall often reaches above the real
    eaves, and the photo shows sky there: the picture starts at the first
    row that is mostly house. Sky beside the house at either end is cut
    away too, and the rest fills the wall. Returns how much of it is not
    wall, the picture, and the heights it runs between; nothing where it
    shows mostly sky throughout, or sky where the wall should be, or
    upright lines that lean, or level ones that slant, or where
    an ordinary photo (lens) does not have the whole piece in its frame.
    Where the photo comes with a reading of what in it is house (houses),
    what is not wall is all that is not house: road, cars, the inside of
    the car the camera sat in.
    """
    patch, shown = straighten(image.transpose(1, 2, 0), camera, eye, azimuth, turn, start, end, top, bottom, PIXELS * finer, lens, True)
    if shown.mean() < FRAMED:
        return None
    patch = patch.transpose(2, 0, 1)
    if finer > 1:
        tall, wide = patch.shape[1] // finer, patch.shape[2] // finer
        patch = patch[:, :tall * finer, :wide * finer].reshape(3, tall, finer, wide, finer).mean(axis=(2, 4)).astype(np.uint8)
    if patch.shape[1] < 4 or patch.shape[2] < 4:
        return None
    tall = patch.shape[1]
    house = is_sky(patch).mean(axis=1) < 0.5
    if not house.any() or house.argmax() > tall * 0.6:
        return None
    cut = int(house.argmax())
    if cut:
        patch = patch[:, cut:]
        top -= cut / tall * (top - bottom)
    left, right = sky_beside(patch)
    patch = patch[:, :, left:patch.shape[2] - right]
    if sky_through(patch) or (off_plumb(patch) or 0) > PLUMB_OFF or (aslant(patch) or 0) > LEVEL_ASLANT:
        return None
    other = not_wall(patch)
    if houses is not None:
        house = straighten(houses[:, :, None], camera, eye, azimuth, turn, start, end, top, bottom, PIXELS / 2, lens)
        other = max(other, float((house == 0).mean()))
    return other, without_sky(patch), top, bottom


def fitted_cameras(area, bbox, sequence=None):
    """
    The area's photos with their places and directions fitted to the model.
    Returns the photos, their places in the grid, their heights, the grid's
    reference system, the angle between true north and the grid's, the
    ground model files, and the surface model round the photos.
    """
    folder = SOURCE / area
    out = OUT / area
    surface_tif = out / "surface.tif"
    lasers = sorted((folder / "laser").glob("*.laz"))
    tifs = sorted((folder / "ground").glob("*.tif"))
    if not surface_tif.exists() or not lasers or not tifs:
        sys.exit("Run scripts/fetch_sweden.py, heights.py and surface.py first: "
                 "the photos are fitted to the surface model.")
    with laspy.open(lasers[0]) as reader:
        crs = reader.header.parse_crs().to_2d()
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    # Compass bearings are from true north, the grid's north is a little off it.
    turn = Proj(crs).get_factors((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2).meridian_convergence

    photos = find_photos(bbox, sequence)
    if not photos:
        sys.exit("No usable Panoramax photos in that area.")
    cx, cy = to_grid.transform([q["lon"] for q in photos], [q["lat"] for q in photos])
    cameras = np.column_stack([cx, cy])
    print(f"{len(photos)} photos in the catalogue for this area")
    # Photos matched to each other have better places and directions than the recorded ones.
    stored = out / "cameras.json"
    matched = json.loads(stored.read_text()) if stored.exists() else {}
    for n, q in enumerate(photos):
        if q["id"] in matched:
            cameras[n] = matched[q["id"]]["x"], matched[q["id"]]["y"]
            q["azimuth"], q["matched"] = matched[q["id"]]["azimuth"], matched[q["id"]].get("piece", 0) + 1

    # Fit the photos to the model by their skylines, one ride at a time.
    cache = folder / "panoramax"
    cache.mkdir(exist_ok=True)
    margin = FIT_ALONG + FIT_FAR + 5
    with rasterio.open(surface_tif) as src:
        window = rasterio.windows.from_bounds(
            cameras[:, 0].min() - margin, cameras[:, 1].min() - margin,
            cameras[:, 0].max() + margin, cameras[:, 1].max() + margin, src.transform,
        ).round_offsets().round_lengths().intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        surface = src.read(1, window=window)
        grid = src.window_transform(window)
    for ride in sorted({q["ride"] for q in photos}):
        members = sorted((n for n, q in enumerate(photos) if q["ride"] == ride), key=lambda n: photos[n]["time"])
        if photos[members[0]].get("lens"):
            continue   # an ordinary photo has no skyline all the way round: it stays where Mapillary worked out it was
        stiff = [n for n in members if photos[n].get("matched")]
        if len(stiff) >= FIT_FEWEST:
            # COLMAP may have split the ride into pieces it could not join: each is stiff on its own.
            for piece in sorted({photos[n]["matched"] for n in stiff}):
                group = [n for n in stiff if photos[n]["matched"] == piece]
                places, azimuths, (east, north, turned, size), before, after = fit_stiff(
                    lambda n: picture(photos[group[n]], cache), cameras[group],
                    [photos[n]["azimuth"] for n in group], surface, grid, tifs, turn)
                cameras[group] = places
                for n, azimuth in zip(group, azimuths):
                    photos[n]["azimuth"] = float(azimuth)
                print(f"ride {ride[:8]} piece {piece - 1}: {len(group)} photos matched to each other; moved {east:+.0f} m east "
                      f"and {north:+.0f} m north, turned {turned:+.1f}°, sized {size:.2f}; skyline off by {before:.1f}° before, {after:.1f}° after")
            for n in set(members) - set(stiff):
                cameras[n] = np.nan   # not matched: not used beside photos that are
            continue
        if len(members) < FIT_FEWEST:
            print(f"ride {ride[:8]}: {len(members)} photos, too few to fit, used as recorded")
            continue
        places, azimuths, (along, across, turned), before, after = fit_ride(
            lambda n: picture(photos[members[n]], cache), cameras[members],
            [photos[n]["azimuth"] for n in members], surface, grid, tifs, turn)
        cameras[members] = places
        for n, azimuth in zip(members, azimuths):
            photos[n]["azimuth"] = float(azimuth)
        print(f"ride {ride[:8]}: {len(members)} photos moved {along:+.0f} m along and {across:+.0f} m across, "
              f"turned {turned:+.1f}°; skyline off by {before:.1f}° as recorded, {after:.1f}° after")
    camera_z = ground_heights(tifs, cameras[:, 0], cameras[:, 1]) + CAMERA_HEIGHT

    return photos, cameras, camera_z, crs, turn, tifs, surface, grid


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", required=True, help="west,south,east,north in WGS84")
    p.add_argument("--sequence", help="use only the photos of this Panoramax sequence (collection id)")
    args = p.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]
    folder = SOURCE / args.area
    out = OUT / args.area
    cache = folder / "panoramax"
    photos, cameras, camera_z, crs, turn, tifs, surface, grid = fitted_cameras(args.area, bbox, args.sequence)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)

    footprints, properties = read_footprints(out / "buildings.geojson", crs)
    tree = shapely.STRtree(footprints)
    xs, ys = to_grid.transform([bbox[0], bbox[0], bbox[2], bbox[2]], [bbox[1], bbox[3], bbox[1], bbox[3]])
    area = shapely.box(min(xs), min(ys), max(xs), max(ys))

    # The walls, in pieces, each with the photos that see it well, best placed first.
    pieces, edges = [], []
    ordinary = np.array([bool(q.get("lens")) for q in photos])
    for i in tree.query(area, predicate="intersects"):
        for polygon in polygons(footprints[i]):
            ring = shapely.get_coordinates(orient(polygon.simplify(0.05), 1.0).exterior)
            for a, b in zip(ring[:-1], ring[1:]):
                length = float(np.hypot(*(b - a)))
                if length < 2 or float(properties[i]["height"]) < WALL_LOWEST:
                    continue
                outward = np.array([b[1] - a[1], a[0] - b[0]]) / length
                edges.append((a, b, int(i)))
                count = math.ceil(length / PIECE)
                for k in range(count):
                    start, end = a + (b - a) * k / count, a + (b - a) * (k + 1) / count
                    middle = (start + end) / 2
                    to_camera = cameras - middle
                    distance = np.hypot(to_camera[:, 0], to_camera[:, 1])
                    facing = (to_camera @ outward) / np.maximum(distance, 1e-6)
                    framed = np.nonzero(ordinary & (distance >= NEAR) & (distance <= FAR) & (facing >= FLATTEST))[0]
                    score = np.where((distance >= NEAR) & (distance <= FAR) & (facing >= FLATTEST),
                                     facing - np.abs(distance - BEST) / FAR - ROUND_FIRST * ordinary, -np.inf)
                    # An ordinary photo must have both ends of the piece in its frame, at the camera's own height.
                    for spot in (start, end):
                        there = spot - cameras[framed]
                        bearing = np.degrees(np.arctan2(there[:, 0], there[:, 1])) + turn
                        score[framed[~np.array([in_frame(photos[c]["lens"], photos[c]["azimuth"], b, 0.0, 3, 4)[2]
                                                for c, b in zip(framed, bearing)], bool)]] = -np.inf
                    choice = []
                    for best in np.argsort(-score):
                        if not np.isfinite(score[best]) or len(choice) == CHOICES:
                            break
                        if any(np.hypot(*(cameras[best] - cameras[n])) < APART for n in choice):
                            continue  # the photo next to one already chosen shows the same
                        # Nothing may stand between the camera and the piece, its ends included:
                        # a house that hides one end would be painted on the wall there.
                        sights = [shapely.LineString([cameras[best], spot + outward * 0.5 + (middle - spot) * 0.1])
                                  for spot in (start, middle, end)]
                        if not any(tree.query(sight, predicate="intersects").size for sight in sights):
                            choice.append(int(best))
                    if choice:
                        pieces.append((start, end, int(i), float(properties[i]["height"]), choice[0], len(edges) - 1, choice))
    if not pieces:
        sys.exit("No wall in that area is seen by a photo.")
    print(f"{len(pieces)} pieces of wall are seen")

    ends = np.array([[q[0], q[1]] for q in pieces]).reshape(-1, 2)
    floor = ground_heights(tifs, ends[:, 0], ends[:, 1]).reshape(-1, 2)

    # Each wall's photos are fitted to its corners and eaves, together: the
    # ride's fit leaves them a few metres off, which shows at every corner.
    kept = {}

    def cached(n):
        if n not in kept:
            if len(kept) > 12:
                kept.pop(next(iter(kept)))
            kept[n] = picture(photos[n], cache)
        return kept[n]

    large = {}

    def full_size(n):
        if n not in large:
            if len(large) > 4:
                large.pop(next(iter(large)))
            large[n] = sharp_picture(photos[n], cache)
        return large[n]

    moved, fits = {}, []
    for e in sorted({q[5] for q in pieces}):
        a, b, i = edges[e]
        own = [n for n in range(len(pieces)) if pieces[n][5] == e]
        if np.hypot(*(b - a)) < WALL_SHORTEST or not np.isfinite(floor[own]).all():
            continue
        views = list(dict.fromkeys(pieces[n][4] for n in own))
        if photos[views[0]].get("matched"):
            continue  # matched photos are in place already, and stay in step with each other
        middle = (a + b) / 2
        for n in np.argsort(np.hypot(*(cameras - middle).T)):   # and the photos taken next to them
            if len(views) >= WALL_VIEWS:
                break
            if n not in views and photos[n]["ride"] == photos[views[0]]["ride"] and np.hypot(*(cameras[n] - cameras[views[0]])) < 15:
                views.append(int(n))
        shift, turned, fit = fit_wall(views, photos, cached, cameras, camera_z, turn, surface, grid, a, b,
                                      float(floor[own].max()) + pieces[own[0]][3], float(floor[own].min()))
        if fit:
            moved[e] = (shift, turned)
            fits.append(fit)
    if fits:
        print(f"{len(fits)} walls had their photos fitted to corners and eaves: roofline off by "
              f"{np.mean([f[0] for f in fits]):.1f}° before, {np.mean([f[1] for f in fits]):.1f}° after")

    # Each piece from the best placed photo that shows wall: a photo well
    # placed can still look past the house, or have a tree in front, and then
    # the next is tried. A piece no photo shows well gets no picture, and
    # keeps its house's colour.
    walls, pictures, used, poor, sources = [], [], set(), 0, []
    token = mapillary_token()
    for n in range(len(pieces)):
        start, end, building, height, _, e, choice = pieces[n]
        shift, turned = moved.get(e, (np.zeros(2), 0.0))
        if not np.isfinite(floor[n]).all():
            continue
        best = None
        for number in choice:
            if not np.isfinite(camera_z[number]):
                continue
            image, full = full_size(number)
            cut = wall_picture(image, cameras[number] + shift, camera_z[number], photos[number]["azimuth"] + turned,
                               turn, start, end, float(floor[n].max()) + height, float(floor[n].min()), FINER if full else 1,
                               photos[number].get("lens"), houses_seen(photos[number], cache, token))
            if cut is not None and (best is None or cut[0] < best[0][0]):
                best = (cut, number)
            if best is not None and best[0][0] <= NOT_WALL / 2:
                break  # good enough: the photos are tried best placed first
        if best is None or best[0][0] > NOT_WALL:
            poor += 1
            continue
        (_, patch, top, bottom), number = best
        used.add(number)
        sources.append(number)
        walls.append((building, *start, *end, top, bottom, patch.shape[1], patch.shape[2]))
        pictures.append(patch.astype(np.uint8).ravel())
    print(f"{poor} pieces are left plain: no photo shows enough of the wall itself")
    if not walls:
        sys.exit("No wall could be given a picture.")

    used = sorted(used)
    people = sorted({photos[n]["by"] for n in used})
    licences = sorted({photos[n]["licence"] for n in used})
    via = " and ".join(sorted({photos[n].get("via", "Panoramax") for n in used}))
    notice = (f"Facades: photos by {', '.join(people)} via {via}, processed, "
              f"{' / '.join(licences).replace('-', ' ')}")
    target = out / "facades.npz"
    np.savez_compressed(target, walls=np.array(walls, float), pixels=np.concatenate(pictures), notice=notice)
    print(f"{len(walls)} walls have a picture, {target.stat().st_size / 1e6:.1f} MB, to out/{args.area}/facades.npz")
    if ordinary.any():
        print(f"{sum(1 for n in sources if ordinary[n])} of them from ordinary photos, the rest from 360° photos")
    print(notice)
    print("Run scripts/mesh.py again to paint them on the model.")


if __name__ == "__main__":
    main()
