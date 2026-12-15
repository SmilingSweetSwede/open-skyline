#!/usr/bin/env python3
"""
Read a facade out of street-level photos, and draw it anew.

scripts/facades.py lays the photos themselves on the walls, with the trees,
cars and people that stood in front. This script only reads the photos: what
the wall is made of, its colours, where its windows and doors are. The
facade is then drawn from those numbers, and no pixel of a photo is in it.

A first test, one wall at a time, not yet used by scripts/mesh.py.

  1. Photos: up to VIEWS photos that see the wall well, from different spots
     (the places and directions fitted by scripts/facades.py).
  2. Straightened: each photo is redrawn as the wall seen from straight in
     front, PIXELS pixels to the metre.
  3. Found: Grounding DINO finds windows, doors and balconies, and what
     hides the wall (trees, bushes, cars, people, bicycles, signs, poles),
     by their names. SAM 2 cuts each out exactly. What hides the wall is
     never read for colour or material.
  4. Read: the wall's colour from bare wall in plain light; material by
     SigLIP on squares of bare wall; plinth; windows and doors in metres.
     The best photo decides, the others add what it could not see.
  5. Carried on: a row of windows goes on at the same distance and size
     behind whatever hid the wall, and those windows are marked as assumed.
  6. Drawn: material pattern, plinth, windows and doors, from the numbers.

All three models have Apache-2.0 weights. The numbers come from Panoramax
photos, so the source and licence are kept with them.

Before any of that the wall's photos are fitted to it, all moved and turned
in the same way: in a wider picture of each, the line where roof meets sky
(not where a tree does) is laid against the surface model's roofs. The
eaves give the distance to the wall, the corners the place along it.

Not done yet: panes, frames and trim read from the photo, passages through
a house, balconies, walls no photo sees.

Input:  as scripts/facades.py. Photos are fetched at full size and kept in
        data/<area>/panoramax/sharp/.
Output: out/<area>/facades/wall<N>.json (the numbers: enough to draw the
        facade again without the photos), wall<N>-drawn.png, and
        wall<N>-compare.jpg: photo, what was found in it, what was drawn.

Usage, from the repository root (wants a graphics card):
  docker build -f Dockerfile.facades -t open-skyline-facades .
  docker run --rm --gpus all -u $(id -u):$(id -g) -e HOME=/tmp -v "$PWD":/repo open-skyline-facades \\
      python scripts/facade_read.py --bbox 17.630,59.856,17.640,59.860            # lists the walls
  ... python scripts/facade_read.py --bbox 17.630,59.856,17.640,59.860 --wall 4   # reads one
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from pyproj import Transformer
from shapely.geometry.polygon import orient

from facades import FAR, FLATTEST, NEAR, BEST, fitted_cameras, get, ground_heights
from mesh import polygons
from surface import read_footprints

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "data"
OUT = REPO / "out"

SHORTEST = 8.0     # metres: shorter walls are not read
VIEWS = 4          # photos a facade is read from, at most
APART = 3.0        # metres between the cameras of two such photos
PIXELS = 40        # per metre of wall in the straightened photo
ABOVE = 1.5        # metres above the model's wall the photo is kept, to find the real eaves


def sharp_picture(photo, folder):
    """A photo at full size, as rows of pixels, fetched once and kept."""
    path = folder / f"{photo['id']}.jpg"
    if not path.exists():
        path.write_bytes(get(photo["sharp"]))
        time.sleep(0.5)  # the photos are on a volunteer's server
    return np.asarray(Image.open(path).convert("RGB"))


def walls_seen(footprints, properties, cameras, area):
    """Every wall long enough, with the photos that see it, best first."""
    tree = shapely.STRtree(footprints)
    walls = []
    for i in tree.query(area, predicate="intersects"):
        for polygon in polygons(footprints[i]):
            ring = shapely.get_coordinates(orient(polygon.simplify(0.3), 1.0).exterior)
            for a, b in zip(ring[:-1], ring[1:]):
                length = float(np.hypot(*(b - a)))
                if length < SHORTEST:
                    continue
                outward = np.array([b[1] - a[1], a[0] - b[0]]) / length
                middle = (a + b) / 2
                to_camera = cameras - middle
                distance = np.hypot(to_camera[:, 0], to_camera[:, 1])
                facing = (to_camera @ outward) / np.maximum(distance, 1e-6)
                score = np.where((distance >= NEAR) & (distance <= FAR) & (facing >= FLATTEST),
                                 facing - np.abs(distance - BEST) / FAR, -np.inf)
                views = []
                for n in np.argsort(-score):
                    if not np.isfinite(score[n]) or len(views) == VIEWS:
                        break
                    if any(np.hypot(*(cameras[n] - cameras[m])) < APART for m in views):
                        continue
                    sight = shapely.LineString([cameras[n], middle + outward * 0.5])
                    if not tree.query(sight, predicate="intersects").size:
                        views.append(int(n))
                if views:
                    walls.append({"building": int(i), "start": a, "end": b, "length": length,
                                  "height": float(properties[i]["height"]), "views": views})
    return walls


def straighten(image, camera, eye, azimuth, turn, start, end, top, bottom, pixels=PIXELS):
    """The wall as seen from straight in front, cut out of a 360° photo: start on the left, top row first."""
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
    u = np.clip(((off / 360 + 0.5) * across).astype(int), 0, across - 1)
    v = np.clip(((0.5 - rise / 180) * high).astype(int), 0, high - 1)
    return image[v, u[None, :].repeat(tall, axis=0)]


PARTS = ("window", "door", "balcony")
HIDES = ("tree", "bush", "car", "person", "bicycle", "sign", "pole")
SURE = 0.25        # how sure the detector must be of a thing
FINDER = "IDEA-Research/grounding-dino-base"
CUTTER = "facebook/sam2.1-hiera-large"
WALL, WINDOW, DOOR, BALCONY, HIDDEN, SKY = 0, 1, 2, 3, 10, 11
SHOWN = {WALL: (200, 190, 170), WINDOW: (60, 110, 200), DOOR: (150, 80, 30), BALCONY: (230, 200, 40),
         HIDDEN: (40, 160, 60), SKY: (255, 255, 255)}
MODELS = {}


def models():
    """The two models, loaded once: one finds things by their names, one cuts each out exactly."""
    if not MODELS:
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model, Sam2Processor
        device = "cuda" if torch.cuda.is_available() else "cpu"
        MODELS.update(
            torch=torch, device=device,
            find_in=AutoProcessor.from_pretrained(FINDER),
            find=AutoModelForZeroShotObjectDetection.from_pretrained(FINDER).to(device).eval(),
            cut_in=Sam2Processor.from_pretrained(CUTTER),
            cut=Sam2Model.from_pretrained(CUTTER).to(device).eval(),
        )
    return MODELS


def find_things(view):
    """
    What is in a straightened photo: each thing's name, how sure, its box
    (left, top, right, bottom in pixels) and exactly which pixels are it.
    """
    m = models()
    torch = m["torch"]
    image = Image.fromarray(view)
    names = PARTS + HIDES
    with torch.no_grad():
        asked = m["find_in"](images=image, text=". ".join(f"a {n}" for n in names) + ".", return_tensors="pt").to(m["device"])
        found = m["find_in"].post_process_grounded_object_detection(
            m["find"](**asked), asked.input_ids, threshold=SURE, text_threshold=SURE,
            target_sizes=[view.shape[:2]])[0]
    things = []
    for box, score, label in zip(found["boxes"].tolist(), found["scores"].tolist(), found["text_labels"]):
        name = next((n for n in names if n in label), None)
        share = (box[2] - box[0]) * (box[3] - box[1]) / (view.shape[0] * view.shape[1])
        if name and not (name in PARTS and share > 0.3):  # a "window" as big as the wall is the wall
            things.append({"name": name, "sure": round(score, 2), "box": [round(v) for v in box]})
    if things:
        with torch.no_grad():
            asked = m["cut_in"](images=image, input_boxes=[[t["box"] for t in things]], return_tensors="pt").to(m["device"])
            masks = m["cut_in"].post_process_masks(m["cut"](**asked, multimask_output=False).pred_masks.cpu(),
                                                   asked["original_sizes"])[0]
        for t, mask in zip(things, masks.numpy()):
            t["pixels"] = mask[0].astype(bool)
    return things


def classes(view, things):
    """Each pixel's class. Whatever hides the wall wins over the wall's own parts."""
    from facades import is_sky
    kind = np.full(view.shape[:2], WALL, np.uint8)
    for name, value in (("balcony", BALCONY), ("window", WINDOW), ("door", DOOR)):
        for t in things:
            if t["name"] == name:
                kind[t["pixels"]] = value
    # Sky is only what is open to the top of the picture: white trim and
    # sunlit plaster are as bright as cloud, but have house above them.
    bright = is_sky(view.transpose(2, 0, 1))
    kind[bright & (np.cumsum(~bright, axis=0) < 8) & (kind == WALL)] = SKY
    for t in things:
        if t["name"] in HIDES:
            kind[t["pixels"]] = HIDDEN
    return kind


def coloured(kind):
    picture = np.zeros(kind.shape + (3,), np.uint8)
    for value, colour in SHOWN.items():
        picture[kind == value] = colour
    return picture


MATERIALS = {
    "plaster": "a plastered wall of a house",
    "brick": "a brick wall",
    "boards, lying": "a wall of horizontal wooden boards",
    "boards, standing": "a wall of vertical wooden boards",
    "sheet metal": "a wall of sheet metal",
    "concrete": "a concrete wall",
}
JUDGE = "google/siglip-base-patch16-224"
DRAWN = 24         # pixels per metre in the drawn facade
TRIM = 0.2         # metres round a window that may be trim and is not read as wall
SAME = 0.6         # metres: two windows closer than this, in two photos, are one window
SURE_OF_MATERIAL = 0.6  # below this the wall is drawn plain
ROW = 0.7          # metres: windows whose middles differ less in height are one row
ENOUGH = 0.3       # share of a facade that must be seen for its windows to be believed


def material(view, kind):
    """What the wall is made of, judged on a few squares of bare wall, and how sure."""
    m = models()
    torch = m["torch"]
    if "judge" not in m:
        from transformers import AutoModel, AutoProcessor
        m["judge_in"] = AutoProcessor.from_pretrained(JUDGE)
        m["judge"] = AutoModel.from_pretrained(JUDGE).to(m["device"]).eval()
    side = 2 * PIXELS
    bare = (kind == WALL).astype(np.float32)
    squares = []
    for row in range(0, kind.shape[0] - side, side // 2):
        for col in range(0, kind.shape[1] - side, side // 2):
            share = bare[row:row + side, col:col + side].mean()
            if share > 0.9:
                squares.append((share, row, col))
    squares = sorted(squares, reverse=True)[:8]
    if not squares:
        return None, 0.0
    crops = [Image.fromarray(view[r:r + side, c:c + side]) for _, r, c in squares]
    with torch.no_grad():
        asked = m["judge_in"](text=list(MATERIALS.values()), images=crops, padding="max_length", return_tensors="pt").to(m["device"])
        share = torch.softmax(m["judge"](**asked).logits_per_image, dim=1).mean(dim=0).cpu().numpy()
    return list(MATERIALS)[int(share.argmax())], float(share.max())


def lit_colour(pixels):
    """
    The colour of a surface from its pixels: the typical colour of those in
    plain light. The darkest third is shadow, the brightest tenth is glare
    or white trim.
    """
    pixels = pixels.reshape(-1, 3).astype(float)
    light = pixels.sum(axis=1)
    low, high = np.percentile(light, [35, 90])
    return [int(v) for v in np.median(pixels[(light >= low) & (light <= high)], axis=0)]


def metres(box, tall):
    """A box in pixels as left, bottom, width, height in metres on the wall."""
    return [box[0] / PIXELS, (tall - box[3]) / PIXELS, (box[2] - box[0]) / PIXELS, (box[3] - box[1]) / PIXELS]


def apart(a, b, room=0.3):
    """Whether two boxes (left, bottom, width, height) keep clear of each other."""
    return (a[0] > b[0] + b[2] + room or b[0] > a[0] + a[2] + room
            or a[1] > b[1] + b[3] + room or b[1] > a[1] + a[3] + room)


def read_wall(views, kinds, things, length, height, ground):
    """
    A facade's numbers, read from its straightened photos: what it is made
    of, its colours, and where its windows and doors are. Nothing of the
    photos themselves is kept.
    """
    tall, wide = kinds[0].shape
    assumed = []

    # Photos of one wall never line up exactly. The others are moved onto
    # the first by the windows they share.
    moves = [np.zeros(2)]
    first = [metres(t["box"], tall) for t in things[0] if t["name"] == "window"]
    for k in range(1, len(views)):
        offsets = []
        for t in things[k]:
            if t["name"] == "window" and first:
                box = metres(t["box"], tall)
                gaps = [np.array(f[:2]) - box[:2] for f in first]
                nearest = min(gaps, key=lambda g: np.hypot(*g))
                if np.hypot(*nearest) < 2.0:
                    offsets.append(nearest)
        moves.append(np.median(offsets, axis=0) if len(offsets) >= 2 else np.zeros(2))

    def boxes_of(name, widest, highest, lowest=None):
        """
        The best photo decides. The others only add what stands clear of
        everything found so far: photos never line up well enough to tell
        the same window twice from two windows side by side.
        """
        found = []
        for k in range(len(views)):
            for t in sorted((t for t in things[k] if t["name"] == name), key=lambda t: -t["sure"]):
                box = metres(t["box"], tall)
                box = [round(float(v), 2) for v in (box[0] + moves[k][0], box[1] + moves[k][1], box[2], box[3])]
                if not (0.3 < box[2] < widest and 0.4 < box[3] < highest):
                    continue
                if lowest is not None and box[1] - (ground[0] + (ground[1] - ground[0]) * box[0] / length) > lowest:
                    continue  # a door starts at the ground
                if all(apart(box, other) for other, _ in found):
                    found.append((box, k))
        return found

    windows = [{"at": box, "photo": k, "assumed": False} for box, k in boxes_of("window", 3.5, 3.5)]
    doors = [{"at": box, "photo": k} for box, k in boxes_of("door", 4.0, 4.0, lowest=0.6)]

    # How much of the wall each photo shows, and all of them together.
    grid = 4  # cells per metre
    seen = np.zeros((int(height * grid) + 1, int(length * grid) + 1), bool)
    for k, kind in enumerate(kinds):
        rows, cols = np.nonzero((kind != HIDDEN) & (kind != SKY))
        x = cols / PIXELS + moves[k][0]
        y = (tall - rows) / PIXELS + moves[k][1]
        ok = (x >= 0) & (x < length) & (y >= 0) & (y < height)
        seen[(y[ok] * grid).astype(int), (x[ok] * grid).astype(int)] = True
    visible = float(seen.mean())

    def hidden_at(box):
        part = seen[int(max(box[1], 0) * grid):int((box[1] + box[3]) * grid) + 1,
                    int(max(box[0], 0) * grid):int((box[0] + box[2]) * grid) + 1]
        return part.size == 0 or part.mean() < 0.5

    # Colours, from bare wall only: not near a window, never from what hides the wall.
    wall_pixels, trim_pixels, green = [], [], 0
    for k, (view, kind) in enumerate(zip(views, kinds)):
        near = np.zeros(kind.shape, bool)
        pad = int(TRIM * PIXELS)
        for t in things[k]:
            if t["name"] in ("window", "door"):
                l, u, r, d = t["box"]
                near[max(u - pad, 0):d + pad, max(l - pad, 0):r + pad] = True
        bare = (kind == WALL) & ~near
        wall_pixels.append(view[bare])
        trim_pixels.append(view[(kind == WALL) & near])
    wall_pixels = np.concatenate(wall_pixels)
    trim_pixels = np.concatenate(trim_pixels)
    if len(wall_pixels) < 500:
        return None
    r, g, b = wall_pixels.astype(int).T
    green = float(((g > r + 12) & (g > b + 12)).mean())
    wall = lit_colour(wall_pixels)
    trim = lit_colour(trim_pixels) if len(trim_pixels) > 200 else wall
    if np.abs(np.array(trim) - wall).sum() < 40:
        trim = None

    # The plinth: a band along the ground of another colour than the wall.
    view, kind = views[0], kinds[0]
    plinth, plinth_colour = 0.0, None
    base = tall - int(max(ground) * PIXELS)
    for step in range(1, 7):  # every 0.25 m up to 1.5 m
        band = slice(base - int(step * 0.25 * PIXELS), base - int((step - 1) * 0.25 * PIXELS))
        pixels = view[band][kind[band] == WALL]
        if len(pixels) < 100 or np.abs(np.array(lit_colour(pixels)) - wall).sum() < 60:
            break
        plinth, plinth_colour = step * 0.25, lit_colour(view[base - int(step * 0.25 * PIXELS):base][kind[base - int(step * 0.25 * PIXELS):base] == WALL])

    # Window frames: the rim of the window boxes in the first photo.
    rims = []
    for t in things[0]:
        if t["name"] == "window":
            l, u, r, d = t["box"]
            rim = max(2, int(0.1 * (r - l)))
            edge = np.zeros(kind.shape, bool)
            edge[u:d, l:r] = True
            edge[u + rim:d - rim, l + rim:r - rim] = False
            rims.append(view[edge & t["pixels"]])
    rims = np.concatenate(rims) if rims else np.zeros((0, 3))
    frame = lit_colour(rims) if len(rims) > 50 else [240, 240, 235]
    door_colours = [view[t["box"][1]:t["box"][3], t["box"][0]:t["box"][2]].reshape(-1, 3) for t in things[0] if t["name"] == "door"]
    door = [int(v) for v in np.median(np.concatenate(door_colours), axis=0)] if door_colours else [90, 60, 40]

    # Rows of windows, and the rows carried on behind whatever hid the wall.
    rows = []
    for w in sorted(windows, key=lambda w: w["at"][1]):
        middle = w["at"][1] + w["at"][3] / 2
        if rows and abs(middle - np.mean([v["at"][1] + v["at"][3] / 2 for v in rows[-1]])) < ROW:
            rows[-1].append(w)
        else:
            rows.append([w])
    storey = None
    if len(rows) >= 2:
        levels = [np.mean([v["at"][1] for v in row]) for row in rows]
        storey = round(float(np.median(np.diff(levels))), 2)
    if visible < ENOUGH:
        assumed.append(f"under {ENOUGH:.0%} of the wall was seen: only material and colour are read, windows are standard")
        windows, rows = [], []
    pitches = []
    for row in rows:
        middles = sorted(w["at"][0] + w["at"][2] / 2 for w in row)
        gaps = np.diff(middles)
        if len(gaps):
            least = gaps.min()
            pitches.append(float(np.median(gaps / np.round(gaps / least))))
    pitch = float(np.median(pitches)) if pitches else None
    added = 0
    if pitch and pitch > 1.0:
        for row in rows:
            width, high, low = (float(np.median([w["at"][i] for w in row])) for i in (2, 3, 1))
            middles = [w["at"][0] + w["at"][2] / 2 for w in row]
            for start, step in ((min(middles), -pitch), (max(middles), pitch)):
                x = start + step
                while pitch / 2 < x < length - pitch / 2:
                    box = [round(x - width / 2, 2), round(low, 2), round(width, 2), round(high, 2)]
                    if hidden_at(box) and all(apart(box, v["at"]) for v in windows):
                        windows.append({"at": box, "photo": None, "assumed": True})
                        added += 1
                    x += step
        if added:
            assumed.append(f"{added} windows behind what hid the wall: the rows seen go on at the same distance ({pitch:.2f} m) and size")
    for w in windows:  # panes are not read yet: by the window's size
        w["panes"] = [2 if w["at"][2] > 0.9 else 1, 2 if w["at"][3] > 1.5 else 1]
    if windows:
        assumed.append("panes per window are set by its size, not read")

    kind_of, sure = material(views[0], kinds[0])
    if kind_of is None:
        kind_of, sure = "plaster", 0.0
        assumed.append("no bare stretch of wall large enough to judge the material: plaster")
    elif sure < SURE_OF_MATERIAL:
        assumed.append(f"material not clear (most like {kind_of}, {sure:.0%}): drawn as plaster, which has no pattern")
        kind_of = "plaster"
    return {
        "length": round(length, 2), "height": round(height, 2),
        "material": kind_of, "material_sure": round(sure, 2),
        "colours": {"wall": wall, "trim": trim, "plinth": plinth_colour, "frame": frame, "door": door},
        "plinth": plinth, "ground": [round(float(v), 2) for v in ground], "storey": storey, "window_distance": round(pitch, 2) if pitch else None,
        "windows": windows, "doors": doors,
        "photos_apart": [[round(float(v), 2) for v in m] for m in moves[1:]],
        "seen": round(visible, 2), "green_in_wall_colour": round(green, 4),
        "confidence": round(min(1.0, 0.2 + 0.8 * visible) * (0.6 + 0.4 * sure), 2),
        "assumed": assumed,
    }


def draw(facade):
    """The facade drawn from its numbers alone: no pixel of a photo is in it."""
    from PIL import ImageDraw
    wide, tall = int(facade["length"] * DRAWN), int(facade["height"] * DRAWN)
    colours = facade["colours"]
    base = np.array(colours["wall"], float)
    rng = np.random.default_rng(1)
    canvas = np.tile(base, (tall, wide, 1))
    rows, cols = np.mgrid[0:tall, 0:wide]
    x, y = cols / DRAWN, (tall - rows) / DRAWN
    kind = facade["material"]
    if kind == "brick":
        course = np.floor(y / 0.075)
        joint = (y % 0.075 < 0.012) | ((x + (course % 2) * 0.125) % 0.25 < 0.012)
        brick = np.floor((x + (course % 2) * 0.125) / 0.25) * 7919 + course * 104729
        canvas += ((np.sin(brick) * 43758.5453) % 1 - 0.5)[..., None] * 24
        canvas[joint] = canvas[joint] * 0.4 + 0.6 * 205
    elif kind == "boards, lying":
        canvas[y % 0.14 < 0.02] *= 0.82
    elif kind == "boards, standing":
        canvas[x % 0.14 < 0.02] *= 0.82
    elif kind == "sheet metal":
        canvas[x % 0.6 < 0.03] *= 0.85
    elif kind == "concrete":
        canvas[(x % 3.0 < 0.03) | (y % 3.0 < 0.03)] *= 0.85
        canvas += rng.normal(0, 3, (tall, wide, 1))
    else:
        canvas += rng.normal(0, 2.5, (tall, wide, 1))
    if facade["plinth"]:
        street = facade["ground"][0] + (facade["ground"][1] - facade["ground"][0]) * x / facade["length"]
        canvas[y < street + facade["plinth"]] = colours["plinth"]
    picture = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    pen = ImageDraw.Draw(picture)

    def box(at, grow=0.0):
        return [(at[0] - grow) * DRAWN, tall - (at[1] + at[3] + grow) * DRAWN, (at[0] + at[2] + grow) * DRAWN, tall - (at[1] - grow) * DRAWN]

    frame = tuple(colours["frame"])
    for w in facade["windows"]:
        at = w["at"]
        if colours["trim"]:
            pen.rectangle(box(at, 0.12), fill=tuple(colours["trim"]))
        pen.rectangle(box(at), fill=frame)
        across, up = w["panes"]
        rim = 0.07
        for i in range(across):
            for j in range(up):
                # an upper pane is a third of the window, as in a window with a transom
                heights = [at[3]] if up == 1 else [at[3] * 0.68, at[3] * 0.32]
                low = at[1] + sum(heights[:j])
                pane = [at[0] + at[2] * i / across + rim, low + rim, at[2] / across - 2 * rim, heights[j] - 2 * rim]
                l, t, r, b = box(pane)
                for row in range(int(t), int(b) + 1):  # glass: dark, a little lighter towards the top
                    shade = 1 - (row - t) / max(b - t, 1)
                    pen.line([(l, row), (r, row)], fill=(int(48 + 28 * shade), int(60 + 32 * shade), int(76 + 36 * shade)))
    for d in facade["doors"]:
        pen.rectangle(box(d["at"], 0.08), fill=tuple(colours["trim"] or colours["frame"]))
        pen.rectangle(box(d["at"]), fill=tuple(colours["door"]))
        l, t, r, b = box(d["at"])
        pen.rectangle([l + (r - l) * 0.15, t + (b - t) * 0.1, r - (r - l) * 0.15, t + (b - t) * 0.45],
                      outline=tuple(int(v * 0.7) for v in colours["door"]))
    return np.asarray(picture)


def side_by_side(view, kind, drawn):
    """The photo, what was read in it, and what was drawn, one above the other."""
    wide = view.shape[1]
    drawn = np.asarray(Image.fromarray(drawn).resize((wide, round(drawn.shape[0] * wide / drawn.shape[1]))))
    gap = np.full((6, wide, 3), 255, np.uint8)
    return np.vstack([view, gap, coloured(kind), gap, drawn])


FIT_PIXELS = 20              # per metre, in the picture a photo is fitted by
FIT_BESIDE = 8.0             # metres past each end of the wall that picture shows: the corners
FIT_OVER = 8.0               # metres above the wall it shows: the eaves and the roof
FIT_ALONG, FIT_ACROSS, FIT_TURN = 12.0, 5.0, 12.0   # how far a photo may be moved (metres) and turned (degrees)
FIT_STEP = 0.5               # metres and degrees between the places tried
FIT_REACH = 70.0             # metres: how far a roof is looked for
FIT_CAP = 6.0                # degrees: one direction counts for no more than this
FIT_FEWEST = 40              # directions with a roof against the sky needed to fit at all
FIT_STAY = (0.03, 0.05)      # degrees of misfit a metre moved and a degree turned must earn


def skyline_seen(kind, camera, eye, azimuth, turn, start, end, top, bottom):
    """
    Where roof meets sky in a straightened photo, as directions from the
    camera: degrees right of the photo's own direction, and degrees above
    the horizon. Only where a house meets the sky: a tree in front says
    nothing about where the house is.
    """
    tall, wide = kind.shape
    solid = kind != SKY
    first = solid.argmax(axis=0)
    open_above = ~solid[0] & solid.any(axis=0)
    below = np.clip(first[None, :] + np.arange(1, 12)[:, None], 0, tall - 1)
    house = (kind[below, np.arange(wide)[None, :]] != HIDDEN).mean(axis=0) > 0.8
    columns = np.nonzero(open_above & house)[0]
    columns = columns[::max(1, len(columns) // 240)]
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
    Returns what was changed, and each photo's misfit before and after in
    degrees.
    """
    ahead = (end - start) / np.hypot(*(end - start))
    out = np.array([ahead[1], -ahead[0]])
    alongs = np.arange(-FIT_ALONG, FIT_ALONG + 0.01, FIT_STEP)
    acrosses = np.arange(-FIT_ACROSS, FIT_ACROSS + 0.01, FIT_STEP)
    turns = np.arange(-FIT_TURN, FIT_TURN + 0.01, FIT_STEP)
    reach = np.arange(1.0, FIT_REACH, 0.5)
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
                miss[n, i, j] = np.minimum(np.abs(np.maximum(model, 0) - rise[None, :]), FIT_CAP).mean(axis=1)
    cost = (miss.mean(axis=0) + FIT_STAY[0] * (np.abs(alongs)[:, None, None] + np.abs(acrosses)[None, :, None])
            + FIT_STAY[1] * np.abs(turns)[None, None, :])
    i, j, k = np.unravel_index(cost.argmin(), cost.shape)
    zero = (len(alongs) // 2, len(acrosses) // 2, len(turns) // 2)
    return (float(alongs[i]), float(acrosses[j]), float(turns[k]),
            alongs[i] * ahead + acrosses[j] * out), miss[:, zero[0], zero[1], zero[2]], miss[:, i, j, k]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", required=True, help="west,south,east,north in WGS84")
    p.add_argument("--sequence", help="use only the photos of this Panoramax sequence (collection id)")
    p.add_argument("--wall", type=int, help="read this wall, by its number in the list; without it, list the walls")
    args = p.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]
    out = OUT / args.area / "facades"
    out.mkdir(parents=True, exist_ok=True)

    kept = out / "cameras.json"
    photos, cameras, camera_z, crs, turn, tifs = fitted_cameras(args.area, bbox, args.sequence)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    footprints, properties = read_footprints(OUT / args.area / "buildings.geojson", crs)
    xs, ys = to_grid.transform([bbox[0], bbox[0], bbox[2], bbox[2]], [bbox[1], bbox[3], bbox[1], bbox[3]])
    walls = walls_seen(footprints, properties, cameras, shapely.box(min(xs), min(ys), max(xs), max(ys)))
    walls.sort(key=lambda w: -len(w["views"]) * w["length"])
    if args.wall is None:
        for n, w in enumerate(walls[:40]):
            print(f"{n:3d}  building {w['building']:6d}  {w['length']:5.1f} m long, {w['height']:4.1f} m high, {len(w['views'])} photos")
        return
    w = walls[args.wall]
    floor = ground_heights(tifs, np.array([w["start"][0], w["end"][0]]), np.array([w["start"][1], w["end"][1]]))
    bottom, top = float(floor.min()), float(floor.max()) + w["height"] + ABOVE
    # The surface model round the wall, to fit each photo by.
    import rasterio
    import rasterio.windows
    reach = FIT_REACH + FAR + FIT_ALONG + 5
    with rasterio.open(OUT / args.area / "surface.tif") as src:
        window = rasterio.windows.from_bounds(
            min(w["start"][0], w["end"][0]) - reach, min(w["start"][1], w["end"][1]) - reach,
            max(w["start"][0], w["end"][0]) + reach, max(w["start"][1], w["end"][1]) + reach, src.transform,
        ).round_offsets().round_lengths().intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        surface, grid = src.read(1, window=window), src.window_transform(window)
    ahead = (w["end"] - w["start"]) / w["length"]
    # First a wider picture of each photo, corners and roof included, to fit the photos by.
    ends = w["start"] - ahead * FIT_BESIDE, w["end"] + ahead * FIT_BESIDE
    cache = SOURCE / args.area / "panoramax" / "sharp"
    cache.mkdir(exist_ok=True)
    images, seen = [], []
    for n in w["views"]:
        images.append(sharp_picture(photos[n], cache))
        wider = straighten(images[-1], cameras[n], camera_z[n], photos[n]["azimuth"], turn, *ends, top + FIT_OVER, bottom, FIT_PIXELS)
        seen.append(skyline_seen(classes(wider, find_things(wider)), cameras[n], camera_z[n], photos[n]["azimuth"], turn,
                                 *ends, top + FIT_OVER, bottom))
    used = [k for k, (off, _) in enumerate(seen) if len(off) >= FIT_FEWEST]
    shift, turned, fitted = np.zeros(2), 0.0, None
    if used:
        members = [w["views"][k] for k in used]
        (along, across, turned, shift), before, after = fit_to_wall(
            [seen[k] for k in used], cameras[members], camera_z[members], [photos[n]["azimuth"] for n in members],
            turn, surface, grid, w["start"], w["end"])
        fitted = {"along": along, "across": across, "turned": turned, "photos_fitted_by": len(used),
                  "roofline_off_before": round(float(before.mean()), 2), "roofline_off_after": round(float(after.mean()), 2)}
        print(f"photos moved {along:+.1f} m along the wall and {across:+.1f} m from it, turned {turned:+.1f}°; "
              f"roofline off by {before.mean():.1f}° before, {after.mean():.1f}° after "
              f"(each: {', '.join(f'{b:.1f} to {a:.1f}' for b, a in zip(before, after))})")
    else:
        print("too little roof against the sky to fit the photos by: used as they were")
    views, kinds, found = [], [], []
    for k, n in enumerate(w["views"]):
        view = straighten(images[k], cameras[n] + shift, camera_z[n], photos[n]["azimuth"] + turned, turn,
                          w["start"], w["end"], top, bottom)
        Image.fromarray(view).save(out / f"wall{args.wall}-view{k}.jpg", quality=90)
        things = find_things(view)
        kind = classes(view, things)
        # Below the street there is no wall: the street slopes along it.
        street = floor[0] + (floor[1] - floor[0]) * (np.arange(view.shape[1]) + 0.5) / view.shape[1]
        up = top - (np.arange(view.shape[0]) + 0.5) / view.shape[0] * (top - bottom)
        kind[up[:, None] < street[None, :]] = HIDDEN
        Image.fromarray(coloured(kind)).save(out / f"wall{args.wall}-view{k}-mask.png")
        views.append(view), kinds.append(kind), found.append(things)
        count = {n: sum(t["name"] == n for t in things) for n in PARTS + HIDES}
        print(f"view {k}: photo {photos[n]['id']}, {view.shape[1]}x{view.shape[0]}, "
              + ", ".join(f"{v} {n}" for n, v in count.items() if v))

    # The model's wall, without the strip kept above it. What is read above the wall is left out.
    height = top - ABOVE - bottom
    facade = read_wall(views, kinds, found, w["length"], height + ABOVE, floor - bottom)
    if facade is None:
        sys.exit("Too little of this wall is seen to read anything.")
    facade.update(
        building=w["building"], start=[round(float(v), 2) for v in w["start"]], end=[round(float(v), 2) for v in w["end"]],
        bottom=round(bottom, 2), height=round(height, 2),
        photos=[photos[n]["id"] for n in w["views"]], fitted=fitted,
        source=sorted({f"{photos[n]['by']} via Panoramax, {photos[n]['licence']}" for n in w["views"]}),
    )
    (out / f"wall{args.wall}.json").write_text(json.dumps(facade, indent=1))
    drawn = draw(facade)
    Image.fromarray(drawn).save(out / f"wall{args.wall}-drawn.png")
    cut = int(ABOVE * PIXELS)
    Image.fromarray(side_by_side(views[0][cut:], kinds[0][cut:], drawn)).save(out / f"wall{args.wall}-compare.jpg", quality=88)
    print(json.dumps({k: v for k, v in facade.items() if k not in ("windows", "doors")}, indent=1))
    print(f"{sum(not v['assumed'] for v in facade['windows'])} windows seen, {sum(v['assumed'] for v in facade['windows'])} assumed, {len(facade['doors'])} doors")


if __name__ == "__main__":
    main()
