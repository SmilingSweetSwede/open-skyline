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

Houses are built in rows and columns, and the reading holds to that:
windows of one row are level and of one size, windows above one another are
in line, doors stand on the street and are equally tall. Read besides:
frame and trim colours, panes, mouldings along the wall, passages.

Not done yet: balconies, round and arched windows, the real eaves, walls no
photo sees. The material judge is weak: brick and boards are only believed
where their courses are seen to repeat.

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


PARTS = ("window", "door", "balcony", "archway")
HIDES = ("tree", "bush", "car", "person", "bicycle", "sign", "pole", "awning")
SURE = 0.25        # how sure the detector must be of a thing
FINDER = "IDEA-Research/grounding-dino-base"
CUTTER = "facebook/sam2.1-hiera-large"
WALL, WINDOW, DOOR, BALCONY, PASSAGE, HIDDEN, SKY = 0, 1, 2, 3, 4, 10, 11
SHOWN = {WALL: (200, 190, 170), WINDOW: (60, 110, 200), DOOR: (150, 80, 30), BALCONY: (230, 200, 40), PASSAGE: (40, 40, 40),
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
    for name, value in (("balcony", BALCONY), ("archway", PASSAGE), ("window", WINDOW), ("door", DOOR)):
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
    "plaster": "a wall of painted plaster or stucco",
    "brick": "a brick wall",
    "boards, lying": "a wall of horizontal wooden boards",
    "boards, standing": "a wall of vertical wooden boards",
    "sheet metal": "a wall of sheet metal",
    "concrete": "a concrete wall",
}
JUDGE = "google/siglip-base-patch16-224"
DRAWN = 32         # pixels per metre in the drawn facade
TRIM = 0.2         # metres round a window that may be trim and is not read as wall
SAME = 0.6         # metres: two windows closer than this, in two photos, are one window
SURE_OF_MATERIAL = 0.6  # below this the wall is drawn plain
COLUMN = 0.8       # metres: windows whose middles differ less sideways stand above one another
CLOSE_UP = 3       # times finer than PIXELS: the picture materials, frames and panes are read in
SURROUND = 0.15    # metres of trim round a window, where it has trim
ROW = 0.7          # metres: windows whose middles differ less in height are one row
ENOUGH = 0.3       # share of a facade that must be seen for its windows to be believed


STRIPED = {"brick": (0, 0.06, 0.09), "boards, lying": (0, 0.09, 0.22), "boards, standing": (1, 0.09, 0.22)}
GREY = 20          # how far apart red, green and blue may be in a grey
STRIPES = 0.25     # how clearly courses or boards must repeat to be believed


def stripes(square, across, shortest, longest):
    """
    How clearly a square of wall repeats itself at some distance between
    shortest and longest metres: brick courses and boards do, plaster does
    not. Lines lying (across 0) or standing (across 1). 0 is not at all,
    1 is perfectly.
    """
    per_metre = PIXELS * CLOSE_UP
    line = square.astype(float).sum(axis=2).mean(axis=1 - across)
    smooth = np.convolve(line, np.ones(int(0.4 * per_metre)) / int(0.4 * per_metre), mode="same")
    line = (line - smooth)[int(0.2 * per_metre):-int(0.2 * per_metre)]
    if line.std() < 1e-6:
        return 0.0
    line = (line - line.mean()) / line.std()
    lags = range(max(2, int(shortest * per_metre)), int(longest * per_metre) + 1)
    return max(float((line[lag:] * line[:-lag]).mean()) for lag in lags)


def material(close, kind, wall):
    """
    What the wall is made of, judged on a few squares of bare wall in the
    close-up picture, and how sure. The judge sees brick in any rough wall,
    so brick and boards are only believed where their courses are seen to
    repeat; otherwise the best of the materials without a pattern is taken.
    """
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
        return None, 0.0, None
    crops = [close[r * CLOSE_UP:(r + side) * CLOSE_UP, c * CLOSE_UP:(c + side) * CLOSE_UP] for _, r, c in squares]
    with torch.no_grad():
        asked = m["judge_in"](text=list(MATERIALS.values()), images=[Image.fromarray(c) for c in crops],
                              padding="max_length", return_tensors="pt").to(m["device"])
        share = torch.softmax(m["judge"](**asked).logits_per_image, dim=1).mean(dim=0).cpu().numpy()
    names = list(MATERIALS)
    first = names[int(share.argmax())]
    overruled = None
    for n in np.argsort(-share):
        name = names[n]
        if name in STRIPED:
            seen = float(np.median([stripes(c, *STRIPED[name]) for c in crops]))
            if seen < STRIPES:
                continue
        if name in ("concrete", "sheet metal") and max(wall) - min(wall) > GREY:
            continue  # bare concrete and metal are grey; a wall with a colour is painted
        if name != first:
            overruled = f"the wall looked most like {first}, but that did not hold up (no courses seen, or not grey): {name}"
        return name, float(max(share[n], 1 - share[int(share.argmax())]) if name != first else share[n]), overruled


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


def colour_groups(pixels, count=4, rounds=12):
    """The few colours a heap of pixels is made of: each one's colour and share, darkest first."""
    pixels = pixels.reshape(-1, 3).astype(float)
    if len(pixels) > 40000:
        pixels = pixels[::len(pixels) // 40000]
    light = pixels.sum(axis=1)
    centres = np.array([pixels[np.abs(light - q).argmin()] for q in np.percentile(light, np.linspace(8, 92, count))])
    for _ in range(rounds):
        nearest = ((pixels[:, None, :] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)
        centres = np.array([pixels[nearest == k].mean(axis=0) if (nearest == k).any() else centres[k] for k in range(count)])
    share = np.bincount(nearest, minlength=count) / len(pixels)
    order = np.argsort(centres.sum(axis=1))
    return centres[order], share[order]


def window_colours(pixels, wall):
    """
    A window's frame colour and, where it has one, the colour of the trim
    round it. A window box holds glass (the darkest), frame, often trim,
    and a little wall. A painted frame is the strongest colour that is not
    the wall's; otherwise the frame is the lightest. Trim is light and
    greyish, and neither the frame's colour nor the wall's.
    """
    centres, share = colour_groups(pixels, 5)
    wall = np.array(wall, float)
    # Glass is the darkest, and whatever is bluer than it is red: the sky mirrored in it.
    rest = [(c, f) for c, f in zip(centres[1:], share[1:]) if f >= 0.06 and c[2] < c[0] + 15]
    if not rest:
        return [240, 240, 235], None
    strong = lambda c: c.max() - c.min()
    unlike = lambda a, b: np.abs(a - b).sum()
    # A painted frame: enough pixels with a strong colour that is neither
    # the wall's nor the sky's in the glass. Thin frames blur into what is
    # beside them, so the frame's own colour is that of the strongest.
    pixels = pixels.reshape(-1, 3).astype(float)
    colourful = pixels.max(axis=1) - pixels.min(axis=1)
    painted = pixels[(colourful >= 45) & (pixels[:, 2] < pixels[:, 0] + 15) & (np.abs(pixels - wall).sum(axis=1) >= 45)]
    if len(painted) >= 0.04 * len(pixels):
        strength = painted.max(axis=1) - painted.min(axis=1)
        frame = np.median(painted[strength >= np.percentile(strength, 60)], axis=0)
    else:
        frame = max((c for c, _ in rest), key=lambda c: c.sum())
    pale = [c for c, _ in rest if c.sum() > 560 and strong(c) < 40 and unlike(c, frame) > 80 and unlike(c, wall) > 35]
    trim = max(pale, key=lambda c: c.sum()) if pale else None
    return [int(v) for v in frame], [int(v) for v in trim] if trim is not None else None


def panes_of(crops, frame):
    """
    How a window is divided: panes side by side, panes above one another,
    and how far down from the top the crossbar sits. Read where lines of
    the frame's colour cross the middle of the window.
    """
    across, up, bars = [], [], []
    for crop in crops:
        like = np.abs(crop.astype(int) - frame).sum(axis=2) < 90
        high, wide = like.shape
        if high < 20 or wide < 12:
            continue

        def lines(profile, low, top):
            hit = profile[low:top] > 0.45
            starts = np.nonzero(hit & ~np.r_[False, hit[:-1]])[0]
            return len(starts), (low + starts[0] + 0.5 if len(starts) else None)

        posts, _ = lines(like[int(high * 0.45):int(high * 0.85)].mean(axis=0), int(wide * 0.25), int(wide * 0.75))
        cross, where = lines(like[:, int(wide * 0.2):int(wide * 0.8)].mean(axis=1), int(high * 0.18), int(high * 0.7))
        across.append(min(posts, 2 if wide > 1.6 * PIXELS * CLOSE_UP else 1) + 1), up.append(min(cross, 1) + 1)
        if where:
            bars.append(where / high)
    if not across:
        return None
    return [int(np.median(across)), int(np.median(up)), round(float(np.median(bars)), 2) if bars else 0.3]


def bands_of(view, bare, wall, tall):
    """
    Mouldings that run along the wall: cornices, string courses. A level at
    which the bare wall has another colour than the wall has otherwise.
    Returns each one's height above the wall's foot, its thickness, colour.
    """
    other = np.zeros(tall, bool)
    colour = np.zeros((tall, 3))
    for row in range(tall):
        pixels = view[row][bare[row]]
        if len(pixels) > 0.12 * view.shape[1]:
            colour[row] = np.median(pixels, axis=0)
            other[row] = np.abs(colour[row] - wall).sum() > 45
    bands, row = [], 0
    while row < tall:
        if other[row]:
            end = row
            while end + 1 < tall and other[end + 1:end + 4].any():
                end += 1
            thick = (end - row + 1) / PIXELS
            if 0.12 <= thick <= 0.9:
                bands.append({"at": round((tall - end - 1) / PIXELS, 2), "thick": round(thick, 2),
                              "colour": [int(v) for v in np.median(colour[row:end + 1][other[row:end + 1]], axis=0)]})
            row = end + 1
        row += 1
    return bands


def apart(a, b, room=0.3):
    """Whether two boxes (left, bottom, width, height) keep clear of each other."""
    return (a[0] > b[0] + b[2] + room or b[0] > a[0] + a[2] + room
            or a[1] > b[1] + b[3] + room or b[1] > a[1] + a[3] + room)


def read_wall(views, kinds, things, length, height, ground, close):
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

    # What the windows are made of, and how they are divided, from the best photo.
    crops = [close[t["box"][1] * CLOSE_UP:t["box"][3] * CLOSE_UP, t["box"][0] * CLOSE_UP:t["box"][2] * CLOSE_UP]
             for t in things[0] if t["name"] == "window"]
    frame, surround = window_colours(np.concatenate([c.reshape(-1, 3) for c in crops]), wall) if crops else ([240, 240, 235], None)
    trim = surround or trim
    panes = panes_of(crops, frame)
    if panes is None:
        panes = [2, 2, 0.3]
        assumed.append("panes per window could not be read: two by two")
    door_colours = [view[t["box"][1]:t["box"][3], t["box"][0]:t["box"][2]].reshape(-1, 3) for t in things[0] if t["name"] == "door"]
    door = [int(v) for v in np.median(np.concatenate(door_colours), axis=0)] if door_colours else [90, 60, 40]

    # Mouldings along the wall. Above the ground floor's clutter only.
    near = np.zeros(kind.shape, bool)
    pad = int(TRIM * PIXELS)
    for t in things[0]:
        if t["name"] in ("window", "door", "archway"):
            l, u, r, d = t["box"]
            near[max(u - pad, 0):d + pad, max(l - pad, 0):r + pad] = True
    bands = [b for b in bands_of(view, (kind == WALL) & ~near, np.array(wall, float), tall)
             if max(ground) + 2.2 < b["at"] < height - ABOVE]
    if bands:
        assumed.append("mouldings run the whole length of the wall")

    def street(x):
        return float(ground[0] + (ground[1] - ground[0]) * x / length)

    # Houses are built in rows and columns. Windows of one row sit at one
    # height and are of one size; windows above one another are in line.
    middle_y = lambda w: w["at"][1] + w["at"][3] / 2
    middle_x = lambda w: w["at"][0] + w["at"][2] / 2
    rows = []
    for w in sorted(windows, key=middle_y):
        if rows and abs(middle_y(w) - np.mean([middle_y(v) for v in rows[-1]])) < ROW:
            rows[-1].append(w)
        else:
            rows.append([w])
    if visible < ENOUGH:
        assumed.append(f"under {ENOUGH:.0%} of the wall was seen: only material and colour are read, no windows")
        rows = []
    most = max((len(row) for row in rows), default=0)
    real = [row for row in rows if len(row) >= max(2, min(3, most))]
    alone = []
    for row in rows:
        if not any(row is r for r in real):
            for w in row:  # a window on its own belongs to the nearest row, or was not a window
                nearest = min(real, key=lambda r: abs(middle_y(w) - np.mean([middle_y(v) for v in r])), default=None)
                if nearest is not None and abs(middle_y(w) - np.mean([middle_y(v) for v in nearest])) < 1.6:
                    nearest.append(w)
                elif w["photo"] == 0:
                    alone.append(w)  # seen in the best photo, in no row: a shop window, a window over a door
    columns = []
    widths = [w["at"][2] for row in real for w in row]
    beside = max(COLUMN, 1.3 * float(np.median(widths))) if widths else COLUMN   # two windows cannot stand closer
    for x in sorted(middle_x(w) for row in real for w in row):
        if columns and x - np.mean(columns[-1]) < beside:
            columns[-1].append(x)
        else:
            columns.append([x])
    columns = [float(np.mean(c)) for c in columns]
    gaps = np.diff(columns)
    pitch = float(np.median(gaps / np.maximum(np.round(gaps / gaps.min()), 1))) if len(gaps) else None
    if pitch and pitch > 1.0:
        # The columns go on at the same distance to both ends, and fill any gap between them.
        every = list(columns)
        for a, b in zip(columns[:-1], columns[1:]):
            parts = int(round((b - a) / pitch))
            every += [a + (b - a) * k / parts for k in range(1, parts)]
        x = min(columns) - pitch
        while x > pitch / 2:
            every.append(x)
            x -= pitch
        x = max(columns) + pitch
        while x < length - pitch / 2:
            every.append(x)
            x += pitch
        columns = sorted(every)
    windows, added, storeys = [], 0, []
    for row in real:
        low, high, width = (float(np.median([w["at"][i] for w in row])) for i in (1, 3, 2))
        storeys.append(low)
        taken = {}
        for w in sorted(row, key=lambda w: (w["photo"], -w["at"][2])):
            c = int(np.abs(np.array(columns) - middle_x(w)).argmin())
            if c not in taken:
                own = w["at"][2] if abs(w["at"][2] - width) > 0.35 * width else width
                taken[c] = {"at": [round(columns[c] - own / 2, 2), round(low, 2), round(own, 2), round(high, 2)],
                            "photo": w["photo"], "assumed": False}
        for c, x in enumerate(columns):
            box = [round(x - width / 2, 2), round(low, 2), round(width, 2), round(high, 2)]
            if c not in taken and hidden_at(box):
                taken[c] = {"at": box, "photo": None, "assumed": True}
                added += 1
        windows += [taken[c] for c in sorted(taken)]
    windows += alone
    if added:
        assumed.append(f"{added} windows behind what hid the wall: rows and columns go on at the same distance ({pitch:.2f} m) and size")
    if windows:
        assumed.append("windows of a row are level and of one size, windows above one another are in line")
    storey = round(float(np.median(np.diff(sorted(storeys)))), 2) if len(storeys) >= 2 else None

    # Doors stand on the street and are equally tall.
    if doors:
        tall_door = float(np.median([d["at"][1] + d["at"][3] - street(d["at"][0] + d["at"][2] / 2) for d in doors]))
        for d in doors:
            foot = street(d["at"][0] + d["at"][2] / 2)
            d["at"] = [d["at"][0], round(foot, 2), d["at"][2], round(tall_door, 2)]
    passages = [{"at": [box[0], round(street(box[0] + box[2] / 2), 2), box[2],
                        round(box[1] + box[3] - street(box[0] + box[2] / 2), 2)], "photo": k}
                for box, k in boxes_of("archway", 12.0, 8.0, lowest=1.0)]
    doors = [d for d in doors if all(apart(d["at"], q["at"], 0.0) for q in passages)]

    kind_of, sure, overruled = material(close, kinds[0], wall)
    if overruled:
        assumed.append(overruled)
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
        "panes": panes, "windows": windows, "doors": doors, "passages": passages, "bands": bands,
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
    canvas *= (0.95 + 0.05 * y / facade["height"])[..., None]   # a little darker towards the street
    for band in facade["bands"]:
        level = (y >= band["at"]) & (y < band["at"] + band["thick"])
        canvas[level] = band["colour"]
        canvas[(y >= band["at"] - 0.08) & (y < band["at"])] *= 0.85   # its shadow on the wall below
    if facade["plinth"]:
        street = facade["ground"][0] + (facade["ground"][1] - facade["ground"][0]) * x / facade["length"]
        canvas[y < street + facade["plinth"]] = colours["plinth"]
    picture = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    pen = ImageDraw.Draw(picture)

    def box(at, grow=0.0):
        return [(at[0] - grow) * DRAWN, tall - (at[1] + at[3] + grow) * DRAWN, (at[0] + at[2] + grow) * DRAWN, tall - (at[1] - grow) * DRAWN]

    def darker(colour, by):
        return tuple(int(v * by) for v in colour)

    for q in facade["passages"]:
        l, t, r, b = box(q["at"])
        for row in range(int(t), int(b) + 1):  # dark inside, some light on the ground
            shade = ((row - t) / max(b - t, 1)) ** 3
            pen.line([(l, row), (r, row)], fill=(int(30 + 60 * shade), int(30 + 58 * shade), int(34 + 54 * shade)))
    frame, trim = tuple(colours["frame"]), colours["trim"] and tuple(colours["trim"])
    across, up, bar = facade["panes"]
    for w in facade["windows"]:
        at = w["at"]
        if trim:
            # trim round the window, a head over it and a sill under it, each casting a little shadow
            pen.rectangle(box(at), fill=trim)
            head = [at[0] - 0.1, at[1] + at[3], at[2] + 0.2, 0.14]
            sill = [at[0] - 0.1, at[1] - 0.08, at[2] + 0.2, 0.08]
            for part in (head, sill):
                l, t, r, b = box(part)
                pen.rectangle([l, t, r, b], fill=trim)
                pen.line([(l, b + 1), (r, b + 1)], fill=darker(colours["wall"], 0.8), width=2)
            at = [at[0] + SURROUND, at[1] + SURROUND * 0.6, at[2] - 2 * SURROUND, at[3] - SURROUND * 1.8]
        else:
            l, t, r, b = box([at[0] - 0.05, at[1] - 0.06, at[2] + 0.1, 0.06])
            pen.rectangle([l, t, r, b], fill=darker(colours["wall"], 0.85))
        pen.rectangle(box(at), fill=frame)
        rim = 0.06
        heights = [at[3]] if up == 1 else [at[3] * (1 - bar), at[3] * bar]
        for i in range(across):
            for j in range(up):
                low = at[1] + sum(heights[:j])
                pane = [at[0] + at[2] * i / across + rim, low + rim, at[2] / across - 2 * rim, heights[j] - 2 * rim]
                l, t, r, b = box(pane)
                for row in range(int(t), int(b) + 1):  # glass: dark, a little lighter towards the top
                    shade = 1 - (row - t) / max(b - t, 1)
                    pen.line([(l, row), (r, row)], fill=(int(44 + 30 * shade), int(56 + 36 * shade), int(72 + 42 * shade)))
                pen.line([(l, t), (r, t)], fill=(24, 28, 36), width=2)   # the frame's shadow on the glass
                pen.line([(l, t), (l, b)], fill=(30, 36, 46), width=1)
    for d in facade["doors"]:
        pen.rectangle(box(d["at"], 0.08), fill=trim or frame)
        pen.rectangle(box(d["at"]), fill=tuple(colours["door"]))
        l, t, r, b = box(d["at"])
        line = darker(colours["door"], 0.7)
        pen.rectangle([l + (r - l) * 0.15, t + (b - t) * 0.08, r - (r - l) * 0.15, t + (b - t) * 0.42], outline=line)
        pen.rectangle([l + (r - l) * 0.15, t + (b - t) * 0.5, r - (r - l) * 0.15, t + (b - t) * 0.92], outline=line)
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


def read_one(number, w, area, photos, cameras, camera_z, turn, tifs, out):
    """One wall, from its photos to its numbers and its drawing. None if too little of it is seen."""
    floor = ground_heights(tifs, np.array([w["start"][0], w["end"][0]]), np.array([w["start"][1], w["end"][1]]))
    bottom, top = float(floor.min()), float(floor.max()) + w["height"] + ABOVE
    # The surface model round the wall, to fit each photo by.
    import rasterio
    import rasterio.windows
    reach = FIT_REACH + FAR + FIT_ALONG + 5
    with rasterio.open(OUT / area / "surface.tif") as src:
        window = rasterio.windows.from_bounds(
            min(w["start"][0], w["end"][0]) - reach, min(w["start"][1], w["end"][1]) - reach,
            max(w["start"][0], w["end"][0]) + reach, max(w["start"][1], w["end"][1]) + reach, src.transform,
        ).round_offsets().round_lengths().intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        surface, grid = src.read(1, window=window), src.window_transform(window)
    ahead = (w["end"] - w["start"]) / w["length"]
    # First a wider picture of each photo, corners and roof included, to fit the photos by.
    ends = w["start"] - ahead * FIT_BESIDE, w["end"] + ahead * FIT_BESIDE
    cache = SOURCE / area / "panoramax" / "sharp"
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
        Image.fromarray(view).save(out / f"wall{number}-view{k}.jpg", quality=90)
        things = find_things(view)
        kind = classes(view, things)
        # Below the street there is no wall: the street slopes along it.
        street = floor[0] + (floor[1] - floor[0]) * (np.arange(view.shape[1]) + 0.5) / view.shape[1]
        up = top - (np.arange(view.shape[0]) + 0.5) / view.shape[0] * (top - bottom)
        kind[up[:, None] < street[None, :]] = HIDDEN
        Image.fromarray(coloured(kind)).save(out / f"wall{number}-view{k}-mask.png")
        views.append(view), kinds.append(kind), found.append(things)
        if k == 0:
            close = straighten(images[k], cameras[n] + shift, camera_z[n], photos[n]["azimuth"] + turned, turn,
                               w["start"], w["end"], top, bottom, PIXELS * CLOSE_UP)
        count = {n: sum(t["name"] == n for t in things) for n in PARTS + HIDES}
        print(f"view {k}: photo {photos[n]['id']}, {view.shape[1]}x{view.shape[0]}, "
              + ", ".join(f"{v} {n}" for n, v in count.items() if v))

    # The model's wall, without the strip kept above it. What is read above the wall is left out.
    height = top - ABOVE - bottom
    facade = read_wall(views, kinds, found, w["length"], height + ABOVE, floor - bottom, close)
    if facade is None:
        return None
    facade.update(
        building=w["building"], start=[round(float(v), 2) for v in w["start"]], end=[round(float(v), 2) for v in w["end"]],
        bottom=round(bottom, 2), height=round(height, 2),
        photos=[photos[n]["id"] for n in w["views"]], fitted=fitted,
        source=sorted({f"{photos[n]['by']} via Panoramax, {photos[n]['licence']}" for n in w["views"]}),
    )
    (out / f"wall{number}.json").write_text(json.dumps(facade, indent=1))
    drawn = draw(facade)
    Image.fromarray(drawn).save(out / f"wall{number}-drawn.png")
    cut = int(ABOVE * PIXELS)
    Image.fromarray(side_by_side(views[0][cut:], kinds[0][cut:], drawn)).save(out / f"wall{number}-compare.jpg", quality=88)
    return facade


STORED = 16        # pixels per metre a drawn facade is stored at for the 3D model
WIDEST = 2000      # pixels: no stored facade is wider


def stored(facade):
    """A facade's drawing as scripts/mesh.py wants it: colour by colour, rows, columns."""
    drawn = Image.fromarray(draw(facade))
    per_metre = min(STORED, WIDEST / facade["length"])
    size = max(4, int(facade["length"] * per_metre)), max(4, int(facade["height"] * per_metre))
    return np.asarray(drawn.resize(size, Image.LANCZOS)).transpose(2, 0, 1)


def inherited(source, number, length, bottom, height, ground):
    """
    A wall no photo sees, from a wall of the same house that one does: the
    same material and colours, window rows at the same heights and the same
    distance apart, mouldings at the same heights. No doors: nothing is
    known of them.
    """
    lift = source["bottom"] - bottom
    rows = {}
    for w in source["windows"]:
        rows.setdefault((w["at"][1], w["at"][3]), []).append(w["at"][2])
    pitch = source["window_distance"]
    windows = []
    for (low, high), widths in rows.items():
        if len(widths) < 2 or not pitch or low + lift < max(ground) + 0.3 or low + lift + high > height - 0.2:
            continue
        width = float(np.median(widths))
        count = int((length - 0.6) // pitch)
        for k in range(count):
            x = length / 2 + (k - (count - 1) / 2) * pitch
            windows.append({"at": [round(x - width / 2, 2), round(low + lift, 2), round(width, 2), high], "photo": None, "assumed": True})
    return {
        "length": round(length, 2), "height": round(height, 2), "bottom": round(bottom, 2),
        "material": source["material"], "colours": source["colours"], "plinth": source["plinth"],
        "ground": [round(float(v), 2) for v in ground], "panes": source["panes"], "windows": windows, "doors": [], "passages": [],
        "bands": [dict(b, at=round(b["at"] + lift, 2)) for b in source["bands"] if 0 < b["at"] + lift < height],
        "seen": 0.0, "confidence": round(source["confidence"] * 0.5, 2), "photos": [], "source": source["source"],
        "assumed": [f"no photo sees this wall: material, colours, window rows and mouldings are those of wall {number} of the same house"],
    }


def read_all(walls, footprints, area, out_of):
    """Every wall a photo sees, then the other walls of the same houses, into one file for scripts/mesh.py."""
    tifs = out_of[4]
    read = {}
    for number, w in enumerate(walls):
        print(f"wall {number} of {len(walls)}: building {w['building']}, {w['length']:.0f} m")
        facade = read_one(number, w, *out_of)
        if facade is None:
            print("  too little of it is seen")
        else:
            read[number] = facade
    write_all(read, footprints, tifs, area, out_of[6], len(walls))


def write_all(read, footprints, tifs, area, out, seen):
    """The walls read, and the other walls of the same houses drawn from them, as one file for scripts/mesh.py."""
    if not read:
        sys.exit("No wall could be read.")
    table, pictures, others = [], [], []
    for number, facade in read.items():
        table.append((facade["building"], *facade["start"], *facade["end"], facade["bottom"] + facade["height"], facade["bottom"]))
        pictures.append(stored(facade))
    # The other walls of those houses, each from the best-read wall of its house.
    tree = shapely.STRtree(footprints)
    best = {}
    for number, facade in read.items():
        if facade["building"] not in best or facade["confidence"] > read[best[facade["building"]]]["confidence"]:
            best[facade["building"]] = number
    done = [(np.array(f["start"]), np.array(f["end"])) for f in read.values()]
    for building, number in best.items():
        source = read[number]
        tall = source["height"] - max(source["ground"])   # the house's height above the street
        for polygon in polygons(footprints[building]):
            ring = shapely.get_coordinates(orient(polygon.simplify(0.3), 1.0).exterior)
            for a, b in zip(ring[:-1], ring[1:]):
                length = float(np.hypot(*(b - a)))
                if length < 3 or any(np.abs(a - s).max() < 0.05 and np.abs(b - e).max() < 0.05 for s, e in done):
                    continue
                outward = np.array([b[1] - a[1], a[0] - b[0]]) / length
                if tree.query(shapely.Point((a + b) / 2 + outward * 0.7), predicate="intersects").size:
                    continue  # a wall shared with the house next door
                floor = ground_heights(tifs, np.array([a[0], b[0]]), np.array([a[1], b[1]]))
                if not np.isfinite(floor).all():
                    continue
                bottom = float(floor.min())
                facade = inherited(source, number, length, bottom, float(floor.max()) + tall - bottom, floor - bottom)
                facade.update(building=int(building), start=[round(float(v), 2) for v in a], end=[round(float(v), 2) for v in b])
                others.append(facade)
                table.append((building, *a, *b, bottom + facade["height"], bottom))
                pictures.append(stored(facade))
    (out / "inherited.json").write_text(json.dumps(others, indent=1))
    sources = sorted({v for f in read.values() for v in f["source"]})
    notice = "Facades: drawn from what was read in photos by " + "; ".join(sources).replace("-", " ")
    rows = np.array([(*t, q.shape[1], q.shape[2]) for t, q in zip(table, pictures)], float)
    target = out.parent / "facades-drawn.npz"
    np.savez_compressed(target, walls=rows, pixels=np.concatenate([q.ravel() for q in pictures]), notice=notice)
    kinds = {}
    for f in read.values():
        kinds[f["material"]] = kinds.get(f["material"], 0) + 1
    low = [n for n, f in read.items() if f["confidence"] < 0.4]
    print(f"{len(read)} walls read of {seen} seen, {len(others)} more walls of the same houses drawn from them")
    print(f"materials: {kinds}; windows: {sum(len(f['windows']) for f in read.values())}, "
          f"of them assumed {sum(v['assumed'] for f in read.values() for v in f['windows'])}")
    print(f"confidence: median {np.median([f['confidence'] for f in read.values()]):.2f}; under 0.4: walls {low}")
    print(f"{target.stat().st_size / 1e6:.1f} MB, to out/{area}/facades-drawn.npz. Run scripts/mesh.py again to put them on the model.")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala")
    p.add_argument("--bbox", required=True, help="west,south,east,north in WGS84")
    p.add_argument("--sequence", help="use only the photos of this Panoramax sequence (collection id)")
    p.add_argument("--wall", type=int, help="read this wall, by its number in the list; without it, list the walls")
    p.add_argument("--all", action="store_true", help="read every wall, and write them for scripts/mesh.py")
    p.add_argument("--saved", action="store_true",
                   help="read nothing: draw the walls already read (out/<area>/facades/wall*.json) and write them for scripts/mesh.py")
    args = p.parse_args()
    bbox = [float(v) for v in args.bbox.split(",")]
    out = OUT / args.area / "facades"
    out.mkdir(parents=True, exist_ok=True)

    if args.saved:
        import laspy
        with laspy.open(sorted((SOURCE / args.area / "laser").glob("*.laz"))[0]) as reader:
            crs = reader.header.parse_crs().to_2d()
        footprints, _ = read_footprints(OUT / args.area / "buildings.geojson", crs)
        read = {int(f.stem[4:]): json.loads(f.read_text()) for f in sorted(out.glob("wall*.json"))}
        return write_all(read, footprints, sorted((SOURCE / args.area / "ground").glob("*.tif")), args.area, out, len(read))
    photos, cameras, camera_z, crs, turn, tifs = fitted_cameras(args.area, bbox, args.sequence)
    to_grid = Transformer.from_crs(4326, crs, always_xy=True)
    footprints, properties = read_footprints(OUT / args.area / "buildings.geojson", crs)
    xs, ys = to_grid.transform([bbox[0], bbox[0], bbox[2], bbox[2]], [bbox[1], bbox[3], bbox[1], bbox[3]])
    walls = walls_seen(footprints, properties, cameras, shapely.box(min(xs), min(ys), max(xs), max(ys)))
    walls.sort(key=lambda w: -len(w["views"]) * w["length"])
    if args.wall is None and not args.all:
        for n, w in enumerate(walls):
            print(f"{n:3d}  building {w['building']:6d}  {w['length']:5.1f} m long, {w['height']:4.1f} m high, {len(w['views'])} photos")
        return
    out_of = (args.area, photos, cameras, camera_z, turn, tifs, out)
    if args.all:
        return read_all(walls, footprints, args.area, out_of)
    facade = read_one(args.wall, walls[args.wall], *out_of)
    if facade is None:
        sys.exit("Too little of this wall is seen to read anything.")
    print(json.dumps({k: v for k, v in facade.items() if k not in ("windows", "doors")}, indent=1))
    print(f"{sum(not v['assumed'] for v in facade['windows'])} windows seen, {sum(v['assumed'] for v in facade['windows'])} assumed, {len(facade['doors'])} doors")


if __name__ == "__main__":
    main()
