#!/usr/bin/env python3
"""
Spires: the steep, narrowing tops of towers, found in the laser scan.

A spire is too thin for any roof plane. The scan has only a handful of points
on it, one or two per square metre seen from above, but they show its shape
all the same: the higher they lie, the closer they are to its axis. So a
spire is found by that alone, wherever it stands, on a tower or on a roof:

  1. Start at the highest point not yet explained.
  2. Lower a level from there a metre at a time, and keep the points above it
     that hang together seen from above, within REACH of each other.
  3. A spire's points, the lower the level, lie further out, and evenly so:
     their distance from the axis grows in step with the depth. Where that
     stops (the level reaches the tower top, or the roof the spire stands
     on, and the points spread out at once) is the spire's foot.
  4. Fit a pyramid to the points above the foot: the distance from its axis
     falls in a straight line from the foot to the tip. The scan seldom hits
     a needle's very tip, so the tip is where the sides meet, followed up:
     no lower than the highest point, and not far above it. The axis is
     where the points lie evenly round it, or under the highest points
     where that fits clearly better: the scan often sees one side only.
     Eight sides, or four or round where they fit clearly better; turned
     as the footprint is.
  5. Keep it if it is a spire: at least TALLEST m tall, at least STEEP times
     as tall as it is wide at the foot, at most STANDS times as tall as what
     it stands on is high, its axis inside the footprint, and not a tree:
     its points mostly a pulse's only return, and nothing as high just
     outside the footprint, where a tree's crown would spread.

The points of a spire are then taken away, and the roof under it is fitted
to what is left. Several spires on one building are found one by one.

Each spire is stored with the roof it stands on, in roofs.json:

  at      x, y of its axis
  base    height of its foot, metres above sea level
  top     height of its tip
  half    distance from the axis to its sides at the foot, in metres
  sides   4, 8 or 0 (round)
  turn    degrees anticlockwise from east of its first side's normal

License of the data: CC BY 4.0, ©Lantmäteriet (Laserdata Nedladdning, skog).
"""
import numpy as np
import shapely
from shapely.geometry.polygon import orient

REACH = 2.5         # metres: spire points seen from above lie this close to each other
STEP = 1.0          # metres: how far the level is lowered each time
DEEPEST = 120.0     # metres: the tallest spire looked for
REACH_UP = 0.25     # the tip may lie this share of the spire's measured height above its highest point
TIP = 0.2           # the points in this top share of a spire's height lie close to its axis:
TIP_FEWEST = 3      # with this many of them, the axis may be put under them
TIP_OUT = 0.5       # metres outside the pyramid that such a point may lie,
TIP_SHARE = 0.8     # and this share of them must lie within that: else they are no tip (a platform, a tree's crown)
TALLEST = 5.0       # metres: a spire is at least this tall
STEEP = 2.5         # a spire is at least this many times as tall as half its width at the foot: a needle, not a block
LEDGE = 12          # points: as many new ones within one step of the level are a ledge,
LEDGE_TIMES = 4     # if that is also this many times as many as a step typically adds on the way down,
LEDGE_SHARE = 0.3   # and this share of the spire's points so far: a spire itself widens steadily
GROWTH = 1.5        # points this many times further out than the narrowing so far foretells are no longer the spire,
SPREAD = 1.5        # metres: and further out than that by this much
FEWEST = 6          # points a spire needs
SINGLE = 0.6        # share of a spire's points that must be a pulse's only return: a tree gives several
LOOSE = 0.3         # a spire's points lie off its pyramid by at most this share of its half-width,
LOOSE_ANY = 0.5     # plus this many metres, typically: a few points on what it stands on are allowed
STANDS = 2.0        # a spire is at most this many times as tall as what it stands on is high
BESIDE = 3.0        # metres outside a spire's foot where a tree's crown would show,
OVERHANG = 0.25     # with as many points above the foot as this share of the spire's: then it is a tree
ATTEMPTS = 12       # highest points looked at as a spire's tip, on one part of a building
MOST = 6            # spires looked for on one part of a building


def distance(xy, at, turn, sides):
    """How far spots are from the axis, measured as the pyramid's sides are: the foot's outline is d = half."""
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    u = (xy[:, 0] - at[0]) * c + (xy[:, 1] - at[1]) * s
    v = -(xy[:, 0] - at[0]) * s + (xy[:, 1] - at[1]) * c
    if sides == 4:
        return np.maximum(np.abs(u), np.abs(v))
    if sides == 8:
        return np.maximum(np.maximum(np.abs(u), np.abs(v)), (np.abs(u) + np.abs(v)) / np.sqrt(2))
    return np.hypot(u, v)


EDGE = 0.03         # metres either side of a spire's foot where a mesh gets a spot


def height(spire, xy):
    """The spire's height at each spot, -inf outside its foot."""
    d = distance(xy, spire["at"], spire["turn"], spire["sides"])
    z = spire["top"] - (spire["top"] - spire["base"]) * d / spire["half"]
    return np.where(d <= spire["half"], z, -np.inf)


def creases(spire, spacing=0.25):
    """Spots on a spire's corner lines, its foot and its tip, so that a mesh keeps them sharp."""
    sides = spire["sides"] or 16
    turn = np.radians(spire["turn"])
    # Corners of the foot: on a regular polygon with its sides `half` from the axis.
    corner = spire["half"] / np.cos(np.pi / sides)
    angles = turn + np.pi / sides + 2 * np.pi * np.arange(sides) / sides
    corners = np.column_stack([np.cos(angles), np.sin(angles)]) * corner + spire["at"]
    found = [np.array([spire["at"]])]
    for n in range(sides):
        a, b = corners[n], corners[(n + 1) % sides]
        steps = max(int(np.hypot(*(b - a)) / spacing), 1)
        foot = a + (b - a) * np.linspace(0, 1, steps, endpoint=False)[:, None]
        # Just inside the foot and just outside it: where the spire's foot stands
        # above the roof, the drop between them is a wall, not a ragged slope.
        for out in (-EDGE, EDGE):
            found.append(spire["at"] + (foot - spire["at"]) * (1 + out / spire["half"]))
        steps = max(int(corner / spacing), 1)
        found.append(np.array(spire["at"]) + (a - spire["at"]) * np.linspace(0, 1, steps, endpoint=False)[1:, None])
    return np.vstack(found)


def turn_of(polygon):
    """The direction of the footprint's sides, in degrees, from its smallest enclosing rectangle."""
    box = shapely.get_coordinates(orient(polygon.minimum_rotated_rectangle, 1.0))
    side = box[1] - box[0]
    return float(np.degrees(np.arctan2(side[1], side[0])) % 90)


def neighbours(xy, reach):
    """For each point, the points within reach of it seen from above, by a grid of cells."""
    cells = np.floor(xy / reach).astype(np.int64)
    table = {}
    for n, key in enumerate(map(tuple, cells)):
        table.setdefault(key, []).append(n)
    near = []
    for n, (cx, cy) in enumerate(cells):
        found = np.array([m for dx in (-1, 0, 1) for dy in (-1, 0, 1) for m in table.get((cx + dx, cy + dy), ())])
        near.append(found[np.hypot(*(xy[found] - xy[n]).T) <= reach])
    return near


def connected(near, allowed, start):
    """The allowed points that hang together with `start` through their neighbours."""
    seen = np.zeros(len(near), bool)
    seen[start] = True
    front = [start]
    while front:
        fresh = np.concatenate([near[n] for n in front])
        fresh = np.unique(fresh[allowed[fresh] & ~seen[fresh]])
        seen[fresh] = True
        front = list(fresh)
    return np.flatnonzero(seen)


def fit_pyramid(p, base, turn):
    """
    The pyramid that best fits points above its foot, with the error of the
    fit, or None. A sparse scan seldom hits the very tip of a needle, so the
    tip is where the sides, followed upwards, meet: but no lower than the
    highest point, and no more than REACH_UP of the height above it.

    The axis is where the points lie evenly round it. But the scan often
    sees a spire from one side only, and then that is not its axis. Its
    highest points lie close to the axis from whichever side they are seen:
    the axis is put under them instead where the pyramid then fits clearly
    better, and they lie within it.

    Eight sides are tried first, and four or a round cone are chosen only
    if they fit clearly better: where the points cannot tell, a needle on a
    tower is most often eight-sided.
    """
    highest = float(p[:, 2].max())
    if highest - base < 1.0:
        return None
    tip = p[p[:, 2] >= highest - TIP * (highest - base), :2]
    best = None
    for sides in (8, 4, 0):
        # The axis placed in two ways: in the middle of the points, moved to where they
        # lie evenly round it, and under the highest points. The second is kept only
        # where it fits clearly better.
        for start, moves in ((np.median(p[:, :2], axis=0), 0 if sides == 0 else 3), (np.median(tip, axis=0), 0)):
            if not moves and len(tip) < TIP_FEWEST and best is not None:
                continue
            at = start
            for move in range(max(moves, 1)):
                d = distance(p[:, :2], at, turn, sides)
                use = np.ones(len(p), bool)
                for _ in range(2):
                    # d = a - b z: the distance from the axis falls in a straight line up to the tip.
                    columns = np.column_stack([np.ones(len(p)), -p[:, 2]])
                    (a, b), *_ = np.linalg.lstsq(columns[use], d[use], rcond=None)
                    top = float(np.clip(a / b, highest, highest + REACH_UP * (highest - base))) if b > 0 else highest
                    t = (top - p[:, 2]) / (top - base)          # 0 at the tip, 1 at the foot
                    half = float(d[use] @ t[use] / max(t[use] @ t[use], 1e-9))
                    off = d - half * t
                    use = np.abs(off) <= max(0.5, 2.5 * np.std(off[use]))
                if not moves:
                    break
                # The middle of the outermost points on each side.
                c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
                local = np.column_stack([(p[:, 0] - at[0]) * c + (p[:, 1] - at[1]) * s,
                                         -(p[:, 0] - at[0]) * s + (p[:, 1] - at[1]) * c]) / np.maximum(t, 0.2)[:, None]
                shift = (np.percentile(local, 90, axis=0) + np.percentile(local, 10, axis=0)) / 2 * 0.5
                at = at + np.array([shift[0] * c - shift[1] * s, shift[0] * s + shift[1] * c])
            if half <= 0.3:
                continue
            if not moves and np.mean(off[p[:, 2] >= highest - TIP * (highest - base)] <= TIP_OUT) < TIP_SHARE:
                continue    # the highest points lie wider than the pyramid is there: they are no tip
            rmse = float(np.sqrt(np.mean(off[use] ** 2)))
            if best is None or rmse < best[1] - 0.05:
                best = ({"at": [round(float(v), 2) for v in at], "base": round(float(base), 2), "top": round(top, 2),
                         "half": round(half, 2), "sides": sides, "turn": round(turn, 1)}, rmse)
    return best


def overhang(spire, around):
    """How many points outside the footprint stand as high as the spire, beside it: a tree's crown, not a spire."""
    beside = np.hypot(around[:, 0] - spire["at"][0], around[:, 1] - spire["at"][1]) <= spire["half"] + BESIDE
    return int(np.sum(beside & (around[:, 2] > spire["base"] + 1.0)))


def find(points, polygon, single=None, ground=None, around=None):
    """
    The spires in one part of a building, from its laser points (x, y, z)
    above the ground, and which points belong to them. `single` says per
    point whether it was its pulse's only return, `ground` is the height of
    the ground under the building, and `around` the laser points (x, y, z)
    just outside its footprint, not on another building.
    """
    if len(points) < FEWEST:
        return [], np.zeros(len(points), bool)
    turn = turn_of(polygon)
    inner = polygon.buffer(-1.0)
    if inner.is_empty:
        inner = polygon
    taken = np.zeros(len(points), bool)     # in a spire found
    tried = np.zeros(len(points), bool)     # looked at, and not a spire
    spires = []
    floor = float(np.median(points[:, 2]))
    near = neighbours(points[:, :2], REACH)
    for _ in range(ATTEMPTS):
        if len(spires) >= MOST:
            break
        free = np.flatnonzero(~taken & ~tried)
        if not len(free):
            break
        start = free[np.argmax(points[free, 2])]
        tip = points[start, 2]
        if tip - floor < TALLEST:
            break
        # Lower the level a metre at a time; see how far out the spire's points reach.
        foot, members, reaches, added = None, None, [], []
        level = tip - STEP
        while level > tip - DEEPEST:
            group = connected(near, ~taken & (points[:, 2] >= level), start)
            centre = np.median(points[group, :2], axis=0)
            out = float(np.percentile(np.hypot(*(points[group, :2] - centre).T), 90))
            depth = tip - level
            # The narrowing so far: a spire is as wide as it is deep below its tip, times a
            # steady factor. Judged only once enough points are found to measure it.
            if len(reaches) >= 3:
                factor = float(np.median([o / d for d, o in reaches]))
                # What it stands on shows as the points spreading out at once, or as a
                # ledge: many points at one height, a tower top or a roof.
                fresh = len(group) - (len(members) if members is not None else 0)
                ledge = fresh >= max(LEDGE, LEDGE_TIMES * np.median(added), LEDGE_SHARE * len(members))
                if out > GROWTH * factor * depth + SPREAD or ledge:
                    foot = level + STEP
                    break
                added.append(fresh)
            elif members is not None:
                added.append(len(group) - len(members))
            if len(group) >= 3:
                reaches.append((depth, out))
            members = group
            level -= STEP
        if foot is None or members is None:
            tried[start] = True
            continue
        spire = fit_pyramid(points[members], foot, turn)
        good = spire is not None
        if good:
            spire, rmse = spire
            tall = spire["top"] - spire["base"]
            good = (tall >= TALLEST and tall >= STEEP * spire["half"] and len(members) >= FEWEST
                    and rmse <= LOOSE * spire["half"] + LOOSE_ANY
                    and shapely.contains_xy(inner, *spire["at"])
                    and (single is None or single[members].mean() >= SINGLE)
                    and (ground is None or tall <= STANDS * (spire["base"] - ground))
                    and (around is None or overhang(spire, around) <= OVERHANG * len(members)))
        if good:
            spire["points"] = int(len(members))
            spire["rmse"] = round(rmse, 2)
            spires.append(spire)
            taken[members] = True
        else:
            tried[members] = True
    return spires, taken
