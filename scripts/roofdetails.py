#!/usr/bin/env python3
"""
What stands on a roof: walls and blocks, found in the laser scan.

A roof fitted as a few planes is bare. Real roofs carry things: the flying
buttresses of a church cross its aisle roofs, firewalls stand above the
roofs they part, and chimneys, lift housings, ventilation hoods and lanterns
stand on roofs of every kind. They are too small for a plane of their own,
but the scan shows them: a few points well above the roof, in a row or in a
clump, with the roof's own points all round.

  1. The laser points that are a pulse's first return are measured against
     the roof as fitted. A point more than ABOVE over it stands on it,
     unless the roof itself is as high within NEARBY of the point: where a
     roof steps or two planes meet, the line between them is only known to
     about a metre, and what lies along it is the roof, not something on it.
  2. Rows are looked for first, along and across the building, as walls
     mostly run: such points in a thin row with no gap wider than GAP (the
     scan's lines lie two metres apart, and a thin wall is hit only where a
     line crosses it). Then the rest, within REACH of each other, as rows
     running any way.
  3. A row is a wall if it is at least LONG metres and its points lie within
     STRAIGHT of its line. Its top is a straight line too, fitted to its
     points, so a buttress may rise along its length.
  4. What is in no row, in clumps no wider than WIDEST, are blocks with a
     flat top, lying along or across the building: a chimney, a housing.
     Whether a slender one ends in a point the scan cannot tell, and most
     are chimneys.
  5. Each is kept only if it is no tree: its points mostly a pulse's only
     return, and most of the roof's points round it on the roof as fitted.
     Where the roof is fitted badly, nothing is believed to stand on it.

Stored with the roof it stands on, in roofs.json:

  walls   per wall or block: from, to (x, y of its ends), half (half its
          thickness in metres), tops (the height of its top at each end,
          metres above sea level)

License of the data: CC BY 4.0, ©Lantmäteriet (Laserdata Nedladdning, skog).
"""
import numpy as np

from roofspires import connected, neighbours, turn_of

ABOVE = 0.7         # metres over the roof: higher stands on it
HIGHEST = 12.0      # metres over the roof: higher is no part of the house (a crane, a wire, a bird)
NEARBY = 1.5        # metres: a point the roof reaches this near is on the roof,
ON_ROOF = 0.5       # if it lies this close to the roof's height there
REACH = 2.5         # metres: points this close seen from above are one group
GAP = 4.5           # metres: a wall's points lie no further apart than this along it (scan lines lie two metres apart)
STRAIGHT = 0.6      # metres: a wall's points lie this close to its line, typically
THIN = 2.0          # metres: a wall's points lie no further apart than this across it
LONG = 2.5          # metres: a wall is at least this long,
TIMES_LONG = 2.0    # and this many times as long as its points lie apart across it
WALL_FEWEST = 5     # points a wall needs
LEVEL = 0.8         # metres: a wall's points lie this close to its top line, typically,
TOP_SHARE = 0.6     # at least this share of them: the rest hit its side lower down
BLOCK_FEWEST = 3    # points a block needs
WIDEST = 3.5        # metres: a block is no wider
SINGLE = 0.6        # share of points that must be a pulse's only return: a tree gives several
ALONE = 0.6         # share of the roof's points round it that must lie on the roof as fitted
AROUND_FEWEST = 3   # roof points round it needed to say so
MOST = 60           # walls and blocks on one part of a building: more is a roof fitted wrongly


def wall_frame(wall):
    """A wall's start, the unit vector along it and its length."""
    start, end = np.array(wall["from"]), np.array(wall["to"])
    length = float(np.hypot(*(end - start)))
    return start, (end - start) / max(length, 1e-9), length


def wall_inside(wall, xy, margin=0.0):
    """Which spots lie within a wall, seen from above, and how far along it each is (0 to 1)."""
    start, along, length = wall_frame(wall)
    u = (xy - start) @ along
    v = (xy - start) @ np.array([-along[1], along[0]])
    return (u >= -margin) & (u <= length + margin) & (np.abs(v) <= wall["half"] + margin), np.clip(u / max(length, 1e-9), 0, 1)


def wall_height(wall, xy):
    """The height of a wall's top at each spot, -inf beside it."""
    inside, share = wall_inside(wall, xy)
    return np.where(inside, wall["tops"][0] + (wall["tops"][1] - wall["tops"][0]) * share, -np.inf)


def wall_creases(wall, spacing=0.5):
    """Spots just inside and just outside a wall's outline, so that a mesh gives it upright sides."""
    start, along, length = wall_frame(wall)
    across = np.array([-along[1], along[0]])
    found = []
    for grow in (-0.03, 0.03):
        half = wall["half"] + grow
        steps = np.linspace(-grow, length + grow, max(int(np.ceil(length / spacing)), 1) + 1)
        for side in (-1, 1):
            found.append(start + np.outer(steps, along) + side * half * across)
        for end in (-grow, length + grow):
            found.append(start + end * along + np.outer(np.linspace(-half, half, 5)[1:-1], across))
    return np.vstack(found)


def as_wall(p, direction=None):
    """
    The wall through points (x, y, z) in a row, and which of them are on its
    top, or None if they are no row. `direction` fixes the way it runs, as a
    unit vector; otherwise it runs as the points lie.
    """
    if len(p) < WALL_FEWEST:
        return None
    middle = p[:, :2].mean(axis=0)
    if direction is None:
        _, vectors = np.linalg.eigh(np.cov((p[:, :2] - middle).T))
        direction = vectors[:, 1]
    across = np.array([-direction[1], direction[0]])
    u, v = (p[:, :2] - middle) @ direction, (p[:, :2] - middle) @ across
    # Its top is a straight line: the rise most pairs of points agree on. A pulse that
    # slips past the top hits the wall's side lower down; such points, and what stands
    # higher at an end (the wall it runs into), are not its top.
    first, second = np.triu_indices(len(p), 1)
    apart = np.abs(u[first] - u[second]) > 1.0
    if not apart.any():
        return None
    rise = float(np.median((p[first, 2] - p[second, 2])[apart] / (u[first] - u[second])[apart]))
    level = float(np.percentile(p[:, 2] - rise * u, 60))
    top = np.abs(p[:, 2] - (level + rise * u)) <= LEVEL
    if top.sum() < max(WALL_FEWEST, TOP_SHARE * len(p)):
        return None
    rise, level = np.polyfit(u[top], p[top, 2], 1)
    u, v, z = u[top], v[top], p[top, 2]
    length, width = float(u.max() - u.min()), float(v.max() - v.min())
    if (length < LONG or width > THIN or length < TIMES_LONG * width or np.std(v) > STRAIGHT
            or np.diff(np.sort(u)).max() > GAP or np.sqrt(np.mean((z - (level + rise * u)) ** 2)) > LEVEL):
        return None
    centre = middle + across * (v.max() + v.min()) / 2
    return {"from": [round(float(c), 2) for c in centre + direction * u.min()],
            "to": [round(float(c), 2) for c in centre + direction * u.max()],
            "half": round(float(np.clip(width / 2 + 0.2, 0.4, 1.0)), 2),
            "tops": [round(float(level + rise * u.min()), 2), round(float(level + rise * u.max()), 2)]}, top


def rows(p, angle):
    """
    The rows that points (x, y, z) lie in, running at `angle` degrees: for
    each, which points are in it.
    """
    direction = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    u, v = p[:, :2] @ direction, p[:, :2] @ np.array([-direction[1], direction[0]])
    # Close along the row within GAP, across it within STRAIGHT: both stretched to REACH.
    near = neighbours(np.column_stack([u * REACH / GAP, v * REACH / STRAIGHT]), REACH)
    found, seen = [], np.zeros(len(p), bool)
    for start in range(len(p)):
        if not seen[start]:
            row = connected(near, np.ones(len(p), bool), start)
            seen[row] = True
            if len(row) >= WALL_FEWEST:
                found.append(row)
    return found, direction


def as_block(p, turn):
    """The flat-topped block through points (x, y, z) in a clump, stored as a short wall, or None."""
    if len(p) < BLOCK_FEWEST:
        return None
    direction = np.array([np.cos(np.radians(turn)), np.sin(np.radians(turn))])
    across = np.array([-direction[1], direction[0]])
    u, v = p[:, :2] @ direction, p[:, :2] @ across
    long, short = float(u.max() - u.min()), float(v.max() - v.min())
    if max(long, short) > WIDEST:
        return None
    at = direction * (u.max() + u.min()) / 2 + across * (v.max() + v.min()) / 2
    if short > long:
        direction, long, short = across, short, long
    top = round(float(np.percentile(p[:, 2], 75)), 2)
    reach = long / 2 + 0.3
    return {"from": [round(float(c), 2) for c in at - direction * reach], "to": [round(float(c), 2) for c in at + direction * reach],
            "half": round(float(np.clip(short / 2 + 0.3, 0.4, WIDEST / 2)), 2), "tops": [top, top]}


def find(points, single, surface, polygon):
    """
    What stands on the roof of one part of a building: its walls and blocks.
    `points` are the laser points (x, y, z) inside it that are a pulse's
    first return, `single` says which were its only one, and `surface(xy)`
    gives the roof's height as fitted, spires included.
    """
    if len(points) < WALL_FEWEST:
        return []
    xy, z = points[:, :2], points[:, 2]
    roof = surface(xy)
    over = z - roof
    stands = (over > ABOVE) & (over <= HIGHEST)
    if not stands.any():
        return []
    # The roof within NEARBY: a point it reaches there is on it.
    spots = np.flatnonzero(stands)
    for radius in (NEARBY / 2, NEARBY):
        for angle in np.arange(8) * np.pi / 4:
            if not len(spots):
                break
            near = surface(xy[spots] + radius * np.array([np.cos(angle), np.sin(angle)]))
            spots = spots[z[spots] > near + ON_ROOF]
    stands[:] = False
    stands[spots] = True
    if stands.sum() < BLOCK_FEWEST:
        return []
    on_roof = np.abs(over) <= ABOVE
    turn = turn_of(polygon)
    near = neighbours(xy, REACH)

    def believed(members):
        """No tree, and the roof round it fitted well."""
        if single[members].mean() < SINGLE:
            return False
        beside = np.setdiff1d(np.unique(np.concatenate([near[n] for n in members])), members)
        return len(beside) >= AROUND_FEWEST and on_roof[beside].mean() >= ALONE

    walls = []
    left = np.flatnonzero(stands)

    def take(members, wall):
        if believed(members):
            walls.append(wall)

    # Rows along and across the building: the way with the most points in rows first.
    for _ in range(2):
        best = None
        for angle in (turn, turn + 90):
            found, direction = rows(points[left], angle)
            found = [(row, as_wall(points[left[row]], direction)) for row in found]
            found = [(row[wall[1]], wall[0]) for row, wall in found if wall is not None]
            if found and (best is None or sum(len(r) for r, _ in found) > sum(len(r) for r, _ in best)):
                best = found
        if best is None:
            break
        for row, wall in best:
            take(left[row], wall)
        left = np.delete(left, np.concatenate([row for row, _ in best]))

    # The rest, in groups: a row running any way, or clumps.
    rest = np.zeros(len(points), bool)
    rest[left] = True
    seen = np.zeros(len(points), bool)
    for start in left:
        if seen[start]:
            continue
        group = connected(near, rest, start)
        seen[group] = True
        if len(group) < BLOCK_FEWEST:
            continue
        wall = as_wall(points[group])
        if wall is not None:
            take(group[wall[1]], wall[0])
            group = group[~wall[1]]
        close = neighbours(points[group, :2], REACH / 2)
        done = np.zeros(len(group), bool)
        for first in range(len(group)):
            if done[first]:
                continue
            clump = connected(close, np.ones(len(group), bool), first)
            done[clump] = True
            block = as_block(points[group[clump]], turn)
            if block is not None:
                take(group[clump], block)
    return walls if len(walls) <= MOST else []
