#!/usr/bin/env python3
"""
Roofs made of the planes the laser scan shows, for buildings no simple shape
fits: a church, a block with wings at different heights, a roof with towers.

scripts/roofshapes.py fits one shape to a whole footprint: a gable, a hip and
so on. That holds for most houses. A cathedral is a high nave with a steep
gable, lower aisles with roofs of their own, a transept crossing the nave,
and towers, all inside one footprint, and any one shape makes a box of it.

Here the roof is cut into the flat planes it is made of instead:

  1. The laser points on the roof are read one by one, not cell by cell: on
     a steep roof a cell's corner is a metre higher than its middle.
  2. Each point gets the plane through its neighbours, and how well they lie
     on it.
  3. Planes are grown from the flattest spots outwards: a neighbouring point
     joins while it lies on the plane and faces the same way. A plane needs
     at least FEWEST points.
  4. What lies on no plane (a spire, a tower top, a chimney) is cut into
     clusters, and each cluster that is big enough becomes a flat part at its
     own height. Not hits down a wall: a thin sheet of points at any height.
  5. Each part of the footprint, in cells of half a metre, is given the plane
     whose points are nearest. A strip one cell wide goes to the plane beside it.
  6. Where two planes meet, the line between them is worked out:
       - where they meet at the same height (a ridge, a valley, a hip) it is
         the line where they cross, so the ridge is straight and sharp;
       - where one stands above the other (a nave over an aisle) it is a
         straight line between their points, if one fits, and there the roof
         drops like a wall.

The result is stored as a shape of type "planes" in roofs.json:

  at       a spot in the footprint, the origin of the planes' slopes
  planes   per plane [height at `at`, rise per metre east, rise per metre north]
  grid     [west, north, size]: where the cells of `labels` start, and their size in metres
  labels   one string per row of cells, a character per cell naming its plane
  pairs    per pair of planes that meet [first, second, a, b, c]: a spot
           (x, y) belongs to the first where a + b (x - at x) + c (y - at y) > 0

License of the data: CC BY 4.0, ©Lantmäteriet (Laserdata Nedladdning, skog).
"""
import numpy as np
import shapely

RADIUS = 1.6        # metres: the neighbours a point's own plane is fitted to
REACH = 2.0         # metres: how far apart two points of one plane may be
FLAT_SPOT = 0.08    # metres: a point whose neighbours lie this close to a plane may start one
ON_PLANE = 0.2      # metres: how far from a plane a point may lie and still join it
FACING = 20.0       # degrees: how differently a joining point's own plane may face
FEWEST = 12         # points a plane needs
MERGE_FACING = 10.0 # degrees: two neighbouring planes facing closer than this may be one
MERGE_SPREAD = 0.1  # metres: and are, if their points together lie this close to one plane
MERGE_APART = 0.1   # metres: two planes apart from each other are one if their points lie this close to one plane
CLUSTER = 8         # points a part needs, of what lies on no plane
LOOSE = 0.3         # metres: such points that lie this close to a plane are one
ABOVE = 3.0         # metres: such points this far above the planes around them are a tower, kept as a flat part
SHEET = 0.5         # metres: such points lying this thin in plan (spread), and more than ABOVE in height, may be hits down a wall
LEVEL = 0.5         # metres: a roof's points lie this close to its height,
LEVEL_SHARE = 0.5   # this share of them at least; hits down a wall do not
GRID = 0.5          # metres: the cells in which the footprint is shared out among the planes
STEEPEST = 70.0     # degrees: steeper is a wall or a tree, not a roof
MEET_NEAR = 1.0     # metres: planes that cross this near where they touch meet there, at a ridge, hip or valley
STRAIGHT = 0.5      # metres: where planes at different heights touch along a line this straight, the drop follows it
SIDE = 0.9          # share of points a line between two planes at different heights must put right
WINDOW = 4          # cells around a spot whose planes it may belong to
CHARS = "".join(chr(c) for c in range(35, 127) if chr(c) != "\\")  # names of planes in `labels`


def neighbours(xy, reach):
    """For each point, the points within reach of it (itself included), by a grid of cells."""
    cells = np.floor(xy / reach).astype(np.int64)
    table = {}
    for n, key in enumerate(map(tuple, cells)):
        table.setdefault(key, []).append(n)
    near = []
    for n, (cx, cy) in enumerate(cells):
        found = [m for dx in (-1, 0, 1) for dy in (-1, 0, 1) for m in table.get((cx + dx, cy + dy), ())]
        found = np.array(found)
        near.append(found[np.hypot(*(xy[found] - xy[n]).T) <= reach])
    return near


def plane_through(p):
    """The plane through points: a unit normal pointing up, its offset, and how far the points lie off it."""
    middle = p.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((p - middle).T))
    normal = vectors[:, 0] if vectors[2, 0] >= 0 else -vectors[:, 0]
    return normal, float(normal @ middle), float(np.sqrt(max(values[0], 0)))


def segment(points):
    """
    Cut roof points into planes. Returns one label per point (-1: on none) and
    per label its unit normal and offset (normal . p = offset), flat parts
    included.
    """
    count = len(points)
    labels = np.full(count, -1)
    if count < FEWEST:
        return labels, []
    near = neighbours(points[:, :2], RADIUS)
    normals = np.zeros((count, 3))
    spread = np.full(count, np.inf)
    for n in range(count):
        if len(near[n]) >= 5:
            normals[n], _, spread[n] = plane_through(points[near[n]])
    reach = neighbours(points[:, :2], REACH)
    cos_facing, cos_steep = np.cos(np.radians(FACING)), np.cos(np.radians(STEEPEST))

    planes = []
    for seed in np.argsort(spread):
        if spread[seed] > FLAT_SPOT:
            break
        if labels[seed] != -1 or normals[seed][2] < cos_steep:
            continue
        label = len(planes)
        members = [seed]
        labels[seed] = label
        normal, offset = normals[seed], float(normals[seed] @ points[seed])
        front, refitted = [seed], 1
        while front:
            fresh = []
            for n in front:
                for m in reach[n]:
                    if labels[m] >= 0:
                        continue
                    if abs(points[m] @ normal - offset) > ON_PLANE:
                        continue
                    if np.isfinite(spread[m]) and abs(normals[m] @ normal) < cos_facing:
                        continue
                    labels[m] = label
                    members.append(m)
                    fresh.append(m)
            front = fresh
            if len(members) >= 5 and len(members) > 1.2 * refitted:
                normal, offset, _ = plane_through(points[members])
                refitted = len(members)
        if len(members) < FEWEST:
            labels[members] = -2      # tried: cannot seed again, may still join another plane
            continue
        normal, offset, _ = plane_through(points[members])
        if normal[2] < cos_steep:
            labels[members] = -2
            continue
        planes.append((normal, offset))
    labels[labels == -2] = -1
    labels, planes = merge(points, labels, planes, reach)

    # Points next to a plane and on it join it, though their own neighbours disagree.
    for _ in range(2):
        for n in np.flatnonzero(labels < 0):
            best, nearest = -1, ON_PLANE * 1.5
            for m in reach[n]:
                if labels[m] >= 0:
                    normal, offset = planes[labels[m]]
                    off = abs(points[n] @ normal - offset)
                    if off < nearest:
                        best, nearest = labels[m], off
            labels[n] = best

    # What is left over, in clusters, becomes flat parts at their own height.
    left = np.flatnonzero(labels < 0)
    seen = set()
    for start in left:
        if start in seen:
            continue
        cluster, front = [start], [start]
        seen.add(start)
        while front:
            fresh = [m for n in front for m in reach[n] if labels[m] < 0 and m not in seen]
            fresh = list(dict.fromkeys(fresh))
            seen.update(fresh)
            cluster += fresh
            front = fresh
        if len(cluster) < CLUSTER:
            continue
        p = points[cluster]
        normal, offset, spread = plane_through(p)
        if spread < LOOSE and normal[2] >= cos_steep:
            # A small plane that grew from no seed: a dormer, a chimney's top.
            labels[cluster] = len(planes)
            planes.append((normal, offset))
            continue
        # Points in a thin sheet standing on its edge, at any height in it, are hits down
        # a wall: the wall of a tower beside this roof, a gable. Not a roof, whatever is
        # or is not around it. The edge of a higher roof is as thin, but lies at one height.
        across = float(np.sqrt(max(np.linalg.eigvalsh(np.cov(p[:, :2].T))[0], 0)))
        low, high = np.percentile(p[:, 2], [10, 90])
        level = float(np.mean(np.abs(p[:, 2] - np.median(p[:, 2])) < LEVEL))
        if across < SHEET and high - low > ABOVE and level < LEVEL_SHARE:
            continue
        # Points on no plane: a tower top or a spire stands well above the
        # planes around it, and keeps its height as a flat part; anything else
        # (a valley, a tree, a ragged edge) is left to the planes around it.
        around = {labels[m] for n in cluster for m in reach[n] if labels[m] >= 0}
        below = max((float(np.median((planes[a][1] - p[:, :2] @ planes[a][0][:2]) / planes[a][0][2]))
                     for a in around), default=-np.inf)
        if np.median(p[:, 2]) > below + ABOVE:
            labels[cluster] = len(planes)
            planes.append((np.array([0.0, 0.0, 1.0]), float(np.median(p[:, 2]))))
    return labels, planes


def merge(points, labels, planes, reach):
    """
    Planes that are one plane are made one: grown from two seeds side by
    side, or cut apart by what stands on the roof, a chimney, a dormer, a
    tower at the crossing of a church. Two pieces of one roof left apart
    lie a little off each other, and where they meet the roof gets a step
    or a slot.
    """
    while True:
        touching = set()
        for n in np.flatnonzero(labels >= 0):
            for m in reach[n]:
                if labels[m] >= 0 and labels[m] != labels[n]:
                    touching.add((min(labels[n], labels[m]), max(labels[n], labels[m])))
        best = None
        for a in range(len(planes)):
            for b in range(a + 1, len(planes)):
                if planes[a][0] @ planes[b][0] < np.cos(np.radians(MERGE_FACING)):
                    continue
                normal, offset, spread = plane_through(points[(labels == a) | (labels == b)])
                if spread >= (MERGE_SPREAD if (a, b) in touching else MERGE_APART):
                    continue
                if best is None or spread < best[0]:
                    best = (spread, a, b, normal, offset)
        if best is None:
            break
        _, a, b, normal, offset = best
        labels[labels == b] = a
        planes[a] = (normal, offset)
        labels[labels > b] -= 1
        del planes[b]
    return labels, planes


def touching_pairs(grid):
    """The pairs of labels whose cells share a side."""
    found = set()
    for a, b in ((grid[:, :-1], grid[:, 1:]), (grid[:-1, :], grid[1:, :])):
        differ = a != b
        found.update(zip(np.minimum(a, b)[differ].tolist(), np.maximum(a, b)[differ].tolist()))
    return sorted(found)


def as_rise(normal, offset, at):
    """A plane as height at `at` and rise per metre east and north."""
    nx, ny, nz = normal
    return [float((offset - nx * at[0] - ny * at[1]) / nz), float(-nx / nz), float(-ny / nz)]


def thick(grid):
    """
    The cells shared out among the planes, without the strips a single cell
    wide: one row of points between two roofs is the edge of one of them, a
    gutter, a parapet, and would cut a slot. Such cells go to the plane beside them.
    """
    square = (grid[:-1, :-1] == grid[:-1, 1:]) & (grid[:-1, :-1] == grid[1:, :-1]) & (grid[:-1, :-1] == grid[1:, 1:])
    settled = np.zeros(grid.shape, bool)
    for dr in (0, 1):
        for dc in (0, 1):
            settled[dr:grid.shape[0] - 1 + dr, dc:grid.shape[1] - 1 + dc] |= square
    grid = grid.copy()
    while not settled.all():
        fresh, taken = settled.copy(), grid.copy()
        for a, b in (((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
                     ((slice(1, None), slice(None)), (slice(None, -1), slice(None)))):
            for here, there in ((a, b), (b, a)):
                take = ~fresh[here] & settled[there]
                taken[here][take] = grid[there][take]
                fresh[here] |= take
        if (fresh == settled).all():
            break                       # no cell is part of a square: left as they are
        grid, settled = taken, fresh
    return grid


def build(polygon, points):
    """
    The planes shape of one footprint from its roof points (x, y, z), or None
    if none is found. One plane alone is a roof too: a shed that slopes any
    way, not only along a side of the footprint.
    """
    labels, planes = segment(points)
    if not planes or len(planes) > len(CHARS):
        return None
    used = labels >= 0
    xy, z, labels = points[used, :2], points[used, 2], labels[used]
    at = np.round(xy.mean(axis=0), 2)
    rises = np.array([as_rise(n, o, at) for n, o in planes])

    # Each cell of the footprint, and a cell round it, gets the plane of its nearest point.
    west, south, east, north = polygon.bounds
    west, north = np.floor(west) - 1, np.ceil(north) + 1
    columns, rows = int(np.ceil((east + 1 - west) / GRID)), int(np.ceil((north - (south - 1)) / GRID))
    cx, cy = np.meshgrid(west + GRID * (0.5 + np.arange(columns)), north - GRID * (0.5 + np.arange(rows)))
    centres = np.column_stack([cx.ravel(), cy.ravel()])
    nearest = np.empty(len(centres), int)
    for start in range(0, len(centres), 2048):
        block = centres[start:start + 2048]
        nearest[start:start + 2048] = ((block[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    grid = thick(labels[nearest].reshape(rows, columns))

    # Planes too small to own a cell are dropped, and the rest numbered anew.
    kept = np.unique(grid)
    renumber = np.full(len(planes), -1)
    renumber[kept] = np.arange(len(kept))
    grid, rises = renumber[grid], rises[kept]

    pairs = []
    for a, b in touching_pairs(grid):
        # Where the cells of a and b touch: the middles of their shared sides.
        middles, a_side = [], []
        for first, second, offset in ((grid[:, :-1], grid[:, 1:], (0, GRID / 2)), (grid[:-1, :], grid[1:, :], (1, -GRID / 2))):
            here = centres.reshape(rows, columns, 2)[:first.shape[0], :first.shape[1]]
            for one, other in ((a, b), (b, a)):
                touch = (first == one) & (second == other)
                spot = here[touch].copy()
                spot[:, offset[0]] += offset[1]
                middles.append(spot)
                a_side.append(here[touch] if one == a else spot + (spot - here[touch]))
        middles, a_side = np.vstack(middles), np.vstack(a_side)
        if len(middles) < 2:
            continue
        ha, hb = rises[a], rises[b]
        line = ha - hb                      # zero where the two planes cross
        rise = np.hypot(line[1], line[2])
        if rise > 1e-3 and np.median(np.abs(line[0] + (middles - at) @ line[1:])) / rise < MEET_NEAR:
            # They meet: the line is where they cross, with a on its side.
            # Which side is a's: the way from the touching sides into a's cells, all told.
            # Not where those cells lie from the line, which may run a cell away from them.
            side = np.sign(np.sum((a_side - middles) @ line[1:]))
            if side != 0:
                pairs.append([int(a), int(b), *[round(float(v * side), 4) for v in line]])
            continue
        # One above the other: the drop runs along where they touch, if that is a straight line.
        middle = middles.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov((middles - middle).T)) if len(middles) > 2 else (None, None)
        if values is None or np.sqrt(max(values[0], 0)) > STRAIGHT:
            continue
        across = vectors[:, 0]
        c0 = -across @ (middle - at)
        side = np.sign(np.median(c0 + (a_side - at) @ across))
        if side != 0:
            pairs.append([int(a), int(b), *[round(float(v * side), 4) for v in (c0, *across)]])

    return {
        "type": "planes",
        "at": [float(v) for v in at],
        "planes": [[round(float(v), 3) for v in r] for r in rises],
        "grid": [float(west), float(north), GRID],
        "labels": ["".join(CHARS[v] for v in row) for row in grid],
        "pairs": pairs,
    }


class Planes:
    """A stored planes shape, ready to give the roof's height anywhere."""

    def __init__(self, shape):
        self.at = np.array(shape["at"])
        self.rises = np.array(shape["planes"])
        self.west, self.north, self.size = shape["grid"]
        lookup = {c: n for n, c in enumerate(CHARS)}
        self.grid = np.array([[lookup[c] for c in row] for row in shape["labels"]])
        self.pairs = shape["pairs"]

    def plane_z(self, label, xy):
        h, gx, gy = self.rises[label].T
        return h + gx * (xy[:, 0] - self.at[0]) + gy * (xy[:, 1] - self.at[1])

    def label(self, xy):
        rows, columns = self.grid.shape
        col = np.clip(((xy[:, 0] - self.west) // self.size).astype(int), 0, columns - 1)
        row = np.clip(((self.north - xy[:, 1]) // self.size).astype(int), 0, rows - 1)
        winner = self.grid[row, col]
        # The planes of the cells around: a spot may belong to any of them.
        around = set()
        nearby = []
        for dr in range(-WINDOW, WINDOW + 1):
            for dc in range(-WINDOW, WINDOW + 1):
                nearby.append(self.grid[np.clip(row + dr, 0, rows - 1), np.clip(col + dc, 0, columns - 1)])
        nearby = np.stack(nearby, axis=1)
        local = (xy - self.at)
        for _ in range(3):
            changed = False
            for a, b, c0, cx, cy in self.pairs:
                first = c0 + cx * local[:, 0] + cy * local[:, 1] > 0
                to_b = (winner == a) & ~first & (nearby == b).any(axis=1)
                to_a = (winner == b) & first & (nearby == a).any(axis=1)
                if to_b.any() or to_a.any():
                    winner = np.where(to_b, b, np.where(to_a, a, winner))
                    changed = True
            if not changed:
                break
        return winner

    def height(self, xy):
        return self.plane_z(self.label(xy), xy)

    def creases(self, spots, spacing):
        """
        Spots on the lines where planes meet, found between neighbouring spots
        of a regular grid (spots: gx, gy, inside) that lie on different planes.
        Where the planes meet at one height there is one spot; where one stands
        above the other, two spots close together, one on each.
        """
        gx, gy, inside = spots
        xy = np.column_stack([gx.ravel(), gy.ravel()])
        which = self.label(xy).reshape(gx.shape)
        found = []
        for a, b in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                     ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):
            differ = (which[a] != which[b]) & inside[a] & inside[b]
            if not differ.any():
                continue
            start = np.column_stack([gx[a][differ], gy[a][differ]])
            end = np.column_stack([gx[b][differ], gy[b][differ]])
            first = which[a][differ]
            low, high = np.zeros(len(start)), np.ones(len(start))
            for _ in range(8):
                middle = (low + high) / 2
                same = self.label(start + (end - start) * middle[:, None]) == first
                low, high = np.where(same, middle, low), np.where(same, high, middle)
            step = (end - start) / spacing
            middle = (low + high) / 2
            found += [start + (end - start) * middle[:, None] - 0.02 * step,
                      start + (end - start) * middle[:, None] + 0.02 * step]
        return np.vstack(found) if found else np.zeros((0, 2))
