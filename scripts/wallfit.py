#!/usr/bin/env python3
"""
Where each wall is drawn: moved from its footprint's edge to where the
street shows it stands.

The footprints come from a map drawn from aerial photos, which see a house
from above: often its outline is drawn along the eaves, and the walls stand
a little inside it. Mapillary's point clouds (scripts/wallcheck.py) measure
where some walls stand. This module moves the walls, never the roofs: the
roof stays the laser's, over the whole footprint, and where a wall moves in
the roof reaches out past it as eaves do.

  1. A wall the clouds have measured is moved by SHARE of what they measured,
     at most LIMIT metres.
  2. Any other wall is moved in by INSET metres.
  3. A wall another house's footprint stands against is not moved: two
     houses in a row share it, and moving it would open a gap between them.

SHARE, INSET and LIMIT are not set by hand: scripts/loop.py tries values and
keeps those that make the model look more like the street photos
(scripts/score.py). They are kept in bench/params.json.

Each corner moves to where the two walls on either side of it meet, once
moved. Where they run straight on (pieces of one wall), it moves by the
mean of the two.
"""
import json
from pathlib import Path

import numpy as np
import shapely

REPO = Path(__file__).resolve().parent.parent
PARAMS = REPO / "bench" / "params.json"
DEFAULTS = {"share": 0.0, "inset": 0.0, "limit": 1.5}
ON_LINE = 0.4        # metres off a measured wall that an edge may lie and still be on it
SHARED = 0.3         # metres from another footprint within which a wall is shared with it
CORNER_MOST = 3.0    # times the move a corner may move at a sharp corner


def params(path=PARAMS):
    """The wall moves in use: bench/params.json, or no move at all."""
    found = dict(DEFAULTS)
    if Path(path).exists():
        found.update(json.loads(Path(path).read_text()).get("walls", {}))
    return found


class Walls:
    """The moves for one area's footprints: which edge moves how far out (less than zero: in)."""

    def __init__(self, footprints, measured=(), settings=None):
        self.settings = dict(DEFAULTS, **(settings or {}))
        self.footprints = footprints
        self.tree = shapely.STRtree(footprints)
        self.measured = {}
        for m in measured:
            self.measured.setdefault(m["building"], []).append(
                (np.array(m["start"], float), np.array(m["end"], float), float(m["out"])))

    @property
    def moving(self):
        return bool(self.settings["inset"] or (self.settings["share"] and self.measured))

    def edge_moves(self, building, xy):
        """How far each edge of a ring (corners xy, closed: first = last) moves outward, in metres."""
        s = self.settings
        a, b = xy[:-1], xy[1:]
        middle = (a + b) / 2
        moves = np.full(len(a), -float(s["inset"]))
        for start, end, out in self.measured.get(building, ()):
            run = end - start
            length = float(np.hypot(*run))
            ahead = run / length
            along = (middle - start) @ ahead
            beside = np.abs((middle - start) @ np.array([ahead[1], -ahead[0]]))
            edge = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
            on = (along > -0.5) & (along < length + 0.5) & (beside < ON_LINE) & (np.abs(edge @ ahead) > 0.95)
            moves[on] = np.clip(s["share"] * out, -s["limit"], s["limit"])
        # Walls shared with a neighbour stay.
        others = [j for j in self.tree.query(self.footprints[building].buffer(SHARED)) if j != building]
        if others:
            near = shapely.union_all(self.footprints[others]).buffer(SHARED)
            shared = shapely.contains_xy(near, middle[:, 0], middle[:, 1])
            moves[shared] = 0.0
        return moves

    def ring(self, building, xy):
        """The corners of a ring (closed, counter-clockwise outside) with its walls moved."""
        if not self.moving or len(xy) < 4:
            return xy
        return moved_ring(xy, self.edge_moves(building, xy))


def moved_ring(xy, moves):
    """
    A closed ring (first corner = last) with each edge moved outward by its
    move. Counter-clockwise: outward is to the right of the way along.
    """
    a, b = xy[:-1], xy[1:]
    ahead = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
    out = np.column_stack([ahead[:, 1], -ahead[:, 0]])
    n = len(a)
    corners = np.empty_like(a)
    for i in range(n):
        p, q = (i - 1) % n, i                   # the edge before corner i and the one after
        d1, d2 = ahead[p], ahead[q]
        o1, o2 = out[p] * moves[p], out[q] * moves[q]
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 0.2:                    # straight on, or nearly: the mean of the two
            shift = (o1 + o2) / 2
        else:
            # where the moved lines meet: a + o1 + t d1 = a + o2 + u d2
            t = ((o2 - o1)[0] * d2[1] - (o2 - o1)[1] * d2[0]) / cross
            shift = o1 + t * d1
            most = CORNER_MOST * max(abs(moves[p]), abs(moves[q]))
            size = float(np.hypot(*shift))
            if size > most:
                shift *= most / size
        corners[i] = a[i] + shift
    return np.vstack([corners, corners[:1]])
