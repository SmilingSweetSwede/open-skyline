#!/usr/bin/env python3
"""
Check scripts/walls.py: the walls it draws have the windows they should.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_walls.py
"""
import numpy as np

import walls

COLOUR = (204, 196, 181)


def windows(picture):
    """How many windows a drawn wall has: rows of them, and how many in a row."""
    glass = (picture == np.array(walls.GLASS, np.uint8)[:, None, None]).all(axis=0)
    rows = np.diff(np.r_[0, glass.any(axis=1).astype(int)]) == 1
    columns = np.diff(np.r_[0, glass.any(axis=0).astype(int)]) == 1
    return int(rows.sum()), int(columns.sum())


def check(name, got, wanted):
    print(("ok   " if got == wanted else "FAIL ") + f"{name}: {got}, wanted {wanted}")
    return got == wanted


results = [
    check("four storeys, six windows each", windows(walls.drawn(17.0, 12.5, COLOUR)), (4, 6)),
    check("one storey", windows(walls.drawn(8.0, 3.5, COLOUR)), (1, 3)),
    check("a shed has none", windows(walls.drawn(6.0, 2.8, COLOUR)), (0, 0)),
    check("nor a sliver of wall", windows(walls.drawn(1.5, 12.0, COLOUR)), (0, 0)),
    check("its size in pixels", walls.drawn(10.0, 6.0, COLOUR).shape, (3, 6 * walls.PIXELS, 10 * walls.PIXELS)),
    check("the wall keeps its colour", tuple(int(v) for v in walls.drawn(10.0, 6.0, COLOUR)[:, 0, 0]), COLOUR),
]
print(f"{sum(results)} of {len(results)} ok")
raise SystemExit(0 if all(results) else 1)
