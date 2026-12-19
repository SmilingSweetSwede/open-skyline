#!/usr/bin/env python3
"""
Check scripts/surface.py: trees are taken out of the surface one by one, and nothing else is.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_surface.py
"""
import numpy as np

import surface


def check(name, got, wanted):
    print(("ok   " if got == wanted else "FAIL ") + f"{name}: {got}, wanted {wanted}")
    return got == wanted


from rasterio.transform import from_origin

ground = np.full((40, 40), 10.0, np.float32)
rest = ground.copy()
rest[10:21, 10:21] = 30.0          # a tree, eleven metres across and twenty high
rest[14, 14] = 10.0                # where the laser slipped through to the ground
rest[30:36, 30:36] = 18.0          # a shed with no footprint
through = np.zeros((40, 40), np.float32)
through[8:23, 8:23] = 0.5          # the laser goes through the tree and not the shed
out, found = surface.trees(rest, ground, through, from_origin(1000.0, 2040.0, 1.0, 1.0))

results = [
    check("one tree", len(found), 1),
    check("where it stands", tuple(float(v) for v in np.round(found[0, :2])) if len(found) else None, (1016.0, 2024.0)),
    check("on the ground there, twenty metres tall", tuple(float(v) for v in found[0, 2:4]) if len(found) else None, (10.0, 20.0)),
    check("its crown about eleven metres across", bool(len(found) and 5.0 <= found[0, 4] <= 8.0), True),
    check("the surface has ground where it stood", bool((out[10:21, 10:21] == 10.0).all()), True),
    check("the shed is as measured", bool((out[30:36, 30:36] == 18.0).all()), True),
]
print(f"{sum(results)} of {len(results)} ok")
raise SystemExit(0 if all(results) else 1)
