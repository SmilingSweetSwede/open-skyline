#!/usr/bin/env python3
"""
Check scripts/surface.py: trees get rounded crowns, and nothing else does.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_surface.py
"""
import numpy as np

import surface


def check(name, got, wanted):
    print(("ok   " if got == wanted else "FAIL ") + f"{name}: {got}, wanted {wanted}")
    return got == wanted


ground = np.full((40, 40), 10.0, np.float32)
rest = ground.copy()
rest[10:21, 10:21] = 30.0          # a tree, eleven metres across and twenty high
rest[14, 14] = 10.0                # where the laser slipped through to the ground
rest[30:36, 30:36] = 18.0          # a shed with no footprint
through = np.zeros((40, 40), np.float32)
through[8:23, 8:23] = 0.5          # the laser goes through the tree and not the shed
out = surface.rounded(rest, ground, through)

results = [
    check("the middle of the crown keeps its height", round(float(out[15, 15]), 3), 30.0),
    check("the gap in the crown is closed", bool(out[14, 14] > 25.0), True),
    check("the crown reaches out round its top, lower there, round on top", bool(10.0 < out[8, 15] < out[11, 15] <= out[15, 15]), True),
    check("but stands at its edge", bool(out[10, 15] >= 10.0 + 20.0 * surface.CROWN_FOOT), True),
    check("and slopes down outside it", bool(10.0 < out[6, 15] < out[8, 15]), True),
    check("the shed is as measured", bool((out[30:36, 30:36] == 18.0).all()), True),
    check("the ground is as measured", bool((out[:5] == 10.0).all()), True),
]
print(f"{sum(results)} of {len(results)} ok")
raise SystemExit(0 if all(results) else 1)
