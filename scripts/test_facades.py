#!/usr/bin/env python3
"""
Check the part of scripts/facades.py that cuts sky from the ends of a
wall's picture, on pictures made up for the purpose.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_facades.py
"""
import numpy as np

import facades

SKY, BRICK, PLASTER, CLOUD = (110, 160, 230), (150, 80, 60), (235, 235, 230), (240, 240, 240)
TALL, WIDE = 10 * facades.PIXELS, 15 * facades.PIXELS


def wall(colour, left=0.0, right=0.0, beside=SKY, eaves=0.0):
    """A wall's picture with this many metres beside the house at each end, and eaves reaching out over them."""
    patch = np.empty((3, TALL, WIDE), np.uint8)
    patch[:] = np.array(colour)[:, None, None]
    for metres, columns in ((left, slice(0, int(left * facades.PIXELS))), (right, slice(WIDE - int(right * facades.PIXELS), WIDE))):
        if metres:
            patch[:, :, columns] = np.array(beside)[:, None, None]
    if eaves:
        patch[:, :4] = np.array((60, 50, 50))[:, None, None]   # the roof's edge, across the top
    # Windows that mirror the sky, with wall round them.
    for x in range(3 * facades.PIXELS, WIDE - 3 * facades.PIXELS, 3 * facades.PIXELS):
        patch[:, 2 * facades.PIXELS:4 * facades.PIXELS, x:x + facades.PIXELS] = np.array(SKY)[:, None, None]
    return patch


def check(name, patch, wanted):
    got = [round(v / facades.PIXELS, 1) for v in facades.sky_beside(patch)]
    ok = all(abs(g - w) <= 0.15 for g, w in zip(got, wanted))
    print(("ok   " if ok else "FAIL ") + f"{name}: cut {got}, wanted {wanted}")
    return ok


results = [
    check("a wall and nothing else", wall(BRICK), [0, 0]),
    check("sky at the left end", wall(BRICK, left=1.2), [1.2, 0]),
    check("sky at both ends", wall(BRICK, left=0.5, right=2.0), [0.5, 2.0]),
    check("under the eaves too", wall(BRICK, right=1.0, eaves=0.5), [0, 1.0]),
    check("cloud beside brick", wall(BRICK, left=1.0, beside=CLOUD), [1.0, 0]),
    check("a wall as pale as cloud is left whole", wall(PLASTER), [0, 0]),
    check("more than is believed is left alone", wall(BRICK, left=4.0), [0, 0]),
    check("the house next door is not sky", wall(BRICK, left=1.5, beside=(200, 170, 90)), [0, 0]),
]


def through(name, patch, wanted):
    got = facades.sky_through(patch)
    print(("ok   " if got == wanted else "FAIL ") + f"{name}: {got}, wanted {wanted}")
    return got == wanted


street = wall(BRICK)
street[:, :TALL // 2, 5 * facades.PIXELS:8 * facades.PIXELS] = np.array(SKY)[:, None, None]   # a street seen between two houses
shaft = wall(BRICK)
shaft[:, 6:, 6 * facades.PIXELS:7 * facades.PIXELS] = np.array(SKY)[:, None, None]            # glass that mirrors the sky, wall above it
results += [
    through("a wall with windows", wall(BRICK), False),
    through("a street down the middle", street, True),
    through("mirroring glass under the eaves", shaft, False),
    through("a pale wall under cloud", wall(PLASTER), False),
]
gabled = wall(BRICK)
gabled[:, :10, :20] = np.array(SKY)[:, None, None]            # sky beside a gable, in a corner of the picture
painted = facades.without_sky(gabled)
left = facades.blue_sky(painted)
ok = not left[:10, :20].any() and left.sum() == facades.blue_sky(wall(BRICK)).sum()
print(("ok   " if ok else "FAIL ") + "sky in a corner is painted over, the windows keep their blue")
results.append(ok)
print(f"{sum(results)} of {len(results)} ok")
raise SystemExit(0 if all(results) else 1)
