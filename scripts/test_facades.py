#!/usr/bin/env python3
"""
Check the part of scripts/facades.py that cuts sky from the ends of a
wall's picture, on pictures made up for the purpose.

  docker run --rm -v "$PWD":/repo open-skyline python scripts/test_facades.py
"""
import cv2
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
upright = facades.off_plumb(wall(BRICK))
turned = cv2.warpAffine(wall(BRICK).transpose(1, 2, 0), cv2.getRotationMatrix2D((WIDE / 2, TALL / 2), 12, 1), (WIDE, TALL)).transpose(2, 0, 1)
leaning = facades.off_plumb(turned)
ok = upright is not None and upright < 1 and leaning is not None and 10 < leaning < 14 and facades.off_plumb(np.full((3, TALL, WIDE), 150, np.uint8)) is None
print(("ok   " if ok else "FAIL ") + f"windows stand plumb in a wall's picture ({upright}°), lean in one turned 12° ({leaning}°), and a bare wall cannot tell")
results.append(ok)
square = wall(BRICK)
for y in range(TALL // 6, TALL, TALL // 6):
    square[:, y:y + 2] = 40                       # courses and sills, level
corner = square.copy()
for k, y in enumerate(range(-TALL, TALL, TALL // 6)):
    cv2.line(corner[0], (WIDE // 3, y), (WIDE, y + WIDE // 4), 40, 2)   # the same lines on a wall seen at an angle
    cv2.line(corner[1], (WIDE // 3, y), (WIDE, y + WIDE // 4), 40, 2)
    cv2.line(corner[2], (WIDE // 3, y), (WIDE, y + WIDE // 4), 40, 2)
flat, other = facades.aslant(square), facades.aslant(corner)
ok = flat is not None and flat < 0.1 and other is not None and other > facades.LEVEL_ASLANT
print(("ok   " if ok else "FAIL ") + f"level lines run level on a wall ({flat}), and slant on one seen at an angle ({other})")
results.append(ok)
# An ordinary photo: a camera held level, looking north, with a lens that sees 45° to each side.
north = {"kind": "perspective", "focal": 0.5, "bend": [0.0, 0.0], "azimuth": 0.0,
         "held": cv2.Rodrigues(np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]))[0].ravel().tolist()}
u, v, inside = facades.in_frame(north, 0.0, np.array([0.0, 30.0, -30.0, 0.0, 60.0, 180.0]), np.array([0.0, 0.0, 0.0, 20.0, 0.0, 0.0]), 300, 400)
ok = (abs(u[0] - 200) <= 1 and abs(v[0] - 150) <= 1 and abs(u[1] - (200 + 200 * np.tan(np.radians(30)))) <= 1 and u[2] < 200
      and v[3] < 150 and inside[:4].all() and not inside[4] and not inside[5])
print(("ok   " if ok else "FAIL ") + "an ordinary photo shows what is ahead of it, right of it to the right, and nothing behind")
results.append(ok)
u, v, inside = facades.in_frame(north, 20.0, np.array([20.0]), np.array([0.0]), 300, 400)
ok = abs(u[0] - 200) <= 1 and inside[0]
print(("ok   " if ok else "FAIL ") + "turned 20° it looks 20° further round")
results.append(ok)
over = dict(north, held=cv2.Rodrigues(np.array([[-1.0, 0, 0], [0, 0, 1], [0, 1, 0]]))[0].ravel().tolist())
u, v, inside = facades.in_frame(over, 0.0, np.array([20.0, 0.0]), np.array([0.0, 20.0]), 300, 400)
ok = u[0] > 200 and v[1] < 150 and inside.all()
print(("ok   " if ok else "FAIL ") + "a camera held upside down has its picture turned upright")
results.append(ok)
image = np.zeros((300, 400, 3), np.uint8)
image[:, 200:] = 200
cut, shown = facades.straighten(image, np.array([0.0, 0.0]), 2.0, 0.0, 0.0, np.array([-5.0, 10.0]), np.array([5.0, 10.0]), 6.0, 0.0, 10, north, True)
ok = shown.all() and cut[:, :45].max() == 0 and cut[:, 55:].min() == 200
far, shown = facades.straighten(image, np.array([0.0, 0.0]), 2.0, 0.0, 0.0, np.array([-5.0, 10.0]), np.array([25.0, 10.0]), 6.0, 0.0, 10, north, True)
ok = ok and shown[:, :100].all() and not shown[:, -50:].any()
print(("ok   " if ok else "FAIL ") + "a wall in front of it is cut out left to right, and what is outside the frame is known")
results.append(ok)
# A vector tile with one feature: a square with corners at a quarter and three quarters of the picture.
def packed(values):
    out = bytearray()
    for value in values:
        while value > 127:
            out.append(value & 127 | 128)
            value >>= 7
        out.append(value)
    return bytes(out)


zigzag = lambda value: (value << 1) ^ (value >> 31)
steps = packed([9, zigzag(1024), zigzag(1024), 26, zigzag(2048), 0, 0, zigzag(2048), zigzag(-2048), 0, 15])
feature = b"\x18\x03" + b"\x22" + packed([len(steps)]) + steps
layer = b"\x0a\x01a" + b"\x12" + packed([len(feature)]) + feature + b"\x28" + packed([4096])
found = facades.outlines(b"\x1a" + packed([len(layer)]) + layer)
ok = len(found) == 1 and len(found[0]) == 1 and np.allclose(found[0][0], [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]])
print(("ok   " if ok else "FAIL ") + "the outline of a thing found in a photo is read from its vector tile")
results.append(ok)
print(f"{sum(results)} of {len(results)} ok")
raise SystemExit(0 if all(results) else 1)
