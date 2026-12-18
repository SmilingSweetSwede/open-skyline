#!/usr/bin/env python3
"""
A wall nobody has photographed, drawn: rows of windows on its house's colour.

Street-level photos reach a small part of a town's walls. The rest would
stand as blank boxes, and a town of blank boxes does not look like a town.
So a wall without a photo is drawn as most walls are built: storeys three
metres high, a window every few metres, the same on every floor. Nothing
of it is measured but the wall's length, its height and its house's
colour. It says "a house with windows", not what this house looks like,
and scripts/mesh.py counts such walls apart from the photographed ones.

Used by scripts/mesh.py; nothing to run here.
"""
import numpy as np

PIXELS = 6            # per metre: a window is a handful of pixels, enough from the air
STOREY = 3.0          # metres from floor to floor
BAY = 2.8             # metres from one window to the next, about
WINDOW = (1.1, 1.5)   # metres wide and high
SILL = 0.9            # metres from a floor up to its windows
LOWEST = 3.2          # metres: a lower wall has no windows drawn (a shed, a garage)
SHORTEST = 2.5        # metres: nor has a shorter one
GLASS = (52, 62, 78)  # a window from outside by day: dark, a little blue
FRAME = 1.18          # how much lighter than the wall a window's frame is
BASE = 0.86           # how much darker the foot of the wall is
BASE_HIGH = 0.5       # metres


def drawn(length, height, colour):
    """
    The picture of a wall so long and high (metres) in its house's colour:
    colours, rows, columns, top row first, PIXELS to the metre.
    """
    wide, tall = max(2, int(round(length * PIXELS))), max(2, int(round(height * PIXELS)))
    colour = np.array(colour, float)
    picture = np.empty((3, tall, wide), np.uint8)
    picture[:] = colour[:, None, None]
    foot = min(tall, int(round(BASE_HIGH * PIXELS)))
    picture[:, tall - foot:] = np.clip(colour * BASE, 0, 255)[:, None, None]
    storeys = int((height - 0.3) / STOREY)
    bays = int(round((length - 0.6) / BAY))
    if height < LOWEST or length < SHORTEST or storeys < 1 or bays < 1:
        return picture
    step = length / bays
    frame = np.clip(colour * FRAME, 0, 255)[:, None, None]
    for storey in range(storeys):
        low = storey * STOREY + SILL
        top, bottom = tall - int(round((low + WINDOW[1]) * PIXELS)), tall - int(round(low * PIXELS))
        if top < 1:
            break
        for bay in range(bays):
            left = int(round(((bay + 0.5) * step - WINDOW[0] / 2) * PIXELS))
            right = left + int(round(WINDOW[0] * PIXELS))
            picture[:, top - 1:bottom + 1, max(0, left - 1):right + 1] = frame
            picture[:, top:bottom, left:right] = np.array(GLASS, np.uint8)[:, None, None]
    return picture
