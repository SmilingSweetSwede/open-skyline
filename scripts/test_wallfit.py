#!/usr/bin/env python3
"""Checks of scripts/wallfit.py on made-up footprints."""
import numpy as np
import shapely
from shapely.geometry.polygon import orient

from wallfit import Walls, moved_ring


def ring(polygon):
    return shapely.get_coordinates(orient(polygon, 1.0).exterior)


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    return ok


def main():
    results = []
    square = shapely.box(0, 0, 10, 10)
    smaller = shapely.Polygon(moved_ring(ring(square), np.full(4, -1.0)))
    results.append(check("a square moved in by 1 m is 8 by 8",
                         abs(smaller.area - 64) < 1e-6 and np.allclose(smaller.bounds, (1, 1, 9, 9))))
    larger = shapely.Polygon(moved_ring(ring(square), np.full(4, 0.5)))
    results.append(check("moved out by 0.5 m it is 11 by 11", abs(larger.area - 121) < 1e-6))

    # Two houses in a row: the wall between them stays, the others move in.
    left, right = shapely.box(0, 0, 10, 10), shapely.box(10, 0, 20, 10)
    walls = Walls(np.array([left, right]), [], {"inset": 0.5, "share": 0.0})
    moved = shapely.Polygon(walls.ring(0, ring(left)))
    west, south, east, north = moved.bounds
    results.append(check("the shared wall stays, the others move in",
                         abs(east - 10) < 1e-6 and abs(west - 0.5) < 1e-6 and abs(south - 0.5) < 1e-6 and abs(north - 9.5) < 1e-6))

    # A measured wall moves by what was measured, the rest by the inset.
    measured = [{"building": 0, "start": [10, 0], "end": [10, 10], "out": -1.2, "points": 100}]
    walls = Walls(np.array([square]), measured, {"inset": 0.25, "share": 1.0, "limit": 1.0})
    moved = shapely.Polygon(walls.ring(0, ring(square)))
    west, south, east, north = moved.bounds
    results.append(check("a measured wall moves as measured, no further than the limit",
                         abs(east - 9.0) < 1e-6 and abs(west - 0.25) < 1e-6))

    walls = Walls(np.array([square]), measured, {"inset": 0.0, "share": 0.0})
    results.append(check("no settings, no move", np.allclose(walls.ring(0, ring(square)), ring(square))))
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
