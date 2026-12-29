#!/usr/bin/env python3
"""
List the areas that are published, for viewer/globe.html.

Reads viewer/areas.src.json (which areas are shown, and their names) and each
area's out/<area>/tiles3d/tileset.json, and writes viewer/areas.json: where
the area lies, the outline of what is built, where its 3D Tiles and aerial
photo are, and whose data it is made of. The globe marks each area from far
away with the outline and the name, and loads the model when the camera is
near.

The outline is that of the model's finest squares, not its bounding box: the
globe's own terrain is cut away inside it, so that the model's ground and the
globe's do not lie in each other.

Usage, from the repository root (pyproj is in the Docker image):
  docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/areas.py
"""
import json
from pathlib import Path

from pyproj import Transformer

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "out"
SOURCE = REPO / "viewer" / "areas.src.json"
TARGET = REPO / "viewer" / "areas.json"

COARSEST = 4096      # metres: the side of a square in tiles3d/0/, halved per level (scripts/mesh.py)
UNIT = 128           # metres: the finest square mesh.py can build


def leaves(node, found):
    """The squares nothing finer replaces: (level, west, south) from each one's file name."""
    children = node.get("children", [])
    if not children and "content" in node:
        level, name = node["content"]["uri"].split("/")
        west, south = name.removesuffix(".glb").split("_")
        found.append((int(level), int(west), int(south)))
    for child in children:
        leaves(child, found)
    return found


def outline(squares):
    """The rings around the squares, in the squares' own metres. Largest first."""
    # Every square as cells of UNIT; an edge two cells share is inside, and drops out.
    edges = {}
    for level, west, south in squares:
        side = COARSEST >> level
        for x in range(west, west + side, UNIT):
            for y in range(south, south + side, UNIT):
                corners = [(x, y), (x + UNIT, y), (x + UNIT, y + UNIT), (x, y + UNIT)]
                for a, b in zip(corners, corners[1:] + corners[:1]):
                    if (b, a) in edges:
                        del edges[(b, a)]
                    else:
                        edges[(a, b)] = True
    after = {}
    for a, b in edges:
        after.setdefault(a, []).append(b)
    rings = []
    while after:
        start = next(iter(after))
        ring, at = [start], start
        while True:
            nexts = after[at]
            to = nexts.pop()
            if not nexts:
                del after[at]
            if to == start:
                break
            ring.append(to)
            at = to
        # Keep the corners only.
        kept = [p for before, p, behind in zip(ring[-1:] + ring[:-1], ring, ring[1:] + ring[:1])
                if (p[0] - before[0]) * (behind[1] - p[1]) != (p[1] - before[1]) * (behind[0] - p[0])]
        rings.append(kept)

    def size(ring):
        return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:] + ring[:1]))) / 2
    return sorted(rings, key=size, reverse=True)


def main():
    areas = []
    for wanted in json.loads(SOURCE.read_text()):
        name = wanted["id"]
        tiles = OUT / name / "tiles3d" / "tileset.json"
        if not tiles.exists():
            print(f"{name}: no out/{name}/tiles3d/tileset.json, left out")
            continue
        tileset = json.loads(tiles.read_text())
        squares = leaves(tileset["root"], [])
        rings = outline(squares)
        # The squares' metres are those of the area's source data, named in the list.
        to_degrees = Transformer.from_crs(wanted.get("crs", "EPSG:3006"), "EPSG:4326", always_xy=True)
        ring = [[round(v, 6) for v in to_degrees.transform(x, y)] for x, y in rings[0]]
        lons, lats = [p[0] for p in ring], [p[1] for p in ring]
        box = tileset["root"]["boundingVolume"]["box"]
        area = {
            "id": name,
            "label": wanted["label"],
            "centre": [round((min(lons) + max(lons)) / 2, 6), round((min(lats) + max(lats)) / 2, 6)],
            # Metres above sea level: the model's lowest and highest point.
            "heights": [round(box[2] - box[11]), round(box[2] + box[11])],
            "outline": ring,
            "tileset": f"out/{name}/tiles3d/tileset.json",
            "copyright": tileset["asset"].get("copyright", ""),
            # Changes when the model is rebuilt: the viewer asks for the files
            # with it, so a browser may keep them for good.
            "build": int(tiles.stat().st_mtime),
        }
        photo = OUT / name / "ortho" / "tiles.json"
        if wanted.get("ortho") and photo.exists():
            info = json.loads(photo.read_text())
            area["ortho"] = {
                "tiles": f"out/{name}/ortho/{info['tiles']}",
                "tileSize": info["tileSize"],
                "minzoom": info["minzoom"],
                "maxzoom": info["maxzoom"],
                "bounds": info["bounds"],
                "attribution": info["attribution"],
                "build": int(photo.stat().st_mtime),
            }
        areas.append(area)
        km2 = sum((COARSEST >> level) ** 2 for level, _, _ in squares) / 1e6
        print(f"{name}: {len(squares)} squares, {km2:.1f} km², outline of {len(ring)} corners"
              + (f", {len(rings) - 1} more rings left out" if len(rings) > 1 else ""))
    TARGET.write_text(json.dumps(areas, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {TARGET.relative_to(REPO)}")


if __name__ == "__main__":
    main()
