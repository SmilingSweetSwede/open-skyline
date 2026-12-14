#!/usr/bin/env python3
"""
Fetch the free Lantmäteriet source data for a 3D city view of one area:
building footprints, laser points, the ground model and the newest orthophoto.

The 3D view is houses as blocks
with a measured height, standing on the ground model, with the aerial photo
draped over the ground. That takes four products, all found through
Lantmäteriet's STAC catalogues:

  buildings  Byggnad Nedladdning, vektor   stac-vektor / byggnader
  laser      Laserdata Nedladdning, skog   stac-hojd   / dsm-skoglig-copc
  ground     Markhöjdmodell Nedladdning    stac-hojd   / dtm-cog
  ortho      Ortofoto Nedladdning          stac-bild   / newest free orto-*

Searching the catalogues is open. Downloading a file needs a Geotorget
account that has ordered the product, sent as HTTP Basic: without it the file
server answers 401. The script asks for the account, or reads it from the
environment (LM_USER, LM_PASSWORD). It is never written anywhere.

Without --download the script only lists what it would fetch, with sizes.

The files land in data/<area>/, which is excluded from git: they are several
gigabytes, and anyone can fetch their own with this script. A
manifest.json next to them records what was fetched and from which survey, for
the attribution the licence asks for.

License: CC BY 4.0 for all four products (the licence field of each STAC
collection; for the laser data, Lantmäteriet's terms of 2026-05-20). Anything
published from them must name the product, "©Lantmäteriet", that it has been
processed, and the licence.

Usage:
  python3 scripts/fetch_sweden.py                       # list, Uppsala
  python3 scripts/fetch_sweden.py --download            # asks for the account
  python3 scripts/fetch_sweden.py --area goteborg --only laser ground
  python3 scripts/fetch_sweden.py --area x --bbox 17.60,59.84,17.68,59.88
"""
import argparse
import base64
import getpass
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "data"
API = "https://api.lantmateriet.se"

# West, south, east, north in WGS84. Uppsala is the city centre, about
# 4.5 x 4.5 km: nine laser tiles. Gothenburg is a 2.5 km square of the
# city centre.
AREAS = {
    "uppsala": (17.60, 59.84, 17.68, 59.88),
    "goteborg": (11.89512, 57.68162, 11.9389, 57.70506),
}

DATASETS = {
    "buildings": ("stac-vektor", "byggnader"),
    "laser": ("stac-hojd", "dsm-skoglig-copc"),
    "ground": ("stac-hojd", "dtm-cog"),
    "ortho": ("stac-bild", None),  # the collection is chosen per area, see ortho()
}

FREE = "CC-BY-4.0"
TIMEOUT = 60
RETRIES = 5
CHUNK = 1 << 20


def get_json(url):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.load(r)


def search(service, bbox, collection=None):
    """All items that touch the box, following the catalogue's own paging."""
    query = {"bbox": ",".join(str(v) for v in bbox), "limit": 500}
    if collection:
        query["collections"] = collection
    url = f"{API}/{service}/v1/search?{urllib.parse.urlencode(query)}"
    items = []
    while url:
        page = get_json(url)
        items += page.get("features", [])
        url = next((l["href"] for l in page.get("links", []) if l.get("rel") == "next"), None)
    return items


def when(item):
    return item["properties"].get("datetime") or item["properties"].get("start_datetime") or ""


def laser(items):
    """One file per tile: the 2.5 km tile of the newest scan.

    The catalogue can list the same scan twice, as 2.5 km tiles and as older
    10 km tiles, and reading both doubles the points. A tile can also have been
    scanned more than once over the years. The id ends in the tile, e.g.
    21c037-66350_6450_25, where 25 is the tile size in hundreds of metres.
    """
    small = [i for i in items if i["id"].endswith("_25")]
    newest = {}
    for item in small or items:
        tile = item["id"].split("-", 1)[-1]
        if tile not in newest or when(item) > when(newest[tile]):
            newest[tile] = item
    return sorted(newest.values(), key=lambda i: i["id"])


def ortho(items, service):
    """The newest ordinary orthophoto that is free to use.

    stac-bild holds one collection per survey area and year (orto-o2-2025),
    historical ones, and the true orthophoto (orto-dsm-cog), which is a paid
    product. Only yearly collections whose licence is CC BY 4.0 are considered,
    and of those the one flown last.
    """
    yearly = {}
    for item in items:
        col = item.get("collection", "")
        if re.fullmatch(r"orto-[a-z0-9]+-\d{4}", col) and "historiska" not in col:
            yearly.setdefault(col, []).append(item)
    for col in sorted(yearly, key=lambda c: max(when(i) for i in yearly[c]), reverse=True):
        if get_json(f"{API}/{service}/v1/collections/{col}").get("license") == FREE:
            return sorted(yearly[col], key=lambda i: i["id"])
    return []


def find(name, bbox):
    service, collection = DATASETS[name]
    items = search(service, bbox, collection)
    if name == "laser":
        return laser(items)
    if name == "ortho":
        return ortho(items, service)
    return sorted(items, key=lambda i: i["id"])


def asset(item):
    data = item["assets"]["data"]
    return data["href"], data.get("file:size")


def credentials():
    user, password = os.environ.get("LM_USER"), os.environ.get("LM_PASSWORD")
    if (not user or not password) and sys.stdin.isatty():
        # Asking keeps the password out of the shell history and away from the
        # shell's own reading of characters like $ and !.
        user = user or input("Geotorget system account: ").strip()
        password = password or getpass.getpass("Password: ")
    if not user or not password:
        sys.exit("Set LM_USER and LM_PASSWORD (the Geotorget account) to download.")
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


def download(url, size, dest, auth):
    """Fetch one file. A file already there at the catalogue's size is kept.

    The files are large and the connection can drop for a moment, so a network
    error is retried a few times before the script gives up. Running the script
    again continues with the files that are missing.
    """
    if dest.exists() and (size is None or dest.stat().st_size == size):
        return "kept"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"Authorization": auth})
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r, open(part, "wb") as f:
                while chunk := r.read(CHUNK):
                    f.write(chunk)
            if size is None or part.stat().st_size == size:
                break
            problem = f"got {part.stat().st_size} of {size} bytes"
        except urllib.error.HTTPError as e:
            part.unlink(missing_ok=True)
            if e.code == 401:
                sys.exit("401: Lantmäteriet did not accept LM_USER and LM_PASSWORD.")
            if e.code == 403:
                sys.exit(
                    f"403 for {url}: the login worked but this account may not fetch the file. "
                    "LM_USER must be the system account that holds the permission in Geotorget "
                    "(listed under Behörigheter, Konto), not a personal login, and a new "
                    "permission can take a while to start working."
                )
            if e.code < 500:
                raise
            problem = f"HTTP {e.code}"
        except OSError as e:  # no network, a reset connection, a timeout
            problem = str(getattr(e, "reason", e))
        part.unlink(missing_ok=True)
        if attempt == RETRIES:
            sys.exit(f"{dest.name}: gave up after {RETRIES} tries ({problem}). Run again to continue.")
        wait = 15 * attempt
        print(f"  {dest.name}: {problem}, trying again in {wait} s", flush=True)
        time.sleep(wait)
    part.replace(dest)
    return "fetched"


def megabytes(n):
    return f"{n / 1e6:7.0f} MB" if n is not None else "      ? MB"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--area", default="uppsala", help="name of the area, also the folder name")
    p.add_argument("--bbox", help="west,south,east,north in WGS84, for an area not built in")
    p.add_argument("--only", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--download", action="store_true", help="fetch the files, not just list them")
    args = p.parse_args()

    if args.bbox:
        bbox = tuple(float(v) for v in args.bbox.split(","))
        if len(bbox) != 4:
            sys.exit("--bbox takes four numbers: west,south,east,north")
    elif args.area in AREAS:
        bbox = AREAS[args.area]
    else:
        sys.exit(f"Unknown area {args.area}: give --bbox, or one of {', '.join(AREAS)}.")

    auth = credentials() if args.download else None
    folder = OUT / args.area
    manifest = {"area": args.area, "bbox": bbox, "license": FREE, "datasets": {}}
    total = 0

    for name in args.only:
        items = find(name, bbox)
        if not items:
            print(f"{name}: nothing found for this area")
            continue
        entries = []
        print(f"{name}: {len(items)} files from {items[0].get('collection')}")
        for item in items:
            url, size = asset(item)
            dest = folder / name / url.rsplit("/", 1)[-1]
            state = download(url, size, dest, auth) if args.download else "listed"
            total += size or 0
            print(f"  {megabytes(size)}  {state:7}  {dest.name}  ({when(item)[:10]})")
            entries.append({
                "id": item["id"],
                "collection": item.get("collection"),
                "datetime": when(item),
                "file": str(dest.relative_to(folder)),
                "size": size,
                "href": url,
            })
        manifest["datasets"][name] = entries

    print(f"total: {megabytes(total).strip()}")
    if args.download:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {folder.relative_to(REPO)}/manifest.json")
    else:
        print("listed only: run again with --download and LM_USER, LM_PASSWORD set to fetch")


if __name__ == "__main__":
    main()
