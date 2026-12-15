#!/usr/bin/env python3
"""
Fetch CesiumJS for viewer/cesium.html, so the viewer need not get it from a
CDN each time it starts.

Takes the built library out of the package on npm and puts it in
viewer/cesium/ (not in git: 20 MB that are not ours). Without it the viewer
falls back to the CDN by itself.

CesiumJS is Apache-2.0; its licence file is kept beside it.

Usage, from the repository root:
  python3 scripts/fetch_cesium.py
"""
import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

VERSION = "1.148.1"   # the same as viewer/cesium.html falls back to
PACKAGE = f"https://registry.npmjs.org/cesium/-/cesium-{VERSION}.tgz"
BUILT = "package/Build/Cesium/"
TARGET = Path(__file__).resolve().parent.parent / "viewer" / "cesium"


def main():
    request = urllib.request.Request(PACKAGE, headers={"User-Agent": "open-skyline"})
    with urllib.request.urlopen(request, timeout=120) as response:
        package = response.read()
    if TARGET.exists():
        shutil.rmtree(TARGET)
    count = 0
    with tarfile.open(fileobj=io.BytesIO(package), mode="r:gz") as archive:
        for member in archive:
            keep = member.name.startswith(BUILT) or member.name == "package/LICENSE.md"
            if not keep or not member.isfile():
                continue
            # Only plain files, and only under viewer/cesium/, whatever the archive says.
            place = (TARGET / member.name.removeprefix(BUILT).removeprefix("package/")).resolve()
            if TARGET.resolve() not in place.parents:
                continue
            place.parent.mkdir(parents=True, exist_ok=True)
            place.write_bytes(archive.extractfile(member).read())
            count += 1
    size = sum(f.stat().st_size for f in TARGET.rglob("*") if f.is_file())
    print(f"CesiumJS {VERSION}: {count} files, {size / 1e6:.0f} MB, to viewer/cesium/")


if __name__ == "__main__":
    main()
