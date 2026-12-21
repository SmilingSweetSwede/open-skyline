#!/usr/bin/env python3
"""Mapillary's reading of each street-test photo (building, sky, tree, ground), undistorted as the photo is: runNN/NNNN.kinds.png, for streetcloud.py paint. Run in the open-skyline image with the token file mounted read-only."""
import sys, json, glob, numpy as np, cv2
from pathlib import Path
sys.path.insert(0, "/repo/scripts")
from facades import mapillary_photos, mapillary_token
from score import kinds_seen
token = mapillary_token()
photos = {q["id"]: q for q in mapillary_photos([11.900, 57.686, 11.934, 57.701], None, token)}
cache = Path("/repo/data/goteborg/panoramax")
done = missing = 0
for vf in sorted(glob.glob("/repo/data/goteborg/streets/*/run*/views.json")):
    run = Path(vf).parent
    for v in json.load(open(vf))["views"]:
        out = run / (v["file"][:4] + ".kinds.png")
        if out.exists():
            continue
        q = photos.get(v["id"])
        seen = kinds_seen(q, cache, token) if q else None
        if seen is None:
            missing += 1
            continue
        lens = np.array(v["lens"])
        W, H = int(lens[0, 2] * 2), int(lens[1, 2] * 2)
        big = cv2.resize(seen, (W, H), interpolation=cv2.INTER_NEAREST)
        bend = np.array([*q["lens"]["bend"], 0, 0.0])
        mx, my = cv2.initUndistortRectifyMap(lens, bend, None, lens, (W, H), cv2.CV_32FC1)
        cv2.imwrite(str(out), cv2.remap(big, mx, my, cv2.INTER_NEAREST))
        done += 1
print("kinds written", done, "without", missing)
