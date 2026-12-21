#!/usr/bin/env python3
"""
Make the model better on its own: try a setting, measure, keep it if the
model looks more like the street, try the next; stop when nothing helps.

The measure is scripts/score.py: from the spots held-out Mapillary photos
were taken, does the model show house where the photo shows house, and sky
where it shows sky? It is measured in every area of bench/params.json at
once, so a setting that helps one city only is not kept: the method is to
work anywhere.

  1. Each setting in KNOBS is moved one step up, and one step down.
  2. A step is kept only if the model and the photos agree better, by at
     least LEAST, and if that holds when the photos are drawn again at
     random a thousand times (one-sided, 95 %): a gain a few photos make is
     not a gain, and neither is one too small to see. An area
     that gets clearly worse stops it too.
  3. A kept step is taken again, the same way, until it no longer helps.
  4. When a whole round of the settings keeps nothing, the loop stops.

The settings are of three steps: how the trees in the laser's surface are
rounded (ground), where the walls stand (walls), and how roofs are fitted
to the laser (roofs). A roof setting is tried by fitting all roofs again
(scripts/roofshapes.py), a few minutes an area; the others in seconds.

Every step tried is a line in bench/loop.jsonl; the settings kept are in
bench/params.json, which scripts/roofshapes.py and mesh.py build by.

Usage, from the repository root (as scripts/score.py, with the token):
  docker run --rm -u $(id -u):$(id -g) -e MAPILLARY_TOKEN_FILE=/run/mly \\
      -v ~/.mapillary_token:/run/mly:ro -v "$PWD":/repo open-skyline python scripts/loop.py
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import roofplanes
import roofshapes
import surface
from score import Bench
from settings import PARAMS, load
from wallfit import DEFAULTS

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "out"
LOG = REPO / "bench" / "loop.jsonl"

# section, name, step, lowest, highest
KNOBS = [
    ("ground", "CROWN_TOP", 0.15, 0.2, 1.0),
    ("ground", "CROWN_FOOT", 0.15, 0.15, 1.0),
    ("ground", "CROWN", 2, 2, 10),
    ("ground", "LEAFY", 0.05, 0.05, 0.4),
    ("ground", "TREE_LOWEST", 1.0, 1.0, 5.0),
    ("walls", "inset", 0.25, -1.0, 2.0),
    ("walls", "share", 0.25, 0.0, 1.5),
    ("roofs", "PENALTY", 0.03, 0.01, 0.2),
    ("roofs", "FITS_SHARE", 0.05, 0.6, 0.95),
    ("roofs", "FITS_RMSE", 0.1, 0.1, 0.8),
    ("roofs", "ON_PLANE", 0.05, 0.1, 0.4),
    ("roofs", "MERGE_SPREAD", 0.05, 0.05, 0.3),
    ("roofs", "MERGE_APART", 0.05, 0.0, 0.3),
]
DRAWS = 1000          # times the photos are drawn again at random, to tell a gain from chance
SURE = 0.95           # how sure a gain must be
LEAST = 0.0005        # the least gain worth a change: a twentieth of a percent of the pixels


def written(section, name):
    """A setting's value as the scripts have it written, before anything is chosen."""
    if section == "walls":
        return DEFAULTS[name]
    if section == "ground":
        return getattr(surface, name)
    return getattr(roofshapes, name) if hasattr(roofshapes, name) else getattr(roofplanes, name)


def gain(before, after, seed=0):
    """
    How much better after agrees than before, over the photos both have, and
    the gains that a 1 - SURE and a SURE share of random draws of the photos stay above.
    """
    names = sorted(set(before) & set(after))
    b = np.array([before[n] for n in names], float)
    a = np.array([after[n] for n in names], float)
    weight = np.maximum(b[:, 1], 1)
    change = a[:, 0] / np.maximum(a[:, 1], 1) - b[:, 0] / weight
    whole = float((change * weight).sum() / weight.sum())
    draws = np.random.default_rng(seed).integers(0, len(names), (DRAWS, len(names)))
    drawn = (change[draws] * weight[draws]).sum(axis=1) / weight[draws].sum(axis=1)
    return whole, float(np.quantile(drawn, 1 - SURE)), float(np.quantile(drawn, SURE))


def fit_roofs(area, settings, target, log):
    """All roofs of an area fitted again with these roof settings, written to target."""
    trial = OUT / area / "params-trial.json"
    trial.write_text(json.dumps({"roofs": settings}))
    with open(log, "a") as out:
        subprocess.run([sys.executable, str(REPO / "scripts" / "roofshapes.py"), "--area", area,
                        "--params", str(trial), "--out", str(target)], check=True, stdout=out, stderr=subprocess.STDOUT)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--most", type=int, default=600, help="photos per area, at most")
    p.add_argument("--rounds", type=int, default=3, help="rounds of all the settings, at most")
    p.add_argument("--only", help="only the settings of this section: ground, walls or roofs")
    args = p.parse_args()
    params = load()
    areas = params["areas"]
    settings = {section: dict(params.get(section, {})) for section in ("ground", "walls", "roofs")}
    knobs = [k for k in KNOBS if not args.only or k[0] == args.only]
    benches = {name: Bench(name, area["bbox"], args.most) for name, area in areas.items()}
    roofs_now = {name: OUT / name / "roofs.json" for name in areas}

    def measure(trial, roofs_files):
        return {name: bench.measure({**trial, "roofs_file": roofs_files[name]}) for name, bench in benches.items()}

    def note(entry):
        with LOG.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def kept(result):
        return {a: {"agree": round(r["agree"], 5), **r["kinds"]} for a, r in result.items()}

    best = measure(settings, roofs_now)
    note({"time": time.strftime("%Y-%m-%d %H:%M"), "start": settings, **kept(best)})
    print("start: " + json.dumps(kept(best)), flush=True)
    for round_ in range(args.rounds):
        kept_now = 0
        for section, name, step, lowest, highest in knobs:
            for way in (+1, -1):
                moved = False
                while True:
                    value = round(settings[section].get(name, written(section, name)) + way * step, 3)
                    if not lowest <= value <= highest:
                        break
                    trial = json.loads(json.dumps(settings))
                    trial[section][name] = value
                    roofs_files = roofs_now
                    if section == "roofs":
                        roofs_files = {a: OUT / a / "roofs-trial.json" for a in areas}
                        for a in areas:
                            fit_roofs(a, trial["roofs"], roofs_files[a], OUT / a / "loop-roofs.log")
                    result = measure(trial, roofs_files)
                    before = {f"{a}/{n}": v for a, r in best.items() for n, v in r["each"].items()}
                    after = {f"{a}/{n}": v for a, r in result.items() for n, v in r["each"].items()}
                    whole, low, _ = gain(before, after)
                    worse = [a for a in benches if gain(best[a]["each"], result[a]["each"])[2] < 0]
                    keep = low > 0 and whole >= LEAST and not worse
                    note({"time": time.strftime("%Y-%m-%d %H:%M"), "round": round_, "try": f"{section}.{name}={value}",
                          "gain": round(whole, 5), "sure_above": round(low, 5), "worse_in": worse, "kept": keep, **kept(result)})
                    print(f"{section}.{name} = {value}: {whole:+.5f} (sure above {low:+.5f})"
                          f"{', worse in ' + ', '.join(worse) if worse else ''} -> {'kept' if keep else 'not kept'}", flush=True)
                    if not keep:
                        break
                    settings, best, kept_now, moved = trial, result, kept_now + 1, True
                    if section == "roofs":
                        for a in areas:
                            shutil.copy(roofs_files[a], roofs_now[a])
                    params.update(settings)
                    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
                if moved:
                    break   # this way helped: the other way need not be tried
        if not kept_now:
            print(f"round {round_ + 1}: nothing helped, done", flush=True)
            break
    print("kept: " + json.dumps(settings) + "; " + json.dumps(kept(best)), flush=True)


if __name__ == "__main__":
    main()
