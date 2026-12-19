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

Every step tried is a line in bench/loop.jsonl; the settings kept are in
bench/params.json, which scripts/mesh.py builds the model by.

Usage, from the repository root (as scripts/score.py, with the token):
  docker run --rm -u $(id -u):$(id -g) -e MAPILLARY_TOKEN_FILE=/run/mly \\
      -v ~/.mapillary_token:/run/mly:ro -v "$PWD":/repo open-skyline python scripts/loop.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from score import Bench
from wallfit import DEFAULTS, PARAMS

REPO = Path(__file__).resolve().parent.parent
LOG = REPO / "bench" / "loop.jsonl"

# section, name, step, lowest, highest
KNOBS = [
    ("walls", "inset", 0.25, -1.0, 2.0),
    ("walls", "share", 0.25, 0.0, 1.5),
    ("walls", "limit", 0.5, 0.5, 3.0),
]
DRAWS = 1000          # times the photos are drawn again at random, to tell a gain from chance
SURE = 0.95           # how sure a gain must be
LEAST = 0.0005        # the least gain worth a change: a twentieth of a percent of the pixels


def gain(before, after, seed=0):
    """
    How much better after agrees than before, over the photos both have, and
    the gain that a 1 - SURE share of random draws of the photos stays above.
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


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--most", type=int, default=600, help="photos per area, at most")
    p.add_argument("--rounds", type=int, default=10, help="rounds of all the settings, at most")
    args = p.parse_args()
    params = json.loads(PARAMS.read_text())
    settings = {"walls": dict(DEFAULTS, **params.get("walls", {}))}
    benches = {name: Bench(name, area["bbox"], args.most) for name, area in params["areas"].items()}

    def measure(trial):
        return {name: bench.measure(trial["walls"]) for name, bench in benches.items()}

    def note(entry):
        with LOG.open("a") as f:
            f.write(json.dumps(entry) + "\n")

    best = measure(settings)
    note({"time": time.strftime("%Y-%m-%d %H:%M"), "start": settings,
          **{name: round(r["agree"], 5) for name, r in best.items()}})
    print("start: " + ", ".join(f"{name} {r['agree']:.4f}" for name, r in best.items()), flush=True)
    for round_ in range(args.rounds):
        kept = 0
        for section, name, step, lowest, highest in KNOBS:
            for way in (+1, -1):
                moved = False
                while True:
                    value = round(settings[section][name] + way * step, 3)
                    if not lowest <= value <= highest:
                        break
                    trial = json.loads(json.dumps(settings))
                    trial[section][name] = value
                    result = measure(trial)
                    before = {f"{a}/{n}": v for a, r in best.items() for n, v in r["each"].items()}
                    after = {f"{a}/{n}": v for a, r in result.items() for n, v in r["each"].items()}
                    whole, low, _ = gain(before, after)
                    worse = [a for a in benches if gain(best[a]["each"], result[a]["each"])[2] < 0]
                    keep = low > 0 and whole >= LEAST and not worse
                    note({"time": time.strftime("%Y-%m-%d %H:%M"), "round": round_, "try": f"{section}.{name}={value}",
                          "gain": round(whole, 5), "sure_above": round(low, 5), "worse_in": worse, "kept": keep,
                          **{a: round(r["agree"], 5) for a, r in result.items()}})
                    print(f"{section}.{name} = {value}: {whole:+.5f} (sure above {low:+.5f})"
                          f"{', worse in ' + ', '.join(worse) if worse else ''} -> {'kept' if keep else 'not kept'}", flush=True)
                    if not keep:
                        break
                    settings, best, kept, moved = trial, result, kept + 1, True
                    params["walls"] = settings["walls"]
                    PARAMS.write_text(json.dumps(params, indent=2) + "\n")
                if moved:
                    break   # this way helped: the other way need not be tried
        if not kept:
            print(f"round {round_ + 1}: nothing helped, done", flush=True)
            break
    print("kept: " + json.dumps(settings) + "; " + ", ".join(f"{a} {r['agree']:.4f}" for a, r in best.items()), flush=True)


if __name__ == "__main__":
    main()
