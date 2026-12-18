#!/bin/bash
# Pictures of the model from the fixed views in bench/views.json, to compare
# one build with the next: the same places from the same angles every time.
# Each view names the area it is of.
#
#   scripts/shots.sh <label> [area]      -> out/<area>/bench/<label>/<view>.png
#
# Needs the viewer served on port 8765 (see the README) and a headless
# Chromium: the one Playwright installs, or CHROME=/path/to/chrome.
set -e
cd "$(dirname "$0")/.."
label=${1:?a label for this set of pictures}
area=${2:-uppsala}
chrome=${CHROME:-$(ls -d ~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell 2>/dev/null | tail -1)}
[ -x "$chrome" ] || { echo "No headless Chromium found: set CHROME."; exit 1; }
mkdir -p "out/$area/bench/$label"
python3 -c "
import json
for v in json.load(open('bench/views.json')):
    if v['area'] == '$area':
        print(v['name'], v['view'], v['at'])
" | while read -r name view at; do
    timeout 400 "$chrome" --no-sandbox --use-angle=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist \
        --window-size=1300,900 --virtual-time-budget=150000 --screenshot="out/$area/bench/$label/$name.png" \
        "http://127.0.0.1:8765/viewer/cesium.html?area=$area&view=$view&at=$at&sharp=1" >/dev/null 2>&1 || echo "no picture of $name"
    echo "$name"
done
