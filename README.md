# open-skyline

A 3D map of real cities that you can spin around in the browser, built only from open data. MIT-licensed code, no proprietary 3D tiles.

Sweden is the first country. The method works wherever a country publishes airborne lidar and building footprints.

## Method

A city is built in layers, each from a different open source:

| Layer | Source | How | Status |
| --- | --- | --- | --- |
| Ground | National terrain model | Served as terrain tiles by [Mapterhorn](https://mapterhorn.com) | Works |
| Buildings | Footprints + airborne lidar | One measured height per footprint, drawn as a block | Works |
| Ground image | Aerial orthophoto | Cut into map tiles and draped over the terrain | Works |
| Roof colours | Aerial orthophoto | Median colour of the photo inside each footprint, painted on top of the block | Works |
| Surface (alternative) | Airborne lidar, footprints if present | Highest laser point per square metre as terrain, photo draped over it. Footprints sharpen the walls | Works, walls steep but not straight |
| 3D model | Airborne lidar + footprints + orthophoto | A mesh with straight walls on the footprints, the photo on roofs and ground, as 3D Tiles for CesiumJS | Prototype |
| Facades | Street-level photos, for example [Panoramax](https://panoramax.fr) | Each wall of the 3D model looked up in the 360° photo that sees it best | First test, one street |

### Building heights from lidar

Open national lidar is sparse, typically one to two points per square metre. That is enough for a reliable height per house, not for the shape of its roof. So each footprint gets one number:

1. Shrink the footprint by 0.5 m, to leave out points on walls, neighbouring roofs and trees at the eaves.
2. Keep the lidar points inside it, minus noise, ground and water, and only the last return of each pulse. A pulse through an overhanging tree ends on the roof.
3. Subtract the terrain model from each point to get its height above ground.
4. Take the 70th percentile: above the eaves, below chimneys and masts. The Dutch [3DBAG](https://3dbag.nl) uses the same convention.

A building with fewer than five roof points (newer than the scan, or very small) gets a typical height and `"measured": false`.

Central Uppsala: 23,718 of 28,417 buildings measured, in under a minute. The cathedral towers come out at 100 m and the nave at 29 m.

### Roof colours from the orthophoto

Blocks of one colour look pasted onto an aerial photo. The photo already shows every roof from above, so each building gets the median colour of the photo's pixels inside its footprint, shrunk by a metre to stay clear of the eaves. The viewer paints only the top of the block in that colour and leaves the walls plain.

The orthophoto is corrected for the ground, not for buildings, so a tall building leans in the picture and its roof lies beside its footprint. A high-rise can get the wrong colour. (The 3D model below corrects for this, see *A roof's own picture*; this one colour does not yet.)

### The surface model, without footprints

The same scan can be used without any footprints: every square metre gets the height of the highest thing the laser hit, and that surface is shown as terrain under the aerial photo. Houses, trees and bridges all appear at once, roofs with their real shape and their real picture.

The price is walls. A height map holds one height per spot, so a house becomes a steep hill with the photo smeared down its sides, and trees become spikes. Open the viewer with `?surface=1` to compare it with the blocks.

Footprints help where they exist. `surface.py` then sharpens the surface along every footprint: roof height right up to its edge, ground right outside, on a grid of half a metre. No building is added, the ground gets a cliff where the wall stands. The cliff is only as steep as the map's terrain grid allows, about two metres wide at zoom 16 and half a metre at zoom 18, and walls that run diagonally get a sawtooth edge. `--no-footprints` gives the laser alone.

### A real 3D model, as 3D Tiles

A map engine's terrain cannot stand a wall straight. A mesh of triangles can. `scripts/mesh.py` builds one from the same sources: the ground and trees as a grid over the surface model, each roof in the shape fitted to the laser points inside its footprint (see below), and a straight wall along every footprint edge. The photo is laid on ground and roofs. No source here sees the walls from the air: a wall gets its picture from a street-level photo where there is one (see below), and is otherwise drawn, rows of windows on its house's colour.

The result is [3D Tiles](https://www.ogc.org/standards/3dtiles/), the open standard for large 3D models: squares of 4096 down to 256 m at five levels of detail, each one glTF file. `--levels 6` adds a sharper sixth. The two coarsest levels are a whole town in 150 kB, so a viewer has something to show within a second. `viewer/cesium.html` shows it with [CesiumJS](https://cesium.com/platform/cesiumjs/) (Apache 2.0), without a Cesium ion account. The same files can be shown with deck.gl or three.js.

Six square kilometres of central Uppsala: 102 squares in 40 seconds, 81 MB. Positions are stored as 16-bit steps, with no further compression yet. Trees are rounded: where the laser went on through what it hit there is foliage, and what stands there is closed to one crown, lowered towards its edge. They are still cones more than trees.

### Roof shapes

Roofs are built of flat planes that meet in straight lines. Laser heights taken cell by cell give lumpy roofs with ragged edges instead, so `scripts/roofshapes.py` fits a simple shape to each building and the model is built from the shape.

| Shape | Numbers fitted |
|---|---|
| Flat | height |
| Gable | eaves height, slope |
| Hip | eaves height, slope |
| Shed | height, slope in two directions |
| Mansard | eaves height, lower slope, where it breaks, upper slope |
| Levels | one height per flat part, for roofs that fit none of the above |
| Planes | the roof cut into the flat planes the laser shows, for what no shape above fits |
| Spires | a pyramid or cone on top of any of the above, see below |
| Walls and blocks | what stands on any of the above: buttresses, chimneys, housings, see below |

1. Take the laser points inside the footprint, shrunk by 0.5 m, without ground, water and noise.
2. A sloped roof's height at a spot is its eaves height plus slope times the distance in from the walls: from every wall for a hip, from the long walls only for a gable. That follows the outline as it is, so an L or a T gets its valleys and ridges without being cut into parts.
3. Fit each shape, leaving out the points furthest off (trees over the roof, chimneys, dormers), and fit once more.
4. Keep the simplest shape that fits: each extra number costs 5 cm of fit.
5. Snap a slope within 2° of 14°, 22°, 27°, 38° or 45° to it.

Every roof is stored in `out/<area>/roofs.json` with its shape, numbers, fit (RMSE in metres), a confidence from 0 to 1 and what was assumed. With too few points the roof becomes a gable at 27° and is marked as a guess. `scripts/test_roofshapes.py` checks the fitting on made-up roofs with noise, gaps and a tree.

All of Uppsala's 28,417 buildings in 20 seconds: 53 % gable, 23 % flat, 14 % hip, 8 % shed, 2 % levels, 0.2 % mansard. A third are guesses, nearly all of them sheds and garages too small for two laser points per square metre.

A cathedral, a block with wings at different heights or a roof with towers fits no one shape: it becomes a box. Where the best shape leaves more than 15 % of the cells over half a metre off, or the rest more than 30 cm off on average, `scripts/roofplanes.py` cuts the roof into planes instead:

1. Read the laser points one by one, not cell by cell: on a steep roof a cell's corner is a metre higher than its middle.
2. Grow planes from the flattest spots: a neighbouring point joins while it lies within 20 cm of the plane and faces the same way. Join neighbouring planes that are one.
3. A cluster of points on no plane that stands well above the planes around it, a tower top, becomes a flat part at its height.
4. Share the footprint out among the planes in cells of half a metre. Where two planes cross near where they touch, the line between them is where they cross: a straight, sharp ridge, hip or valley. Where one stands above the other, the roof drops like a wall along a straight line between them.
5. Keep the planes only if they explain clearly more of the cells than the shape did.

Central Uppsala: 4,462 parts of buildings are tried, 3,904 get planes, in about five minutes more. Uppsala Cathedral goes from two flat levels to 42 planes: the nave's steep gable, the transept crossing it, the lower aisles and the choir. The 3D Tiles grow by about a third. `scripts/test_roofplanes.py` checks it on a made-up church. `--no-planes` leaves it, the spires and what stands on roofs out.

### Spires

A spire is too thin for any roof plane: the scan has only a handful of points on it. They show its shape all the same, since the higher they lie, the closer they are to its axis. `scripts/roofspires.py` finds spires by that alone, wherever they stand, on a tower or on a roof:

1. Start at the highest point, and lower a level a metre at a time, keeping the points above it that hang together seen from above.
2. A spire's points spread out in step with the depth. Where they spread out at once, or many appear at one height (a tower top, a roof), is its foot.
3. Fit a pyramid of eight sides, or of four or a cone where they fit clearly better: the distance from the axis falls in a straight line from foot to tip. The scan seldom hits a needle's very tip, so the tip is where the sides meet, followed up, but at most a quarter of the height above the highest point. The scan often sees a spire from one side only, and its axis is then not the middle of its points: it is put under the highest points instead, where the pyramid then fits clearly better.
4. Keep it if it is a needle, not a tree or a block: at least 5 m tall and 2.5 times as tall as it is half wide, at most twice as tall as what it stands on, its points mostly single returns, and nothing as high just outside the footprint, where a tree's crown would spread.

The roof under a spire is fitted to what is left, or is flat at the spire's foot where the spire covers most of it, as on a tower. The aerial photo sees a spire from above and smears down its sides, so spires are drawn in the roof's colour, shaded.

Central Uppsala: 29 spires on 28 buildings. Uppsala Cathedral's west towers get eight-sided spires on their middles, ending 107 and 120 m above the ground (built: 118.7 m; the scan stops 12 m short of the tips, and on the north tower hits what seems to be scaffolding), and the spire over the crossing is found too. `scripts/test_roofspires.py` checks a spire on a tower, one on a ridge, and that a tree over a shed is not one.

### What stands on a roof

A roof fitted as a few planes is bare. Real roofs carry things too small for a plane of their own: the flying buttresses that cross a church's aisle roofs, chimneys, ventilation housings, lanterns. `scripts/roofdetails.py` finds them on the finished roof:

1. Take the laser points that are a pulse's first return and lie more than 0.7 m over the roof as fitted. Drop those the roof itself reaches within 1.5 m: where a roof steps, the line is only known to about a metre.
2. Look for rows first, along and across the building: a thin row at least 2.5 m long is a wall. Its top is a straight line fitted to its points, so a buttress may rise along its length. The scan's lines lie two metres apart, so a wall's points may too.
3. What is in no row, in clumps up to 3.5 m wide, are blocks with a flat top. Whether a slender one ends in a point the scan cannot tell, and laid on the aerial photo nearly all of them are chimneys.
4. Keep each only if it is no tree and the roof round it is fitted well: its points mostly single returns, and most roof points beside it on the roof as fitted.

They are looked for a metre in from the walls, since at the edge a taller neighbour's wall shows, and not on spires. They are drawn in the colour of the house's walls where a photo has shown it, else in the roof's.

Central Uppsala: 7,505 walls and blocks on 3,215 roofs, in about a minute more. Uppsala Cathedral gets its 14 flying buttresses over the aisles, and three on the choir. Laid on the aerial photo, the blocks found on ordinary houses are their chimneys, and on a store's flat roof its ventilation hoods, one by one. `scripts/test_roofdetails.py` checks buttresses and a chimney on a made-up roof, and that a step in the roof and a tree are left alone.

Not found this way: what is smaller than about a square metre, and what the scan cannot tell from the roof beside it. The corner turrets of the cathedral's towers have two to six points each, all on one side, and lie on the spire's own outline: the scan cannot show them. Street-level photos could.

Not done: arched roofs, domes, overhangs, and the orthophoto as a second opinion on where ridges run.

### A roof's own picture

The orthophoto is laid right on the ground, not on the roofs. Each of the photos it is pieced together from saw a house a little from one side, so its roof lies beside its footprint in the picture: further the taller the house, the same way for all houses near each other, and another way under the next photo. Painted straight down, a roof gets part of a wall or of the street, and part of the roof lies on the ground beside the house.

`scripts/lean.py` measures that lean, in metres per metre of height. It moves each taller house's outline about over the photo and notes where the photo changes most across it: the roof's edge. One house says little, since a shadow fits as well. Its lean is believed only where the houses round it, their fits added together, say the same. Every building then takes the typical lean of the believed houses within 150 m, or none where they are too few or disagree: a roof left where it was is better than one moved wrong.

`scripts/mesh.py` then takes each roof corner's picture from where the photo shows it, and for the ground uses a copy of the photo in which every house lying on the ground is drawn over with the ground around it.

Central Uppsala: 5,752 houses measured, 1,537 believed, 13,607 of 28,417 buildings get a lean, typically 0.22 m per metre and at most 0.48, in under half a minute. A 15 m house is typically shown 3 m from its footprint.

### Facades from street-level photos

Aerial data sees roofs, not walls. Street-level photos see walls, not roofs. Panoramax is an open, federated archive of such photos, often 360° sequences, and Uppsala alone has over 100,000 of them.

The 3D model already knows where every wall stands, so the photos only have to supply the picture. `scripts/facades.py` cuts each wall into pieces, picks for each the photo that sees it best (close, straight in front, nothing between the camera and the piece from one end to the other), and looks every point of the wall up in that 360° picture by its compass bearing and its angle above the horizon.

A photo's position and direction come from a phone-grade GPS and compass, and a few metres off puts the house next door on the wall. So the photos are first fitted to the model by their skylines: where the sky ends in a picture is compared with the skyline the surface model shows from the same spot. The photos of one ride are fitted together, since they are wrong in the same way: one shift along the ride, one sideways and one turn for all of them, and then a small correction per photo that it shares with its neighbours.

Better still, `scripts/match_photos.py` matches the photos to each other with COLMAP (structure from motion): it finds the same corners and windows in neighbouring photos and works out where each photo was taken and which way it faced, to within centimetres of the others. The ride is then laid on its GPS track standing upright, and fitted to the skylines as one stiff piece. COLMAP may split a ride into pieces it cannot join; each piece is fitted on its own. On the test ride: 69 of 74 photos in four pieces, typically 1–2 m from their GPS, leaning under 0.6°, all four pieces 5–9 m west of the GPS track, CPU only, about 11 minutes.

Photos that were not matched are fitted once more per wall, to that wall: moved and turned together until the roofline they show against the sky, trees left out, lies where the surface model has the wall's eaves and corners. Without either a picture sits a few metres off, and shows the sky or the house next door at a corner.

The pictures are painted straight onto the model's own walls by `scripts/mesh.py`, so a facade is the surface of the house, not a sign hung in front of it. The house's other walls take the typical colour of its photographed ones. A wall is shown from one photo as far as possible, because every change of photo along a wall is a seam that never quite joins. Where the model's wall reaches above the real eaves the photo shows sky, and the picture is cut there.

The pictures are made at 12 pixels per metre of wall, cut from the photo at full size where `scripts/match_photos.py` has fetched it, read twice as fine and evened out. The finest level of the model shows them whole, the level above at a third, the rest at a sixth. Central Uppsala: 777 walls with a picture, 38 MB, in half an hour.

Mapillary's 360° photos are used too where there is a key to its catalogue (a free account's token, in `~/.mapillary_token` or the file `MAPILLARY_TOKEN_FILE` names), with the places Mapillary has worked out for them. Central Göteborg has no Panoramax photo and 1,410 of Mapillary's: 191 walls get a picture. Mapillary's ordinary photos, from phones and dashboard cameras, are used as well, by the lens and the camera's attitude that Mapillary has worked out for each; they see less of a wall than a 360° photo, which is tried first. Two checks keep wrong pictures off the walls: upright lines must stand plumb in a wall's picture, and where Mapillary's own reading of a photo has road, car or dashboard instead of house, the wall stays without a picture. `scripts/wallcheck.py` uses Mapillary's point clouds of 360° rides to check where the walls stand: it changes nothing in the model, and writes how far each measured facade lies from its footprint to `out/<area>/wallcheck.json`. One Mapillary photo in five is never used for a facade: it is kept to measure the model by (below).

Not every picture is of its wall. A photo placed a few metres wrong looks down the street, past a corner, or over a house lower than the model has it. Such a picture has blue sky from its top edge far down into it, and is not used; a strip of sky at a picture's end, beside the house, is cut away. Walls under 4.5 m get no picture: from the street a shed is mostly its fence and the cars before it. In central Uppsala 700 walls have a picture from a photo, 15 % of the metres of wall there.

### Measuring the model against the street, and a loop that improves it

`scripts/score.py` gives the model one number: from the spot each held-out Mapillary photo was taken, in the direction it looked, does the model show house where Mapillary's reading of the photo has house, and sky where it has sky? Trees are looked through and pixels of tree, car or road are not counted. 1 would be a model the photos cannot tell from the street.

`scripts/loop.py` uses that number to set the model's settings itself, in every area of `bench/params.json` at once: it moves one setting a step, measures, and keeps the step only if the model agrees better with the photos and the gain holds when the photos are drawn again at random (one-sided, 95 %). It stops when a whole round keeps nothing. Each step tried is a line in `bench/loop.jsonl`; what is kept is in `bench/params.json`, which `scripts/mesh.py` builds by. Its first settings are where the walls stand (`scripts/wallfit.py`): footprints are often drawn along the eaves, so walls may be moved in, and walls the point clouds have measured may be moved to where they were measured. Roofs are not moved: they stay the laser's over the whole footprint, and reach past a wall moved in as eaves. A wall shared with the next house is never moved.

### A trial: a street from street photos alone (MapAnything)

`scripts/streetcloud.py` gives one Mapillary ride to MapAnything (Meta, Apache 2.0 weights; `Dockerfile.mapanything`, on an NVIDIA card) with Mapillary's lens and pose for each photo, and gets a depth for every pixel. Each run of 60 photos is laid on Mapillary's cameras, lowered onto the laser's ground and moved onto the footprints' walls; the points are written as 3D Tiles beside the laser's model: `viewer/cesium.html?area=<area>-street`. A trial only: the map itself stays the laser's surface.

`streetcloud.py weave` fuses the photos' depths into one surface (Open3D, MIT). The depths are not consistent enough between photos (0.2–1 m) for a good shape, so `streetcloud.py paint` does the opposite: the shape stays the laser's, and the points that lie on a wall give it its colour, photo by photo (`out/<area>/facades-street.npz`). Build with `scripts/mesh.py --facades facades-street.npz,facades.npz --out <area>-ma` (where two pictures are made for one wall, the first file wins). The colour is taken from the photos themselves at full size (2048 px), only where Mapillary's reading of a photo says building (`scripts/streetkinds.py`); the points only say where a photo sees the wall unhidden. `streetcloud.py prepare360` cuts tilted side views from 360° photos for the upper storeys.

### Walls nobody has photographed

The rest would stand as blank boxes, and a town of blank boxes does not look like a town. So `scripts/mesh.py` draws them (`scripts/walls.py`) as most walls are built: storeys three metres high, a window every few metres, the same on every floor, in the house's colour where a photo has shown it. Nothing of it is measured but the wall's length and height. It says "a house with windows", not what this house looks like. Churches and towers (houses with a spire) get no windows. `--plain-walls` leaves the walls one colour.

A first test on one street in Uppsala, one bike ride of 74 photos: the ride was 7 m behind its recorded positions and its compass 12° off, and 104 walls got a picture, in 0.1 MB at four pixels per metre. Brick and plaster, windows and doors land on the right houses. What remains wrong: trees and statues standing in front, a seam on walls too long for one photo, and walls no photo sees. Expect facades only along photographed streets, and nothing for courtyards. Reconstructing shape from the photos (photogrammetry, Gaussian splatting) is not built.

## Quick start (Sweden)

You need Python 3, Docker and a free [Geotorget](https://geotorget.lantmateriet.se/) account that has ordered four free products: Byggnad Nedladdning vektor, Laserdata Nedladdning skog, Markhöjdmodell Nedladdning, Ortofoto Nedladdning.

```sh
python3 scripts/fetch_sweden.py                 # list what would be fetched, no account needed
python3 scripts/fetch_sweden.py --download      # asks for the account; 7.6 GB for central Uppsala

docker build -t open-skyline .
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/heights.py
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/ortho.py
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/surface.py   # optional, for ?surface=1

docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/roofshapes.py   # roof shapes, for mesh.py
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/lean.py         # how the aerial photo leans, for mesh.py
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/roofs.py        # roof colours, read where the photo shows each roof
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/match_photos.py --bbox 17.630,59.856,17.640,59.860   # optional, places the photos exactly
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/facades.py --bbox 17.630,59.856,17.640,59.860   # optional, wall pictures from Panoramax
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/mesh.py --bbox 17.615,59.850,17.652,59.867   # optional, for viewer/cesium.html

python3 scripts/fetch_cesium.py                 # optional: CesiumJS beside the viewer, not from a CDN
python3 -m http.server                          # then open http://localhost:8000/viewer/ (or /viewer/globe.html for the globe)
```
`python3 -m http.server` is enough to look, but sends one file at a time, uncompressed. The `Caddyfile` here serves the same folder several files at once and compressed, and never a stale copy:

```sh
docker run -d --name open-skyline-web -p 127.0.0.1:8765:80 -v "$PWD":/srv:ro -v "$PWD"/Caddyfile:/etc/caddy/Caddyfile:ro caddy
```


Another area: `--area name --bbox west,south,east,north` (WGS84) for the fetch, the same `--area` for `heights.py`, and `?area=name` in the viewer's address. Add `--only buildings laser ground` to skip the 5.8 GB orthophoto; the viewer then shows the blocks on shaded ground.

### A finer aerial photo from a municipality

Lantmäteriet's free orthophoto has pixels of 0.16 m. Some municipalities publish a finer one of their own as open data, as a map service (WMS). `scripts/fetch_wms.py` fetches such a photo for the area and puts it where the other steps read the photo; Lantmäteriet's is moved aside to `data/<area>/ortho-before`. Run it after `fetch_sweden.py` and before the rest:

```sh
docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo -w /repo open-skyline python scripts/fetch_wms.py --area goteborg \
    --url https://opengeodata.goteborg.se/services/ortofoto/wms/v1 --layer orto_2025 --licence CC0-1.0 --by "Göteborgs Stad"
```

Central Göteborg at 0.1 m: 64 pieces, 157 MB, in about an hour, one request at a time. The model names the photo's maker in its notice. The photo covers the area's box only, where Lantmäteriet's files reach further: houses outside the box get no roof colour. `mesh.py --levels 6` builds one more level, with the photo at 0.2 m a pixel where the default stops at 0.5 m, at about three times the size.

## The globe: every built area on one map

`viewer/globe.html` is the page at [open-skyline.org](https://open-skyline.org): the whole Earth, and on it every area built here. From far away an area is a dot with its name, from nearer the outline of what is built, and within 60 km its 3D Tiles are fetched. Nothing else is on the page, and nothing needs an account or a key.

| What | From | Licence |
| --- | --- | --- |
| Satellite picture | [Mapterhorn](https://mapterhorn.com) imagery tiles: Copernicus' cloudless Sentinel-2 mosaics, 10 m a pixel, over NASA's Blue Marble | Copernicus free and open; public domain |
| Terrain | Mapterhorn terrain tiles: each country's open model where there is one (Sweden: Lantmäteriet's, 1 m, CC0), Copernicus GLO-30 elsewhere | per source, see [mapterhorn.com/attribution](https://mapterhorn.com/attribution) |
| Aerial photo round an area | `out/<area>/ortho`, cut by `scripts/ortho.py`, where `viewer/areas.src.json` says `"ortho": true` | the photo's own |
| 3D model | `out/<area>/tiles3d` | CC BY-SA 4.0 |

Every source on screen is named in the line at the bottom of the map.

Mapterhorn's terrain is Terrarium tiles (heights as colours, in the Web Mercator grid), which CesiumJS does not read by itself. `viewer/terrarium.js` does: it decodes each picture in the browser and hands Cesium the heights (`node viewer/terrarium.test.js` checks it). The same tiles are a `raster-dem` source with `encoding: terrarium` in MapLibre. Under a model the globe's own ground is cut away, since the model has its ground in it.

### Publishing

`scripts/areas.py` writes `viewer/areas.json`, the list the globe reads: each area's name, place, outline, files and credits. Which areas are in it is set in `viewer/areas.src.json`.

A new area, or a rebuilt one:

1. Build it (`--area name`, see above), down to `mesh.py`.
2. Add it to `viewer/areas.src.json` (not needed for a rebuild).
3. `docker run --rm -u $(id -u):$(id -g) -v "$PWD":/repo open-skyline python scripts/areas.py`, and commit `viewer/areas.json`.
4. Copy the area's files to the server, then `git pull` there:

```sh
rsync -a --relative out/name/tiles3d out/name/ortho server:open-skyline/
```

Each build has a number in `areas.json` that the page adds to every address it asks for, so browsers may keep the files for good and still get a rebuilt model at once.

The server is one Caddy container (`deploy/`) behind a Traefik that is already there and holds the certificate:

```sh
python3 scripts/fetch_cesium.py                       # once: CesiumJS beside the page
docker compose -f deploy/docker-compose.yml up -d
```

`deploy/docker-compose.yml` names the address (`SKYLINE_HOST`, default `open-skyline.org`), Traefik's network (`TRAEFIK_NETWORK`) and, optionally, a cache of Mapterhorn's tiles on the same server (`GLOBE_TILES=/globe`); without the last the page fetches from Mapterhorn itself.

## Adding a country

A country needs a fetch script that delivers three things to `data/<area>/`: building footprints, lidar tiles and a terrain model. `scripts/fetch_sweden.py` is the template. `scripts/heights.py` still reads Swedish field names and lidar classes, and has to be generalised for the second country.

## Licences

- **Code:** MIT, see [LICENSE](LICENSE). All libraries are permissive: CesiumJS (Apache 2.0), MapLibre GL JS, numpy, rasterio and shapely (BSD-3-Clause), laspy (BSD-2-Clause), lazrs, pyogrio and pyproj (MIT).
- **Swedish data:** CC BY 4.0, ©Lantmäteriet, which allows it to be part of a CC BY-SA model. Not included in this repository. Anything you publish from it must name the product, "©Lantmäteriet", that it is processed, and the licence. The viewer does this.
- **Personal data:** Lantmäteriet states that the lidar and building data can contain personal data, and that whoever fetches it is responsible under GDPR. `heights.py` writes no identifiers from the source.
- **3D models built with this repository:** CC BY-SA 4.0. That licence is chosen because Panoramax uses it: the street-level photos on the walls are CC BY-SA 4.0, and what is made from them must be shared on the same terms. It is used for every model built here, with or without facades, so that all of them can be mixed and built on under one set of terms. You may use, change and sell a model, as long as you name the sources and share your version under the same licence. Each model's `tileset.json` names its sources, and whoever shows it must show them.
- **Panoramax photos:** mostly CC BY-SA 4.0, and only photos under CC BY-SA 4.0 or CC BY 4.0 are used. The photographers are named in the model.

## Related projects

[ground-raiser](https://github.com/StephenShort/ground-raiser) and [Exeter-3D-City-Model](https://github.com/petersolan/Exeter-3D-City-Model) do the building step for England. [3DBAG](https://3dbag.nl) does it for the Netherlands, with roof shapes from denser lidar.
