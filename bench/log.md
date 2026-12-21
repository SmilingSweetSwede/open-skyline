# Rounds

One round is one change, measured before and after: `scripts/scorecard.py`
for the numbers (bench/scores.jsonl), `scripts/shots.sh` for pictures from
the fixed views (bench/views.json). A round is kept when a number gets
better, none gets clearly worse and the pictures show nothing new that is
wrong. What was tried and dropped is written here too, so it is not tried
again.

## Before the rounds

- Corner towers carved from street photos: dropped. Only 8–12 of 222 photos
  lined up with the spire's outline, too few to carve by.
- A wall's corner found where the skyline steps down beside the house, and
  the picture moved to it: dropped. Cornices and pale walls put the finding
  half a metre off, as much as the error it was to mend; of 36 pictures
  moved, about 5 got better and 7 worse.
- Sky cut from the ends of a wall's picture: kept (f4b0de2). The baseline.

## Round 1: wrong pictures off the walls (kept)

A picture with blue sky from its top edge far down, over half a metre of
wall or more, shows a street, the house behind or a corner, not the wall:
not used (`facades.sky_through`). Nor are pictures of walls under 4.5 m,
which from the street are fence, hedge and parked cars.

- 779 → 700 pictures; pictures with sky where the wall should be 3.7 % → 0.
- Of the 29 that the sky rule threw out, about 17 were wrong and 8 were
  fine (glass stairwells and balconies that mirror the sky up to the eaves).
- Tried first and dropped: the share of a picture that is sky. Pale walls
  and mirroring windows count as sky; 200 of 779 were over the limit, most
  of them good pictures.

## Round 3 (taken before round 2): walls without a photo are drawn (kept)

85 % of the metres of wall have no photo and stood as blank boxes, which
is what makes the model look least like a town. They are now drawn with
rows of windows (`scripts/walls.py`), one picture per straight run of the
outline. All eight views look more like a town; nothing new is wrong.

- First try drew one picture per stretch of outline: the outlines are cut
  every few metres, so no stretch was long enough for a window and the
  walls came out striped. One picture per straight run mends it.
- The cathedral's towers got windows: houses with a spire now get none.
- A pink lump in one view was the viewer not done loading (bigger tiles,
  172 MB from 138): scripts/shots.sh now waits longer.
- The numbers do not see this round: the scorecard counts photos only.

## Round 4a: wall colours from the aerial photo (dropped)

Where a house leans in the aerial photo, a strip of its wall shows between
the footprint and the roof's edge. Read its colour (median of the strip)
and paint the drawn walls with it: 4,467 of 28,417 houses got a colour.
Checked against the 195 houses that also have street photos: the two
colours do not agree (largest channel apart by 54 of 255 at the median;
colour apart from brightness no nearer than saying "grey"; correlation of
red-minus-blue 0.13, 0.25 for sunlit strips only). The strips are a few
pixels wide, half of them in shade, and under the eaves. Not used.

## Round 2: sky left in a picture is painted over (kept)

Between gables and beside dormers, and where a picture runs a little past
the house, blue sky showed on the walls. Blue that is open to the top or a
side of a picture now gets the wall's own colour (`facades.without_sky`);
windows, with wall round them, keep theirs.

- Pictures with a fifth or more blue sky at one end: 31.6 % → 5.9 %.
- Two close views before and after: the sky is gone, nothing new is wrong.
- Not mended: a side wall that shows another house altogether.

## Check on a second town: Göteborg, the whole chain untouched

Central Göteborg (Lantmäteriet's data, 5.1 GB) through heights, ortho,
roofs, surface, roofshapes, lean and mesh with nothing changed: it ran, in
12 minutes, and looks like Uppsala does. 27,030 of 29,671 houses measured,
5,167 roofs of planes, median confidence 0.75 (Uppsala 0.76), 22,633 houses
get a lean, typically 0.13 (Uppsala 0.22).

Wrong, and not seen in Uppsala:
- A bridge over the river and something at the quay (a ship or cranes)
  stand as curtains: the surface is drawn from their top straight down to
  the water. Uppsala has no high bridge.

## Round 5: bridges and what stands in water are put down (kept)

Found in Göteborg. A bridge's deck (laser class 17) and whatever stands
where the ground model lies at the water's level (class 9 gives the level)
are drawn on the ground, not as heights (`surface.put_down`). The curtain
across the river and the spikes of a ship at the quay are gone. Uppsala's
river and square views are as before: the trees along the river stand.

- A bridge is now flat on the water, with the photo of its deck. A deck
  that stands free on its own is not built.

## Round 6: trees get crowns (kept, a small gain)

A tree was a clump of spikes: full height in one cell and the ground in the
next, where the laser slipped between the twigs. Now the cells where a good
share of the laser's hits went on through (foliage; roofs and sheds do not
let it) are closed to one crown and lowered towards its edge
(`surface.rounded`).

- River, houses and square views before and after: the trees are fuller and
  rounder, greener down their sides; nothing else has moved.
- Still cones more than trees. A height map cannot hold a crown over a trunk.

## Street photos in Göteborg: none to try

The Panoramax catalogue has no photo at all in central Göteborg (0 in the
area built; 634 in the whole town, the 360° ones in Partille). Facades from
street photos cannot be checked on a second town until somebody rides there.

## Round 7: the municipality's own aerial photo, in Göteborg (kept)

Göteborg publishes an orthophoto of 0.1 m as open data (CC0), by WMS.
`scripts/fetch_wms.py` fetches it into the folder the chain reads; no other
step is changed. Six views before and after:

- Ground and roofs are sharper and lighter: road markings, cars and roof
  details that were smudges can be told apart.
- It is no true orthophoto either: houses lean in it as in Lantmäteriet's
  (typically 0.15 m per metre of height, against 0.13), and `lean.py`
  measures it as before.
- With `--levels 6` the ground close by is sharper still; 333 MB against 129.
- Taken in early spring with a low sun: long shadows, and bare trees that
  the photo paints grey. Lantmäteriet's photo of Göteborg is bare too.
- Not looked for elsewhere: Uppsala publishes no such photo openly.

## Round 8: a roof's colour is read where the photo shows the roof (kept, a small gain)

`roofs.py` read each roof's colour straight above its footprint, where the
photo of a tall house shows part wall and part street. With `lean.json`
there, it reads where the roof is shown. It now runs after `lean.py`.

- Uppsala: a roof's pixels are typically 14.8 of 255 apart, from 15.5.
- The colour is used for spires, walls on roofs and the flat map, not for
  the roofs of the 3D model, which have the photo itself: little to see.

## Round 9: every tree a crown on a trunk (kept)

Rounding the crowns in the surface (round 6) left cones: the ground is a
grid of two to four metres, and a crown eight metres wide is two or three
corners of it. Trees are now taken out of the surface (`surface.trees`) and
built one by one as a ball on a trunk (`mesh.tree_shapes`), with the height
and width the laser found and the photo's colour. Set beside Google's
pictures of the same places:

- Uppsala, 39,949 trees: parks and the trees along the river look like
  trees from every bench view. 179 MB, from 172.
- A few cones are left where a crown is too dense to let the laser through.
- Corner colours are stored as amounts of light (`mesh.as_stored`): the
  photo's own numbers came out pale grey.

## Round 10: Mapillary's photos, and all of Panoramax's (Göteborg kept; Uppsala running)

- `facades.find_photos` asked Panoramax once for the whole area and got the
  1,000 photos the catalogue gives at most: central Uppsala has 4,548 360°
  photos in 138 rides, and 994 in 32 were used. It now asks box by box.
- Mapillary's 360° photos are read as well, where there is a token.
  Göteborg, which had no street photo: 1,410 photos, 7 rides, 191 walls
  with a picture. Uppsala has none of Mapillary's in 360°, only ordinary
  photos, which the wall step cannot use yet.
- Trees in a photo taken before the leaves are out were grey balls: such a
  tree is drawn green, as light as the photo has it.

## Round 10, result: all of Panoramax's photos (kept)

Uppsala with all 4,548 of Panoramax's 360° photos, not the first 994: 2,485
walls have a picture, where 700 had. Sky at the ends of pictures 6.2 %
(5.9 %), no picture with sky where the wall should be. The scorecard's
share of walls with a picture is counted over the area the photos cover,
which has grown fourfold, and is not comparable with earlier rounds.

## Round 11: Mapillary's ordinary photos, plumb lines, and its reading of the photos (kept)

- Ordinary photos read by Mapillary's lens and attitude for each
  (`in_frame`). A piece of wall must be wholly inside the frame. The
  pictures Mapillary hands out are turned upright, its numbers are for the
  sensor: photos taken upside down came out upside down until that was
  turned back.
- `off_plumb`: upright lines in a wall's picture must stand plumb. In a
  trial round the cathedral, ordinary photos alone, the pictures that
  leaned 6-24° were all wrong; of 436 pictures from 360° photos, 8 lean.
- Mapillary's detections (`houses_seen`): the share of a wall's picture
  that Mapillary does not call building counts as not wall. Roads, cars and
  dashboards went from the trial's pictures: 46 pictures, 35 after the
  plumb check, 22 after this, nearly all of them facades.
- Göteborg, whole area: 217 walls with a picture (191), 89 of them from
  ordinary photos. Trees there are green now (leaf-off photo).
- Not done: a picture for the part of a wall an ordinary photo does see,
  where it does not see all of it. Most pieces fall on that (132 of 154 in
  the trial).

## Round 12: trees back in the laser's surface (user's decision)

Trees built as separate crowns on trunks (round 9) are taken out again. The
model is to be the laser's surface, one layer, with nothing placed on top
of it: what is done for trees is done to that surface. Trees are rounded
there as in round 6.

## Round 13: pictures of another wall, towers' colour, round crowns (kept)

- `aslant`: in a wall's picture, seen from straight in front, what runs
  level on the wall runs level wherever the camera stood. Where more than
  40 % of the near-level lines slant, the picture shows another plane: the
  house round the corner, or one behind, at an angle (problem A). Göteborg:
  217 pictures to 173; of the 61 that went, nearly all were wrong (road,
  lorries, walls at an angle), a handful were good. In Uppsala's earlier
  pictures 276 of 1,685 that could be told would go, most of them wrong.
- A footprint without a picture that stands against a house of the same
  use, three or more times larger, takes that house's colour: towers and
  wings (the cathedral's towers were cream). 37 in Göteborg.
- Crowns in the laser's surface reach full height half way in from their
  edge and keep 60 % of it at the edge: round tops, not spikes.

Uppsala after rounds 11-13: 2,331 walls with a picture (2,485), 82 of them
from Mapillary's ordinary photos; the wrong ones went. 126 towers and wings
take their house's colour: the cathedral's towers are brick, not cream.

## Round 14: planes that lie on one plane are one, apart or not (kept)

Problem B. The cathedral's roof was 42 planes: the nave's faces were cut in
two at the crossing, the aisles' in up to eight pieces between the
buttresses, each a few centimetres off the next, and where two met the roof
got a step or a slot. Planes facing within 10° whose points together lie
within 0.1 m of one plane are now made one even when they do not touch.
The cathedral: 28 planes, error 0.20 m to 0.21 m; nave and transept run
through the crossing. Whole of Uppsala: 3,895 roofs of planes (3,904),
confidence median unchanged at 0.76. Still messy: the chancel's aisle round
the east end.

## Mapillary's point clouds: a first look

The cloud of 37 photos round the cathedral (11,118 points), placed by its
own reference: points standing 2.5 m or more above its ground lie no closer
to the footprints' walls than chance (5 % within 0.5 m). Moved and turned to
fit them best, 9 %. From phone photos the clouds are too loose to tell where
a wall stands; to be tried on 360° rides.

## Round 15: where the walls stand, by Mapillary's point clouds (a check only)

`scripts/wallcheck.py`. Göteborg: 7 rides of 360° photos, 7 clouds, 5 of
them placed (23-53 % of their raised points on walls after moving them up
to 6.5 m: the clouds' own GPS is metres off). 159 walls measured: the
facade stands 0.66 m from its footprint (median), 2.3 m for one in ten.
Signed, -0.2 m: 60 walls stand more than half a metre inside their
footprint, 31 outside. Footprints drawn along the eaves would do that.
Nothing in the model is changed by it yet.

## Round 16: a score from the street photos, and a loop that sets the model by it

`scripts/score.py`: one Mapillary photo in five is held out (never used for
a facade). From where each was taken, the model is looked at in the same
directions: house or sky, against Mapillary's own reading of the photo.
Trees are looked through. Göteborg 565 photos, model and photos agree on
0.8990 of the pixels; Uppsala 568 photos, 0.8524.

`scripts/loop.py` moves one setting a step, keeps it if the gain holds
over a thousand random draws of the photos, stops after a round with
nothing kept. First settings: where the walls stand (`scripts/wallfit.py`).

Result: walls moved in by 0.25 m, or to where the point clouds put them,
change the agreement by 0.00001 to 0.00003: nothing. Moved out by 0.25 m:
0.0004 worse in both cities (clear). One step (point clouds at 0.25) passed
the draws at +0.00003 and was taken back: a gain that small is no gain, and
the loop now asks for at least 0.0005. The model is built as before.

Why so little: fitting each photo's place by up to 2 m and its direction by
2° raises the agreement from 0.888 to 0.909 (40 photos), more than any wall
move, and most fits land at the edge of the search. Where a photo was taken
is metres off, and Mapillary's reading of a photo is coarse at a house's
edge; decimetres at a wall are lost in that. The score can judge bigger
things: roof shapes, heights, missing or extra houses. Next: let it look at
the roofs as built (roofs.json) instead of the laser's surface, so the roof
settings can be looped over.

## Round 17: the loop over trees, walls and roofs

The score now has four kinds: house, sky, ground, tree, and looks at the
model as built (fitted roofs, rounded trees, moved walls). Start: Göteborg
0.7605, Uppsala 0.6931. Kept: crowns at full height from 35 % of the way
in (was 50 %), +0.0008; walls 0.25 m in from the footprint, where no
neighbour stands against them. End: Göteborg 0.7617, Uppsala 0.6948.
Every roof setting changed the score by less than 0.00001: what they
change is not seen from the street. Trees agree worst (about 0.2), then
houses (0.63 and 0.76); much of that is photos placed metres off.

## MapAnything (Meta, Apache 2.0 weights): a trial in Göteborg

Can it place the street photos better than Mapillary does? Run on the
RTX 5060 Ti (16 GB: about 90 pictures at once, under a minute). Its
cameras were laid on the map by the photos' GPS (scale, turn, shift), then
the whole cloud moved onto the footprints' walls, and each photo scored
(scripts/score.py) from Mapillary's place and from MapAnything's:

  photos                          Mapillary  MapAnything+GPS  +walls
  22 360° photos along a street     0.863        0.762         0.594
  60 phone photos, 200 m street     0.435        0.415         0.368
  (90 mixed photos of one block: no one scene at all, 15 m off)

Headings agree with Mapillary's within 5-10°, but the places come out in
the wrong order along the street and 6-12 m off, and the scale 0.8-1.5.
Street photos metres apart, from different rides, are too far apart for
it: it is made for pictures that overlap. Not used.

## MapAnything, second trial: used as it is meant to be, on a chosen ride

The first trial was wrong in three ways: photos of many rides mixed, the
model left to guess every camera, and its cloud laid on the map by the
first camera alone. MapAnything takes each photo's lens and pose as input
and then works out the depth of every pixel; Mapillary has both.

What there is (Mapillary; gap = metres to the next photo of the same ride):
  Göteborg  17,254 phone photos in 218 rides, gap median 6.2 m, a quarter under 3.8 m
             2,342 fisheye in 18 rides; 1,410 360° in 7 rides, gap 11 m
  Uppsala   18,518 phone photos in 277 rides, gap median 6.6 m, a quarter under 3.9 m
            (and Panoramax: 4,548 360° photos, gap 10 m)
Many rides are blurred, into the sun, or through parks: a ride has to be
chosen (sharp, a street with houses on both sides).

One dashboard-camera ride of 2025, 60 photos over 220 m, lens and pose
from Mapillary, 34 s on the RTX 5060 Ti (13 GB):
  - MapAnything's cameras agree with Mapillary's to 0.2-0.5 m and under 1°
    (all cameras fitted, size 0.98). Without poses given: 15 m off.
  - The camera's height comes out of it: 1.0 m here, not the 2 m taken.
  - Facades come out as thin straight lines along the footprints. Points
    3 m up or more: 14 % within 0.5 m of a wall as Mapillary places the
    ride; 35 % (60 % within 1 m) once the cloud is moved 3.5 m and turned
    3.4° onto the footprints. Mapillary's own cloud from phone photos: 9 %.
So phone rides can measure walls after all, and every pixel has a depth
and a colour: 5.5 million points for this street.

## A test street from MapAnything (scripts/streetcloud.py)

The whole dashboard ride of 2025 (392 photos, 8 runs of 60, 35 s each on
the card): cameras within 0.2-0.85 m of Mapillary's, lowered 0.6-1.5 m onto
the laser's ground, each run moved 0-6 m onto the footprints (28-39 % of
raised points on walls). 17 million points at 5 cm, 266 MB as 3D Tiles,
in out/goteborg-street. Facades show bricks and windows; where runs
overlap, two layers a metre or so apart; long smears at depth edges.

Second build of the test street. Facades came out twice where runs met:
each run was fitted onto the walls on its own and along a straight street
slid up to 5 m. Fitting the whole ride as one does not work (18 % on walls
at best: Mapillary's places are metres off in some stretches, not all), and
chaining runs by their shared photos turned the far end 15° off. What
works: each photo used in one run only, the smallest move onto the walls
that fits within 2 % of the best, and the moves shaded over photo by photo.
Edges where the depth jumps and the least sure fifth of pixels left out:
the smears are gone. Ground by the lowest point per square of open ground.
The ride: 28 % of raised points within 0.5 m of a wall (8-21 % as
Mapillary places it); 8.2 million points at 7 cm, 104 MB (was 266 MB)
with positions stored as 16-bit numbers and a coarse level for afar.

Third build: more rides round the same streets (streetcloud.py --around, a
ride cut in pieces where it leaves and comes back). Four more rides found,
sharp, upright, past the test street; two fit the walls too badly to tell
where they are (11 % and 0 % of raised points within 0.5 m) and are left out
(at least 20 % needed). Kept: the 2025 ride (28 %), one of 2018 (23 %) and
one of 2025 (37 %). 11.2 million points, 142 MB. From above more facades
are filled in; at street level rides of different years disagree by up to
a metre and the facade shows twice, softly. Next: lay rides on each other
where they see the same facade, not each on the walls alone.

Fourth: woven into a surface (streetcloud.py weave, Open3D TSDF on the
card, square by square). Done as is it came out in shreds: MapAnything's
depth map does not lie where its points do (up to 0.5 m: its rays are not
quite the lens's), and neighbouring photos of one run put the same wall
0.2 to 1 m apart (median 0.2-0.4 m at 1-5 m between photos, 1.1 m at 11 m).
Depths taken from the points and woven loosely (10 cm cubes, 0.8 m either
side) give a closed but ragged, blurred surface. The photos' depths are
not good enough for the shape.

Fifth: the shape from the laser, the colour from the points
(streetcloud.py paint, mesh.py --facades facades-street.npz,facades.npz
--out goteborg-ma). For each wall of the footprints, the plane where most
of the rides' points stand within 2 m of it; the points within 0.4 m of
that plane colour the wall, photo by photo, the photo with most points on
the wall first (averaged, the rides blurred each other). Small gaps filled
from round them, large ones in the wall's colour. 37 walls painted (148
more have points near but too few on them). Red brick and white windows
where the drawn walls had beige plaster and invented windows. Still: a
grey band under the eaves (sky and roof edge), blotches where no photo
was near, and only walls along the photographed streets.

Sixth: painting cleaned up, and more rides. Five more rides past the test
street (41, 37, 31, 27 and 16 photos); one fits the walls too badly (0 %)
and is left out, the others fit well (27-58 %). Each photo now adds only
pieces of at least 1 m² it shows and no better photo has (crumbs of many
photos had made blotches), pale grey in the top third of a wall is taken
for sky, and what no photo showed is drawn (scripts/walls.py windows) in
the colour the photos give the wall, softly joined to the photo. Tried and
dropped: a plane per photo in place of one per wall (more torn). 21 walls
painted, with at least 30 % of each shown in photos. More rides along the
same streets did not paint more walls: the photos see mostly the lowest
floors and the streets' own walls. Still: a pale band where a photo saw
the sky past the eaves below the top third; doors and dark shop windows at
street level partly drawn over.

Night round 1 (points 1 and 2 of the list): walls painted from the photos
themselves at 2048 px, not from MapAnything's 518 px points. The points
now only say where a photo sees the wall with nothing in front (gaps
closed over 1.5 m); the colour is sampled from the full photo by the laid
camera, and only where Mapillary's reading of the photo says building
(scripts/streetkinds.py fetches it: 663 of 831 photos; cars, trees,
people, sky are not building). Photos lit differently are brought to the
colours painted already (gain on the overlap). Only photos seeing the wall
within 70° of straight on (0.25 gave more sheared walls, 0.5 too few).
25 walls painted, about four times sharper: bricks, window bars, drain
pipes. Still: a patchwork where many photos meet, walls with balconies
sheared (a flat wall is assumed).

Night round 2 (point 3): windows drawn in the rhythm of the photographed
ones. Read from where a painted wall is dark against its own tone, the
repeat across (window to window) and up (storey to storey). Across it is
often found; up hardly ever: the phone photos show one or two storeys,
cut by the eaves and by what stands in front. With the rhythm across only,
strips of narrow windows were drawn where the photos show wide ones (two
walls of seven clearly wrong); with both required, no wall qualified.
Dropped: the drawn windows stay as they were.

Night round 3 (point 4): 360° photos. Mapillary has 51 in the test block
(two goteview rides of 2023, on a bike), Panoramax none. streetcloud.py
prepare360 cuts four ordinary views from each (90° wide, to the left and
right, tilted up 15° and 40°: the upper storeys phone photos miss), with
the lens and pose from Mapillary's rotation of the 360° photo, and its
reading (kinds) cut the same way; then infer and paint as before. One ride
fits the walls (23 %), one not (0 %, left out). Walls painted: 36 (was 25),
the new ones whole facades from the ground to the eaves. Walls darker than
45 on average (deep shadow, dusk) are left drawn. The test block is now
110 m larger to the north, where the 360° ride went
(--bbox 11.90513,57.68413,11.91352,57.68962).

Night round 4 (point 5): trees. As built for the test block (--levels 5,
2 m between corners) a crown was two or three corners: a cone. And the
laser hits a crown's top in a few cells only and the ground between, so a
tree 15 m high stood 3 m wide, a spire, with the aerial photo's edge of
the crown (shadow, ground) smeared grey down it. Now, in surface.rounded():
a crown's height is the median of 5×5 cells (twigs above it are not its
top), it reaches 2 m out round the cells where its top was hit, its
surface is evened out (Gaussian, 1 cell), and the two metres outside it
slope down from its edge in place of a cliff. mesh.py gives a crown's edge
the colour of the crown just inside (leafy_edges). Still one surface from
the laser, nothing added on it. Score (Göteborg, held-out photos): agree
0.7617 as before; tree 0.209 → 0.230, house 0.629 → 0.626, ground 0.873 →
0.863. Looks: round crowns in place of grey spires. mesh.py --params takes
another settings file, for trials.

Night round 5 (point 6): sharper ground and roofs. The aerial photo of
Göteborg is 0.1 m; the finest level used 0.2 m, and the test block was
built two levels short of it (--levels 5: 0.5 m, 2 m between corners).
Now the finest level takes the photo at 0.1 m, and the test block is built
with --levels 6: cars, pallets, road marks and rock steps sharp where they
were smudges. 68 MB for the block (53 MB at 0.2 m). Also from round 4:
poles, signs and lamps let the laser through too and were widened into
grey domes on the street; only crowns of 4 cells or more are widened now.

Night round 6 (point 7): oblique aerial photos, looked for only. None
found as open data for Göteborg: Göteborgs Stad publishes orthophotos
(CC0, WMS orto_2025, 0.1 m) but no oblique photos; Lantmäteriet lists
aerial photos, orthophotos and a surface model from aerial photos, no
oblique product found. Nothing fetched.
