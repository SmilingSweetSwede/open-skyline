// Checks viewer/terrarium.js on made-up pictures:  node viewer/terrarium.test.js
const assert = require('node:assert');
const { decode, cut, PICTURE, GRID } = require('./terrarium.js');

// Terrarium's own examples: sea level, and Everest to a 256th of a metre.
assert.deepStrictEqual([...decode(new Uint8Array([128, 0, 0, 255]))], [0]);
assert.strictEqual(decode(new Uint8Array([162, 144, 128, 255]))[0], 8848.5);
assert.strictEqual(decode(new Uint8Array([127, 246, 0, 255]))[0], -10);

// A picture that slopes one metre per pixel eastwards and two southwards.
const slope = new Float32Array(PICTURE * PICTURE);
for (let row = 0; row < PICTURE; row++) {
  for (let col = 0; col < PICTURE; col++) slope[row * PICTURE + col] = col + 2 * row;
}

// Three levels below the picture a tile is 64 pixels: its grid steps one pixel.
const tile = cut(slope, 5, 3, 7, 8, 3 * 8 + 2, 7 * 8 + 5);
assert.strictEqual(tile.length, GRID * GRID);
// The first height is that of the tile's corner: half a pixel before pixel (128, 320)'s middle.
assert.strictEqual(tile[0], (128 - 0.5) + 2 * (320 - 0.5));
assert.strictEqual(tile[1] - tile[0], 1);
assert.strictEqual(tile[GRID] - tile[0], 2);

// Neighbours read the same heights along the edge they share.
const east = cut(slope, 5, 3, 7, 8, 3 * 8 + 3, 7 * 8 + 5);
const south = cut(slope, 5, 3, 7, 8, 3 * 8 + 2, 7 * 8 + 6);
for (let i = 0; i < GRID; i++) {
  assert.strictEqual(tile[i * GRID + GRID - 1], east[i * GRID]);
  assert.strictEqual(tile[(GRID - 1) * GRID + i], south[i]);
}

// Far below the picture's level (a tile of a quarter pixel) the slope is still even.
const deep = cut(slope, 5, 3, 7, 16, (3 << 11) + 1000, (7 << 11) + 1000);
assert.ok(Math.abs((deep[GRID - 1] - deep[0]) - 0.25) < 1e-3);
assert.ok(deep.every(Number.isFinite));

// The whole picture as one tile (level 0 from zoom 0): corner to corner, edges repeated.
const whole = cut(slope, 0, 0, 0, 0, 0, 0);
assert.strictEqual(whole[0], 0);
assert.strictEqual(whole[GRID * GRID - 1], 511 + 2 * 511);

console.log('terrarium.js: ok');
