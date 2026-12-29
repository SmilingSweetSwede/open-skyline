// Terrain for CesiumJS from Terrarium tiles, the format Mapterhorn serves:
// 512 pixel pictures in the Web Mercator grid, each pixel a height in metres,
//   height = red * 256 + green + blue / 256 - 32768.
// CesiumJS reads no such tiles by itself. Its CustomHeightmapTerrainProvider
// asks for a grid of heights per tile, and this file answers from the pictures.
//
// Cesium's tiles are small (a grid of 65 by 65), a picture is 512 pixels wide.
// So a Cesium tile is cut out of the picture three levels above it: one
// picture serves 64 tiles, and each tile's edge lies on pixels its neighbour
// reads too. Where the tiles end (zoom 12 for most of the world, deeper where
// a country has published a finer model), the nearest picture above is used.
(function (root) {
  const PICTURE = 512;      // pixels across one Terrarium tile
  const GRID = 65;          // heights across one Cesium tile
  const ABOVE = 3;          // 2^3 * (65 - 1) = 512: the picture this many levels up
  const KEPT = 64;          // decoded pictures kept, a megabyte each

  /** A Terrarium picture's bytes (RGBA, row by row) as heights in metres. */
  function decode(rgba) {
    const heights = new Float32Array(rgba.length / 4);
    for (let i = 0, p = 0; i < heights.length; i++, p += 4) {
      heights[i] = rgba[p] * 256 + rgba[p + 1] + rgba[p + 2] / 256 - 32768;
    }
    return heights;
  }

  /**
   * The heights of Cesium's tile (level, x, y) out of the picture (z, px, py)
   * that covers it, z <= level. Between pixels the height is weighed from the
   * four around; past the picture's edge the edge is repeated.
   */
  function cut(heights, z, px, py, level, x, y) {
    const parts = 2 ** (level - z);            // tiles across the picture at this level
    const side = PICTURE / parts;              // pixels across this tile
    const left = (x - px * parts) * side;
    const top = (y - py * parts) * side;
    const out = new Float32Array(GRID * GRID);
    const last = PICTURE - 1;
    for (let row = 0; row < GRID; row++) {
      // A pixel's height is that of its middle, half a pixel in.
      const v = Math.min(Math.max(top + (row * side) / (GRID - 1) - 0.5, 0), last);
      const v0 = Math.floor(v), v1 = Math.min(v0 + 1, last), fv = v - v0;
      for (let col = 0; col < GRID; col++) {
        const u = Math.min(Math.max(left + (col * side) / (GRID - 1) - 0.5, 0), last);
        const u0 = Math.floor(u), u1 = Math.min(u0 + 1, last), fu = u - u0;
        const a = heights[v0 * PICTURE + u0], b = heights[v0 * PICTURE + u1];
        const c = heights[v1 * PICTURE + u0], d = heights[v1 * PICTURE + u1];
        out[row * GRID + col] = (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv;
      }
    }
    return out;
  }

  /**
   * A terrain provider for a Cesium viewer.
   *   url      'https://…/{z}/{x}/{y}.webp'
   *   maxzoom  the deepest level any tile has; none is asked for below it
   *   credit   shown on the map
   */
  function terrariumTerrain(Cesium, { url, maxzoom = 16, credit }) {
    const pictures = new Map();   // 'z/x/y' -> promise of heights (of null where there is no tile)

    async function fetchPicture(z, x, y) {
      const response = await fetch(url.replace('{z}', z).replace('{x}', x).replace('{y}', y));
      if (response.status === 404) return null;
      if (!response.ok) throw new Error(`terrain tile ${z}/${x}/${y}: ${response.status}`);
      // As stored: no colour management and no alpha weighing, each would change the heights.
      const bitmap = await createImageBitmap(await response.blob(),
        { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
      const canvas = new OffscreenCanvas(PICTURE, PICTURE);
      const context = canvas.getContext('2d', { willReadFrequently: true });
      context.drawImage(bitmap, 0, 0, PICTURE, PICTURE);
      bitmap.close();
      return decode(context.getImageData(0, 0, PICTURE, PICTURE).data);
    }

    // Where no tile exists. Kept apart and for good: they cost nothing to keep,
    // and every Cesium tile under one would ask for it again.
    const missing = new Set();

    function picture(z, x, y) {
      const key = `${z}/${x}/${y}`;
      if (missing.has(key)) return Promise.resolve(null);
      let found = pictures.get(key);
      if (found) {
        pictures.delete(key);       // asked for again: the last to be dropped
      } else {
        found = fetchPicture(z, x, y);
        // A tile that failed to arrive is asked for again next time.
        found.then((heights) => {
          if (heights) return;
          missing.add(key);
          pictures.delete(key);
        }, () => pictures.delete(key));
        if (pictures.size >= KEPT) pictures.delete(pictures.keys().next().value);
      }
      pictures.set(key, found);
      return found;
    }

    async function heightsFor(x, y, level) {
      let z = Math.max(0, Math.min(level - ABOVE, maxzoom));
      for (; z >= 0; z--) {
        const px = x >> (level - z), py = y >> (level - z);
        const heights = await picture(z, px, py);
        if (heights) return cut(heights, z, px, py, level, x, y);
      }
      return undefined;
    }

    return new Cesium.CustomHeightmapTerrainProvider({
      width: GRID,
      height: GRID,
      tilingScheme: new Cesium.WebMercatorTilingScheme(),
      credit,
      // Without an answer Cesium draws the tile from the one above it.
      callback: (x, y, level) => heightsFor(x, y, level).catch(() => undefined)
    });
  }

  root.terrariumTerrain = terrariumTerrain;
  if (typeof module !== 'undefined') module.exports = { decode, cut, PICTURE, GRID };
})(typeof window !== 'undefined' ? window : globalThis);
