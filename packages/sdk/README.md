# Plate

Fast, resolution-independent 2D vector graphics for the browser. A retained scene graph in Rust, drawn with WebGL2. No runtime dependencies.

```sh
npm install @aikhe/plate
```

```ts
import { Affine2D, createPlateEngine, parseSvgPath } from '@aikhe/plate';

const engine = await createPlateEngine(document.querySelector('canvas')!, {
  background: '#fff',
  grid: { spacing: 20 },
});

engine.upsertRect(1, {
  width: 200,
  height: 120,
  cornerRadius: [40, 8, 40, 8],
  fill: '#0af',
  stroke: { paint: '#000', width: 4, position: 'inside' },
});

engine.upsertPath(2, {
  path: parseSvgPath('M0 0H60V60H0Z M20 20H40V40H20Z', 'evenodd'),
  transform: Affine2D.compose(Affine2D.translate(260, 30), Affine2D.rotate(0.3)),
  fill: {
    type: 'linear',
    start: { x: 0, y: 0 },
    end: { x: 1, y: 1 },
    stops: [
      { offset: 0, color: '#f60' },
      { offset: 1, color: '#f06' },
    ],
  },
});

engine.fitScene();
engine.render();
```

Nothing draws on its own. Call `render` after making changes, and `dispose` when you are done.

## Nodes

You choose the IDs: any positive integer. An upsert adds a node, or replaces it completely.

| Method          | Origin   | Notes                                                                  |
| --------------- | -------- | ---------------------------------------------------------------------- |
| `upsertFrame`   | top left | Can clip its children, round its corners, and show a checkerboard      |
| `upsertRect`    | top left | One corner radius, or four                                             |
| `upsertEllipse` | center   |                                                                        |
| `upsertPath`    | local    | From `PathBuilder` or `parseSvgPath`, with `nonzero` or `evenodd` fill |
| `upsertImage`   | top left | Shows all or part of an uploaded image, smooth or pixelated            |
| `upsertGroup`   | parent   | Container with optional isolated opacity and arbitrary vector `clipPath` |
| `upsertText`    | top left | GPU Slug glyphs from a registered TrueType/OpenType font               |

Every node takes a `parent`, `zOrder`, `transform`, `visible`, `opacity`, `blendMode`, and `effects`. All but images and groups also take a `fill` and `stroke`. Colors are hex strings or `[r, g, b, a]` from 0 to 1.

Groups and frames fade as one picture, like SVG `<g opacity>`: children that overlap do not show through each other.

```ts
engine.upsertGroup(1, { opacity: 0.5 });
engine.upsertRect(2, { parent: 1, width: 80, height: 80, fill: '#00f' });
engine.upsertRect(3, { parent: 1, width: 80, height: 80, fill: '#f00' });
```

## Dashes

`dashArray` and `dashOffset` work like in SVG, on every shape that takes a stroke. Every dash gets the stroke's caps, and joins where it turns a corner.

```ts
engine.upsertEllipse(4, {
  rx: 60,
  ry: 40,
  stroke: { paint: '#000', width: 4, cap: 'round', dashArray: [12, 8], dashOffset: -4 },
});
```

Hit tests skip the gaps. Pass a tolerance to pick a dashed stroke between its dashes.

## Vector clip paths, blend modes & effects

Groups accept an arbitrary local-space `clipPath` (`nonzero` or `evenodd`) with antialiased Slug masking and exact hit-test clipping. Any node or group also supports all 16 W3C `blendMode`s and `layer-blur` / `drop-shadow` effects:

```ts
engine.batch((batch) => {
  batch
    .upsertGroup(1, { clipPath: parseSvgPath('M80 10 L150 150 L10 150 Z') })
    .upsertRect(2, {
      parent: 1,
      width: 160,
      height: 160,
      fill: '#e63946',
      blendMode: 'multiply',
      effects: [{ type: 'drop-shadow', dx: 6, dy: 8, blur: 6, spread: 2, color: '#0006' }],
    });
});
```

## GPU Text

Register any `.ttf` or `.otf` font once and render crisp GPU Slug text at any zoom level with fills, gradients, strokes, word-wrapping, alignment, and exact glyph hit-testing:

```ts
const fontBytes = new Uint8Array(await (await fetch('/Inter.ttf')).arrayBuffer());
engine.registerFont(1, fontBytes);
engine.upsertText(10, {
  fontId: 1,
  text: 'Razor sharp at 10,000% zoom',
  fontSize: 32,
  maxWidth: 320,
  align: 'center',
  fill: '#111',
});
```

## Images

Upload an image once, then show it in any number of nodes. Sources are image elements, canvases, `ImageBitmap`s, `ImageData`, or `{ width, height, data }` with straight RGBA bytes.

```ts
const photo = new Image();
photo.src = '/photo.jpg';
await photo.decode();

engine.uploadImage(1, photo);
engine.upsertImage(10, {
  imageId: 1,
  width: 400,
  height: 600,
  uv: [0, 0, 0.5, 1], // left half
  pixelated: true, // crisp pixels when zoomed in
});
engine.removeImage(1); // frees the texture
```

The engine keeps a reference to each source, so that it can upload them again after a lost WebGL context. Do not close an `ImageBitmap` before `removeImage`.

## Many changes at once

`batch` sends everything in one WASM call. It applies all of it, or nothing if something is invalid.

```ts
engine.batch((batch) => {
  batch.clear();
  for (const [index, { x, y }] of points.entries()) {
    batch.upsertEllipse(index + 1, {
      rx: 4,
      ry: 4,
      transform: Affine2D.translate(x, y),
      fill: '#000',
    });
  }
});
```

## Camera and input

Screen coordinates are CSS pixels from the top left of the canvas.

```ts
canvas.addEventListener('wheel', (event) => {
  event.preventDefault();
  engine.zoomAtScreen(Math.exp(-event.deltaY / 500), event.offsetX, event.offsetY);
  engine.render();
});

canvas.addEventListener('click', (event) => {
  const id = engine.hitTest(event.offsetX, event.offsetY); // number or null
});

window.addEventListener('resize', () => {
  engine.resize(canvas.clientWidth, canvas.clientHeight);
  engine.render();
});
```

Both hit tests take a tolerance in CSS pixels, which makes thin strokes and open paths easy to pick at any zoom. Fills are always tested exactly.

```ts
engine.hitTest(x, y, 4); // topmost node
engine.hitTestAll(x, y, 4); // every node, topmost first
```

Scenes with thousands of visible shapes, or with paths that cover the screen several times, are drawn into a texture once and copied from there, so panning stays cheap. To keep zooming just as smooth, tell the engine when the camera is moving:

```ts
let settleTimer = 0;

canvas.addEventListener('wheel', (event) => {
  engine.setInteractive(true); // may stretch the copy instead of redrawing it
  engine.zoomAtScreen(Math.exp(-event.deltaY * 0.0015), event.offsetX, event.offsetY);
  engine.render();

  clearTimeout(settleTimer);
  settleTimer = setTimeout(() => {
    engine.setInteractive(false);
    engine.render(); // sharp again
  }, 140);
});
```

When dragging or editing a selection inside a dense scene, mark the moving nodes active so static layers below and above them stay cached in offscreen textures:

```ts
// On drag start
engine.setActiveNodes([selectedId]);

// On pointermove
engine.setTransform(selectedId, nextTransform);
engine.render();

// On drag end
engine.setActiveNodes([]);
engine.render();
```

## Reading pixels

`readPixels` draws a frame and returns part of it as straight RGBA bytes, ready for `ImageData`. It takes device pixels from the top left. Whatever is outside of the canvas is transparent.

```ts
const [r, g, b] = engine.readPixels(x * devicePixelRatio, y * devicePixelRatio, 1, 1);

const pixels = engine.readPixels(0, 0, 256, 256, { background: '#fff' });
const thumbnail = new ImageData(pixels, 256, 256);
```

The engine also runs on an `OffscreenCanvas`, in a worker too. Its size counts as device pixels unless you pass a `dpr`.

## Lost contexts

A lost WebGL context restores itself, uploads its images again, and redraws.

## Loading the WASM file

Vite and other bundlers that understand `new URL(..., import.meta.url)` need no setup for production builds. Vite's dev server has to leave the package alone:

```ts
// vite.config.ts
export default { optimizeDeps: { exclude: ['@aikhe/plate'] } };
```

Anywhere else, host `@aikhe/plate/wasm/plate_wasm_bg.wasm` yourself and pass its address as `wasmUrl`.

## License

MIT
