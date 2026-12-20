import { Affine2D } from '../src/index.js';
import { check, createEngine, expect, finish } from './harness.js';

const CANVAS = 160;

async function loadFont(): Promise<Uint8Array | null> {
  const response = await fetch('/test-font.ttf');
  if (!response.ok) return null;
  return new Uint8Array(await response.arrayBuffer());
}

export function addTextChecks() {
  check('text: GPU Slug glyphs render crisp at 100% and 2000% zoom with hit-testing', async (note) => {
    const font = await loadFont();
    expect(font !== null, 'No system TTF font available for GPU text check');

    const engine = await createEngine(CANVAS);
    engine.setBackground('#fff');
    engine.registerFont(1, font!);
    engine.batch((batch) => {
      batch.upsertText(1, {
        fontId: 1,
        text: 'O',
        fontSize: 120,
        transform: Affine2D.translate(20, 10),
        fill: '#111',
      });
    });

    const pixels = engine.readPixels(0, 0, CANVAS, CANVAS, { background: '#fff' });
    let dark = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      if (pixels[i]! < 64) dark += 1;
    }
    expect(dark > 800, `expected dark glyph pixels for 'O', got ${dark}`);

    // Find an interior dark pixel on the glyph ring and verify hit-testing hits its center,
    // while the hollow counter misses.
    let hitFound = false;
    for (let y = 20; y < 140 && !hitFound; y += 2) {
      for (let x = 20; x < 140; x += 2) {
        if (
          pixels[(y * CANVAS + x) * 4]! < 24 &&
          pixels[((y - 1) * CANVAS + x) * 4]! < 24 &&
          pixels[((y + 1) * CANVAS + x) * 4]! < 24
        ) {
          expect(
            engine.hitTest(x + 0.5, y + 0.5) === 1,
            `expected hit on dark glyph pixel (${x + 0.5}, ${y + 0.5})`,
          );
          hitFound = true;
          break;
        }
      }
    }
    expect(hitFound, 'should find a hit pixel on the glyph');
    // Center of 'O' is hollow white and must miss hit-testing.
    const cx = 66;
    const cy = 74;
    expect(pixels[(cy * CANVAS + cx) * 4]! > 240, 'center of O should be hollow white');
    expect(engine.hitTest(cx, cy) === null, 'center hole of O should miss hitTest');

    // Zoom 20x (2000%) into the curved edge and ensure Slug stays crisp (no blocky stepping).
    engine.setCamera({ x: 26, y: 56, zoom: 20 });
    const zoomed = engine.readPixels(0, 0, CANVAS, CANVAS, { background: '#fff' });
    let zoomedDark = 0;
    let zoomedLight = 0;
    for (let i = 0; i < zoomed.length; i += 4) {
      if (zoomed[i]! < 40) zoomedDark += 1;
      else if (zoomed[i]! > 220) zoomedLight += 1;
    }
    expect(zoomedDark > 200 && zoomedLight > 200, '2000% zoom should show sharp glyph boundary');
    note(`100% dark px ${dark}, 2000% dark/light ${zoomedDark}/${zoomedLight}, counter hole missed`);
    finish(engine);
  });

  check('text: wrapped, gradient-filled, drop-shadowed text renders cleanly', async (note) => {
    const font = await loadFont();
    expect(font !== null, 'No system TTF font available for GPU text check');

    const engine = await createEngine(CANVAS);
    engine.setBackground('#fff');
    engine.registerFont(1, font!);
    engine.batch((batch) => {
      batch.upsertText(1, {
        fontId: 1,
        text: 'Hello Plate GPU Text',
        fontSize: 28,
        maxWidth: 120,
        align: 'center',
        transform: Affine2D.translate(20, 16),
        fill: {
          type: 'linear',
          start: { x: 0, y: 0 },
          end: { x: 1, y: 1 },
          stops: [
            { offset: 0, color: '#e63946' },
            { offset: 1, color: '#1d3557' },
          ],
        },
        effects: [{ type: 'drop-shadow', dx: 2, dy: 3, blur: 2, color: [0, 0, 0, 0.4] }],
      });
    });

    const pixels = engine.readPixels(0, 0, CANVAS, CANVAS, { background: '#fff' });
    let colored = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      if (pixels[i]! < 245 || pixels[i + 1]! < 245 || pixels[i + 2]! < 245) colored += 1;
    }
    expect(colored > 600, `expected wrapped gradient+shadow text pixels, got ${colored}`);
    note(`wrapped gradient+shadow non-white pixels: ${colored}`);
    finish(engine);
  });
}
