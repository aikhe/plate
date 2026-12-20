import { Affine2D, type BlendMode } from '../src/index.js';
import { check, createEngine, expect, finish } from './harness.js';

const CANVAS = 128;

const BLEND_MODES: readonly BlendMode[] = [
  'multiply',
  'screen',
  'overlay',
  'darken',
  'lighten',
  'color-dodge',
  'color-burn',
  'hard-light',
  'soft-light',
  'difference',
  'exclusion',
  'hue',
  'saturation',
  'color',
  'luminosity',
];

function canvas2dRgba(
  size: number,
  draw: (ctx: OffscreenCanvasRenderingContext2D) => void,
): Uint8ClampedArray {
  const ctx = new OffscreenCanvas(size, size).getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('No 2D canvas');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, size, size);
  draw(ctx);
  return ctx.getImageData(0, 0, size, size).data;
}

function compareRgba(actual: Uint8ClampedArray, expected: Uint8ClampedArray) {
  let sum = 0;
  let max = 0;
  let far = 0;
  const pixels = actual.length / 4;
  for (let i = 0; i < actual.length; i += 4) {
    const diff = Math.max(
      Math.abs(actual[i]! - expected[i]!),
      Math.abs(actual[i + 1]! - expected[i + 1]!),
      Math.abs(actual[i + 2]! - expected[i + 2]!),
    );
    sum += diff;
    if (diff > max) max = diff;
    if (diff > 6) far += 1;
  }
  return { mean: sum / pixels, max, far };
}

export function addEffectChecks() {
  check('blend: all 15 W3C blend modes match Canvas 2D', async (note) => {
    let worstMax = 0;
    let worstMode = '';
    for (const mode of BLEND_MODES) {
      const engine = await createEngine(CANVAS);
      engine.setBackground('#fff');
      engine.batch((batch) => {
        batch
          .upsertRect(1, {
            width: 80,
            height: 80,
            transform: Affine2D.translate(16, 16),
            fill: '#d9534f',
          })
          .upsertRect(2, {
            width: 80,
            height: 80,
            transform: Affine2D.translate(36, 36),
            fill: '#337ab7',
            opacity: 0.75,
            blendMode: mode,
          });
      });
      const actual = engine.readPixels(0, 0, CANVAS, CANVAS, { background: '#fff' });
      finish(engine);

      const expected = canvas2dRgba(CANVAS, (ctx) => {
        ctx.fillStyle = '#d9534f';
        ctx.fillRect(16, 16, 80, 80);
        ctx.save();
        ctx.globalCompositeOperation = mode as GlobalCompositeOperation;
        ctx.globalAlpha = 0.75;
        ctx.fillStyle = '#337ab7';
        ctx.fillRect(36, 36, 80, 80);
        ctx.restore();
      });
      const { max, far } = compareRgba(actual, expected);
      if (max > worstMax) {
        worstMax = max;
        worstMode = mode;
      }
      expect(far === 0, `blend ${mode}: ${far} pixels > 6/255 (max ${max})`);
    }
    note(`15 modes tested, worst max diff ${worstMax}/255 (${worstMode})`);
  });

  check('effect: layer-blur matches Canvas 2D blur filter', async (note) => {
    const engine = await createEngine(CANVAS);
    engine.setBackground('#fff');
    engine.batch((batch) => {
      batch.upsertRect(1, {
        width: 48,
        height: 48,
        transform: Affine2D.translate(40, 40),
        fill: '#1d3557',
        effects: [{ type: 'layer-blur', radius: 6 }],
      });
    });
    const actual = engine.readPixels(0, 0, CANVAS, CANVAS, { background: '#fff' });
    finish(engine);

    const expected = canvas2dRgba(CANVAS, (ctx) => {
      ctx.save();
      ctx.filter = 'blur(6px)';
      ctx.fillStyle = '#1d3557';
      ctx.fillRect(40, 40, 48, 48);
      ctx.restore();
    });
    const { mean, max } = compareRgba(actual, expected);
    note(`mean ${mean.toFixed(2)}/255, max ${max}/255`);
    expect(mean < 1.5, `blur mean error ${mean.toFixed(2)} too high`);
    expect(max <= 8, `blur max error ${max} too high`);
  });

  check('effect: drop-shadow matches Canvas 2D drop-shadow filter', async (note) => {
    const engine = await createEngine(CANVAS);
    engine.setBackground('#fff');
    engine.batch((batch) => {
      batch.upsertRect(1, {
        width: 44,
        height: 44,
        transform: Affine2D.translate(32, 32),
        fill: '#e63946',
        effects: [
          {
            type: 'drop-shadow',
            dx: 12,
            dy: 10,
            blur: 5,
            color: [0, 0, 0, 0.5],
          },
        ],
      });
    });
    const actual = engine.readPixels(0, 0, CANVAS, CANVAS, { background: '#fff' });
    finish(engine);

    const expected = canvas2dRgba(CANVAS, (ctx) => {
      ctx.save();
      ctx.filter = 'drop-shadow(12px 10px 5px rgba(0, 0, 0, 0.5))';
      ctx.fillStyle = '#e63946';
      ctx.fillRect(32, 32, 44, 44);
      ctx.restore();
    });
    const { mean, max } = compareRgba(actual, expected);
    note(`mean ${mean.toFixed(2)}/255, max ${max}/255`);
    expect(mean < 1.5, `drop-shadow mean error ${mean.toFixed(2)} too high`);
    expect(max <= 8, `drop-shadow max error ${max} too high`);
  });

  check('effect: drop-shadow spread expands silhouette', async (note) => {
    const engine = await createEngine(CANVAS);
    engine.setBackground('#fff');
    engine.batch((batch) => {
      batch.upsertRect(1, {
        width: 40,
        height: 40,
        transform: Affine2D.translate(44, 44),
        fill: '#e63946',
        effects: [{ type: 'drop-shadow', dx: 0, dy: 0, blur: 0, spread: 8, color: '#000' }],
      });
    });
    // Pixel 4px outside the red rect (at x=40, y=64) should be black from spread=8.
    const ring = engine.readPixels(40, 64, 1, 1, { background: '#fff' });
    // Pixel 12px outside (at x=32, y=64) should be white.
    const outer = engine.readPixels(32, 64, 1, 1, { background: '#fff' });
    // Center pixel (64, 64) should be red on top of the shadow.
    const center = engine.readPixels(64, 64, 1, 1, { background: '#fff' });
    finish(engine);
    expect(ring[0] === 0 && ring[1] === 0 && ring[2] === 0, `expected black spread, got ${ring}`);
    expect(outer[0] === 255 && outer[1] === 255 && outer[2] === 255, `expected white outside, got ${outer}`);
    expect(center[0] === 0xe6 && center[1] === 0x39 && center[2] === 0x46, `expected red center, got ${center}`);
    note('spread ring black, outside white, center red');
  });
}
