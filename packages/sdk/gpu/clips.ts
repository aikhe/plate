import { Affine2D, parseSvgPath, type BatchBuilder } from '../src/index.js';
import { check, compare, createEngine, expect, finish, reference, render } from './harness.js';

const CANVAS = 160;

const STAR = 'M80 12 L98 58 L148 58 L108 88 L122 138 L80 108 L38 138 L52 88 L12 58 L62 58 Z';
const DONUT = 'M20 20 H140 V140 H20 Z M50 50 H110 V110 H50 Z';
const CIRCLE = 'M135 80 A55 55 0 1 0 25 80 A55 55 0 1 0 135 80 Z';

interface ClipSample {
  name: string;
  drawRef: (ctx: OffscreenCanvasRenderingContext2D) => void;
  build: (batch: BatchBuilder) => void;
}

const SAMPLES: ClipSample[] = [
  {
    name: 'star clip over rect',
    drawRef(ctx) {
      ctx.save();
      ctx.clip(new Path2D(STAR));
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, CANVAS, CANVAS);
      ctx.restore();
    },
    build(batch) {
      batch
        .upsertGroup(1, { clipPath: parseSvgPath(STAR) })
        .upsertRect(2, { parent: 1, width: CANVAS, height: CANVAS, fill: '#000' });
    },
  },
  {
    name: 'evenodd donut clip with opacity',
    drawRef(ctx) {
      ctx.save();
      ctx.globalAlpha = 0.6;
      ctx.clip(new Path2D(DONUT), 'evenodd');
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, CANVAS, CANVAS);
      ctx.restore();
    },
    build(batch) {
      batch
        .upsertGroup(1, { opacity: 0.6, clipPath: parseSvgPath(DONUT, 'evenodd') })
        .upsertRect(2, { parent: 1, width: CANVAS, height: CANVAS, fill: '#000' });
    },
  },
  {
    name: 'nested rotated circle and star clips',
    drawRef(ctx) {
      ctx.save();
      ctx.translate(80, 80);
      ctx.rotate(0.35);
      ctx.translate(-80, -80);
      ctx.clip(new Path2D(STAR));
      ctx.clip(new Path2D(CIRCLE));
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, CANVAS, CANVAS);
      ctx.restore();
    },
    build(batch) {
      const turn = Affine2D.compose(
        Affine2D.translate(80, 80),
        Affine2D.rotate(0.35),
        Affine2D.translate(-80, -80),
      );
      batch
        .upsertGroup(1, { transform: turn, clipPath: parseSvgPath(STAR) })
        .upsertGroup(2, { parent: 1, clipPath: parseSvgPath(CIRCLE) })
        .upsertRect(3, { parent: 2, width: CANVAS, height: CANVAS, fill: '#000' });
    },
  },
];

export function addClipChecks() {
  for (const sample of SAMPLES) {
    check(`clip: ${sample.name}`, async (note) => {
      const actual = await render(CANVAS, sample.build);
      const expected = reference(CANVAS, sample.drawRef);
      const { mean, max, weight } = compare(actual, expected);
      note(`mean ${(mean * 100).toFixed(2)}%, max ${(max * 100).toFixed(1)}%, weight ${weight.toFixed(3)}`);
      expect(mean < 0.015, `mean error ${(mean * 100).toFixed(2)}% too high`);
      expect(Math.abs(weight - 1) < 0.03, `weight ${weight.toFixed(3)} drifted`);
    });
  }

  check('clip: hit-test respects evenodd donut clip', async (note) => {
    const engine = await createEngine(CANVAS);
    engine.batch((batch) => {
      batch
        .upsertGroup(1, { clipPath: parseSvgPath(DONUT, 'evenodd') })
        .upsertRect(2, { parent: 1, width: CANVAS, height: CANVAS, fill: '#000' });
    });
    expect(engine.hitTest(35, 35) === 2, 'inside donut ring should hit');
    expect(engine.hitTest(80, 80) === null, 'inside donut hole should miss');
    expect(engine.hitTest(5, 5) === null, 'outside donut should miss');
    note('ring hit, hole miss, outside miss');
    finish(engine);
  });
}
