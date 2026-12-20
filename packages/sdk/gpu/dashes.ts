import { Affine2D, parseSvgPath, type BatchBuilder, type Stroke } from '../src/index.js';
import { check, compare, expect, reference, render } from './harness.js';

const CANVAS = 160;
const INK = '#000';

type Style = Omit<Stroke, 'paint'>;

interface Sample {
  name: string;
  /** SVG path of the shape. */
  outline: string;
  stroke: Style;
  upsert: (batch: BatchBuilder, stroke: Stroke) => void;
  transform?: Affine2D;
}

const TURNED = Affine2D.compose(
  Affine2D.translate(80, 80),
  Affine2D.rotate(0.4),
  Affine2D.translate(-80, -80),
);

const asPath = (name: string, outline: string, stroke: Style): Sample => ({
  name,
  outline,
  stroke,
  upsert: (batch, stroke) => batch.upsertPath(1, { path: parseSvgPath(outline), stroke }),
});

/** A rectangle from 20.5 to 139.5, so its edges are in the middle of pixels. */
const asRect = (name: string, radius: number, stroke: Style, transform?: Affine2D): Sample => {
  const corner = (x: number, y: number) => (radius > 0 ? `a${radius} ${radius} 0 0 1 ${x} ${y}` : '');
  const side = 119 - radius * 2;
  return {
    name,
    outline:
      `M${20.5 + radius} 20.5h${side}${corner(radius, radius)}v${side}${corner(-radius, radius)}` +
      `h${-side}${corner(-radius, -radius)}v${-side}${corner(radius, -radius)}z`,
    stroke,
    transform,
    upsert: (batch, stroke) =>
      batch.upsertRect(1, {
        width: 119,
        height: 119,
        cornerRadius: radius,
        transform: Affine2D.compose(
          transform ?? Affine2D.identity(),
          Affine2D.translate(20.5, 20.5),
        ),
        stroke,
      }),
  };
};

const asEllipse = (name: string, stroke: Style): Sample => ({
  name,
  outline: 'M140 80A60 35 0 0 1 20 80A60 35 0 0 1 140 80Z',
  stroke,
  upsert: (batch, stroke) =>
    batch.upsertEllipse(1, { rx: 60, ry: 35, transform: Affine2D.translate(80, 80), stroke }),
});

const CURVE = 'M20 120C20 20 140 140 140 40';
const ZIGZAG = 'M20 30L140 50L30 90L130 135';

const SAMPLES: Sample[] = [
  asPath('line', 'M20 80.5H140', { width: 6, dashArray: [14, 6] }),
  asPath('cubic, round caps', CURVE, { width: 8, cap: 'round', dashArray: [12, 14] }),
  asPath('quadratic, odd list', 'M20 130Q80 -40 140 130', { width: 5, dashArray: [15, 5, 3] }),
  asPath('zigzag, square caps', ZIGZAG, {
    width: 8,
    cap: 'square',
    dashArray: [40, 20],
    dashOffset: -9,
  }),
  asPath('zigzag, round joins', ZIGZAG, {
    width: 10,
    join: 'round',
    dashArray: [60, 10],
    dashOffset: 25,
  }),
  asPath('dots', CURVE, { width: 8, cap: 'round', dashArray: [0, 14] }),
  asPath('closed', 'M80 20L140 130H20Z', { width: 8, dashArray: [35, 12], dashOffset: 18 }),
  asPath('two subpaths', 'M20 40H140M20 110Q80 60 140 110', { width: 6, dashArray: [17, 9] }),
  asRect('rect', 0, { width: 7, dashArray: [21, 11], dashOffset: 10 }),
  asRect('rect, turned', 0, { width: 7, dashArray: [21, 11], dashOffset: -10 }, TURNED),
  asRect('rounded rect', 25, { width: 6, cap: 'round', dashArray: [16, 12] }),
  asRect('rect, inside', 20, { width: 6, position: 'inside', dashArray: [18, 10] }),
  asRect('rect, outside', 20, { width: 6, position: 'outside', dashArray: [18, 10] }),
  asEllipse('ellipse', { width: 6, dashArray: [13, 8] }),
  asEllipse('ellipse, round caps', { width: 6, cap: 'round', dashArray: [10, 12], dashOffset: -37 }),
  asEllipse('ellipse, inside', { width: 6, position: 'inside', dashArray: [13, 8] }),
  asEllipse('ellipse, invalid list', { width: 6, dashArray: [13, -8] }),
];

/** Draws the sample's stroke with Canvas 2D. One-sided strokes are twice as wide, and clipped. */
function strokeReference(context: OffscreenCanvasRenderingContext2D, sample: Sample) {
  const { position = 'center', width, dashArray, dashOffset = 0, join, cap } = sample.stroke;
  const path = new Path2D(sample.outline);
  context.transform(...(sample.transform ?? Affine2D.identity()));
  if (position !== 'center') {
    const area = new Path2D(sample.outline);
    if (position === 'outside') area.rect(-CANVAS, -CANVAS, CANVAS * 3, CANVAS * 3);
    context.clip(area, 'evenodd');
  }
  context.lineWidth = position === 'center' ? width : width * 2;
  context.lineJoin = join ?? 'miter';
  context.lineCap = cap ?? 'butt';
  context.miterLimit = 4;
  context.setLineDash([...(dashArray ?? [])]);
  context.lineDashOffset = dashOffset;
  context.stroke(path);
}

export function addDashChecks() {
  for (const sample of SAMPLES) {
    check(`dashes: ${sample.name}`, async (note) => {
      const stroke = { ...sample.stroke, paint: INK };
      const shot = `dashes-${sample.name.replaceAll(/\W+/g, '-')}`;
      const actual = await render(CANVAS, (batch) => sample.upsert(batch, stroke), shot);
      const expected = reference(CANVAS, (context) => strokeReference(context, sample));
      const { mean, max, weight } = compare(actual, expected);
      note(`mean, max, weight: ${[mean, max, weight].map((v) => v.toFixed(3)).join('  ')}`);
      // Single pixels are further off where the parts of a stroke meet inside of them.
      expect(mean < 0.03 && max < 0.6 && Math.abs(weight - 1) < 0.01, 'Too far off');
    });
  }

  check('dashes: fill and stroke fade as one', async () => {
    const alpha = await render(CANVAS, (batch) =>
      batch.upsertRect(1, {
        width: 120,
        height: 120,
        transform: Affine2D.translate(20, 20),
        opacity: 0.5,
        fill: INK,
        stroke: { paint: INK, width: 10, dashArray: [20, 20] },
      }),
    );
    const at = (x: number, y: number) => alpha[y * CANVAS + x]!;
    const samples = [at(30, 22), at(50, 22), at(30, 17), at(50, 17)];
    const expected = [0.5, 0.5, 0.5, 0];
    const isClose = samples.every((value, i) => Math.abs(value - expected[i]!) < 0.01);
    expect(isClose, `Got ${samples.join(', ')}`);
  });
}
