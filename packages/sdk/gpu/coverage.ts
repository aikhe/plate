import { Affine2D, parseSvgPath, type BatchBuilder } from '../src/index.js';
import { check, compare, expect, reference, render } from './harness.js';

const CANVAS = 128;
const CELL = 16;
const COLUMNS = CANVAS / CELL;

interface Sample {
  name: string;
  /** SVG path of the shape, `size` wide, around `(0, 0)`. */
  outline: (size: number) => string;
  /** The same shape in Plate. */
  upsert: (batch: BatchBuilder, id: number, size: number, place: Affine2D) => void;
  turn?: number;
}

const rect = (w: number, h: number) => `M${-w / 2} ${-h / 2}H${w / 2}V${h / 2}H${-w / 2}Z`;
const ellipse = (rx: number, ry: number) =>
  `M${rx} 0A${rx} ${ry} 0 0 1 ${-rx} 0A${rx} ${ry} 0 0 1 ${rx} 0Z`;
const rounded = (size: number) => {
  const [half, r] = [size / 2, size * 0.3];
  const corner = (x: number, y: number) => `A${r} ${r} 0 0 1 ${x} ${y}`;
  const inner = half - r;
  return (
    `M${-inner} ${-half}H${inner}${corner(half, -inner)}V${inner}${corner(inner, half)}` +
    `H${-inner}${corner(-half, inner)}V${-inner}${corner(-inner, -half)}Z`
  );
};
const star = (size: number) => {
  const points = Array.from({ length: 10 }, (_, i) => {
    const radius = i % 2 === 0 ? size / 2 : size / 4;
    const angle = (i * Math.PI) / 5 - Math.PI / 2;
    return `${Math.cos(angle) * radius} ${Math.sin(angle) * radius}`;
  });
  return `M${points.join('L')}Z`;
};

const INK = '#000';
const asPath = (name: string, outline: (size: number) => string, turn = 0): Sample => ({
  name,
  outline,
  turn,
  upsert: (batch, id, size, transform) =>
    batch.upsertPath(id, { path: parseSvgPath(outline(size)), transform, fill: INK }),
});
const asRect = (name: string, aspect: number, radius: number, turn = 0): Sample => ({
  name,
  outline: (size) => (radius > 0 ? rounded(size) : rect(size, size * aspect)),
  turn,
  upsert: (batch, id, size, place) =>
    batch.upsertRect(id, {
      width: size,
      height: size * aspect,
      cornerRadius: size * radius,
      transform: Affine2D.compose(place, Affine2D.translate(-size / 2, (-size * aspect) / 2)),
      fill: INK,
    }),
});
const asEllipse = (name: string, aspect: number): Sample => ({
  name,
  outline: (size) => ellipse(size / 2, (size * aspect) / 2),
  upsert: (batch, id, size, transform) =>
    batch.upsertEllipse(id, { rx: size / 2, ry: (size * aspect) / 2, transform, fill: INK }),
});

const SAMPLES: Sample[] = [
  asRect('rect', 1, 0),
  asRect('rect, turned', 1, 0, 0.5),
  asRect('rect, flat', 0.3, 0),
  asRect('rounded rect', 1, 0.3),
  asEllipse('circle', 1),
  asEllipse('ellipse', 0.5),
  asPath('path, square', (size) => rect(size, size)),
  asPath('path, turned', (size) => rect(size, size), 0.5),
  asPath('path, circle', (size) => ellipse(size / 2, size / 2)),
  asPath('path, star', star),
  asPath('path, upright line', (size) => rect(size, 10)),
  asPath('path, flat line', (size) => rect(10, size)),
  asPath('path, diagonal line', (size) => rect(10, size), 0.7),
];

const SIZES = [0.25, 0.5, 1, 1.5, 2, 10];

/** One shape per cell, each with its own offset from the pixel grid. */
const places = Array.from({ length: COLUMNS ** 2 }, (_, i) => {
  const [column, row] = [i % COLUMNS, Math.floor(i / COLUMNS)];
  return [(column + 0.5) * CELL + column / COLUMNS, (row + 0.5) * CELL + row / COLUMNS] as const;
});

export function addCoverageChecks() {
  for (const { name, outline, upsert, turn = 0 } of SAMPLES) {
    check(`coverage: ${name}`, async (note) => {
      const worst: string[] = [];
      for (const size of SIZES) {
        const actual = await render(CANVAS, (batch) =>
          places.forEach(([x, y], i) => {
            const place = Affine2D.compose(Affine2D.translate(x, y), Affine2D.rotate(turn));
            upsert(batch, i + 1, size, place);
          }),
        );
        const path = new Path2D(outline(size));
        const expected = reference(CANVAS, (context) => {
          for (const [x, y] of places) {
            context.save();
            context.translate(x, y);
            context.rotate(turn);
            context.fill(path);
            context.restore();
          }
        });
        const { mean, max, weight } = compare(actual, expected);
        const line = [mean, max, weight].map((value) => value.toFixed(3)).join('  ');
        note(`${String(size).padEnd(5)} mean, max, weight: ${line}`);
        // Pixels count as upright along the shape's own axes, which is further off for turned ones. Two
      // rays have to do for large paths.
      const limit = turn === 0 && size < 3 ? 0.015 : 0.035;
      if (mean > limit || Math.abs(weight - 1) > 0.08) worst.push(`${size}px`);
      }
      expect(worst.length === 0, `Too far off at ${worst.join(', ')}`);
    });
  }
}
