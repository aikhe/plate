import { describe, expect, test } from 'bun:test';
import { parseSvgPath, PathBuilder } from './path.js';
import type { PathData } from './types.js';

/** Writes a path as absolute SVG, so expectations stay readable. */
function print({ commands, coordinates }: PathData): string {
  let next = 0;
  return Array.from(commands, (command) => {
    const count = [2, 2, 4, 6, 0][command] ?? 0;
    const values = Array.from(coordinates.subarray(next, next + count), (value) =>
      Number(value.toFixed(3)),
    );
    next += count;
    return ['M', 'L', 'Q', 'C', 'Z'][command] + values.join(' ');
  }).join(' ');
}

const parsed = (d: string) => print(parseSvgPath(d));

/** End points of every cubic. */
const cubicEnds = ({ coordinates }: PathData) =>
  Array.from({ length: (coordinates.length - 2) / 6 }, (_, i) =>
    Array.from(coordinates.subarray(i * 6 + 6, i * 6 + 8)),
  );

describe('PathBuilder', () => {
  test('encodes every command', () => {
    const path = new PathBuilder()
      .moveTo(0, 1)
      .lineTo(2, 3)
      .quadTo(4, 5, 6, 7)
      .cubicTo(8, 9, 10, 11, 12, 13)
      .close()
      .build('evenodd');
    expect(path.commands).toEqual(Uint8Array.of(0, 1, 2, 3, 4));
    expect(path.coordinates).toEqual(Float32Array.from({ length: 14 }, (_, i) => i));
    expect(path.fillRule).toBe('evenodd');
  });

  test('adds shapes as separate contours', () => {
    const path = new PathBuilder()
      .rect(0, 0, 4, 2)
      .polygon([])
      .star(0, 0, 2, 10, 5)
      .circle(5, 5, 1)
      .build();
    expect(print(path)).toStartWith('M0 0 L4 0 L4 2 L0 2 Z M0 -10 L5 0 L0 10 L-5 0 Z M6 5 C');
    expect(Array.from(path.commands).filter((command) => command === 4)).toHaveLength(3);
  });

  test('keeps going after a build', () => {
    const builder = new PathBuilder().moveTo(1, 2);
    const before = builder.build();
    expect(print(builder.lineTo(3, 4).build())).toBe('M1 2 L3 4');
    expect(print(before)).toBe('M1 2');
  });
});

describe('parseSvgPath', () => {
  test('reads absolute and relative commands', () => {
    expect(parsed('M10 20 L30 40 H5 V6 Q1 2 3 4 C1 2 3 4 5 6 Z')).toBe(
      'M10 20 L30 40 L5 40 L5 6 Q1 2 3 4 C1 2 3 4 5 6 Z',
    );
    expect(parsed('m10 20 l30 40 h5 v6 q1 2 3 4 c1 2 3 4 5 6 z')).toBe(
      'M10 20 L40 60 L45 60 L45 66 Q46 68 48 70 C49 72 51 74 53 76 Z',
    );
  });

  test('repeats commands, with lines after a move', () => {
    expect(parsed('m1 1 2 2 3 3')).toBe('M1 1 L3 3 L6 6');
    expect(parsed('M1 1 2 2H3 4')).toBe('M1 1 L2 2 L3 2 L4 2');
  });

  test('reads compact numbers and arc flags', () => {
    expect(parsed('M.5.5-1e1,2E-1L+3.-4')).toBe('M0.5 0.5 L-10 0.2 L3 -4');
    expect(parsed('M0 0a1 1 0 012 0')).toBe(parsed('M0 0 A 1,1 0 0,1 2,0'));
  });

  test('mirrors control points only after the same kind of curve', () => {
    expect(parsed('M0 0 C0 5 5 10 10 10 S20 5 20 0 s5 -5 10 -5')).toBe(
      'M0 0 C0 5 5 10 10 10 C15 10 20 5 20 0 C20 -5 25 -5 30 -5',
    );
    expect(parsed('M0 0 Q5 5 10 0 T20 0 t10 0')).toBe('M0 0 Q5 5 10 0 Q15 -5 20 0 Q25 5 30 0');
    expect(parsed('M0 0 Q5 5 10 0 S20 5 20 0')).toBe('M0 0 Q5 5 10 0 C10 0 20 5 20 0');
    expect(parsed('M0 0 L10 0 T20 0')).toBe('M0 0 L10 0 Q10 0 20 0');
  });

  test('continues from the start of a closed subpath', () => {
    expect(parsed('M10 10 h5 v5 z l1 1 m1 1 h1')).toBe('M10 10 L15 10 L15 15 Z L11 11 M12 12 L13 12');
  });

  test('keeps contours together for holes', () => {
    const path = parseSvgPath('M0 0H10V10H0Z M3 3H7V7H3Z', 'evenodd');
    expect(print(path)).toBe('M0 0 L10 0 L10 10 L0 10 Z M3 3 L7 3 L7 7 L3 7 Z');
    expect(path.fillRule).toBe('evenodd');
  });

  test('picks the arc that the flags ask for', () => {
    const middle = (flags: string) => {
      const { coordinates } = parseSvgPath(`M0 0 A10 10 0 ${flags} 10 10`);
      // Large arcs take three quarter turns, so their second cubic ends opposite of the corner.
      return [(coordinates.length - 2) / 6, coordinates.subarray(6, 8)] as const;
    };
    expect(middle('0 1')).toEqual([1, Float32Array.of(10, 10)]);
    expect(print(parseSvgPath('M0 0 A10 10 0 0 1 10 10'))).toBe('M0 0 C5.523 0 10 4.477 10 10');
    expect(print(parseSvgPath('M0 0 A10 10 0 0 0 10 10'))).toBe('M0 0 C0 5.523 4.477 10 10 10');
    expect(middle('1 1')[0]).toBe(3);
    expect(cubicEnds(parseSvgPath('M0 0 A10 10 0 1 1 10 10'))[1]?.[0]).toBeCloseTo(20);
    expect(cubicEnds(parseSvgPath('M0 0 A10 10 0 1 0 10 10'))[1]?.[1]).toBeCloseTo(20);
  });

  test('keeps tilted arcs on their ellipse', () => {
    // Center (0, 0), radii 20 and 10, tilted by 30 degrees, from one end of the long axis around.
    const tilt = Math.PI / 6;
    const point = (angle: number) => {
      const [x, y] = [20 * Math.cos(angle), 10 * Math.sin(angle)];
      return [x * Math.cos(tilt) - y * Math.sin(tilt), x * Math.sin(tilt) + y * Math.cos(tilt)];
    };
    const path = parseSvgPath(`M${point(0)} A20 10 30 1 1 ${point(Math.PI * 1.5)}`);
    const ends = cubicEnds(path);
    expect(ends).toHaveLength(3);
    ends.forEach(([x = 0, y = 0], i) => {
      const [expectedX = 0, expectedY = 0] = point(((i + 1) * Math.PI) / 2);
      expect(x).toBeCloseTo(expectedX, 4);
      expect(y).toBeCloseTo(expectedY, 4);
    });
  });

  test('handles arcs that are not really arcs', () => {
    expect(parsed('M0 0 A0 5 0 0 1 10 0')).toBe('M0 0 L10 0');
    expect(parsed('M5 5 A5 5 0 0 1 5 5 L6 6')).toBe('M5 5 L6 6');
    // Radii that are too small grow into a half circle.
    expect(parsed('M0 0 A1 1 0 0 1 10 0')).toBe(parsed('M0 0 A5 5 0 0 1 10 0'));
  });

  test('keeps what comes before a mistake', () => {
    expect(parsed('M0 0 L5 5 6 L7 7')).toBe('M0 0 L5 5');
    expect(parsed('M0 0 L5 5 X L7 7')).toBe('M0 0 L5 5');
    expect(parsed('M0 0 L L7 7')).toBe('M0 0');
    for (const d of ['', 'none', 'L5 5', 'M5']) expect(parsed(d)).toBe('');
  });
});
