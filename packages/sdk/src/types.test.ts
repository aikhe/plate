import { describe, expect, test } from 'bun:test';
import { Affine2D, parseColor } from './types.js';

describe('parseColor', () => {
  test.each([
    ['#f00', [1, 0, 0, 1]],
    ['#0F08', [0, 1, 0, 0x88 / 255]],
    ['#336699', [0.2, 0.4, 0.6, 1]],
    ['#33669900', [0.2, 0.4, 0.6, 0]],
  ])('reads %s', (hex, expected) => {
    expect(parseColor(hex)).toEqual(expected as [number, number, number, number]);
  });

  test('passes tuples through', () => {
    expect(parseColor([0.1, 0.2, 0.3, 0.4])).toEqual([0.1, 0.2, 0.3, 0.4]);
  });

  test.each(['red', '#12', '#12345', '#ggg', '123456', ''])('rejects "%s"', (color) => {
    expect(() => parseColor(color)).toThrow(TypeError);
  });
});

describe('Affine2D', () => {
  const { apply, compose, invert, rotate, scale, translate } = Affine2D;

  test('composes right to left, like an SVG transform list', () => {
    const transform = compose(translate(10, 0), scale(2, 3));
    expect(transform).toEqual([2, 0, 0, 3, 10, 0]);
    expect(apply(transform, { x: 1, y: 1 })).toEqual({ x: 12, y: 3 });
    expect(compose()).toEqual(Affine2D.identity());
  });

  test('rotates clockwise on screen', () => {
    const { x, y } = apply(rotate(Math.PI / 2), { x: 1, y: 0 });
    expect(x).toBeCloseTo(0);
    expect(y).toBeCloseTo(1);
  });

  test('inverts, unless the matrix is flat', () => {
    const transform = compose(translate(30, -12), rotate(0.7), [2, 0.3, -0.5, 0.5, 4, 5]);
    const inverse = invert(transform);
    if (!inverse) throw new Error('expected an inverse');
    const { x, y } = apply(inverse, apply(transform, { x: 17, y: -3 }));
    expect(x).toBeCloseTo(17);
    expect(y).toBeCloseTo(-3);
    expect(invert(scale(0, 1))).toBeNull();
  });
});
