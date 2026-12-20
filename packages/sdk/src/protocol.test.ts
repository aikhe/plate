import { describe, expect, test } from 'bun:test';
import { parseSvgPath, PathBuilder } from './path.js';
import { BatchBuilder } from './protocol.js';
import { Affine2D } from './types.js';

const IDENTITY = [1, 0, 0, 1, 0, 0];
const RED = [0, 1, 0, 0, 1];

const encode = (build: (batch: BatchBuilder) => void) => {
  const batch = new BatchBuilder();
  build(batch);
  const { ops, floats } = batch.encode();
  return { ops: Array.from(ops), floats: Array.from(floats) };
};

describe('BatchBuilder', () => {
  // The same batch as `decodes_every_command` in protocol.rs.
  test('writes every command as protocol.rs reads it', () => {
    const { ops, floats } = encode((batch) =>
      batch
        .clear()
        .upsertFrame(2 ** 40, {
          width: 100,
          height: 50,
          cornerRadius: [4, 3, 2, 1],
          background: '#fff',
          clip: true,
          opacity: 0.5,
        })
        .upsertRect(2, {
          parent: 2 ** 40,
          zOrder: -3,
          opacity: 0.5,
          width: 10,
          height: 20,
          cornerRadius: [1, 2, 3, 4],
          fill: '#f00',
          stroke: {
            paint: '#f00',
            width: 2,
            position: 'inside',
            join: 'round',
            cap: 'square',
            miterLimit: 8,
            dashArray: [6, 3],
            dashOffset: -1,
          },
        })
        .upsertEllipse(3, { rx: 5, ry: 6, visible: false, opacity: 0.5 })
        .upsertPath(4, {
          visible: false,
          opacity: 0.5,
          path: parseSvgPath('M0 1 L2 3 Q4 5 6 7 C8 9 10 11 12 13 Z', 'evenodd'),
          fill: { type: 'solid', color: [1, 0, 0, 1] },
        })
        .setTransform(2, Affine2D.translate(7, 8))
        .remove(3)
        .upsertImage(5, {
          parent: 6,
          zOrder: 1,
          opacity: 0.5,
          imageId: 0x01020304,
          width: 64,
          height: 32,
          uv: [0.25, 0, 1, 0.5],
          pixelated: true,
        })
        .upsertGroup(6, { zOrder: 2, opacity: 0.5 }),
    );

    // prettier-ignore
    expect(ops).toEqual([
      7, 0, 0, 0,
      // opcode, flags, fill_len, stroke_len, reserved, z_order, id, parent
      1, 1 | 2 | 8, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0,          0, 0, 0, 0, 0, 1, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
      2, 1, 5, 0,         14, 0, 0, 0,  253, 255, 255, 255,  2, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 1, 0, 0,
      3, 0, 0, 0,          0, 0, 0, 0,  0, 0, 0, 0,          3, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
      4, 16, 5, 0,         0, 0, 0, 0,  0, 0, 0, 0,          4, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
      // command_count, commands
      5, 0, 0, 0,  0, 1, 2, 3,  4, 0, 0, 0,
      5, 0, 0, 0,  2, 0, 0, 0, 0, 0, 0, 0,
      6, 0, 0, 0,  3, 0, 0, 0, 0, 0, 0, 0,
      8, 1 | 32, 0, 0,     0, 0, 0, 0,  1, 0, 0, 0,          5, 0, 0, 0, 0, 0, 0, 0,  6, 0, 0, 0, 0, 0, 0, 0,
      // image_id
      4, 3, 2, 1,
      9, 1, 0, 0,          0, 0, 0, 0,  2, 0, 0, 0,          6, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    // prettier-ignore
    expect(floats).toEqual([
      ...IDENTITY, 0.5,  100, 50, 1, 1, 1, 1, 4, 3, 2, 1,
      ...IDENTITY, 0.5,  10, 20, 1, 2, 3, 4,  ...RED,  2, 1, 1, 2, 8, -1, 2, 6, 3, ...RED,
      ...IDENTITY, 0.5,  5, 6,
      ...IDENTITY, 0.5,  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,  ...RED,
      1, 0, 0, 1, 7, 8,
      ...IDENTITY, 0.5,  64, 32, 0.25, 0, 1, 0.5,
      ...IDENTITY, 0.5,
    ]);
  });

  test('leaves out what images, groups, and frames do not need', () => {
    const { ops, floats } = encode((batch) =>
      batch
        .upsertImage(1, { imageId: 0xffffffff, width: 2, height: 3 })
        .upsertGroup(2)
        .upsertFrame(3, { width: 4, height: 5, cornerRadius: 6 }),
    );
    expect([ops[1], ops.slice(28, 32), ops.length]).toEqual([1, [255, 255, 255, 255], 88]);
    // prettier-ignore
    expect(floats).toEqual([
      ...IDENTITY, 1,  2, 3, 0, 0, 1, 1,
      ...IDENTITY, 1,
      ...IDENTITY, 1,  4, 5, 0, 0, 0, 0, 6, 6, 6, 6,
    ]);
  });

  test('writes gradients, with the focal point at the center by default', () => {
    const stops = [
      { offset: 0, color: '#fff' },
      { offset: 1, color: [0, 0, 0, 0.5] },
    ] as const;
    const size = { width: 1, height: 1 };
    const { ops, floats } = encode((batch) =>
      batch
        .upsertRect(1, {
          ...size,
          fill: { type: 'linear', start: { x: 0, y: 0.25 }, end: { x: 1, y: 0.5 }, stops },
          stroke: {
            width: 3,
            paint: {
              type: 'radial',
              center: { x: 0.5, y: 0.5 },
              radius: 0.25,
              stops,
              transform: [2, 0, 0, 2, 4, 5],
            },
          },
        })
        .upsertRect(2, {
          ...size,
          fill: { type: 'radial', center: { x: 1, y: 2 }, focal: { x: 3, y: 4 }, radius: 5, stops },
        }),
    );
    expect(ops.slice(2, 6)).toEqual([21, 0, 29, 0]);
    expect(ops.slice(30, 34)).toEqual([22, 0, 0, 0]);
    const ramp = [0, 1, 1, 1, 1, 1, 0, 0, 0, 0.5];
    // prettier-ignore
    expect(floats.slice(13, 13 + 21 + 29)).toEqual([
      1,  0, 0.25, 1, 0.5,  ...IDENTITY,  ...ramp,
      3, 0, 0, 0, 4, 0, 0,
      2,  0.5, 0.5, 0.5, 0.5, 0.25,  2, 0, 0, 2, 4, 5,  ...ramp,
    ]);
    expect(floats.slice(-22)).toEqual([2, 1, 2, 3, 4, 5, ...IDENTITY, ...ramp]);
  });

  test('sets frame flags', () => {
    const size = { width: 1, height: 1 };
    const flags = (options: object) =>
      encode((batch) => batch.upsertFrame(1, { ...size, ...options })).ops[1];
    expect(flags({})).toBe(1);
    expect(flags({ checkerboard: true, visible: false })).toBe(4);
    expect(flags({ background: '#0000' })).toBe(1 | 8);
  });

  test('stays aligned while growing', () => {
    const { ops, floats } = encode((batch) => {
      for (let id = 1; id <= 500; id++) {
        const path = new PathBuilder().moveTo(id, 0);
        for (let i = 0; i < id % 7; i++) path.lineTo(id, i);
        batch.upsertPath(id, { path: path.build() });
      }
    });
    const bytes = Uint8Array.from(ops);
    const view = new DataView(bytes.buffer);
    let [op, float] = [0, 0];
    for (let id = 1; id <= 500; id++) {
      const count = view.getUint32(op + 28, true);
      expect([view.getUint32(op + 12, true), count]).toEqual([id, 1 + (id % 7)]);
      expect(floats[float + 7]).toBe(id);
      op += 32 + Math.ceil(count / 4) * 4;
      float += 7 + count * 2;
    }
    expect([op, float]).toEqual([ops.length, floats.length]);
  });

  test('rejects bad input without writing anything', () => {
    const batch = new BatchBuilder().remove(1);
    const size = { width: 1, height: 1 };
    for (const id of [0, -1, 1.5, Number.NaN, 2 ** 53]) {
      expect(() => batch.remove(id)).toThrow(RangeError);
    }
    for (const imageId of [-1, 1.5, Number.NaN, 2 ** 32]) {
      expect(() => batch.upsertImage(1, { ...size, imageId })).toThrow(RangeError);
    }
    expect(() => batch.upsertImage(0, { ...size, imageId: 1 })).toThrow(RangeError);
    expect(() => batch.upsertRect(1, { ...size, parent: 0 })).toThrow(RangeError);
    expect(() => batch.upsertRect(1, { ...size, fill: 'red' })).toThrow(TypeError);
    expect(() => batch.upsertFrame(1, { ...size, background: 'red' })).toThrow(TypeError);
    const dashArray = Array.from({ length: 2 ** 16 }, () => 1);
    const stroke = { paint: '#000', width: 1, dashArray };
    expect(() => batch.upsertRect(1, { ...size, stroke })).toThrow(RangeError);
    expect(batch.encode().ops).toHaveLength(12);
    expect(batch.encode().floats).toHaveLength(0);
  });

  test('writes group clipPath with clip and even-odd flags', () => {
    const { ops, floats } = encode((batch) =>
      batch.upsertGroup(1, {
        clipPath: parseSvgPath('M0 0 L10 0 L10 10 Z', 'evenodd'),
      }),
    );
    expect(ops[0]).toBe(9);
    expect(ops[1]).toBe(1 | 2 | 16);
    expect(ops.slice(28)).toEqual([4, 0, 0, 0, 0, 1, 1, 4]);
    expect(floats).toEqual([...IDENTITY, 1, 0, 0, 10, 0, 10, 10]);
  });

  test('writes blendMode and effects in header bytes 6..7 and trailing floats', () => {
    const { ops, floats } = encode((batch) =>
      batch.upsertRect(1, {
        width: 20,
        height: 30,
        blendMode: 'multiply',
        effects: [
          { type: 'layer-blur', radius: 4 },
          { type: 'drop-shadow', dx: 5, dy: 6, blur: 7, spread: 2, color: '#00000080' },
        ],
      }),
    );
    expect(ops[6]).toBe(1); // multiply
    expect(ops[7]).toBe(11); // 2 (blur) + 9 (drop-shadow)
    expect(floats.slice(-11)).toEqual([0, 4, 1, 5, 6, 7, 2, 0, 0, 0, Math.fround(128 / 255)]);
  });

  test('writes text command with font id, UTF-8 bytes, and layout floats', () => {
    const { ops, floats } = encode((batch) =>
      batch.upsertText(1, {
        fontId: 7,
        text: 'Hi!',
        fontSize: 24,
        lineHeight: 30,
        letterSpacing: 1.5,
        maxWidth: 200,
        align: 'center',
        fill: '#f00',
      }),
    );
    expect(ops[0]).toBe(10);
    // font_id = 7, byte_len = 3, "Hi!\0"
    expect(ops.slice(28)).toEqual([7, 0, 0, 0, 3, 0, 0, 0, 72, 105, 33, 0]);
    expect(floats).toEqual([...IDENTITY, 1, 24, 30, 1.5, 200, 1, ...RED]);
  });
});
