// Mirrors `crates/plate-wasm/src/protocol.rs`, which documents the format.

import {
  Affine2D,
  parseColor,
  type BlendMode,
  type Color,
  type CornerRadius,
  type Effect,
  type EllipseOptions,
  type FrameOptions,
  type GradientStop,
  type GroupOptions,
  type ImageId,
  type ImageOptions,
  type NodeId,
  type NodeOptions,
  type Paint,
  type PathOptions,
  type RectOptions,
  type Stroke,
  type TextAlign,
  type TextOptions,
} from './types.js';

export const Opcode = {
  UpsertFrame: 1,
  UpsertRect: 2,
  UpsertEllipse: 3,
  UpsertPath: 4,
  SetTransform: 5,
  Remove: 6,
  Clear: 7,
  UpsertImage: 8,
  UpsertGroup: 9,
  UpsertText: 10,
} as const;

type Opcode = (typeof Opcode)[keyof typeof Opcode];

export const NodeFlag = {
  Visible: 1,
  Clip: 2,
  Checkerboard: 4,
  Background: 8,
  EvenOdd: 16,
  Pixelated: 32,
} as const;

const PAINT_KIND = { solid: 0, linear: 1, radial: 2 } as const;
const STROKE_POSITION = { center: 0, inside: 1, outside: 2 } as const;
const STROKE_JOIN = { miter: 0, round: 1, bevel: 2 } as const;
const STROKE_CAP = { butt: 0, round: 1, square: 2 } as const;
const BLEND_MODE: Record<BlendMode, number> = {
  normal: 0,
  multiply: 1,
  screen: 2,
  overlay: 3,
  darken: 4,
  lighten: 5,
  'color-dodge': 6,
  'color-burn': 7,
  'hard-light': 8,
  'soft-light': 9,
  difference: 10,
  exclusion: 11,
  hue: 12,
  saturation: 13,
  color: 14,
  luminosity: 15,
};

const TEXT_ALIGN: Record<TextAlign, number> = { left: 0, center: 1, right: 2 };
const UTF8_ENCODER = new TextEncoder();

const UPSERT_BYTES = 28;
const MAX_U8 = 0xff;
const MAX_U16 = 0xffff;
const MAX_U32 = 0xffff_ffff;

/** The two streams `PlateWasmEngine.apply_commands` takes. */
export interface EncodedBatch {
  ops: Uint8Array;
  floats: Float32Array;
}

/**
 * Collects scene changes to apply in one WASM call. Get one from `engine.batch`.
 *
 * A command that throws leaves the batch as it was.
 */
export class BatchBuilder {
  #ops = new DataView(new ArrayBuffer(1024));
  #opsLength = 0;
  #floats = new Float32Array(256);
  #floatsLength = 0;

  upsertFrame(id: NodeId, options: FrameOptions): this {
    const { width, height, cornerRadius, background, clip, checkerboard } = options;
    const flags =
      (clip ? NodeFlag.Clip : 0) |
      (checkerboard ? NodeFlag.Checkerboard : 0) |
      (background ? NodeFlag.Background : 0);
    const color = background ? parseColor(background) : [0, 0, 0, 0];
    const geometry = [width, height, ...color, ...encodeRadii(cornerRadius)];
    return this.#upsert(Opcode.UpsertFrame, id, options, flags, geometry);
  }

  upsertRect(id: NodeId, options: RectOptions): this {
    const { width, height, cornerRadius } = options;
    const geometry = [width, height, ...encodeRadii(cornerRadius)];
    return this.#upsert(Opcode.UpsertRect, id, options, 0, geometry);
  }

  upsertEllipse(id: NodeId, options: EllipseOptions): this {
    return this.#upsert(Opcode.UpsertEllipse, id, options, 0, [options.rx, options.ry]);
  }

  upsertPath(id: NodeId, options: PathOptions): this {
    const { commands, coordinates, fillRule } = options.path;
    const flags = fillRule === 'evenodd' ? NodeFlag.EvenOdd : 0;
    this.#upsert(Opcode.UpsertPath, id, options, flags, coordinates);
    const at = this.#reserveOps(4 + Math.ceil(commands.length / 4) * 4);
    this.#ops.setUint32(at, commands.length, true);
    new Uint8Array(this.#ops.buffer).set(commands, at + 4);
    return this;
  }

  upsertImage(id: NodeId, options: ImageOptions): this {
    const { imageId, width, height, uv = [0, 0, 1, 1], pixelated } = options;
    checkImageId(imageId);
    const flags = pixelated ? NodeFlag.Pixelated : 0;
    this.#upsert(Opcode.UpsertImage, id, options, flags, [width, height, ...uv]);
    this.#ops.setUint32(this.#reserveOps(4), imageId, true);
    return this;
  }

  upsertGroup(id: NodeId, options: GroupOptions = {}): this {
    const clip = options.clipPath;
    if (!clip) return this.#upsert(Opcode.UpsertGroup, id, options, 0, []);
    const flags = NodeFlag.Clip | (clip.fillRule === 'evenodd' ? NodeFlag.EvenOdd : 0);
    this.#upsert(Opcode.UpsertGroup, id, options, flags, clip.coordinates);
    const at = this.#reserveOps(4 + Math.ceil(clip.commands.length / 4) * 4);
    this.#ops.setUint32(at, clip.commands.length, true);
    new Uint8Array(this.#ops.buffer).set(clip.commands, at + 4);
    return this;
  }

  upsertText(id: NodeId, options: TextOptions): this {
    const {
      fontId,
      text,
      fontSize,
      lineHeight = 0,
      letterSpacing = 0,
      maxWidth = 0,
      align = 'left',
    } = options;
    checkImageId(fontId);
    const utf8 = UTF8_ENCODER.encode(text);
    this.#upsert(Opcode.UpsertText, id, options, 0, [
      fontSize,
      lineHeight,
      letterSpacing,
      maxWidth,
      TEXT_ALIGN[align],
    ]);
    const at = this.#reserveOps(8 + Math.ceil(utf8.length / 4) * 4);
    this.#ops.setUint32(at, fontId, true);
    this.#ops.setUint32(at + 4, utf8.length, true);
    new Uint8Array(this.#ops.buffer).set(utf8, at + 8);
    return this;
  }

  /** Moves a node. Does nothing if it does not exist. */
  setTransform(id: NodeId, transform: Affine2D): this {
    this.#pushShort(Opcode.SetTransform, id);
    this.#pushFloats(transform);
    return this;
  }

  /** Removes a node and its descendants. Does nothing if it does not exist. */
  remove(id: NodeId): this {
    this.#pushShort(Opcode.Remove, id);
    return this;
  }

  /** Removes every node, including ones added earlier in the batch. */
  clear(): this {
    const at = this.#reserveOps(4);
    this.#ops.setUint8(at, Opcode.Clear);
    return this;
  }

  /** Views of everything so far. Adding more commands may leave them out of date. */
  encode(): EncodedBatch {
    return {
      ops: new Uint8Array(this.#ops.buffer, 0, this.#opsLength),
      floats: this.#floats.subarray(0, this.#floatsLength),
    };
  }

  #pushShort(opcode: Opcode, id: NodeId) {
    checkId(id);
    const at = this.#reserveOps(12);
    this.#ops.setUint8(at, opcode);
    this.#setId(at + 4, id);
  }

  /** Some shapes have more bytes, which go right after this. */
  #upsert(
    opcode: Opcode,
    id: NodeId,
    options: NodeOptions,
    shapeFlags: number,
    geometry: ArrayLike<number>,
  ): this {
    const {
      parent,
      zOrder = 0,
      transform = Affine2D.identity(),
      visible = true,
      opacity = 1,
      blendMode = 'normal',
    } = options;
    // Everything that can throw comes before the first write.
    checkId(id);
    if (parent !== undefined) checkId(parent);
    const fill = options.fill === undefined ? [] : encodePaint(options.fill);
    const stroke = options.stroke ? encodeStroke(options.stroke) : [];
    const effects = options.effects ? encodeEffects(options.effects) : [];
    if (fill.length > MAX_U16 || stroke.length > MAX_U16) {
      throw new RangeError('A paint has too many stops, or a stroke has too many dashes');
    }
    if (effects.length > MAX_U8) {
      throw new RangeError('A node has too many effects');
    }

    const at = this.#reserveOps(UPSERT_BYTES);
    this.#ops.setUint8(at, opcode);
    this.#ops.setUint8(at + 1, shapeFlags | (visible ? NodeFlag.Visible : 0));
    this.#ops.setUint16(at + 2, fill.length, true);
    this.#ops.setUint16(at + 4, stroke.length, true);
    this.#ops.setUint8(at + 6, BLEND_MODE[blendMode]);
    this.#ops.setUint8(at + 7, effects.length);
    this.#ops.setInt32(at + 8, zOrder, true);
    this.#setId(at + 12, id);
    this.#setId(at + 20, parent ?? 0);

    this.#pushFloats(transform);
    this.#pushFloats([opacity]);
    this.#pushFloats(geometry);
    this.#pushFloats(fill);
    this.#pushFloats(stroke);
    this.#pushFloats(effects);
    return this;
  }

  /** Writes an ID, or 0 for none, as a 64-bit integer. */
  #setId(at: number, id: number) {
    this.#ops.setUint32(at, id >>> 0, true);
    this.#ops.setUint32(at + 4, Math.floor(id / 2 ** 32), true);
  }

  /** Makes room for zeroed bytes and returns where they start. */
  #reserveOps(bytes: number): number {
    const at = this.#opsLength;
    this.#opsLength += bytes;
    if (this.#opsLength > this.#ops.byteLength) {
      const grown = new Uint8Array(Math.max(this.#opsLength, this.#ops.byteLength * 2));
      grown.set(new Uint8Array(this.#ops.buffer));
      this.#ops = new DataView(grown.buffer);
    }
    return at;
  }

  #pushFloats(values: ArrayLike<number>) {
    const at = this.#floatsLength;
    this.#floatsLength += values.length;
    if (this.#floatsLength > this.#floats.length) {
      const grown = new Float32Array(Math.max(this.#floatsLength, this.#floats.length * 2));
      grown.set(this.#floats);
      this.#floats = grown;
    }
    this.#floats.set(values, at);
  }
}

/** Splitting an ID into 32-bit halves would hide a bad one from the WASM layer. */
function checkId(id: NodeId) {
  if (!Number.isSafeInteger(id) || id <= 0) {
    throw new RangeError(`Node IDs must be positive integers, got ${id}`);
  }
}

/** Checks an image ID, which would wrap around when written as a 32-bit integer. */
export function checkImageId(id: ImageId) {
  if (!Number.isInteger(id) || id < 0 || id > MAX_U32) {
    throw new RangeError(`Image IDs must be integers from 0 to ${MAX_U32}, got ${id}`);
  }
}

function encodeRadii(radius: CornerRadius = 0): readonly number[] {
  return typeof radius === 'number' ? [radius, radius, radius, radius] : radius;
}

function encodePaint(paint: Paint | Color): number[] {
  if (typeof paint === 'string' || !('type' in paint)) {
    return [PAINT_KIND.solid, ...parseColor(paint)];
  }
  switch (paint.type) {
    case 'solid':
      return [PAINT_KIND.solid, ...parseColor(paint.color)];
    case 'linear': {
      const { start, end, stops, transform } = paint;
      const line = [start.x, start.y, end.x, end.y];
      return [PAINT_KIND.linear, ...line, ...encodeGradient(stops, transform)];
    }
    case 'radial': {
      const { center, focal = center, radius, stops, transform } = paint;
      const circle = [center.x, center.y, focal.x, focal.y, radius];
      return [PAINT_KIND.radial, ...circle, ...encodeGradient(stops, transform)];
    }
  }
}

function encodeGradient(
  stops: readonly GradientStop[],
  transform: Affine2D = Affine2D.identity(),
): number[] {
  return [...transform, ...stops.flatMap(({ offset, color }) => [offset, ...parseColor(color)])];
}

function encodeStroke(stroke: Stroke): number[] {
  const {
    width,
    position = 'center',
    join = 'miter',
    cap = 'butt',
    miterLimit = 4,
    dashArray = [],
    dashOffset = 0,
  } = stroke;
  return [
    width,
    STROKE_POSITION[position],
    STROKE_JOIN[join],
    STROKE_CAP[cap],
    miterLimit,
    dashOffset,
    dashArray.length,
    ...dashArray,
    ...encodePaint(stroke.paint),
  ];
}

function encodeEffects(effects: readonly Effect[]): number[] {
  const out: number[] = [];
  for (const effect of effects) {
    if (effect.type === 'layer-blur') {
      out.push(0, effect.radius);
    } else {
      out.push(
        1,
        effect.dx,
        effect.dy,
        effect.blur,
        effect.spread ?? 0,
        ...parseColor(effect.color),
      );
    }
  }
  return out;
}
