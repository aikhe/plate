import type { FillRule, PathData, Vec2 } from './types.js';

/** Codes in `PathData.commands`, shared with the WASM layer. */
export const PathCommand = { Move: 0, Line: 1, Quad: 2, Cubic: 3, Close: 4 } as const;

/** Control point distance that makes a cubic follow a quarter circle. */
const KAPPA = 0.5522847498307936;

/** Chainable path builder. Every method adds to the path and returns the builder. */
export class PathBuilder {
  #commands: number[] = [];
  #coordinates: number[] = [];
  #start: Vec2 = { x: 0, y: 0 };
  #pen: Vec2 = { x: 0, y: 0 };

  /** Where the next segment starts. */
  get currentPoint(): Vec2 {
    return this.#pen;
  }

  moveTo(x: number, y: number): this {
    this.#start = { x, y };
    return this.#push(PathCommand.Move, x, y);
  }

  lineTo(x: number, y: number): this {
    return this.#push(PathCommand.Line, x, y);
  }

  quadTo(cx: number, cy: number, x: number, y: number): this {
    return this.#push(PathCommand.Quad, cx, cy, x, y);
  }

  cubicTo(c1x: number, c1y: number, c2x: number, c2y: number, x: number, y: number): this {
    return this.#push(PathCommand.Cubic, c1x, c1y, c2x, c2y, x, y);
  }

  /**
   * Adds an SVG elliptical arc, as cubics of at most a quarter turn. `rotation` is the tilt of the
   * ellipse in degrees. Radii too small to reach the end point grow to fit.
   */
  arcTo(
    rx: number,
    ry: number,
    rotation: number,
    largeArc: boolean,
    sweep: boolean,
    x: number,
    y: number,
  ): this {
    const { x: x0, y: y0 } = this.#pen;
    if (this.#commands.length === 0) this.moveTo(x0, y0);
    if (x0 === x && y0 === y) return this;
    rx = Math.abs(rx);
    ry = Math.abs(ry);
    if (rx === 0 || ry === 0) return this.lineTo(x, y);

    // Endpoint to center conversion: https://www.w3.org/TR/SVG2/implnote.html#ArcImplementationNotes
    const tilt = (rotation * Math.PI) / 180;
    const sin = Math.sin(tilt);
    const cos = Math.cos(tilt);
    const halfX = (x0 - x) / 2;
    const halfY = (y0 - y) / 2;
    const px = cos * halfX + sin * halfY;
    const py = cos * halfY - sin * halfX;

    const reach = (px / rx) ** 2 + (py / ry) ** 2;
    const grow = Math.sqrt(Math.max(1, reach));
    rx *= grow;
    ry *= grow;

    const offset = Math.sqrt(Math.max(0, 1 / reach - 1)) * (largeArc === sweep ? -1 : 1);
    const centerX = (offset * rx * py) / ry;
    const centerY = (-offset * ry * px) / rx;
    const from = Math.atan2((py - centerY) / ry, (px - centerX) / rx);
    const to = Math.atan2((-py - centerY) / ry, (-px - centerX) / rx);
    let turn = to - from;
    if (sweep && turn < 0) turn += Math.PI * 2;
    if (!sweep && turn > 0) turn -= Math.PI * 2;

    const cx = cos * centerX - sin * centerY + (x0 + x) / 2;
    const cy = sin * centerX + cos * centerY + (y0 + y) / 2;
    /** Maps a point around the unit circle to the ellipse. */
    const place = (ux: number, uy: number) =>
      [cx + cos * rx * ux - sin * ry * uy, cy + sin * rx * ux + cos * ry * uy] as const;

    // The margin keeps rounding errors from splitting an exact quarter turn in two.
    const segments = Math.max(1, Math.ceil(Math.abs(turn) / (Math.PI / 2) - 1e-6));
    const step = turn / segments;
    const handle = (4 / 3) * Math.tan(step / 4);
    for (let i = 0; i < segments; i++) {
      const a = from + step * i;
      const b = a + step;
      const end = i === segments - 1 ? ([x, y] as const) : place(Math.cos(b), Math.sin(b));
      this.cubicTo(
        ...place(Math.cos(a) - handle * Math.sin(a), Math.sin(a) + handle * Math.cos(a)),
        ...place(Math.cos(b) + handle * Math.sin(b), Math.sin(b) - handle * Math.cos(b)),
        ...end,
      );
    }
    return this;
  }

  /** Closes the subpath. Drawing continues from where it started. */
  close(): this {
    this.#commands.push(PathCommand.Close);
    this.#pen = this.#start;
    return this;
  }

  rect(x: number, y: number, width: number, height: number): this {
    return this.moveTo(x, y)
      .lineTo(x + width, y)
      .lineTo(x + width, y + height)
      .lineTo(x, y + height)
      .close();
  }

  ellipse(cx: number, cy: number, rx: number, ry: number): this {
    const kx = rx * KAPPA;
    const ky = ry * KAPPA;
    return this.moveTo(cx + rx, cy)
      .cubicTo(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry)
      .cubicTo(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy)
      .cubicTo(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry)
      .cubicTo(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy)
      .close();
  }

  circle(cx: number, cy: number, radius: number): this {
    return this.ellipse(cx, cy, radius, radius);
  }

  /** Closed shape through every point. Adds nothing without points. */
  polygon(points: readonly Vec2[]): this {
    const [first, ...rest] = points;
    if (!first) return this;
    this.moveTo(first.x, first.y);
    for (const { x, y } of rest) this.lineTo(x, y);
    return this.close();
  }

  /** Star whose first tip points up, turned clockwise by `rotation` radians. */
  star(
    cx: number,
    cy: number,
    tips: number,
    outerRadius: number,
    innerRadius: number,
    rotation = 0,
  ): this {
    return this.polygon(
      Array.from({ length: tips * 2 }, (_, i) => {
        const angle = rotation - Math.PI / 2 + (i * Math.PI) / tips;
        const radius = i % 2 === 0 ? outerRadius : innerRadius;
        return { x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius };
      }),
    );
  }

  /** Copies the path so far. The builder can keep going. */
  build(fillRule: FillRule = 'nonzero'): PathData {
    return {
      commands: Uint8Array.from(this.#commands),
      coordinates: Float32Array.from(this.#coordinates),
      fillRule,
    };
  }

  #push(command: number, ...coordinates: number[]): this {
    const [firstX = 0, firstY = 0] = coordinates;
    const [x = 0, y = 0] = coordinates.slice(-2);
    // Drawing without a move starts at the first point given, like Canvas.
    if (this.#commands.length === 0) this.#start = { x: firstX, y: firstY };
    this.#commands.push(command);
    this.#coordinates.push(...coordinates);
    this.#pen = { x, y };
    return this;
  }
}

/** Numbers each SVG path command takes. */
const ARGUMENT_COUNTS = { M: 2, L: 2, H: 1, V: 1, C: 6, S: 4, Q: 4, T: 2, A: 7, Z: 0 } as const;

type SvgCommand = keyof typeof ARGUMENT_COUNTS;

const isSvgCommand = (letter: string): letter is SvgCommand => letter in ARGUMENT_COUNTS;

const SEPARATOR = /[\s,]*/y;
const LETTER = /[a-z]/iy;
const NUMBER = /[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?/iy;
const FLAG = /[01]/y;

/**
 * Parses the `d` attribute of an SVG path. Supports every command, with arcs converted to cubics.
 *
 * Follows the SVG rule for errors: everything before the first mistake is kept.
 */
export function parseSvgPath(d: string, fillRule: FillRule = 'nonzero'): PathData {
  const path = new PathBuilder();
  let position = 0;

  const read = (token: RegExp) => {
    SEPARATOR.lastIndex = position;
    SEPARATOR.test(d);
    token.lastIndex = SEPARATOR.lastIndex;
    const match = token.exec(d)?.[0];
    if (match !== undefined) position = token.lastIndex;
    return match;
  };

  /**
   * Arguments of one command. Incomplete ones give `null` and stay unread, so they end the parse
   * when a letter is expected next.
   */
  const readArguments = (command: SvgCommand) => {
    const start = position;
    const values: number[] = [];
    while (values.length < ARGUMENT_COUNTS[command]) {
      // Arc flags are single digits that may touch the next number, as in `a1 1 0 01.5.5`.
      const isFlag = command === 'A' && (values.length === 3 || values.length === 4);
      const value = read(isFlag ? FLAG : NUMBER);
      if (value === undefined) {
        position = start;
        return null;
      }
      values.push(Number(value));
    }
    return values;
  };

  let previous: SvgCommand | undefined;
  /** Last control point, which `S` and `T` mirror. */
  let control: Vec2 = { x: 0, y: 0 };

  while (true) {
    const letter = read(LETTER);
    if (letter === undefined) break;
    const name = letter.toUpperCase();
    if (!isSvgCommand(name) || (!previous && name !== 'M')) break;
    const isRelative = letter !== name;
    let command: SvgCommand = name;
    let isComplete = false;

    // A command repeats for as long as full sets of arguments follow it.
    for (let values = readArguments(command); values; values = readArguments(command)) {
      const args = values;
      const pen = path.currentPoint;
      const x = (index: number) => (isRelative ? pen.x : 0) + (args[index] ?? 0);
      const y = (index: number) => (isRelative ? pen.y : 0) + (args[index] ?? 0);
      /** The last control point seen from the other side of the pen, after one of `commands`. */
      const mirror = (...commands: SvgCommand[]): Vec2 =>
        previous && commands.includes(previous)
          ? { x: pen.x * 2 - control.x, y: pen.y * 2 - control.y }
          : pen;

      switch (command) {
        case 'M':
          path.moveTo(x(0), y(1));
          break;
        case 'L':
          path.lineTo(x(0), y(1));
          break;
        case 'H':
          path.lineTo(x(0), pen.y);
          break;
        case 'V':
          path.lineTo(pen.x, y(0));
          break;
        case 'C':
          control = { x: x(2), y: y(3) };
          path.cubicTo(x(0), y(1), control.x, control.y, x(4), y(5));
          break;
        case 'S': {
          const first = mirror('C', 'S');
          control = { x: x(0), y: y(1) };
          path.cubicTo(first.x, first.y, control.x, control.y, x(2), y(3));
          break;
        }
        case 'Q':
          control = { x: x(0), y: y(1) };
          path.quadTo(control.x, control.y, x(2), y(3));
          break;
        case 'T':
          control = mirror('Q', 'T');
          path.quadTo(control.x, control.y, x(0), y(1));
          break;
        case 'A': {
          const [rx = 0, ry = 0, rotation = 0, largeArc, sweep] = args;
          path.arcTo(rx, ry, rotation, largeArc === 1, sweep === 1, x(5), y(6));
          break;
        }
        case 'Z':
          path.close();
          break;
      }
      previous = command;
      isComplete = true;
      if (command === 'Z') break;
      // More points after a move are lines.
      if (command === 'M') command = 'L';
    }
    if (!isComplete) break;
  }
  return path.build(fillRule);
}
