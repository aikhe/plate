/** Positive integer chosen by the caller, up to `Number.MAX_SAFE_INTEGER`. */
export type NodeId = number;

export interface Vec2 {
  readonly x: number;
  readonly y: number;
}

/**
 * 2x3 matrix in SVG `matrix(a, b, c, d, tx, ty)` order:
 *
 *     x' = a * x + c * y + tx
 *     y' = b * x + d * y + ty
 */
export type Affine2D = readonly [
  a: number,
  b: number,
  c: number,
  d: number,
  tx: number,
  ty: number,
];

const IDENTITY: Affine2D = [1, 0, 0, 1, 0, 0];

const multiply = (m: Affine2D, n: Affine2D): Affine2D => [
  m[0] * n[0] + m[2] * n[1],
  m[1] * n[0] + m[3] * n[1],
  m[0] * n[2] + m[2] * n[3],
  m[1] * n[2] + m[3] * n[3],
  m[0] * n[4] + m[2] * n[5] + m[4],
  m[1] * n[4] + m[3] * n[5] + m[5],
];

export const Affine2D = {
  identity: (): Affine2D => IDENTITY,

  translate: (x: number, y: number): Affine2D => [1, 0, 0, 1, x, y],

  /** Scales evenly when `y` is left out. */
  scale: (x: number, y = x): Affine2D => [x, 0, 0, y, 0, 0],

  /** Rotates by radians. Positive angles turn clockwise, since Y points down. */
  rotate(radians: number): Affine2D {
    const sin = Math.sin(radians);
    const cos = Math.cos(radians);
    return [cos, sin, -sin, cos, 0, 0];
  },

  /** Combines transforms like an SVG `transform` list. The last one applies first. */
  compose: (...transforms: readonly Affine2D[]): Affine2D =>
    transforms.reduce(multiply, IDENTITY),

  /** Returns `null` when the matrix collapses space, such as a zero scale. */
  invert([a, b, c, d, tx, ty]: Affine2D): Affine2D | null {
    const det = a * d - b * c;
    if (!Number.isFinite(det) || det === 0) return null;
    return [
      d / det,
      -b / det,
      -c / det,
      a / det,
      (c * ty - d * tx) / det,
      (b * tx - a * ty) / det,
    ];
  },

  apply: ([a, b, c, d, tx, ty]: Affine2D, { x, y }: Vec2): Vec2 => ({
    x: a * x + c * y + tx,
    y: b * x + d * y + ty,
  }),
};

/** Straight (not premultiplied) red, green, blue, and alpha from 0 to 1. */
export type Rgba = readonly [r: number, g: number, b: number, a: number];

/** `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, or an RGBA tuple from 0 to 1. */
export type Color = string | Rgba;

const HEX_COLOR = /^#(?:[\da-f]{3,4}|[\da-f]{6}|[\da-f]{8})$/i;

/** Normalizes any color to RGBA. Throws on strings that are not hex colors. */
export function parseColor(color: Color): Rgba {
  if (typeof color !== 'string') return color;
  if (!HEX_COLOR.test(color)) {
    throw new TypeError(`Invalid color "${color}". Use a hex string or [r, g, b, a] from 0 to 1.`);
  }
  const isShort = color.length < 6;
  const channel = (index: number) => {
    const digits = isShort
      ? color.charAt(index + 1).repeat(2)
      : color.slice(index * 2 + 1, index * 2 + 3);
    return digits === '' ? 1 : Number.parseInt(digits, 16) / 255;
  };
  return [channel(0), channel(1), channel(2), channel(3)];
}

export type FillRule = 'nonzero' | 'evenodd';

export interface SolidPaint {
  type: 'solid';
  color: Color;
}

export interface GradientStop {
  /** Position along the gradient, from 0 to 1. */
  offset: number;
  color: Color;
}

/**
 * Gradient coordinates are relative to the shape's bounds, which span 0 to 1, like SVG
 * `objectBoundingBox`. `transform` applies in that space, like `gradientTransform`.
 */
export interface LinearGradientPaint {
  type: 'linear';
  start: Vec2;
  end: Vec2;
  stops: readonly GradientStop[];
  transform?: Affine2D;
}

/** Uses the same coordinates as {@link LinearGradientPaint}. */
export interface RadialGradientPaint {
  type: 'radial';
  center: Vec2;
  radius: number;
  /** Where the first stop sits. Defaults to the center. */
  focal?: Vec2;
  stops: readonly GradientStop[];
  transform?: Affine2D;
}

export type Paint = SolidPaint | LinearGradientPaint | RadialGradientPaint;

export type StrokePosition = 'center' | 'inside' | 'outside';
export type StrokeJoin = 'miter' | 'round' | 'bevel';
export type StrokeCap = 'butt' | 'round' | 'square';

export interface Stroke {
  /** A plain color is a solid paint. */
  paint: Paint | Color;
  width: number;
  /** Defaults to `center`, which open paths always use. */
  position?: StrokePosition;
  /** Defaults to `miter`. */
  join?: StrokeJoin;
  /** Defaults to `butt`. */
  cap?: StrokeCap;
  /** Defaults to 4. */
  miterLimit?: number;
  /**
   * Lengths of dashes and the gaps after them, along the outline, like SVG `stroke-dasharray`. Odd
   * lists run twice. Empty lists, the default, and ones with negative lengths make a solid stroke.
   */
  dashArray?: readonly number[];
  /** How far into the dashes the outline starts. May be negative. Defaults to 0. */
  dashOffset?: number;
}

/** Encoded path. Make one with `PathBuilder` or `parseSvgPath`. */
export interface PathData {
  /** One `PathCommand` per byte. */
  readonly commands: Uint8Array;
  /** Points of every command, as `x, y` pairs. */
  readonly coordinates: Float32Array;
  readonly fillRule: FillRule;
}

export type BlendMode =
  | 'normal'
  | 'multiply'
  | 'screen'
  | 'overlay'
  | 'darken'
  | 'lighten'
  | 'color-dodge'
  | 'color-burn'
  | 'hard-light'
  | 'soft-light'
  | 'difference'
  | 'exclusion'
  | 'hue'
  | 'saturation'
  | 'color'
  | 'luminosity';

export interface LayerBlurEffect {
  type: 'layer-blur';
  /** Gaussian standard deviation in local units (matches CSS `blur(radius)`). */
  radius: number;
}

export interface DropShadowEffect {
  type: 'drop-shadow';
  dx: number;
  dy: number;
  /** Gaussian standard deviation in local units (matches CSS `drop-shadow`). */
  blur: number;
  /** Positive expands the shadow silhouette, negative contracts it. Defaults to 0. */
  spread?: number;
  color: Color;
}

export type Effect = LayerBlurEffect | DropShadowEffect;

/** Fields every node has. An upsert replaces the whole node, so left out fields reset. */
export interface NodeOptions {
  /** The node moves, fades, hides, and clips with its parent. */
  parent?: NodeId;
  /** Integer order among siblings, lowest first. Ties keep insertion order. Defaults to 0. */
  zOrder?: number;
  /** Local space to parent space. Defaults to the identity. */
  transform?: Affine2D;
  /** Defaults to `true`. */
  visible?: boolean;
  /** From 0 to 1. Defaults to 1. */
  opacity?: number;
  /** W3C blend mode used when compositing this node or group. Defaults to `'normal'`. */
  blendMode?: BlendMode;
  /** Post-processing effects applied to this node or group (blur, drop shadow). */
  effects?: readonly Effect[];
  /** A plain color is a solid paint. */
  fill?: Paint | Color;
  stroke?: Stroke;
}

/** One radius, or top-left, top-right, bottom-right, and bottom-left. */
export type CornerRadius =
  | number
  | readonly [topLeft: number, topRight: number, bottomRight: number, bottomLeft: number];

/**
 * Artboard spanning `(0, 0)` to `(width, height)`. Below an `opacity` of 1, it fades together with
 * its children as one picture, like a group.
 */
export interface FrameOptions extends NodeOptions {
  width: number;
  height: number;
  /** Also rounds the clip. Defaults to 0. */
  cornerRadius?: CornerRadius;
  /** Drawn below `fill`. */
  background?: Color;
  /** Hides the parts of descendants outside the frame. Defaults to `false`. */
  clip?: boolean;
  /** Shows a transparency checkerboard. Defaults to `false`. */
  checkerboard?: boolean;
}

/** Rectangle spanning `(0, 0)` to `(width, height)`. */
export interface RectOptions extends NodeOptions {
  width: number;
  height: number;
  /** Defaults to 0. */
  cornerRadius?: CornerRadius;
}

/** Ellipse centered at `(0, 0)`. */
export interface EllipseOptions extends NodeOptions {
  rx: number;
  ry: number;
}

export interface PathOptions extends NodeOptions {
  path: PathData;
}

/**
 * Container without a shape of its own. Below an `opacity` of 1, its children are drawn on top of
 * each other first and then fade as one picture, like SVG `<g opacity>`. With a `clipPath`, every
 * descendant is clipped to that local-space path.
 */
export interface GroupOptions extends Omit<NodeOptions, 'fill' | 'stroke'> {
  /** Optional local-space path that clips every descendant of this group. */
  clipPath?: PathData;
}

/** Chosen by the caller, from 0 to 2^32 - 1. Unrelated to node IDs. */
export type ImageId = number;

/** Chosen by the caller, from 0 to 2^32 - 1. Unrelated to node IDs. */
export type FontId = number;

export type TextAlign = 'left' | 'center' | 'right';

/** Resolution-independent GPU text laid out from a font registered with `engine.registerFont`. */
export interface TextOptions extends NodeOptions {
  fontId: FontId;
  text: string;
  fontSize: number;
  /** Line height in local units. Omit or pass 0 to use the font's natural line height. */
  lineHeight?: number;
  /** Extra horizontal spacing between glyphs in local units. Defaults to 0. */
  letterSpacing?: number;
  /** Word-wraps lines to this width when positive. */
  maxWidth?: number;
  /** Defaults to `'left'`. */
  align?: TextAlign;
}

/** Image spanning `(0, 0)` to `(width, height)`. */
export interface ImageOptions extends Omit<NodeOptions, 'fill' | 'stroke'> {
  /** From `engine.uploadImage`. Nothing is drawn until that image is there. */
  imageId: ImageId;
  width: number;
  height: number;
  /** Part of the image to show, from 0 to 1. Starts at the top left. Defaults to all of it. */
  uv?: readonly [u0: number, v0: number, u1: number, v1: number];
  /** Keeps the image's pixels crisp instead of smoothing them. Defaults to `false`. */
  pixelated?: boolean;
}

/** Straight (not premultiplied) RGBA, 8 bits per channel, such as an `ImageData`. */
export interface RawImage {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8Array | Uint8ClampedArray;
}

export type ImageSource =
  | HTMLImageElement
  | HTMLCanvasElement
  | ImageBitmap
  | OffscreenCanvas
  | RawImage;

/** Where an engine can draw. */
export type PlateCanvas = HTMLCanvasElement | OffscreenCanvas;

export interface ReadPixelsOptions {
  /** Put behind everything, for canvases that are not opaque themselves. Transparent by default. */
  background?: Color;
}

export interface CameraState {
  /** World point at the left edge of the viewport. */
  x: number;
  /** World point at the top edge of the viewport. */
  y: number;
  /** CSS pixels per world unit. */
  zoom: number;
}

export interface GridOptions {
  /** Defaults to `true`. */
  enabled?: boolean;
  /** Finest step in world units. Steps too dense to see fade into coarser ones. Defaults to 10. */
  spacing?: number;
  /** Draws lines instead of dots. Defaults to `false`. */
  lines?: boolean;
}

/** What one frame took to draw. */
export interface RenderStats {
  /** Includes the grid, clipping masks, and faded groups. */
  drawCalls: number;
  /** Nodes touching the viewport. */
  visibleNodes: number;
  /** Rectangles, ellipses, and frames sent to the GPU, including some just off screen. */
  sdfInstances: number;
  /** Paths sent to the GPU, including some just off screen. */
  slugInstances: number;
  /** Quadratic curves in those paths. */
  curveCount: number;
  /** Textures and buffers uploaded. Zero for a still scene. */
  gpuUploads: number;
}
