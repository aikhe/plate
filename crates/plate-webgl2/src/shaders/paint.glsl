precision highp float;
precision highp int;

const uint PAINT_SOLID = 0u;
const uint PAINT_RADIAL = 2u;

const uint STROKE_INSIDE = 1u;
const uint STROKE_OUTSIDE = 2u;

// Premultiplied ramps packed 16 per row (256 texels each, 4096 texels wide).
uniform highp sampler2D u_gradients;

const uint GRADIENT_COLS = 16u;

vec4 gradient_color(uint index, float t) {
  float x = clamp(t, 0.0, 1.0) * 255.0;
  int left = int(x);
  int base = int(index % GRADIENT_COLS) * 256;
  int row = int(index / GRADIENT_COLS);
  vec4 from = texelFetch(u_gradients, ivec2(base + left, row), 0);
  vec4 to = texelFetch(u_gradients, ivec2(base + min(left + 1, 255), row), 0);
  return mix(from, to, x - float(left));
}

// Premultiplied color of a paint. `at` is the position in gradient space: the X axis for linear
// gradients, and a unit circle with its focal point at (focal, 0) for radial ones.
vec4 paint_color(uint code, vec4 color, vec2 at, float focal) {
  uint kind = code & 3u;
  if (kind == PAINT_SOLID) {
    return color;
  }
  float t = at.x;
  if (kind == PAINT_RADIAL) {
    vec2 ray = at - vec2(focal, 0.0);
    float b = focal * ray.x;
    float c = 1.0 - focal * focal;
    t = (b + sqrt(b * b + dot(ray, ray) * c)) / c;
  }
  return gradient_color(code >> 2u, t);
}

// Draws the stroke over the fill. Inside and outside strokes share an edge with the fill, so their
// coverages are split there instead of blended, which would let a fringe show through.
vec4 composite(vec4 fill, float fill_coverage, vec4 stroke, float stroke_coverage, uint position) {
  float visible_fill = fill_coverage;
  if (position == STROKE_INSIDE) {
    stroke_coverage = min(stroke_coverage, fill_coverage);
    visible_fill -= stroke.a * stroke_coverage;
  } else if (position == STROKE_OUTSIDE) {
    stroke_coverage = min(stroke_coverage, 1.0 - fill_coverage);
  } else {
    visible_fill *= 1.0 - stroke.a * stroke_coverage;
  }
  return fill * visible_fill + stroke * stroke_coverage;
}
