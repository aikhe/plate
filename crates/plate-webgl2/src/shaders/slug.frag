in vec2 v_local;
in vec2 v_fill_at;
in vec2 v_stroke_at;
flat in vec4 v_fill_bands;
flat in vec4 v_stroke_bands;
flat in vec4 v_fill;
flat in vec4 v_stroke;
flat in vec4 v_extra;
flat in float v_opacity;
flat in uvec4 v_shapes;
flat in uvec3 v_codes;

out vec4 out_color;

// See plate_geometry::SlugAtlas for the layout of both textures.
uniform highp sampler2D u_curves;
uniform highp usampler2D u_bands;

const uint ATLAS_WIDTH = 4096u;
const uint ROOT_FIRST = 0x0001u;
const uint ROOT_SECOND = 0x0100u;
const uint INFO_EVEN_ODD = 0x10000u;
const uint INFO_PRESENT = 0x20000u;

uvec2 band_texel(uint index) {
  return texelFetch(u_bands, ivec2(index % ATLAS_WIDTH, index / ATLAS_WIDTH), 0).xy;
}

// Port of plate_math::root_code.
uint root_code(float y0, float y1, float y2) {
  uint shift = uint(y0 < 0.0) | uint(y1 < 0.0) << 1u | uint(y2 < 0.0) << 2u;
  return (0x2E74u >> shift) & (ROOT_FIRST | ROOT_SECOND);
}

float ratio(float numerator, float denominator) {
  return denominator == 0.0 ? 0.0 : clamp(numerator / denominator, 0.0, 1.0);
}

// Port of plate_math::QuadBezier::solve_horizontal. Each root uses the form that does not subtract
// near-equal values, so lines need no special case.
vec2 solve_horizontal(vec2 p0, vec2 p1, vec2 p2) {
  vec2 a = p0 - p1 * 2.0 + p2;
  vec2 b = p0 - p1;
  float c = p0.y;
  float discriminant = b.y * b.y - a.y * c;
  float d = sqrt(max(discriminant, 0.0));
  vec2 t = b.y >= 0.0
    ? vec2(ratio(c, b.y + d), ratio(b.y + d, a.y))
    : vec2(ratio(b.y - d, a.y), ratio(c, b.y - d));
  if (discriminant <= 0.0) {
    // The ray misses the curve. Both roots sit at its extremum, so they cancel out.
    t = vec2(ratio(b.y, a.y));
  }
  return (a.x * t - b.x * 2.0) * t + p0.x;
}

// Walks one band along +X, or +Y when vertical. Returns the signed coverage and its weight.
vec2 ray_coverage(uint header, float pixels_per_unit, bool vertical) {
  uvec2 list = band_texel(header);
  float coverage = 0.0;
  float weight = 0.0;

  for (uint i = 0u; i < list.x; i++) {
    ivec2 at = ivec2(band_texel(list.y + i));
    vec4 p01 = texelFetch(u_curves, at, 0) - v_local.xyxy;
    vec2 p2 = texelFetch(u_curves, at + ivec2(1, 0), 0).xy - v_local;
    if (vertical) {
      p01 = p01.yxwz;
      p2 = p2.yx;
    }

    if (max(max(p01.x, p01.z), p2.x) * pixels_per_unit < -0.5) {
      break;
    }
    uint code = root_code(p01.y, p01.w, p2.y);
    if (code == 0u) {
      continue;
    }
    vec2 root = solve_horizontal(p01.xy, p01.zw, p2) * pixels_per_unit;
    if ((code & ROOT_FIRST) != 0u) {
      coverage += clamp(root.x + 0.5, 0.0, 1.0);
      weight = max(weight, clamp(1.0 - abs(root.x) * 2.0, 0.0, 1.0));
    }
    if ((code & ROOT_SECOND) != 0u) {
      coverage -= clamp(root.y + 0.5, 0.0, 1.0);
      weight = max(weight, clamp(1.0 - abs(root.y) * 2.0, 0.0, 1.0));
    }
  }
  return vec2(coverage, weight);
}

// Port of plate_geometry::eval_slug_coverage.
float slug_coverage(uint band_offset, uint info, vec4 bands) {
  if ((info & INFO_PRESENT) == 0u) {
    return 0.0;
  }
  uvec2 count = uvec2((info >> 8u) & 255u, info & 255u);
  vec2 band_position = max(v_local - bands.xy, 0.0) * bands.zw;
  uvec2 band = min(uvec2(min(band_position, 255.0)), count - 1u);

  vec2 x = ray_coverage(band_offset + band.y, 1.0 / v_extra.x, false);
  vec2 y = ray_coverage(band_offset + count.y + band.x, 1.0 / v_extra.y, true);
  // Swapping axes mirrors the curve, which flips the winding sign.
  y.x = -y.x;

  float weighted = abs(x.x * x.y + y.x * y.y) / max(x.y + y.y, 1.0 / 65536.0);
  float coverage = max(weighted, min(abs(x.x), abs(y.x)));
  if ((info & INFO_EVEN_ODD) != 0u) {
    return 1.0 - abs(1.0 - fract(coverage * 0.5) * 2.0);
  }
  return min(coverage, 1.0);
}

void main() {
  float fill_coverage = slug_coverage(v_shapes.x, v_shapes.y, v_fill_bands);
  float stroke_coverage = slug_coverage(v_shapes.z, v_shapes.w, v_stroke_bands);
  vec4 fill = paint_color(v_codes.y, v_fill, v_fill_at, v_extra.z);
  vec4 stroke = paint_color(v_codes.z, v_stroke, v_stroke_at, v_extra.w);
  out_color = composite(fill, fill_coverage, stroke, stroke_coverage, v_codes.x) * v_opacity;
}
