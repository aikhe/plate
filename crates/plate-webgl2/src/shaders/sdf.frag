in vec2 v_local;
in vec2 v_fill_at;
in vec2 v_stroke_at;
flat in mat2 v_to_local;
flat in vec2 v_pixel;
flat in vec4 v_shape;
flat in vec4 v_radii;
flat in vec4 v_fill;
flat in vec4 v_stroke;
flat in vec4 v_extra;
flat in uvec3 v_codes;

out vec4 out_color;

const uint FLAG_ELLIPSE = 1u;
const uint FLAG_CHECKERBOARD = 32u;
const uint JOIN_MITER = 0u;
const uint JOIN_ROUND = 1u;
const uint JOIN_BEVEL = 2u;

// Shapes with a side shorter than this many pixels are measured by area.
const float THIN_SIZE = 6.0;
const int THIN_ROWS = 4;

// Both shapes return the signed distance and its gradient. With the gradient, the size of a pixel
// is exact even where screen-space derivatives of the distance break down.

// Port of plate_scene::sdf::rounded_rect. Handles arbitrary CSS-fitted corner radii, including
// asymmetric radii larger than half a side. Square corners measure distance by join style, so a
// stroke around them comes out mitered, round, or beveled.
vec3 rounded_rect(vec2 point, vec2 size, vec4 radii, uint join) {
  float dl = -point.x;
  float dr = point.x - size.x;
  float dt = -point.y;
  float db = point.y - size.y;

  vec2 bx = dl > dr ? vec2(dl, -1.0) : vec2(dr, 1.0);
  vec2 by = dt > db ? vec2(dt, -1.0) : vec2(db, 1.0);
  vec3 best = bx.x > by.x ? vec3(bx.x, bx.y, 0.0) : vec3(by.x, 0.0, by.y);

  vec2 centers[4] = vec2[4](
    vec2(radii.x, radii.x),
    vec2(size.x - radii.y, radii.y),
    vec2(size.x - radii.z, size.y - radii.z),
    vec2(radii.w, size.y - radii.w)
  );
  float corner_r[4] = float[4](radii.x, radii.y, radii.z, radii.w);
  vec2 sides[4] = vec2[4](
    vec2(-1.0, -1.0),
    vec2(1.0, -1.0),
    vec2(1.0, 1.0),
    vec2(-1.0, 1.0)
  );

  for (int i = 0; i < 4; i++) {
    vec2 q = (point - centers[i]) * sides[i];
    if (q.x > 0.0 && q.y > 0.0) {
      float r = corner_r[i];
      if (r > 0.0 || join == JOIN_ROUND) {
        float away = length(q);
        float d = away - r;
        if (d > best.x) {
          best = vec3(d, sides[i] * q / away);
        }
      } else if (join == JOIN_BEVEL) {
        return vec3(q.x + q.y, sides[i]);
      }
    }
  }
  return best;
}

vec2 unit(vec2 v) {
  float size = length(v);
  return size > 0.0 ? v / size : vec2(0.0);
}

// Port of plate_scene::sdf::ellipse. Projects onto the normal at the closest point, which also
// cancels most of the error left by the iteration.
vec3 ellipse(vec2 point, vec2 radii) {
  vec2 p = abs(point);
  float focus = radii.x * radii.x - radii.y * radii.y;
  vec2 t = vec2(0.70710678);
  for (int i = 0; i < 4; i++) {
    vec2 evolute = vec2(focus, -focus) * t * t * t / radii;
    float radius = length(radii * t - evolute);
    vec2 closest = unit(p - evolute) * radius + evolute;
    vec2 next = clamp(closest / radii, 0.0, 1.0);
    if (next == vec2(0.0)) {
      break;
    }
    t = normalize(next);
  }
  // Scaled by the smaller radius to keep tiny shapes in range.
  vec2 normal = normalize(t * min(radii.x, radii.y) / radii);
  vec2 side = vec2(point.x < 0.0 ? -1.0 : 1.0, point.y < 0.0 ? -1.0 : 1.0);
  return vec3(dot(p - radii * t, normal), normal * side);
}

// How far a corner cuts into the side of a box, `y` away from its tip.
float corner_inset(float radius, float y) {
  float rise = max(radius - y, 0.0);
  return radius - sqrt(max(radius * radius - rise * rise, 0.0));
}

// Area under the pixel, from rows spread over the part of it that the shape reaches. The distance
// field only sees the nearest side, which is not enough once others cross the pixel too.
float thin_coverage(vec2 low, vec2 high, vec4 radii, bool is_ellipse) {
  float top = max(low.y, v_local.y - v_pixel.y * 0.5);
  float bottom = min(high.y, v_local.y + v_pixel.y * 0.5);
  if (bottom <= top) {
    return 0.0;
  }
  float total = 0.0;
  for (int i = 0; i < THIN_ROWS; i++) {
    float y = mix(top, bottom, (float(i) + 0.5) / float(THIN_ROWS));
    float left = low.x;
    float right = high.x;
    if (is_ellipse) {
      float height = y / high.y;
      right *= sqrt(max(1.0 - height * height, 0.0));
      left = -right;
    } else {
      left += max(corner_inset(radii.x, y - low.y), corner_inset(radii.w, high.y - y));
      right -= max(corner_inset(radii.y, y - low.y), corner_inset(radii.z, high.y - y));
    }
    total += max(min(right, v_local.x + v_pixel.x * 0.5) - max(left, v_local.x - v_pixel.x * 0.5), 0.0);
  }
  return total * (bottom - top) / (v_pixel.x * v_pixel.y * float(THIN_ROWS));
}

// Pixel coverage of the shape with every side moved out by `reach`. Takes how many pixels the shape
// is away, and how many the nearest side is along each axis.
float coverage_within(float reach, float distance, vec2 side_distance, float per_unit) {
  // The distance alone takes square corners for sides that go on.
  vec2 share = clamp(0.5 - side_distance + reach / v_pixel, 0.0, 1.0);
  return min(clamp(0.5 - distance + reach * per_unit, 0.0, 1.0), share.x * share.y);
}

// Like coverage_within, for shapes that may be too thin for it.
float exact_coverage_within(float reach, float distance, vec2 side_distance, float per_unit) {
  bool is_ellipse = (v_codes.x & FLAG_ELLIPSE) != 0u;
  vec2 low = (is_ellipse ? -v_shape.xy : vec2(0.0)) - reach;
  vec2 high = v_shape.xy + reach;
  vec2 sides = (high - low) / v_pixel;
  float shortest = min(sides.x, sides.y);
  if (shortest <= 0.0) {
    return 0.0;
  }
  // Moving the sides of a long ellipse does not give another ellipse.
  if ((is_ellipse && reach != 0.0 ? max(sides.x, sides.y) : shortest) < THIN_SIZE) {
    bool is_mitered = ((v_codes.x >> 3u) & 3u) == JOIN_MITER;
    bvec4 is_square = bvec4(uvec4(lessThanEqual(v_radii, vec4(0.0))) * uint(is_mitered));
    vec4 radii = mix(max(v_radii + reach, 0.0), vec4(0.0), is_square);
    return thin_coverage(low, high, radii, is_ellipse);
  }
  return coverage_within(reach, distance, side_distance, per_unit);
}

void main() {
  uint flags = v_codes.x;
  uint position = (flags >> 1u) & 3u;
  uint join = (flags >> 3u) & 3u;
  vec2 size = v_shape.xy;
  bool is_ellipse = (flags & FLAG_ELLIPSE) != 0u;

  vec3 field = is_ellipse ? ellipse(v_local, size) : rounded_rect(v_local, size, v_radii, join);
  float per_unit = 1.0 / length(field.yz * v_to_local);
  float distance = field.x * per_unit;
  vec2 side_distance = (is_ellipse ? abs(v_local) - size : max(-v_local, v_local - size)) / v_pixel;

  float width = v_shape.z;
  float outer = position == STROKE_INSIDE ? 0.0 : position == STROKE_OUTSIDE ? width : width * 0.5;
  float inner = outer - width;
  vec2 sides = (size * (is_ellipse ? 2.0 : 1.0) + inner * 2.0) / v_pixel;

  float fill_coverage;
  float stroke_coverage;
  if (min(sides.x, sides.y) < THIN_SIZE) {
    fill_coverage = exact_coverage_within(0.0, distance, side_distance, per_unit);
    stroke_coverage =
      exact_coverage_within(outer, distance, side_distance, per_unit) -
      exact_coverage_within(inner, distance, side_distance, per_unit);
  } else {
    fill_coverage = coverage_within(0.0, distance, side_distance, per_unit);
    stroke_coverage =
      coverage_within(outer, distance, side_distance, per_unit) -
      coverage_within(inner, distance, side_distance, per_unit);
  }
  stroke_coverage = max(stroke_coverage, 0.0);

  vec4 fill = paint_color(v_codes.y, v_fill, v_fill_at, v_extra.x);
  if ((flags & FLAG_CHECKERBOARD) != 0u) {
    vec2 cell = floor(v_local * v_extra.zw);
    float shade = mod(cell.x + cell.y, 2.0) < 0.5 ? 1.0 : 0.9;
    fill += vec4(vec3(shade), 1.0) * (1.0 - fill.a);
  }
  vec4 stroke = paint_color(v_codes.z, v_stroke, v_stroke_at, v_extra.y);
  out_color = composite(fill, fill_coverage, stroke, stroke_coverage, position) * v_shape.w;
}
