in vec2 v_local;
in vec2 v_fill_at;
in vec2 v_stroke_at;
flat in mat2 v_to_local;
flat in vec4 v_shape;
flat in vec4 v_radii;
flat in vec4 v_fill;
flat in vec4 v_stroke;
flat in vec4 v_extra;
flat in uvec3 v_codes;

out vec4 out_color;

const uint FLAG_ELLIPSE = 1u;
const uint FLAG_CHECKERBOARD = 32u;
const uint JOIN_ROUND = 1u;
const uint JOIN_BEVEL = 2u;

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

// Pixel coverage at a signed distance in pixels.
float inside(float distance) {
  return clamp(0.5 - distance, 0.0, 1.0);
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
  float width = v_shape.z * per_unit;
  float thickness = min(size.x, size.y) * (is_ellipse ? 2.0 : 1.0) * per_unit;

  // The second term takes away the far side of shapes thinner than a pixel.
  float fill_coverage = inside(distance) - inside(distance + thickness);
  float stroke_coverage = 0.0;
  if (width > 0.0) {
    float outer = position == STROKE_INSIDE ? 0.0 : position == STROKE_OUTSIDE ? width : width * 0.5;
    stroke_coverage = inside(distance - outer) - inside(distance - outer + width);
  }

  vec4 fill = paint_color(v_codes.y, v_fill, v_fill_at, v_extra.x);
  if ((flags & FLAG_CHECKERBOARD) != 0u) {
    vec2 cell = floor(v_local * v_extra.zw);
    float shade = mod(cell.x + cell.y, 2.0) < 0.5 ? 1.0 : 0.9;
    fill += vec4(vec3(shade), 1.0) * (1.0 - fill.a);
  }
  vec4 stroke = paint_color(v_codes.z, v_stroke, v_stroke_at, v_extra.y);
  out_color = composite(fill, fill_coverage, stroke, stroke_coverage, position) * v_shape.w;
}
