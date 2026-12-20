layout(location = 0) in vec4 a_matrix;
// Translation, then opacity.
layout(location = 1) in vec3 a_place;
layout(location = 2) in vec4 a_fill_bounds;
layout(location = 3) in vec4 a_stroke_bounds;
// Solid color, or the linear part of local to gradient space.
layout(location = 4) in vec4 a_fill_linear;
// Translation part, then focal position.
layout(location = 5) in vec3 a_fill_offset;
layout(location = 6) in vec4 a_stroke_linear;
layout(location = 7) in vec3 a_stroke_offset;
// First band header and packed band info, for the fill and then the stroke.
layout(location = 8) in uvec4 a_shapes;
// Stroke position, fill paint, stroke paint.
layout(location = 9) in uvec3 a_codes;

out vec2 v_local;
out vec2 v_fill_at;
out vec2 v_stroke_at;
// Bounds minimum, then bands per local unit.
flat out vec4 v_fill_bands;
flat out vec4 v_stroke_bands;
flat out vec4 v_fill;
flat out vec4 v_stroke;
// Local units per pixel, like fwidth, then focal positions.
flat out vec4 v_extra;
flat out float v_opacity;
flat out uvec4 v_shapes;
flat out uvec3 v_codes;

// Matches plate_geometry::SlugShapeHandle::band_scale.
vec4 band_space(vec4 bounds, uint info) {
  vec2 size = bounds.zw - bounds.xy;
  vec2 count = vec2((info >> 8u) & 255u, info & 255u);
  return vec4(
    bounds.xy,
    size.x > 0.0 ? count.x / size.x : 0.0,
    size.y > 0.0 ? count.y / size.y : 0.0
  );
}

void main() {
  mat2 linear = mat2(a_matrix.xy, a_matrix.zw);
  mat2 to_local = pixel_to_local(linear);
  vec2 low = min(a_fill_bounds.xy, a_stroke_bounds.xy);
  vec2 high = max(a_fill_bounds.zw, a_stroke_bounds.zw);

  v_local = quad_corner(low, high, to_local);
  v_fill_at = mat2(a_fill_linear.xy, a_fill_linear.zw) * v_local + a_fill_offset.xy;
  v_stroke_at = mat2(a_stroke_linear.xy, a_stroke_linear.zw) * v_local + a_stroke_offset.xy;
  v_fill_bands = band_space(a_fill_bounds, a_shapes.y);
  v_stroke_bands = band_space(a_stroke_bounds, a_shapes.w);
  v_fill = a_fill_linear;
  v_stroke = a_stroke_linear;
  v_extra = vec4(
    length(vec2(to_local[0].x, to_local[1].x)),
    length(vec2(to_local[0].y, to_local[1].y)),
    a_fill_offset.z,
    a_stroke_offset.z
  );
  v_opacity = a_place.z;
  v_shapes = a_shapes;
  v_codes = a_codes;
  gl_Position = project(linear, a_place.xy, v_local);
}
