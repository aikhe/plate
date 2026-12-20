layout(location = 0) in vec4 a_matrix;
// Translation, then rect size or ellipse radii.
layout(location = 1) in vec4 a_place;
layout(location = 2) in vec4 a_radii;
// Stroke width, then opacity.
layout(location = 3) in vec2 a_style;
// Solid color, or the linear part of local to gradient space.
layout(location = 4) in vec4 a_fill_linear;
// Translation part, then focal position.
layout(location = 5) in vec3 a_fill_offset;
layout(location = 6) in vec4 a_stroke_linear;
layout(location = 7) in vec3 a_stroke_offset;
// Flags, fill paint, stroke paint.
layout(location = 8) in uvec3 a_codes;

out vec2 v_local;
out vec2 v_fill_at;
out vec2 v_stroke_at;
flat out mat2 v_to_local;
// Size of a pixel along the local axes.
flat out vec2 v_pixel;
// Size, stroke width, opacity.
flat out vec4 v_shape;
flat out vec4 v_radii;
flat out vec4 v_fill;
flat out vec4 v_stroke;
// Focal positions, then checkerboard cells per local unit.
flat out vec4 v_extra;
flat out uvec3 v_codes;

void main() {
  const float CHECKER_SIZE = 8.0;
  mat2 linear = mat2(a_matrix.xy, a_matrix.zw);
  vec2 size = a_place.zw;
  uint position = (a_codes.x >> 1u) & 3u;
  float reach = position == 1u ? 0.0 : position == 2u ? a_style.x : a_style.x * 0.5;
  vec2 low = (a_codes.x & 1u) != 0u ? -size : vec2(0.0);

  v_to_local = pixel_to_local(linear);
  v_pixel = vec2(
    length(vec2(v_to_local[0].x, v_to_local[1].x)),
    length(vec2(v_to_local[0].y, v_to_local[1].y))
  );
  v_local = quad_corner(low - reach, size + reach, v_to_local);
  v_fill_at = mat2(a_fill_linear.xy, a_fill_linear.zw) * v_local + a_fill_offset.xy;
  v_stroke_at = mat2(a_stroke_linear.xy, a_stroke_linear.zw) * v_local + a_stroke_offset.xy;
  v_shape = vec4(size, a_style);
  v_radii = a_radii;
  v_fill = a_fill_linear;
  v_stroke = a_stroke_linear;
  vec2 pixels = vec2(length(a_matrix.xy), length(a_matrix.zw)) * u_camera.z;
  v_extra = vec4(a_fill_offset.z, a_stroke_offset.z, pixels / (CHECKER_SIZE * u_camera.w));
  v_codes = a_codes;
  gl_Position = project(linear, a_place.xy, v_local);
}
