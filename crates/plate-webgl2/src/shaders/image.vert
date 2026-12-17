layout(location = 0) in vec4 a_matrix;
// Translation, then size.
layout(location = 1) in vec4 a_place;
// Top-left corner of the part to show, then bottom-right.
layout(location = 2) in vec4 a_uv;
// Opacity, then 1 to keep pixels crisp.
layout(location = 3) in vec2 a_style;

out vec2 v_local;
out vec2 v_uv;
flat out vec4 v_uv_range;
// Size, then pixels per local unit across each pair of edges.
flat out vec4 v_shape;
flat out vec2 v_style;

void main() {
  mat2 linear = mat2(a_matrix.xy, a_matrix.zw);
  mat2 to_local = pixel_to_local(linear);
  vec2 size = a_place.zw;
  v_local = quad_corner(vec2(0.0), size, to_local);
  v_uv = mix(a_uv.xy, a_uv.zw, v_local / size);
  v_uv_range = vec4(min(a_uv.xy, a_uv.zw), max(a_uv.xy, a_uv.zw));
  v_shape = vec4(
    size,
    1.0 / length(vec2(to_local[0].x, to_local[1].x)),
    1.0 / length(vec2(to_local[0].y, to_local[1].y))
  );
  v_style = a_style;
  gl_Position = project(linear, a_place.xy, v_local);
}
