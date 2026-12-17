precision highp float;

in vec2 v_local;

// Translation, then size.
uniform vec4 u_place;
// Top-left, top-right, bottom-right, bottom-left.
uniform vec4 u_radii;

out vec4 out_color;

// Checks if a point is cut off by a corner, measured from the corner's center toward its tip.
bool is_cut(vec2 point, float radius) {
  return point.x > 0.0 && point.y > 0.0 && length(point) > radius;
}

// Only the stencil buffer is written.
void main() {
  vec2 far = v_local - u_place.zw;
  if (
    is_cut(u_radii.x - v_local, u_radii.x) ||
    is_cut(vec2(far.x, -v_local.y) + u_radii.y, u_radii.y) ||
    is_cut(far + u_radii.z, u_radii.z) ||
    is_cut(vec2(-v_local.x, far.y) + u_radii.w, u_radii.w)
  ) {
    discard;
  }
  out_color = vec4(0.0);
}
