uniform vec4 u_matrix;
// Translation, then size.
uniform vec4 u_place;

out vec2 v_local;

void main() {
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  v_local = corner * u_place.zw;
  gl_Position = project(mat2(u_matrix.xy, u_matrix.zw), u_place.xy, v_local);
}
