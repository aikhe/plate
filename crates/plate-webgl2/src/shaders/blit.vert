precision highp float;

// Drawing buffer size in device pixels.
uniform vec2 u_viewport;
// Left, top, width, and height of the layer, in device pixels.
uniform vec4 u_place;

out vec2 v_uv;

void main() {
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  vec2 pixel = u_place.xy + corner * u_place.zw;
  gl_Position = vec4(pixel * 2.0 / u_viewport * vec2(1.0, -1.0) + vec2(-1.0, 1.0), 0.0, 1.0);
  v_uv = vec2(corner.x, 1.0 - corner.y);
}
