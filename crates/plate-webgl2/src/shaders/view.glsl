precision highp float;
precision highp int;

// World point at the top-left of the viewport, then device pixels per world unit, then dpr.
uniform vec4 u_camera;
// Drawing buffer size in device pixels.
uniform vec2 u_viewport;

// Subtracts the camera before scaling, which keeps precision far from the origin.
vec4 project(mat2 linear, vec2 translate, vec2 local) {
  vec2 pixel = (linear * local + (translate - u_camera.xy)) * u_camera.z;
  return vec4(pixel * 2.0 / u_viewport * vec2(1.0, -1.0) + vec2(-1.0, 1.0), 0.0, 1.0);
}

// Local distance covered by one step along each screen axis. Same as dFdx and dFdy of the local
// position, but exact at any zoom.
mat2 pixel_to_local(mat2 linear) {
  return inverse(linear * u_camera.z);
}

// Corner of a triangle strip quad, grown so antialiased edges are not cut off.
vec2 quad_corner(vec2 low, vec2 high, mat2 to_local) {
  const float FRINGE = 1.5;
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1);
  vec2 pad = FRINGE * vec2(
    length(vec2(to_local[0].x, to_local[1].x)),
    length(vec2(to_local[0].y, to_local[1].y))
  );
  return mix(low - pad, high + pad, corner);
}
