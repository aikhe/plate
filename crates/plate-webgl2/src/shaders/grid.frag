precision highp float;

uniform vec2 u_viewport;
// Minor step in pixels, minor strength, then the pixel position of a major mark.
uniform vec4 u_grid;
// Minor steps per major step, half width in pixels, then 1 for lines or 0 for dots.
uniform vec3 u_style;
// Premultiplied.
uniform vec4 u_color;

out vec4 out_color;

float marks(vec2 pixel, float size) {
  vec2 away = abs(fract(pixel / size + 0.5) - 0.5) * size;
  float nearest = u_style.z > 0.5 ? min(away.x, away.y) : length(away);
  return clamp(u_style.y + 0.5 - nearest, 0.0, 1.0);
}

void main() {
  vec2 pixel = vec2(gl_FragCoord.x, u_viewport.y - gl_FragCoord.y) - u_grid.zw;
  float minor = marks(pixel, u_grid.x) * u_grid.y;
  float major = marks(pixel, u_grid.x * u_style.x);
  out_color = u_color * max(minor, major);
}
