precision highp float;

in vec2 v_uv;

// Premultiplied.
uniform highp sampler2D u_layer;
uniform float u_opacity;

out vec4 out_color;

void main() {
  out_color = texture(u_layer, v_uv) * u_opacity;
}
