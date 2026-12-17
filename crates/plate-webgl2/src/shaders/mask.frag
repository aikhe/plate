precision highp float;

out vec4 out_color;

// Only the stencil buffer is written.
void main() {
  out_color = vec4(0.0);
}
