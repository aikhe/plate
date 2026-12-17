precision highp float;

in vec2 v_local;
in vec2 v_uv;
flat in vec4 v_uv_range;
flat in vec4 v_shape;
flat in vec2 v_style;

// Premultiplied, with mipmaps.
uniform highp sampler2D u_image;

out vec4 out_color;

// Pixel coverage at signed distances in pixels.
vec2 inside(vec2 distance) {
  return clamp(0.5 - distance, 0.0, 1.0);
}

void main() {
  vec2 size = v_shape.xy;
  vec2 distance = (abs(v_local - size * 0.5) - size * 0.5) * v_shape.zw;
  // The second term takes away the far side of images thinner than a pixel.
  vec2 coverage = inside(distance) - inside(distance + size * v_shape.zw);

  // Edge pixels may reach past the part that is shown.
  vec2 uv = clamp(v_uv, v_uv_range.xy, v_uv_range.zw);
  vec4 color = texture(u_image, uv);
  if (v_style.y > 0.5) {
    vec2 texels = vec2(textureSize(u_image, 0));
    vec2 first = floor(v_uv_range.xy * texels + 1e-3);
    vec2 last = max(ceil(v_uv_range.zw * texels - 1e-3) - 1.0, first);
    vec2 texel = clamp(floor(uv * texels), first, last);
    color = texelFetch(u_image, ivec2(clamp(texel, vec2(0.0), texels - 1.0)), 0);
  }
  out_color = color * (min(coverage.x, coverage.y) * v_style.x);
}
