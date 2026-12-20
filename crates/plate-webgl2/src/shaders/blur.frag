precision highp float;

in vec2 v_uv;

// Premultiplied.
uniform highp sampler2D u_layer;
// UV step per tap along the blur/spread axis.
uniform vec2 u_step;
// UV offset applied before sampling (for drop shadows).
uniform vec2 u_offset;
// Valid UV rectangle [min_u, min_v, max_u, max_v] inside the scratch texture.
uniform vec4 u_uv_bounds;
// Standard deviation in tap units (<= 0 means single sample).
uniform float u_sigma;
// Number of taps on each side of center (0..=32).
uniform int u_radius;
// 0 = RGBA Gaussian blur, 1 = alpha Gaussian blur tinted with u_tint, 2 = alpha spread (dilate/erode).
uniform int u_mode;
// Premultiplied shadow color (mode 1) or sign (+1 dilate, -1 erode) in x (mode 2).
uniform vec4 u_tint;

out vec4 out_color;

vec4 sample_clamped(vec2 uv) {
  if (
    uv.x < u_uv_bounds.x ||
    uv.x > u_uv_bounds.z ||
    uv.y < u_uv_bounds.y ||
    uv.y > u_uv_bounds.w
  ) {
    return vec4(0.0);
  }
  return texture(u_layer, uv);
}

void main() {
  vec2 base = v_uv + u_offset;

  if (u_mode == 2) {
    bool dilate = u_tint.x >= 0.0;
    float alpha = sample_clamped(base).a;
    for (int i = 1; i <= 32; i++) {
      if (i > u_radius) {
        break;
      }
      vec2 delta = u_step * float(i);
      float a1 = sample_clamped(base + delta).a;
      float a2 = sample_clamped(base - delta).a;
      if (dilate) {
        alpha = max(alpha, max(a1, a2));
      } else {
        alpha = min(alpha, min(a1, a2));
      }
    }
    out_color = vec4(0.0, 0.0, 0.0, alpha);
    return;
  }

  vec4 sum = sample_clamped(base);
  float weight_sum = 1.0;
  if (u_radius > 0 && u_sigma > 0.0) {
    float inv_two_sigma2 = -0.5 / (u_sigma * u_sigma);
    for (int i = 1; i <= 32; i++) {
      if (i > u_radius) {
        break;
      }
      float d = float(i);
      float w = exp(d * d * inv_two_sigma2);
      vec2 delta = u_step * d;
      sum += (sample_clamped(base + delta) + sample_clamped(base - delta)) * w;
      weight_sum += 2.0 * w;
    }
  }
  vec4 blurred = sum / weight_sum;
  if (u_mode == 1) {
    out_color = u_tint * blurred.a;
  } else {
    out_color = blurred;
  }
}
