precision highp float;

in vec2 v_uv;

// Both textures are premultiplied and share the bottom-left pixel origin with the framebuffer.
uniform highp sampler2D u_layer;
uniform highp sampler2D u_backdrop;
uniform float u_opacity;
uniform int u_blend_mode;

out vec4 out_color;

float lum(vec3 c) {
  return dot(c, vec3(0.3, 0.59, 0.11));
}

vec3 clip_color(vec3 c) {
  float l = lum(c);
  float n = min(min(c.r, c.g), c.b);
  float x = max(max(c.r, c.g), c.b);
  if (n < 0.0) {
    c = l + ((c - l) * l) / max(l - n, 1e-6);
  }
  if (x > 1.0) {
    c = l + ((c - l) * (1.0 - l)) / max(x - l, 1e-6);
  }
  return clamp(c, 0.0, 1.0);
}

vec3 set_lum(vec3 c, float l) {
  return clip_color(c + (l - lum(c)));
}

float sat(vec3 c) {
  return max(max(c.r, c.g), c.b) - min(min(c.r, c.g), c.b);
}

vec3 set_sat(vec3 c, float s) {
  float mn = min(min(c.r, c.g), c.b);
  float mx = max(max(c.r, c.g), c.b);
  if (mx <= mn) {
    return vec3(0.0);
  }
  return (c - mn) * (s / (mx - mn));
}

float color_dodge_ch(float cb, float cs) {
  if (cb <= 0.0) return 0.0;
  if (cs >= 1.0) return 1.0;
  return min(1.0, cb / (1.0 - cs));
}

float color_burn_ch(float cb, float cs) {
  if (cb >= 1.0) return 1.0;
  if (cs <= 0.0) return 0.0;
  return 1.0 - min(1.0, (1.0 - cb) / cs);
}

float hard_light_ch(float cb, float cs) {
  return cs <= 0.5 ? (cb * 2.0 * cs) : (1.0 - (1.0 - cb) * (1.0 - (2.0 * cs - 1.0)));
}

float soft_light_ch(float cb, float cs) {
  if (cs <= 0.5) {
    return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
  }
  float d = cb <= 0.25 ? (((16.0 * cb - 12.0) * cb + 4.0) * cb) : sqrt(cb);
  return cb + (2.0 * cs - 1.0) * (d - cb);
}

vec3 blend_rgb(vec3 cb, vec3 cs, int mode) {
  if (mode == 1) return cb * cs; // Multiply
  if (mode == 2) return cb + cs - cb * cs; // Screen
  if (mode == 3) {
    // Overlay = HardLight(cs, cb)
    return vec3(hard_light_ch(cs.r, cb.r), hard_light_ch(cs.g, cb.g), hard_light_ch(cs.b, cb.b));
  }
  if (mode == 4) return min(cb, cs); // Darken
  if (mode == 5) return max(cb, cs); // Lighten
  if (mode == 6) {
    return vec3(color_dodge_ch(cb.r, cs.r), color_dodge_ch(cb.g, cs.g), color_dodge_ch(cb.b, cs.b));
  }
  if (mode == 7) {
    return vec3(color_burn_ch(cb.r, cs.r), color_burn_ch(cb.g, cs.g), color_burn_ch(cb.b, cs.b));
  }
  if (mode == 8) {
    return vec3(hard_light_ch(cb.r, cs.r), hard_light_ch(cb.g, cs.g), hard_light_ch(cb.b, cs.b));
  }
  if (mode == 9) {
    return vec3(soft_light_ch(cb.r, cs.r), soft_light_ch(cb.g, cs.g), soft_light_ch(cb.b, cs.b));
  }
  if (mode == 10) return abs(cb - cs); // Difference
  if (mode == 11) return cb + cs - 2.0 * cb * cs; // Exclusion
  if (mode == 12) return set_lum(set_sat(cs, sat(cb)), lum(cb)); // Hue
  if (mode == 13) return set_lum(set_sat(cb, sat(cs)), lum(cb)); // Saturation
  if (mode == 14) return set_lum(cs, lum(cb)); // Color
  if (mode == 15) return set_lum(cb, lum(cs)); // Luminosity
  return cs; // Normal
}

void main() {
  ivec2 coord = ivec2(gl_FragCoord.xy);
  vec4 src = texelFetch(u_layer, coord, 0) * u_opacity;
  vec4 dst = texelFetch(u_backdrop, coord, 0);

  float as = src.a;
  float ab = dst.a;
  vec3 cs = as > 0.0 ? clamp(src.rgb / as, 0.0, 1.0) : vec3(0.0);
  vec3 cb = ab > 0.0 ? clamp(dst.rgb / ab, 0.0, 1.0) : vec3(0.0);

  vec3 blended = blend_rgb(cb, cs, u_blend_mode);
  vec3 rgb = (1.0 - as) * dst.rgb + (1.0 - ab) * src.rgb + as * ab * blended;
  float a = as + ab * (1.0 - as);
  out_color = vec4(rgb, a);
}
