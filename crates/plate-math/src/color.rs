/// Straight (non-premultiplied) RGBA color with channels in `0..=1`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const TRANSPARENT: Self = Self::new(0.0, 0.0, 0.0, 0.0);
    pub const BLACK: Self = Self::new(0.0, 0.0, 0.0, 1.0);
    pub const WHITE: Self = Self::new(1.0, 1.0, 1.0, 1.0);

    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    pub fn from_rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        let [r, g, b, a] = [r, g, b, a].map(|channel| f32::from(channel) / 255.0);
        Self { r, g, b, a }
    }

    /// Parses `#rgb`, `#rgba`, `#rrggbb`, or `#rrggbbaa`. The `#` is optional.
    pub fn from_hex(hex: &str) -> Option<Self> {
        let hex = hex.strip_prefix('#').unwrap_or(hex);
        let mut nibbles = [0u8; 8];
        if hex.len() > nibbles.len() {
            return None;
        }
        for (nibble, digit) in nibbles.iter_mut().zip(hex.chars()) {
            *nibble = u8::try_from(digit.to_digit(16)?).ok()?;
        }

        let short = |i: usize| nibbles[i] * 17;
        let long = |i: usize| nibbles[i * 2] * 16 + nibbles[i * 2 + 1];
        match hex.len() {
            3 => Some(Self::from_rgba8(short(0), short(1), short(2), 255)),
            4 => Some(Self::from_rgba8(short(0), short(1), short(2), short(3))),
            6 => Some(Self::from_rgba8(long(0), long(1), long(2), 255)),
            8 => Some(Self::from_rgba8(long(0), long(1), long(2), long(3))),
            _ => None,
        }
    }

    pub fn to_array(self) -> [f32; 4] {
        [self.r, self.g, self.b, self.a]
    }

    /// Rounds to 8 bits per channel, clamping out-of-range values.
    pub fn to_rgba8(self) -> [u8; 4] {
        self.to_array()
            .map(|channel| (channel.clamp(0.0, 1.0) * 255.0).round() as u8)
    }

    /// Multiplies RGB by alpha.
    #[must_use]
    pub fn premultiplied(self) -> Self {
        Self::new(self.r * self.a, self.g * self.a, self.b * self.a, self.a)
    }

    #[must_use]
    pub fn with_alpha(self, a: f32) -> Self {
        Self { a, ..self }
    }

    #[must_use]
    pub fn lerp(self, rhs: Self, t: f32) -> Self {
        let mix = |from: f32, to: f32| from * (1.0 - t) + to * t;
        Self::new(
            mix(self.r, rhs.r),
            mix(self.g, rhs.g),
            mix(self.b, rhs.b),
            mix(self.a, rhs.a),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_every_hex_length() {
        let parse = |hex| Color::from_hex(hex).map(Color::to_rgba8);
        assert_eq!(parse("#f80"), Some([255, 136, 0, 255]));
        assert_eq!(parse("#f808"), Some([255, 136, 0, 136]));
        assert_eq!(parse("#FF8000"), Some([255, 128, 0, 255]));
        assert_eq!(parse("#ff800040"), Some([255, 128, 0, 64]));
    }

    #[test]
    fn rejects_invalid_hex() {
        for hex in [
            "",
            "#",
            "#12",
            "#12345",
            "#ggg",
            "#+12",
            "#1234567890",
            "#é1",
        ] {
            assert_eq!(Color::from_hex(hex), None, "{hex}");
        }
    }

    #[test]
    fn premultiplies_and_mixes() {
        let half = Color::WHITE.with_alpha(0.5);
        assert_eq!(half.premultiplied().to_array(), [0.5; 4]);
        assert_eq!(
            Color::BLACK.lerp(Color::WHITE, 0.25),
            Color::new(0.25, 0.25, 0.25, 1.0)
        );
    }
}
