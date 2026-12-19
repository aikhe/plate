use std::ops::Range;

use plate_math::Color;

use crate::gl::RendererError;

/// Rectangle in device pixels from the top left of the canvas, which may reach past its edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelArea {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl PixelArea {
    /// Transparent RGBA pixels for the whole area. Fails instead of crashing when they need more
    /// memory than there is.
    pub fn blank(self) -> Result<Vec<u8>, RendererError> {
        let too_large = RendererError::ReadSize([self.width, self.height]);
        let len = u64::from(self.width) * u64::from(self.height);
        let len = len
            .checked_mul(4)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or_else(|| too_large.clone())?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(len).map_err(|_| too_large)?;
        pixels.resize(len, 0);
        Ok(pixels)
    }

    /// The part on a canvas of the given size, if there is any.
    pub fn on_canvas(self, [width, height]: [i32; 2]) -> Option<Self> {
        let [columns, rows] = [(self.x, self.width, width), (self.y, self.height, height)].map(
            |(start, length, size)| {
                let end = i64::from(start) + i64::from(length);
                // Both ends fit, since they are between zero and the size of the canvas.
                start.max(0)..end.clamp(0, i64::from(size)) as i32
            },
        );
        let length = |range: &Range<i32>| (!range.is_empty()).then(|| range.len() as u32);
        Some(Self {
            x: columns.start,
            y: rows.start,
            width: length(&columns)?,
            height: length(&rows)?,
        })
    }

    /// Puts the pixels of a `part` of this area in their place. WebGL reads rows from the bottom up,
    /// while `pixels` go from the top down.
    pub fn place(self, pixels: &mut [u8], part: Self, part_bottom_up: &[u8]) {
        let [stride, part_stride] = [self.width, part.width].map(|width| width as usize * 4);
        let left = (part.x - self.x) as usize * 4;
        let top = (part.y - self.y) as usize;
        let rows = pixels.chunks_exact_mut(stride).skip(top);
        for (row, source) in rows.zip(part_bottom_up.chunks_exact(part_stride).rev()) {
            row[left..left + part_stride].copy_from_slice(source);
        }
    }
}

/// Turns premultiplied RGBA into straight RGBA, as seen on top of a background. A transparent one
/// changes nothing but the format.
pub fn flatten(pixels: &mut [u8], background: Color) {
    let empty = match background.to_rgba8() {
        [_, _, _, 0] => [0; 4],
        color => color,
    };
    let below = background.premultiplied();
    for pixel in pixels.as_chunks_mut::<4>().0 {
        match pixel[3] {
            255 => {}
            0 => pixel.copy_from_slice(&empty),
            alpha => {
                let above = Color::from_rgba8(pixel[0], pixel[1], pixel[2], alpha);
                let rest = 1.0 - above.a;
                let a = above.a + below.a * rest;
                let blend = |above, below| (above + below * rest) / a;
                let color = Color::new(
                    blend(above.r, below.r),
                    blend(above.g, below.g),
                    blend(above.b, below.b),
                    a,
                );
                pixel.copy_from_slice(&color.to_rgba8());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn area(x: i32, y: i32, width: u32, height: u32) -> PixelArea {
        PixelArea {
            x,
            y,
            width,
            height,
        }
    }

    #[test]
    fn areas_are_cut_to_the_canvas() {
        for (requested, expected) in [
            (area(10, 20, 30, 40), Some(area(10, 20, 30, 40))),
            (area(-5, -6, 10, 10), Some(area(0, 0, 5, 4))),
            (area(95, 75, 10, 10), Some(area(95, 75, 5, 5))),
            (area(-5, -5, u32::MAX, u32::MAX), Some(area(0, 0, 100, 80))),
            (area(100, 0, 5, 5), None),
            (area(0, -5, 5, 5), None),
            (area(0, 0, 0, 5), None),
            (area(i32::MAX, i32::MIN, u32::MAX, 1), None),
        ] {
            assert_eq!(requested.on_canvas([100, 80]), expected, "{requested:?}");
        }
    }

    #[test]
    fn rows_flip_into_place() {
        // The right column and the top row are off the canvas.
        let whole = area(4, -1, 3, 3);
        let part = area(4, 0, 2, 2);
        let bottom_up: Vec<u8> = [3, 4, 1, 2].into_iter().flat_map(|id| [id; 4]).collect();
        let mut pixels = whole.blank().unwrap();
        whole.place(&mut pixels, part, &bottom_up);
        let ids: Vec<u8> = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|pixel| pixel[0])
            .collect();
        assert_eq!(ids, [0, 0, 0, 1, 2, 0, 3, 4, 0]);
    }

    #[test]
    fn huge_areas_are_refused() {
        assert_eq!(
            area(0, 0, u32::MAX, u32::MAX).blank(),
            Err(RendererError::ReadSize([u32::MAX; 2]))
        );
        assert_eq!(area(0, 0, 0, 5).blank(), Ok(Vec::new()));
    }

    #[test]
    fn colors_become_straight() {
        let flat = |pixel: [u8; 4], background| {
            let mut pixel = pixel;
            flatten(&mut pixel, background);
            pixel
        };
        assert_eq!(flat([18, 52, 86, 255], Color::WHITE), [18, 52, 86, 255]);
        assert_eq!(
            flat([64, 0, 128, 128], Color::TRANSPARENT),
            [128, 0, 255, 128]
        );
        assert_eq!(flat([0; 4], Color::TRANSPARENT), [0; 4]);
        // Half red on white, and on half of a blue.
        assert_eq!(flat([128, 0, 0, 128], Color::WHITE), [255, 127, 127, 255]);
        let half_blue = Color::new(0.0, 0.0, 1.0, 0.5);
        assert_eq!(flat([128, 0, 0, 128], half_blue), [170, 0, 85, 192]);
        assert_eq!(flat([0; 4], half_blue), [0, 0, 255, 128]);
    }
}
