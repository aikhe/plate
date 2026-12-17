use std::collections::HashMap;

use plate_math::Color;
use plate_scene::GradientStop;

/// Texels per gradient ramp.
pub const GRADIENT_WIDTH: u32 = 256;

const ROW_BYTES: usize = GRADIENT_WIDTH as usize * 4;

/// `RGBA8` texture with one gradient ramp per row. Identical ramps share a row.
///
/// Colors mix in straight RGBA like SVG and Canvas, then store premultiplied so linear filtering
/// does not bleed the color of transparent stops. Texel `i` holds offset `i / 255`, so sample at
/// `u = (t * 255 + 0.5) / 256`.
#[derive(Clone, Debug, Default)]
pub struct GradientAtlas {
    data: Vec<u8>,
    rows: HashMap<Vec<u8>, u32>,
    dirty: bool,
}

impl GradientAtlas {
    /// Adds a ramp and returns its row.
    ///
    /// Offsets follow SVG: they are clamped to `0..=1`, and to at least the previous offset. No
    /// stops gives a transparent ramp.
    pub fn pack(&mut self, stops: &[GradientStop]) -> u32 {
        let ramp = bake_ramp(stops);
        if let Some(row) = self.rows.get(&ramp) {
            return *row;
        }
        let row = self.height();
        self.data.extend_from_slice(&ramp);
        self.rows.insert(ramp, row);
        self.dirty = true;
        row
    }

    /// Normalized V coordinate of a row's center. Changes whenever a row is added, so compute it
    /// after packing or use `texelFetch` with the row index.
    pub fn row_v(&self, row: u32) -> f32 {
        (row as f32 + 0.5) / self.height().max(1) as f32
    }

    /// Data for `GRADIENT_WIDTH` by [`GradientAtlas::height`] texels.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub fn height(&self) -> u32 {
        (self.data.len() / ROW_BYTES) as u32
    }

    /// Checks if the data changed since the last [`GradientAtlas::mark_clean`].
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn mark_clean(&mut self) {
        self.dirty = false;
    }

    /// Drops every ramp. All rows become invalid.
    pub fn reset(&mut self) {
        self.data.clear();
        self.rows.clear();
        self.dirty = true;
    }
}

fn bake_ramp(stops: &[GradientStop]) -> Vec<u8> {
    let mut previous = 0.0f32;
    let stops: Vec<GradientStop> = stops
        .iter()
        .map(|stop| {
            // `max` ignores NaN, so invalid offsets fall back to the previous one.
            previous = previous.max(stop.position).min(1.0);
            GradientStop {
                position: previous,
                ..*stop
            }
        })
        .collect();

    (0..GRADIENT_WIDTH)
        .flat_map(|i| {
            let t = i as f32 / (GRADIENT_WIDTH - 1) as f32;
            sample(&stops, t).premultiplied().to_rgba8()
        })
        .collect()
}

/// Color at `t`. Where stops share an offset, the last one wins from that offset on.
fn sample(stops: &[GradientStop], t: f32) -> Color {
    let (before, after) = stops.split_at(stops.partition_point(|stop| stop.position <= t));
    match (before.last(), after.first()) {
        (Some(from), Some(to)) => {
            let amount = (t - from.position) / (to.position - from.position);
            from.color.lerp(to.color, amount)
        }
        (Some(edge), None) | (None, Some(edge)) => edge.color,
        (None, None) => Color::TRANSPARENT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: Color = Color::new(1.0, 0.0, 0.0, 1.0);
    const BLUE: Color = Color::new(0.0, 0.0, 1.0, 1.0);

    fn stop(position: f32, color: Color) -> GradientStop {
        GradientStop { position, color }
    }

    fn texel(atlas: &GradientAtlas, row: u32, x: usize) -> [u8; 4] {
        let start = row as usize * ROW_BYTES + x * 4;
        atlas.data()[start..start + 4].try_into().unwrap()
    }

    #[test]
    fn ramps_interpolate_between_stops() {
        let mut atlas = GradientAtlas::default();
        atlas.pack(&[stop(0.0, RED)]);
        let row = atlas.pack(&[stop(0.2, RED), stop(0.6, BLUE), stop(1.0, Color::WHITE)]);
        assert_eq!((row, atlas.height(), atlas.row_v(row)), (1, 2, 0.75));
        assert_eq!(texel(&atlas, row, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&atlas, row, 51), [255, 0, 0, 255]);
        let [r, g, b, a] = texel(&atlas, row, 102);
        assert!(r.abs_diff(128) <= 1 && g == 0 && b.abs_diff(128) <= 1 && a == 255);
        assert_eq!(texel(&atlas, row, 153), [0, 0, 255, 255]);
        assert_eq!(texel(&atlas, row, 255), [255; 4]);
    }

    #[test]
    fn colors_are_premultiplied_after_mixing() {
        let mut atlas = GradientAtlas::default();
        let row = atlas.pack(&[stop(0.0, RED), stop(1.0, RED.with_alpha(0.0))]);
        for x in 0..256 {
            let [r, _, _, a] = texel(&atlas, row, x);
            assert_eq!(r, a);
        }
    }

    #[test]
    fn handles_hard_and_unordered_stops() {
        let mut atlas = GradientAtlas::default();
        let hard = atlas.pack(&[stop(0.0, RED), stop(0.5, RED), stop(0.5, BLUE)]);
        assert_eq!(texel(&atlas, hard, 127), [255, 0, 0, 255]);
        assert_eq!(texel(&atlas, hard, 128), [0, 0, 255, 255]);

        // The last stop moves up to 0.5, which makes the same hard edge and shares its row.
        let unordered = atlas.pack(&[stop(0.0, RED), stop(0.5, RED), stop(0.1, BLUE)]);
        assert_eq!(unordered, hard);

        let invalid = atlas.pack(&[stop(f32::NAN, RED), stop(1.0, BLUE)]);
        assert_eq!(texel(&atlas, invalid, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&atlas, invalid, 255), [0, 0, 255, 255]);
        let empty = atlas.pack(&[]);
        assert_eq!(texel(&atlas, empty, 128), [0; 4]);
    }
}
