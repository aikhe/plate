use std::collections::HashMap;

use plate_math::Color;
use plate_scene::GradientStop;

/// Texels per gradient ramp.
pub const GRADIENT_WIDTH: u32 = 256;

/// Gradient ramps packed side by side in each texture row.
pub const GRADIENT_COLS: u32 = 16;

/// Texture width in texels (`GRADIENT_WIDTH * GRADIENT_COLS`).
pub const GRADIENT_ATLAS_WIDTH: u32 = GRADIENT_WIDTH * GRADIENT_COLS;

const RAMP_BYTES: usize = GRADIENT_WIDTH as usize * 4;
const ROW_BYTES: usize = GRADIENT_ATLAS_WIDTH as usize * 4;

/// `RGBA8` texture packing [`GRADIENT_COLS`] gradient ramps per row. Identical ramps share an index.
///
/// Colors mix in straight RGBA like SVG and Canvas, then store premultiplied so linear filtering
/// does not bleed the color of transparent stops. Each row is padded to [`GRADIENT_ATLAS_WIDTH`]
/// texels for direct upload.
#[derive(Clone, Debug, Default)]
pub struct GradientAtlas {
    data: Vec<u8>,
    count: u32,
    indices: HashMap<Vec<u8>, u32>,
    dirty: bool,
}

impl GradientAtlas {
    /// Adds a ramp and returns its index (`col = index % GRADIENT_COLS`, `row = index / GRADIENT_COLS`).
    ///
    /// Offsets follow SVG: they are clamped to `0..=1`, and to at least the previous offset. No
    /// stops gives a transparent ramp.
    pub fn pack(&mut self, stops: &[GradientStop]) -> u32 {
        let ramp = bake_ramp(stops);
        if let Some(&index) = self.indices.get(&ramp) {
            return index;
        }
        let index = self.count;
        self.count += 1;
        let row = (index / GRADIENT_COLS) as usize;
        let col = (index % GRADIENT_COLS) as usize;
        let needed = (row + 1) * ROW_BYTES;
        if self.data.len() < needed {
            self.data.resize(needed, 0);
        }
        let start = row * ROW_BYTES + col * RAMP_BYTES;
        self.data[start..start + RAMP_BYTES].copy_from_slice(&ramp);
        self.indices.insert(ramp, index);
        self.dirty = true;
        index
    }

    /// Number of unique ramps stored.
    pub fn len(&self) -> u32 {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Normalized V coordinate of a ramp's row center. Changes whenever a new row is added, so
    /// compute it after packing or use `texelFetch` with the ramp index.
    pub fn row_v(&self, index: u32) -> f32 {
        let row = index / GRADIENT_COLS;
        (row as f32 + 0.5) / self.height().max(1) as f32
    }

    /// Data for [`GRADIENT_ATLAS_WIDTH`] by [`GradientAtlas::height`] texels.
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

    /// Drops every ramp. All indices become invalid.
    pub fn reset(&mut self) {
        self.data.clear();
        self.count = 0;
        self.indices.clear();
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

    fn texel(atlas: &GradientAtlas, index: u32, x: usize) -> [u8; 4] {
        let row = (index / GRADIENT_COLS) as usize;
        let col = (index % GRADIENT_COLS) as usize;
        let start = row * ROW_BYTES + col * RAMP_BYTES + x * 4;
        atlas.data()[start..start + 4].try_into().unwrap()
    }

    #[test]
    fn ramps_interpolate_between_stops() {
        let mut atlas = GradientAtlas::default();
        atlas.pack(&[stop(0.0, RED)]);
        let index = atlas.pack(&[stop(0.2, RED), stop(0.6, BLUE), stop(1.0, Color::WHITE)]);
        assert_eq!(
            (index, atlas.len(), atlas.height(), atlas.row_v(index)),
            (1, 2, 1, 0.5)
        );
        assert_eq!(texel(&atlas, index, 0), [255, 0, 0, 255]);
        assert_eq!(texel(&atlas, index, 51), [255, 0, 0, 255]);
        let [r, g, b, a] = texel(&atlas, index, 102);
        assert!(r.abs_diff(128) <= 1 && g == 0 && b.abs_diff(128) <= 1 && a == 255);
        assert_eq!(texel(&atlas, index, 153), [0, 0, 255, 255]);
        assert_eq!(texel(&atlas, index, 255), [255; 4]);
    }

    #[test]
    fn wraps_to_next_row_after_gradient_cols() {
        let mut atlas = GradientAtlas::default();
        for i in 0..=GRADIENT_COLS {
            let color = Color::from_rgba8(i as u8 * 10, 0, 255 - i as u8 * 10, 255);
            let idx = atlas.pack(&[stop(0.0, color)]);
            assert_eq!(idx, i);
        }
        assert_eq!(atlas.len(), GRADIENT_COLS + 1);
        assert_eq!(atlas.height(), 2);
        assert_eq!(atlas.data().len(), 2 * ROW_BYTES);
        assert_eq!(atlas.row_v(GRADIENT_COLS), 0.75);
        let expected = Color::from_rgba8(
            GRADIENT_COLS as u8 * 10,
            0,
            255 - GRADIENT_COLS as u8 * 10,
            255,
        )
        .to_rgba8();
        assert_eq!(texel(&atlas, GRADIENT_COLS, 0), expected);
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
