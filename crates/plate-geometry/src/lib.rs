//! Turns Plate shapes into texture data for the GPU: Slug curves, gradient ramps, and strokes.

mod atlas;
mod gradient;
mod slug;
mod stroke;

pub use atlas::{BandAtlas, CurveAtlas, TexelAtlas, ATLAS_WIDTH};
pub use gradient::{GradientAtlas, GRADIENT_ATLAS_WIDTH, GRADIENT_COLS, GRADIENT_WIDTH};
pub use slug::{eval_slug_coverage, SlugAtlas, SlugShapeHandle, MAX_BANDS, THIN_RAYS, THIN_SIZE};
pub use stroke::stroke_to_quads;
