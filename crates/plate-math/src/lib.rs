//! 2D math for Plate: vectors, affine transforms, bounds, colors, and Bézier curves.

mod aabb;
mod affine;
mod bezier;
mod color;
mod vec2;

pub use aabb::Aabb;
pub use affine::Affine2D;
pub use bezier::{root_code, winding_number, CubicBezier, QuadBezier, ROOT_FIRST, ROOT_SECOND};
pub use color::Color;
pub use vec2::Vec2;
