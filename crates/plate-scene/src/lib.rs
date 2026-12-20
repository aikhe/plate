//! Retained 2D scene graph for Plate: nodes, styles, camera, culling, and hit testing.
//!
//! Space is Y-down throughout, matching the DOM, Canvas, and SVG.

mod camera;
mod dash;
mod node;
mod path;
mod scene;
pub mod sdf;
mod shape;
mod spatial_index;
mod style;
mod text;

pub use camera::Camera;
pub use node::{NodeId, SceneNode};
pub use path::{Contour, PathBuilder, PathCmd, PathData};
pub use scene::{Change, ResolvedNode, Scene};
pub use shape::Shape;
pub use spatial_index::SpatialIndex;
pub use style::{
    BlendMode, Effect, FillRule, GradientStop, LinearGradient, Paint, RadialGradient, Stroke,
    StrokeCap, StrokeJoin, StrokePosition,
};
pub use text::{FontData, FontError, TextAlign};
