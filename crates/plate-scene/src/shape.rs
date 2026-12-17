use plate_math::{Aabb, Color, Vec2};

use crate::PathData;

/// Local-space geometry. Position shapes with the node's transform.
#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    /// Spans `(0, 0)` to `(width, height)`. Radii go top-left, top-right, bottom-right,
    /// bottom-left, and shrink to fit like CSS.
    Rect {
        width: f32,
        height: f32,
        radii: [f32; 4],
    },
    /// Centered at `(0, 0)`, unlike `Rect` and `Frame`.
    Ellipse {
        rx: f32,
        ry: f32,
    },
    Path(PathData),
    /// Artboard spanning `(0, 0)` to `(width, height)`.
    Frame {
        width: f32,
        height: f32,
        background: Option<Color>,
        /// Hides the parts of descendants outside the frame.
        clip: bool,
        show_checkerboard: bool,
    },
}

impl Shape {
    /// Local bounds of the outline, without stroke. Gradients are relative to this box.
    pub fn bounds(&self) -> Aabb {
        match self {
            Self::Rect { width, height, .. } | Self::Frame { width, height, .. } => {
                Aabb::from_xywh(0.0, 0.0, *width, *height)
            }
            Self::Ellipse { rx, ry } => Aabb {
                min: Vec2::new(-rx, -ry),
                max: Vec2::new(*rx, *ry),
            },
            Self::Path(path) => path.bounds(),
        }
    }
}
