use std::borrow::Cow;

use plate_math::{Aabb, Color, Vec2};

use crate::{PathData, TextAlign};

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
    /// Texture stretched over `(0, 0)` to `(width, height)`. Fills and strokes do not apply.
    Image {
        /// Names an image uploaded to the renderer. Nothing is drawn until it is there.
        image_id: u32,
        width: f32,
        height: f32,
        /// Part of the image to show, as `[u0, v0, u1, v1]` from 0 to 1. Starts at the top left.
        uv: [f32; 4],
        /// Keeps the image's pixels crisp instead of smoothing them.
        pixelated: bool,
    },
    /// Container without an outline or paints of its own. Only its children are drawn and hit.
    Group,
    /// Artboard spanning `(0, 0)` to `(width, height)`.
    Frame {
        width: f32,
        height: f32,
        /// Same order and fit as those of `Rect`. Clipping follows them.
        radii: [f32; 4],
        background: Option<Color>,
        /// Hides the parts of descendants outside the frame.
        clip: bool,
        show_checkerboard: bool,
    },
    /// Resolution-independent GPU text laid out from a registered TrueType/OpenType font.
    Text {
        font_id: u32,
        text: String,
        font_size: f32,
        /// Line height in local units. Values `<= 0` use the font's natural metrics.
        line_height: f32,
        /// Extra horizontal spacing between glyphs in local units.
        letter_spacing: f32,
        /// Word-wraps lines to this width when `Some(w)` with `w > 0`.
        max_width: Option<f32>,
        align: TextAlign,
    },
}

impl Shape {
    /// Shows all of an image.
    pub const FULL_UV: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

    /// Local bounds of the outline, without stroke. Gradients are relative to this box. Groups have
    /// none.
    pub fn bounds(&self) -> Aabb {
        match self {
            Self::Rect { width, height, .. }
            | Self::Image { width, height, .. }
            | Self::Frame { width, height, .. } => Aabb::from_xywh(0.0, 0.0, *width, *height),
            Self::Ellipse { rx, ry } => Aabb {
                min: Vec2::new(-rx, -ry),
                max: Vec2::new(*rx, *ry),
            },
            Self::Path(path) => path.bounds(),
            Self::Group | Self::Text { .. } => Aabb::EMPTY,
        }
    }

    /// The shape as a path, which starts and turns like the same shape in SVG. Images, groups, and
    /// unshaped text nodes have none here (text outlines come from [`Scene::text_path`]).
    pub fn outline(&self) -> Option<Cow<'_, PathData>> {
        match self {
            Self::Rect {
                width,
                height,
                radii,
            }
            | Self::Frame {
                width,
                height,
                radii,
                ..
            } => Some(Cow::Owned(PathData::rounded_rect(*width, *height, *radii))),
            Self::Ellipse { rx, ry } => Some(Cow::Owned(PathData::ellipse(*rx, *ry))),
            Self::Path(path) => Some(Cow::Borrowed(path)),
            Self::Image { .. } | Self::Group | Self::Text { .. } => None,
        }
    }

    /// Checks if fills and strokes apply.
    pub fn is_paintable(&self) -> bool {
        !matches!(self, Self::Image { .. } | Self::Group)
    }
}
