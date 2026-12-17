use std::f32::consts::SQRT_2;

use plate_math::{Aabb, Affine2D, Vec2};

use crate::{sdf, Paint, Shape, Stroke, StrokeCap, StrokeJoin, StrokePosition};

/// Stable node handle. [`Scene::insert`](crate::Scene::insert) never hands out an ID the scene has
/// seen before, so a stale handle cannot point at a different node.
///
/// Callers may bring their own IDs through [`Scene::upsert`](crate::Scene::upsert). Zero is
/// reserved so FFI can use it for "no node".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct NodeId(pub u64);

#[derive(Clone, Debug, PartialEq)]
pub struct SceneNode {
    /// Assigned by the scene. Values set by callers are ignored.
    pub id: NodeId,
    /// Transforms, opacity, visibility, and frame clipping inherit from here. A node whose parent
    /// does not exist is drawn as a root.
    pub parent: Option<NodeId>,
    /// Order among siblings, lowest first. Ties keep insertion order. Parents draw below children.
    pub z_order: i32,
    /// Local space to parent space.
    pub transform: Affine2D,
    pub visible: bool,
    pub opacity: f32,
    pub shape: Shape,
    pub fill: Option<Paint>,
    pub stroke: Option<Stroke>,
}

impl SceneNode {
    /// Visible, opaque, unpainted root node.
    pub fn new(shape: Shape) -> Self {
        Self {
            id: NodeId::default(),
            parent: None,
            z_order: 0,
            transform: Affine2D::identity(),
            visible: true,
            opacity: 1.0,
            shape,
            fill: None,
            stroke: None,
        }
    }

    /// Local bounds including the stroke. May overestimate paths with miter joins or square caps.
    pub fn local_bounds(&self) -> Aabb {
        let bounds = self.shape.bounds();
        let Some(stroke) = &self.stroke else {
            return bounds;
        };
        let is_path = matches!(self.shape, Shape::Path(_));
        let reach = match stroke.position {
            StrokePosition::Outside => stroke.width,
            // Open paths ignore the position and stay centered.
            StrokePosition::Inside if !is_path => 0.0,
            StrokePosition::Center | StrokePosition::Inside => stroke.width * 0.5,
        };
        let miter = match stroke.join {
            StrokeJoin::Miter if is_path => stroke.miter_limit.max(1.0),
            _ => 1.0,
        };
        let cap = match stroke.cap {
            StrokeCap::Square if is_path => SQRT_2,
            _ => 1.0,
        };
        bounds.expand((reach * miter.max(cap)).max(0.0))
    }

    /// Checks if a local point touches painted pixels. Frames are solid even without a background.
    pub fn contains_local(&self, point: Vec2) -> bool {
        let stroke = self.stroke.as_ref();
        let distance = match &self.shape {
            Shape::Path(path) => {
                return self.fill.is_some() && path.contains(point)
                    || stroke.is_some_and(|stroke| path.stroke_contains(stroke, point));
            }
            Shape::Rect {
                width,
                height,
                radii,
            } => sdf::rounded_rect(point, *width, *height, *radii),
            Shape::Frame { width, height, .. } => {
                sdf::rounded_rect(point, *width, *height, [0.0; 4])
            }
            Shape::Ellipse { rx, ry } => sdf::ellipse(point, *rx, *ry),
        };
        let solid = self.fill.is_some() || matches!(self.shape, Shape::Frame { .. });
        solid && distance <= 0.0 || stroke.is_some_and(|stroke| stroke.covers(distance))
    }
}
