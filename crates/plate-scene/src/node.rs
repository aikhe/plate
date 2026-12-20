use std::f32::consts::SQRT_2;

use plate_math::{Aabb, Affine2D, Vec2};

use crate::{
    sdf, BlendMode, Effect, Paint, PathData, Shape, Stroke, StrokeCap, StrokeJoin, StrokePosition,
};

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
    /// Optional local-space path that clips this node's descendants.
    pub clip_path: Option<PathData>,
    pub blend_mode: BlendMode,
    pub effects: Vec<Effect>,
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
            clip_path: None,
            blend_mode: BlendMode::Normal,
            effects: Vec::new(),
        }
    }

    /// Checks if everything in this node is drawn together before it fades, blends, filters,
    /// or is masked by an arbitrary clip path. Other nodes pass their opacity on to each child.
    pub fn is_isolated(&self) -> bool {
        self.clip_path.is_some()
            || self.blend_mode != BlendMode::Normal
            || !self.effects.is_empty()
            || matches!(self.shape, Shape::Frame { .. } | Shape::Group)
                && self.opacity > 0.0
                && self.opacity < 1.0
    }

    /// Checks if this is drawn curve by curve. All paths and text are, and so is every other shape
    /// with a dashed stroke, since dashes follow the length of the outline.
    pub fn is_drawn_as_path(&self) -> bool {
        let is_dashed = || self.stroke.as_ref().is_some_and(Stroke::is_dashed);
        matches!(self.shape, Shape::Path(_) | Shape::Text { .. })
            || self.shape.is_paintable() && is_dashed()
    }

    /// Local bounds including stroke and layer effects. May overestimate paths with miter joins or
    /// square caps. For [`Shape::Text`], pass its shaped outline via [`Self::local_bounds_with_outline`].
    pub fn local_bounds(&self) -> Aabb {
        self.local_bounds_with_outline(None)
    }

    /// Like [`Self::local_bounds`], using `text_outline` for [`Shape::Text`] nodes.
    pub fn local_bounds_with_outline(&self, text_outline: Option<&PathData>) -> Aabb {
        let mut bounds = match (&self.shape, text_outline) {
            (Shape::Text { .. }, Some(path)) => path.bounds(),
            _ => self.shape.bounds(),
        };
        if let Some(stroke) = self.stroke.as_ref().filter(|_| self.shape.is_paintable()) {
            let is_path = matches!(self.shape, Shape::Path(_) | Shape::Text { .. });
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
                StrokeCap::Square if self.is_drawn_as_path() => SQRT_2,
                _ => 1.0,
            };
            bounds = bounds.expand((reach * miter.max(cap)).max(0.0));
        }
        for effect in &self.effects {
            bounds = effect.expand_bounds(bounds);
        }
        bounds
    }

    /// Checks if a local point touches painted pixels. Frames and images are always solid.
    pub fn contains_local(&self, point: Vec2) -> bool {
        self.contains_local_with_outline(point, None)
    }

    /// Like [`Self::contains_local`], using `text_outline` for [`Shape::Text`] nodes.
    pub fn contains_local_with_outline(
        &self,
        point: Vec2,
        text_outline: Option<&PathData>,
    ) -> bool {
        let stroke = self.stroke.as_ref();
        let on_dash = |stroke: &Stroke| {
            let outline = self.shape.outline();
            outline.is_some_and(|outline| outline.stroke_contains(stroke, point))
        };
        let distance = match &self.shape {
            Shape::Path(path) => {
                return self.fill.is_some() && path.contains(point)
                    || stroke.is_some_and(|stroke| path.stroke_contains(stroke, point));
            }
            Shape::Text { .. } => {
                return text_outline.is_some_and(|path| {
                    self.fill.is_some() && path.contains(point)
                        || stroke.is_some_and(|stroke| path.stroke_contains(stroke, point))
                });
            }
            Shape::Rect {
                width,
                height,
                radii,
            }
            | Shape::Frame {
                width,
                height,
                radii,
                ..
            } => sdf::rounded_rect(point, *width, *height, *radii),
            Shape::Ellipse { rx, ry } => sdf::ellipse(point, *rx, *ry),
            Shape::Image { .. } => return self.shape.bounds().contains_point(point),
            Shape::Group => return false,
        };
        let solid = self.fill.is_some() || matches!(self.shape, Shape::Frame { .. });
        solid && distance <= 0.0
            || stroke.is_some_and(|stroke| {
                if stroke.is_dashed() {
                    on_dash(stroke)
                } else {
                    stroke.covers(distance)
                }
            })
    }

    /// Checks if a local point is within `tolerance` world units of the middle of the stroke, or of
    /// one of its dashes, which makes thin strokes easy to pick. Never true without a stroke. Skewed rectangles and ellipses,
    /// and rounded corners stretched unevenly, are approximated.
    pub fn is_near_stroke(&self, point: Vec2, world: &Affine2D, tolerance: f32) -> bool {
        self.is_near_stroke_with_outline(point, world, tolerance, None)
    }

    /// Like [`Self::is_near_stroke`], using `text_outline` for [`Shape::Text`] nodes.
    pub fn is_near_stroke_with_outline(
        &self,
        point: Vec2,
        world: &Affine2D,
        tolerance: f32,
        text_outline: Option<&PathData>,
    ) -> bool {
        let Some(stroke) = self.stroke.as_ref().filter(|stroke| stroke.width > 0.0) else {
            return false;
        };
        if matches!(self.shape, Shape::Text { .. }) {
            return text_outline
                .is_some_and(|outline| outline.is_near_stroke(stroke, point, world, tolerance));
        }
        if self.is_drawn_as_path() {
            let outline = self.shape.outline();
            return outline
                .is_some_and(|outline| outline.is_near_stroke(stroke, point, world, tolerance));
        }
        // Distances are measured at world scale. Without skew, stretching the shape along its own
        // axes gives the same ones as transforming it.
        let scale = world.axis_scales();
        let mean_scale = world.mean_scale();
        let stretched = Vec2::new(point.x * scale.x, point.y * scale.y);
        let distance = match &self.shape {
            Shape::Rect {
                width,
                height,
                radii,
            }
            | Shape::Frame {
                width,
                height,
                radii,
                ..
            } => {
                let radii = radii.map(|radius| radius * mean_scale);
                sdf::rounded_rect(stretched, width * scale.x, height * scale.y, radii)
            }
            Shape::Ellipse { rx, ry } => sdf::ellipse(stretched, rx * scale.x, ry * scale.y),
            Shape::Path(_) | Shape::Text { .. } | Shape::Image { .. } | Shape::Group => {
                return false
            }
        };
        (distance - stroke.middle() * mean_scale).abs() <= tolerance
    }
}
