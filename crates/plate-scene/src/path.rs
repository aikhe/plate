use std::f32::consts::SQRT_2;

use plate_math::{winding_number, Aabb, Affine2D, CubicBezier, QuadBezier, Vec2};

use crate::{sdf, FillRule, Stroke, StrokeCap};

/// Control point distance that makes a cubic follow a quarter circle.
const KAPPA: f32 = 0.552_284_8;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathCmd {
    MoveTo(Vec2),
    LineTo(Vec2),
    /// Control point, then end point.
    QuadTo(Vec2, Vec2),
    /// Two control points, then end point.
    CubicTo(Vec2, Vec2, Vec2),
    Close,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PathData {
    pub commands: Vec<PathCmd>,
    pub fill_rule: FillRule,
}

/// One subpath as connected quadratics. Closed contours end exactly where they start.
#[derive(Clone, Debug, PartialEq)]
pub struct Contour {
    pub start: Vec2,
    pub curves: Vec<QuadBezier>,
    pub closed: bool,
    /// Where the caps of a contour without any length point.
    pub direction: Vec2,
}

impl Contour {
    fn new(start: Vec2) -> Self {
        Self {
            start,
            curves: Vec::new(),
            closed: false,
            direction: Vec2::new(1.0, 0.0),
        }
    }

    /// Adds a straight line back to the start if the contour does not already end there.
    fn join_ends(&mut self) {
        let end = self.curves.last().map_or(self.start, |curve| curve.p2);
        if end != self.start {
            self.curves.push(QuadBezier::from_line(end, self.start));
        }
    }
}

impl PathData {
    /// Outline of a rectangle spanning `(0, 0)` to `(width, height)`, drawn like an SVG `<rect>`:
    /// clockwise from the left end of the top edge. Radii go top-left, top-right, bottom-right,
    /// bottom-left, and shrink to fit.
    pub fn rounded_rect(width: f32, height: f32, radii: [f32; 4]) -> Self {
        let [tl, tr, br, bl] = sdf::fit_radii(width, height, radii);
        let mut builder = PathBuilder::new();
        builder.move_to(Vec2::new(tl, 0.0));
        // Every corner with its radius, and the directions into and out of it.
        let [right, down] = [Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
        for (corner, radius, into, out) in [
            (Vec2::new(width, 0.0), tr, right, down),
            (Vec2::new(width, height), br, down, -right),
            (Vec2::new(0.0, height), bl, -right, -down),
            (Vec2::ZERO, tl, -down, right),
        ] {
            let handle = radius * (1.0 - KAPPA);
            builder.line_to(corner - into * radius);
            if radius > 0.0 {
                builder.cubic_to(
                    corner - into * handle,
                    corner + out * handle,
                    corner + out * radius,
                );
            }
        }
        builder.close().build()
    }

    /// Outline of an ellipse around `(0, 0)`, drawn like an SVG `<ellipse>`: clockwise from its right
    /// end.
    pub fn ellipse(rx: f32, ry: f32) -> Self {
        let [x, y] = [Vec2::new(rx, 0.0), Vec2::new(0.0, ry)];
        let mut builder = PathBuilder::new();
        builder.move_to(x);
        for (from, to) in [(x, y), (y, -x), (-x, -y), (-y, x)] {
            builder.cubic_to(from + to * KAPPA, to + from * KAPPA, to);
        }
        builder.close().build()
    }

    /// Exact bounds of the outline, without stroke.
    pub fn bounds(&self) -> Aabb {
        let mut bounds = Aabb::EMPTY;
        let mut start = Vec2::ZERO;
        let mut pen = None;
        for command in &self.commands {
            let (from, to) = match *command {
                PathCmd::MoveTo(p) => {
                    start = p;
                    pen = Some(p);
                    continue;
                }
                PathCmd::LineTo(p) => {
                    let from = pen.unwrap_or(p);
                    bounds = bounds.include_point(from).include_point(p);
                    (from, p)
                }
                PathCmd::QuadTo(c, p) => {
                    let from = pen.unwrap_or(c);
                    bounds = bounds.union(QuadBezier::new(from, c, p).bounds());
                    (from, p)
                }
                PathCmd::CubicTo(c1, c2, p) => {
                    let from = pen.unwrap_or(c1);
                    bounds = bounds.union(CubicBezier::new(from, c1, c2, p).bounds());
                    (from, p)
                }
                PathCmd::Close => {
                    let Some(from) = pen else { continue };
                    bounds = bounds.include_point(from);
                    (from, start)
                }
            };
            if pen.is_none() {
                start = from;
            }
            pen = Some(to);
        }
        bounds
    }

    /// Splits the path into subpaths, converting cubics within `tolerance`.
    ///
    /// Follows Canvas rules: drawing without a `MoveTo` starts at the first point given, and
    /// drawing after `Close` continues from the start of the closed subpath.
    pub fn contours(&self, tolerance: f32) -> Vec<Contour> {
        let mut contours = Vec::new();
        let mut current: Option<Contour> = None;
        let mut pen = None;

        for command in &self.commands {
            match *command {
                PathCmd::MoveTo(p) => {
                    contours.extend(current.take());
                    pen = Some(p);
                }
                PathCmd::LineTo(p) => {
                    let from = pen.unwrap_or(p);
                    let contour = current.get_or_insert_with(|| Contour::new(from));
                    contour.curves.push(QuadBezier::from_line(from, p));
                    pen = Some(p);
                }
                PathCmd::QuadTo(c, p) => {
                    let from = pen.unwrap_or(c);
                    let contour = current.get_or_insert_with(|| Contour::new(from));
                    contour.curves.push(QuadBezier::new(from, c, p));
                    pen = Some(p);
                }
                PathCmd::CubicTo(c1, c2, p) => {
                    let from = pen.unwrap_or(c1);
                    let contour = current.get_or_insert_with(|| Contour::new(from));
                    CubicBezier::new(from, c1, c2, p).to_quadratics(tolerance, &mut contour.curves);
                    pen = Some(p);
                }
                PathCmd::Close => {
                    let Some(from) = pen else { continue };
                    let mut contour = current.take().unwrap_or_else(|| Contour::new(from));
                    contour.join_ends();
                    contour.closed = true;
                    pen = Some(contour.start);
                    contours.push(contour);
                }
            }
        }
        contours.extend(current);
        contours
    }

    /// Quadratics for filling. Open subpaths are closed with a straight line.
    pub fn to_quad_beziers(&self, tolerance: f32) -> Vec<QuadBezier> {
        self.contours(tolerance)
            .into_iter()
            .flat_map(|mut contour| {
                contour.join_ends();
                contour.curves
            })
            .collect()
    }

    /// Checks if a point is inside the filled area.
    pub fn contains(&self, point: Vec2) -> bool {
        let curves = self.to_quad_beziers(self.hit_tolerance());
        self.fill_rule.contains(winding_number(&curves, point))
    }

    /// Checks if a point is on the stroke, and not in a gap between its dashes. Joins are treated as
    /// round.
    pub fn stroke_contains(&self, stroke: &Stroke, point: Vec2) -> bool {
        let half = stroke.width * 0.5;
        let is_covered = |past: f32, aside: f32| match stroke.cap {
            _ if past <= 0.0 => aside <= half,
            StrokeCap::Butt => false,
            StrokeCap::Round => past.hypot(aside) <= half,
            StrokeCap::Square => past.max(aside) <= half,
        };
        stroke.width > 0.0 && self.any_dash(stroke, point, &Affine2D::identity(), half, is_covered)
    }

    /// Checks if a local point is within `tolerance` of the middle of the stroke, measured after
    /// `transform`.
    pub(crate) fn is_near_stroke(
        &self,
        stroke: &Stroke,
        point: Vec2,
        transform: &Affine2D,
        tolerance: f32,
    ) -> bool {
        self.any_dash(stroke, point, transform, tolerance, |past, aside| {
            past.hypot(aside) <= tolerance
        })
    }

    /// Looks for a dash, or a whole subpath of a solid stroke, that a point is close enough to.
    /// `is_close` gets how far the point is past an open end, and how far from the middle of the
    /// stroke, both after `transform`. Nothing further than `reach` in both directions is asked for.
    fn any_dash(
        &self,
        stroke: &Stroke,
        point: Vec2,
        transform: &Affine2D,
        reach: f32,
        is_close: impl Fn(f32, f32) -> bool,
    ) -> bool {
        let side = if self.contains(point) { -1.0 } else { 1.0 };
        let middle = stroke.middle() * transform.mean_scale() * side;
        let reach = (reach + middle.abs()) * SQRT_2;
        let target = transform.transform_point(point);
        self.contours(self.hit_tolerance())
            .into_iter()
            .any(|contour| {
                // Open subpaths are always centered.
                let middle = if contour.closed { middle } else { 0.0 };
                contour.dashes(stroke).iter().any(|dash| {
                    dash.offsets(target, transform, reach)
                        .any(|[past, aside]| is_close(past, (aside - middle).abs()))
                })
            })
    }

    fn hit_tolerance(&self) -> f32 {
        let bounds = self.bounds();
        bounds.width().max(bounds.height()) * 1e-5
    }
}

/// Chainable builder for [`PathData`].
#[derive(Clone, Debug, Default)]
pub struct PathBuilder {
    path: PathData,
}

impl PathBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn move_to(&mut self, p: Vec2) -> &mut Self {
        self.push(PathCmd::MoveTo(p))
    }

    pub fn line_to(&mut self, p: Vec2) -> &mut Self {
        self.push(PathCmd::LineTo(p))
    }

    pub fn quad_to(&mut self, control: Vec2, p: Vec2) -> &mut Self {
        self.push(PathCmd::QuadTo(control, p))
    }

    pub fn cubic_to(&mut self, control1: Vec2, control2: Vec2, p: Vec2) -> &mut Self {
        self.push(PathCmd::CubicTo(control1, control2, p))
    }

    pub fn close(&mut self) -> &mut Self {
        self.push(PathCmd::Close)
    }

    pub fn fill_rule(&mut self, fill_rule: FillRule) -> &mut Self {
        self.path.fill_rule = fill_rule;
        self
    }

    /// Returns the path and resets the builder.
    pub fn build(&mut self) -> PathData {
        std::mem::take(&mut self.path)
    }

    fn push(&mut self, command: PathCmd) -> &mut Self {
        self.path.commands.push(command);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StrokePosition;
    use plate_math::Color;

    const fn v(x: f32, y: f32) -> Vec2 {
        Vec2::new(x, y)
    }

    #[test]
    fn open_subpaths_close_for_fill_only() {
        let path = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .line_to(v(10.0, 0.0))
            .line_to(v(10.0, 10.0))
            .move_to(v(20.0, 0.0))
            .line_to(v(30.0, 0.0))
            .line_to(v(30.0, 10.0))
            .close()
            .build();
        let contours = path.contours(0.1);
        assert_eq!(contours.len(), 2);
        assert_eq!((contours[0].curves.len(), contours[0].closed), (2, false));
        assert_eq!((contours[1].curves.len(), contours[1].closed), (3, true));
        assert_eq!(path.to_quad_beziers(0.1).len(), 6);
        assert!(path.contains(v(8.0, 4.0)));
        assert!(!path.contains(v(2.0, 8.0)));
    }

    #[test]
    fn drawing_continues_from_the_start_after_close() {
        let path = PathBuilder::new()
            .line_to(v(5.0, 5.0))
            .line_to(v(10.0, 5.0))
            .line_to(v(10.0, 10.0))
            .close()
            .quad_to(v(0.0, 5.0), v(5.0, 0.0))
            .build();
        assert_eq!(path.contours(0.1)[1].start, v(5.0, 5.0));
        assert_eq!(
            path.bounds(),
            Aabb {
                min: v(2.5, 0.0),
                max: v(10.0, 10.0)
            }
        );
    }

    #[test]
    fn bounds_follow_the_curve() {
        let path = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .quad_to(v(5.0, 10.0), v(10.0, 0.0))
            .build();
        assert_eq!(path.bounds(), Aabb::from_xywh(0.0, 0.0, 10.0, 5.0));
        assert!(PathData::default().bounds().is_empty());
    }

    #[test]
    fn stroke_hits_respect_width_and_position() {
        let stroke = |position| Stroke {
            position,
            ..Stroke::new(Color::BLACK, 4.0)
        };
        let mut builder = PathBuilder::new();
        builder.move_to(v(0.0, 0.0)).line_to(v(100.0, 0.0));
        let open = builder.clone().build();
        let closed = builder.line_to(v(50.0, 80.0)).close().build();

        for (path, position, above, below) in [
            (&open, StrokePosition::Center, true, true),
            (&open, StrokePosition::Outside, true, true),
            (&closed, StrokePosition::Inside, false, true),
            (&closed, StrokePosition::Outside, true, false),
        ] {
            let stroke = stroke(position);
            assert_eq!(path.stroke_contains(&stroke, v(50.0, -1.9)), above);
            assert_eq!(path.stroke_contains(&stroke, v(50.0, 1.9)), below);
            assert!(!path.stroke_contains(&stroke, v(50.0, 4.1)));
        }
    }
}
