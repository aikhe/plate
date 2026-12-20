use std::f32::consts::{FRAC_PI_4, PI};

use plate_math::{winding_number, QuadBezier, Vec2};
use plate_scene::{Contour, FillRule, PathData, Stroke, StrokeCap, StrokeJoin, StrokePosition};

const MAX_SPLIT_DEPTH: u8 = 10;

/// Converts a stroke into closed outlines to fill with [`FillRule::NonZero`].
///
/// Every segment, join, and cap becomes its own piece wound the same way, so overlaps only add up
/// and tight curves cannot cancel into holes. Curves stay quadratic, so edges stay smooth when
/// zoomed in. Outlines are within about `tolerance` of the exact stroke.
///
/// `Inside` and `Outside` strokes extend to one side of the outline. An inside stroke wider than
/// the shape itself comes out the other side, so clip it to the fill if that matters. Open
/// subpaths are always centered.
///
/// Dashes follow the length of the outline itself, whatever side the stroke is on.
pub fn stroke_to_quads(path: &PathData, stroke: &Stroke, tolerance: f32) -> Vec<QuadBezier> {
    if !stroke.width.is_finite() || stroke.width <= 0.0 {
        return Vec::new();
    }
    let tolerance = tolerance.max(stroke.width * 1e-5);
    let fill = match stroke.position {
        StrokePosition::Center => Vec::new(),
        StrokePosition::Inside | StrokePosition::Outside => path.to_quad_beziers(tolerance),
    };

    let mut expander = Expander {
        out: Vec::new(),
        left: 0.0,
        right: 0.0,
        tolerance,
        open_edge: None,
    };
    for contour in path.contours(tolerance) {
        let is_centered = stroke.position == StrokePosition::Center || !contour.closed;
        (expander.left, expander.right) = if is_centered {
            (stroke.width * 0.5, stroke.width * 0.5)
        } else {
            let inside = stroke.position == StrokePosition::Inside;
            if interior_is_left(&contour, &fill, path.fill_rule) == inside {
                (stroke.width, 0.0)
            } else {
                (0.0, stroke.width)
            }
        };
        for dash in contour.dashes(stroke) {
            expander.contour(&dash, stroke);
        }
    }
    expander.out
}

/// Builds the pieces of one contour. Left is the +90 degree side of the direction of travel.
struct Expander {
    out: Vec<QuadBezier>,
    left: f32,
    right: f32,
    tolerance: f32,
    /// Closing edge of the last curve piece, held back so a matching neighbor can cancel it.
    open_edge: Option<(Vec2, Vec2)>,
}

impl Expander {
    fn contour(&mut self, contour: &Contour, stroke: &Stroke) {
        let mut segments = Vec::new();
        for curve in &contour.curves {
            push_segments(*curve, self.tolerance, &mut segments);
        }

        let (Some(first), Some(last)) = (segments.first(), segments.last()) else {
            // Subpaths and dashes without length still show their caps, as in SVG. Closed ones have no
            // side to be on.
            if !contour.closed || self.left == self.right {
                self.caps([contour.start; 2], [contour.direction; 2], stroke.cap);
            }
            return;
        };

        for segment in &segments {
            self.curve(segment, 0.0, 1.0, 0);
        }
        self.flush_edge();

        for pair in segments.windows(2) {
            self.corner(&pair[0], &pair[1], stroke);
        }
        if contour.closed {
            self.corner(last, first, stroke);
        } else {
            self.caps(
                [first.p0, last.p2],
                [first.tangent(0.0), last.tangent(1.0)],
                stroke.cap,
            );
        }
    }

    /// Outlines the part of a curve between `t0` and `t1`, splitting until offsets are accurate.
    fn curve(&mut self, curve: &QuadBezier, t0: f32, t1: f32, depth: u8) {
        let QuadBezier {
            p0: start,
            p1: control,
            p2: end,
        } = curve.between(t0, t1);
        let (dir0, dir1) = (curve.tangent(t0), curve.tangent(t1));
        let middle = (t0 + t1) * 0.5;
        let turn = dir0.cross(dir1).atan2(dir0.dot(dir1)).abs();

        let (n0, n1) = (dir0.perp(), dir1.perp());
        let miter = (n0 + n1) / (1.0 + n0.dot(n1)).max(1e-3);
        let offset = |distance: f32| {
            QuadBezier::new(
                start + n0 * distance,
                control + miter * distance,
                end + n1 * distance,
            )
        };
        let (left, right) = (offset(self.left), offset(-self.right));

        // An offset wider than the radius of curvature runs backward.
        let folds = [left, right]
            .iter()
            .any(|side| (side.p1 - side.p0).dot(dir0) < 0.0 || (side.p2 - side.p1).dot(dir1) < 0.0);
        let normal = curve.tangent(middle).perp();
        let error = |side: QuadBezier, distance: f32| {
            let exact = curve.eval(middle) + normal * distance;
            (side.eval(0.5) - exact).dot(normal).abs()
        };
        let accurate = error(left, self.left).max(error(right, -self.right)) <= self.tolerance;

        if turn <= FRAC_PI_4 && accurate && !folds {
            if self.open_edge == Some((left.p0, right.p0)) {
                self.open_edge = None;
            } else {
                self.flush_edge();
                self.line(right.p0, left.p0);
            }
            self.out.push(left);
            self.out.push(QuadBezier::new(right.p2, right.p1, right.p0));
            self.open_edge = Some((left.p2, right.p2));
            return;
        }

        let sag = control.distance((start + end) * 0.5) * 0.5;
        let flat = turn <= FRAC_PI_4 * 0.5 && sag <= self.tolerance;
        if folds && flat || depth == MAX_SPLIT_DEPTH {
            self.chord(start, end, dir0, dir1);
        } else {
            self.curve(curve, t0, middle, depth + 1);
            self.curve(curve, middle, t1, depth + 1);
        }
    }

    /// Outlines a curve as a straight piece, with round joins onto its end tangents.
    fn chord(&mut self, start: Vec2, end: Vec2, dir0: Vec2, dir1: Vec2) {
        let dir = (end - start).normalize();
        if dir == Vec2::ZERO {
            self.join(start, dir0, dir1, StrokeJoin::Round, 0.0);
            return;
        }
        let normal = dir.perp();
        let (left, right) = (normal * self.left, normal * self.right);
        self.polygon(&[start + left, end + left, end - right, start - right]);
        self.join(start, dir0, dir, StrokeJoin::Round, 0.0);
        self.join(end, dir, dir1, StrokeJoin::Round, 0.0);
    }

    /// Joins two neighboring segments in the stroke's own style.
    fn corner(&mut self, from: &QuadBezier, to: &QuadBezier, stroke: &Stroke) {
        let (dir0, dir1) = (from.tangent(1.0), to.tangent(0.0));
        self.join(to.p0, dir0, dir1, stroke.join, stroke.miter_limit);
    }

    /// Fills the gap on the outer side of a turn.
    fn join(&mut self, at: Vec2, dir0: Vec2, dir1: Vec2, style: StrokeJoin, miter_limit: f32) {
        let cos = dir0.dot(dir1);
        let turn = dir0.cross(dir1).atan2(cos);
        let reach = if turn >= 0.0 { -self.right } else { self.left };
        if turn.abs() < 1e-4 || reach == 0.0 {
            return;
        }
        let (from, to) = (dir0.perp() * reach, dir1.perp() * reach);
        match style {
            StrokeJoin::Round => self.wedge(at, from, turn),
            StrokeJoin::Miter if 2.0 <= miter_limit * miter_limit * (1.0 + cos) => {
                let tip = (from + to) / (1.0 + cos);
                self.polygon(&[at, at + from, at + tip, at + to]);
            }
            StrokeJoin::Miter | StrokeJoin::Bevel => self.polygon(&[at, at + from, at + to]),
        }
    }

    /// Extends the start and the end of an open contour, given the directions of travel there.
    fn caps(&mut self, ends: [Vec2; 2], directions: [Vec2; 2], style: StrokeCap) {
        // Dashes of one-sided strokes have the middle of their ends off the outline.
        let aside = (self.left - self.right) * 0.5;
        let [start, end] = [0, 1].map(|i| ends[i] + directions[i].perp() * aside);
        self.cap(start, -directions[0], style);
        self.cap(end, directions[1], style);
    }

    /// Extends an end in the direction `dir`, around the middle of the stroke.
    fn cap(&mut self, at: Vec2, dir: Vec2, style: StrokeCap) {
        let half = (self.left + self.right) * 0.5;
        let side = dir.perp() * half;
        match style {
            StrokeCap::Butt => {}
            StrokeCap::Round => self.wedge(at, side, -PI),
            StrokeCap::Square => {
                let forward = dir * half;
                let (left, right) = (at + side, at - side);
                self.polygon(&[left, left + forward, right + forward, right]);
            }
        }
    }

    /// Pie slice starting at `center + from` and turning by `sweep` radians.
    fn wedge(&mut self, center: Vec2, from: Vec2, sweep: f32) {
        // A slice drawn backward from its other end has the winding every piece needs.
        let (from, sweep) = if sweep > 0.0 {
            (from.rotate(sweep), -sweep)
        } else {
            (from, sweep)
        };
        // A quadratic arc is off by about radius * angle^4 / 128.
        let max_step = (128.0 * self.tolerance / from.length()).powf(0.25);
        let count = (-sweep / max_step.clamp(0.05, FRAC_PI_4)).ceil().max(1.0);
        let step = sweep / count;

        self.line(center, center + from);
        let mut current = from;
        for i in 1..=count as u32 {
            let next = from.rotate(step * i as f32);
            let control = (current + next) / (1.0 + step.cos());
            self.out.push(QuadBezier::new(
                center + current,
                center + control,
                center + next,
            ));
            current = next;
        }
        self.line(center + current, center);
    }

    /// Adds a convex polygon, reversing it if needed to match the winding of the curve pieces.
    fn polygon(&mut self, points: &[Vec2]) {
        let edges = || points.iter().zip(points.iter().cycle().skip(1));
        // Relative to the first point, to keep precision far from the origin.
        let area: f32 = edges()
            .map(|(a, b)| (*a - points[0]).cross(*b - points[0]))
            .sum();
        for (a, b) in edges() {
            if area <= 0.0 {
                self.line(*a, *b);
            } else {
                self.line(*b, *a);
            }
        }
    }

    fn line(&mut self, from: Vec2, to: Vec2) {
        if from != to {
            self.out.push(QuadBezier::from_line(from, to));
        }
    }

    fn flush_edge(&mut self) {
        if let Some((left, right)) = self.open_edge.take() {
            self.line(left, right);
        }
    }
}

/// Drops curves too short to have a direction, and turns flat ones into lines. A flat curve that
/// doubles back becomes two lines that meet at its turning point.
fn push_segments(curve: QuadBezier, tolerance: f32, out: &mut Vec<QuadBezier>) {
    let QuadBezier { p0, p1, p2 } = curve;
    let (d0, d1) = (p1 - p0, p2 - p1);
    let longest = d0.length().max(d1.length());
    let min_length = tolerance * 1e-3;
    if longest <= min_length {
        return;
    }
    if d0.cross(d1).abs() > longest * tolerance * 1e-2 {
        out.push(curve);
        return;
    }
    let mut line = |from: Vec2, to: Vec2| {
        if from.distance(to) > min_length {
            out.push(QuadBezier::from_line(from, to));
        }
    };
    if d0.dot(d1) >= 0.0 {
        line(p0, p2);
    } else {
        let tip = curve.eval(d0.dot(d0 - d1) / (d0 - d1).length_sq());
        line(p0, tip);
        line(tip, p2);
    }
}

/// Checks which side of a closed contour is filled. Falls back to its winding direction when both
/// sides match, as with nested contours under `NonZero`.
fn interior_is_left(contour: &Contour, fill: &[QuadBezier], fill_rule: FillRule) -> bool {
    let length = |curve: &QuadBezier| curve.p0.distance(curve.p2);
    let Some(longest) = contour
        .curves
        .iter()
        .max_by(|a, b| length(a).total_cmp(&length(b)))
    else {
        return true;
    };
    let nudge = longest.tangent(0.5).perp() * (length(longest) * 1e-3);
    let middle = longest.eval(0.5);
    let filled = |point| fill_rule.contains(winding_number(fill, point));
    let (left, right) = (filled(middle + nudge), filled(middle - nudge));
    if left != right {
        return left;
    }
    let area: f32 = contour
        .curves
        .iter()
        .map(|curve| (curve.p0 - contour.start).cross(curve.p2 - contour.start))
        .sum();
    area > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{eval_slug_coverage, SlugAtlas};
    use plate_math::{Aabb, Color};
    use plate_scene::PathBuilder;

    const fn v(x: f32, y: f32) -> Vec2 {
        Vec2::new(x, y)
    }

    fn stroke(width: f32, join: StrokeJoin, cap: StrokeCap) -> Stroke {
        Stroke {
            join,
            cap,
            ..Stroke::new(Color::BLACK, width)
        }
    }

    /// Packs a stroke and returns its coverage at high zoom, so results are nearly binary.
    fn coverage(path: &PathData, stroke: &Stroke) -> impl Fn(f32, f32) -> f32 {
        let quads = stroke_to_quads(path, stroke, 0.02);
        let bounds = quads
            .iter()
            .fold(Aabb::EMPTY, |bounds, quad| bounds.union(quad.bounds()));
        let mut atlas = SlugAtlas::default();
        let shape = atlas.pack(&quads, bounds, FillRule::NonZero);
        move |x, y| eval_slug_coverage(&atlas, &shape, v(x, y), v(50.0, 50.0))
    }

    /// A round stroke covers exactly the points within half its width of the path.
    fn assert_matches_distance(name: &str, path: &PathData, width: f32) {
        let covered = coverage(path, &stroke(width, StrokeJoin::Round, StrokeCap::Round));
        let curves: Vec<_> = path
            .contours(0.005)
            .into_iter()
            .flat_map(|contour| contour.curves)
            .collect();
        let area = path.bounds().expand(width);
        for row in 0..=31u8 {
            for column in 0..=31u8 {
                let x = area.min.x + area.width() * f32::from(column) / 31.0 + 0.013;
                let y = area.min.y + area.height() * f32::from(row) / 31.0 + 0.017;
                let distance = curves
                    .iter()
                    .map(|curve| curve.distance(v(x, y)))
                    .fold(f32::INFINITY, f32::min);
                if (distance - width * 0.5).abs() < 0.08 {
                    continue;
                }
                let expected = if distance < width * 0.5 { 1.0 } else { 0.0 };
                let actual = covered(x, y);
                assert!(
                    (actual - expected).abs() < 0.01,
                    "{name} width {width} at ({x}, {y}): {actual}, distance {distance}"
                );
            }
        }
    }

    #[test]
    fn round_strokes_match_the_distance_to_the_path() {
        let start = v(0.0, 0.0);
        let cubic = |a, b, end| {
            PathBuilder::new()
                .move_to(start)
                .cubic_to(a, b, end)
                .build()
        };
        let quad = |a, end| PathBuilder::new().move_to(start).quad_to(a, end).build();
        let zigzag = PathBuilder::new()
            .move_to(start)
            .line_to(v(40.0, 0.0))
            .line_to(v(40.0, 0.0))
            .line_to(v(5.0, 12.0))
            .line_to(v(45.0, 25.0))
            .build();
        let closed = PathBuilder::new()
            .move_to(start)
            .quad_to(v(30.0, -20.0), v(60.0, 0.0))
            .line_to(v(30.0, 50.0))
            .close()
            .build();
        let paths = [
            ("s-curve", cubic(v(60.0, 0.0), v(0.0, 50.0), v(60.0, 50.0))),
            ("loop", cubic(v(90.0, 60.0), v(-30.0, 60.0), v(60.0, 0.0))),
            ("cusp", cubic(v(60.0, 60.0), v(0.0, 60.0), v(60.0, 0.0))),
            ("hairpin", quad(v(80.0, 2.0), v(0.0, 5.0))),
            ("fold", quad(v(80.0, 0.0), v(10.0, 0.0))),
            ("zero handle", quad(start, v(40.0, 20.0))),
            ("zigzag", zigzag),
            ("closed", closed),
        ];
        for (name, path) in &paths {
            for width in [2.0, 12.0, 40.0] {
                assert_matches_distance(name, path, width);
            }
        }
    }

    #[test]
    fn joins_shape_the_corner() {
        let corner = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .line_to(v(40.0, 0.0))
            .line_to(v(40.0, 40.0))
            .build();
        // The miter tip is at (45, -5). The bevel runs from (40, -5) to (45, 0).
        let at = |join, x, y| coverage(&corner, &stroke(10.0, join, StrokeCap::Butt))(x, y);
        assert_eq!(at(StrokeJoin::Miter, 44.5, -4.5), 1.0);
        assert_eq!(at(StrokeJoin::Round, 44.5, -4.5), 0.0);
        assert_eq!(at(StrokeJoin::Round, 43.2, -3.2), 1.0);
        assert_eq!(at(StrokeJoin::Bevel, 43.2, -3.2), 0.0);
        assert_eq!(at(StrokeJoin::Bevel, 42.2, -2.2), 1.0);

        let limited = Stroke {
            miter_limit: 1.4,
            ..stroke(10.0, StrokeJoin::Miter, StrokeCap::Butt)
        };
        assert_eq!(coverage(&corner, &limited)(43.2, -3.2), 0.0);
    }

    #[test]
    fn caps_shape_the_ends() {
        let line = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .line_to(v(40.0, 0.0))
            .build();
        let at = |cap, x, y| coverage(&line, &stroke(10.0, StrokeJoin::Miter, cap))(x, y);
        for x in [-4.5, 44.5] {
            assert_eq!(at(StrokeCap::Butt, x, 0.1), 0.0);
            assert_eq!(at(StrokeCap::Round, x, 0.1), 1.0);
            assert_eq!(at(StrokeCap::Round, x, 4.5), 0.0);
            assert_eq!(at(StrokeCap::Square, x, 4.5), 1.0);
        }
    }

    #[test]
    fn positions_follow_the_filled_side() {
        let square = |builder: &mut PathBuilder, min: f32, max: f32, reverse: bool| {
            let mut points = [v(min, min), v(max, min), v(max, max), v(min, max)];
            if reverse {
                points.reverse();
            }
            builder.move_to(points[0]);
            for point in &points[1..] {
                builder.line_to(*point);
            }
            builder.close();
        };
        for reverse in [false, true] {
            let mut builder = PathBuilder::new();
            square(&mut builder, 0.0, 60.0, reverse);
            square(&mut builder, 20.0, 40.0, false);
            let path = builder.fill_rule(FillRule::EvenOdd).build();
            // Edges are at x = 0 and, for the hole, x = 20.
            let sample = |position| {
                let stroke = Stroke {
                    position,
                    ..Stroke::new(Color::BLACK, 4.0)
                };
                let covered = coverage(&path, &stroke);
                [-2.0, 2.0, 18.0, 22.0].map(|x| covered(x, 30.0))
            };
            assert_eq!(sample(StrokePosition::Inside), [0.0, 1.0, 1.0, 0.0]);
            assert_eq!(sample(StrokePosition::Outside), [1.0, 0.0, 0.0, 1.0]);
        }
    }

    #[test]
    fn dashes_leave_gaps_along_curves() {
        let dashed = |dash_array: &[f32], dash_offset, cap| Stroke {
            dash_array: dash_array.to_vec(),
            dash_offset,
            ..stroke(4.0, StrokeJoin::Miter, cap)
        };
        // Quarter turns of a circle, so lengths along it are angles.
        let radius = 100.0 * 2.0 / std::f32::consts::PI;
        let circle = PathData::ellipse(radius, radius);
        let covered = coverage(&circle, &dashed(&[30.0, 20.0], 10.0, StrokeCap::Butt));
        let at = |length: f32| {
            let point = v(radius, 0.0).rotate(length / radius);
            covered(point.x, point.y)
        };
        for i in 0..400u16 {
            let length = f32::from(i);
            let phase = (length + 10.0) % 50.0;
            if phase.min((phase - 30.0).abs()).min(50.0 - phase) < 0.5 {
                continue;
            }
            assert_eq!(at(length), f32::from(phase < 30.0), "{length}");
        }
    }

    #[test]
    fn every_dash_has_caps_and_joins() {
        let corner = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .line_to(v(40.0, 0.0))
            .line_to(v(40.0, 40.0))
            .build();
        let dashed = |dash_array: &[f32], dash_offset, cap| Stroke {
            dash_array: dash_array.to_vec(),
            dash_offset,
            ..stroke(10.0, StrokeJoin::Miter, cap)
        };
        // Dashes cover 0 to 10 and 30 to 50, which is around the corner.
        let at = |cap, x, y| coverage(&corner, &dashed(&[20.0, 20.0], 10.0, cap))(x, y);
        for (cap, beyond, beyond_corner) in [
            (StrokeCap::Butt, 0.0, 0.0),
            (StrokeCap::Round, 1.0, 0.0),
            (StrokeCap::Square, 1.0, 1.0),
        ] {
            assert_eq!(at(cap, 5.0, 4.5), 1.0);
            assert_eq!(at(cap, 44.5, -4.5), 1.0);
            assert_eq!(at(cap, 20.0, 0.1), 0.0);
            for (x, y) in [(-4.5, 0.1), (14.5, 0.1), (25.5, 0.1), (40.1, 14.5)] {
                assert_eq!(at(cap, x, y), beyond, "{cap:?} at {x}, {y}");
            }
            assert_eq!(at(cap, 14.5, 4.5), beyond_corner, "{cap:?}");
        }
        // Dashes without a length are dots.
        let dots = coverage(&corner, &dashed(&[0.0, 20.0], 0.0, StrokeCap::Round));
        for (x, y, expected) in [(0.1, 0.1, 1.0), (24.0, 1.0, 1.0), (24.0, 4.5, 0.0)] {
            assert_eq!(dots(x, y), expected, "{x}, {y}");
        }
        assert_eq!(dots(40.1, 20.1), 1.0);
        assert!(
            stroke_to_quads(&corner, &dashed(&[0.0, 20.0], 0.0, StrokeCap::Butt), 0.1).is_empty()
        );
    }

    #[test]
    fn dashes_stay_on_their_side() {
        let square = PathData::rounded_rect(60.0, 60.0, [0.0; 4]);
        for (position, covered_y, empty_y) in [
            (StrokePosition::Inside, 3.0, -3.0),
            (StrokePosition::Outside, -3.0, 3.0),
        ] {
            let stroke = Stroke {
                position,
                dash_array: vec![20.0, 20.0],
                dash_offset: -10.0,
                ..stroke(6.0, StrokeJoin::Miter, StrokeCap::Round)
            };
            let covered = coverage(&square, &stroke);
            assert_eq!(covered(20.1, covered_y), 1.0);
            assert_eq!(covered(20.1, empty_y), 0.0);
            // Caps are as wide as the stroke, and round around its middle.
            for x in [7.5, 32.5] {
                assert_eq!(covered(x, covered_y), 1.0, "{position:?} {x}");
                assert_eq!(covered(x, covered_y * 0.1), 0.0, "{position:?} {x}");
            }
            assert_eq!(covered(6.5, covered_y), 0.0);
        }
    }

    #[test]
    fn degenerate_strokes_are_safe() {
        let dot = PathBuilder::new().move_to(v(5.0, 5.0)).close().build();
        let with_cap = |cap| stroke(4.0, StrokeJoin::Miter, cap);
        assert!(stroke_to_quads(&dot, &with_cap(StrokeCap::Butt), 0.1).is_empty());
        let round = coverage(&dot, &with_cap(StrokeCap::Round));
        assert_eq!((round(6.9, 5.1), round(6.9, 6.9)), (1.0, 0.0));
        let square = coverage(&dot, &with_cap(StrokeCap::Square));
        assert_eq!((square(3.1, 3.1), square(7.1, 5.1)), (1.0, 0.0));

        let line = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .line_to(v(9.0, 0.0))
            .build();
        for width in [0.0, -1.0, f32::NAN] {
            let stroke = Stroke::new(Color::BLACK, width);
            assert!(stroke_to_quads(&line, &stroke, 0.1).is_empty());
        }
    }

    #[test]
    fn smooth_curves_stay_compact() {
        let path = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .cubic_to(v(0.0, 55.0), v(45.0, 100.0), v(100.0, 100.0))
            .build();
        let quads = stroke_to_quads(&path, &Stroke::new(Color::BLACK, 4.0), 0.1);
        assert!(quads.len() <= 24, "{}", quads.len());
    }
}
