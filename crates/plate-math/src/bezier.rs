use crate::{Aabb, Affine2D, Vec2};

/// Set in [`root_code`] when the first root counts. Y is decreasing there.
pub const ROOT_FIRST: u32 = 0x0001;
/// Set in [`root_code`] when the second root counts. Y is increasing there.
pub const ROOT_SECOND: u32 = 0x0100;

/// Most quadratics one cubic can become.
const MAX_QUADS_PER_CUBIC: u32 = 256;

/// Slug root eligibility: picks which crossings of `y = 0` count, from control point signs alone.
///
/// Deciding by sign instead of testing `t` against `0..1` is what keeps shared endpoints free of
/// cracks and double counts.
pub fn root_code(y0: f32, y1: f32, y2: f32) -> u32 {
    let shift = u32::from(y0 < 0.0) | u32::from(y1 < 0.0) << 1 | u32::from(y2 < 0.0) << 2;
    (0x2E74 >> shift) & (ROOT_FIRST | ROOT_SECOND)
}

/// Winding number of closed contours around a point.
pub fn winding_number(curves: &[QuadBezier], point: Vec2) -> i32 {
    curves
        .iter()
        .map(|curve| {
            let curve = curve.translate(-point);
            let code = root_code(curve.p0.y, curve.p1.y, curve.p2.y);
            if code == 0 {
                return 0;
            }
            let [first, second] = curve.solve_horizontal();
            i32::from(code & ROOT_FIRST != 0 && first > 0.0)
                - i32::from(code & ROOT_SECOND != 0 && second > 0.0)
        })
        .sum()
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct QuadBezier {
    pub p0: Vec2,
    pub p1: Vec2,
    pub p2: Vec2,
}

impl QuadBezier {
    pub const fn new(p0: Vec2, p1: Vec2, p2: Vec2) -> Self {
        Self { p0, p1, p2 }
    }

    /// Straight line as a quadratic, with the control point at the midpoint.
    pub fn from_line(a: Vec2, b: Vec2) -> Self {
        Self::new(a, (a + b) * 0.5, b)
    }

    pub fn eval(&self, t: f32) -> Vec2 {
        self.p0.lerp(self.p1, t).lerp(self.p1.lerp(self.p2, t), t)
    }

    pub fn split(&self, t: f32) -> (Self, Self) {
        let left = self.p0.lerp(self.p1, t);
        let right = self.p1.lerp(self.p2, t);
        let mid = left.lerp(right, t);
        (
            Self::new(self.p0, left, mid),
            Self::new(mid, right, self.p2),
        )
    }

    /// The part between two parameters.
    #[must_use]
    pub fn between(&self, t0: f32, t1: f32) -> Self {
        let control = self
            .p0
            .lerp(self.p1, t0)
            .lerp(self.p1.lerp(self.p2, t0), t1);
        Self::new(self.eval(t0), control, self.eval(t1))
    }

    /// Unit direction of travel. Falls back to the chord where a control point sits on an endpoint.
    pub fn tangent(&self, t: f32) -> Vec2 {
        let derivative = (self.p1 - self.p0).lerp(self.p2 - self.p1, t);
        let chord = self.p2 - self.p0;
        if derivative.length_sq() > chord.length_sq() * 1e-10 {
            derivative.normalize()
        } else {
            chord.normalize()
        }
    }

    pub fn length(&self) -> f64 {
        ArcLength::new(self).until(1.0)
    }

    /// Parameter of the point `length` along the curve.
    pub fn param_at_length(&self, length: f64) -> f32 {
        const ITERATIONS: u8 = 32;

        let arc = ArcLength::new(self);
        let total = arc.until(1.0);
        if length <= 0.0 || length >= total {
            return if length <= 0.0 { 0.0 } else { 1.0 };
        }
        // Newton's method, halving the range instead whenever it would leave it.
        let (mut low, mut high) = (0.0, 1.0);
        let mut t = length / total;
        for _ in 0..ITERATIONS {
            let error = arc.until(t) - length;
            if error.abs() <= total * 1e-9 {
                break;
            }
            if error > 0.0 {
                high = t;
            } else {
                low = t;
            }
            let next = t - error / arc.speed(t);
            t = if next > low && next < high {
                next
            } else {
                (low + high) * 0.5
            };
        }
        t as f32
    }

    /// Tight bounds of the curve, not of its control points.
    pub fn bounds(&self) -> Aabb {
        let denominator = self.p0 - self.p1 * 2.0 + self.p2;
        let numerator = self.p0 - self.p1;
        [numerator.x / denominator.x, numerator.y / denominator.y]
            .into_iter()
            .filter(|t| *t > 0.0 && *t < 1.0)
            .fold(Aabb::from_points([self.p0, self.p2]), |bounds, t| {
                bounds.include_point(self.eval(t))
            })
    }

    #[must_use]
    pub fn translate(&self, offset: Vec2) -> Self {
        Self::new(self.p0 + offset, self.p1 + offset, self.p2 + offset)
    }

    /// Maps every point. Affine transforms keep quadratics exact.
    #[must_use]
    pub fn transform(&self, transform: &Affine2D) -> Self {
        let [p0, p1, p2] = [self.p0, self.p1, self.p2].map(|p| transform.transform_point(p));
        Self::new(p0, p1, p2)
    }

    /// Swaps X and Y, turning a vertical ray problem into a horizontal one.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let swap = |p: Vec2| Vec2::new(p.y, p.x);
        Self::new(swap(self.p0), swap(self.p1), swap(self.p2))
    }

    /// X coordinates where the curve crosses `y = 0`, in [`ROOT_FIRST`], [`ROOT_SECOND`] order.
    ///
    /// Only roots enabled by [`root_code`] are meaningful. Each root uses the form that avoids
    /// subtracting near-equal values, so lines stay exact at large coordinates without the
    /// absolute epsilon of the original Slug shader.
    pub fn solve_horizontal(&self) -> [f32; 2] {
        let a = self.p0 - self.p1 * 2.0 + self.p2;
        let b = self.p0 - self.p1;
        let c = self.p0.y;
        let discriminant = b.y * b.y - a.y * c;
        let d = discriminant.max(0.0).sqrt();
        let ratio = |numerator: f32, denominator: f32| {
            if denominator == 0.0 {
                0.0
            } else {
                (numerator / denominator).clamp(0.0, 1.0)
            }
        };
        let (t1, t2) = if discriminant <= 0.0 {
            // The ray misses the curve. Both roots sit at its extremum, so they cancel out.
            let extremum = ratio(b.y, a.y);
            (extremum, extremum)
        } else if b.y >= 0.0 {
            (ratio(c, b.y + d), ratio(b.y + d, a.y))
        } else {
            (ratio(b.y - d, a.y), ratio(c, b.y - d))
        };
        [t1, t2].map(|t| (a.x * t - b.x * 2.0) * t + self.p0.x)
    }

    /// Distance from a point to the closest point on the curve.
    pub fn distance(&self, point: Vec2) -> f32 {
        self.eval(self.nearest(point)).distance(point)
    }

    /// Parameter of the closest point on the curve.
    pub fn nearest(&self, point: Vec2) -> f32 {
        const SAMPLES: u8 = 16;
        const REFINEMENTS: u8 = 24;

        let distance_sq = |t: f32| (self.eval(t) - point).length_sq();
        let step = 1.0 / f32::from(SAMPLES);
        let nearest = (0..=SAMPLES)
            .map(|i| f32::from(i) * step)
            .min_by(|a, b| distance_sq(*a).total_cmp(&distance_sq(*b)))
            .unwrap_or(0.0);

        let (mut low, mut high) = ((nearest - step).max(0.0), (nearest + step).min(1.0));
        for _ in 0..REFINEMENTS {
            let third = (high - low) / 3.0;
            if distance_sq(low + third) < distance_sq(high - third) {
                high -= third;
            } else {
                low += third;
            }
        }
        [(low + high) * 0.5, low, high]
            .into_iter()
            .min_by(|a, b| distance_sq(*a).total_cmp(&distance_sq(*b)))
            .unwrap_or(nearest)
    }
}

/// Arc length of a quadratic in closed form. Its speed is `scale * sqrt(u * u + spread)`, where `u`
/// is the parameter counted from the curve's sharpest point.
struct ArcLength {
    scale: f64,
    origin: f64,
    spread: f64,
}

impl ArcLength {
    fn new(curve: &QuadBezier) -> Self {
        let delta = |from: Vec2, to: Vec2| {
            [
                f64::from(to.x) - f64::from(from.x),
                f64::from(to.y) - f64::from(from.y),
            ]
        };
        let (d0, d1) = (delta(curve.p0, curve.p1), delta(curve.p1, curve.p2));
        let bend = [d1[0] - d0[0], d1[1] - d0[1]];
        let bend_sq = bend[0] * bend[0] + bend[1] * bend[1];
        let speed_sq = d0[0] * d0[0] + d0[1] * d0[1];
        // Nearly straight and even curves have their sharpest point too far away to count from.
        if bend_sq <= speed_sq * 1e-8 {
            return Self {
                scale: f64::from(curve.p0.distance(curve.p2)),
                origin: 0.0,
                spread: f64::INFINITY,
            };
        }
        let cross = d0[0] * bend[1] - d0[1] * bend[0];
        Self {
            scale: 2.0 * bend_sq.sqrt(),
            origin: (d0[0] * bend[0] + d0[1] * bend[1]) / bend_sq,
            spread: (cross / bend_sq).powi(2),
        }
    }

    fn speed(&self, t: f64) -> f64 {
        if self.spread.is_infinite() {
            return self.scale;
        }
        let u = t + self.origin;
        self.scale * (u * u + self.spread).sqrt()
    }

    /// Length between the start and `t`.
    fn until(&self, t: f64) -> f64 {
        if self.spread.is_infinite() {
            return self.scale * t;
        }
        let antiderivative = |u: f64| {
            let bent = if self.spread > 0.0 {
                self.spread * (u / self.spread.sqrt()).asinh()
            } else {
                0.0
            };
            (u * (u * u + self.spread).sqrt() + bent) * 0.5
        };
        self.scale * (antiderivative(t + self.origin) - antiderivative(self.origin))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct CubicBezier {
    pub p0: Vec2,
    pub p1: Vec2,
    pub p2: Vec2,
    pub p3: Vec2,
}

impl CubicBezier {
    pub const fn new(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2) -> Self {
        Self { p0, p1, p2, p3 }
    }

    pub fn eval(&self, t: f32) -> Vec2 {
        let (left, _) = self.split(t);
        left.p3
    }

    pub fn split(&self, t: f32) -> (Self, Self) {
        let p01 = self.p0.lerp(self.p1, t);
        let p12 = self.p1.lerp(self.p2, t);
        let p23 = self.p2.lerp(self.p3, t);
        let p012 = p01.lerp(p12, t);
        let p123 = p12.lerp(p23, t);
        let mid = p012.lerp(p123, t);
        (
            Self::new(self.p0, p01, p012, mid),
            Self::new(mid, p123, p23, self.p3),
        )
    }

    /// Tight bounds of the curve, not of its control points.
    pub fn bounds(&self) -> Aabb {
        let a = self.p3 - self.p2 * 3.0 + self.p1 * 3.0 - self.p0;
        let b = (self.p2 - self.p1 * 2.0 + self.p0) * 2.0;
        let c = self.p1 - self.p0;
        let roots = |a: f32, b: f32, c: f32| {
            let q = -0.5 * (b + (b * b - 4.0 * a * c).max(0.0).sqrt().copysign(b));
            [q / a, c / q]
        };
        roots(a.x, b.x, c.x)
            .into_iter()
            .chain(roots(a.y, b.y, c.y))
            .filter(|t| *t > 0.0 && *t < 1.0)
            .fold(Aabb::from_points([self.p0, self.p3]), |bounds, t| {
                bounds.include_point(self.eval(t))
            })
    }

    /// Appends quadratics that stay within `tolerance` of the curve.
    ///
    /// The error of a midpoint quadratic depends only on the third derivative, which is constant
    /// along a cubic. An even split is therefore optimal, gives the piece count up front without
    /// recursion, and holds across inflections, cusps, and loops.
    pub fn to_quadratics(&self, tolerance: f32, out: &mut Vec<QuadBezier>) {
        if self.is_line(tolerance) {
            out.push(QuadBezier::from_line(self.p0, self.p3));
            return;
        }

        let third_difference = self.p3 - self.p2 * 3.0 + self.p1 * 3.0 - self.p0;
        let error = third_difference.length() * 3f32.sqrt() / 36.0;
        let count = ((error / tolerance).cbrt().ceil() as u32).clamp(1, MAX_QUADS_PER_CUBIC);

        let mut rest = *self;
        for remaining in (1..=count).rev() {
            let (piece, next) = if remaining == 1 {
                (rest, rest)
            } else {
                rest.split(1.0 / remaining as f32)
            };
            let control = ((piece.p1 + piece.p2) * 3.0 - piece.p0 - piece.p3) * 0.25;
            out.push(QuadBezier::new(piece.p0, control, piece.p3));
            rest = next;
        }
    }

    /// Checks if the curve runs along its chord without overshooting either end.
    fn is_line(&self, tolerance: f32) -> bool {
        let chord = self.p3 - self.p0;
        let length = chord.length();
        length > 0.0
            && [self.p1 - self.p0, self.p2 - self.p0]
                .into_iter()
                .all(|handle| {
                    let along = handle.dot(chord) / length;
                    let away = handle.cross(chord).abs() / length;
                    away <= tolerance && along >= 0.0 && along <= length
                })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn v(x: f32, y: f32) -> Vec2 {
        Vec2::new(x, y)
    }

    fn segment_distance(a: Vec2, b: Vec2, point: Vec2) -> f32 {
        let t = (point - a).dot(b - a) / (b - a).length_sq().max(1e-12);
        a.lerp(b, t.clamp(0.0, 1.0)).distance(point)
    }

    /// Largest distance between a cubic and its quadratics, measured both ways.
    fn deviation(cubic: &CubicBezier, quads: &[QuadBezier]) -> f32 {
        let samples = |i: u16| f32::from(i) / 200.0;
        let cubic_to_quads = (0..=200).map(samples).map(|t| {
            let point = cubic.eval(t);
            quads
                .iter()
                .map(|quad| quad.distance(point))
                .fold(f32::INFINITY, f32::min)
        });
        let dense: Vec<Vec2> = (0..=1000u16)
            .map(|i| cubic.eval(f32::from(i) / 1000.0))
            .collect();
        let quads_to_cubic = quads.iter().flat_map(|quad| {
            [0.25, 0.5, 0.75].map(|t| {
                let point = quad.eval(t);
                dense
                    .windows(2)
                    .map(|pair| segment_distance(pair[0], pair[1], point))
                    .fold(f32::INFINITY, f32::min)
            })
        });
        cubic_to_quads.chain(quads_to_cubic).fold(0.0, f32::max)
    }

    #[test]
    fn splits_meet_on_the_curve() {
        let quad = QuadBezier::new(v(0.0, 0.0), v(5.0, 10.0), v(10.0, 0.0));
        let (left, right) = quad.split(0.3);
        assert_eq!(left.p2, right.p0);
        assert!(left.eval(0.5).distance(quad.eval(0.15)) < 1e-5);

        let cubic = CubicBezier::new(v(0.0, 0.0), v(0.0, 10.0), v(10.0, 10.0), v(10.0, 0.0));
        let (left, right) = cubic.split(0.3);
        assert_eq!(left.p3, right.p0);
        assert!(right.eval(0.5).distance(cubic.eval(0.65)) < 1e-5);
    }

    #[test]
    fn lengths_match_sampling() {
        let curves = [
            QuadBezier::new(v(0.0, 0.0), v(50.0, 100.0), v(100.0, 0.0)),
            QuadBezier::from_line(v(1000.0, 5.0), v(1030.0, 45.0)),
            // Uneven speed, a sharp turn, a fold, and a handle on an endpoint.
            QuadBezier::new(v(0.0, 0.0), v(10.0, 0.0), v(100.0, 0.0)),
            QuadBezier::new(v(0.0, 0.0), v(80.0, 1.0), v(0.0, 2.0)),
            QuadBezier::new(v(0.0, 0.0), v(80.0, 0.0), v(10.0, 0.0)),
            QuadBezier::new(v(0.0, 0.0), v(0.0, 0.0), v(40.0, 20.0)),
        ];
        for curve in curves {
            let sampled = |until: f32| -> f64 {
                let at = |i: u16| curve.eval(until * f32::from(i) / 2000.0);
                (0..2000)
                    .map(|i| f64::from(at(i).distance(at(i + 1))))
                    .sum()
            };
            let total = curve.length();
            assert!((total - sampled(1.0)).abs() < 0.02, "{curve:?}: {total}");
            for share in [0.1, 0.5, 0.9] {
                let t = curve.param_at_length(total * share);
                let error = sampled(t) - total * share;
                assert!(error.abs() < 0.02, "{curve:?} at {share}: {error}");
            }
        }
        let point = QuadBezier::from_line(v(3.0, 3.0), v(3.0, 3.0));
        assert_eq!((point.length(), point.param_at_length(1.0)), (0.0, 1.0));
    }

    #[test]
    fn parts_of_a_curve_stay_on_it() {
        let curve = QuadBezier::new(v(0.0, 0.0), v(50.0, 100.0), v(100.0, 0.0));
        let part = curve.between(0.2, 0.7);
        for t in [0.0, 0.3, 1.0] {
            assert!(part.eval(t).distance(curve.eval(0.2 + 0.5 * t)) < 1e-4);
        }
        assert!(part.tangent(1.0).distance(curve.tangent(0.7)) < 1e-5);
    }

    #[test]
    fn bounds_are_tight() {
        let quad = QuadBezier::new(v(0.0, 0.0), v(5.0, 10.0), v(10.0, 0.0));
        assert_eq!(quad.bounds(), Aabb::from_xywh(0.0, 0.0, 10.0, 5.0));
        let line = QuadBezier::from_line(v(3.0, 1.0), v(3.0, 9.0));
        assert_eq!(line.bounds(), Aabb::from_xywh(3.0, 1.0, 0.0, 8.0));

        for cubic in [
            CubicBezier::new(v(0.0, 0.0), v(30.0, 40.0), v(-20.0, 40.0), v(10.0, 0.0)),
            CubicBezier::new(v(0.0, 0.0), v(0.0, 10.0), v(10.0, 10.0), v(10.0, 0.0)),
            CubicBezier::new(v(0.0, 0.0), v(10.0, -10.0), v(20.0, 10.0), v(30.0, 0.0)),
        ] {
            let sampled =
                Aabb::from_points((0..=1000u16).map(|i| cubic.eval(f32::from(i) / 1000.0)));
            let bounds = cubic.bounds();
            assert!(bounds.min.distance(sampled.min) < 1e-3, "{cubic:?}");
            assert!(bounds.max.distance(sampled.max) < 1e-3, "{cubic:?}");
        }
    }

    #[test]
    fn quadratics_stay_within_tolerance() {
        let curves = [
            (
                "arch",
                [v(0.0, 0.0), v(0.0, 55.0), v(45.0, 100.0), v(100.0, 100.0)],
            ),
            (
                "s-curve",
                [v(0.0, 0.0), v(100.0, 0.0), v(0.0, 100.0), v(100.0, 100.0)],
            ),
            (
                "loop",
                [v(0.0, 0.0), v(150.0, 100.0), v(-50.0, 100.0), v(100.0, 0.0)],
            ),
            (
                "cusp",
                [v(0.0, 0.0), v(100.0, 100.0), v(0.0, 100.0), v(100.0, 0.0)],
            ),
            (
                "closed",
                [v(0.0, 0.0), v(100.0, 50.0), v(-100.0, 50.0), v(0.0, 0.0)],
            ),
            (
                "overshoot",
                [v(0.0, 0.0), v(150.0, 0.0), v(-50.0, 0.0), v(100.0, 0.0)],
            ),
        ];
        for (name, [p0, p1, p2, p3]) in curves {
            let cubic = CubicBezier::new(p0, p1, p2, p3);
            for tolerance in [1.0, 0.1, 0.02] {
                let mut quads = Vec::new();
                cubic.to_quadratics(tolerance, &mut quads);
                assert_eq!((quads[0].p0, quads[quads.len() - 1].p2), (p0, p3));
                assert!(quads.windows(2).all(|pair| pair[0].p2 == pair[1].p0));
                let error = deviation(&cubic, &quads);
                assert!(error <= tolerance + 1e-3, "{name} at {tolerance}: {error}");
                assert!(quads.len() <= 24, "{name} at {tolerance}: {}", quads.len());
            }
        }
    }

    #[test]
    fn degenerate_cubics_are_bounded() {
        let p = v(5.0, 5.0);
        let nan = v(f32::NAN, 0.0);
        let mut quads = Vec::new();
        CubicBezier::new(p, p, p, p).to_quadratics(0.1, &mut quads);
        assert_eq!(quads, [QuadBezier::new(p, p, p)]);

        quads.clear();
        CubicBezier::new(p, nan, p, p).to_quadratics(0.1, &mut quads);
        CubicBezier::new(v(0.0, 0.0), v(1e9, 3e9), v(-1e9, 1e9), p).to_quadratics(0.0, &mut quads);
        assert!(quads.len() <= 2 * MAX_QUADS_PER_CUBIC as usize);

        quads.clear();
        CubicBezier::new(v(0.0, 0.0), v(1.0, 1.0), v(8.0, 8.0), v(9.0, 9.0))
            .to_quadratics(0.1, &mut quads);
        assert_eq!(quads, [QuadBezier::from_line(v(0.0, 0.0), v(9.0, 9.0))]);
    }

    #[test]
    fn rays_past_an_extremum_miss_the_curve() {
        // Every point is outside the curve, but inside the triangle of its control points.
        let curve = QuadBezier::new(v(0.0, 0.0), v(8.0, 10.0), v(10.0, 0.0));
        let closed = [curve, QuadBezier::from_line(curve.p2, curve.p0)];
        for y in [5.01, 6.0, 7.5, 9.5] {
            let [first, second] = curve.translate(v(0.0, -y)).solve_horizontal();
            assert_eq!(first, second);
            for x in 0..=10u8 {
                assert_eq!(winding_number(&closed, v(f32::from(x), y)), 0);
            }
        }
    }

    #[test]
    fn winding_is_consistent_at_shared_vertices() {
        let diamond = [v(0.0, -5.0), v(5.0, 0.0), v(0.0, 5.0), v(-5.0, 0.0)];
        let curves: Vec<_> = (0..4)
            .map(|i| QuadBezier::from_line(diamond[i], diamond[(i + 1) % 4]))
            .collect();
        assert_eq!(winding_number(&curves, v(0.0, 0.0)).abs(), 1);
        assert_eq!(winding_number(&curves, v(-9.0, 0.0)), 0);
        assert_eq!(winding_number(&curves, v(-9.0, -5.0)), 0);
        assert_eq!(winding_number(&curves, v(-9.0, 5.0)), 0);
    }
}
