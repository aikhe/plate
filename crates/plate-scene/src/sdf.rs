//! Signed distances to primitive shapes. Negative inside, positive outside.

use plate_math::Vec2;

/// Clamps negative radii and shrinks all four together until they fit, like CSS `border-radius`.
pub fn fit_radii(width: f32, height: f32, radii: [f32; 4]) -> [f32; 4] {
    let radii = radii.map(|radius| radius.max(0.0));
    let [tl, tr, br, bl] = radii;
    let scale = [
        (width, tl + tr),
        (width, bl + br),
        (height, tl + bl),
        (height, tr + br),
    ]
    .into_iter()
    .filter(|(side, sum)| sum > side)
    .map(|(side, sum)| side / sum)
    .fold(1.0, f32::min);
    radii.map(|radius| radius * scale)
}

/// Distance to a rounded rectangle spanning `(0, 0)` to `(width, height)`.
/// Radii go top-left, top-right, bottom-right, bottom-left.
pub fn rounded_rect(point: Vec2, width: f32, height: f32, radii: [f32; 4]) -> f32 {
    let [tl, tr, br, bl] = fit_radii(width, height, radii);
    let mut best = (-point.x)
        .max(point.x - width)
        .max(-point.y)
        .max(point.y - height);

    let corners = [
        (tl, tl, tl, -1.0, -1.0),
        (width - tr, tr, tr, 1.0, -1.0),
        (width - br, height - br, br, 1.0, 1.0),
        (bl, height - bl, bl, -1.0, 1.0),
    ];
    for (cx, cy, r, sx, sy) in corners {
        let qx = (point.x - cx) * sx;
        let qy = (point.y - cy) * sy;
        if qx > 0.0 && qy > 0.0 {
            best = best.max(qx.hypot(qy) - r);
        }
    }
    best
}

/// Distance to an ellipse centered at `(0, 0)`.
pub fn ellipse(point: Vec2, rx: f32, ry: f32) -> f32 {
    const ITERATIONS: u8 = 4;

    let (rx, ry) = (rx.max(f32::EPSILON), ry.max(f32::EPSILON));
    let p = Vec2::new(point.x.abs(), point.y.abs());

    // Walks toward the closest point using the local center of curvature.
    let focus = rx * rx - ry * ry;
    let mut t = Vec2::new(1.0, 1.0).normalize();
    for _ in 0..ITERATIONS {
        let evolute = Vec2::new(focus * t.x.powi(3) / rx, -focus * t.y.powi(3) / ry);
        let radius = (Vec2::new(rx * t.x, ry * t.y) - evolute).length();
        let closest = (p - evolute).normalize() * radius + evolute;
        let next = Vec2::new(
            (closest.x / rx).clamp(0.0, 1.0),
            (closest.y / ry).clamp(0.0, 1.0),
        );
        if next == Vec2::ZERO {
            break;
        }
        t = next.normalize();
    }

    let distance = p.distance(Vec2::new(rx * t.x, ry * t.y));
    let inside = (p.x / rx).powi(2) + (p.y / ry).powi(2) <= 1.0;
    if inside {
        -distance
    } else {
        distance
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radii_shrink_to_fit() {
        assert_eq!(fit_radii(10.0, 20.0, [20.0; 4]), [5.0; 4]);
        assert_eq!(
            fit_radii(10.0, 10.0, [4.0, -1.0, 2.0, 0.0]),
            [4.0, 0.0, 2.0, 0.0]
        );
    }

    #[test]
    fn rect_distances() {
        let distance = |x, y| rounded_rect(Vec2::new(x, y), 20.0, 10.0, [0.0; 4]);
        assert_eq!(distance(10.0, 5.0), -5.0);
        assert_eq!(distance(23.0, 14.0), 5.0);
        let rounded = rounded_rect(Vec2::ZERO, 20.0, 10.0, [5.0, 0.0, 0.0, 0.0]);
        assert!((rounded - (50f32.sqrt() - 5.0)).abs() < 1e-5);
    }

    #[test]
    fn asymmetric_radius_past_half_side_has_no_notch() {
        let radii = [80.0, 0.0, 0.0, 0.0];
        // At x = 50 (half width), y = 5 is outside the r=80 top-left arc centered at (80, 80).
        let outside = rounded_rect(Vec2::new(50.0, 5.0), 100.0, 100.0, radii);
        assert!((outside - (30.0f32.hypot(75.0) - 80.0)).abs() < 1e-4);
        assert!(outside > 0.0);

        // Just inside the arc at x = 50, y = 10.
        let inside = rounded_rect(Vec2::new(50.0, 10.0), 100.0, 100.0, radii);
        assert!((inside - (30.0f32.hypot(70.0) - 80.0)).abs() < 1e-4);
        assert!(inside < 0.0);

        // Smooth across the x = 50 midline (no discontinuity / notch).
        let left = rounded_rect(Vec2::new(49.9, 5.0), 100.0, 100.0, radii);
        let right = rounded_rect(Vec2::new(50.1, 5.0), 100.0, 100.0, radii);
        assert!((left - right).abs() < 0.2);

        // Diagonal large radii [80, 0, 80, 0] still evaluate cleanly at the center.
        let diag = rounded_rect(Vec2::new(50.0, 50.0), 100.0, 100.0, [80.0, 0.0, 80.0, 0.0]);
        assert!((diag - (30.0f32.hypot(30.0) - 80.0)).abs() < 1e-4);
    }

    #[test]
    fn ellipse_distances_match_brute_force() {
        let points = [
            (0.0, 0.0),
            (10.0, 5.0),
            (60.0, 1.0),
            (-3.0, 45.0),
            (-33.0, -12.0),
        ];
        for (rx, ry) in [(30.0, 30.0), (50.0, 20.0), (8.0, 40.0)] {
            for (x, y) in points {
                let p = Vec2::new(x, y);
                let nearest = (0..7200u16)
                    .map(|i| {
                        let (sin, cos) = (f32::from(i) / 20.0).to_radians().sin_cos();
                        p.distance(Vec2::new(rx * cos, ry * sin))
                    })
                    .fold(f32::INFINITY, f32::min);
                let distance = ellipse(p, rx, ry);
                assert!(
                    (distance.abs() - nearest).abs() < 0.05,
                    "{rx}x{ry} at {p:?}: {distance} vs {nearest}"
                );
            }
        }
    }
}
