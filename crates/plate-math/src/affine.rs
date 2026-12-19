use std::ops::Mul;

use crate::{Aabb, Vec2};

/// 2x3 affine matrix in SVG and Canvas order:
///
/// ```text
/// x' = a * x + c * y + tx
/// y' = b * x + d * y + ty
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Affine2D {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Affine2D {
    /// Takes components in SVG `matrix(a, b, c, d, tx, ty)` order.
    pub const fn new(a: f32, b: f32, c: f32, d: f32, tx: f32, ty: f32) -> Self {
        Self { a, b, c, d, tx, ty }
    }

    pub const fn identity() -> Self {
        Self::new(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    }

    pub const fn translate(x: f32, y: f32) -> Self {
        Self::new(1.0, 0.0, 0.0, 1.0, x, y)
    }

    pub const fn scale(x: f32, y: f32) -> Self {
        Self::new(x, 0.0, 0.0, y, 0.0, 0.0)
    }

    /// Rotates by radians. Positive angles turn clockwise in Y-down space.
    pub fn rotate(radians: f32) -> Self {
        let (sin, cos) = radians.sin_cos();
        Self::new(cos, sin, -sin, cos, 0.0, 0.0)
    }

    /// Combines two transforms. `rhs` applies first, then `self`.
    pub fn mul(&self, rhs: &Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            tx: self.a * rhs.tx + self.c * rhs.ty + self.tx,
            ty: self.b * rhs.tx + self.d * rhs.ty + self.ty,
        }
    }

    /// Returns `None` when the matrix collapses space, such as a zero scale.
    pub fn inverse(&self) -> Option<Self> {
        let det = self.a * self.d - self.b * self.c;
        if !det.is_normal() {
            return None;
        }
        Some(Self {
            a: self.d / det,
            b: -self.b / det,
            c: -self.c / det,
            d: self.a / det,
            tx: (self.c * self.ty - self.d * self.tx) / det,
            ty: (self.b * self.tx - self.a * self.ty) / det,
        })
    }

    /// Lengths of the unit X and Y vectors once transformed.
    pub fn axis_scales(&self) -> Vec2 {
        Vec2::new(self.a.hypot(self.b), self.c.hypot(self.d))
    }

    /// How much lengths grow on average: the square root of how much areas do.
    pub fn mean_scale(&self) -> f32 {
        (self.a * self.d - self.b * self.c).abs().sqrt()
    }

    pub fn transform_point(&self, p: Vec2) -> Vec2 {
        Vec2::new(
            self.a * p.x + self.c * p.y + self.tx,
            self.b * p.x + self.d * p.y + self.ty,
        )
    }

    /// Bounds of the transformed box. An empty box stays empty.
    pub fn transform_aabb(&self, aabb: Aabb) -> Aabb {
        if aabb.is_empty() {
            return Aabb::EMPTY;
        }
        let Aabb { min, max } = aabb;
        Aabb::from_points(
            [min, Vec2::new(max.x, min.y), max, Vec2::new(min.x, max.y)]
                .map(|corner| self.transform_point(corner)),
        )
    }

    /// 3x3 column-major matrix, ready for `uniformMatrix3fv`.
    pub fn to_mat3_col_major(&self) -> [f32; 9] {
        [
            self.a, self.b, 0.0, self.c, self.d, 0.0, self.tx, self.ty, 1.0,
        ]
    }
}

impl Default for Affine2D {
    fn default() -> Self {
        Self::identity()
    }
}

impl Mul for Affine2D {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Affine2D::mul(&self, &rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::FRAC_PI_2;

    #[test]
    fn rhs_applies_first() {
        let m = Affine2D::translate(10.0, 0.0) * Affine2D::scale(2.0, 3.0);
        assert_eq!(m.transform_point(Vec2::new(1.0, 1.0)), Vec2::new(12.0, 3.0));
        assert_eq!(
            m.to_mat3_col_major(),
            [2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 10.0, 0.0, 1.0]
        );
    }

    #[test]
    fn inverse_roundtrips() {
        let m = Affine2D::translate(30.0, -12.0)
            * Affine2D::rotate(0.7)
            * Affine2D::new(2.0, 0.3, -0.5, 0.5, 4.0, 5.0);
        let p = Vec2::new(17.0, -3.0);
        let back = m.inverse().unwrap().transform_point(m.transform_point(p));
        assert!(back.distance(p) < 1e-4);
        assert!(Affine2D::scale(0.0, 1.0).inverse().is_none());
    }

    #[test]
    fn scales_ignore_rotation_and_mirroring() {
        let m = Affine2D::rotate(0.7) * Affine2D::scale(-2.0, 8.0);
        assert!(m.axis_scales().distance(Vec2::new(2.0, 8.0)) < 1e-5);
        assert!((m.mean_scale() - 4.0).abs() < 1e-5);
    }

    #[test]
    fn aabb_covers_the_rotated_box() {
        let turned =
            Affine2D::rotate(FRAC_PI_2).transform_aabb(Aabb::from_xywh(0.0, 0.0, 4.0, 2.0));
        assert!(turned.min.distance(Vec2::new(-2.0, 0.0)) < 1e-5);
        assert!(turned.max.distance(Vec2::new(0.0, 4.0)) < 1e-5);
        assert!(Affine2D::rotate(1.0).transform_aabb(Aabb::EMPTY).is_empty());
    }
}
