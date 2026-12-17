use crate::Vec2;

/// Axis-aligned bounding box. Zero-size boxes (points and straight lines) are not empty.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Aabb {
    pub min: Vec2,
    pub max: Vec2,
}

impl Aabb {
    /// Contains nothing. Identity for `union` and `include_point`.
    pub const EMPTY: Self = Self {
        min: Vec2::new(f32::INFINITY, f32::INFINITY),
        max: Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
    };

    /// Contains everything. Identity for `intersection`.
    pub const INFINITE: Self = Self {
        min: Vec2::new(f32::NEG_INFINITY, f32::NEG_INFINITY),
        max: Vec2::new(f32::INFINITY, f32::INFINITY),
    };

    pub fn from_points(points: impl IntoIterator<Item = Vec2>) -> Self {
        points.into_iter().fold(Self::EMPTY, Self::include_point)
    }

    pub fn from_xywh(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            min: Vec2::new(x, y),
            max: Vec2::new(x + width, y + height),
        }
    }

    #[must_use]
    pub fn include_point(self, point: Vec2) -> Self {
        Self {
            min: self.min.min(point),
            max: self.max.max(point),
        }
    }

    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Overlapping region, or an empty box when the two do not touch.
    #[must_use]
    pub fn intersection(self, other: Self) -> Self {
        Self {
            min: self.min.max(other.min),
            max: self.max.min(other.max),
        }
    }

    /// Grows every side by `amount`. An empty box stays empty.
    #[must_use]
    pub fn expand(self, amount: f32) -> Self {
        if self.is_empty() {
            return Self::EMPTY;
        }
        let amount = Vec2::new(amount, amount);
        Self {
            min: self.min - amount,
            max: self.max + amount,
        }
    }

    /// Checks for overlap. Touching edges count.
    pub fn intersects(self, other: Self) -> bool {
        !self.intersection(other).is_empty()
    }

    pub fn contains_point(self, point: Vec2) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
    }

    /// Checks if `other` is entirely inside. Touching edges count. Never true for an empty box.
    pub fn contains(self, other: Self) -> bool {
        self.contains_point(other.min) && self.contains_point(other.max)
    }

    /// Width, or zero when empty.
    pub fn width(self) -> f32 {
        (self.max.x - self.min.x).max(0.0)
    }

    /// Height, or zero when empty.
    pub fn height(self) -> f32 {
        (self.max.y - self.min.y).max(0.0)
    }

    pub fn center(self) -> Vec2 {
        (self.min + self.max) * 0.5
    }

    /// True for inverted boxes and boxes containing NaN.
    pub fn is_empty(self) -> bool {
        let ordered = self.min.x <= self.max.x && self.min.y <= self.max.y;
        !ordered
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_is_the_union_identity() {
        let rect = Aabb::from_xywh(1.0, 2.0, 3.0, 4.0);
        assert!(Aabb::EMPTY.is_empty());
        assert!(Aabb::EMPTY.expand(10.0).is_empty());
        assert_eq!(Aabb::EMPTY.width(), 0.0);
        assert_eq!(Aabb::EMPTY.union(rect), rect);
        assert!(!Aabb::EMPTY.intersects(rect));
        assert!(!Aabb::EMPTY.intersects(Aabb::INFINITE));
    }

    #[test]
    fn overlap_and_containment() {
        let a = Aabb::from_points([Vec2::new(10.0, 0.0), Vec2::new(0.0, 10.0)]);
        assert!(a.intersects(Aabb::from_xywh(10.0, 10.0, 5.0, 5.0)));
        assert!(!a.intersects(Aabb::from_xywh(10.1, 0.0, 5.0, 5.0)));
        assert!(a.contains_point(a.center()));
        assert!(!a.contains_point(Vec2::new(-0.1, 5.0)));
        assert_eq!(a.expand(2.0), Aabb::from_xywh(-2.0, -2.0, 14.0, 14.0));
    }
}
