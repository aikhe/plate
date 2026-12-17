use plate_geometry::SlugShapeHandle;
use plate_math::{Aabb, Affine2D, Color};
use plate_scene::{FillRule, GradientStop, Paint, StrokeJoin, StrokePosition};

pub const FLAG_ELLIPSE: u32 = 1;
pub const FLAG_CHECKERBOARD: u32 = 32;

pub const INFO_EVEN_ODD: u32 = 0x10000;
pub const INFO_PRESENT: u32 = 0x20000;

const PAINT_SOLID: u32 = 0;
const PAINT_LINEAR: u32 = 1;
const PAINT_RADIAL: u32 = 2;

/// One vertex attribute and its component count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Attribute {
    Float(i32),
    Uint(i32),
}

impl Attribute {
    pub const fn components(self) -> i32 {
        match self {
            Self::Float(size) | Self::Uint(size) => size,
        }
    }
}

/// Instance data the GPU reads directly.
///
/// # Safety
/// Must be `repr(C)` with only `f32` and `u32` fields, in the order of `ATTRIBUTES`.
pub unsafe trait Instance: Copy {
    const ATTRIBUTES: &'static [Attribute];

    fn as_bytes(instances: &[Self]) -> &[u8] {
        // SAFETY: implementors only hold 4-byte fields, so there is no padding to read.
        unsafe {
            std::slice::from_raw_parts(instances.as_ptr().cast(), std::mem::size_of_val(instances))
        }
    }
}

/// Paint in shader form. The paint code next to it tells how to read `linear`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct PaintData {
    /// Premultiplied color, or the linear part of the matrix from local to gradient space.
    pub linear: [f32; 4],
    pub offset: [f32; 2],
    /// X position of the focal point in gradient space.
    pub focal: f32,
}

/// Frame, rectangle, or ellipse, with its fill and stroke.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct SdfInstance {
    pub matrix: [f32; 4],
    pub translate: [f32; 2],
    /// Width and height, or ellipse radii.
    pub size: [f32; 2],
    pub radii: [f32; 4],
    pub stroke_width: f32,
    pub opacity: f32,
    pub fill: PaintData,
    pub stroke: PaintData,
    pub flags: u32,
    pub fill_code: u32,
    pub stroke_code: u32,
}

// SAFETY: `repr(C)` with only 4-byte number fields.
unsafe impl Instance for SdfInstance {
    const ATTRIBUTES: &'static [Attribute] = &[
        Attribute::Float(4),
        Attribute::Float(4),
        Attribute::Float(4),
        Attribute::Float(2),
        Attribute::Float(4),
        Attribute::Float(3),
        Attribute::Float(4),
        Attribute::Float(3),
        Attribute::Uint(3),
    ];
}

/// Path with its fill and stroke outlines.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct SlugInstance {
    pub matrix: [f32; 4],
    pub translate: [f32; 2],
    pub opacity: f32,
    pub fill_bounds: [f32; 4],
    pub stroke_bounds: [f32; 4],
    pub fill: PaintData,
    pub stroke: PaintData,
    /// First band header, then band counts and fill rule. Zero when there is no outline.
    pub fill_shape: [u32; 2],
    pub stroke_shape: [u32; 2],
    pub position: u32,
    pub fill_code: u32,
    pub stroke_code: u32,
}

// SAFETY: `repr(C)` with only 4-byte number fields.
unsafe impl Instance for SlugInstance {
    const ATTRIBUTES: &'static [Attribute] = &[
        Attribute::Float(4),
        Attribute::Float(3),
        Attribute::Float(4),
        Attribute::Float(4),
        Attribute::Float(4),
        Attribute::Float(3),
        Attribute::Float(4),
        Attribute::Float(3),
        Attribute::Uint(4),
        Attribute::Uint(3),
    ];
}

/// Part of an image. The batch tells which one.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct ImageInstance {
    pub matrix: [f32; 4],
    pub translate: [f32; 2],
    pub size: [f32; 2],
    /// Corners of the part, from 0 to 1.
    pub uv: [f32; 4],
    pub opacity: f32,
    /// One to keep pixels crisp, zero to smooth them.
    pub pixelated: f32,
}

// SAFETY: `repr(C)` with only 4-byte number fields.
unsafe impl Instance for ImageInstance {
    const ATTRIBUTES: &'static [Attribute] = &[
        Attribute::Float(4),
        Attribute::Float(4),
        Attribute::Float(4),
        Attribute::Float(2),
    ];
}

pub fn matrix_of(transform: &Affine2D) -> [f32; 4] {
    [transform.a, transform.b, transform.c, transform.d]
}

pub fn position_code(position: StrokePosition) -> u32 {
    match position {
        StrokePosition::Center => 0,
        StrokePosition::Inside => 1,
        StrokePosition::Outside => 2,
    }
}

/// Stroke placement and join as SDF flags.
pub fn stroke_flags(position: StrokePosition, join: StrokeJoin) -> u32 {
    let join = match join {
        StrokeJoin::Miter => 0,
        StrokeJoin::Round => 1,
        StrokeJoin::Bevel => 2,
    };
    position_code(position) << 1 | join << 3
}

/// Bounds and shape words of a [`SlugInstance`].
pub fn encode_shape(shape: &SlugShapeHandle) -> ([f32; 4], [u32; 2]) {
    let Aabb { min, max } = shape.bounds;
    let rule = match shape.fill_rule {
        FillRule::NonZero => 0,
        FillRule::EvenOdd => INFO_EVEN_ODD,
    };
    let info = shape.h_bands | shape.v_bands << 8 | rule | INFO_PRESENT;
    ([min.x, min.y, max.x, max.y], [shape.band_offset, info])
}

/// Converts a paint for a shape with the given bounds. `pack` stores a gradient ramp and returns
/// its row. Also returns the paint code: the kind, and the row for gradients.
pub fn encode_paint(
    paint: Option<&Paint>,
    bounds: Aabb,
    pack: impl FnOnce(&[GradientStop]) -> u32,
) -> (PaintData, u32) {
    let solid = |color: Color| {
        let data = PaintData {
            linear: color.premultiplied().to_array(),
            ..PaintData::default()
        };
        (data, PAINT_SOLID)
    };
    let (stops, normalize, transform, focal, kind) = match paint {
        None => return solid(Color::TRANSPARENT),
        Some(Paint::Solid(color)) => return solid(*color),
        Some(Paint::LinearGradient(gradient)) => {
            let axis = gradient.end - gradient.start;
            let axis = axis / axis.length_sq();
            let start = -gradient.start.dot(axis);
            let along = Affine2D::new(axis.x, 0.0, axis.y, 0.0, start, 0.0);
            let (stops, transform) = (&gradient.stops, &gradient.transform);
            (stops, along, transform, 0.0, PAINT_LINEAR)
        }
        Some(Paint::RadialGradient(gradient)) => {
            let scale = 1.0 / gradient.radius.max(0.0);
            let focal = (gradient.focal - gradient.center) * scale;
            let circle = Affine2D::rotate(-focal.y.atan2(focal.x))
                * Affine2D::scale(scale, scale)
                * Affine2D::translate(-gradient.center.x, -gradient.center.y);
            // SVG moves a focal point outside the circle onto its edge.
            let focal = focal.length().min(0.999);
            let (stops, transform) = (&gradient.stops, &gradient.transform);
            (stops, circle, transform, focal, PAINT_RADIAL)
        }
    };

    let unit_to_local = Affine2D::translate(bounds.min.x, bounds.min.y)
        * Affine2D::scale(bounds.width(), bounds.height());
    let space = (unit_to_local * *transform)
        .inverse()
        .map(|to_unit| normalize * to_unit)
        .filter(|space| space.to_mat3_col_major().iter().all(|v| v.is_finite()));
    match space {
        Some(space) => {
            let data = PaintData {
                linear: matrix_of(&space),
                offset: [space.tx, space.ty],
                focal,
            };
            (data, kind | pack(stops) << 2)
        }
        // SVG paints gradients without a size in the color of their last stop.
        None => solid(stops.last().map_or(Color::TRANSPARENT, |stop| stop.color)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plate_math::Vec2;
    use plate_scene::{LinearGradient, RadialGradient};

    const BOUNDS: Aabb = Aabb {
        min: Vec2::new(10.0, 20.0),
        max: Vec2::new(110.0, 70.0),
    };

    fn stops() -> Vec<GradientStop> {
        let stop = |position, color| GradientStop { position, color };
        vec![
            stop(0.0, Color::BLACK),
            stop(1.0, Color::WHITE.with_alpha(0.5)),
        ]
    }

    fn linear(start: Vec2, end: Vec2, transform: Affine2D) -> Paint {
        Paint::LinearGradient(LinearGradient {
            start,
            end,
            stops: stops(),
            transform,
        })
    }

    fn radial(center: Vec2, focal: Vec2, radius: f32) -> Paint {
        Paint::RadialGradient(RadialGradient {
            center,
            focal,
            radius,
            stops: stops(),
            transform: Affine2D::identity(),
        })
    }

    /// Maps a local point into gradient space like the vertex shader.
    fn at(data: &PaintData, x: f32, y: f32) -> Vec2 {
        let ([a, b, c, d], [tx, ty]) = (data.linear, data.offset);
        Affine2D::new(a, b, c, d, tx, ty).transform_point(Vec2::new(x, y))
    }

    #[test]
    fn attributes_fill_the_whole_instance() {
        fn check<T: Instance>() {
            let components: i32 = T::ATTRIBUTES.iter().map(|a| a.components()).sum();
            assert_eq!(components as usize * 4, std::mem::size_of::<T>());
        }
        check::<SdfInstance>();
        check::<SlugInstance>();
        check::<ImageInstance>();
    }

    #[test]
    fn linear_gradients_run_from_zero_to_one() {
        let shift = Affine2D::translate(0.5, 0.0);
        let paint = linear(Vec2::ZERO, Vec2::new(0.5, 0.0), shift);
        let (data, code) = encode_paint(Some(&paint), BOUNDS, |_| 7);
        assert_eq!(code, PAINT_LINEAR | 7 << 2);
        assert!(at(&data, 60.0, 30.0).x.abs() < 1e-5);
        assert!((at(&data, 110.0, 60.0).x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn radial_gradients_map_to_a_unit_circle() {
        let paint = radial(Vec2::new(0.5, 0.5), Vec2::new(0.5, 0.75), 0.5);
        let (data, code) = encode_paint(Some(&paint), BOUNDS, |_| 0);
        assert_eq!(code, PAINT_RADIAL);
        assert!((data.focal - 0.5).abs() < 1e-5);
        // The focal point turns onto the X axis.
        assert!(at(&data, 60.0, 57.5).distance(Vec2::new(0.5, 0.0)) < 1e-5);
        assert!((at(&data, 110.0, 45.0).length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn gradients_without_a_size_use_the_last_stop() {
        let (zero, one) = (Vec2::ZERO, Vec2::new(1.0, 0.0));
        let flat = Aabb::from_xywh(0.0, 0.0, 10.0, 0.0);
        for (paint, bounds) in [
            (linear(one, one, Affine2D::identity()), BOUNDS),
            (linear(zero, one, Affine2D::scale(0.0, 1.0)), BOUNDS),
            (linear(zero, one, Affine2D::identity()), flat),
            (radial(zero, zero, 0.0), BOUNDS),
        ] {
            let (data, code) = encode_paint(Some(&paint), bounds, |_| unreachable!());
            assert_eq!((data.linear, code), ([0.5; 4], PAINT_SOLID));
        }
    }
}
