use plate_math::{Affine2D, Color, Vec2};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

impl FillRule {
    /// Checks if a winding number counts as inside.
    pub fn contains(self, winding: i32) -> bool {
        match self {
            Self::NonZero => winding != 0,
            Self::EvenOdd => winding % 2 != 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientStop {
    /// Offset along the gradient in `0..=1`.
    pub position: f32,
    pub color: Color,
}

/// Coordinates are in SVG `objectBoundingBox` space, where the shape's bounds span `0..=1`.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearGradient {
    pub start: Vec2,
    pub end: Vec2,
    pub stops: Vec<GradientStop>,
    pub transform: Affine2D,
}

/// Coordinates are in SVG `objectBoundingBox` space, where the shape's bounds span `0..=1`.
#[derive(Clone, Debug, PartialEq)]
pub struct RadialGradient {
    pub center: Vec2,
    pub focal: Vec2,
    pub radius: f32,
    pub stops: Vec<GradientStop>,
    pub transform: Affine2D,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Paint {
    Solid(Color),
    LinearGradient(LinearGradient),
    RadialGradient(RadialGradient),
}

impl From<Color> for Paint {
    fn from(color: Color) -> Self {
        Self::Solid(color)
    }
}

/// Where the stroke sits relative to the outline. Open paths always use `Center`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrokePosition {
    #[default]
    Center,
    Inside,
    Outside,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrokeJoin {
    #[default]
    Miter,
    Round,
    Bevel,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum StrokeCap {
    #[default]
    Butt,
    Round,
    Square,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stroke {
    pub paint: Paint,
    pub width: f32,
    pub position: StrokePosition,
    pub join: StrokeJoin,
    pub cap: StrokeCap,
    pub miter_limit: f32,
    /// Lengths of dashes and the gaps after them, in local units. Repeats along each subpath, twice
    /// over if odd, like SVG. Empty or invalid lists make a solid stroke.
    pub dash_array: Vec<f32>,
    /// How far into the dashes a subpath starts.
    pub dash_offset: f32,
}

impl Stroke {
    /// Centered stroke with SVG defaults: miter joins, butt caps, miter limit 4.
    pub fn new(paint: impl Into<Paint>, width: f32) -> Self {
        Self {
            paint: paint.into(),
            width,
            position: StrokePosition::default(),
            join: StrokeJoin::default(),
            cap: StrokeCap::default(),
            miter_limit: 4.0,
            dash_array: Vec::new(),
            dash_offset: 0.0,
        }
    }

    /// Checks if both strokes produce the same outline, ignoring paint.
    pub fn same_outline(&self, other: &Self) -> bool {
        self.width == other.width
            && self.position == other.position
            && self.join == other.join
            && self.cap == other.cap
            && self.miter_limit == other.miter_limit
            && self.dash_array == other.dash_array
            && self.dash_offset == other.dash_offset
    }

    /// Checks if the stroke has gaps. False for lists SVG calls invalid: those with a negative
    /// length, or without any length at all.
    pub fn is_dashed(&self) -> bool {
        let lengths = &self.dash_array;
        // In a list that runs twice, every length becomes a gap once.
        let step = 2 - lengths.len() % 2;
        lengths
            .iter()
            .all(|length| (0.0..f32::MAX).contains(length))
            && lengths
                .iter()
                .skip(step - 1)
                .step_by(step)
                .any(|gap| *gap > 0.0)
    }

    /// Signed distance from a closed outline to the middle of the stroke. Negative is inside.
    pub fn middle(&self) -> f32 {
        match self.position {
            StrokePosition::Center => 0.0,
            StrokePosition::Inside => -self.width * 0.5,
            StrokePosition::Outside => self.width * 0.5,
        }
    }

    /// Checks if the stroke covers a point at a signed distance from a closed outline.
    /// Negative distances are inside.
    pub fn covers(&self, signed_distance: f32) -> bool {
        let range = match self.position {
            StrokePosition::Center => -self.width * 0.5..=self.width * 0.5,
            StrokePosition::Inside => -self.width..=0.0,
            StrokePosition::Outside => 0.0..=self.width,
        };
        self.width > 0.0 && range.contains(&signed_distance)
    }
}
