use plate_math::Color;
use plate_scene::Camera;

/// Closest grid marks may get, in CSS pixels. Finer levels fade out on the way there.
const MIN_STEP: f64 = 12.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GridStyle {
    #[default]
    Dots,
    Lines,
}

impl GridStyle {
    /// Minor steps between two major marks.
    pub const fn subdivisions(self) -> u8 {
        match self {
            Self::Dots => 2,
            Self::Lines => 5,
        }
    }
}

/// Infinite canvas grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    /// Finest step in world units.
    pub spacing: f32,
    pub style: GridStyle,
}

impl Grid {
    /// Translucent black or white, whichever shows up on the background.
    pub fn color_on(background: Color) -> Color {
        let Color { r, g, b, a } = background;
        let luminance = r * 0.299 + g * 0.587 + b * 0.114;
        // See-through canvases are assumed to sit on a white page.
        if luminance * a + (1.0 - a) > 0.5 {
            Color::BLACK.with_alpha(0.16)
        } else {
            Color::WHITE.with_alpha(0.2)
        }
    }
}

/// Grid placement for one frame, in device pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridLevel {
    pub step: f32,
    /// Strength of the minor marks. Reaches zero just as they would get too dense, right when
    /// the next level takes over.
    pub strength: f32,
    /// Position of a major mark.
    pub origin: [f32; 2],
}

impl GridLevel {
    /// Returns `None` when the spacing makes no sense.
    pub fn new(grid: &Grid, camera: &Camera) -> Option<Self> {
        let scale = f64::from(camera.zoom) * f64::from(camera.dpr);
        let finest = f64::from(grid.spacing) * scale;
        if !finest.is_finite() || finest <= 0.0 {
            return None;
        }
        let base = f64::from(grid.style.subdivisions());
        let min_step = MIN_STEP * f64::from(camera.dpr);
        let level = (min_step / finest).log(base).ceil().max(0.0);
        let step = finest * base.powf(level);
        let origin = [camera.x, camera.y]
            .map(|start| (-f64::from(start) * scale).rem_euclid(step * base) as f32);
        Some(Self {
            step: step as f32,
            strength: (step / min_step).log(base).clamp(0.0, 1.0) as f32,
            origin,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(zoom: f32, x: f32) -> GridLevel {
        let camera = Camera {
            x,
            zoom,
            ..Camera::new(800.0, 600.0, 1.0)
        };
        let grid = Grid {
            spacing: 10.0,
            style: GridStyle::Lines,
        };
        GridLevel::new(&grid, &camera).unwrap()
    }

    #[test]
    fn steps_stay_readable_at_any_zoom() {
        for zoom in [1e-4, 0.01, 0.3, 1.0, 1.19] {
            let level = level(zoom, 0.0);
            assert!((11.9..=60.1).contains(&level.step), "{level:?} at {zoom}");
        }
        let close = level(100.0, 0.0);
        assert_eq!((close.step, close.strength), (1000.0, 1.0));
    }

    #[test]
    fn levels_hand_over_without_a_jump() {
        // The finest level leaves at 12 pixels, where its major marks become the new minor ones.
        let (before, after) = (level(1.2001, 0.0), level(1.1999, 0.0));
        assert!(before.strength < 0.001 && after.strength > 0.999);
        assert!((before.step * 5.0 - after.step).abs() < 0.1);
    }

    #[test]
    fn origin_follows_the_camera() {
        assert_eq!(level(2.0, 30.0).origin, [40.0, 0.0]);
        assert_eq!(level(2.0, 1_000_000.0).origin, [0.0, 0.0]);
    }

    #[test]
    fn invalid_spacing_draws_nothing() {
        for spacing in [0.0, -5.0, f32::NAN, f32::INFINITY] {
            let grid = Grid {
                spacing,
                style: GridStyle::Dots,
            };
            assert_eq!(GridLevel::new(&grid, &Camera::new(1.0, 1.0, 1.0)), None);
        }
    }
}
