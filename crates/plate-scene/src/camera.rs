use plate_math::{Aabb, Vec2};

/// Pan and zoom over an infinite canvas.
///
/// `x` and `y` are the world point at the top-left corner of the viewport. Screen coordinates and
/// viewport sizes are CSS pixels. `dpr` only affects [`Camera::pixel_scale`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub x: f32,
    pub y: f32,
    pub zoom: f32,
    pub viewport_width: f32,
    pub viewport_height: f32,
    pub dpr: f32,
}

impl Camera {
    pub const MIN_ZOOM: f32 = 1e-4;
    pub const MAX_ZOOM: f32 = 1e5;

    pub fn new(viewport_width: f32, viewport_height: f32, dpr: f32) -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            zoom: 1.0,
            viewport_width,
            viewport_height,
            dpr,
        }
    }

    /// Drags the canvas by screen pixels, so content follows the pointer.
    pub fn pan_screen(&mut self, dx: f32, dy: f32) {
        self.x -= dx / self.zoom;
        self.y -= dy / self.zoom;
    }

    /// Multiplies the zoom while keeping the world point under `(sx, sy)` in place.
    pub fn zoom_at_screen(&mut self, factor: f32, sx: f32, sy: f32) {
        let zoom = (self.zoom * factor).clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
        if zoom.is_nan() {
            return;
        }
        let shift = 1.0 / self.zoom - 1.0 / zoom;
        self.x += sx * shift;
        self.y += sy * shift;
        self.zoom = zoom;
    }

    /// Centers a world box with `padding` screen pixels around it. Ignores empty boxes, and keeps
    /// the current zoom for a single point.
    pub fn fit_aabb(&mut self, aabb: Aabb, padding: f32) {
        if aabb.is_empty() {
            return;
        }
        let fit = |viewport: f32, size: f32| (viewport - padding * 2.0).max(1.0) / size;
        let zoom =
            fit(self.viewport_width, aabb.width()).min(fit(self.viewport_height, aabb.height()));
        if zoom.is_finite() {
            self.zoom = zoom.clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
        }
        let center = aabb.center();
        self.x = center.x - self.viewport_width * 0.5 / self.zoom;
        self.y = center.y - self.viewport_height * 0.5 / self.zoom;
    }

    pub fn screen_to_world(&self, screen: Vec2) -> Vec2 {
        Vec2::new(self.x, self.y) + screen / self.zoom
    }

    pub fn world_to_screen(&self, world: Vec2) -> Vec2 {
        (world - Vec2::new(self.x, self.y)) * self.zoom
    }

    pub fn visible_world_aabb(&self) -> Aabb {
        Aabb::from_xywh(
            self.x,
            self.y,
            self.viewport_width / self.zoom,
            self.viewport_height / self.zoom,
        )
    }

    /// Device pixels per world unit.
    pub fn pixel_scale(&self) -> f32 {
        self.zoom * self.dpr
    }

    /// 3x3 column-major matrix from Y-down world space to Y-up WebGL clip space.
    pub fn world_to_clip_matrix(&self) -> [f32; 9] {
        let sx = 2.0 * self.zoom / self.viewport_width.max(1.0);
        let sy = -2.0 * self.zoom / self.viewport_height.max(1.0);
        let (tx, ty) = (-self.x * sx - 1.0, -self.y * sy + 1.0);
        [sx, 0.0, 0.0, 0.0, sy, 0.0, tx, ty, 1.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn camera() -> Camera {
        Camera {
            x: 120.0,
            y: -45.0,
            zoom: 2.5,
            ..Camera::new(800.0, 600.0, 2.0)
        }
    }

    #[test]
    fn screen_and_world_roundtrip() {
        let camera = camera();
        let screen = Vec2::new(313.0, 77.0);
        let back = camera.world_to_screen(camera.screen_to_world(screen));
        assert!(back.distance(screen) < 1e-3);
        assert_eq!(camera.screen_to_world(Vec2::ZERO), Vec2::new(120.0, -45.0));
    }

    #[test]
    fn zoom_keeps_the_cursor_point_fixed() {
        let mut camera = camera();
        let cursor = Vec2::new(640.0, 130.0);
        let anchor = camera.screen_to_world(cursor);
        // The last factor hits the zoom limit, where the point must still hold.
        for factor in [1.2, 0.3, 4.0, 1e-9] {
            camera.zoom_at_screen(factor, cursor.x, cursor.y);
            assert!(camera.world_to_screen(anchor).distance(cursor) < 0.05);
        }
        assert_eq!(camera.zoom, Camera::MIN_ZOOM);
    }

    #[test]
    fn pan_follows_the_pointer() {
        let mut camera = camera();
        let grabbed = camera.screen_to_world(Vec2::new(100.0, 100.0));
        camera.pan_screen(30.0, -20.0);
        let moved = camera.world_to_screen(grabbed);
        assert!(moved.distance(Vec2::new(130.0, 80.0)) < 1e-3);
    }

    #[test]
    fn fit_centers_with_padding() {
        let mut camera = camera();
        camera.fit_aabb(Aabb::from_xywh(0.0, 0.0, 100.0, 10.0), 50.0);
        assert_eq!(camera.zoom, 7.0);
        let left = camera.world_to_screen(Vec2::new(0.0, 5.0));
        assert!(left.distance(Vec2::new(50.0, 300.0)) < 1e-3);

        let before = camera;
        camera.fit_aabb(Aabb::EMPTY, 0.0);
        assert_eq!(camera, before);
        camera.fit_aabb(Aabb::from_xywh(9.0, 9.0, 0.0, 0.0), 0.0);
        assert_eq!(camera.zoom, before.zoom);
    }

    #[test]
    fn clip_matrix_maps_the_viewport_corners() {
        let camera = camera();
        let m = camera.world_to_clip_matrix();
        let project = |p: Vec2| {
            Vec2::new(
                m[0] * p.x + m[3] * p.y + m[6],
                m[1] * p.x + m[4] * p.y + m[7],
            )
        };
        let view = camera.visible_world_aabb();
        assert!(project(view.min).distance(Vec2::new(-1.0, 1.0)) < 1e-5);
        assert!(project(view.max).distance(Vec2::new(1.0, -1.0)) < 1e-5);
    }
}
