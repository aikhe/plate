use plate_math::Aabb;
use plate_scene::{Camera, Scene, Shape};
use web_sys::{WebGl2RenderingContext as Gl, WebGlFramebuffer, WebGlRenderbuffer, WebGlTexture};

use crate::gl::RendererError;

/// Visible nodes from which drawing the scene again costs more than keeping a copy of it.
const DENSE_NODES: usize = 1500;

/// Viewports worth of path pixels from which the same is true. Every pixel walks curves in the
/// shader, so a few paths on top of each other are slow once they fill the screen.
const MAX_OVERDRAW: f64 = 2.5;

/// Longest side of a layer holding the whole scene, in device pixels.
const MAX_WHOLE_SIZE: u32 = 3072;

/// Empty pixels around a whole scene, for antialiased edges.
const PADDING: f64 = 4.0;

/// Extra pixels a detail layer has on every side, as a share of the viewport.
const RUNWAY: f64 = 0.25;

/// How far a layer may be magnified while the camera moves. Detail layers may shrink as much,
/// which keeps aliasing in check.
const MAX_STRETCH: f32 = 2.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Holds the whole scene, so panning never leaves it.
    Overview,
    /// Holds the viewport and some space around it.
    Detail,
}

/// What a layer shows: a camera whose viewport is the layer's texture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerView {
    pub camera: Camera,
    pub width: i32,
    pub height: i32,
}

impl LayerView {
    /// `left` and `top` are whole pixels from the corner of the frame's viewport, so that the
    /// layer's pixels line up with the screen's.
    pub fn new(camera: &Camera, [left, top]: [f64; 2], [width, height]: [i32; 2]) -> Self {
        let scale = f64::from(camera.pixel_scale());
        Self {
            camera: Camera {
                x: (f64::from(camera.x) + left / scale) as f32,
                y: (f64::from(camera.y) + top / scale) as f32,
                viewport_width: width as f32 / camera.dpr,
                viewport_height: height as f32 / camera.dpr,
                ..*camera
            },
            width,
            height,
        }
    }

    /// The whole scene at the frame's scale, or `None` if that takes too many pixels.
    fn overview(frame: &Frame<'_>) -> Option<Self> {
        let Frame { camera, scene, .. } = frame;
        let bounds = scene.bounds();
        let scale = f64::from(camera.pixel_scale());
        let pixel = |world: f32, start: f32| (f64::from(world) - f64::from(start)) * scale;
        let corner = [
            pixel(bounds.min.x, camera.x).floor() - PADDING,
            pixel(bounds.min.y, camera.y).floor() - PADDING,
        ];
        let size = [
            pixel(bounds.max.x, camera.x).ceil() + PADDING - corner[0],
            pixel(bounds.max.y, camera.y).ceil() + PADDING - corner[1],
        ];
        let limit = f64::from(frame.max_texture_size.min(MAX_WHOLE_SIZE));
        size.iter()
            .all(|side| *side <= limit)
            .then(|| Self::new(camera, corner, size.map(|side| side as i32)))
    }

    /// The viewport with a runway around it.
    fn detail(frame: &Frame<'_>) -> Self {
        let limit = frame.max_texture_size as i32;
        let runway = |side: i32| ((f64::from(side) * RUNWAY) as i32).min((limit - side).max(0) / 2);
        let [x, y] = [frame.width, frame.height].map(runway);
        Self::new(
            frame.camera,
            [x, y].map(|side| -f64::from(side)),
            [frame.width + x * 2, frame.height + y * 2],
        )
    }

    pub fn area(&self) -> Aabb {
        self.camera.visible_world_aabb()
    }

    fn scale(&self) -> f32 {
        self.camera.pixel_scale()
    }

    /// Left, top, width, and height on a camera's screen, in device pixels. Snaps to whole pixels
    /// at the layer's own scale, where it is an exact copy.
    pub fn place(&self, camera: &Camera) -> [f32; 4] {
        let scale = f64::from(camera.pixel_scale());
        let stretch = scale / f64::from(self.scale());
        let offset = |layer: f32, screen: f32| {
            let pixels = (f64::from(layer) - f64::from(screen)) * scale;
            if stretch == 1.0 {
                pixels.round() as f32
            } else {
                pixels as f32
            }
        };
        let side = |pixels: i32| (f64::from(pixels) * stretch) as f32;
        [
            offset(self.camera.x, camera.x),
            offset(self.camera.y, camera.y),
            side(self.width),
            side(self.height),
        ]
    }
}

/// What the planner needs to know about a frame. Sizes are in device pixels.
pub struct Frame<'a> {
    pub scene: &'a Scene,
    pub camera: &'a Camera,
    pub width: i32,
    pub height: i32,
    /// Allows stretched layers until the camera rests.
    pub interactive: bool,
    pub max_texture_size: u32,
}

impl Frame<'_> {
    pub fn visible_nodes(&self) -> usize {
        self.scene.count_visible(self.camera.visible_world_aabb())
    }

    /// Checks if copying a layer beats drawing the scene again.
    fn is_costly(&self) -> bool {
        let pixels = f64::from(self.width) * f64::from(self.height);
        self.visible_nodes() >= DENSE_NODES || self.path_pixels() >= pixels * MAX_OVERDRAW
    }

    /// Device pixels the paths on screen cover, counting overlaps every time.
    fn path_pixels(&self) -> f64 {
        let view = self.camera.visible_world_aabb();
        let scale = f64::from(self.camera.pixel_scale());
        let areas = self.scene.resolved_in(view).filter_map(|resolved| {
            let node = self.scene.get(resolved.id)?;
            let is_drawn = matches!(node.shape, Shape::Path(_))
                && (node.fill.is_some() || node.stroke.is_some())
                && resolved.opacity > 0.0;
            let shown = resolved.bounds.intersection(view);
            is_drawn.then(|| f64::from(shown.width()) * f64::from(shown.height()))
        });
        areas.sum::<f64>() * scale * scale
    }
}

/// Where a frame's pixels come from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    /// Draw the scene itself.
    Live,
    /// Copy a layer.
    Layer(LayerKind),
    /// Fill a layer first, then copy it.
    Bake(LayerKind, LayerView),
}

/// Decides when costly scenes are drawn from a layer instead of shape by shape.
#[derive(Debug)]
pub struct LayerPlanner {
    /// What each layer holds, by [`LayerKind`].
    views: [Option<LayerView>; 2],
    /// Scene version the layers belong to. Missing when something outside the scene changed.
    version: Option<u64>,
    /// Scale of the last frame.
    scale: f32,
    /// Whether the last frame had a change that a new layer would not have survived.
    was_changing: bool,
    /// Whether the last frame was drawn without a layer.
    was_live: bool,
}

impl Default for LayerPlanner {
    fn default() -> Self {
        Self {
            views: [None; 2],
            version: None,
            scale: 0.0,
            was_changing: false,
            was_live: true,
        }
    }
}

impl LayerPlanner {
    pub fn view(&self, kind: LayerKind) -> Option<&LayerView> {
        self.views[kind as usize].as_ref()
    }

    /// Picks the source of a frame, assuming that layers get filled when asked for.
    pub fn plan(&mut self, frame: &Frame<'_>) -> Source {
        let (version, scale) = (Some(frame.scene.version()), frame.camera.pixel_scale());
        let edited = self.version != version;
        if edited {
            self.views = [None; 2];
        }
        // Dragging a node would throw every layer away right after filling it.
        let is_changing = edited || !frame.interactive && self.scale != scale;
        let keeps_changing = is_changing && self.was_changing;
        (self.version, self.scale) = (version, scale);
        self.was_changing = is_changing;

        let source = if let Some(kind) = self.reusable(frame) {
            Source::Layer(kind)
        } else if keeps_changing || !frame.is_costly() {
            Source::Live
        } else if let Some(view) = LayerView::overview(frame) {
            self.views = [Some(view), None];
            Source::Bake(LayerKind::Overview, view)
        } else {
            let view = LayerView::detail(frame);
            self.views[LayerKind::Detail as usize] = Some(view);
            Source::Bake(LayerKind::Detail, view)
        };
        self.was_live = source == Source::Live;
        source
    }

    /// Drops layers that belong to another version of the scene. For frames that are drawn without
    /// asking for a plan.
    pub fn expire(&mut self, version: u64) {
        if self.version != Some(version) {
            self.views = [None; 2];
            self.was_changing = false;
        }
    }

    /// Makes the next plan treat the scene as edited, for changes it does not know about.
    pub fn invalidate(&mut self) {
        self.version = None;
    }

    /// Drops a layer that could not be filled.
    pub fn forget(&mut self, kind: LayerKind) {
        self.views[kind as usize] = None;
        self.was_live = true;
    }

    /// A layer that already has what the frame shows.
    fn reusable(&self, frame: &Frame<'_>) -> Option<LayerKind> {
        let scale = frame.camera.pixel_scale();
        // Going from live shapes to a magnified copy would be a visible step back.
        let stretch = if self.was_live { 1.0 } else { MAX_STRETCH };
        let is_usable = |view: &&LayerView| {
            if frame.interactive {
                scale <= view.scale() * stretch
            } else {
                scale == view.scale()
            }
        };
        let overview = self.view(LayerKind::Overview).filter(is_usable);
        if overview.is_some_and(|view| scale <= view.scale()) {
            return Some(LayerKind::Overview);
        }
        let shown = frame
            .camera
            .visible_world_aabb()
            .intersection(frame.scene.bounds());
        // A moving camera may leave the detail layer, as long as the overview fills the gaps.
        let has_backdrop = frame.interactive && self.view(LayerKind::Overview).is_some();
        let is_near = |area: Aabb| area.contains(shown) || has_backdrop && area.intersects(shown);
        self.view(LayerKind::Detail)
            .filter(is_usable)
            .filter(|view| view.scale() <= scale * MAX_STRETCH)
            .filter(|view| is_near(view.area()))
            .map(|_| LayerKind::Detail)
            .or(overview.map(|_| LayerKind::Overview))
    }
}

/// Offscreen color buffer, with a stencil buffer when the scene has rotated or rounded clips.
pub struct LayerTarget {
    pub texture: WebGlTexture,
    pub framebuffer: WebGlFramebuffer,
    stencil: Option<WebGlRenderbuffer>,
    size: [i32; 2],
}

impl LayerTarget {
    /// Leaves the texture bound to the active unit, and the canvas as the framebuffer.
    pub fn new(gl: &Gl, size: [i32; 2], has_stencil: bool) -> Result<Self, RendererError> {
        let target = Self {
            texture: gl
                .create_texture()
                .ok_or(RendererError::Resource("texture"))?,
            framebuffer: gl
                .create_framebuffer()
                .ok_or(RendererError::Resource("framebuffer"))?,
            stencil: has_stencil.then(|| gl.create_renderbuffer()).flatten(),
            size,
        };
        let [width, height] = size;
        gl.bind_texture(Gl::TEXTURE_2D, Some(&target.texture));
        for (parameter, value) in [
            (Gl::TEXTURE_MIN_FILTER, Gl::LINEAR),
            (Gl::TEXTURE_MAG_FILTER, Gl::LINEAR),
            (Gl::TEXTURE_WRAP_S, Gl::CLAMP_TO_EDGE),
            (Gl::TEXTURE_WRAP_T, Gl::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameteri(Gl::TEXTURE_2D, parameter, value as i32);
        }
        gl.tex_storage_2d(Gl::TEXTURE_2D, 1, Gl::RGBA8, width, height);

        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&target.framebuffer));
        gl.framebuffer_texture_2d(
            Gl::FRAMEBUFFER,
            Gl::COLOR_ATTACHMENT0,
            Gl::TEXTURE_2D,
            Some(&target.texture),
            0,
        );
        if let Some(stencil) = &target.stencil {
            gl.bind_renderbuffer(Gl::RENDERBUFFER, Some(stencil));
            gl.renderbuffer_storage(Gl::RENDERBUFFER, Gl::STENCIL_INDEX8, width, height);
            gl.framebuffer_renderbuffer(
                Gl::FRAMEBUFFER,
                Gl::STENCIL_ATTACHMENT,
                Gl::RENDERBUFFER,
                Some(stencil),
            );
        }
        let status = gl.check_framebuffer_status(Gl::FRAMEBUFFER);
        gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
        if status != Gl::FRAMEBUFFER_COMPLETE || target.stencil.is_some() != has_stencil {
            target.delete(gl);
            return Err(RendererError::Resource("framebuffer"));
        }
        Ok(target)
    }

    pub fn fits(&self, size: [i32; 2], needs_stencil: bool) -> bool {
        self.size == size && self.holds(size, needs_stencil)
    }

    /// Like [`LayerTarget::fits`], but may be larger.
    pub fn holds(&self, [width, height]: [i32; 2], needs_stencil: bool) -> bool {
        let is_large_enough = self.size[0] >= width && self.size[1] >= height;
        is_large_enough && (self.stencil.is_some() || !needs_stencil)
    }

    pub fn size(&self) -> [i32; 2] {
        self.size
    }

    pub fn delete(&self, gl: &Gl) {
        gl.delete_framebuffer(Some(&self.framebuffer));
        gl.delete_renderbuffer(self.stencil.as_ref());
        gl.delete_texture(Some(&self.texture));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plate_math::{Affine2D, Color, Vec2};
    use plate_scene::{NodeId, PathBuilder, SceneNode};

    /// Square grid of touching 10x10 squares.
    fn grid(side: u16) -> Scene {
        let mut scene = Scene::new();
        for i in 0..side * side {
            let (x, y) = (f32::from(i % side) * 10.0, f32::from(i / side) * 10.0);
            scene.insert(SceneNode {
                transform: Affine2D::translate(x, y),
                fill: Some(Color::BLACK.into()),
                ..SceneNode::new(Shape::Rect {
                    width: 10.0,
                    height: 10.0,
                    radii: [0.0; 4],
                })
            });
        }
        scene
    }

    struct Session {
        scene: Scene,
        camera: Camera,
        planner: LayerPlanner,
        interactive: bool,
    }

    impl Session {
        fn new(side: u16, zoom: f32) -> Self {
            Self {
                scene: grid(side),
                camera: Camera {
                    zoom,
                    ..Camera::new(1000.0, 1000.0, 1.0)
                },
                planner: LayerPlanner::default(),
                interactive: false,
            }
        }

        fn plan(&mut self) -> Source {
            self.planner.plan(&Frame {
                scene: &self.scene,
                camera: &self.camera,
                width: 1000,
                height: 1000,
                interactive: self.interactive,
                max_texture_size: 8192,
            })
        }

        /// Kind of layer that has to be filled for the next frame.
        fn baked(&mut self) -> Option<LayerKind> {
            match self.plan() {
                Source::Bake(kind, _) => Some(kind),
                _ => None,
            }
        }
    }

    const OVERVIEW: Source = Source::Layer(LayerKind::Overview);
    const DETAIL: Source = Source::Layer(LayerKind::Detail);

    #[test]
    fn sparse_scenes_stay_live() {
        let mut session = Session::new(30, 1.0);
        for interactive in [false, true, false] {
            session.interactive = interactive;
            session.camera.zoom_at_screen(1.5, 0.0, 0.0);
            assert_eq!(session.plan(), Source::Live);
        }
    }

    /// A 1000x1000 square as a path.
    fn big_path() -> SceneNode {
        let mut builder = PathBuilder::new();
        builder
            .move_to(Vec2::ZERO)
            .line_to(Vec2::new(1000.0, 0.0))
            .line_to(Vec2::new(1000.0, 1000.0))
            .line_to(Vec2::new(0.0, 1000.0))
            .close();
        SceneNode {
            fill: Some(Color::BLACK.into()),
            ..SceneNode::new(Shape::Path(builder.build()))
        }
    }

    #[test]
    fn a_few_screen_filling_paths_are_costly() {
        let mut session = Session::new(0, 1.0);
        for _ in 0..2 {
            session.scene.insert(big_path());
        }
        let third = session.scene.insert(SceneNode {
            transform: Affine2D::translate(0.0, 510.0),
            ..big_path()
        });
        // 2.49 viewports, then exactly 2.5.
        assert_eq!(session.plan(), Source::Live);
        let moved = Affine2D::translate(0.0, 500.0);
        session.scene.set_transform(third, moved);
        session.planner = LayerPlanner::default();
        assert_eq!(session.baked(), Some(LayerKind::Overview));

        // Only what is on screen counts, whatever the zoom.
        session.scene.set_transform(third, Affine2D::identity());
        for zoom in [4.0, 40.0] {
            session.camera.zoom = zoom;
            (session.camera.x, session.camera.y) = (400.0, 400.0);
            session.planner = LayerPlanner::default();
            assert_eq!(session.baked(), Some(LayerKind::Detail), "{zoom}");
            session.camera.pan_screen(-240.0, 240.0);
            assert_eq!(session.plan(), DETAIL);
            session.camera.pan_screen(-20.0, 0.0);
            assert_eq!(session.baked(), Some(LayerKind::Detail));
        }

        // Invisible and cheap shapes do not count.
        let edits: [fn(&mut SceneNode); 3] = [
            |node| node.opacity = 0.0,
            |node| (node.opacity, node.fill) = (1.0, None),
            |node| node.shape = Shape::Ellipse { rx: 2e3, ry: 2e3 },
        ];
        for edit in edits {
            assert!(session.scene.update(third, edit));
            session.planner = LayerPlanner::default();
            assert_eq!(session.plan(), Source::Live);
        }
    }

    #[test]
    fn changes_outside_the_scene_refill_layers() {
        let mut session = Session::new(100, 1.0);
        session.plan();
        assert_eq!(session.plan(), OVERVIEW);
        session.planner.invalidate();
        assert_eq!(session.baked(), Some(LayerKind::Overview));
        assert_eq!(session.plan(), OVERVIEW);
    }

    #[test]
    fn scenes_that_fit_a_texture_never_miss() {
        let mut session = Session::new(100, 1.0);
        let Source::Bake(LayerKind::Overview, view) = session.plan() else {
            panic!("expected an overview");
        };
        assert_eq!((view.width, view.height), (1008, 1008));
        assert!(view.area().contains(session.scene.bounds()));
        for _ in 0..5 {
            session.camera.pan_screen(-190.0, 130.0);
            assert_eq!(session.plan(), OVERVIEW);
        }
    }

    #[test]
    fn large_scenes_rebake_past_the_runway() {
        let mut session = Session::new(200, 2.0);
        (session.camera.x, session.camera.y) = (500.0, 500.0);
        let Source::Bake(LayerKind::Detail, view) = session.plan() else {
            panic!("expected a detail layer");
        };
        assert_eq!((view.width, view.height), (1500, 1500));
        session.camera.pan_screen(-240.0, 240.0);
        assert_eq!(session.plan(), DETAIL);
        session.camera.pan_screen(-20.0, 0.0);
        // There is no overview to fill the gap, so not even a moving camera may show it.
        session.interactive = true;
        assert_eq!(session.baked(), Some(LayerKind::Detail));
    }

    #[test]
    fn moving_cameras_stretch_layers_until_they_rest() {
        let mut session = Session::new(250, 0.5);
        assert_eq!(session.baked(), Some(LayerKind::Overview));
        session.interactive = true;
        session.camera.zoom_at_screen(2.4, 500.0, 500.0);
        assert_eq!(session.plan(), OVERVIEW);
        session.camera.zoom_at_screen(1.2, 500.0, 500.0);
        assert_eq!(session.baked(), Some(LayerKind::Detail));
        // The overview fills what the detail layer is missing.
        session.camera.pan_screen(-400.0, 0.0);
        assert_eq!(session.plan(), DETAIL);
        session.interactive = false;
        assert_eq!(session.baked(), Some(LayerKind::Detail));

        session.interactive = true;
        session.camera.zoom_at_screen(0.6, 500.0, 500.0);
        assert_eq!(session.plan(), DETAIL);
        session.camera.zoom_at_screen(0.6, 500.0, 500.0);
        assert_eq!(session.plan(), OVERVIEW);
        session.interactive = false;
        assert_eq!(session.baked(), Some(LayerKind::Overview));
    }

    #[test]
    fn live_shapes_never_turn_blurry() {
        let mut session = Session::new(60, 1.2);
        session.plan();
        session.interactive = true;
        session.camera.zoom_at_screen(2.0, 0.0, 0.0);
        assert_eq!(session.plan(), OVERVIEW);
        session.camera.zoom_at_screen(2.0, 0.0, 0.0);
        assert_eq!(session.plan(), Source::Live);
        // The overview could be stretched this far again.
        session.camera.zoom_at_screen(0.6, 0.0, 0.0);
        assert_eq!(session.plan(), Source::Live);
        session.camera.zoom_at_screen(0.4, 0.0, 0.0);
        assert_eq!(session.plan(), OVERVIEW);
    }

    #[test]
    fn edits_drop_layers_and_dragging_stays_live() {
        let mut session = Session::new(100, 1.0);
        session.plan();
        assert_eq!(session.plan(), OVERVIEW);
        let mut drag = |x| {
            let moved = Affine2D::translate(x, 0.0);
            assert!(session.scene.set_transform(NodeId(1), moved));
            session.plan()
        };
        assert!(matches!(drag(1.0), Source::Bake(..)));
        assert_eq!(drag(2.0), Source::Live);
        assert_eq!(drag(3.0), Source::Live);
        assert_eq!(session.baked(), Some(LayerKind::Overview));
        assert_eq!(session.plan(), OVERVIEW);
    }

    #[test]
    fn layers_line_up_with_the_screen() {
        let mut session = Session::new(100, 0.7);
        (session.camera.x, session.camera.y) = (12.34, -5.67);
        let Source::Bake(_, view) = session.plan() else {
            panic!("expected a layer");
        };
        let before = view.place(&session.camera);
        assert_eq!(before[2..], [view.width as f32, view.height as f32]);
        session.camera.pan_screen(7.0, -3.0);
        let after = view.place(&session.camera);
        assert_eq!([after[0] - before[0], after[1] - before[1]], [7.0, -3.0]);

        session.camera.zoom *= 2.0;
        assert_eq!(view.place(&session.camera)[2], view.width as f32 * 2.0);
    }
}
