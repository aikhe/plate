//! WASM bindings for Plate. See [`protocol`] for the array layouts used throughout.

pub mod protocol;

use js_sys::Object;
use plate_math::{Aabb, Color, Vec2};
use plate_scene::{Camera, NodeId, Scene, Shape};
use plate_webgl2::{Canvas, Grid, GridStyle, PixelArea, RendererError, WebGl2Renderer};
use protocol::{Command, InputError, NodeInput};
use wasm_bindgen::{prelude::*, Clamped};

/// A scene, a camera, and a renderer bound to one canvas.
///
/// Nothing draws on its own. Call `render` after making changes.
#[wasm_bindgen]
pub struct PlateWasmEngine {
    scene: Scene,
    camera: Camera,
    renderer: WebGl2Renderer,
    grid: Grid,
}

// Flat arguments keep JS from building an object per call.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
impl PlateWasmEngine {
    /// Takes over a canvas. Starts at the canvas's layout size, or at its `width` and `height`
    /// attributes when it has no layout, like any `OffscreenCanvas`. Throws when WebGL2 is not available.
    ///
    /// To recover from a lost GPU context, call `preventDefault()` on the canvas's
    /// `webglcontextlost` event and `render` once, then upload every image again and `render` on
    /// `webglcontextrestored`.
    #[wasm_bindgen(constructor)]
    pub fn new(canvas: Canvas, dpr: f32) -> Result<PlateWasmEngine, JsValue> {
        let [width, height] = match (canvas.client_width(), canvas.client_height()) {
            (Some(width @ 1..), Some(height @ 1..)) => [width, height],
            _ => [canvas.width(), canvas.height()],
        }
        .map(|size| size as f32);
        let renderer = WebGl2Renderer::new(canvas).map_err(renderer_error)?;
        let mut engine = Self {
            scene: Scene::new(),
            camera: Camera::new(width, height, 1.0),
            renderer,
            grid: Grid {
                spacing: 10.0,
                style: GridStyle::Dots,
            },
        };
        engine.resize(width, height, dpr);
        Ok(engine)
    }

    /// Sets the viewport size in CSS pixels. Clears the canvas, so `render` right after.
    pub fn resize(&mut self, width: f32, height: f32, dpr: f32) {
        let positive = |value: f32, fallback| {
            if value.is_finite() && value > 0.0 {
                value
            } else {
                fallback
            }
        };
        self.camera.viewport_width = positive(width, 1.0);
        self.camera.viewport_height = positive(height, 1.0);
        self.camera.dpr = positive(dpr, 1.0);
        let Camera {
            viewport_width,
            viewport_height,
            dpr,
            ..
        } = self.camera;
        self.renderer.resize(viewport_width, viewport_height, dpr);
    }

    /// Frees the scene and every GPU resource. The engine cannot be used afterwards.
    pub fn dispose(self) {}

    /// Sets the world point at the top-left of the viewport, and the zoom. Ignores values that are
    /// not finite.
    pub fn set_camera(&mut self, x: f32, y: f32, zoom: f32) {
        if [x, y, zoom].iter().all(|value| value.is_finite()) {
            self.camera.x = x;
            self.camera.y = y;
            self.camera.zoom = zoom.clamp(Camera::MIN_ZOOM, Camera::MAX_ZOOM);
        }
    }

    /// Drags the canvas by CSS pixels.
    pub fn pan_screen(&mut self, dx: f32, dy: f32) {
        if dx.is_finite() && dy.is_finite() {
            self.camera.pan_screen(dx, dy);
        }
    }

    /// Multiplies the zoom, keeping the point under `(sx, sy)` in place.
    pub fn zoom_at_screen(&mut self, factor: f32, sx: f32, sy: f32) {
        if [factor, sx, sy].iter().all(|value| value.is_finite()) {
            self.camera.zoom_at_screen(factor, sx, sy);
        }
    }

    /// Shows every visible node with `padding` CSS pixels around them.
    pub fn fit_scene(&mut self, padding: f32) {
        self.camera.fit_aabb(self.scene.bounds(), padding);
    }

    /// Returns `[x, y, zoom]`.
    pub fn get_camera(&self) -> Box<[f32]> {
        Box::new([self.camera.x, self.camera.y, self.camera.zoom])
    }

    /// Returns `[x, y]`.
    pub fn screen_to_world(&self, sx: f32, sy: f32) -> Box<[f32]> {
        let Vec2 { x, y } = self.camera.screen_to_world(Vec2::new(sx, sy));
        Box::new([x, y])
    }

    /// Returns `[x, y]`.
    pub fn world_to_screen(&self, wx: f32, wy: f32) -> Box<[f32]> {
        let Vec2 { x, y } = self.camera.world_to_screen(Vec2::new(wx, wy));
        Box::new([x, y])
    }

    /// Sets the canvas color, as straight RGBA from 0 to 1. Transparent at first.
    pub fn set_background(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.renderer.background = Color::new(r, g, b, a);
    }

    /// Shows or hides the infinite grid. `spacing` is its finest step in world units. Steps that
    /// get too dense on screen fade into coarser ones.
    pub fn set_grid(&mut self, enabled: bool, spacing: f32) {
        self.grid.spacing = spacing;
        self.renderer.grid = enabled.then_some(self.grid);
    }

    /// Draws the grid as lines instead of dots.
    pub fn set_grid_lines(&mut self, lines: bool) {
        self.grid.style = if lines {
            GridStyle::Lines
        } else {
            GridStyle::Dots
        };
        if let Some(grid) = &mut self.renderer.grid {
            *grid = self.grid;
        }
    }

    /// Set while the user pans or zooms. Dense scenes may then be drawn from a stretched copy, which
    /// is fast but blurry. `render` once more after clearing it.
    pub fn set_interactive(&mut self, interactive: bool) {
        self.renderer.set_interactive(interactive);
    }

    /// Names the nodes the user is dragging or editing. Dense scenes then only redraw those nodes and
    /// their descendants, as long as nothing else changes. Pass none when done. Ignores IDs that do
    /// not exist.
    pub fn set_active_nodes(&mut self, ids: &[f64]) {
        let ids: Vec<NodeId> = ids.iter().filter_map(|id| node_id(*id).ok()).collect();
        self.renderer.set_active_nodes(&ids);
    }

    /// Adds or replaces an image from straight RGBA bytes, rows from top to bottom.
    pub fn upload_image_rgba(
        &mut self,
        image_id: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), JsValue> {
        self.renderer
            .upload_image_rgba(image_id, width, height, rgba)
            .map_err(renderer_error)
    }

    /// Adds or replaces an image from anything `texImage2D` takes, without copying it into WASM
    /// memory. `width` and `height` are its natural size.
    pub fn upload_image_source(
        &mut self,
        image_id: u32,
        width: u32,
        height: u32,
        source: &Object,
    ) -> Result<(), JsValue> {
        self.renderer
            .upload_image_source(image_id, width, height, source)
            .map_err(renderer_error)
    }

    /// Frees an image. Nodes showing it stay, but draw nothing until it is uploaded again.
    pub fn remove_image(&mut self, image_id: u32) {
        self.renderer.remove_image(image_id);
    }

    /// Registers or replaces a TrueType/OpenType font for `UpsertText` nodes.
    pub fn register_font(&mut self, font_id: u32, bytes: &[u8]) -> Result<(), JsValue> {
        self.scene
            .register_font(font_id, bytes.to_vec())
            .map_err(|error| JsError::new(&error.to_string()).into())
    }

    /// Removes a registered font. Text nodes using it stop drawing until registered again.
    pub fn remove_font(&mut self, font_id: u32) {
        self.scene.remove_font(font_id);
    }

    /// Adds or replaces a frame. `geometry` is `[width, height, r, g, b, a, tl, tr, br, bl]`.
    pub fn upsert_frame(
        &mut self,
        id: f64,
        parent: f64,
        z_order: i32,
        flags: u8,
        opacity: f32,
        transform: &[f32],
        geometry: &[f32],
        fill: &[f32],
        stroke: &[f32],
    ) -> Result<(), JsValue> {
        let node = NodeFields {
            id,
            parent,
            z_order,
            flags,
            opacity,
            transform,
            fill,
            stroke,
        };
        self.upsert(&node, protocol::decode_frame(geometry, flags))
    }

    /// Adds or replaces a rectangle. `geometry` is `[width, height, tl, tr, br, bl]`.
    pub fn upsert_rect(
        &mut self,
        id: f64,
        parent: f64,
        z_order: i32,
        flags: u8,
        opacity: f32,
        transform: &[f32],
        geometry: &[f32],
        fill: &[f32],
        stroke: &[f32],
    ) -> Result<(), JsValue> {
        let node = NodeFields {
            id,
            parent,
            z_order,
            flags,
            opacity,
            transform,
            fill,
            stroke,
        };
        self.upsert(&node, protocol::decode_rect(geometry))
    }

    /// Adds or replaces an ellipse. `geometry` is `[rx, ry]`.
    pub fn upsert_ellipse(
        &mut self,
        id: f64,
        parent: f64,
        z_order: i32,
        flags: u8,
        opacity: f32,
        transform: &[f32],
        geometry: &[f32],
        fill: &[f32],
        stroke: &[f32],
    ) -> Result<(), JsValue> {
        let node = NodeFields {
            id,
            parent,
            z_order,
            flags,
            opacity,
            transform,
            fill,
            stroke,
        };
        self.upsert(&node, protocol::decode_ellipse(geometry))
    }

    /// Adds or replaces an image node. `geometry` is `[width, height, u0, v0, u1, v1]`.
    pub fn upsert_image(
        &mut self,
        id: f64,
        parent: f64,
        z_order: i32,
        flags: u8,
        opacity: f32,
        transform: &[f32],
        image_id: u32,
        geometry: &[f32],
    ) -> Result<(), JsValue> {
        let node = NodeFields {
            id,
            parent,
            z_order,
            flags,
            opacity,
            transform,
            fill: &[],
            stroke: &[],
        };
        self.upsert(&node, protocol::decode_image(image_id, geometry, flags))
    }

    /// Adds or replaces a group.
    pub fn upsert_group(
        &mut self,
        id: f64,
        parent: f64,
        z_order: i32,
        flags: u8,
        opacity: f32,
        transform: &[f32],
    ) -> Result<(), JsValue> {
        let node = NodeFields {
            id,
            parent,
            z_order,
            flags,
            opacity,
            transform,
            fill: &[],
            stroke: &[],
        };
        self.upsert(&node, Ok(Shape::Group))
    }

    /// Adds or replaces a path from its commands and their coordinates.
    pub fn upsert_path(
        &mut self,
        id: f64,
        parent: f64,
        z_order: i32,
        flags: u8,
        opacity: f32,
        transform: &[f32],
        commands: &[u8],
        coordinates: &[f32],
        fill: &[f32],
        stroke: &[f32],
    ) -> Result<(), JsValue> {
        let node = NodeFields {
            id,
            parent,
            z_order,
            flags,
            opacity,
            transform,
            fill,
            stroke,
        };
        self.upsert(&node, protocol::decode_path(commands, coordinates, flags))
    }

    /// Moves a node. `transform` is `[a, b, c, d, tx, ty]`. Returns whether anything changed.
    pub fn set_node_transform(&mut self, id: f64, transform: &[f32]) -> Result<bool, JsValue> {
        let id = node_id(id).map_err(to_js)?;
        let transform = protocol::decode_transform(transform).map_err(to_js)?;
        Ok(self.scene.set_transform(id, transform))
    }

    /// Removes a node and its descendants. Returns whether it existed.
    pub fn remove_node(&mut self, id: f64) -> bool {
        node_id(id).is_ok_and(|id| self.scene.remove(id))
    }

    /// Removes every node.
    pub fn clear(&mut self) {
        self.scene.clear();
    }

    /// Runs a batch of binary commands. Throws without applying any of them if one is malformed.
    pub fn apply_commands(&mut self, ops: &[u8], floats: &[f32]) -> Result<(), JsValue> {
        let commands = protocol::decode_commands(ops, floats)
            .map_err(|error| JsError::new(&error.to_string()))?;
        for command in commands {
            match command {
                Command::Upsert(id, node) => {
                    self.scene.upsert(id, node);
                }
                Command::SetTransform(id, transform) => {
                    self.scene.set_transform(id, transform);
                }
                Command::Remove(id) => {
                    self.scene.remove(id);
                }
                Command::Clear => self.scene.clear(),
            }
        }
        Ok(())
    }

    /// ID of the topmost node under a point in CSS pixels, or 0. Strokes thinner than
    /// `tolerance_px` on either side can be hit from that far away.
    pub fn hit_test(&self, screen_x: f32, screen_y: f32, tolerance_px: Option<f32>) -> f64 {
        let point = self.camera.screen_to_world(Vec2::new(screen_x, screen_y));
        let tolerance = tolerance_px.unwrap_or(0.0) / self.camera.zoom;
        self.scene
            .hit_test_with_tolerance(point, tolerance)
            .map_or(0.0, |id| id.0 as f64)
    }

    /// IDs of all nodes under a point in CSS pixels, topmost first. Takes the same tolerance as
    /// `hit_test`.
    pub fn hit_test_all(&self, screen_x: f32, screen_y: f32, tolerance_px: f32) -> Box<[f64]> {
        let point = self.camera.screen_to_world(Vec2::new(screen_x, screen_y));
        let nodes = self
            .scene
            .hit_test_all(point, tolerance_px / self.camera.zoom);
        nodes.into_iter().map(|id| id.0 as f64).collect()
    }

    /// IDs of visible nodes touching a world-space rectangle, in draw order.
    pub fn query_rect(&self, min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> Box<[f64]> {
        let corners = [Vec2::new(min_x, min_y), Vec2::new(max_x, max_y)];
        let nodes = self.scene.query_rect(Aabb::from_points(corners));
        nodes.into_iter().map(|id| id.0 as f64).collect()
    }

    pub fn node_count(&self) -> u32 {
        self.scene.len() as u32
    }

    /// Draws a frame. Returns `[draw_calls, visible_nodes, sdf_instances, slug_instances,
    /// curve_count, gpu_uploads]`.
    pub fn render(&mut self) -> Box<[u32]> {
        let stats = self.renderer.render(&mut self.scene, &self.camera);
        Box::new(stats.to_array())
    }

    /// Draws a frame, and returns an area of it as straight RGBA bytes, rows from top to bottom.
    /// Takes whole device pixels from the top left. Pixels outside of the canvas are transparent.
    /// `r`, `g`, `b`, and `a` are what to put behind everything, as straight RGBA from 0 to 1.
    pub fn read_pixels(
        &mut self,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> Result<Clamped<Vec<u8>>, JsValue> {
        // Casts saturate, where converting in JS would wrap around.
        let area = PixelArea {
            x: x.floor() as i32,
            y: y.floor() as i32,
            width: width as u32,
            height: height as u32,
        };
        self.renderer
            .read_pixels(&mut self.scene, &self.camera, area, Color::new(r, g, b, a))
            .map(Clamped)
            .map_err(renderer_error)
    }
}

/// Arguments every single-node upsert has.
struct NodeFields<'a> {
    id: f64,
    parent: f64,
    z_order: i32,
    flags: u8,
    opacity: f32,
    transform: &'a [f32],
    fill: &'a [f32],
    stroke: &'a [f32],
}

impl PlateWasmEngine {
    fn upsert(
        &mut self,
        fields: &NodeFields<'_>,
        shape: Result<Shape, InputError>,
    ) -> Result<(), JsValue> {
        let decode = || {
            let parent = if fields.parent == 0.0 {
                None
            } else {
                Some(node_id(fields.parent)?)
            };
            let node = NodeInput {
                parent,
                z_order: fields.z_order,
                flags: fields.flags,
                opacity: fields.opacity,
                transform: fields.transform,
                fill: fields.fill,
                stroke: fields.stroke,
            };
            Ok((node_id(fields.id)?, node.decode(shape?)?))
        };
        let (id, node) = decode().map_err(to_js)?;
        self.scene.upsert(id, node);
        Ok(())
    }
}

/// Reads an ID passed as a JS number.
fn node_id(id: f64) -> Result<NodeId, InputError> {
    if id.fract() != 0.0 {
        return Err(InputError::Id);
    }
    // The cast saturates, so negative and huge numbers stay out of range.
    protocol::decode_id(id as u64)
}

fn renderer_error(error: RendererError) -> JsValue {
    JsError::new(&error.to_string()).into()
}

fn to_js(error: InputError) -> JsValue {
    JsError::new(&error.to_string()).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_from_js_must_be_safe_integers() {
        assert_eq!(node_id(42.0), Ok(NodeId(42)));
        assert_eq!(
            node_id(9_007_199_254_740_991.0).map(|id| id.0),
            Ok((1 << 53) - 1)
        );
        for id in [0.0, -1.0, 1.5, f64::NAN, f64::INFINITY, 1e300] {
            assert_eq!(node_id(id), Err(InputError::Id), "{id}");
        }
    }
}
