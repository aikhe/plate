use std::collections::HashSet;

use js_sys::{Object, Reflect};
use plate_geometry::{ATLAS_WIDTH, GRADIENT_ATLAS_WIDTH};
use plate_math::{Aabb, Color, Vec2};
use plate_scene::{BlendMode, Camera, NodeId, ResolvedNode, Scene};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    WebGl2RenderingContext as Gl, WebGlFramebuffer, WebGlUniformLocation, WebGlVertexArrayObject,
};

use crate::cache_fbo::{Frame, LayerKind, LayerPlanner, LayerTarget, LayerView, Source};
use crate::canvas::Canvas;
use crate::draw_list::{BatchKind, ClipMask, DrawCommand, DrawList, GroupEffect, Slack};
use crate::geometry_cache::GeometryCache;
use crate::gl::{create_layout, DataTexture, InstanceBuffer, Program, RendererError};
use crate::grid::{Grid, GridLevel, GridStyle};
use crate::images::{check_image, ImagePixels, ImageStore};
use crate::instance::{matrix_of, ImageInstance, SdfInstance, SlugInstance};
use crate::readback::{flatten, PixelArea};
use crate::sandwich::{Middle, Plan, Sandwich};
use crate::scratch::ScratchPool;
use crate::shaders;

const CURVES_UNIT: u32 = 0;
const BANDS_UNIT: u32 = 1;
const GRADIENTS_UNIT: u32 = 2;
const LAYER_UNIT: u32 = 3;
const IMAGE_UNIT: u32 = 4;
const BACKDROP_UNIT: u32 = 5;

/// Device pixels around a faded group, for antialiased edges.
const GROUP_FRINGE: f32 = 2.0;

// Indices into `Gpu::slices`.
const BELOW: usize = 0;
const MOVING: usize = 1;
const ABOVE: usize = 2;

/// What one frame took to draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderStats {
    /// Includes the grid, stencil masks, faded groups, and everything copied.
    pub draw_calls: u32,
    /// Nodes touching the viewport. Not counted again while a lot of active nodes move as one.
    pub visible_nodes: u32,
    /// Rectangles, ellipses, and frames sent to the GPU, including some just off screen.
    pub sdf_instances: u32,
    /// Paths sent to the GPU, including some just off screen.
    pub slug_instances: u32,
    /// Quadratic curves in those paths.
    pub curve_count: u32,
    /// Textures and buffers uploaded. Zero for a still scene, and for frames copied from a layer.
    pub gpu_upload_count: u32,
}

impl RenderStats {
    /// Values in field order.
    pub fn to_array(self) -> [u32; 6] {
        [
            self.draw_calls,
            self.visible_nodes,
            self.sdf_instances,
            self.slug_instances,
            self.curve_count,
            self.gpu_upload_count,
        ]
    }
}

/// Draws one [`Scene`] onto a canvas.
///
/// Dense scenes, and paths that cover the screen several times, are drawn into a texture once, and
/// copied from there while the camera moves.
///
/// Survives a lost WebGL context: frames are skipped until the browser restores it. Browsers only
/// do so if the page calls `preventDefault()` on the canvas's `webglcontextlost` event. Images have
/// to be uploaded again afterwards, since the renderer keeps no copy of their pixels.
pub struct WebGl2Renderer {
    canvas: Canvas,
    gl: Gl,
    /// Gone while the context is lost.
    gpu: Option<Gpu>,
    list: DrawList,
    sandwich: Sandwich,
    /// Last known number of nodes on screen.
    visible_nodes: usize,
    max_texture_size: u32,
    interactive: bool,
    pub background: Color,
    pub grid: Option<Grid>,
}

impl WebGl2Renderer {
    pub fn new(canvas: Canvas) -> Result<Self, RendererError> {
        let options = Object::new();
        for (key, value) in [
            ("alpha", JsValue::TRUE),
            ("antialias", JsValue::FALSE),
            ("depth", JsValue::FALSE),
            ("stencil", JsValue::TRUE),
            ("premultipliedAlpha", JsValue::TRUE),
            ("powerPreference", "high-performance".into()),
        ] {
            Reflect::set(&options, &key.into(), &value).map_err(|_| RendererError::Unsupported)?;
        }
        let gl: Gl = canvas
            .get_context("webgl2", &options)
            .ok()
            .flatten()
            .and_then(|context| context.dyn_into().ok())
            .ok_or(RendererError::Unsupported)?;
        let max_texture_size = gl
            .get_parameter(Gl::MAX_TEXTURE_SIZE)
            .ok()
            .and_then(|size| size.as_f64())
            // The least a WebGL2 device may support. Too narrow for the atlases, but devices that
            // small do not exist in practice.
            .map_or(2048, |size| size as u32);
        Ok(Self {
            gpu: Some(Gpu::new(&gl)?),
            canvas,
            gl,
            list: DrawList::default(),
            sandwich: Sandwich::default(),
            visible_nodes: 0,
            max_texture_size,
            interactive: false,
            background: Color::TRANSPARENT,
            grid: None,
        })
    }

    /// Matches the drawing buffer to a CSS size. Clears the canvas if the size changed, so render
    /// right after.
    pub fn resize(&self, width: f32, height: f32, dpr: f32) {
        let limit = self.max_texture_size as f32;
        let [width, height] = [width, height].map(|s| (s * dpr).round().clamp(1.0, limit) as u32);
        if self.canvas.width() != width {
            self.canvas.set_width(width);
        }
        if self.canvas.height() != height {
            self.canvas.set_height(height);
        }
    }

    /// Trades sharpness for speed while the user moves the camera: copies of dense scenes may be
    /// stretched instead of redrawn. Render once more after turning it off.
    pub fn set_interactive(&mut self, interactive: bool) {
        self.interactive = interactive;
    }

    /// Names the nodes the user is dragging or editing, which keeps dense scenes fast: whatever is
    /// below and above those nodes and their descendants is drawn once, and copied until something
    /// else changes. Pass none when done. Unknown nodes are ignored.
    pub fn set_active_nodes(&mut self, ids: &[NodeId]) {
        self.sandwich.set_active(ids);
    }

    /// Adds or replaces an image from straight RGBA bytes, rows from top to bottom. Does nothing while
    /// the context is lost.
    pub fn upload_image_rgba(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), RendererError> {
        self.upload_image(id, [width, height], ImagePixels::Rgba(rgba))
    }

    /// Adds or replaces an image from anything `texImage2D` takes, such as an `HTMLImageElement`,
    /// `HTMLCanvasElement`, `OffscreenCanvas`, or `ImageBitmap`. Its pixels never pass through WASM
    /// memory. Does nothing while the context is lost.
    pub fn upload_image_source(
        &mut self,
        id: u32,
        width: u32,
        height: u32,
        source: &Object,
    ) -> Result<(), RendererError> {
        self.upload_image(id, [width, height], ImagePixels::Source(source))
    }

    fn upload_image(
        &mut self,
        id: u32,
        size: [u32; 2],
        pixels: ImagePixels<'_>,
    ) -> Result<(), RendererError> {
        check_image(size, pixels, self.max_texture_size)?;
        self.revive();
        if let Some(gpu) = &mut self.gpu {
            self.gl.active_texture(Gl::TEXTURE0 + IMAGE_UNIT);
            gpu.images.upload(&self.gl, id, size, pixels)?;
            self.drop_copies();
        }
        Ok(())
    }

    /// Frees an image. Nodes showing it stay, but draw nothing until it is uploaded again.
    pub fn remove_image(&mut self, id: u32) {
        let gpu = self.gpu.as_mut();
        if gpu.is_some_and(|gpu| gpu.images.remove(&self.gl, id)) {
            self.drop_copies();
        }
    }

    /// Makes the next frame draw all layers and copies again. The scene does not know when its images
    /// change.
    fn drop_copies(&mut self) {
        if let Some(gpu) = &mut self.gpu {
            gpu.planner.invalidate();
        }
        self.sandwich.restart();
    }

    /// Lets go of a lost context, and starts over once it is restored.
    fn revive(&mut self) {
        if self.gl.is_context_lost() {
            self.gpu = None;
        } else if self.gpu.is_none() {
            self.gpu = Gpu::new(&self.gl).ok();
            self.sandwich.restart();
        }
    }

    /// Draws a frame. Consumes the scene's dirty flags, so use one renderer per scene.
    pub fn render(&mut self, scene: &mut Scene, camera: &Camera) -> RenderStats {
        self.revive();
        let gl = &self.gl;
        let Some(gpu) = &mut self.gpu else {
            return RenderStats::default();
        };

        let view = View {
            width: gl.drawing_buffer_width(),
            height: gl.drawing_buffer_height(),
            camera,
        };
        gl.enable(Gl::BLEND);
        gl.blend_func(Gl::ONE, Gl::ONE_MINUS_SRC_ALPHA);

        let list = &mut self.list;
        let max_rows = self.max_texture_size;
        let frame = view.frame(scene, self.interactive, max_rows);
        if let Some(plan) = self.sandwich.plan(&frame) {
            let is_following =
                plan.middle.is_none() && matches!(self.sandwich.middle(), Some(Middle::Moving(_)));
            if !is_following {
                self.visible_nodes = frame.visible_nodes();
            }
            gpu.planner.expire(scene.version());
            gpu.drop_stale_layers(gl);
            match gpu.fill_sandwich(gl, &view, scene, list, &self.sandwich, plan, max_rows) {
                Ok(mut stats) => {
                    view.clear(gl, self.background);
                    if let Some(grid) = &self.grid {
                        stats.draw_calls += gpu.draw_grid(gl, &view, grid, self.background);
                    }
                    stats.draw_calls += gpu.draw_sandwich(gl, &view, list, &self.sandwich);
                    gl.bind_vertex_array(None);
                    gpu.scratch.trim(gl);
                    stats.visible_nodes = self.visible_nodes as u32;
                    return stats;
                }
                Err(_) => self.sandwich.give_up(),
            }
        }
        gpu.drop_slices(gl);

        let frame = view.frame(scene, self.interactive, max_rows);
        self.visible_nodes = frame.visible_nodes();
        let source = gpu.planner.plan(&frame);
        gpu.drop_stale_layers(gl);
        let (mut draw_calls, mut gpu_upload_count) = (0, 0);
        let mut prepare = |gpu: &mut Gpu, list: &mut DrawList, camera: &Camera, slack| {
            if list.update(scene, camera, slack, max_rows) || !gpu.has_instances {
                gpu_upload_count += gpu.upload_instances(gl, list);
            }
            gpu_upload_count += gpu.sync_textures(gl, &mut list.cache, max_rows);
        };
        let mut layer = match source {
            Source::Live => None,
            Source::Layer(kind) | Source::Bake(kind, _) => Some(kind),
        };
        if let Source::Bake(kind, view) = source {
            prepare(gpu, list, &view.camera, Slack::NONE);
            let earlier = gpu.layers[kind as usize].take();
            match gpu.bake(gl, earlier, &view, list) {
                Ok((target, calls)) => {
                    gpu.layers[kind as usize] = Some(target);
                    draw_calls += calls;
                }
                Err(_) => {
                    gpu.planner.forget(kind);
                    layer = None;
                }
            }
        }
        if layer.is_none() {
            prepare(gpu, list, camera, Slack::LIVE);
        }

        view.clear(gl, self.background);
        if let Some(grid) = &self.grid {
            draw_calls += gpu.draw_grid(gl, &view, grid, self.background);
        }
        draw_calls += match layer {
            Some(kind) => gpu.draw_layer(gl, &view, kind),
            None => gpu.draw_list(gl, &view, list, None),
        };
        gl.bind_vertex_array(None);
        gpu.scratch.trim(gl);
        RenderStats {
            draw_calls,
            visible_nodes: self.visible_nodes as u32,
            sdf_instances: list.sdf.len() as u32,
            slug_instances: list.slug.len() as u32,
            curve_count: list.curve_count,
            gpu_upload_count,
        }
    }

    /// Draws a frame, then reads an area of it as straight RGBA bytes, rows from top to bottom. The
    /// browser may empty the canvas between frames, so there is no reading without drawing.
    ///
    /// Colors are those on top of `background`, on canvases that are not opaque themselves. Pixels
    /// outside of the canvas are transparent, as are all of them while the context is lost.
    pub fn read_pixels(
        &mut self,
        scene: &mut Scene,
        camera: &Camera,
        area: PixelArea,
        background: Color,
    ) -> Result<Vec<u8>, RendererError> {
        let mut pixels = area.blank()?;
        self.render(scene, camera);
        let gl = &self.gl;
        let size = [gl.drawing_buffer_width(), gl.drawing_buffer_height()];
        if let Some(part) = self.gpu.as_ref().and_then(|_| area.on_canvas(size)) {
            let mut bottom_up = part.blank()?;
            gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
            // Only fails for reasons that leave the pixels transparent, such as a lost context.
            let _ = gl.read_pixels_with_opt_u8_array(
                part.x,
                size[1] - part.y - part.height as i32,
                part.width as i32,
                part.height as i32,
                Gl::RGBA,
                Gl::UNSIGNED_BYTE,
                Some(&mut bottom_up),
            );
            area.place(&mut pixels, part, &bottom_up);
        }
        flatten(&mut pixels, background);
        Ok(pixels)
    }
}

impl Drop for WebGl2Renderer {
    fn drop(&mut self) {
        if let Some(gpu) = &self.gpu {
            gpu.delete(&self.gl);
        }
    }
}

/// Camera and framebuffer size in device pixels.
struct View<'a> {
    width: i32,
    height: i32,
    camera: &'a Camera,
}

impl View<'_> {
    /// What planners need to know to draw `scene` on this view.
    fn frame<'a>(
        &'a self,
        scene: &'a Scene,
        interactive: bool,
        max_texture_size: u32,
    ) -> Frame<'a> {
        Frame {
            scene,
            camera: self.camera,
            width: self.width,
            height: self.height,
            interactive,
            max_texture_size,
        }
    }

    /// Covers the bound framebuffer with a color, and lifts every clip.
    fn clear(&self, gl: &Gl, color: Color) {
        gl.viewport(0, 0, self.width, self.height);
        gl.disable(Gl::SCISSOR_TEST);
        gl.disable(Gl::STENCIL_TEST);
        let Color { r, g, b, a } = color.premultiplied();
        gl.clear_color(r, g, b, a);
        gl.clear(Gl::COLOR_BUFFER_BIT);
    }

    /// Puts a program in use with its view uniforms.
    fn apply(&self, gl: &Gl, program: &Program) {
        let Camera { x, y, dpr, .. } = *self.camera;
        gl.use_program(Some(&program.handle));
        gl.uniform4f(
            program.camera.as_ref(),
            x,
            y,
            self.camera.pixel_scale(),
            dpr,
        );
        let (width, height) = (self.width as f32, self.height as f32);
        gl.uniform2f(program.viewport.as_ref(), width, height);
    }
}

/// Scissor box `[x, y, width, height]` in GL's Y-up pixels, or `None` when it is off screen.
/// Edges round to whole pixels.
fn scissor_box(area: Aabb, camera: &Camera, width: i32, height: i32) -> Option<[i32; 4]> {
    let scale = f64::from(camera.pixel_scale());
    let pixel = |world: f32, start: f32, size: i32| {
        let position = (f64::from(world) - f64::from(start)) * scale;
        position.round().clamp(0.0, f64::from(size)) as i32
    };
    let left = pixel(area.min.x, camera.x, width);
    let right = pixel(area.max.x, camera.x, width);
    let top = pixel(area.min.y, camera.y, height);
    let bottom = pixel(area.max.y, camera.y, height);
    (right > left && bottom > top).then(|| [left, height - bottom, right - left, bottom - top])
}

/// Everything outside an area: above, below, left, and right of it.
fn around(area: Aabb) -> [Aabb; 4] {
    let Aabb { min, max } = area;
    let all = Aabb::INFINITE;
    let part = |left, top, right, bottom| Aabb {
        min: Vec2::new(left, top),
        max: Vec2::new(right, bottom),
    };
    [
        part(all.min.x, all.min.y, all.max.x, min.y),
        part(all.min.x, max.y, all.max.x, all.max.y),
        part(all.min.x, min.y, min.x, max.y),
        part(max.x, min.y, all.max.x, max.y),
    ]
}

/// Every WebGL object the renderer owns.
struct Gpu {
    grid: GridProgram,
    mask: MaskProgram,
    sdf: Program,
    slug: Program,
    image: Program,
    sdf_instances: InstanceBuffer<SdfInstance>,
    slug_instances: InstanceBuffer<SlugInstance>,
    image_instances: InstanceBuffer<ImageInstance>,
    /// Whether those buffers hold a list yet.
    has_instances: bool,
    /// Layout without attributes, for shaders that only use the vertex ID.
    no_attributes: WebGlVertexArrayObject,
    curves: DataTexture<f32>,
    bands: DataTexture<u32>,
    gradients: DataTexture<u8>,
    images: ImageStore,
    blit: BlitProgram,
    blur: BlurProgram,
    blend: BlendProgram,
    planner: LayerPlanner,
    /// Textures of the planner's layers, by [`LayerKind`].
    layers: [Option<LayerTarget>; 2],
    /// Copies of what is below the active nodes, of those nodes, and of what is above them. Missing
    /// where there is nothing to draw.
    slices: [Option<LayerTarget>; 3],
    scratch: ScratchPool,
}

struct GridProgram {
    program: Program,
    grid: Option<WebGlUniformLocation>,
    style: Option<WebGlUniformLocation>,
    color: Option<WebGlUniformLocation>,
}

struct MaskProgram {
    program: Program,
    matrix: Option<WebGlUniformLocation>,
    place: Option<WebGlUniformLocation>,
    radii: Option<WebGlUniformLocation>,
}

struct BlitProgram {
    program: Program,
    place: Option<WebGlUniformLocation>,
    opacity: Option<WebGlUniformLocation>,
}

struct BlurProgram {
    program: Program,
    place: Option<WebGlUniformLocation>,
    step: Option<WebGlUniformLocation>,
    offset: Option<WebGlUniformLocation>,
    uv_bounds: Option<WebGlUniformLocation>,
    sigma: Option<WebGlUniformLocation>,
    radius: Option<WebGlUniformLocation>,
    mode: Option<WebGlUniformLocation>,
    tint: Option<WebGlUniformLocation>,
}

struct BlendProgram {
    program: Program,
    place: Option<WebGlUniformLocation>,
    opacity: Option<WebGlUniformLocation>,
    blend_mode: Option<WebGlUniformLocation>,
}

/// Group being drawn into its own buffer.
struct OpenGroup {
    opacity: f32,
    /// Pixels it may touch, as a scissor box.
    area: [i32; 4],
    /// Optional Slug instance whose alpha masks this group before it is copied back.
    clip_mask: Option<usize>,
    blend_mode: BlendMode,
    effects_start: usize,
    effects_len: usize,
}

impl Gpu {
    fn new(gl: &Gl) -> Result<Self, RendererError> {
        let grid = Program::new(gl, &shaders::GRID)?;
        let mask = Program::new(gl, &shaders::MASK)?;
        let sdf = Program::new(gl, &shaders::SDF)?;
        let slug = Program::new(gl, &shaders::SLUG)?;
        let image = Program::new(gl, &shaders::IMAGE)?;
        let blit = Program::new(gl, &shaders::BLIT)?;
        let blur = Program::new(gl, &shaders::BLUR)?;
        let blend = Program::new(gl, &shaders::BLEND)?;
        image.set_samplers(gl, &[("u_image", IMAGE_UNIT)]);
        blit.set_samplers(gl, &[("u_layer", LAYER_UNIT)]);
        blur.set_samplers(gl, &[("u_layer", LAYER_UNIT)]);
        blend.set_samplers(
            gl,
            &[("u_layer", LAYER_UNIT), ("u_backdrop", BACKDROP_UNIT)],
        );
        sdf.set_samplers(gl, &[("u_gradients", GRADIENTS_UNIT)]);
        slug.set_samplers(
            gl,
            &[
                ("u_gradients", GRADIENTS_UNIT),
                ("u_curves", CURVES_UNIT),
                ("u_bands", BANDS_UNIT),
            ],
        );
        Ok(Self {
            grid: GridProgram {
                grid: grid.uniform(gl, "u_grid"),
                style: grid.uniform(gl, "u_style"),
                color: grid.uniform(gl, "u_color"),
                program: grid,
            },
            mask: MaskProgram {
                matrix: mask.uniform(gl, "u_matrix"),
                place: mask.uniform(gl, "u_place"),
                radii: mask.uniform(gl, "u_radii"),
                program: mask,
            },
            sdf,
            slug,
            image,
            sdf_instances: InstanceBuffer::new(gl)?,
            slug_instances: InstanceBuffer::new(gl)?,
            image_instances: InstanceBuffer::new(gl)?,
            has_instances: false,
            no_attributes: create_layout(gl)?,
            curves: DataTexture::new(gl, ATLAS_WIDTH)?,
            bands: DataTexture::new(gl, ATLAS_WIDTH)?,
            gradients: DataTexture::new(gl, GRADIENT_ATLAS_WIDTH)?,
            images: ImageStore::default(),
            blit: BlitProgram {
                place: blit.uniform(gl, "u_place"),
                opacity: blit.uniform(gl, "u_opacity"),
                program: blit,
            },
            blur: BlurProgram {
                place: blur.uniform(gl, "u_place"),
                step: blur.uniform(gl, "u_step"),
                offset: blur.uniform(gl, "u_offset"),
                uv_bounds: blur.uniform(gl, "u_uv_bounds"),
                sigma: blur.uniform(gl, "u_sigma"),
                radius: blur.uniform(gl, "u_radius"),
                mode: blur.uniform(gl, "u_mode"),
                tint: blur.uniform(gl, "u_tint"),
                program: blur,
            },
            blend: BlendProgram {
                place: blend.uniform(gl, "u_place"),
                opacity: blend.uniform(gl, "u_opacity"),
                blend_mode: blend.uniform(gl, "u_blend_mode"),
                program: blend,
            },
            planner: LayerPlanner::default(),
            layers: [None, None],
            slices: [None, None, None],
            scratch: ScratchPool::default(),
        })
    }

    fn delete(&self, gl: &Gl) {
        for program in [
            &self.grid.program,
            &self.mask.program,
            &self.sdf,
            &self.slug,
            &self.image,
            &self.blit.program,
            &self.blur.program,
            &self.blend.program,
        ] {
            gl.delete_program(Some(&program.handle));
        }
        self.sdf_instances.delete(gl);
        self.slug_instances.delete(gl);
        self.image_instances.delete(gl);
        gl.delete_vertex_array(Some(&self.no_attributes));
        self.curves.delete(gl);
        self.bands.delete(gl);
        self.gradients.delete(gl);
        self.images.delete(gl);
        self.scratch.delete(gl);
        for layer in self.layers.iter().chain(&self.slices).flatten() {
            layer.delete(gl);
        }
    }

    /// Frees layers the planner gave up on.
    fn drop_stale_layers(&mut self, gl: &Gl) {
        for kind in [LayerKind::Overview, LayerKind::Detail] {
            if self.planner.view(kind).is_none() {
                if let Some(layer) = self.layers[kind as usize].take() {
                    layer.delete(gl);
                }
            }
        }
    }

    /// Frees the copies around active nodes.
    fn drop_slices(&mut self, gl: &Gl) {
        for slice in &mut self.slices {
            if let Some(slice) = slice.take() {
                slice.delete(gl);
            }
        }
    }

    /// Makes the copies a plan asks for. Nodes that are drawn live end up in the list. The result
    /// only counts the work done here.
    #[allow(clippy::too_many_arguments)]
    fn fill_sandwich(
        &mut self,
        gl: &Gl,
        screen: &View<'_>,
        scene: &mut Scene,
        list: &mut DrawList,
        sandwich: &Sandwich,
        plan: Plan,
        max_rows: u32,
    ) -> Result<RenderStats, RendererError> {
        let (mut draw_calls, mut gpu_upload_count) = (0, 0);
        let scale = screen.camera.pixel_scale();
        let mut upload = |gpu: &mut Self,
                          list: &mut DrawList,
                          nodes: &[ResolvedNode],
                          clips_within: Option<&HashSet<NodeId>>| {
            list.fill(scene, nodes, scale, clips_within, max_rows);
            gpu_upload_count += gpu.upload_instances(gl, list);
            gpu_upload_count += gpu.sync_textures(gl, &mut list.cache, max_rows);
        };

        if let Some(surroundings) = &plan.surroundings {
            let view = LayerView::new(screen.camera, [0.0; 2], [screen.width, screen.height]);
            for (slice, nodes) in [BELOW, ABOVE].into_iter().zip(surroundings) {
                upload(self, list, nodes, None);
                draw_calls += self.bake_slice(gl, slice, &view, list)?;
            }
        }
        match (sandwich.middle(), &plan.middle) {
            (Some(Middle::Live(_)), Some(nodes)) => upload(self, list, nodes, None),
            (Some(Middle::Moving(copy)), Some(nodes)) => {
                upload(self, list, nodes, Some(sandwich.active()));
                draw_calls += self.bake_slice(gl, MOVING, &copy.view, list)?;
            }
            // Nothing to draw, but the edits still count as consumed.
            _ => list.cache.sync(scene),
        }
        Ok(RenderStats {
            draw_calls,
            visible_nodes: 0,
            sdf_instances: list.sdf.len() as u32,
            slug_instances: list.slug.len() as u32,
            curve_count: list.curve_count,
            gpu_upload_count,
        })
    }

    /// Draws the list into one of the slices, which goes away if the list is empty. Returns the
    /// number of draw calls.
    fn bake_slice(
        &mut self,
        gl: &Gl,
        slice: usize,
        view: &LayerView,
        list: &DrawList,
    ) -> Result<u32, RendererError> {
        let earlier = self.slices[slice].take();
        if list.commands.is_empty() {
            if let Some(earlier) = earlier {
                earlier.delete(gl);
            }
            return Ok(0);
        }
        let (target, draw_calls) = self.bake(gl, earlier, view, list)?;
        self.slices[slice] = Some(target);
        Ok(draw_calls)
    }

    /// Puts a frame together from the copies and the list. Returns the number of draw calls.
    fn draw_sandwich(
        &mut self,
        gl: &Gl,
        view: &View<'_>,
        list: &DrawList,
        sandwich: &Sandwich,
    ) -> u32 {
        let screen = [0.0, 0.0, view.width as f32, view.height as f32];
        let copy = |gpu: &Self, slice: usize, place| {
            gpu.blit(gl, view, gpu.slices[slice].as_ref(), place, 1.0)
        };
        let mut draw_calls = copy(self, BELOW, screen);
        match sandwich.middle() {
            Some(Middle::Live(_)) => draw_calls += self.draw_list(gl, view, list, None),
            Some(Middle::Moving(moving)) => {
                let is_shown = moving.clip.as_ref().is_none_or(|(scissor, masks)| {
                    draw_calls += masks.len() as u32;
                    self.apply_clip(gl, view, *scissor, masks)
                });
                if is_shown {
                    draw_calls += copy(self, MOVING, moving.place(view.camera));
                }
            }
            None => {}
        }
        gl.disable(Gl::SCISSOR_TEST);
        gl.disable(Gl::STENCIL_TEST);
        draw_calls + copy(self, ABOVE, screen)
    }

    /// Draws the list into a texture, reusing an earlier one if it fits. Also returns the number of
    /// draw calls.
    fn bake(
        &mut self,
        gl: &Gl,
        earlier: Option<LayerTarget>,
        layer: &LayerView,
        list: &DrawList,
    ) -> Result<(LayerTarget, u32), RendererError> {
        let size = [layer.width, layer.height];
        let needs_stencil = !list.masks.is_empty();
        let target = match earlier {
            Some(target) if target.fits(size, needs_stencil) => target,
            outgrown => {
                if let Some(target) = outgrown {
                    target.delete(gl);
                }
                gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
                LayerTarget::new(gl, size, needs_stencil)?
            }
        };
        let view = View {
            width: layer.width,
            height: layer.height,
            camera: &layer.camera,
        };
        gl.bind_framebuffer(Gl::FRAMEBUFFER, Some(&target.framebuffer));
        view.clear(gl, Color::TRANSPARENT);
        let draw_calls = self.draw_list(gl, &view, list, Some(&target.framebuffer));
        gl.bind_framebuffer(Gl::FRAMEBUFFER, None);
        Ok((target, draw_calls))
    }

    /// Copies a layer to the screen, and the overview wherever a detail layer ends. Returns the
    /// number of draw calls.
    fn draw_layer(&self, gl: &Gl, view: &View<'_>, kind: LayerKind) -> u32 {
        let mut draw_calls = self.blit_layer(gl, view, kind);
        if let (LayerKind::Detail, Some(detail)) = (kind, self.planner.view(kind)) {
            gl.enable(Gl::SCISSOR_TEST);
            for gap in around(detail.area()) {
                let gap = scissor_box(gap, view.camera, view.width, view.height);
                if let Some([x, y, width, height]) = gap {
                    gl.scissor(x, y, width, height);
                    draw_calls += self.blit_layer(gl, view, LayerKind::Overview);
                }
            }
        }
        draw_calls
    }

    /// Returns the number of draw calls, which is zero for a missing layer.
    fn blit_layer(&self, gl: &Gl, view: &View<'_>, kind: LayerKind) -> u32 {
        self.planner.view(kind).map_or(0, |layer| {
            let target = self.layers[kind as usize].as_ref();
            self.blit(gl, view, target, layer.place(view.camera), 1.0)
        })
    }

    /// Copies a texture to `[left, top, width, height]` in device pixels. Returns the number of
    /// draw calls, which is zero for a missing texture.
    fn blit(
        &self,
        gl: &Gl,
        view: &View<'_>,
        target: Option<&LayerTarget>,
        [x, y, width, height]: [f32; 4],
        opacity: f32,
    ) -> u32 {
        let Some(target) = target else {
            return 0;
        };
        view.apply(gl, &self.blit.program);
        gl.uniform4f(self.blit.place.as_ref(), x, y, width, height);
        gl.uniform1f(self.blit.opacity.as_ref(), opacity);
        gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&target.texture));
        gl.bind_vertex_array(Some(&self.no_attributes));
        gl.draw_arrays(Gl::TRIANGLE_STRIP, 0, 4);
        1
    }

    /// Returns the number of uploads.
    fn upload_instances(&mut self, gl: &Gl, list: &DrawList) -> u32 {
        self.has_instances = true;
        let mut uploads = 0;
        if !list.sdf.is_empty() {
            self.sdf_instances.upload(gl, &list.sdf);
            uploads += 1;
        }
        if !list.slug.is_empty() {
            self.slug_instances.upload(gl, &list.slug);
            uploads += 1;
        }
        if !list.images.is_empty() {
            self.image_instances.upload(gl, &list.images);
            uploads += 1;
        }
        uploads
    }

    /// Returns the number of uploads.
    fn sync_textures(&mut self, gl: &Gl, cache: &mut GeometryCache, max_rows: u32) -> u32 {
        let epoch = cache.epoch();
        let (curves, bands) = (&mut cache.slug.curves, &mut cache.slug.bands);
        let gradients = &mut cache.gradients;
        let results = [
            self.curves.sync(
                gl,
                CURVES_UNIT,
                curves.data(),
                curves.is_dirty(),
                epoch,
                max_rows,
            ),
            self.bands.sync(
                gl,
                BANDS_UNIT,
                bands.data(),
                bands.is_dirty(),
                epoch,
                max_rows,
            ),
            self.gradients.sync(
                gl,
                GRADIENTS_UNIT,
                gradients.data(),
                gradients.is_dirty(),
                epoch,
                max_rows,
            ),
        ];
        curves.mark_clean();
        bands.mark_clean();
        gradients.mark_clean();
        results
            .iter()
            .filter(|result| matches!(result, Ok(true)))
            .count() as u32
    }

    /// Returns the number of draw calls.
    fn draw_grid(&self, gl: &Gl, view: &View<'_>, grid: &Grid, background: Color) -> u32 {
        let Some(level) = GridLevel::new(grid, view.camera) else {
            return 0;
        };
        let shader = &self.grid;
        let dpr = view.camera.dpr;
        let (half_width, lines) = match grid.style {
            GridStyle::Dots => (1.25 * dpr, 0.0),
            GridStyle::Lines => (0.5 * dpr, 1.0),
        };
        let [x, y] = level.origin;
        let Color { r, g, b, a } = Grid::color_on(background).premultiplied();
        view.apply(gl, &shader.program);
        gl.uniform4f(shader.grid.as_ref(), level.step, level.strength, x, y);
        let subdivisions = f32::from(grid.style.subdivisions());
        gl.uniform3f(shader.style.as_ref(), subdivisions, half_width, lines);
        gl.uniform4f(shader.color.as_ref(), r, g, b, a);
        gl.bind_vertex_array(Some(&self.no_attributes));
        gl.draw_arrays(Gl::TRIANGLES, 0, 3);
        1
    }

    /// Runs the list's commands on `target`, which has to be bound, or the canvas if there is none.
    /// Returns the number of draw calls.
    ///
    /// Groups go through scratch buffers that show the same view, so nothing in them has to know.
    /// They are left out when they are off screen, or when the GPU has no memory for the buffer.
    fn draw_list(
        &mut self,
        gl: &Gl,
        view: &View<'_>,
        list: &DrawList,
        target: Option<&WebGlFramebuffer>,
    ) -> u32 {
        /// Makes the next batch apply its clip, whatever it is.
        const UNKNOWN: usize = usize::MAX;
        let needs_stencil = !list.masks.is_empty();
        let fringe = GROUP_FRINGE / view.camera.pixel_scale();
        let mut open: Vec<OpenGroup> = Vec::new();
        // Levels below the outermost group that is left out, starting at one.
        let mut skipped = 0;
        let mut draw_calls = 0;
        // Clip in effect, and whether it leaves anything on screen. Starts unclipped.
        let mut current = (0, true);
        for command in &list.commands {
            let batch = match command {
                DrawCommand::PushGroup(_) if skipped > 0 => {
                    skipped += 1;
                    continue;
                }
                DrawCommand::PopGroup if skipped > 0 => {
                    skipped -= 1;
                    continue;
                }
                DrawCommand::Batch(_) if skipped > 0 => continue,
                DrawCommand::PushGroup(group) => {
                    let bounds = group.bounds.expand(fringe);
                    let area = scissor_box(bounds, view.camera, view.width, view.height);
                    let started = area.filter(|area| {
                        self.start_group(gl, view, *area, open.len(), needs_stencil)
                    });
                    if let Some(area) = started {
                        open.push(OpenGroup {
                            opacity: group.opacity,
                            area,
                            clip_mask: group.clip_mask,
                            blend_mode: group.blend_mode,
                            effects_start: group.effects_start,
                            effects_len: group.effects_len,
                        });
                    } else {
                        skipped = 1;
                        // A failed attempt may have unbound it.
                        self.bind_level(gl, open.len(), target);
                    }
                    current.0 = UNKNOWN;
                    continue;
                }
                DrawCommand::PopGroup => {
                    if let Some(group) = open.pop() {
                        let depth = open.len();
                        if let Some(mask_index) = group.clip_mask {
                            draw_calls +=
                                self.apply_group_mask(gl, view, &group, depth, mask_index, target);
                        }
                        if group.effects_len > 0 {
                            let range =
                                group.effects_start..group.effects_start + group.effects_len;
                            draw_calls += self.apply_group_effects(
                                gl,
                                view,
                                &group,
                                &list.group_effects[range],
                                depth,
                                target,
                            );
                        }
                        if group.blend_mode == BlendMode::Normal {
                            self.bind_level(gl, depth, target);
                            draw_calls += self.finish_group(gl, view, &group, depth);
                        } else {
                            draw_calls +=
                                self.finish_group_blended(gl, view, &group, depth, target);
                        }
                        current.0 = UNKNOWN;
                    }
                    continue;
                }
                DrawCommand::Batch(batch) => batch,
            };
            if batch.clip != current.0 {
                let clip = &list.clips[batch.clip];
                let masks = &list.masks[clip.masks.clone()];
                let on_screen = self.apply_clip(gl, view, clip.scissor, masks);
                if on_screen {
                    draw_calls += masks.len() as u32;
                }
                current = (batch.clip, on_screen);
            }
            if !current.1 {
                continue;
            }
            match batch.kind {
                BatchKind::Sdf => {
                    view.apply(gl, &self.sdf);
                    self.sdf_instances.bind(gl, batch.start);
                }
                BatchKind::Slug => {
                    view.apply(gl, &self.slug);
                    self.slug_instances.bind(gl, batch.start);
                }
                BatchKind::Image(id) => {
                    let Some(texture) = self.images.get(id) else {
                        continue;
                    };
                    view.apply(gl, &self.image);
                    gl.active_texture(Gl::TEXTURE0 + IMAGE_UNIT);
                    gl.bind_texture(Gl::TEXTURE_2D, Some(texture));
                    self.image_instances.bind(gl, batch.start);
                }
            }
            gl.draw_arrays_instanced(Gl::TRIANGLE_STRIP, 0, 4, batch.count as i32);
            draw_calls += 1;
        }
        draw_calls
    }

    /// Binds the framebuffer in use while `depth` groups are open.
    fn bind_level(&self, gl: &Gl, depth: usize, target: Option<&WebGlFramebuffer>) {
        let scratch = depth
            .checked_sub(1)
            .and_then(|above| self.scratch.get(above));
        let framebuffer = scratch.map_or(target, |scratch| Some(&scratch.framebuffer));
        gl.bind_framebuffer(Gl::FRAMEBUFFER, framebuffer);
    }

    /// Redirects drawing to the scratch buffer below `depth` open groups, with an area emptied for
    /// the next one. Returns false if there is no such buffer.
    fn start_group(
        &mut self,
        gl: &Gl,
        view: &View<'_>,
        [x, y, width, height]: [i32; 4],
        depth: usize,
        needs_stencil: bool,
    ) -> bool {
        gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
        let size = [view.width, view.height];
        if self
            .scratch
            .reserve(gl, depth, size, needs_stencil)
            .is_err()
        {
            return false;
        }
        self.bind_level(gl, depth + 1, None);
        gl.enable(Gl::SCISSOR_TEST);
        gl.scissor(x, y, width, height);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
        // Clips clear the stencil buffer themselves.
        gl.clear(Gl::COLOR_BUFFER_BIT);
        true
    }

    /// Renders a group's arbitrary vector clip path into a temporary scratch level and multiplies
    /// the group's buffer by its antialiased alpha (`ZERO, SRC_ALPHA`).
    fn apply_group_mask(
        &mut self,
        gl: &Gl,
        view: &View<'_>,
        group: &OpenGroup,
        depth: usize,
        mask_index: usize,
        target: Option<&WebGlFramebuffer>,
    ) -> u32 {
        let mask_depth = depth + 1;
        gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
        if self
            .scratch
            .reserve(gl, mask_depth, [view.width, view.height], false)
            .is_err()
        {
            return 0;
        }
        let [x, y, width, height] = group.area;
        // 1. Draw the antialiased clip path in solid white into `scratch[mask_depth]`.
        self.bind_level(gl, mask_depth + 1, target);
        gl.disable(Gl::STENCIL_TEST);
        gl.enable(Gl::SCISSOR_TEST);
        gl.scissor(x, y, width, height);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
        gl.clear(Gl::COLOR_BUFFER_BIT);
        view.apply(gl, &self.slug);
        self.slug_instances.bind(gl, mask_index);
        gl.draw_arrays_instanced(Gl::TRIANGLE_STRIP, 0, 4, 1);

        // 2. Multiply `scratch[depth]` by the mask alpha (`dst = dst * src.a`).
        let Some(mask_target) = self.scratch.get(mask_depth) else {
            return 1;
        };
        self.bind_level(gl, depth + 1, target);
        let [mw, mh] = mask_target.size();
        let place = [0.0, (view.height - mh) as f32, mw as f32, mh as f32];
        gl.blend_func(Gl::ZERO, Gl::SRC_ALPHA);
        let calls = 1 + self.blit(gl, view, Some(mask_target), place, 1.0);
        gl.blend_func(Gl::ONE, Gl::ONE_MINUS_SRC_ALPHA);
        calls
    }

    /// Runs a single blur / spread / shadow-tint pass reading `src_depth` and writing `dst_depth`.
    #[allow(clippy::too_many_arguments)]
    fn run_blur_pass(
        &self,
        gl: &Gl,
        view: &View<'_>,
        area: [i32; 4],
        src_depth: usize,
        dst_depth: usize,
        step_px: [f32; 2],
        offset_px: [f32; 2],
        sigma_taps: f32,
        radius_taps: i32,
        mode: i32,
        tint: [f32; 4],
        target: Option<&WebGlFramebuffer>,
    ) -> u32 {
        let Some(src) = self.scratch.get(src_depth) else {
            return 0;
        };
        let [sw, sh] = src.size();
        let (swf, shf) = (sw as f32, sh as f32);
        let [x, y, w, h] = area;
        self.bind_level(gl, dst_depth + 1, target);
        gl.disable(Gl::STENCIL_TEST);
        gl.disable(Gl::BLEND);
        gl.enable(Gl::SCISSOR_TEST);
        gl.scissor(x, y, w, h);
        gl.clear_color(0.0, 0.0, 0.0, 0.0);
        gl.clear(Gl::COLOR_BUFFER_BIT);

        view.apply(gl, &self.blur.program);
        let place = [0.0, (view.height - sh) as f32, swf, shf];
        gl.uniform4f(
            self.blur.place.as_ref(),
            place[0],
            place[1],
            place[2],
            place[3],
        );
        gl.uniform2f(self.blur.step.as_ref(), step_px[0] / swf, step_px[1] / shf);
        // Screen Y increases downward while texture V increases upward.
        gl.uniform2f(
            self.blur.offset.as_ref(),
            -offset_px[0] / swf,
            offset_px[1] / shf,
        );
        gl.uniform4f(
            self.blur.uv_bounds.as_ref(),
            x as f32 / swf,
            y as f32 / shf,
            (x + w) as f32 / swf,
            (y + h) as f32 / shf,
        );
        gl.uniform1f(self.blur.sigma.as_ref(), sigma_taps);
        gl.uniform1i(self.blur.radius.as_ref(), radius_taps);
        gl.uniform1i(self.blur.mode.as_ref(), mode);
        gl.uniform4f(self.blur.tint.as_ref(), tint[0], tint[1], tint[2], tint[3]);
        gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&src.texture));
        gl.bind_vertex_array(Some(&self.no_attributes));
        gl.draw_arrays(Gl::TRIANGLE_STRIP, 0, 4);
        gl.enable(Gl::BLEND);
        gl.blend_func(Gl::ONE, Gl::ONE_MINUS_SRC_ALPHA);
        1
    }

    /// Applies layer blur and drop-shadow effects in place on `scratch[depth]`.
    fn apply_group_effects(
        &mut self,
        gl: &Gl,
        view: &View<'_>,
        group: &OpenGroup,
        effects: &[GroupEffect],
        depth: usize,
        target: Option<&WebGlFramebuffer>,
    ) -> u32 {
        let scale = view.camera.pixel_scale();
        let size = [view.width, view.height];
        let mut draw_calls = 0;
        let tmp_a = depth + 1;
        let tmp_b = depth + 2;

        for &effect in effects {
            match effect {
                GroupEffect::LayerBlur { radius } => {
                    let sigma_px = radius * scale;
                    if sigma_px <= 0.05 {
                        continue;
                    }
                    gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
                    if self.scratch.reserve(gl, tmp_a, size, false).is_err() {
                        continue;
                    }
                    let stride = (sigma_px / 10.0).ceil().max(1.0);
                    let sigma_taps = sigma_px / stride;
                    let taps = ((sigma_taps * 3.0).ceil() as i32).clamp(1, 32);
                    draw_calls += self.run_blur_pass(
                        gl,
                        view,
                        group.area,
                        depth,
                        tmp_a,
                        [stride, 0.0],
                        [0.0, 0.0],
                        sigma_taps,
                        taps,
                        0,
                        [0.0; 4],
                        target,
                    );
                    draw_calls += self.run_blur_pass(
                        gl,
                        view,
                        group.area,
                        tmp_a,
                        depth,
                        [0.0, stride],
                        [0.0, 0.0],
                        sigma_taps,
                        taps,
                        0,
                        [0.0; 4],
                        target,
                    );
                }
                GroupEffect::DropShadow {
                    dx,
                    dy,
                    blur,
                    spread,
                    color,
                } => {
                    gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
                    if self.scratch.reserve(gl, tmp_a, size, false).is_err()
                        || self.scratch.reserve(gl, tmp_b, size, false).is_err()
                    {
                        continue;
                    }
                    let mut offset = [dx * scale, dy * scale];
                    let sigma_px = blur.max(0.0) * scale;
                    let spread_px = spread * scale;
                    let tint_color = color.premultiplied();
                    let tint = [tint_color.r, tint_color.g, tint_color.b, tint_color.a];

                    let mut src = depth;
                    if spread_px.abs() >= 0.5 {
                        let taps = (spread_px.abs().ceil() as i32).clamp(1, 32);
                        let stride = (spread_px.abs() / taps as f32).max(1.0);
                        let sign = if spread_px >= 0.0 { 1.0 } else { -1.0 };
                        draw_calls += self.run_blur_pass(
                            gl,
                            view,
                            group.area,
                            src,
                            tmp_a,
                            [stride, 0.0],
                            offset,
                            0.0,
                            taps,
                            2,
                            [sign, 0.0, 0.0, 0.0],
                            target,
                        );
                        offset = [0.0, 0.0];
                        draw_calls += self.run_blur_pass(
                            gl,
                            view,
                            group.area,
                            tmp_a,
                            tmp_b,
                            [0.0, stride],
                            [0.0, 0.0],
                            0.0,
                            taps,
                            2,
                            [sign, 0.0, 0.0, 0.0],
                            target,
                        );
                        src = tmp_b;
                    }

                    let shadow_depth = if sigma_px > 0.05 {
                        let stride = (sigma_px / 10.0).ceil().max(1.0);
                        let sigma_taps = sigma_px / stride;
                        let taps = ((sigma_taps * 3.0).ceil() as i32).clamp(1, 32);
                        draw_calls += self.run_blur_pass(
                            gl,
                            view,
                            group.area,
                            src,
                            tmp_a,
                            [stride, 0.0],
                            offset,
                            sigma_taps,
                            taps,
                            0,
                            [0.0; 4],
                            target,
                        );
                        draw_calls += self.run_blur_pass(
                            gl,
                            view,
                            group.area,
                            tmp_a,
                            tmp_b,
                            [0.0, stride],
                            [0.0, 0.0],
                            sigma_taps,
                            taps,
                            1,
                            tint,
                            target,
                        );
                        tmp_b
                    } else {
                        draw_calls += self.run_blur_pass(
                            gl,
                            view,
                            group.area,
                            src,
                            tmp_a,
                            [0.0, 0.0],
                            offset,
                            0.0,
                            0,
                            1,
                            tint,
                            target,
                        );
                        tmp_a
                    };

                    // Composite the shadow behind the shape (`destination-over`).
                    if let Some(shadow) = self.scratch.get(shadow_depth) {
                        self.bind_level(gl, depth + 1, target);
                        let [x, y, w, h] = group.area;
                        gl.disable(Gl::STENCIL_TEST);
                        gl.enable(Gl::SCISSOR_TEST);
                        gl.scissor(x, y, w, h);
                        gl.enable(Gl::BLEND);
                        gl.blend_func(Gl::ONE_MINUS_DST_ALPHA, Gl::ONE);
                        let [sw, sh] = shadow.size();
                        let place = [0.0, (view.height - sh) as f32, sw as f32, sh as f32];
                        draw_calls += self.blit(gl, view, Some(shadow), place, 1.0);
                        gl.blend_func(Gl::ONE, Gl::ONE_MINUS_SRC_ALPHA);
                    }
                }
            }
        }
        draw_calls
    }

    /// Copies the destination area into a temporary backdrop buffer and composites `scratch[depth]`
    /// onto the parent framebuffer using W3C `blend_mode`.
    fn finish_group_blended(
        &mut self,
        gl: &Gl,
        view: &View<'_>,
        group: &OpenGroup,
        depth: usize,
        target: Option<&WebGlFramebuffer>,
    ) -> u32 {
        let backdrop_depth = depth + 1;
        gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
        if self
            .scratch
            .reserve(gl, backdrop_depth, [view.width, view.height], false)
            .is_err()
        {
            self.bind_level(gl, depth, target);
            return self.finish_group(gl, view, group, depth);
        }
        let parent_fb = depth
            .checked_sub(1)
            .and_then(|above| self.scratch.get(above))
            .map_or(target, |scratch| Some(&scratch.framebuffer));
        let (Some(src), Some(backdrop)) =
            (self.scratch.get(depth), self.scratch.get(backdrop_depth))
        else {
            self.bind_level(gl, depth, target);
            return 0;
        };

        let [x, y, w, h] = group.area;
        gl.disable(Gl::STENCIL_TEST);
        gl.enable(Gl::SCISSOR_TEST);
        gl.scissor(x, y, w, h);

        // Hardware blit of only `group.area` from parent framebuffer into `backdrop`.
        gl.bind_framebuffer(Gl::READ_FRAMEBUFFER, parent_fb);
        gl.bind_framebuffer(Gl::DRAW_FRAMEBUFFER, Some(&backdrop.framebuffer));
        gl.blit_framebuffer(
            x,
            y,
            x + w,
            y + h,
            x,
            y,
            x + w,
            y + h,
            Gl::COLOR_BUFFER_BIT,
            Gl::NEAREST,
        );
        gl.bind_framebuffer(Gl::READ_FRAMEBUFFER, None);
        gl.bind_framebuffer(Gl::FRAMEBUFFER, parent_fb);

        gl.disable(Gl::BLEND);
        view.apply(gl, &self.blend.program);
        let [sw, sh] = src.size();
        let place = [0.0, (view.height - sh) as f32, sw as f32, sh as f32];
        gl.uniform4f(
            self.blend.place.as_ref(),
            place[0],
            place[1],
            place[2],
            place[3],
        );
        gl.uniform1f(self.blend.opacity.as_ref(), group.opacity);
        gl.uniform1i(
            self.blend.blend_mode.as_ref(),
            i32::from(group.blend_mode as u8),
        );
        gl.active_texture(Gl::TEXTURE0 + LAYER_UNIT);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&src.texture));
        gl.active_texture(Gl::TEXTURE0 + BACKDROP_UNIT);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&backdrop.texture));
        gl.bind_vertex_array(Some(&self.no_attributes));
        gl.draw_arrays(Gl::TRIANGLE_STRIP, 0, 4);
        gl.enable(Gl::BLEND);
        gl.blend_func(Gl::ONE, Gl::ONE_MINUS_SRC_ALPHA);
        1
    }

    /// Copies a scratch buffer to the bound framebuffer. Returns the number of draw calls.
    fn finish_group(&self, gl: &Gl, view: &View<'_>, group: &OpenGroup, depth: usize) -> u32 {
        let Some(scratch) = self.scratch.get(depth) else {
            return 0;
        };
        gl.disable(Gl::STENCIL_TEST);
        gl.enable(Gl::SCISSOR_TEST);
        let [x, y, width, height] = group.area;
        gl.scissor(x, y, width, height);
        // The buffer may be larger than the view. They share the bottom left corner.
        let [width, height] = scratch.size();
        let top = view.height - height;
        let place = [0.0, top as f32, width as f32, height as f32];
        self.blit(gl, view, Some(scratch), place, group.opacity)
    }

    /// Limits drawing to a clip: upright frames with the scissor, rotated and rounded ones by counting
    /// how many of them cover each pixel in the stencil buffer. Returns false when nothing is left.
    fn apply_clip(&self, gl: &Gl, view: &View<'_>, scissor: Aabb, masks: &[ClipMask]) -> bool {
        let Some([x, y, width, height]) =
            scissor_box(scissor, view.camera, view.width, view.height)
        else {
            return false;
        };
        gl.enable(Gl::SCISSOR_TEST);
        gl.scissor(x, y, width, height);
        if masks.is_empty() {
            gl.disable(Gl::STENCIL_TEST);
            return true;
        }

        gl.enable(Gl::STENCIL_TEST);
        gl.clear_stencil(0);
        gl.clear(Gl::STENCIL_BUFFER_BIT);
        gl.color_mask(false, false, false, false);
        gl.stencil_func(Gl::ALWAYS, 0, 0xff);
        gl.stencil_op(Gl::KEEP, Gl::KEEP, Gl::INCR);
        view.apply(gl, &self.mask.program);
        gl.bind_vertex_array(Some(&self.no_attributes));
        for ClipMask { world, size, radii } in masks {
            let [a, b, c, d] = matrix_of(world);
            gl.uniform4f(self.mask.matrix.as_ref(), a, b, c, d);
            let place = self.mask.place.as_ref();
            gl.uniform4f(place, world.tx, world.ty, size[0], size[1]);
            let [tl, tr, br, bl] = *radii;
            gl.uniform4f(self.mask.radii.as_ref(), tl, tr, br, bl);
            gl.draw_arrays(Gl::TRIANGLE_STRIP, 0, 4);
        }
        gl.color_mask(true, true, true, true);
        gl.stencil_func(Gl::EQUAL, masks.len() as i32, 0xff);
        gl.stencil_op(Gl::KEEP, Gl::KEEP, Gl::KEEP);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaps_around_an_area_tile_the_screen() {
        let camera = Camera::new(100.0, 80.0, 1.0);
        let pixels = |area: Aabb| {
            let boxes = around(area).map(|gap| scissor_box(gap, &camera, 100, 80));
            let sizes = boxes.iter().flatten().map(|[_, _, w, h]| w * h);
            sizes.sum::<i32>()
        };
        assert_eq!(pixels(Aabb::from_xywh(30.0, 20.0, 50.0, 40.0)), 6000);
        assert_eq!(pixels(Aabb::from_xywh(60.0, -10.0, 90.0, 100.0)), 4800);
        assert_eq!(pixels(Aabb::from_xywh(-5.0, -5.0, 200.0, 200.0)), 0);
    }

    #[test]
    fn scissors_flip_and_clamp_to_the_viewport() {
        let camera = Camera {
            x: 10.0,
            y: 20.0,
            zoom: 2.0,
            ..Camera::new(400.0, 300.0, 2.0)
        };
        let scissor = |area| scissor_box(area, &camera, 800, 600);
        assert_eq!(
            scissor(Aabb::from_xywh(20.0, 30.0, 50.0, 25.0)),
            Some([40, 460, 200, 100])
        );
        assert_eq!(scissor(Aabb::INFINITE), Some([0, 0, 800, 600]));
        assert_eq!(scissor(Aabb::from_xywh(-50.0, 30.0, 50.0, 25.0)), None);
        assert_eq!(scissor(Aabb::EMPTY), None);
    }
}
