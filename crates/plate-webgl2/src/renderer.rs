use js_sys::{Object, Reflect};
use plate_geometry::{ATLAS_WIDTH, GRADIENT_ATLAS_WIDTH};
use plate_math::{Aabb, Color};
use plate_scene::{Camera, Scene};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{
    HtmlCanvasElement, WebGl2RenderingContext as Gl, WebGlUniformLocation, WebGlVertexArrayObject,
};

use crate::draw_list::{BatchKind, Clip, ClipMask, DrawList};
use crate::geometry_cache::GeometryCache;
use crate::gl::{create_layout, DataTexture, InstanceBuffer, Program, RendererError};
use crate::grid::{Grid, GridLevel, GridStyle};
use crate::instance::{matrix_of, SdfInstance, SlugInstance};
use crate::shaders;

const CURVES_UNIT: u32 = 0;
const BANDS_UNIT: u32 = 1;
const GRADIENTS_UNIT: u32 = 2;

/// What one frame took to draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderStats {
    /// Includes the grid and stencil masks.
    pub draw_calls: u32,
    /// Nodes touching the viewport.
    pub visible_nodes: u32,
    /// Rectangles, ellipses, and frames sent to the GPU, including some just off screen.
    pub sdf_instances: u32,
    /// Paths sent to the GPU, including some just off screen.
    pub slug_instances: u32,
    /// Quadratic curves in those paths.
    pub curve_count: u32,
    /// Textures and buffers uploaded. Zero for a still scene.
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
/// Survives a lost WebGL context: frames are skipped until the browser restores it. Browsers only
/// do so if the page calls `preventDefault()` on the canvas's `webglcontextlost` event.
pub struct WebGl2Renderer {
    canvas: HtmlCanvasElement,
    gl: Gl,
    /// Gone while the context is lost.
    gpu: Option<Gpu>,
    list: DrawList,
    max_texture_size: u32,
    pub background: Color,
    pub grid: Option<Grid>,
}

impl WebGl2Renderer {
    pub fn new(canvas: HtmlCanvasElement) -> Result<Self, RendererError> {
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
            .get_context_with_context_options("webgl2", &options)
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
            max_texture_size,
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

    /// Draws a frame. Consumes the scene's dirty flags, so use one renderer per scene.
    pub fn render(&mut self, scene: &mut Scene, camera: &Camera) -> RenderStats {
        let gl = &self.gl;
        if gl.is_context_lost() {
            self.gpu = None;
            return RenderStats::default();
        }
        let restored = self.gpu.is_none();
        if restored {
            self.gpu = Gpu::new(gl).ok();
        }
        let Some(gpu) = &mut self.gpu else {
            return RenderStats::default();
        };

        let list = &mut self.list;
        let changed = list.update(scene, camera, self.max_texture_size);
        let mut stats = RenderStats {
            visible_nodes: list.count_visible(camera.visible_world_aabb()),
            sdf_instances: list.sdf.len() as u32,
            slug_instances: list.slug.len() as u32,
            curve_count: list.curve_count,
            ..RenderStats::default()
        };
        if changed || restored {
            stats.gpu_upload_count += gpu.upload_instances(gl, list);
        }
        stats.gpu_upload_count += gpu.sync_textures(gl, &mut list.cache, self.max_texture_size);

        let view = View {
            width: gl.drawing_buffer_width(),
            height: gl.drawing_buffer_height(),
            camera,
        };
        gl.viewport(0, 0, view.width, view.height);
        gl.disable(Gl::SCISSOR_TEST);
        gl.disable(Gl::STENCIL_TEST);
        let Color { r, g, b, a } = self.background.premultiplied();
        gl.clear_color(r, g, b, a);
        gl.clear(Gl::COLOR_BUFFER_BIT);
        gl.enable(Gl::BLEND);
        gl.blend_func(Gl::ONE, Gl::ONE_MINUS_SRC_ALPHA);

        if let Some(grid) = &self.grid {
            stats.draw_calls += gpu.draw_grid(gl, &view, grid, self.background);
        }
        stats.draw_calls += gpu.draw_batches(gl, &view, list);
        gl.bind_vertex_array(None);
        stats
    }
}

impl Drop for WebGl2Renderer {
    fn drop(&mut self) {
        if let Some(gpu) = &self.gpu {
            gpu.delete(&self.gl);
        }
    }
}

/// Camera and drawing buffer size in device pixels.
struct View<'a> {
    width: i32,
    height: i32,
    camera: &'a Camera,
}

impl View<'_> {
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

/// Every WebGL object the renderer owns.
struct Gpu {
    grid: GridProgram,
    mask: MaskProgram,
    sdf: Program,
    slug: Program,
    sdf_instances: InstanceBuffer<SdfInstance>,
    slug_instances: InstanceBuffer<SlugInstance>,
    /// Layout without attributes, for shaders that only use the vertex ID.
    no_attributes: WebGlVertexArrayObject,
    curves: DataTexture<f32>,
    bands: DataTexture<u32>,
    gradients: DataTexture<u8>,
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
}

impl Gpu {
    fn new(gl: &Gl) -> Result<Self, RendererError> {
        let grid = Program::new(gl, &shaders::GRID)?;
        let mask = Program::new(gl, &shaders::MASK)?;
        let sdf = Program::new(gl, &shaders::SDF)?;
        let slug = Program::new(gl, &shaders::SLUG)?;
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
                program: mask,
            },
            sdf,
            slug,
            sdf_instances: InstanceBuffer::new(gl)?,
            slug_instances: InstanceBuffer::new(gl)?,
            no_attributes: create_layout(gl)?,
            curves: DataTexture::new(gl, ATLAS_WIDTH)?,
            bands: DataTexture::new(gl, ATLAS_WIDTH)?,
            gradients: DataTexture::new(gl, GRADIENT_ATLAS_WIDTH)?,
        })
    }

    fn delete(&self, gl: &Gl) {
        for program in [
            &self.grid.program,
            &self.mask.program,
            &self.sdf,
            &self.slug,
        ] {
            gl.delete_program(Some(&program.handle));
        }
        self.sdf_instances.delete(gl);
        self.slug_instances.delete(gl);
        gl.delete_vertex_array(Some(&self.no_attributes));
        self.curves.delete(gl);
        self.bands.delete(gl);
        self.gradients.delete(gl);
    }

    /// Returns the number of uploads.
    fn upload_instances(&self, gl: &Gl, list: &DrawList) -> u32 {
        let mut uploads = 0;
        if !list.sdf.is_empty() {
            self.sdf_instances.upload(gl, &list.sdf);
            uploads += 1;
        }
        if !list.slug.is_empty() {
            self.slug_instances.upload(gl, &list.slug);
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

    /// Returns the number of draw calls.
    fn draw_batches(&self, gl: &Gl, view: &View<'_>, list: &DrawList) -> u32 {
        let mut draw_calls = 0;
        // Clip in effect, and whether it leaves anything on screen. Starts unclipped.
        let mut current = (0, true);
        for batch in &list.batches {
            if batch.clip != current.0 {
                let clip = &list.clips[batch.clip];
                let masks = &list.masks[clip.masks.clone()];
                let on_screen = self.apply_clip(gl, view, clip, masks);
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
            }
            gl.draw_arrays_instanced(Gl::TRIANGLE_STRIP, 0, 4, batch.count as i32);
            draw_calls += 1;
        }
        draw_calls
    }

    /// Limits drawing to a clip: upright frames with the scissor, rotated ones by counting how
    /// many of them cover each pixel in the stencil buffer. Returns false when nothing is left.
    fn apply_clip(&self, gl: &Gl, view: &View<'_>, clip: &Clip, masks: &[ClipMask]) -> bool {
        let Some([x, y, width, height]) =
            scissor_box(clip.scissor, view.camera, view.width, view.height)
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
        for ClipMask { world, size } in masks {
            let [a, b, c, d] = matrix_of(world);
            gl.uniform4f(self.mask.matrix.as_ref(), a, b, c, d);
            let place = self.mask.place.as_ref();
            gl.uniform4f(place, world.tx, world.ty, size[0], size[1]);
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
