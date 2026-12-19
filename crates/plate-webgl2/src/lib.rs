//! WebGL2 renderer for Plate.
//!
//! [`DrawList`] turns a scene into instanced batches without touching the GPU, so it runs and is
//! tested on any target. [`WebGl2Renderer`] uploads and draws it, and only works in a browser.

mod cache_fbo;
mod canvas;
mod draw_list;
mod geometry_cache;
mod gl;
mod grid;
mod images;
mod instance;
mod readback;
mod renderer;
mod sandwich;
mod scratch;
mod shaders;

pub use canvas::Canvas;
pub use draw_list::{Batch, BatchKind, Clip, ClipMask, DrawCommand, DrawList, Group, Slack};
pub use geometry_cache::GeometryCache;
pub use gl::RendererError;
pub use grid::{Grid, GridStyle};
pub use instance::{ImageInstance, PaintData, SdfInstance, SlugInstance};
pub use readback::PixelArea;
pub use renderer::{RenderStats, WebGl2Renderer};
