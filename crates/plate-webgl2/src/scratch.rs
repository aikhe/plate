use web_sys::WebGl2RenderingContext as Gl;

use crate::cache_fbo::LayerTarget;
use crate::gl::RendererError;

/// Buffers that faded groups are drawn into before they are copied back, one per nesting level.
#[derive(Default)]
pub struct ScratchPool {
    targets: Vec<LayerTarget>,
    /// Levels needed since the last [`ScratchPool::trim`].
    used: usize,
}

impl ScratchPool {
    /// Makes sure the buffer at `depth` is large enough. Outer levels must exist already. May leave
    /// the canvas as the framebuffer, and another texture bound to the active unit.
    pub fn reserve(
        &mut self,
        gl: &Gl,
        depth: usize,
        size: [i32; 2],
        needs_stencil: bool,
    ) -> Result<(), RendererError> {
        self.used = self.used.max(depth + 1);
        let earlier = self.targets.get(depth);
        if earlier.is_some_and(|target| target.holds(size, needs_stencil)) {
            return Ok(());
        }
        // Deeper levels go too, which keeps the order intact if this one cannot be replaced.
        self.keep(gl, depth);
        self.targets
            .push(LayerTarget::new(gl, size, needs_stencil)?);
        Ok(())
    }

    pub fn get(&self, depth: usize) -> Option<&LayerTarget> {
        self.targets.get(depth)
    }

    /// Frees levels that went unused since the last call.
    pub fn trim(&mut self, gl: &Gl) {
        self.keep(gl, self.used);
        self.used = 0;
    }

    /// Frees everything past the outermost `count` levels.
    pub fn keep(&mut self, gl: &Gl, count: usize) {
        while self.targets.len() > count {
            if let Some(target) = self.targets.pop() {
                target.delete(gl);
            }
        }
    }

    pub fn delete(&self, gl: &Gl) {
        for target in &self.targets {
            target.delete(gl);
        }
    }
}
