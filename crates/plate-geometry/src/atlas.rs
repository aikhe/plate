/// Texels per row in the curve and band textures.
pub const ATLAS_WIDTH: u32 = 4096;

/// `RGBA32F` texels holding curve control points.
pub type CurveAtlas = TexelAtlas<f32>;
/// `RGBA32UI` texels holding band headers and curve lists.
pub type BandAtlas = TexelAtlas<u32>;

/// Append-only 4-channel texture data, always padded to whole rows so it can upload as is.
#[derive(Clone, Debug, Default)]
pub struct TexelAtlas<T> {
    data: Vec<T>,
    len: u32,
    dirty: bool,
}

impl<T: Copy + Default> TexelAtlas<T> {
    /// Adds texels and returns the linear index of the first one.
    pub fn append(&mut self, texels: &[[T; 4]]) -> u32 {
        let offset = self.len;
        if texels.is_empty() {
            return offset;
        }
        self.len += texels.len() as u32;
        let rows = self.len.div_ceil(ATLAS_WIDTH);
        self.data
            .resize((rows * ATLAS_WIDTH * 4) as usize, T::default());
        let start = offset as usize * 4;
        self.data[start..start + texels.len() * 4].copy_from_slice(texels.as_flattened());
        self.dirty = true;
        offset
    }

    /// Reads one texel, like `texelFetch` at [`TexelAtlas::coords`]. Panics past the end.
    pub fn texel(&self, index: u32) -> [T; 4] {
        let start = index as usize * 4;
        [0, 1, 2, 3].map(|channel| self.data[start + channel])
    }

    /// Texture coordinates of a linear index.
    pub fn coords(index: u32) -> [u32; 2] {
        [index % ATLAS_WIDTH, index / ATLAS_WIDTH]
    }

    /// Data for `ATLAS_WIDTH` by [`TexelAtlas::height`] texels.
    pub fn data(&self) -> &[T] {
        &self.data
    }

    /// Rows in use. Zero when empty.
    pub fn height(&self) -> u32 {
        self.len.div_ceil(ATLAS_WIDTH)
    }

    /// Texels in use, without padding.
    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Checks if the data changed since the last [`TexelAtlas::mark_clean`].
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub fn mark_clean(&mut self) {
        self.dirty = false;
    }

    /// Drops all texels but keeps the memory. Offsets handed out earlier become invalid.
    pub fn reset(&mut self) {
        self.data.clear();
        self.len = 0;
        self.dirty = true;
    }
}
