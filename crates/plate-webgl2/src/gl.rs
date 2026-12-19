use std::fmt;
use std::marker::PhantomData;

use js_sys::{Float32Array, Object, Uint32Array, Uint8Array};
use wasm_bindgen::JsValue;
use web_sys::{
    WebGl2RenderingContext as Gl, WebGlBuffer, WebGlProgram, WebGlTexture, WebGlUniformLocation,
    WebGlVertexArrayObject,
};

use crate::instance::{Attribute, Instance};
use crate::shaders::ShaderSource;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RendererError {
    /// The browser gave no WebGL2 context, or the canvas already has another kind.
    Unsupported,
    /// A shader failed to compile or link, with the driver's message.
    Shader(String),
    /// The browser refused to create this kind of object. Usually means the context was lost.
    Resource(&'static str),
    /// An image cannot be uploaded, with the reason.
    Image(String),
    /// There is no memory to read this many pixels, as width and height.
    ReadSize([u32; 2]),
}

impl fmt::Display for RendererError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported => f.write_str("WebGL2 is not available on this canvas"),
            Self::Shader(message) => write!(f, "shader error: {message}"),
            Self::Resource(kind) => write!(f, "could not create a WebGL {kind}"),
            Self::Image(reason) => write!(f, "could not upload the image: {reason}"),
            Self::ReadSize([width, height]) => {
                write!(f, "{width}x{height} pixels are too many to read at once")
            }
        }
    }
}

impl std::error::Error for RendererError {}

/// Linked program with the uniforms every view-dependent shader has.
pub struct Program {
    pub handle: WebGlProgram,
    pub camera: Option<WebGlUniformLocation>,
    pub viewport: Option<WebGlUniformLocation>,
}

impl Program {
    pub fn new(gl: &Gl, source: &ShaderSource) -> Result<Self, RendererError> {
        let handle = gl
            .create_program()
            .ok_or(RendererError::Resource("program"))?;
        for (stage, source) in [
            (Gl::VERTEX_SHADER, source.vertex),
            (Gl::FRAGMENT_SHADER, source.fragment),
        ] {
            let shader = gl
                .create_shader(stage)
                .ok_or(RendererError::Resource("shader"))?;
            gl.shader_source(&shader, source);
            gl.compile_shader(&shader);
            let compiled = gl.get_shader_parameter(&shader, Gl::COMPILE_STATUS);
            if !compiled.is_truthy() {
                let log = gl.get_shader_info_log(&shader).unwrap_or_default();
                return Err(RendererError::Shader(log));
            }
            gl.attach_shader(&handle, &shader);
            // Stays alive until the program goes away.
            gl.delete_shader(Some(&shader));
        }
        gl.link_program(&handle);
        let linked = gl.get_program_parameter(&handle, Gl::LINK_STATUS);
        if !linked.is_truthy() {
            let log = gl.get_program_info_log(&handle).unwrap_or_default();
            return Err(RendererError::Shader(log));
        }
        Ok(Self {
            camera: gl.get_uniform_location(&handle, "u_camera"),
            viewport: gl.get_uniform_location(&handle, "u_viewport"),
            handle,
        })
    }

    pub fn uniform(&self, gl: &Gl, name: &str) -> Option<WebGlUniformLocation> {
        gl.get_uniform_location(&self.handle, name)
    }

    /// Points samplers at texture units. Leaves the program in use.
    pub fn set_samplers(&self, gl: &Gl, samplers: &[(&str, u32)]) {
        gl.use_program(Some(&self.handle));
        for (name, unit) in samplers {
            gl.uniform1i(self.uniform(gl, name).as_ref(), *unit as i32);
        }
    }
}

/// Buffer of instances with the vertex layout to read them.
pub struct InstanceBuffer<T> {
    buffer: WebGlBuffer,
    layout: WebGlVertexArrayObject,
    instance: PhantomData<T>,
}

impl<T: Instance> InstanceBuffer<T> {
    pub fn new(gl: &Gl) -> Result<Self, RendererError> {
        let buffer = gl
            .create_buffer()
            .ok_or(RendererError::Resource("buffer"))?;
        let layout = create_layout(gl)?;
        gl.bind_vertex_array(Some(&layout));
        for location in 0..T::ATTRIBUTES.len() as u32 {
            gl.enable_vertex_attrib_array(location);
            gl.vertex_attrib_divisor(location, 1);
        }
        gl.bind_vertex_array(None);
        Ok(Self {
            buffer,
            layout,
            instance: PhantomData,
        })
    }

    pub fn upload(&self, gl: &Gl, instances: &[T]) {
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&self.buffer));
        gl.buffer_data_with_u8_array(Gl::ARRAY_BUFFER, T::as_bytes(instances), Gl::DYNAMIC_DRAW);
    }

    /// Binds the layout so that drawing starts at instance `first`. WebGL2 has no base instance,
    /// so the attribute pointers move instead.
    pub fn bind(&self, gl: &Gl, first: usize) {
        let stride = std::mem::size_of::<T>() as i32;
        let mut offset = first as i32 * stride;
        gl.bind_vertex_array(Some(&self.layout));
        gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&self.buffer));
        for (location, attribute) in (0u32..).zip(T::ATTRIBUTES) {
            match *attribute {
                Attribute::Float(size) => gl.vertex_attrib_pointer_with_i32(
                    location,
                    size,
                    Gl::FLOAT,
                    false,
                    stride,
                    offset,
                ),
                Attribute::Uint(size) => gl.vertex_attrib_i_pointer_with_i32(
                    location,
                    size,
                    Gl::UNSIGNED_INT,
                    stride,
                    offset,
                ),
            }
            offset += attribute.components() * 4;
        }
    }

    pub fn delete(&self, gl: &Gl) {
        gl.delete_buffer(Some(&self.buffer));
        gl.delete_vertex_array(Some(&self.layout));
    }
}

pub fn create_layout(gl: &Gl) -> Result<WebGlVertexArrayObject, RendererError> {
    gl.create_vertex_array()
        .ok_or(RendererError::Resource("vertex array"))
}

/// Channel type of a 4-channel data texture.
pub trait Channel: Copy {
    const INTERNAL_FORMAT: u32;
    const FORMAT: u32;
    const TYPE: u32;

    /// Views WASM memory as a JS array.
    ///
    /// # Safety
    /// Memory must not grow while the view is in use, so nothing may allocate until then.
    unsafe fn view(data: &[Self]) -> Object;
}

impl Channel for f32 {
    const INTERNAL_FORMAT: u32 = Gl::RGBA32F;
    const FORMAT: u32 = Gl::RGBA;
    const TYPE: u32 = Gl::FLOAT;

    unsafe fn view(data: &[Self]) -> Object {
        Float32Array::view(data).into()
    }
}

impl Channel for u32 {
    const INTERNAL_FORMAT: u32 = Gl::RGBA32UI;
    const FORMAT: u32 = Gl::RGBA_INTEGER;
    const TYPE: u32 = Gl::UNSIGNED_INT;

    unsafe fn view(data: &[Self]) -> Object {
        Uint32Array::view(data).into()
    }
}

impl Channel for u8 {
    const INTERNAL_FORMAT: u32 = Gl::RGBA8;
    const FORMAT: u32 = Gl::RGBA;
    const TYPE: u32 = Gl::UNSIGNED_BYTE;

    unsafe fn view(data: &[Self]) -> Object {
        Uint8Array::view(data).into()
    }
}

/// GPU copy of an append-only atlas. Uploads only the rows that can have changed.
pub struct DataTexture<T> {
    texture: WebGlTexture,
    width: u32,
    capacity: u32,
    /// Rows uploaded so far, and the epoch they belong to.
    rows: u32,
    epoch: u32,
    channel: PhantomData<T>,
}

impl<T: Channel> DataTexture<T> {
    pub fn new(gl: &Gl, width: u32) -> Result<Self, RendererError> {
        let texture = gl
            .create_texture()
            .ok_or(RendererError::Resource("texture"))?;
        gl.bind_texture(Gl::TEXTURE_2D, Some(&texture));
        for (parameter, value) in [
            (Gl::TEXTURE_MIN_FILTER, Gl::NEAREST),
            (Gl::TEXTURE_MAG_FILTER, Gl::NEAREST),
            (Gl::TEXTURE_WRAP_S, Gl::CLAMP_TO_EDGE),
            (Gl::TEXTURE_WRAP_T, Gl::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameteri(Gl::TEXTURE_2D, parameter, value as i32);
        }
        let mut texture = Self {
            texture,
            width,
            capacity: 0,
            rows: 0,
            epoch: 0,
            channel: PhantomData,
        };
        // Sampling a texture without storage is an error, even if no shader reads the result.
        texture
            .reserve(gl, 1)
            .map_err(|_| RendererError::Resource("texture"))?;
        Ok(texture)
    }

    /// Binds to a texture unit and uploads new rows. Returns whether anything was uploaded.
    pub fn sync(
        &mut self,
        gl: &Gl,
        unit: u32,
        data: &[T],
        dirty: bool,
        epoch: u32,
        max_rows: u32,
    ) -> Result<bool, JsValue> {
        gl.active_texture(Gl::TEXTURE0 + unit);
        gl.bind_texture(Gl::TEXTURE_2D, Some(&self.texture));

        let row_len = self.width as usize * 4;
        let rows = ((data.len() / row_len) as u32).min(max_rows);
        if self.epoch != epoch {
            self.epoch = epoch;
            self.rows = 0;
        }
        if rows == 0 || !dirty && rows == self.rows {
            return Ok(false);
        }
        if rows > self.capacity {
            self.reserve(gl, rows.next_power_of_two().min(max_rows))?;
        }
        // The last uploaded row may have been filled up since.
        let first = self.rows.saturating_sub(1).min(rows - 1);
        let changed = &data[first as usize * row_len..rows as usize * row_len];
        // SAFETY: the view is dropped before anything else can allocate.
        let view = unsafe { T::view(changed) };
        gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_opt_array_buffer_view(
            Gl::TEXTURE_2D,
            0,
            0,
            first as i32,
            self.width as i32,
            (rows - first) as i32,
            T::FORMAT,
            T::TYPE,
            Some(&view),
        )?;
        self.rows = rows;
        Ok(true)
    }

    pub fn delete(&self, gl: &Gl) {
        gl.delete_texture(Some(&self.texture));
    }

    /// Allocates storage for the bound texture, dropping its content.
    fn reserve(&mut self, gl: &Gl, rows: u32) -> Result<(), JsValue> {
        self.capacity = rows;
        self.rows = 0;
        gl.tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_array_buffer_view(
            Gl::TEXTURE_2D,
            0,
            T::INTERNAL_FORMAT as i32,
            self.width as i32,
            rows as i32,
            0,
            T::FORMAT,
            T::TYPE,
            None,
        )
    }
}
