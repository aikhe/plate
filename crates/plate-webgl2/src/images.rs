use std::collections::HashMap;

use js_sys::{Error, Object};
use wasm_bindgen::{JsCast, JsValue};
use web_sys::{HtmlImageElement, WebGl2RenderingContext as Gl, WebGlTexture};

use crate::gl::RendererError;

/// Where the pixels of an image come from.
#[derive(Clone, Copy)]
pub enum ImagePixels<'a> {
    /// Straight RGBA, 8 bits per channel, rows from top to bottom.
    Rgba(&'a [u8]),
    /// Anything `texImage2D` takes, such as an image element, canvas, or `ImageBitmap`.
    Source(&'a Object),
}

/// Uploaded images by ID, premultiplied and with mipmaps.
#[derive(Default)]
pub struct ImageStore {
    textures: HashMap<u32, WebGlTexture>,
}

impl ImageStore {
    pub fn get(&self, id: u32) -> Option<&WebGlTexture> {
        self.textures.get(&id)
    }

    /// Adds or replaces an image. Uses the active texture unit.
    pub fn upload(
        &mut self,
        gl: &Gl,
        id: u32,
        [width, height]: [u32; 2],
        pixels: ImagePixels<'_>,
    ) -> Result<(), RendererError> {
        let texture = gl
            .create_texture()
            .ok_or(RendererError::Resource("texture"))?;
        gl.bind_texture(Gl::TEXTURE_2D, Some(&texture));
        for (parameter, value) in [
            // Without mipmaps, images that are zoomed out would flicker while the camera moves.
            (Gl::TEXTURE_MIN_FILTER, Gl::LINEAR_MIPMAP_LINEAR),
            (Gl::TEXTURE_MAG_FILTER, Gl::LINEAR),
            (Gl::TEXTURE_WRAP_S, Gl::CLAMP_TO_EDGE),
            (Gl::TEXTURE_WRAP_T, Gl::CLAMP_TO_EDGE),
        ] {
            gl.tex_parameteri(Gl::TEXTURE_2D, parameter, value as i32);
        }

        // Blending and filtering both need premultiplied colors. Other uploads must not get this.
        gl.pixel_storei(Gl::UNPACK_PREMULTIPLY_ALPHA_WEBGL, 1);
        let format = Gl::RGBA8 as i32;
        let result = match pixels {
            ImagePixels::Rgba(rgba) => gl
                .tex_image_2d_with_i32_and_i32_and_i32_and_format_and_type_and_opt_u8_array(
                    Gl::TEXTURE_2D,
                    0,
                    format,
                    width as i32,
                    height as i32,
                    0,
                    Gl::RGBA,
                    Gl::UNSIGNED_BYTE,
                    Some(rgba),
                ),
            ImagePixels::Source(source) => gl.tex_image_2d_with_u32_and_u32_and_html_image_element(
                Gl::TEXTURE_2D,
                0,
                format,
                Gl::RGBA,
                Gl::UNSIGNED_BYTE,
                // The browser picks the overload, so the static type does not matter.
                source.unchecked_ref::<HtmlImageElement>(),
            ),
        };
        gl.pixel_storei(Gl::UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
        if let Err(error) = result {
            gl.delete_texture(Some(&texture));
            return Err(RendererError::Image(describe(&error)));
        }
        gl.generate_mipmap(Gl::TEXTURE_2D);
        if let Some(earlier) = self.textures.insert(id, texture) {
            gl.delete_texture(Some(&earlier));
        }
        Ok(())
    }

    /// Returns whether the image existed.
    pub fn remove(&mut self, gl: &Gl, id: u32) -> bool {
        let texture = self.textures.remove(&id);
        gl.delete_texture(texture.as_ref());
        texture.is_some()
    }

    pub fn delete(&self, gl: &Gl) {
        for texture in self.textures.values() {
            gl.delete_texture(Some(texture));
        }
    }
}

/// Checks what the browser would only report as a blank texture.
pub fn check_image(
    size: [u32; 2],
    pixels: ImagePixels<'_>,
    max_size: u32,
) -> Result<(), RendererError> {
    let [width, height] = size;
    if size.iter().any(|side| !(1..=max_size).contains(side)) {
        return Err(RendererError::Image(format!(
            "{width}x{height} is not between 1 and {max_size} pixels on each side"
        )));
    }
    let expected = u64::from(width) * u64::from(height) * 4;
    match pixels {
        ImagePixels::Rgba(rgba) if rgba.len() as u64 != expected => {
            Err(RendererError::Image(format!(
                "{width}x{height} needs {expected} bytes, got {}",
                rgba.len()
            )))
        }
        _ => Ok(()),
    }
}

/// Message of a JS exception, such as the one for images from other origins.
fn describe(error: &JsValue) -> String {
    error.dyn_ref::<Error>().map_or_else(
        || "the browser rejected it".to_owned(),
        |error| error.message().into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_sizes_that_do_not_match() {
        let check = |size, bytes: usize| check_image(size, ImagePixels::Rgba(&vec![0; bytes]), 64);
        assert_eq!(check([2, 3], 24), Ok(()));
        for (size, bytes) in [([2, 3], 23), ([0, 3], 0), ([65, 1], 260)] {
            assert!(check(size, bytes).is_err(), "{size:?}");
        }
    }
}
