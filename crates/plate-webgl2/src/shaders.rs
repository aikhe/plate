/// Vertex and fragment source of one program.
pub struct ShaderSource {
    pub vertex: &'static str,
    pub fragment: &'static str,
}

/// Puts the version line first, where GLSL requires it, followed by each file.
macro_rules! glsl {
    ($($file:literal),+) => {
        concat!("#version 300 es\n", $(include_str!(concat!("shaders/", $file)), "\n"),+)
    };
}

pub const GRID: ShaderSource = ShaderSource {
    vertex: glsl!("grid.vert"),
    fragment: glsl!("grid.frag"),
};

/// Writes the area of a rotated or rounded frame to the stencil buffer.
pub const MASK: ShaderSource = ShaderSource {
    vertex: glsl!("view.glsl", "mask.vert"),
    fragment: glsl!("mask.frag"),
};

/// Frames, rectangles, and ellipses.
pub const SDF: ShaderSource = ShaderSource {
    vertex: glsl!("view.glsl", "sdf.vert"),
    fragment: glsl!("paint.glsl", "sdf.frag"),
};

/// Paths.
pub const SLUG: ShaderSource = ShaderSource {
    vertex: glsl!("view.glsl", "slug.vert"),
    fragment: glsl!("paint.glsl", "slug.frag"),
};

/// Images.
pub const IMAGE: ShaderSource = ShaderSource {
    vertex: glsl!("view.glsl", "image.vert"),
    fragment: glsl!("image.frag"),
};

/// Copies a layer to the screen, or a faded group to what is below it.
pub const BLIT: ShaderSource = ShaderSource {
    vertex: glsl!("blit.vert"),
    fragment: glsl!("blit.frag"),
};

/// Separable Gaussian blur, drop-shadow tinting, and spread dilation.
pub const BLUR: ShaderSource = ShaderSource {
    vertex: glsl!("blit.vert"),
    fragment: glsl!("blur.frag"),
};

/// W3C Compositing and Blending Level 1 for isolated groups with non-Normal blend modes.
pub const BLEND: ShaderSource = ShaderSource {
    vertex: glsl!("blit.vert"),
    fragment: glsl!("blend.frag"),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instance::{
        Attribute, ImageInstance, Instance, SdfInstance, SlugInstance, FLAG_CHECKERBOARD,
        FLAG_ELLIPSE, INFO_EVEN_ODD, INFO_PRESENT,
    };
    use plate_geometry::{ATLAS_WIDTH, GRADIENT_COLS, GRADIENT_WIDTH, THIN_RAYS, THIN_SIZE};
    use plate_math::{ROOT_FIRST, ROOT_SECOND};

    /// What follows `prefix` on every line starting with it.
    fn declarations<'a>(source: &'a str, prefix: &str) -> Vec<&'a str> {
        source
            .lines()
            .filter_map(|line| line.strip_prefix(prefix))
            .collect()
    }

    fn assert_attributes<T: Instance>(source: &str) {
        let declared = declarations(source, "layout(location = ");
        let expected: Vec<String> = T::ATTRIBUTES
            .iter()
            .enumerate()
            .map(|(location, attribute)| match attribute {
                Attribute::Float(size) => format!("{location}) in vec{size} "),
                Attribute::Uint(size) => format!("{location}) in uvec{size} "),
            })
            .collect();
        assert_eq!(declared.len(), expected.len());
        for (declared, expected) in declared.iter().zip(&expected) {
            assert!(declared.starts_with(expected), "{declared} vs {expected}");
        }
    }

    #[test]
    fn sources_are_complete() {
        for program in [GRID, MASK, SDF, SLUG, IMAGE, BLIT, BLUR, BLEND] {
            for source in [program.vertex, program.fragment] {
                assert!(source.starts_with("#version 300 es\n"));
                assert_eq!(source.matches("#version").count(), 1);
                assert_eq!(source.matches("void main()").count(), 1);
            }
        }
    }

    #[test]
    fn attributes_match_the_instance_layouts() {
        assert_attributes::<SdfInstance>(SDF.vertex);
        assert_attributes::<SlugInstance>(SLUG.vertex);
        assert_attributes::<ImageInstance>(IMAGE.vertex);
    }

    #[test]
    fn varyings_match_between_stages() {
        for (program, varying) in [
            (BLIT, "vec2 v_uv;"),
            (BLUR, "vec2 v_uv;"),
            (BLEND, "vec2 v_uv;"),
            (MASK, "vec2 v_local;"),
        ] {
            assert_eq!(declarations(program.vertex, "out "), [varying]);
            assert_eq!(declarations(program.fragment, "in "), [varying]);
        }
        for program in [SDF, SLUG, IMAGE] {
            for (output, input) in [("out ", "in "), ("flat out ", "flat in ")] {
                let written = declarations(program.vertex, output);
                assert!(!written.is_empty());
                assert_eq!(written, declarations(program.fragment, input));
            }
        }
    }

    #[test]
    fn constants_match_the_rust_side() {
        for constant in [
            format!("ATLAS_WIDTH = {ATLAS_WIDTH}u"),
            format!("ROOT_FIRST = {ROOT_FIRST:#06x}u"),
            format!("ROOT_SECOND = {ROOT_SECOND:#06x}u"),
            format!("INFO_EVEN_ODD = {INFO_EVEN_ODD:#x}u"),
            format!("INFO_PRESENT = {INFO_PRESENT:#x}u"),
            format!("THIN_SIZE = {THIN_SIZE:?}"),
            format!("THIN_RAYS = {THIN_RAYS}"),
        ] {
            assert!(SLUG.fragment.contains(&constant), "{constant}");
        }
        for constant in [
            format!("FLAG_ELLIPSE = {FLAG_ELLIPSE}u"),
            format!("FLAG_CHECKERBOARD = {FLAG_CHECKERBOARD}u"),
            format!("GRADIENT_COLS = {GRADIENT_COLS}u"),
            format!("* {}.0;", GRADIENT_WIDTH - 1),
        ] {
            assert!(SDF.fragment.contains(&constant), "{constant}");
        }
    }
}
