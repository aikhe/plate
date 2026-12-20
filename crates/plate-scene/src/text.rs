use std::fmt;

use plate_math::Vec2;
use ttf_parser::{Face, GlyphId, OutlineBuilder};

use crate::{FillRule, PathBuilder, PathData};

/// Horizontal alignment of lines within a text block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TextAlign {
    #[default]
    Left = 0,
    Center = 1,
    Right = 2,
}

impl TextAlign {
    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Left,
            1 => Self::Center,
            2 => Self::Right,
            _ => return None,
        })
    }
}

/// Error returned when registering a malformed or unsupported font file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontError;

impl fmt::Display for FontError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid or unsupported TrueType/OpenType font data")
    }
}

impl std::error::Error for FontError {}

/// Validated TrueType/OpenType font stored in a [`Scene`](crate::Scene).
#[derive(Clone, Debug)]
pub struct FontData {
    bytes: Vec<u8>,
    units_per_em: f32,
    ascender: f32,
    descender: f32,
    line_gap: f32,
}

impl FontData {
    /// Parses and validates a TrueType or OpenType font file (face index 0).
    pub fn parse(bytes: Vec<u8>) -> Result<Self, FontError> {
        let face = Face::parse(&bytes, 0).map_err(|_| FontError)?;
        let upem = f32::from(face.units_per_em());
        if upem <= 0.0 {
            return Err(FontError);
        }
        let ascender = f32::from(face.ascender());
        let descender = f32::from(face.descender());
        let line_gap = f32::from(face.line_gap());
        Ok(Self {
            bytes,
            units_per_em: upem,
            ascender,
            descender,
            line_gap,
        })
    }

    fn face(&self) -> Option<Face<'_>> {
        Face::parse(&self.bytes, 0).ok()
    }
}

/// Parameters for laying out a [`Shape::Text`](crate::Shape::Text) run.
#[derive(Clone, Copy, Debug)]
pub struct TextLayout<'a> {
    pub text: &'a str,
    pub font_size: f32,
    pub line_height: f32,
    pub letter_spacing: f32,
    pub max_width: Option<f32>,
    pub align: TextAlign,
}

/// Positioned glyph ready to have its outline extracted.
struct PlacedGlyph {
    id: GlyphId,
    x: f32,
}

/// Lays out text in local Y-down coordinates with `(0, 0)` at the top-left of the text block, and
/// extracts every glyph's exact TrueType quadratic / OpenType cubic outline into one [`PathData`].
pub fn layout_text(font: &FontData, layout: TextLayout<'_>) -> PathData {
    if !layout.font_size.is_finite() || layout.font_size <= 0.0 || layout.text.is_empty() {
        return PathBuilder::new().build();
    }
    let Some(face) = font.face() else {
        return PathBuilder::new().build();
    };
    let scale = layout.font_size / font.units_per_em;
    let tracking = if layout.letter_spacing.is_finite() {
        layout.letter_spacing
    } else {
        0.0
    };
    let line_h = if layout.line_height.is_finite() && layout.line_height > 0.0 {
        layout.line_height
    } else {
        let natural = (font.ascender - font.descender + font.line_gap) * scale;
        if natural > 0.0 {
            natural
        } else {
            layout.font_size * 1.2
        }
    };
    let max_width = layout
        .max_width
        .filter(|width| width.is_finite() && *width > 0.0);

    let mut lines: Vec<(Vec<PlacedGlyph>, f32)> = Vec::new();
    for paragraph in layout.text.split('\n') {
        let paragraph = paragraph.strip_suffix('\r').unwrap_or(paragraph);
        if let Some(limit) = max_width {
            wrap_paragraph(&face, paragraph, scale, tracking, limit, &mut lines);
        } else {
            lines.push(shape_line(&face, paragraph, scale, tracking));
        }
    }

    let box_width = max_width.unwrap_or_else(|| {
        lines
            .iter()
            .fold(0.0_f32, |widest, (_, width)| widest.max(*width))
    });
    let baseline0 = font.ascender * scale;
    let mut builder = PathBuilder::new();
    for (row, (glyphs, line_width)) in lines.into_iter().enumerate() {
        let x0 = match layout.align {
            TextAlign::Left => 0.0,
            TextAlign::Center => (box_width - line_width) * 0.5,
            TextAlign::Right => box_width - line_width,
        };
        let baseline = baseline0 + row as f32 * line_h;
        for glyph in glyphs {
            let mut sink = GlyphOutline {
                builder: &mut builder,
                scale,
                ox: x0 + glyph.x,
                oy: baseline,
            };
            let _ = face.outline_glyph(glyph.id, &mut sink);
        }
    }
    builder.fill_rule(FillRule::NonZero).build()
}

fn shape_line(face: &Face<'_>, text: &str, scale: f32, tracking: f32) -> (Vec<PlacedGlyph>, f32) {
    let mut glyphs = Vec::with_capacity(text.len());
    let mut cursor = 0.0_f32;
    let mut prev: Option<GlyphId> = None;
    for ch in text.chars() {
        let gid = face.glyph_index(ch).unwrap_or(GlyphId(0));
        if let Some(prev_gid) = prev {
            cursor += kerning(face, prev_gid, gid) * scale + tracking;
        }
        glyphs.push(PlacedGlyph { id: gid, x: cursor });
        let advance = f32::from(face.glyph_hor_advance(gid).unwrap_or(0)) * scale;
        cursor += advance;
        prev = Some(gid);
    }
    (glyphs, cursor)
}

fn wrap_paragraph(
    face: &Face<'_>,
    paragraph: &str,
    scale: f32,
    tracking: f32,
    max_width: f32,
    out: &mut Vec<(Vec<PlacedGlyph>, f32)>,
) {
    if paragraph.is_empty() {
        out.push((Vec::new(), 0.0));
        return;
    }
    let mut current = String::new();
    for word in paragraph.split_inclusive(' ') {
        let trimmed = word.trim_end_matches(' ');
        let candidate = if current.is_empty() {
            trimmed.to_owned()
        } else {
            format!("{current}{trimmed}")
        };
        let (_, width) = shape_line(face, &candidate, scale, tracking);
        if width <= max_width || current.is_empty() {
            if width > max_width && current.is_empty() {
                // Single word longer than `max_width`: break by character.
                let mut piece = String::new();
                for ch in word.chars() {
                    let mut next = piece.clone();
                    next.push(ch);
                    let (_, w) = shape_line(face, &next, scale, tracking);
                    if w > max_width && !piece.is_empty() {
                        out.push(shape_line(
                            face,
                            piece.trim_end_matches(' '),
                            scale,
                            tracking,
                        ));
                        piece.clear();
                    }
                    piece.push(ch);
                }
                current = piece;
            } else {
                current.push_str(word);
            }
        } else {
            out.push(shape_line(
                face,
                current.trim_end_matches(' '),
                scale,
                tracking,
            ));
            current.clear();
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        out.push(shape_line(
            face,
            current.trim_end_matches(' '),
            scale,
            tracking,
        ));
    }
}

fn kerning(face: &Face<'_>, left: GlyphId, right: GlyphId) -> f32 {
    let Some(kern) = face.tables().kern else {
        return 0.0;
    };
    for subtable in kern.subtables {
        if subtable.horizontal && !subtable.variable {
            if let Some(value) = subtable.glyphs_kerning(left, right) {
                return f32::from(value);
            }
        }
    }
    0.0
}

struct GlyphOutline<'a> {
    builder: &'a mut PathBuilder,
    scale: f32,
    ox: f32,
    oy: f32,
}

impl GlyphOutline<'_> {
    fn pt(&self, x: f32, y: f32) -> Vec2 {
        Vec2::new(self.ox + x * self.scale, self.oy - y * self.scale)
    }
}

impl OutlineBuilder for GlyphOutline<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.builder.move_to(self.pt(x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.builder.line_to(self.pt(x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.builder.quad_to(self.pt(x1, y1), self.pt(x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.builder
            .cubic_to(self.pt(x1, y1), self.pt(x2, y2), self.pt(x, y));
    }

    fn close(&mut self) {
        self.builder.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Scene, SceneNode, Shape};
    use plate_math::Color;

    #[test]
    fn rejects_invalid_font_bytes() {
        let mut scene = Scene::new();
        assert_eq!(
            scene.register_font(1, b"not a font".to_vec()),
            Err(FontError)
        );
        assert!(!scene.has_font(1));
        assert!(!scene.remove_font(1));
    }

    #[test]
    fn text_align_roundtrips_codes() {
        assert_eq!(TextAlign::from_code(0), Some(TextAlign::Left));
        assert_eq!(TextAlign::from_code(1), Some(TextAlign::Center));
        assert_eq!(TextAlign::from_code(2), Some(TextAlign::Right));
        assert_eq!(TextAlign::from_code(3), None);
    }

    #[test]
    fn text_node_without_registered_font_is_empty_and_safe() {
        let mut scene = Scene::new();
        let id = scene.insert(SceneNode {
            fill: Some(Color::BLACK.into()),
            ..SceneNode::new(Shape::Text {
                font_id: 99,
                text: "Hello".to_owned(),
                font_size: 24.0,
                line_height: 0.0,
                letter_spacing: 0.0,
                max_width: None,
                align: TextAlign::Left,
            })
        });
        assert!(scene.text_path(id).is_none());
        assert!(scene.resolved(id).unwrap().bounds.is_empty());
        assert_eq!(scene.hit_test(Vec2::ZERO), None);
    }
}
