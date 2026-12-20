//! Binary command format for `PlateWasmEngine.apply_commands(ops, floats)`.
//!
//! A batch is two streams read side by side, so JS can fill plain typed arrays and change any
//! number of nodes in one WASM call:
//!
//! - `ops: Uint8Array` holds a record per command. Integers are little-endian. Every record size is
//!   a multiple of 4, so a `Uint32Array` or `DataView` over the same buffer works too.
//! - `floats: Float32Array` holds the numbers each record consumes, in command order.
//!
//! Commands run in order. The whole batch is checked first: if anything is malformed, nothing is
//! applied and the call throws.
//!
//! # Opcodes
//!
//! | Code | Command         | Record bytes          | Floats                                     |
//! |------|-----------------|-----------------------|--------------------------------------------|
//! | 1    | `UpsertFrame`   | 28                    | common, `width, height, r, g, b, a, tl, tr, br, bl`, paints |
//! | 2    | `UpsertRect`    | 28                    | common, `width, height, tl, tr, br, bl`, paints |
//! | 3    | `UpsertEllipse` | 28                    | common, `rx, ry`, paints                   |
//! | 4    | `UpsertPath`    | 32 + padded commands  | common, coordinates, paints                |
//! | 5    | `SetTransform`  | 12                    | `a, b, c, d, tx, ty`                       |
//! | 6    | `Remove`        | 12                    | none                                       |
//! | 7    | `Clear`         | 4                     | none                                       |
//! | 8    | `UpsertImage`   | 32                    | common, `width, height, u0, v0, u1, v1`     |
//! | 9    | `UpsertGroup`   | 28 (+ clip commands)  | common (+ clip coordinates)                |
//! | 10   | `UpsertText`    | 36 + padded UTF-8     | common, `font_size, line_height, letter_spacing, max_width, align`, paints |
//!
//! # Upsert records
//!
//! ```text
//! offset  type  field
//! 0       u8    opcode
//! 1       u8    flags
//! 2       u16   fill_len      floats in the fill, 0 for no fill
//! 4       u16   stroke_len    floats in the stroke, 0 for no stroke
//! 6       u8    blend_mode    0 normal .. 15 luminosity
//! 7       u8    effects_len   floats in effects, 0 for no effects
//! 8       i32   z_order
//! 12      u32   id            low 32 bits
//! 16      u32   id            high bits
//! 20      u32   parent        low 32 bits, 0 for no parent
//! 24      u32   parent        high bits
//! 28      u32   image_id      images only
//! 28      u32   command_count paths only
//! 32      u8[]  commands      paths only, zero-padded to a multiple of 4
//! ```
//!
//! Images and groups have no paints, so their `fill_len` and `stroke_len` are 0. Image IDs are a
//! namespace of their own, and any `u32` will do.
//!
//! IDs are positive and at most `Number.MAX_SAFE_INTEGER`. An upsert replaces the whole node, so
//! always send every field. Colors are straight (not premultiplied) RGBA from 0 to 1.
//!
//! Flags:
//!
//! | Bit | Applies to | Meaning                                               |
//! |-----|------------|-------------------------------------------------------|
//! | 1   | all        | visible                                               |
//! | 2   | frame/group | clips its children (groups follow with path commands & coordinates) |
//! | 4   | frame      | shows a transparency checkerboard                     |
//! | 8   | frame      | has a background. Without it, `r, g, b, a` is ignored |
//! | 16  | path/group | fills (or clips) with the even-odd rule instead of nonzero |
//! | 32  | image      | keeps pixels crisp instead of smoothing them          |
//!
//! Floats, in this order:
//!
//! 1. Common: `a, b, c, d, tx, ty, opacity`. The transform is in SVG `matrix()` order.
//! 2. Shape: see the opcode table. Rects, frames, and images start at `(0, 0)`. Ellipses
//!    are centered there.
//! 3. Fill: `fill_len` floats, a paint.
//! 4. Stroke: `stroke_len` floats, a stroke.
//!
//! # Path commands
//!
//! | Code | Command | Coordinates              |
//! |------|---------|--------------------------|
//! | 0    | Move    | `x, y`                   |
//! | 1    | Line    | `x, y`                   |
//! | 2    | Quad    | `cx, cy, x, y`           |
//! | 3    | Cubic   | `c1x, c1y, c2x, c2y, x, y` |
//! | 4    | Close   | none                     |
//!
//! # Paints
//!
//! The first float is the kind. Gradient coordinates are relative to the shape's bounds, which span
//! 0 to 1, like SVG `objectBoundingBox`. The number of stops follows from the paint's length.
//!
//! ```text
//! solid   0, r, g, b, a
//! linear  1, x1, y1, x2, y2,          a, b, c, d, tx, ty, then per stop: offset, r, g, b, a
//! radial  2, cx, cy, fx, fy, radius,  a, b, c, d, tx, ty, then per stop: offset, r, g, b, a
//! ```
//!
//! `fx, fy` is the focal point. Repeat the center when there is none.
//!
//! # Strokes
//!
//! ```text
//! width, position, join, cap, miter_limit, dash_offset, dash_count, then that many dashes, then a paint
//! ```
//!
//! - `position`: 0 center, 1 inside, 2 outside
//! - `join`: 0 miter, 1 round, 2 bevel
//! - `cap`: 0 butt, 1 round, 2 square
//! - dashes: lengths of dashes and the gaps after them, like SVG `stroke-dasharray`. A `dash_count`
//!   of 0 is a solid stroke.
//!
//! The single-node methods of the engine take the same `flags`, shape floats (`geometry`), path
//! commands, paints, and strokes as separate arrays. An empty array means no fill or stroke.

use std::fmt;

use plate_math::{Affine2D, Color, Vec2};
use plate_scene::{
    BlendMode, Effect, FillRule, GradientStop, LinearGradient, NodeId, Paint, PathBuilder,
    PathData, RadialGradient, SceneNode, Shape, Stroke, StrokeCap, StrokeJoin, StrokePosition,
    TextAlign,
};

pub const OP_UPSERT_FRAME: u8 = 1;
pub const OP_UPSERT_RECT: u8 = 2;
pub const OP_UPSERT_ELLIPSE: u8 = 3;
pub const OP_UPSERT_PATH: u8 = 4;
pub const OP_SET_TRANSFORM: u8 = 5;
pub const OP_REMOVE: u8 = 6;
pub const OP_CLEAR: u8 = 7;
pub const OP_UPSERT_IMAGE: u8 = 8;
pub const OP_UPSERT_GROUP: u8 = 9;
pub const OP_UPSERT_TEXT: u8 = 10;

pub const FLAG_VISIBLE: u8 = 1;
pub const FLAG_CLIP: u8 = 2;
pub const FLAG_CHECKERBOARD: u8 = 4;
pub const FLAG_BACKGROUND: u8 = 8;
pub const FLAG_EVEN_ODD: u8 = 16;
pub const FLAG_PIXELATED: u8 = 32;

/// Largest integer a JS number holds exactly.
const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

#[derive(Clone, Debug, PartialEq)]
// Nearly every command is an upsert, so boxing the node would only add allocations.
#[allow(clippy::large_enum_variant)]
pub enum Command {
    Upsert(NodeId, SceneNode),
    SetTransform(NodeId, Affine2D),
    Remove(NodeId),
    Clear,
}

/// What is wrong with some input from JS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputError {
    Opcode(u8),
    EndOfOps,
    EndOfFloats,
    UnusedFloats,
    Id,
    Transform,
    Geometry,
    PathCommand(u8),
    PathCoordinates,
    Paint,
    Stroke,
    BlendMode(u8),
    Effect,
    Text,
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Opcode(code) => write!(f, "unknown opcode {code}"),
            Self::EndOfOps => f.write_str("ops end in the middle of a command"),
            Self::EndOfFloats => f.write_str("not enough floats for the command"),
            Self::UnusedFloats => f.write_str("floats are left over after the last command"),
            Self::Id => f.write_str("node IDs must be integers from 1 to 2^53 - 1"),
            Self::Transform => f.write_str("transforms need 6 numbers: a, b, c, d, tx, ty"),
            Self::Geometry => f.write_str("wrong number of geometry values for this shape"),
            Self::PathCommand(code) => write!(f, "unknown path command {code}"),
            Self::PathCoordinates => f.write_str("path coordinates do not match its commands"),
            Self::Paint => f.write_str("malformed paint"),
            Self::Stroke => f.write_str("malformed stroke"),
            Self::BlendMode(code) => write!(f, "unknown blend mode {code}"),
            Self::Effect => f.write_str("malformed effect"),
            Self::Text => f.write_str("malformed text payload"),
        }
    }
}

/// An [`InputError`] and the byte offset in `ops` of the command that caused it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandError {
    pub offset: usize,
    pub error: InputError,
}

impl fmt::Display for CommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "command at byte {}: {}", self.offset, self.error)
    }
}

/// Decodes a whole batch, or nothing at all.
pub fn decode_commands(ops: &[u8], floats: &[f32]) -> Result<Vec<Command>, CommandError> {
    let mut reader = Reader { ops, floats };
    let mut commands = Vec::new();
    loop {
        let offset = ops.len() - reader.ops.len();
        let fail = |error| CommandError { offset, error };
        if reader.ops.is_empty() {
            return if reader.floats.is_empty() {
                Ok(commands)
            } else {
                Err(fail(InputError::UnusedFloats))
            };
        }
        commands.push(reader.command().map_err(fail)?);
    }
}

/// Everything but the shape of a node.
pub struct NodeInput<'a> {
    pub parent: Option<NodeId>,
    pub z_order: i32,
    pub flags: u8,
    pub opacity: f32,
    pub transform: &'a [f32],
    pub fill: &'a [f32],
    pub stroke: &'a [f32],
}

impl NodeInput<'_> {
    pub fn decode(&self, shape: Shape) -> Result<SceneNode, InputError> {
        Ok(SceneNode {
            parent: self.parent,
            z_order: self.z_order,
            transform: decode_transform(self.transform)?,
            visible: self.flags & FLAG_VISIBLE != 0,
            opacity: self.opacity,
            fill: decode_paint(self.fill)?,
            stroke: decode_stroke(self.stroke)?,
            ..SceneNode::new(shape)
        })
    }
}

pub fn decode_id(id: u64) -> Result<NodeId, InputError> {
    if (1..=MAX_SAFE_INTEGER).contains(&id) {
        Ok(NodeId(id))
    } else {
        Err(InputError::Id)
    }
}

/// Like [`decode_id`], but zero means there is no parent.
pub fn decode_parent(id: u64) -> Result<Option<NodeId>, InputError> {
    if id == 0 {
        Ok(None)
    } else {
        decode_id(id).map(Some)
    }
}

pub fn decode_transform(floats: &[f32]) -> Result<Affine2D, InputError> {
    let [a, b, c, d, tx, ty] = *floats else {
        return Err(InputError::Transform);
    };
    Ok(Affine2D::new(a, b, c, d, tx, ty))
}

pub fn decode_frame(geometry: &[f32], flags: u8) -> Result<Shape, InputError> {
    let [width, height, r, g, b, a, radii @ ..] = geometry else {
        return Err(InputError::Geometry);
    };
    Ok(Shape::Frame {
        width: *width,
        height: *height,
        radii: radii.try_into().map_err(|_| InputError::Geometry)?,
        background: (flags & FLAG_BACKGROUND != 0).then(|| Color::new(*r, *g, *b, *a)),
        clip: flags & FLAG_CLIP != 0,
        show_checkerboard: flags & FLAG_CHECKERBOARD != 0,
    })
}

pub fn decode_rect(geometry: &[f32]) -> Result<Shape, InputError> {
    let [width, height, radii @ ..] = geometry else {
        return Err(InputError::Geometry);
    };
    Ok(Shape::Rect {
        width: *width,
        height: *height,
        radii: radii.try_into().map_err(|_| InputError::Geometry)?,
    })
}

pub fn decode_ellipse(geometry: &[f32]) -> Result<Shape, InputError> {
    let [rx, ry] = *geometry else {
        return Err(InputError::Geometry);
    };
    Ok(Shape::Ellipse { rx, ry })
}

pub fn decode_image(image_id: u32, geometry: &[f32], flags: u8) -> Result<Shape, InputError> {
    let [width, height, uv @ ..] = geometry else {
        return Err(InputError::Geometry);
    };
    Ok(Shape::Image {
        image_id,
        width: *width,
        height: *height,
        uv: uv.try_into().map_err(|_| InputError::Geometry)?,
        pixelated: flags & FLAG_PIXELATED != 0,
    })
}

pub fn decode_path_data(
    commands: &[u8],
    coordinates: &[f32],
    flags: u8,
) -> Result<PathData, InputError> {
    if coordinates.len() != count_coordinates(commands)? {
        return Err(InputError::PathCoordinates);
    }
    let mut points = coordinates
        .as_chunks::<2>()
        .0
        .iter()
        .map(|point| Vec2::new(point[0], point[1]));
    let mut next = || points.next().ok_or(InputError::PathCoordinates);

    let mut builder = PathBuilder::new();
    for command in commands {
        match command {
            0 => builder.move_to(next()?),
            1 => builder.line_to(next()?),
            2 => builder.quad_to(next()?, next()?),
            3 => builder.cubic_to(next()?, next()?, next()?),
            _ => builder.close(),
        };
    }
    let fill_rule = if flags & FLAG_EVEN_ODD != 0 {
        FillRule::EvenOdd
    } else {
        FillRule::NonZero
    };
    Ok(builder.fill_rule(fill_rule).build())
}

pub fn decode_path(commands: &[u8], coordinates: &[f32], flags: u8) -> Result<Shape, InputError> {
    decode_path_data(commands, coordinates, flags).map(Shape::Path)
}

pub fn decode_text(font_id: u32, utf8: &[u8], geometry: &[f32]) -> Result<Shape, InputError> {
    let text = std::str::from_utf8(utf8)
        .map_err(|_| InputError::Text)?
        .to_owned();
    let [font_size, line_height, letter_spacing, max_width, align_code] = *geometry else {
        return Err(InputError::Geometry);
    };
    let align = decode_choice(align_code)
        .and_then(TextAlign::from_code)
        .ok_or(InputError::Text)?;
    Ok(Shape::Text {
        font_id,
        text,
        font_size,
        line_height,
        letter_spacing,
        max_width: (max_width.is_finite() && max_width > 0.0).then_some(max_width),
        align,
    })
}

/// Floats a list of path commands consumes.
fn count_coordinates(commands: &[u8]) -> Result<usize, InputError> {
    commands
        .iter()
        .map(|command| match command {
            0 | 1 => Ok(2),
            2 => Ok(4),
            3 => Ok(6),
            4 => Ok(0),
            _ => Err(InputError::PathCommand(*command)),
        })
        .sum()
}

pub fn decode_paint(floats: &[f32]) -> Result<Option<Paint>, InputError> {
    let Some((kind, rest)) = floats.split_first() else {
        return Ok(None);
    };
    let paint = match (decode_choice(*kind), rest) {
        (Some(0), [r, g, b, a]) => Paint::Solid(Color::new(*r, *g, *b, *a)),
        (Some(1), [x1, y1, x2, y2, rest @ ..]) => {
            let (transform, stops) = decode_gradient(rest)?;
            Paint::LinearGradient(LinearGradient {
                start: Vec2::new(*x1, *y1),
                end: Vec2::new(*x2, *y2),
                stops,
                transform,
            })
        }
        (Some(2), [cx, cy, fx, fy, radius, rest @ ..]) => {
            let (transform, stops) = decode_gradient(rest)?;
            Paint::RadialGradient(RadialGradient {
                center: Vec2::new(*cx, *cy),
                focal: Vec2::new(*fx, *fy),
                radius: *radius,
                stops,
                transform,
            })
        }
        _ => return Err(InputError::Paint),
    };
    Ok(Some(paint))
}

/// Transform and stops, which end every gradient.
fn decode_gradient(floats: &[f32]) -> Result<(Affine2D, Vec<GradientStop>), InputError> {
    let (transform, stops) = floats.split_at_checked(6).ok_or(InputError::Paint)?;
    let stops = stops.chunks(5).map(|stop| match *stop {
        [position, r, g, b, a] => Ok(GradientStop {
            position,
            color: Color::new(r, g, b, a),
        }),
        _ => Err(InputError::Paint),
    });
    Ok((
        decode_transform(transform)?,
        stops.collect::<Result<_, _>>()?,
    ))
}

pub fn decode_stroke(floats: &[f32]) -> Result<Option<Stroke>, InputError> {
    if floats.is_empty() {
        return Ok(None);
    }
    let [width, position, join, cap, miter_limit, dash_offset, dash_count, rest @ ..] = floats
    else {
        return Err(InputError::Stroke);
    };
    let is_count = dash_count.fract() == 0.0 && *dash_count >= 0.0;
    let (dash_array, paint) = is_count
        .then(|| rest.split_at_checked(*dash_count as usize))
        .flatten()
        .ok_or(InputError::Stroke)?;
    Ok(Some(Stroke {
        paint: decode_paint(paint)?.ok_or(InputError::Stroke)?,
        width: *width,
        position: match decode_choice(*position) {
            Some(0) => StrokePosition::Center,
            Some(1) => StrokePosition::Inside,
            Some(2) => StrokePosition::Outside,
            _ => return Err(InputError::Stroke),
        },
        join: match decode_choice(*join) {
            Some(0) => StrokeJoin::Miter,
            Some(1) => StrokeJoin::Round,
            Some(2) => StrokeJoin::Bevel,
            _ => return Err(InputError::Stroke),
        },
        cap: match decode_choice(*cap) {
            Some(0) => StrokeCap::Butt,
            Some(1) => StrokeCap::Round,
            Some(2) => StrokeCap::Square,
            _ => return Err(InputError::Stroke),
        },
        miter_limit: *miter_limit,
        dash_array: dash_array.to_vec(),
        dash_offset: *dash_offset,
    }))
}

/// Reads a small integer code stored as a float.
fn decode_choice(value: f32) -> Option<u8> {
    (0..=2u8).find(|code| f32::from(*code) == value)
}

pub fn decode_effects(mut floats: &[f32]) -> Result<Vec<Effect>, InputError> {
    let mut effects = Vec::new();
    while let Some((kind, rest)) = floats.split_first() {
        match decode_choice(*kind) {
            Some(0) => {
                let [radius, tail @ ..] = rest else {
                    return Err(InputError::Effect);
                };
                effects.push(Effect::LayerBlur { radius: *radius });
                floats = tail;
            }
            Some(1) => {
                let [dx, dy, blur, spread, r, g, b, a, tail @ ..] = rest else {
                    return Err(InputError::Effect);
                };
                effects.push(Effect::DropShadow {
                    dx: *dx,
                    dy: *dy,
                    blur: *blur,
                    spread: *spread,
                    color: Color::new(*r, *g, *b, *a),
                });
                floats = tail;
            }
            _ => return Err(InputError::Effect),
        }
    }
    Ok(effects)
}

/// What is left of both streams.
struct Reader<'a> {
    ops: &'a [u8],
    floats: &'a [f32],
}

impl<'a> Reader<'a> {
    fn command(&mut self) -> Result<Command, InputError> {
        let [opcode, flags, fill_len @ ..] = self.bytes::<4>()?;
        Ok(match opcode {
            OP_UPSERT_FRAME | OP_UPSERT_RECT | OP_UPSERT_ELLIPSE | OP_UPSERT_PATH
            | OP_UPSERT_IMAGE | OP_UPSERT_GROUP | OP_UPSERT_TEXT => {
                self.upsert(opcode, flags, u16::from_le_bytes(fill_len).into())?
            }
            OP_SET_TRANSFORM => Command::SetTransform(
                decode_id(self.u64()?)?,
                decode_transform(self.take_floats(6)?)?,
            ),
            OP_REMOVE => Command::Remove(decode_id(self.u64()?)?),
            OP_CLEAR => Command::Clear,
            _ => return Err(InputError::Opcode(opcode)),
        })
    }

    fn upsert(&mut self, opcode: u8, flags: u8, fill_len: usize) -> Result<Command, InputError> {
        let [low, high, blend_code, effects_len] = self.bytes::<4>()?;
        let stroke_len = u16::from_le_bytes([low, high]).into();
        let blend_mode =
            BlendMode::from_code(blend_code).ok_or(InputError::BlendMode(blend_code))?;
        let z_order = i32::from_le_bytes(self.bytes()?);
        let id = decode_id(self.u64()?)?;
        let parent = decode_parent(self.u64()?)?;

        let transform = self.take_floats(6)?;
        let opacity = self.take_floats(1)?[0];
        let mut clip_path = None;
        let shape = match opcode {
            OP_UPSERT_FRAME => decode_frame(self.take_floats(10)?, flags)?,
            OP_UPSERT_RECT => decode_rect(self.take_floats(6)?)?,
            OP_UPSERT_ELLIPSE => decode_ellipse(self.take_floats(2)?)?,
            OP_UPSERT_IMAGE => {
                let image_id = u32::from_le_bytes(self.bytes()?);
                decode_image(image_id, self.take_floats(6)?, flags)?
            }
            OP_UPSERT_GROUP => {
                if flags & FLAG_CLIP != 0 {
                    let count = u32::from_le_bytes(self.bytes()?) as usize;
                    let padded = count.checked_next_multiple_of(4);
                    let commands = &self.take_ops(padded.ok_or(InputError::EndOfOps)?)?[..count];
                    let coordinates = self.take_floats(count_coordinates(commands)?)?;
                    clip_path = Some(decode_path_data(commands, coordinates, flags)?);
                }
                Shape::Group
            }
            OP_UPSERT_TEXT => {
                let font_id = u32::from_le_bytes(self.bytes()?);
                let byte_len = u32::from_le_bytes(self.bytes()?) as usize;
                let padded = byte_len.checked_next_multiple_of(4);
                let utf8 = &self.take_ops(padded.ok_or(InputError::EndOfOps)?)?[..byte_len];
                decode_text(font_id, utf8, self.take_floats(5)?)?
            }
            _ => {
                let count = u32::from_le_bytes(self.bytes()?) as usize;
                let padded = count.checked_next_multiple_of(4);
                let commands = &self.take_ops(padded.ok_or(InputError::EndOfOps)?)?[..count];
                let coordinates = self.take_floats(count_coordinates(commands)?)?;
                decode_path(commands, coordinates, flags)?
            }
        };
        let node = NodeInput {
            parent,
            z_order,
            flags,
            opacity,
            transform,
            fill: self.take_floats(fill_len)?,
            stroke: self.take_floats(stroke_len)?,
        };
        let effects = decode_effects(self.take_floats(usize::from(effects_len))?)?;
        let mut decoded = node.decode(shape)?;
        decoded.clip_path = clip_path;
        decoded.blend_mode = blend_mode;
        decoded.effects = effects;
        Ok(Command::Upsert(id, decoded))
    }

    fn u64(&mut self) -> Result<u64, InputError> {
        self.bytes().map(u64::from_le_bytes)
    }

    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], InputError> {
        let (bytes, rest) = self.ops.split_first_chunk().ok_or(InputError::EndOfOps)?;
        self.ops = rest;
        Ok(*bytes)
    }

    fn take_ops(&mut self, count: usize) -> Result<&'a [u8], InputError> {
        let (taken, rest) = self
            .ops
            .split_at_checked(count)
            .ok_or(InputError::EndOfOps)?;
        self.ops = rest;
        Ok(taken)
    }

    fn take_floats(&mut self, count: usize) -> Result<&'a [f32], InputError> {
        let (taken, rest) = self
            .floats
            .split_at_checked(count)
            .ok_or(InputError::EndOfFloats)?;
        self.floats = rest;
        Ok(taken)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plate_scene::PathCmd;

    const IDENTITY: [f32; 6] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    const RED: [f32; 5] = [0.0, 1.0, 0.0, 0.0, 1.0];

    /// Writes batches the way the SDK does.
    #[derive(Default)]
    struct Encoder {
        ops: Vec<u8>,
        floats: Vec<f32>,
    }

    impl Encoder {
        fn header(&mut self, opcode: u8, flags: u8, lens: [u16; 2], z_order: i32, ids: [u64; 2]) {
            self.ops.extend([opcode, flags]);
            self.ops.extend(lens[0].to_le_bytes());
            self.ops.extend(lens[1].to_le_bytes());
            self.ops.extend([0, 0]);
            self.ops.extend(z_order.to_le_bytes());
            self.ops.extend(ids[0].to_le_bytes());
            self.ops.extend(ids[1].to_le_bytes());
            self.floats.extend(IDENTITY);
            self.floats.push(0.5);
        }

        fn short(&mut self, opcode: u8, id: Option<u64>) {
            self.ops.extend([opcode, 0, 0, 0]);
            self.ops.extend(id.into_iter().flat_map(u64::to_le_bytes));
        }

        fn decode(&self) -> Result<Vec<Command>, CommandError> {
            decode_commands(&self.ops, &self.floats)
        }
    }

    #[test]
    fn decodes_every_command() {
        let mut encoder = Encoder::default();
        encoder.short(OP_CLEAR, None);
        let flags = FLAG_VISIBLE | FLAG_CLIP | FLAG_BACKGROUND;
        encoder.header(OP_UPSERT_FRAME, flags, [0, 0], 0, [1 << 40, 0]);
        encoder.floats.extend([100.0, 50.0, 1.0, 1.0, 1.0, 1.0]);
        encoder.floats.extend([4.0, 3.0, 2.0, 1.0]);

        encoder.header(OP_UPSERT_RECT, FLAG_VISIBLE, [5, 14], -3, [2, 1 << 40]);
        encoder.floats.extend([10.0, 20.0, 1.0, 2.0, 3.0, 4.0]);
        encoder.floats.extend(RED);
        encoder.floats.extend([2.0, 1.0, 1.0, 2.0, 8.0]);
        encoder.floats.extend([-1.0, 2.0, 6.0, 3.0]);
        encoder.floats.extend(RED);

        encoder.header(OP_UPSERT_ELLIPSE, 0, [0, 0], 0, [3, 0]);
        encoder.floats.extend([5.0, 6.0]);

        encoder.header(OP_UPSERT_PATH, FLAG_EVEN_ODD, [5, 0], 0, [4, 0]);
        encoder.ops.extend(5u32.to_le_bytes());
        encoder.ops.extend([0, 1, 2, 3, 4, 0, 0, 0]);
        encoder.floats.extend((0..14u8).map(f32::from));
        encoder.floats.extend(RED);

        encoder.short(OP_SET_TRANSFORM, Some(2));
        encoder.floats.extend([1.0, 0.0, 0.0, 1.0, 7.0, 8.0]);
        encoder.short(OP_REMOVE, Some(3));

        let flags = FLAG_VISIBLE | FLAG_PIXELATED;
        encoder.header(OP_UPSERT_IMAGE, flags, [0, 0], 1, [5, 6]);
        encoder.ops.extend(0x0102_0304_u32.to_le_bytes());
        encoder.floats.extend([64.0, 32.0, 0.25, 0.0, 1.0, 0.5]);
        encoder.header(OP_UPSERT_GROUP, FLAG_VISIBLE, [0, 0], 2, [6, 0]);
        assert_eq!(encoder.ops.len() % 4, 0);

        let red = Paint::Solid(Color::new(1.0, 0.0, 0.0, 1.0));
        let node = |shape| SceneNode {
            opacity: 0.5,
            ..SceneNode::new(shape)
        };
        let v = Vec2::new;
        let path = PathData {
            commands: vec![
                PathCmd::MoveTo(v(0.0, 1.0)),
                PathCmd::LineTo(v(2.0, 3.0)),
                PathCmd::QuadTo(v(4.0, 5.0), v(6.0, 7.0)),
                PathCmd::CubicTo(v(8.0, 9.0), v(10.0, 11.0), v(12.0, 13.0)),
                PathCmd::Close,
            ],
            fill_rule: FillRule::EvenOdd,
        };
        let frame = Shape::Frame {
            width: 100.0,
            height: 50.0,
            radii: [4.0, 3.0, 2.0, 1.0],
            background: Some(Color::WHITE),
            clip: true,
            show_checkerboard: false,
        };
        let rect = Shape::Rect {
            width: 10.0,
            height: 20.0,
            radii: [1.0, 2.0, 3.0, 4.0],
        };
        let image = Shape::Image {
            image_id: 0x0102_0304,
            width: 64.0,
            height: 32.0,
            uv: [0.25, 0.0, 1.0, 0.5],
            pixelated: true,
        };
        let expected = [
            Command::Clear,
            Command::Upsert(NodeId(1 << 40), node(frame)),
            Command::Upsert(
                NodeId(2),
                SceneNode {
                    parent: Some(NodeId(1 << 40)),
                    z_order: -3,
                    fill: Some(red.clone()),
                    stroke: Some(Stroke {
                        position: StrokePosition::Inside,
                        join: StrokeJoin::Round,
                        cap: StrokeCap::Square,
                        miter_limit: 8.0,
                        dash_array: vec![6.0, 3.0],
                        dash_offset: -1.0,
                        ..Stroke::new(Color::new(1.0, 0.0, 0.0, 1.0), 2.0)
                    }),
                    ..node(rect)
                },
            ),
            Command::Upsert(
                NodeId(3),
                SceneNode {
                    visible: false,
                    ..node(Shape::Ellipse { rx: 5.0, ry: 6.0 })
                },
            ),
            Command::Upsert(
                NodeId(4),
                SceneNode {
                    visible: false,
                    fill: Some(red),
                    ..node(Shape::Path(path))
                },
            ),
            Command::SetTransform(NodeId(2), Affine2D::translate(7.0, 8.0)),
            Command::Remove(NodeId(3)),
            Command::Upsert(
                NodeId(5),
                SceneNode {
                    parent: Some(NodeId(6)),
                    z_order: 1,
                    ..node(image)
                },
            ),
            Command::Upsert(
                NodeId(6),
                SceneNode {
                    z_order: 2,
                    ..node(Shape::Group)
                },
            ),
        ];
        assert_eq!(encoder.decode().unwrap(), expected);
    }

    #[test]
    fn decodes_gradients() {
        let stops = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.5];
        let linear = [&[1.0, 0.1, 0.2, 0.3, 0.4][..], &IDENTITY, &stops].concat();
        let Ok(Some(Paint::LinearGradient(linear))) = decode_paint(&linear) else {
            panic!("expected a linear gradient");
        };
        let ends = (linear.start, linear.end);
        assert_eq!(ends, (Vec2::new(0.1, 0.2), Vec2::new(0.3, 0.4)));
        assert_eq!(linear.stops.len(), 2);
        assert_eq!(linear.stops[1].position, 1.0);
        assert_eq!(linear.stops[1].color, Color::BLACK.with_alpha(0.5));

        let radial = [&[2.0, 0.5, 0.5, 0.6, 0.7, 0.4][..], &IDENTITY, &stops].concat();
        let Ok(Some(Paint::RadialGradient(radial))) = decode_paint(&radial) else {
            panic!("expected a radial gradient");
        };
        assert_eq!((radial.focal, radial.radius), (Vec2::new(0.6, 0.7), 0.4));
        assert_eq!(radial.stops, linear.stops);
    }

    #[test]
    fn reports_where_a_batch_is_malformed() {
        let mut encoder = Encoder::default();
        encoder.short(OP_REMOVE, Some(1));
        let fails = |encoder: &Encoder, offset, error| {
            assert_eq!(encoder.decode(), Err(CommandError { offset, error }));
        };
        let after = |opcode, id| {
            let mut next = Encoder::default();
            next.ops.clone_from(&encoder.ops);
            next.short(opcode, id);
            next
        };
        fails(&after(99, None), 12, InputError::Opcode(99));
        fails(&after(OP_REMOVE, None), 12, InputError::EndOfOps);
        fails(&after(OP_REMOVE, Some(0)), 12, InputError::Id);
        fails(&after(OP_REMOVE, Some(1 << 53)), 12, InputError::Id);
        let moved = after(OP_SET_TRANSFORM, Some(1));
        fails(&moved, 12, InputError::EndOfFloats);
        encoder.floats.push(1.0);
        fails(&encoder, 12, InputError::UnusedFloats);
    }

    #[test]
    fn rejects_malformed_values() {
        assert_eq!(decode_path(&[9], &[], 0), Err(InputError::PathCommand(9)));
        assert_eq!(
            decode_path(&[0, 1], &[1.0, 2.0], 0),
            Err(InputError::PathCoordinates)
        );
        assert_eq!(decode_rect(&[1.0, 2.0]), Err(InputError::Geometry));
        assert_eq!(decode_frame(&[1.0; 6], 0), Err(InputError::Geometry));
        assert_eq!(decode_image(1, &[1.0; 2], 0), Err(InputError::Geometry));
        for paint in [
            &[0.0, 1.0][..],
            &[3.0, 1.0, 1.0, 1.0, 1.0],
            &[f32::NAN, 1.0, 1.0, 1.0, 1.0],
            &[1.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ] {
            assert_eq!(decode_paint(paint), Err(InputError::Paint));
        }
        // Without a paint, and with fewer dashes than it says.
        assert_eq!(
            decode_stroke(&[1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0]),
            Err(InputError::Stroke)
        );
        for dash_count in [6.0, 0.5, -1.0, f32::NAN, f32::INFINITY] {
            let stroke = [&[1.0, 0.0, 0.0, 0.0, 4.0, 0.0, dash_count][..], &RED].concat();
            assert_eq!(decode_stroke(&stroke), Err(InputError::Stroke));
        }
        assert_eq!(
            (decode_paint(&[]), decode_stroke(&[])),
            (Ok(None), Ok(None))
        );
    }
}
