use std::collections::{HashMap, HashSet};
use std::f32::consts::SQRT_2;
use std::ops::Range;

use plate_math::{Aabb, Affine2D, Color};
use plate_scene::{
    sdf, BlendMode, Camera, Effect, NodeId, Paint, PathCmd, PathData, ResolvedNode, Scene,
    SceneNode, Shape, Stroke, StrokeJoin, StrokePosition,
};

use crate::geometry_cache::{GeometryCache, PaintSlot};
use crate::instance::{
    encode_paint, encode_shape, matrix_of, position_code, stroke_flags, ImageInstance, PaintData,
    SdfInstance, SlugInstance, FLAG_CHECKERBOARD, FLAG_ELLIPSE,
};

/// Zooming in by more than this rebuilds the list, which culls again and refines curves.
const MAX_ZOOM_IN: f32 = 2.0;

/// Nodes narrower and shorter than this many device pixels are not drawn. They would cover less than
/// 2% of a pixel.
const MIN_NODE_SIZE: f32 = 0.125;

/// How far the camera may move before the list is rebuilt.
#[derive(Clone, Copy, Debug)]
pub struct Slack {
    /// Extra world drawn around the viewport, as a share of its size.
    margin: f32,
    /// Largest zoom step the same curves stay smooth for.
    zoom_in: f32,
}

impl Slack {
    /// For drawing to the screen. Panning and zooming a little needs no rebuild.
    pub const LIVE: Self = Self {
        margin: 0.25,
        zoom_in: MAX_ZOOM_IN,
    };
    /// For a layer, which is drawn once and has to be exact.
    pub const NONE: Self = Self {
        margin: 0.0,
        zoom_in: 1.0,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchKind {
    Sdf,
    Slug,
    /// Parts of the image with this ID.
    Image(u32),
}

/// Neighboring instances of one kind with the same clip. Takes one draw call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batch {
    pub kind: BatchKind,
    /// Index into [`DrawList::clips`].
    pub clip: usize,
    pub start: usize,
    pub count: usize,
}

/// Effect already transformed to world space for the group that owns it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GroupEffect {
    LayerBlur {
        radius: f32,
    },
    DropShadow {
        dx: f32,
        dy: f32,
        blur: f32,
        spread: f32,
        color: Color,
    },
}

impl GroupEffect {
    fn from_local(effect: Effect, world: &Affine2D) -> Self {
        let scale = world.mean_scale();
        match effect {
            Effect::LayerBlur { radius } => Self::LayerBlur {
                radius: if radius.is_finite() {
                    radius.max(0.0) * scale
                } else {
                    0.0
                },
            },
            Effect::DropShadow {
                dx,
                dy,
                blur,
                spread,
                color,
            } => {
                let dx = if dx.is_finite() { dx } else { 0.0 };
                let dy = if dy.is_finite() { dy } else { 0.0 };
                Self::DropShadow {
                    dx: world.a * dx + world.c * dy,
                    dy: world.b * dx + world.d * dy,
                    blur: if blur.is_finite() {
                        blur.max(0.0) * scale
                    } else {
                        0.0
                    },
                    spread: if spread.is_finite() {
                        spread * scale
                    } else {
                        0.0
                    },
                    color,
                }
            }
        }
    }

    fn expand_bounds(self, bounds: Aabb) -> Aabb {
        if bounds.is_empty() {
            return bounds;
        }
        match self {
            Self::LayerBlur { radius } => bounds.expand(radius.max(0.0) * 3.0),
            Self::DropShadow {
                dx,
                dy,
                blur,
                spread,
                ..
            } => {
                let shifted = Aabb {
                    min: plate_math::Vec2::new(bounds.min.x + dx, bounds.min.y + dy),
                    max: plate_math::Vec2::new(bounds.max.x + dx, bounds.max.y + dy),
                };
                bounds.union(shifted.expand(spread.max(0.0) + blur.max(0.0) * 3.0))
            }
        }
    }
}

/// Drawn together at full opacity, and then masked, filtered, and blended as a whole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Group {
    pub opacity: f32,
    /// World area of everything in it, already cut to its clips and expanded for effects.
    pub bounds: Aabb,
    /// Optional Slug instance in [`DrawList::slug`] whose alpha masks this group's buffer.
    pub clip_mask: Option<usize>,
    /// True when the group has a clip path with no geometry, hiding all descendants.
    pub clip_empty: bool,
    pub blend_mode: BlendMode,
    /// Range into [`DrawList::group_effects`].
    pub effects_start: usize,
    pub effects_len: usize,
}

/// Commands run in order. Groups may contain other groups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DrawCommand {
    Batch(Batch),
    /// Redirects drawing to an empty buffer.
    PushGroup(Group),
    /// Copies the innermost buffer to the one below it.
    PopGroup,
}

/// Rotated or rounded frame that has to go through the stencil buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipMask {
    pub world: Affine2D,
    pub size: [f32; 2],
    /// Already shrunk to fit.
    pub radii: [f32; 4],
}

/// Area left over by a chain of nested clipping frames.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    /// World-space intersection of all axis-aligned frames, which a scissor can handle.
    pub scissor: Aabb,
    /// Rotated and rounded frames, as a range of [`DrawList::masks`].
    pub masks: Range<usize>,
}

impl Clip {
    const NONE: Self = Self {
        scissor: Aabb::INFINITE,
        masks: 0..0,
    };
}

/// Group that may still get more content.
#[derive(Debug)]
struct OpenGroup {
    id: NodeId,
    /// Index of its [`DrawCommand::PushGroup`].
    start: usize,
    /// Instances and nested groups directly in it.
    items: usize,
}

/// What the current list was built for.
#[derive(Clone, Copy, Debug)]
struct Built {
    version: u64,
    area: Aabb,
    scale: f32,
    zoom_in: f32,
}

/// A scene as GPU instances, in world space. Stays valid while the camera moves a little, so
/// panning and zooming usually only change uniforms.
#[derive(Debug, Default)]
pub struct DrawList {
    pub cache: GeometryCache,
    pub sdf: Vec<SdfInstance>,
    pub slug: Vec<SlugInstance>,
    pub images: Vec<ImageInstance>,
    pub group_effects: Vec<GroupEffect>,
    pub commands: Vec<DrawCommand>,
    /// The first entry clips nothing.
    pub clips: Vec<Clip>,
    pub masks: Vec<ClipMask>,
    /// Curves in all drawn paths.
    pub curve_count: u32,
    clip_of_frame: HashMap<NodeId, usize>,
    /// Outermost first. Empty once the list is built.
    open_groups: Vec<OpenGroup>,
    /// Gone after [`DrawList::fill`], which holds no view of the scene.
    built: Option<Built>,
}

impl DrawList {
    /// Brings the list up to date. Returns whether the instances changed.
    ///
    /// Always pass the same scene. A different one is only noticed if its version differs.
    pub fn update(
        &mut self,
        scene: &mut Scene,
        camera: &Camera,
        slack: Slack,
        max_texture_size: u32,
    ) -> bool {
        let view = camera.visible_world_aabb();
        let next = Built {
            version: scene.version(),
            area: view.expand(view.width().max(view.height()) * slack.margin),
            scale: camera.pixel_scale(),
            zoom_in: slack.zoom_in,
        };
        if let Some(built) = self.built {
            if built.version == next.version
                && built.area.contains(view)
                && next.scale <= built.scale * built.zoom_in.min(slack.zoom_in)
            {
                return false;
            }
        }

        self.cache.sync(scene);
        let max_scale = next.scale * next.zoom_in;
        self.repack(max_texture_size, |list| {
            list.build(
                scene,
                scene.resolved_in(next.area),
                next.scale,
                max_scale,
                None,
            );
        });
        self.built = Some(next);
        true
    }

    /// Replaces the list with chosen nodes, whether they are on screen or not. They have to be in
    /// draw order. Only frames in `clips_within` clip, if given.
    pub fn fill(
        &mut self,
        scene: &mut Scene,
        nodes: &[ResolvedNode],
        scale: f32,
        clips_within: Option<&HashSet<NodeId>>,
        max_texture_size: u32,
    ) {
        self.cache.sync(scene);
        self.repack(max_texture_size, |list| {
            list.build(scene, nodes.iter(), scale, scale, clips_within);
        });
        self.built = None;
    }

    /// Runs `build`, and once more with empty atlases if they outgrew their budget.
    fn repack(&mut self, max_texture_size: u32, build: impl Fn(&mut Self)) {
        let was_empty = self.cache.is_empty();
        build(self);
        if self.cache.is_over_budget(max_texture_size) {
            // An atlas that started out empty has nothing to throw out.
            if !was_empty {
                self.cache.reset();
                build(self);
            }
            self.cache.rebudget();
        }
    }

    /// `max_scale` is the largest scale curves have to be smooth for.
    fn build<'a>(
        &mut self,
        scene: &Scene,
        nodes: impl Iterator<Item = &'a ResolvedNode>,
        scale: f32,
        max_scale: f32,
        clips_within: Option<&HashSet<NodeId>>,
    ) {
        self.sdf.clear();
        self.slug.clear();
        self.images.clear();
        self.group_effects.clear();
        self.commands.clear();
        self.masks.clear();
        self.clips.clear();
        self.clips.push(Clip::NONE);
        self.clip_of_frame.clear();
        self.curve_count = 0;

        for resolved in nodes {
            let Some(node) = scene.get(resolved.id) else {
                continue;
            };
            if let Some(frame) = resolved.clip {
                self.add_clip(scene, frame, clips_within);
            }
            if resolved.opacity <= 0.0 || resolved.world.inverse().is_none() {
                continue;
            }
            let size = resolved.bounds.width().max(resolved.bounds.height());
            let is_speck = size * scale < MIN_NODE_SIZE;
            if is_speck && !matches!(node.shape, Shape::Frame { .. }) {
                continue;
            }
            // The group takes care of the node's own opacity.
            let (group, opacity) = if node.is_isolated() {
                (Some(resolved.id), 1.0)
            } else {
                (resolved.group, resolved.group_opacity)
            };
            self.enter_group(scene, group, max_scale);
            let item = Item {
                resolved,
                opacity: opacity.min(1.0),
            };
            self.push_node(scene, &item, node, max_scale);
        }
        self.close_groups(0);
    }

    /// Closes and opens groups until `group` is the innermost open one.
    fn enter_group(&mut self, scene: &Scene, group: Option<NodeId>, max_scale: f32) {
        if self.open_groups.last().map(|open| open.id) == group {
            return;
        }
        let mut missing = Vec::new();
        let mut kept = 0;
        for group in scene.groups_from(group) {
            let depth = self
                .open_groups
                .iter()
                .rposition(|open| open.id == group.id);
            if let Some(depth) = depth {
                kept = depth + 1;
                break;
            }
            missing.push(group);
        }
        self.close_groups(kept);
        for group in missing.into_iter().rev() {
            let (clip_mask, clip_empty) = self.pack_clip_mask(scene, group, max_scale);
            let node = scene.get(group.id);
            let blend_mode = node.map_or(BlendMode::Normal, |node| node.blend_mode);
            let effects_start = self.group_effects.len();
            if let Some(node) = node {
                for &effect in &node.effects {
                    self.group_effects
                        .push(GroupEffect::from_local(effect, &group.world));
                }
            }
            let effects_len = self.group_effects.len() - effects_start;
            self.open_groups.push(OpenGroup {
                id: group.id,
                start: self.commands.len(),
                items: 0,
            });
            self.commands.push(DrawCommand::PushGroup(Group {
                opacity: group.group_opacity.min(1.0),
                bounds: Aabb::EMPTY,
                clip_mask,
                clip_empty,
                blend_mode,
                effects_start,
                effects_len,
            }));
        }
    }

    /// Packs a group's arbitrary clip path as a solid white Slug instance, if it has one.
    fn pack_clip_mask(
        &mut self,
        scene: &Scene,
        group: &ResolvedNode,
        max_scale: f32,
    ) -> (Option<usize>, bool) {
        let Some(clip_path) = scene.get(group.id).and_then(|node| node.clip_path.as_ref()) else {
            return (None, false);
        };
        let world = &group.world;
        let stretch = world.a.hypot(world.b).max(world.c.hypot(world.d));
        let shape = self.cache.clip(group.id, clip_path, stretch * max_scale);
        if shape.curve_count == 0 {
            return (None, true);
        }
        self.curve_count += shape.curve_count;
        let (fill_bounds, fill_shape) = encode_shape(&shape);
        let corner = [
            shape.bounds.min.x,
            shape.bounds.min.y,
            shape.bounds.min.x,
            shape.bounds.min.y,
        ];
        let (fill, fill_code) =
            encode_paint(Some(&Paint::Solid(Color::WHITE)), shape.bounds, |_| 0);
        let (stroke, stroke_code) = encode_paint(None, shape.bounds, |_| 0);
        let index = self.slug.len();
        self.slug.push(SlugInstance {
            matrix: matrix_of(world),
            translate: [world.tx, world.ty],
            opacity: 1.0,
            fill_bounds,
            stroke_bounds: corner,
            fill,
            stroke,
            fill_shape,
            stroke_shape: [0; 2],
            position: 0,
            fill_code,
            stroke_code,
        });
        (Some(index), false)
    }

    /// Closes the innermost groups until `kept` are left. Groups with a single item go away, since
    /// the item can fade on its own — unless the group clips, blends, or filters its contents.
    fn close_groups(&mut self, kept: usize) {
        while self.open_groups.len() > kept {
            let Some(OpenGroup { start, items, .. }) = self.open_groups.pop() else {
                return;
            };
            let DrawCommand::PushGroup(mut group) = self.commands[start] else {
                return;
            };
            if group.effects_len > 0 {
                let range = group.effects_start..group.effects_start + group.effects_len;
                for &effect in &self.group_effects[range] {
                    group.bounds = effect.expand_bounds(group.bounds);
                }
                self.commands[start] = DrawCommand::PushGroup(group);
            }
            let keep_group = group.clip_mask.is_some()
                || group.blend_mode != BlendMode::Normal
                || group.effects_len > 0;
            if group.clip_empty || items == 0 {
                self.commands.truncate(start);
                continue;
            }
            if items == 1 && !keep_group {
                self.commands.remove(start);
                self.fade_command(start, group.opacity);
                self.merge_batch(start);
            } else {
                self.commands.push(DrawCommand::PopGroup);
            }
            if let Some(outer) = self.open_groups.last_mut() {
                outer.items += 1;
                let start = outer.start;
                self.grow_group(start, group.bounds);
            }
        }
    }

    /// Fades the only item of a group.
    fn fade_command(&mut self, index: usize, by: f32) {
        let opacity = match &mut self.commands[index] {
            DrawCommand::PushGroup(nested) => &mut nested.opacity,
            DrawCommand::Batch(Batch { kind, start, .. }) => match kind {
                BatchKind::Sdf => &mut self.sdf[*start].opacity,
                BatchKind::Slug => &mut self.slug[*start].opacity,
                BatchKind::Image(_) => &mut self.images[*start].opacity,
            },
            DrawCommand::PopGroup => return,
        };
        *opacity *= by;
    }

    /// Joins the last batch with the one before it, if they only differ in their instances.
    fn merge_batch(&mut self, index: usize) {
        if index == 0 || index + 1 != self.commands.len() {
            return;
        }
        let DrawCommand::Batch(last) = self.commands[index] else {
            return;
        };
        if let DrawCommand::Batch(before) = &mut self.commands[index - 1] {
            if before.kind == last.kind && before.clip == last.clip {
                before.count += last.count;
                self.commands.pop();
            }
        }
    }

    fn grow_group(&mut self, start: usize, area: Aabb) {
        if let DrawCommand::PushGroup(group) = &mut self.commands[start] {
            group.bounds = group.bounds.union(area);
        }
    }

    fn push_node(&mut self, scene: &Scene, item: &Item<'_>, node: &SceneNode, max_scale: f32) {
        let fill = node.fill.as_ref();
        let stroke = node
            .stroke
            .as_ref()
            .filter(|stroke| stroke.width.is_finite() && stroke.width > 0.0);
        let primitive = match &node.shape {
            Shape::Path(path) => {
                self.push_path(item, path, fill, stroke, max_scale);
                return;
            }
            Shape::Text { .. } => {
                if let Some(path) = scene.text_path(item.resolved.id) {
                    self.push_path(item, path, fill, stroke, max_scale);
                }
                return;
            }
            Shape::Image {
                image_id,
                width,
                height,
                uv,
                pixelated,
            } => {
                if *width > 0.0 && *height > 0.0 {
                    let world = &item.resolved.world;
                    self.batch(item, BatchKind::Image(*image_id), node.shape.bounds());
                    self.images.push(ImageInstance {
                        matrix: matrix_of(world),
                        translate: [world.tx, world.ty],
                        size: [*width, *height],
                        uv: *uv,
                        opacity: item.opacity,
                        pixelated: f32::from(u8::from(*pixelated)),
                    });
                }
                return;
            }
            Shape::Group => return,
            Shape::Rect {
                width,
                height,
                radii,
            } => Primitive {
                size: [*width, *height],
                radii: sdf::fit_radii(*width, *height, *radii),
                flags: 0,
                bounds: node.shape.bounds(),
            },
            Shape::Ellipse { rx, ry } => Primitive {
                size: [rx.max(f32::EPSILON), ry.max(f32::EPSILON)],
                radii: [0.0; 4],
                flags: FLAG_ELLIPSE,
                bounds: node.shape.bounds(),
            },
            Shape::Frame {
                width,
                height,
                radii,
                background,
                show_checkerboard,
                ..
            } => {
                let frame = Primitive {
                    size: [*width, *height],
                    radii: sdf::fit_radii(*width, *height, *radii),
                    flags: 0,
                    bounds: node.shape.bounds(),
                };
                if *show_checkerboard || background.is_some() {
                    let backdrop = Primitive {
                        flags: if *show_checkerboard {
                            FLAG_CHECKERBOARD
                        } else {
                            0
                        },
                        ..frame
                    };
                    let color = Paint::Solid(background.unwrap_or(Color::TRANSPARENT));
                    self.push_sdf(item, &backdrop, Some(&color), None);
                }
                frame
            }
        };
        // Distances do not tell how far along the outline a pixel is, which dashes depend on.
        if stroke.is_some_and(Stroke::is_dashed) {
            if let Some(outline) = node.shape.outline() {
                self.push_path(item, &outline, fill, stroke, max_scale);
            }
            return;
        }
        if fill.is_some() || stroke.is_some() {
            self.push_sdf(item, &primitive, fill, stroke);
        }
    }

    fn push_sdf(
        &mut self,
        item: &Item<'_>,
        primitive: &Primitive,
        fill: Option<&Paint>,
        stroke: Option<&Stroke>,
    ) {
        let (id, world) = (item.resolved.id, &item.resolved.world);
        let bounds = primitive.bounds;
        let stroke_paint = stroke.map(|stroke| &stroke.paint);
        let (fill, fill_code) = self.paint(id, PaintSlot::Fill, fill, bounds);
        let (stroke_paint, stroke_code) = self.paint(id, PaintSlot::Stroke, stroke_paint, bounds);

        let width = stroke.map_or(0.0, |stroke| stroke.width);
        let position = stroke.map_or(StrokePosition::Center, |stroke| stroke.position);
        let join = stroke.map_or(StrokeJoin::Miter, corner_join);
        let reach = match position {
            StrokePosition::Center => width * 0.5,
            StrokePosition::Inside => 0.0,
            StrokePosition::Outside => width,
        };
        self.batch(item, BatchKind::Sdf, bounds.expand(reach));
        self.sdf.push(SdfInstance {
            matrix: matrix_of(world),
            translate: [world.tx, world.ty],
            size: primitive.size,
            radii: primitive.radii,
            stroke_width: width,
            opacity: item.opacity,
            fill,
            stroke: stroke_paint,
            flags: primitive.flags | stroke_flags(position, join),
            fill_code,
            stroke_code,
        });
    }

    fn push_path(
        &mut self,
        item: &Item<'_>,
        path: &PathData,
        fill: Option<&Paint>,
        stroke: Option<&Stroke>,
        max_scale: f32,
    ) {
        let (id, world) = (item.resolved.id, &item.resolved.world);
        let stretch = world.a.hypot(world.b).max(world.c.hypot(world.d));
        let scale = stretch * max_scale;

        // Open paths have no inside, so their strokes are always centered and never masked.
        let position = match stroke {
            Some(stroke) if is_closed(path) => stroke.position,
            _ => StrokePosition::Center,
        };
        // The fill outline also keeps one-sided strokes on their side.
        let needs_fill = fill.is_some() || position != StrokePosition::Center;
        let fill_shape = needs_fill
            .then(|| self.cache.fill(id, path, scale))
            .filter(|shape| shape.curve_count > 0);
        let stroke_shape = stroke
            .map(|stroke| self.cache.stroke(id, path, stroke, scale))
            .filter(|shape| shape.curve_count > 0);
        let shapes = || fill_shape.iter().chain(&stroke_shape);
        let covered = shapes().fold(Aabb::EMPTY, |all, shape| all.union(shape.bounds));
        if covered.is_empty() {
            return;
        }
        self.curve_count += shapes().map(|shape| shape.curve_count).sum::<u32>();

        // A missing outline takes no space: its bounds collapse onto a point of the other one.
        let corner = [covered.min.x, covered.min.y, covered.min.x, covered.min.y];
        let missing = (corner, [0; 2]);
        let (fill_bounds, fill_shape) = fill_shape.as_ref().map_or(missing, encode_shape);
        let (stroke_bounds, stroke_shape) = stroke_shape.as_ref().map_or(missing, encode_shape);

        let bounds = path.bounds();
        let stroke_paint = stroke.map(|stroke| &stroke.paint);
        let (fill, fill_code) = self.paint(id, PaintSlot::Fill, fill, bounds);
        let (stroke, stroke_code) = self.paint(id, PaintSlot::Stroke, stroke_paint, bounds);
        self.batch(item, BatchKind::Slug, covered);
        self.slug.push(SlugInstance {
            matrix: matrix_of(world),
            translate: [world.tx, world.ty],
            opacity: item.opacity,
            fill_bounds,
            stroke_bounds,
            fill,
            stroke,
            fill_shape,
            stroke_shape,
            position: position_code(position),
            fill_code,
            stroke_code,
        });
    }

    fn paint(
        &mut self,
        id: NodeId,
        slot: PaintSlot,
        paint: Option<&Paint>,
        bounds: Aabb,
    ) -> (PaintData, u32) {
        encode_paint(paint, bounds, |stops| self.cache.gradient(id, slot, stops))
    }

    /// Counts one more instance covering `local_bounds`, in the current batch if possible.
    fn batch(&mut self, item: &Item<'_>, kind: BatchKind, local_bounds: Aabb) {
        let resolved = item.resolved;
        if let Some(group) = self.open_groups.last_mut() {
            group.items += 1;
            let start = group.start;
            self.grow_group(start, resolved.bounds);
        }
        let current = match self.commands.last_mut() {
            Some(DrawCommand::Batch(batch)) => Some(batch),
            _ => None,
        };

        let mut clip = 0;
        let frame = resolved.clip;
        if let Some(&index) = frame.and_then(|frame| self.clip_of_frame.get(&frame)) {
            let Clip { scissor, masks } = &self.clips[index];
            // Children well inside their frame look the same either way, so they join whichever
            // batch came before them.
            let is_active = current.as_ref().is_some_and(|batch| batch.clip == index);
            let world_bounds = resolved.world.transform_aabb(local_bounds);
            if is_active || !masks.is_empty() || !scissor.contains(world_bounds) {
                clip = index;
            }
        }
        match current {
            Some(batch) if batch.kind == kind && batch.clip == clip => batch.count += 1,
            _ => self.commands.push(DrawCommand::Batch(Batch {
                kind,
                clip,
                start: match kind {
                    BatchKind::Sdf => self.sdf.len(),
                    BatchKind::Slug => self.slug.len(),
                    BatchKind::Image(_) => self.images.len(),
                },
                count: 1,
            })),
        }
    }

    /// Prepares the clip for children of `frame`, combined with every clipping frame above it.
    fn add_clip(&mut self, scene: &Scene, frame: NodeId, within: Option<&HashSet<NodeId>>) {
        if self.clip_of_frame.contains_key(&frame) {
            return;
        }
        let first_mask = self.masks.len();
        let is_clipping = |frame: &NodeId| within.is_none_or(|within| within.contains(frame));
        let scissor = collect_clips(scene, frame, is_clipping, &mut self.masks);
        self.clip_of_frame.insert(frame, self.clips.len());
        self.clips.push(Clip {
            scissor,
            masks: first_mask..self.masks.len(),
        });
    }
}

/// Walks up the clipping frames that `is_clipping`, starting at `frame`. Returns the area upright
/// ones leave in world space, and adds the rotated and rounded ones to `masks`.
pub fn collect_clips(
    scene: &Scene,
    frame: NodeId,
    is_clipping: impl Fn(&NodeId) -> bool,
    masks: &mut Vec<ClipMask>,
) -> Aabb {
    let mut scissor = Aabb::INFINITE;
    let frames = std::iter::successors(scene.resolved(frame), |frame| scene.resolved(frame.clip?));
    for resolved in frames.take_while(|frame| is_clipping(&frame.id)) {
        let Some(node) = scene.get(resolved.id) else {
            continue;
        };
        let Shape::Frame {
            width,
            height,
            radii,
            ..
        } = node.shape
        else {
            continue;
        };
        let radii = sdf::fit_radii(width, height, radii);
        let is_upright = is_axis_aligned(&resolved.world);
        if is_upright {
            let area = resolved.world.transform_aabb(node.shape.bounds());
            scissor = scissor.intersection(area);
        }
        if !is_upright || radii != [0.0; 4] {
            masks.push(ClipMask {
                world: resolved.world,
                size: [width, height],
                radii,
            });
        }
    }
    scissor
}

/// A node with the opacity it has within its group.
#[derive(Clone, Copy)]
struct Item<'a> {
    resolved: &'a ResolvedNode,
    opacity: f32,
}

/// Geometry shared by a frame's backdrop and its own paints.
#[derive(Clone, Copy)]
struct Primitive {
    size: [f32; 2],
    radii: [f32; 4],
    flags: u32,
    bounds: Aabb,
}

/// Join at square corners, where a miter needs a limit of at least the square root of two.
fn corner_join(stroke: &Stroke) -> StrokeJoin {
    match stroke.join {
        StrokeJoin::Miter if stroke.miter_limit < SQRT_2 => StrokeJoin::Bevel,
        join => join,
    }
}

/// Checks if every subpath that draws something ends with `Close`.
fn is_closed(path: &PathData) -> bool {
    let mut open = false;
    for command in &path.commands {
        open = match command {
            PathCmd::MoveTo(_) if open => return false,
            PathCmd::MoveTo(_) | PathCmd::Close => false,
            PathCmd::LineTo(_) | PathCmd::QuadTo(..) | PathCmd::CubicTo(..) => true,
        };
    }
    !open
}

/// Checks if a transformed rectangle is still upright, including quarter turns.
fn is_axis_aligned(transform: &Affine2D) -> bool {
    let Affine2D { a, b, c, d, .. } = *transform;
    let (straight, turned) = (a.abs() + d.abs(), b.abs() + c.abs());
    straight.min(turned) <= straight.max(turned) * 1e-6
}

#[cfg(test)]
mod tests {
    use super::*;
    use plate_math::Vec2;
    use plate_scene::{GradientStop, LinearGradient, PathBuilder};
    use std::f32::consts::FRAC_PI_2;

    const LIMIT: u32 = 8192;

    fn camera() -> Camera {
        Camera::new(1000.0, 1000.0, 1.0)
    }

    fn filled(shape: Shape, x: f32, y: f32) -> SceneNode {
        SceneNode {
            transform: Affine2D::translate(x, y),
            fill: Some(Color::BLACK.into()),
            ..SceneNode::new(shape)
        }
    }

    fn rect(x: f32, y: f32) -> SceneNode {
        let shape = Shape::Rect {
            width: 10.0,
            height: 10.0,
            radii: [0.0; 4],
        };
        filled(shape, x, y)
    }

    fn triangle(close: bool) -> SceneNode {
        let mut builder = PathBuilder::new();
        builder
            .move_to(Vec2::ZERO)
            .line_to(Vec2::new(50.0, 0.0))
            .line_to(Vec2::new(0.0, 50.0));
        if close {
            builder.close();
        }
        filled(Shape::Path(builder.build()), 100.0, 100.0)
    }

    fn frame(transform: Affine2D) -> SceneNode {
        SceneNode {
            transform,
            ..SceneNode::new(Shape::Frame {
                width: 100.0,
                height: 100.0,
                radii: [0.0; 4],
                background: Some(Color::WHITE),
                clip: true,
                show_checkerboard: false,
            })
        }
    }

    fn image(image_id: u32, x: f32) -> SceneNode {
        let shape = Shape::Image {
            image_id,
            width: 10.0,
            height: 10.0,
            uv: Shape::FULL_UV,
            pixelated: false,
        };
        SceneNode {
            transform: Affine2D::translate(x, 0.0),
            ..SceneNode::new(shape)
        }
    }

    fn faded(node: SceneNode) -> SceneNode {
        SceneNode {
            opacity: 0.5,
            ..node
        }
    }

    fn within(parent: NodeId, node: SceneNode) -> SceneNode {
        SceneNode {
            parent: Some(parent),
            ..node
        }
    }

    /// Batches of a list without groups.
    fn batches(list: &DrawList) -> Vec<Batch> {
        let batch = |command: &DrawCommand| match command {
            DrawCommand::Batch(batch) => *batch,
            other => panic!("expected a batch, got {other:?}"),
        };
        list.commands.iter().map(batch).collect()
    }

    /// Instance counts of batches, and the opacities of groups around them.
    fn outline(list: &DrawList) -> String {
        let commands = list.commands.iter().map(|command| match command {
            DrawCommand::Batch(batch) => batch.count.to_string(),
            DrawCommand::PushGroup(group) => format!("{}(", group.opacity),
            DrawCommand::PopGroup => ")".to_owned(),
        });
        commands.collect::<Vec<_>>().join(" ")
    }

    fn built(scene: &mut Scene) -> DrawList {
        let mut list = DrawList::default();
        assert!(list.update(scene, &camera(), Slack::LIVE, LIMIT));
        list
    }

    #[test]
    fn neighbors_of_one_kind_share_a_batch() {
        let mut scene = Scene::new();
        for node in [
            rect(0.0, 0.0),
            rect(20.0, 0.0),
            filled(Shape::Ellipse { rx: 5.0, ry: 5.0 }, 50.0, 5.0),
            triangle(true),
            triangle(true),
            rect(40.0, 0.0),
        ] {
            scene.insert(node);
        }
        let list = built(&mut scene);
        let batch = |kind, start, count| Batch {
            kind,
            clip: 0,
            start,
            count,
        };
        assert_eq!(
            batches(&list),
            [
                batch(BatchKind::Sdf, 0, 3),
                batch(BatchKind::Slug, 0, 2),
                batch(BatchKind::Sdf, 3, 1),
            ]
        );
        assert_eq!((list.sdf.len(), list.slug.len()), (4, 2));
        assert_eq!(list.curve_count, 6);
    }

    #[test]
    fn only_children_crossing_the_frame_edge_are_clipped() {
        let mut scene = Scene::new();
        let parent = scene.insert(frame(Affine2D::translate(200.0, 100.0)));
        for x in [10.0, 95.0, 98.0] {
            scene.insert(SceneNode {
                parent: Some(parent),
                ..rect(x, 10.0)
            });
        }
        let list = built(&mut scene);
        // The backdrop and the first child need no clip.
        let batches: Vec<_> = batches(&list).iter().map(|b| (b.clip, b.count)).collect();
        assert_eq!(batches, [(0, 2), (1, 2)]);
        let area = Aabb::from_xywh(200.0, 100.0, 100.0, 100.0);
        assert_eq!(list.clips[1].scissor, area);
        assert!(list.clips[1].masks.is_empty());
    }

    #[test]
    fn children_inside_and_across_the_frame_edge_share_a_batch() {
        let mut scene = Scene::new();
        let parent = scene.insert(frame(Affine2D::identity()));
        for i in 0..20u8 {
            let x = if i % 2 == 0 { 95.0 } else { 10.0 };
            scene.insert(SceneNode {
                parent: Some(parent),
                ..rect(x, f32::from(i))
            });
        }
        // Not a child, so it must not end up clipped.
        scene.insert(rect(95.0, 0.0));
        let list = built(&mut scene);
        let batches: Vec<_> = batches(&list).iter().map(|b| (b.clip, b.count)).collect();
        assert_eq!(batches, [(0, 1), (1, 20), (0, 1)]);
    }

    #[test]
    fn specks_appear_once_zoomed_in() {
        let mut scene = Scene::new();
        scene.insert(rect(0.0, 0.0));
        // Frames and shapes that are long enough always stay.
        scene.insert(SceneNode {
            transform: Affine2D::scale(1.0, 20.0),
            ..rect(0.0, 0.0)
        });
        scene.insert(frame(Affine2D::scale(0.1, 0.1)));
        let mut list = DrawList::default();
        let mut camera = camera();
        for (zoom, drawn) in [(0.01, 2), (0.012, 2), (0.021, 3)] {
            camera.zoom = zoom;
            list.update(&mut scene, &camera, Slack::LIVE, LIMIT);
            assert_eq!(list.sdf.len(), drawn, "{zoom}");
        }
        // Layers have no slack, and their lists cannot be stretched later either.
        for slack in [Slack::NONE, Slack::LIVE] {
            camera.zoom *= 1.1;
            assert!(list.update(&mut scene, &camera, slack, LIMIT));
        }
    }

    #[test]
    fn nested_frames_split_into_scissor_and_masks() {
        let mut scene = Scene::new();
        let outer = scene.insert(frame(Affine2D::identity()));
        let turned = scene.insert(SceneNode {
            parent: Some(outer),
            ..frame(Affine2D::rotate(0.5))
        });
        scene.insert(SceneNode {
            parent: Some(turned),
            ..rect(20.0, 20.0)
        });
        let list = built(&mut scene);
        let clip = &list.clips[batches(&list).last().unwrap().clip];
        assert_eq!(clip.scissor, Aabb::from_xywh(0.0, 0.0, 100.0, 100.0));
        let masks = &list.masks[clip.masks.clone()];
        assert_eq!(masks.len(), 1);
        assert_eq!(masks[0].world, Affine2D::rotate(0.5));
        assert!(is_axis_aligned(&Affine2D::rotate(FRAC_PI_2)));
    }

    #[test]
    fn small_camera_moves_reuse_the_list() {
        let mut scene = Scene::new();
        let id = scene.insert(rect(0.0, 0.0));
        scene.insert(rect(1100.0, 0.0));
        let mut list = built(&mut scene);
        let mut camera = camera();
        // The second node is inside the margin.
        assert_eq!(list.sdf.len(), 2);

        camera.pan_screen(-100.0, 50.0);
        camera.zoom_at_screen(1.9, 500.0, 500.0);
        assert!(!list.update(&mut scene, &camera, Slack::LIVE, LIMIT));
        camera.zoom_at_screen(1.1, 500.0, 500.0);
        assert!(list.update(&mut scene, &camera, Slack::LIVE, LIMIT));
        camera.pan_screen(5000.0, 0.0);
        assert!(list.update(&mut scene, &camera, Slack::LIVE, LIMIT));
        assert!(list.sdf.is_empty());

        assert!(!list.update(&mut scene, &camera, Slack::LIVE, LIMIT));
        scene.set_transform(id, Affine2D::translate(5.0, 5.0));
        assert!(list.update(&mut scene, &camera, Slack::LIVE, LIMIT));
    }

    #[test]
    fn one_sided_strokes_keep_a_fill_mask() {
        for (close, position, masked) in [
            (true, StrokePosition::Center, false),
            (true, StrokePosition::Inside, true),
            (true, StrokePosition::Outside, true),
            (false, StrokePosition::Inside, false),
        ] {
            let mut scene = Scene::new();
            scene.insert(SceneNode {
                fill: None,
                stroke: Some(Stroke {
                    position,
                    ..Stroke::new(Color::BLACK, 4.0)
                }),
                ..triangle(close)
            });
            let list = built(&mut scene);
            assert_eq!(list.slug.len(), 1);
            let instance = list.slug[0];
            assert_eq!(instance.fill_shape[1] != 0, masked);
            assert_eq!(instance.position != 0, masked);
            assert_ne!(instance.stroke_shape[1], 0);
        }
    }

    #[test]
    fn dashes_turn_shapes_into_paths() {
        let mut scene = Scene::new();
        let ellipse = Shape::Ellipse { rx: 50.0, ry: 20.0 };
        let border = |dash_array: &[f32]| Stroke {
            position: StrokePosition::Inside,
            dash_array: dash_array.to_vec(),
            ..Stroke::new(Color::BLACK, 2.0)
        };
        for node in [rect(0.0, 0.0), filled(ellipse, 100.0, 100.0)] {
            let id = scene.insert(SceneNode {
                stroke: Some(border(&[5.0, 3.0])),
                ..node
            });
            let list = built(&mut scene);
            assert_eq!((list.sdf.len(), list.slug.len()), (0, 1));
            // Both parts are in one instance, so they fade together.
            let [fill, stroke] = [list.slug[0].fill_shape, list.slug[0].stroke_shape];
            assert!(fill[1] != 0 && stroke[1] != 0);
            assert_eq!(list.slug[0].position, position_code(StrokePosition::Inside));

            // Without gaps, they are as fast as ever.
            for solid in [&[][..], &[0.0], &[5.0, -1.0]] {
                scene.update(id, |node| node.stroke = Some(border(solid)));
                let list = built(&mut scene);
                assert_eq!((list.sdf.len(), list.slug.len()), (1, 0), "{solid:?}");
            }
            scene.clear();
        }

        // The backdrop of a frame stays below its border.
        scene.insert(SceneNode {
            stroke: Some(border(&[5.0, 3.0])),
            ..frame(Affine2D::identity())
        });
        let list = built(&mut scene);
        let kinds: Vec<_> = batches(&list).iter().map(|batch| batch.kind).collect();
        assert_eq!(kinds, [BatchKind::Sdf, BatchKind::Slug]);
    }

    #[test]
    fn nodes_without_pixels_are_skipped() {
        let mut scene = Scene::new();
        scene.insert(SceneNode {
            opacity: 0.0,
            ..rect(0.0, 0.0)
        });
        scene.insert(SceneNode {
            transform: Affine2D::scale(0.0, 1.0),
            ..rect(0.0, 0.0)
        });
        scene.insert(filled(Shape::Path(PathData::default()), 0.0, 0.0));
        // Containers keep quiet too, whether they fade or not.
        let group = scene.insert(faded(SceneNode::new(Shape::Group)));
        scene.insert(within(group, SceneNode::new(Shape::Group)));
        assert!(built(&mut scene).commands.is_empty());
    }

    #[test]
    fn images_batch_by_their_texture() {
        let mut scene = Scene::new();
        for (id, x) in [(1, 0.0), (1, 20.0), (2, 40.0)] {
            scene.insert(image(id, x));
        }
        scene.insert(rect(60.0, 0.0));
        let list = built(&mut scene);
        let kinds: Vec<_> = batches(&list).iter().map(|b| (b.kind, b.count)).collect();
        let [one, two] = [1, 2].map(BatchKind::Image);
        assert_eq!(kinds, [(one, 2), (two, 1), (BatchKind::Sdf, 1)]);
        assert_eq!(list.images[1].translate, [20.0, 0.0]);

        // Frames clip them like anything else.
        let mut scene = Scene::new();
        let parent = scene.insert(frame(Affine2D::identity()));
        scene.insert(within(parent, image(1, 95.0)));
        assert_eq!(batches(&built(&mut scene))[1].clip, 1);
    }

    #[test]
    fn only_groups_with_several_items_are_isolated() {
        let mut scene = Scene::new();
        scene.insert(rect(0.0, 50.0));
        let group = scene.insert(faded(SceneNode::new(Shape::Group)));
        scene.insert(within(group, rect(0.0, 0.0)));
        scene.insert(rect(0.0, 60.0));
        // A single child fades on its own, and still shares a batch with its neighbors.
        let list = built(&mut scene);
        assert_eq!(outline(&list), "3");
        assert_eq!(list.sdf[1].opacity, 0.5);

        let second = scene.insert(within(group, faded(rect(5.0, 0.0))));
        let list = built(&mut scene);
        assert_eq!(outline(&list), "1 0.5( 2 ) 1");
        let opacities: Vec<f32> = list.sdf.iter().map(|sdf| sdf.opacity).collect();
        assert_eq!(opacities, [1.0, 1.0, 0.5, 1.0]);
        let DrawCommand::PushGroup(pushed) = list.commands[1] else {
            panic!("expected a group");
        };
        assert_eq!(pushed.bounds, Aabb::from_xywh(0.0, 0.0, 15.0, 10.0));

        // Off screen nodes do not count.
        scene.set_transform(second, Affine2D::translate(9000.0, 0.0));
        assert_eq!(outline(&built(&mut scene)), "3");
        scene.set_transform(second, Affine2D::identity());
        scene.update(group, |node| node.opacity = 1.0);
        assert_eq!(outline(&built(&mut scene)), "4");
        scene.update(group, |node| node.opacity = 0.0);
        assert_eq!(outline(&built(&mut scene)), "2");
    }

    #[test]
    fn nested_groups_collapse_where_they_can() {
        let mut scene = Scene::new();
        let outer = scene.insert(faded(SceneNode::new(Shape::Group)));
        let inner = scene.insert(within(outer, faded(SceneNode::new(Shape::Group))));
        for x in [0.0, 5.0] {
            scene.insert(within(inner, rect(x, 0.0)));
        }
        assert_eq!(outline(&built(&mut scene)), "0.25( 2 )");
        scene.insert(within(outer, rect(50.0, 0.0)));
        let list = built(&mut scene);
        assert_eq!(outline(&list), "0.5( 0.5( 2 ) 1 )");
        let DrawCommand::PushGroup(pushed) = list.commands[0] else {
            panic!("expected a group");
        };
        assert_eq!(pushed.bounds, Aabb::from_xywh(0.0, 0.0, 60.0, 10.0));
        // Goes back out to a group that was open before, and into a new one.
        let last = scene.insert(within(outer, faded(SceneNode::new(Shape::Group))));
        scene.insert(within(last, triangle(true)));
        scene.insert(within(last, image(1, 0.0)));
        let list = built(&mut scene);
        assert_eq!(outline(&list), "0.5( 0.5( 2 ) 1 0.5( 1 1 ) )");
    }

    #[test]
    fn faded_frames_take_their_backdrop_along() {
        let mut scene = Scene::new();
        let parent = scene.insert(faded(frame(Affine2D::identity())));
        let list = built(&mut scene);
        assert_eq!(outline(&list), "1");
        assert_eq!(list.sdf[0].opacity, 0.5);
        // Border and backdrop are two instances.
        scene.update(parent, |node| {
            node.stroke = Some(Stroke::new(Color::BLACK, 2.0));
        });
        assert_eq!(outline(&built(&mut scene)), "0.5( 2 )");
        scene.update(parent, |node| node.stroke = None);
        scene.insert(within(parent, rect(95.0, 0.0)));
        let list = built(&mut scene);
        assert_eq!(outline(&list), "0.5( 1 1 )");
        assert!(list.sdf.iter().all(|sdf| sdf.opacity == 1.0));
    }

    #[test]
    fn rounded_frames_clip_with_a_mask() {
        let mut scene = Scene::new();
        let mut rounded = frame(Affine2D::identity());
        if let Shape::Frame { radii, .. } = &mut rounded.shape {
            *radii = [80.0, 80.0, 0.0, 0.0];
        }
        let parent = scene.insert(rounded);
        scene.insert(within(parent, rect(20.0, 20.0)));
        let list = built(&mut scene);
        let fitted = [50.0, 50.0, 0.0, 0.0];
        assert_eq!(list.sdf[0].radii, fitted);
        let clip = &list.clips[batches(&list)[1].clip];
        assert_eq!(clip.scissor, Aabb::from_xywh(0.0, 0.0, 100.0, 100.0));
        assert_eq!(list.masks[clip.masks.clone()][0].radii, fitted);
    }

    #[test]
    fn full_atlases_start_over_with_visible_shapes() {
        let mut scene = Scene::new();
        let mut list = DrawList::default();
        let id = scene.insert(triangle(true));
        let row_limit = 64;
        for i in 0..1200u16 {
            let stop = |position, color| GradientStop { position, color };
            let paint = Paint::LinearGradient(LinearGradient {
                start: Vec2::ZERO,
                end: Vec2::new(1.0, 0.0),
                stops: vec![
                    stop(f32::from(i) / 1200.0, Color::BLACK),
                    stop(1.0, Color::WHITE),
                ],
                transform: Affine2D::identity(),
            });
            scene.update(id, |node| node.fill = Some(paint));
            list.update(&mut scene, &camera(), Slack::LIVE, row_limit);
        }
        assert_eq!(list.cache.epoch(), 1);
        assert!(list.cache.gradients.height() < row_limit);
        assert_eq!((list.slug.len(), list.cache.slug.curves.len()), (1, 6));
    }

    #[test]
    fn clipped_groups_keep_their_mask_even_with_one_child() {
        let mut scene = Scene::new();
        let clip_path = PathData::ellipse(40.0, 40.0);
        let group = scene.insert(SceneNode {
            transform: Affine2D::translate(50.0, 50.0),
            clip_path: Some(clip_path),
            ..SceneNode::new(Shape::Group)
        });
        scene.insert(within(group, rect(-40.0, -40.0)));
        let list = built(&mut scene);
        assert_eq!(outline(&list), "1( 1 )");
        match list.commands[0] {
            DrawCommand::PushGroup(group) => {
                assert!(group.clip_mask.is_some());
                assert!(!group.clip_empty);
            }
            other => panic!("expected PushGroup, got {other:?}"),
        }
    }

    #[test]
    fn blend_modes_and_effects_isolate_single_nodes_and_expand_bounds() {
        let mut scene = Scene::new();
        scene.insert(SceneNode {
            blend_mode: BlendMode::Multiply,
            effects: vec![Effect::DropShadow {
                dx: 10.0,
                dy: 20.0,
                blur: 5.0,
                spread: 2.0,
                color: Color::BLACK,
            }],
            ..rect(50.0, 50.0)
        });
        let list = built(&mut scene);
        assert_eq!(outline(&list), "1( 1 )");
        match list.commands[0] {
            DrawCommand::PushGroup(group) => {
                assert_eq!(group.blend_mode, BlendMode::Multiply);
                assert_eq!(group.effects_len, 1);
                // Base rect is 50..60, shadow shifts to 60..70 / 70..80 and expands by 2 + 15 = 17.
                assert!(group.bounds.max.x >= 87.0);
                assert!(group.bounds.max.y >= 97.0);
            }
            other => panic!("expected PushGroup, got {other:?}"),
        }
    }
}
