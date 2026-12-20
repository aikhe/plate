use std::cell::{OnceCell, RefCell};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use plate_math::{Aabb, Affine2D, Vec2};

use crate::{
    sdf,
    text::{layout_text, TextLayout},
    FontData, FontError, NodeId, PathData, SceneNode, Shape, SpatialIndex, Stroke,
};

/// Retained scene graph.
///
/// Nodes are replaced rather than mutated in place, so every edit is compared with what it
/// replaces. Edits that change nothing cost nothing downstream.
#[derive(Clone, Debug)]
pub struct Scene {
    entries: HashMap<NodeId, Entry>,
    /// `(parent, child)` pairs. Parents may not exist yet.
    edges: BTreeSet<(NodeId, NodeId)>,
    fonts: HashMap<u32, FontData>,
    next_id: u64,
    next_order: u64,
    version: u64,
    structure_version: u64,
    /// Nodes edited since the last [`Scene::clear_dirty`].
    changes: BTreeMap<NodeId, Change>,
    /// Built on the first query after the tree or its order changed.
    layout: OnceCell<Layout>,
    /// Where the layout goes after any other edit, until the next query brings it up to date.
    outdated: RefCell<Option<Layout>>,
}

/// The most drastic edit of a node since the last [`Scene::clear_dirty`], mildest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Change {
    /// Only its transform.
    Moved,
    /// Anything that leaves the outline alone, such as paints and opacity.
    Style,
    /// Its outline, or the node is new.
    Geometry,
}

#[derive(Clone, Debug)]
struct Entry {
    node: SceneNode,
    /// Cached glyph outline path for [`Shape::Text`] nodes.
    text_path: Option<PathData>,
    local_bounds: Aabb,
    order: u64,
}

/// Visible nodes in draw order, with inherited state applied.
#[derive(Clone, Debug)]
struct Layout {
    /// Every node directly precedes its descendants.
    nodes: Vec<ResolvedNode>,
    /// What each of `nodes` was resolved from.
    sources: Vec<Source>,
    slots: HashMap<NodeId, usize>,
    index: SpatialIndex,
    /// Slots of edited nodes, whose subtrees have to be resolved again.
    stale: BTreeSet<usize>,
}

/// A visible node with everything it inherits from its ancestors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedNode {
    pub id: NodeId,
    /// Local space to world space.
    pub world: Affine2D,
    /// Own opacity multiplied by every ancestor's.
    pub opacity: f32,
    /// Nearest ancestor that fades as a whole, see [`SceneNode::is_isolated`]. Follow its own
    /// `group` for the next one.
    pub group: Option<NodeId>,
    /// Opacity within that group: `opacity` without the share of the group and those around it.
    pub group_opacity: f32,
    /// World bounds including stroke, cut to clipping frames.
    pub bounds: Aabb,
    /// Nearest ancestor frame that clips this node. Follow its own `clip` for the next one.
    pub clip: Option<NodeId>,
}

/// A node's own share of its resolved state.
#[derive(Clone, Copy, Debug)]
struct Source {
    /// Slot of the parent.
    parent: Option<usize>,
    transform: Affine2D,
    opacity: f32,
    is_isolated: bool,
    bounds: Aabb,
    /// Local area that a clipping frame leaves to its children.
    clip: Option<Aabb>,
    /// World area that all clipping frames leave to the children.
    clip_bounds: Aabb,
}

/// What a node passes down to its children.
#[derive(Clone, Copy)]
struct Inherited {
    world: Affine2D,
    opacity: f32,
    group: Option<NodeId>,
    group_opacity: f32,
    clip: Option<NodeId>,
    clip_bounds: Aabb,
}

impl Inherited {
    const ROOT: Self = Self {
        world: Affine2D::identity(),
        opacity: 1.0,
        group: None,
        group_opacity: 1.0,
        clip: None,
        clip_bounds: Aabb::INFINITE,
    };
}

impl Source {
    fn new(entry: &Entry, parent: Option<usize>) -> Self {
        let node = &entry.node;
        let frame_clip =
            matches!(node.shape, Shape::Frame { clip: true, .. }).then(|| node.shape.bounds());
        let path_clip = node.clip_path.as_ref().map(PathData::bounds);
        let clip = match (frame_clip, path_clip) {
            (Some(a), Some(b)) => Some(a.intersection(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Self {
            parent,
            transform: node.transform,
            opacity: node.opacity,
            is_isolated: node.is_isolated(),
            bounds: entry.local_bounds,
            clip,
            clip_bounds: Aabb::INFINITE,
        }
    }

    fn resolve(&self, id: NodeId, parent: &Inherited) -> (ResolvedNode, Inherited) {
        let world = parent.world * self.transform;
        let node = ResolvedNode {
            id,
            world,
            opacity: parent.opacity * self.opacity,
            group: parent.group,
            group_opacity: parent.group_opacity * self.opacity,
            bounds: world
                .transform_aabb(self.bounds)
                .intersection(parent.clip_bounds),
            clip: parent.clip,
        };
        let clip_bounds = self.clip.map_or(parent.clip_bounds, |area| {
            world.transform_aabb(area).intersection(parent.clip_bounds)
        });
        (node, self.pass_down(&node, clip_bounds))
    }

    /// What children get from a node resolved from this.
    fn pass_down(&self, node: &ResolvedNode, clip_bounds: Aabb) -> Inherited {
        let (group, group_opacity) = if self.is_isolated {
            (Some(node.id), 1.0)
        } else {
            (node.group, node.group_opacity)
        };
        Inherited {
            world: node.world,
            opacity: node.opacity,
            group,
            group_opacity,
            clip: self.clip.map_or(node.clip, |_| Some(node.id)),
            clip_bounds,
        }
    }
}

impl Layout {
    /// What the node in a slot passes down, or what roots start with.
    fn inherited(&self, parent: Option<usize>) -> Inherited {
        let Some(slot) = parent else {
            return Inherited::ROOT;
        };
        let source = &self.sources[slot];
        source.pass_down(&self.nodes[slot], source.clip_bounds)
    }

    /// Slots of a node and all of its descendants.
    fn subtree(&self, slot: usize) -> Range<usize> {
        let below = &self.sources[slot + 1..];
        let count = below
            .iter()
            .take_while(|source| source.parent.is_some_and(|parent| parent >= slot))
            .count();
        slot..slot + 1 + count
    }

    /// Resolves the subtrees of all edited nodes again.
    fn refresh(&mut self) {
        let mut end = 0;
        for slot in std::mem::take(&mut self.stale) {
            // Skips nodes below one that was just refreshed.
            if slot >= end {
                end = self.refresh_subtree(slot);
            }
        }
    }

    /// Returns the slot after the last descendant.
    fn refresh_subtree(&mut self, slot: usize) -> usize {
        let slots = self.subtree(slot);
        for slot in slots.clone() {
            let inherited = self.inherited(self.sources[slot].parent);
            let (node, passed) = self.sources[slot].resolve(self.nodes[slot].id, &inherited);
            self.nodes[slot] = node;
            self.sources[slot].clip_bounds = passed.clip_bounds;
        }
        let bounds = self.nodes[slots.clone()].iter().map(|node| node.bounds);
        self.index.update(slots.start, bounds);
        slots.end
    }
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            edges: BTreeSet::new(),
            fonts: HashMap::new(),
            next_id: 1,
            next_order: 0,
            version: 0,
            structure_version: 0,
            changes: BTreeMap::new(),
            layout: OnceCell::new(),
            outdated: RefCell::default(),
        }
    }
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a TrueType/OpenType font under `font_id`. Any existing text nodes
    /// referencing `font_id` are immediately reshaped and marked dirty.
    pub fn register_font(&mut self, font_id: u32, bytes: Vec<u8>) -> Result<(), FontError> {
        let font = FontData::parse(bytes)?;
        self.fonts.insert(font_id, font);
        self.refresh_font_users(font_id);
        Ok(())
    }

    /// Removes a font. Text nodes referencing `font_id` stop drawing until a font is registered
    /// under that ID again.
    pub fn remove_font(&mut self, font_id: u32) -> bool {
        if self.fonts.remove(&font_id).is_none() {
            return false;
        }
        self.refresh_font_users(font_id);
        true
    }

    pub fn has_font(&self, font_id: u32) -> bool {
        self.fonts.contains_key(&font_id)
    }

    /// Cached shaped outline for a [`Shape::Text`] node, if its font is registered.
    pub fn text_path(&self, id: NodeId) -> Option<&PathData> {
        self.entries.get(&id)?.text_path.as_ref()
    }

    fn shape_text(&self, shape: &Shape) -> Option<PathData> {
        let Shape::Text {
            font_id,
            text,
            font_size,
            line_height,
            letter_spacing,
            max_width,
            align,
        } = shape
        else {
            return None;
        };
        let font = self.fonts.get(font_id)?;
        Some(layout_text(
            font,
            TextLayout {
                text,
                font_size: *font_size,
                line_height: *line_height,
                letter_spacing: *letter_spacing,
                max_width: *max_width,
                align: *align,
            },
        ))
    }

    fn refresh_font_users(&mut self, font_id: u32) {
        let affected: Vec<NodeId> = self
            .entries
            .iter()
            .filter_map(|(&id, entry)| match entry.node.shape {
                Shape::Text { font_id: fid, .. } if fid == font_id => Some(id),
                _ => None,
            })
            .collect();
        for id in affected {
            let text_path = self.shape_text(&self.entries[&id].node.shape);
            let local_bounds = self.entries[&id]
                .node
                .local_bounds_with_outline(text_path.as_ref());
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.text_path = text_path;
                entry.local_bounds = local_bounds;
            }
            self.touch(id, Change::Geometry);
            self.outdate(id);
        }
    }

    /// Adds a node under a new ID.
    pub fn insert(&mut self, node: SceneNode) -> NodeId {
        // Only collides once a caller has used the last possible ID.
        while self.entries.contains_key(&NodeId(self.next_id)) {
            self.next_id = self.next_id.wrapping_add(1).max(1);
        }
        let id = NodeId(self.next_id);
        self.upsert(id, node);
        id
    }

    /// Adds or replaces a node under a caller-chosen ID. Returns whether anything changed.
    /// Replacing keeps the original insertion order.
    pub fn upsert(&mut self, id: NodeId, mut node: SceneNode) -> bool {
        node.id = id;
        if !self.entries.contains_key(&id) {
            if let Some(parent) = node.parent {
                self.edges.insert((parent, id));
            }
            let text_path = self.shape_text(&node.shape);
            let local_bounds = node.local_bounds_with_outline(text_path.as_ref());
            self.entries.insert(
                id,
                Entry {
                    text_path,
                    local_bounds,
                    node,
                    order: self.next_order,
                },
            );
            self.next_id = self.next_id.max(id.0.saturating_add(1));
            self.next_order += 1;
            self.touch(id, Change::Geometry);
            self.restructure();
            return true;
        }

        let old = &self.entries[&id].node;
        if *old == node {
            return false;
        }
        let shape_changed = old.shape != node.shape;
        let outline_changed = shape_changed
            || old.clip_path != node.clip_path
            || old.effects != node.effects
            || !same_outline(old.stroke.as_ref(), node.stroke.as_ref());
        let structure_changed =
            old.parent != node.parent || old.z_order != node.z_order || old.visible != node.visible;
        let style_changed = old.opacity != node.opacity
            || old.fill != node.fill
            || old.stroke != node.stroke
            || old.blend_mode != node.blend_mode;
        let change = if outline_changed {
            Change::Geometry
        } else if style_changed || structure_changed {
            Change::Style
        } else {
            Change::Moved
        };

        if old.parent != node.parent {
            if let Some(parent) = old.parent {
                self.edges.remove(&(parent, id));
            }
            if let Some(parent) = node.parent {
                self.edges.insert((parent, id));
            }
        }
        let new_text_path = shape_changed.then(|| self.shape_text(&node.shape));
        let entry = self.entries.get_mut(&id).unwrap();
        if let Some(text_path) = new_text_path {
            entry.text_path = text_path;
        }
        if outline_changed {
            entry.local_bounds = node.local_bounds_with_outline(entry.text_path.as_ref());
        }
        entry.node = node;
        self.touch(id, change);
        if structure_changed {
            self.restructure();
        } else {
            self.outdate(id);
        }
        true
    }

    /// Edits a copy of a node and stores it. Returns whether anything changed.
    /// Use [`Scene::set_transform`] for dragging, which skips the copy.
    pub fn update(&mut self, id: NodeId, edit: impl FnOnce(&mut SceneNode)) -> bool {
        let Some(mut node) = self.get(id).cloned() else {
            return false;
        };
        edit(&mut node);
        self.upsert(id, node)
    }

    /// Moves a node. Returns whether anything changed. The next query only updates its subtree.
    pub fn set_transform(&mut self, id: NodeId, transform: Affine2D) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        if entry.node.transform == transform {
            return false;
        }
        entry.node.transform = transform;
        self.touch(id, Change::Moved);
        self.outdate(id);
        true
    }

    /// Removes a node and all of its descendants. Returns whether the node existed.
    pub fn remove(&mut self, id: NodeId) -> bool {
        if !self.entries.contains_key(&id) {
            return false;
        }
        let mut pending = vec![id];
        while let Some(id) = pending.pop() {
            let Some(entry) = self.entries.remove(&id) else {
                continue;
            };
            self.changes.remove(&id);
            if let Some(parent) = entry.node.parent {
                self.edges.remove(&(parent, id));
            }
            pending.extend(self.children(id));
        }
        self.version += 1;
        self.restructure();
        true
    }

    /// Removes every node. IDs already used stay retired.
    pub fn clear(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        self.entries.clear();
        self.edges.clear();
        self.changes.clear();
        self.version += 1;
        self.restructure();
    }

    pub fn get(&self, id: NodeId) -> Option<&SceneNode> {
        self.entries.get(&id).map(|entry| &entry.node)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Every node, in no particular order.
    pub fn nodes(&self) -> impl Iterator<Item = &SceneNode> {
        self.entries.values().map(|entry| &entry.node)
    }

    /// Direct children, in ID order.
    pub fn children(&self, id: NodeId) -> impl Iterator<Item = NodeId> + '_ {
        self.edges
            .range((id, NodeId(0))..=(id, NodeId(u64::MAX)))
            .map(|(_, child)| *child)
    }

    /// Increases with every change, including removals.
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Increases only when nodes are added, removed, shown, hidden, reordered, or reparented.
    pub fn structure_version(&self) -> u64 {
        self.structure_version
    }

    /// Nodes edited since the last [`Scene::clear_dirty`], in ID order.
    /// Descendants are not listed when only an ancestor changed.
    pub fn changes(&self) -> impl Iterator<Item = (NodeId, Change)> + '_ {
        self.changes.iter().map(|(id, change)| (*id, *change))
    }

    /// Nodes whose outline changed and needs repacking: the shape, or the stroke's width,
    /// position, join, cap, miter limit, or dashes.
    pub fn geometry_dirty(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.changes()
            .filter(|(_, change)| *change == Change::Geometry)
            .map(|(id, _)| id)
    }

    /// Nodes with any change at all, including new nodes and geometry changes.
    /// Descendants are not listed when only an ancestor changed.
    pub fn style_dirty(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.changes().map(|(id, _)| id)
    }

    /// Marks every node as consumed by the renderer.
    pub fn clear_dirty(&mut self) {
        self.changes.clear();
    }

    /// Inherited state of a node, or `None` when it is hidden or missing.
    pub fn resolved(&self, id: NodeId) -> Option<&ResolvedNode> {
        let layout = self.layout();
        layout.slots.get(&id).map(|slot| &layout.nodes[*slot])
    }

    /// Local space to world space. Unlike [`Scene::resolved`], this stays fast after moving a node
    /// with many descendants, and includes hidden nodes. Must not be used on parent cycles.
    pub fn world_transform(&self, id: NodeId) -> Option<Affine2D> {
        let node = self.get(id)?;
        let parent = node.parent.and_then(|parent| self.world_transform(parent));
        Some(parent.unwrap_or_default() * node.transform)
    }

    /// Position of a node among all visible ones, lowest first. `None` when it is hidden or missing.
    pub fn draw_index(&self, id: NodeId) -> Option<usize> {
        self.layout().slots.get(&id).copied()
    }

    /// Positions of a visible node and its descendants among all visible ones. Empty when the node is
    /// hidden or missing.
    pub fn draw_range(&self, id: NodeId) -> Range<usize> {
        let layout = self.layout();
        layout
            .slots
            .get(&id)
            .map_or(0..0, |slot| layout.subtree(*slot))
    }

    /// Nearest to outermost ancestor that fades as a whole, starting at `group`.
    pub fn groups_from(&self, group: Option<NodeId>) -> impl Iterator<Item = &ResolvedNode> {
        let resolve = |id: Option<NodeId>| id.and_then(|id| self.resolved(id));
        std::iter::successors(resolve(group), move |group| resolve(group.group))
    }

    /// A visible node and its descendants in draw order, resolved as if nothing above them clipped.
    pub fn resolve_unclipped(&self, id: NodeId) -> Vec<ResolvedNode> {
        let layout = self.layout();
        let Some(&top) = layout.slots.get(&id) else {
            return Vec::new();
        };
        let above = Inherited {
            clip: None,
            clip_bounds: Aabb::INFINITE,
            ..layout.inherited(layout.sources[top].parent)
        };
        let slots = layout.subtree(top);
        let mut passed_down: Vec<Inherited> = Vec::with_capacity(slots.len());
        slots
            .map(|slot| {
                let source = &layout.sources[slot];
                let parent = source.parent.filter(|parent| *parent >= top);
                let inherited = parent.map_or(above, |parent| passed_down[parent - top]);
                let (node, passed) = source.resolve(layout.nodes[slot].id, &inherited);
                passed_down.push(passed);
                node
            })
            .collect()
    }

    /// Visible nodes touching `view`, in draw order.
    pub fn query_visible(&self, view: Aabb) -> Vec<NodeId> {
        self.resolved_in(view).map(|node| node.id).collect()
    }

    /// Number of nodes [`Scene::query_visible`] would return.
    pub fn count_visible(&self, view: Aabb) -> usize {
        self.layout().index.count(view)
    }

    /// World bounds of all visible nodes.
    pub fn bounds(&self) -> Aabb {
        self.layout().index.extent()
    }

    /// Topmost visible node with painted pixels at a world point. Nodes without fill or stroke are
    /// skipped, except frames and images, which always count as solid. Groups are never hit, and
    /// images only while their opacity is above zero.
    pub fn hit_test(&self, world_point: Vec2) -> Option<NodeId> {
        self.hits(world_point, 0.0).next()
    }

    /// Like [`Scene::hit_test`], but strokes are hit up to `tolerance_world` away from their middle
    /// if they are thinner than that. Fills stay exact, and so do clips.
    pub fn hit_test_with_tolerance(
        &self,
        world_point: Vec2,
        tolerance_world: f32,
    ) -> Option<NodeId> {
        self.hits(world_point, tolerance_world).next()
    }

    /// Every node that [`Scene::hit_test_with_tolerance`] could return, topmost first.
    pub fn hit_test_all(&self, world_point: Vec2, tolerance_world: f32) -> Vec<NodeId> {
        self.hits(world_point, tolerance_world).collect()
    }

    /// Nodes hit at a world point, topmost first. Negative tolerances and NaN count as zero.
    fn hits(&self, world_point: Vec2, tolerance: f32) -> impl Iterator<Item = NodeId> + '_ {
        let tolerance = tolerance.max(0.0);
        self.resolved_in(Aabb::from_points([world_point]).expand(tolerance))
            .rev()
            .filter(move |resolved| {
                let entry = &self.entries[&resolved.id];
                let node = &entry.node;
                let text_outline = entry.text_path.as_ref();
                let is_faded_image =
                    matches!(node.shape, Shape::Image { .. }) && resolved.opacity <= 0.0;
                !is_faded_image
                    && resolved.world.inverse().is_some_and(|inverse| {
                        let point = inverse.transform_point(world_point);
                        node.contains_local_with_outline(point, text_outline)
                            || tolerance > 0.0
                                && node.is_near_stroke_with_outline(
                                    point,
                                    &resolved.world,
                                    tolerance,
                                    text_outline,
                                )
                    })
                    && self.inside_clips(resolved, world_point)
            })
            .map(|node| node.id)
    }

    /// Visible nodes touching a marquee, in draw order. Tests each node's own oriented box, so
    /// empty corners around rotated shapes are not selected.
    pub fn query_rect(&self, world_rect: Aabb) -> Vec<NodeId> {
        self.resolved_in(world_rect)
            .filter(|node| {
                node.world.inverse().is_none_or(|inverse| {
                    inverse
                        .transform_aabb(world_rect)
                        .intersects(self.entries[&node.id].local_bounds)
                })
            })
            .map(|node| node.id)
            .collect()
    }

    /// Visible nodes whose world bounds touch `area`, in draw order.
    pub fn resolved_in(&self, area: Aabb) -> impl DoubleEndedIterator<Item = &ResolvedNode> {
        let layout = self.layout();
        layout
            .index
            .query(area)
            .into_iter()
            .map(|slot| &layout.nodes[slot as usize])
    }

    /// Checks a point against every clipping ancestor.
    fn inside_clips(&self, node: &ResolvedNode, world_point: Vec2) -> bool {
        std::iter::successors(node.clip, |id| self.resolved(*id)?.clip).all(|id| {
            let inverse = self
                .resolved(id)
                .and_then(|clipper| clipper.world.inverse());
            let Some(inverse) = inverse else {
                return false;
            };
            let point = inverse.transform_point(world_point);
            let clipper = &self.entries[&id].node;
            let frame_ok = match clipper.shape {
                Shape::Frame {
                    width,
                    height,
                    radii,
                    clip: true,
                    ..
                } => sdf::rounded_rect(point, width, height, radii) <= 0.0,
                _ => true,
            };
            let path_ok = clipper
                .clip_path
                .as_ref()
                .is_none_or(|path| path.contains(point));
            frame_ok && path_ok
        })
    }

    /// Records an edit.
    fn touch(&mut self, id: NodeId, change: Change) {
        self.version += 1;
        let recorded = self.changes.entry(id).or_insert(change);
        *recorded = change.max(*recorded);
    }

    /// Drops the layout after the tree or its order changed.
    fn restructure(&mut self) {
        self.structure_version += 1;
        self.layout.take();
        self.outdated.take();
    }

    /// Keeps the layout for later after an edit that kept the node's place in the tree.
    fn outdate(&mut self, id: NodeId) {
        let outdated = self.outdated.get_mut();
        if let Some(layout) = self.layout.take() {
            *outdated = Some(layout);
        }
        let Some(layout) = outdated else {
            return;
        };
        // Hidden nodes have no slot.
        if let Some(&slot) = layout.slots.get(&id) {
            layout.sources[slot] = Source::new(&self.entries[&id], layout.sources[slot].parent);
            layout.stale.insert(slot);
        }
    }

    fn layout(&self) -> &Layout {
        self.layout.get_or_init(|| match self.outdated.take() {
            Some(mut layout) => {
                layout.refresh();
                layout
            }
            None => self.build_layout(),
        })
    }

    /// Walks the tree from its roots. Parent cycles have no root, so they are never drawn.
    fn build_layout(&self) -> Layout {
        // Topmost first, so popping the stack draws from the bottom up.
        let sort = |siblings: &mut Vec<&Entry>| {
            siblings.sort_unstable_by_key(|entry| Reverse((entry.node.z_order, entry.order)));
        };

        let mut roots: Vec<&Entry> = self
            .entries
            .values()
            .filter(|entry| {
                let parent = entry.node.parent;
                parent.is_none_or(|parent| !self.entries.contains_key(&parent))
            })
            .collect();
        sort(&mut roots);

        let mut stack: Vec<(&Entry, Option<usize>, Inherited)> = roots
            .into_iter()
            .map(|entry| (entry, None, Inherited::ROOT))
            .collect();
        let mut nodes = Vec::with_capacity(self.entries.len());
        let mut sources = Vec::with_capacity(self.entries.len());

        while let Some((entry, parent, inherited)) = stack.pop() {
            if !entry.node.visible {
                continue;
            }
            let id = entry.node.id;
            let source = Source::new(entry, parent);
            let (node, passed) = source.resolve(id, &inherited);
            let slot = nodes.len();
            nodes.push(node);
            sources.push(Source {
                clip_bounds: passed.clip_bounds,
                ..source
            });

            let mut children: Vec<&Entry> = self
                .children(id)
                .filter_map(|child| self.entries.get(&child))
                .collect();
            sort(&mut children);
            let children = children.into_iter();
            stack.extend(children.map(|entry| (entry, Some(slot), passed)));
        }

        Layout {
            slots: nodes
                .iter()
                .enumerate()
                .map(|(slot, node)| (node.id, slot))
                .collect(),
            index: SpatialIndex::build(nodes.iter().map(|node| node.bounds).collect()),
            nodes,
            sources,
            stale: BTreeSet::new(),
        }
    }
}

fn same_outline(a: Option<&Stroke>, b: Option<&Stroke>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.same_outline(b),
        (None, None) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FillRule, PathBuilder, PathData, StrokeCap, StrokePosition};
    use plate_math::Color;
    use std::f32::consts::FRAC_PI_4;

    const fn v(x: f32, y: f32) -> Vec2 {
        Vec2::new(x, y)
    }

    fn filled(shape: Shape) -> SceneNode {
        SceneNode {
            fill: Some(Color::BLACK.into()),
            ..SceneNode::new(shape)
        }
    }

    fn rect_at(x: f32, y: f32, width: f32, height: f32) -> SceneNode {
        SceneNode {
            transform: Affine2D::translate(x, y),
            ..filled(Shape::Rect {
                width,
                height,
                radii: [0.0; 4],
            })
        }
    }

    fn frame(width: f32, height: f32, clip: bool) -> SceneNode {
        SceneNode::new(Shape::Frame {
            width,
            height,
            radii: [0.0; 4],
            background: None,
            clip,
            show_checkerboard: false,
        })
    }

    /// Two nested squares wound the same way.
    fn nested_squares(fill_rule: FillRule) -> PathData {
        let mut builder = PathBuilder::new();
        for (min, max) in [(0.0, 30.0), (10.0, 20.0)] {
            builder
                .move_to(v(min, min))
                .line_to(v(max, min))
                .line_to(v(max, max))
                .line_to(v(min, max))
                .close();
        }
        builder.fill_rule(fill_rule).build()
    }

    #[test]
    fn ids_are_never_reused() {
        let mut scene = Scene::new();
        let node = || rect_at(0.0, 0.0, 1.0, 1.0);
        let first = scene.insert(node());
        assert_eq!(scene.get(first).unwrap().id, first);
        assert!(scene.remove(first));
        assert!(!scene.remove(first));
        assert_ne!(scene.insert(node()), first);

        scene.upsert(NodeId(500), node());
        assert_eq!(scene.insert(node()), NodeId(501));

        scene.upsert(NodeId(u64::MAX), node());
        let wrapped = scene.insert(node());
        assert_ne!(wrapped, NodeId(u64::MAX));
        assert_ne!(wrapped, NodeId(0));
        assert_eq!(scene.len(), 5);
    }

    #[test]
    fn dirty_flags_track_what_changed() {
        let mut scene = Scene::new();
        let id = scene.insert(rect_at(0.0, 0.0, 10.0, 10.0));
        assert_eq!(scene.geometry_dirty().collect::<Vec<_>>(), [id]);
        scene.clear_dirty();

        let version = scene.version();
        assert!(!scene.upsert(id, rect_at(0.0, 0.0, 10.0, 10.0)));
        assert!(!scene.set_transform(id, Affine2D::identity()));
        assert_eq!(scene.version(), version);
        assert_eq!(scene.style_dirty().count(), 0);

        assert!(scene.update(id, |node| node.fill = Some(Color::WHITE.into())));
        assert!(scene.version() > version);
        assert_eq!(scene.style_dirty().count(), 1);
        assert_eq!(scene.geometry_dirty().count(), 0);

        scene.update(id, |node| {
            node.stroke = Some(Stroke::new(Color::BLACK, 2.0));
        });
        assert_eq!(scene.geometry_dirty().count(), 1);
    }

    #[test]
    fn removal_takes_the_subtree() {
        let mut scene = Scene::new();
        let parent = scene.insert(frame(10.0, 10.0, false));
        let child = scene.insert(SceneNode {
            parent: Some(parent),
            ..frame(5.0, 5.0, false)
        });
        scene.insert(SceneNode {
            parent: Some(child),
            ..rect_at(0.0, 0.0, 1.0, 1.0)
        });
        let other = scene.insert(rect_at(0.0, 0.0, 1.0, 1.0));
        scene.remove(parent);
        assert_eq!(scene.query_visible(Aabb::INFINITE), [other]);
        assert_eq!(scene.len(), 1);
    }

    #[test]
    fn reparenting_moves_the_node() {
        let mut scene = Scene::new();
        let [a, b] = [0.0, 100.0].map(|x| {
            scene.insert(SceneNode {
                transform: Affine2D::translate(x, 0.0),
                ..frame(10.0, 10.0, false)
            })
        });
        let child = scene.insert(SceneNode {
            parent: Some(a),
            ..rect_at(1.0, 0.0, 1.0, 1.0)
        });
        scene.update(child, |node| node.parent = Some(b));
        assert_eq!(scene.children(a).count(), 0);
        assert_eq!(scene.children(b).collect::<Vec<_>>(), [child]);
        assert_eq!(scene.resolved(child).unwrap().world.tx, 101.0);
    }

    #[test]
    fn culls_and_keeps_draw_order() {
        let mut scene = Scene::new();
        let top = scene.insert(SceneNode {
            z_order: 5,
            ..rect_at(0.0, 0.0, 10.0, 10.0)
        });
        let first = scene.insert(rect_at(5.0, 5.0, 10.0, 10.0));
        let second = scene.insert(rect_at(5.0, 5.0, 10.0, 10.0));
        let hidden = scene.insert(SceneNode {
            visible: false,
            ..rect_at(0.0, 0.0, 10.0, 10.0)
        });
        let far = scene.insert(rect_at(500.0, 0.0, 10.0, 10.0));

        let view = Aabb::from_xywh(0.0, 0.0, 100.0, 100.0);
        assert_eq!(scene.query_visible(view), [first, second, top]);

        // Editing a node keeps its place among siblings with the same z-order.
        scene.set_transform(first, Affine2D::translate(6.0, 6.0));
        scene.set_transform(far, Affine2D::translate(50.0, 0.0));
        scene.update(hidden, |node| node.visible = true);
        assert_eq!(scene.query_visible(view), [first, second, hidden, far, top]);
    }

    #[test]
    fn children_inherit_from_parents() {
        let mut scene = Scene::new();
        let parent = scene.insert(SceneNode {
            transform: Affine2D::translate(100.0, 0.0) * Affine2D::scale(2.0, 2.0),
            opacity: 0.5,
            ..frame(50.0, 50.0, true)
        });
        // Below its siblings, but still above its parent.
        let child = scene.insert(SceneNode {
            parent: Some(parent),
            z_order: -10,
            opacity: 0.5,
            ..rect_at(40.0, 0.0, 40.0, 10.0)
        });

        let resolved = scene.resolved(child).unwrap();
        assert_eq!(resolved.opacity, 0.25);
        assert_eq!(resolved.clip, Some(parent));
        assert_eq!(resolved.bounds, Aabb::from_xywh(180.0, 0.0, 20.0, 20.0));
        assert_eq!(scene.hit_test(v(190.0, 10.0)), Some(child));
        assert_eq!(scene.hit_test(v(110.0, 10.0)), Some(parent));
        assert_eq!(scene.hit_test(v(210.0, 10.0)), None);

        scene.update(parent, |node| node.visible = false);
        assert!(scene.query_visible(Aabb::INFINITE).is_empty());
    }

    #[test]
    fn rotated_frames_clip_exactly() {
        let mut scene = Scene::new();
        let parent = scene.insert(SceneNode {
            transform: Affine2D::rotate(FRAC_PI_4),
            ..frame(100.0, 100.0, true)
        });
        let child = scene.insert(SceneNode {
            parent: Some(parent),
            ..rect_at(-500.0, -500.0, 1000.0, 1000.0)
        });
        assert_eq!(scene.hit_test(v(0.0, 70.0)), Some(child));
        assert_eq!(scene.hit_test(v(60.0, 10.0)), None);
    }

    #[test]
    fn missing_parents_and_cycles_are_safe() {
        let mut scene = Scene::new();
        let (a, b) = (NodeId(1), NodeId(2));
        let child_of = |parent| SceneNode {
            parent: Some(parent),
            ..rect_at(0.0, 0.0, 10.0, 10.0)
        };
        scene.upsert(b, child_of(a));
        assert_eq!(scene.query_visible(Aabb::INFINITE), [b]);
        scene.upsert(a, child_of(b));
        assert!(scene.query_visible(Aabb::INFINITE).is_empty());
        scene.remove(b);
        assert!(scene.is_empty());
    }

    /// Compares every query with those of a scene that has to build its layout from scratch.
    fn assert_matches_rebuild(scene: &Scene) {
        let mut fresh = scene.clone();
        fresh.restructure();
        assert_eq!(scene.bounds(), fresh.bounds());
        for id in scene.entries.keys() {
            assert_eq!(scene.resolved(*id), fresh.resolved(*id));
            assert_eq!(scene.draw_index(*id), fresh.draw_index(*id));
            assert_eq!(scene.resolve_unclipped(*id), fresh.resolve_unclipped(*id));
            if let Some(resolved) = fresh.resolved(*id) {
                assert_eq!(scene.world_transform(*id), Some(resolved.world));
            }
        }
        let mut areas = vec![Aabb::INFINITE];
        for i in 0..40u8 {
            let (x, y) = (
                f32::from(i % 8) * 60.0 - 90.0,
                f32::from(i / 8) * 80.0 - 90.0,
            );
            areas.push(Aabb::from_xywh(x, y, 45.0, 70.0));
            assert_eq!(scene.hit_test(v(x, y)), fresh.hit_test(v(x, y)));
        }
        for area in areas {
            assert_eq!(scene.query_visible(area), fresh.query_visible(area));
            assert_eq!(scene.query_rect(area), fresh.query_rect(area));
            assert_eq!(scene.count_visible(area), fresh.count_visible(area));
        }
    }

    /// Two artboards with 100 shapes each, some of them cut off, and a frame nested in the first.
    /// Returns the artboards, the nested frame, and a shape in each of the three.
    fn artboards() -> (Scene, [NodeId; 6]) {
        let mut scene = Scene::new();
        let [left, right] = [(0.0, true), (180.0, false)].map(|(x, clip)| {
            scene.insert(SceneNode {
                transform: Affine2D::translate(x, 10.0),
                opacity: 0.5,
                ..frame(150.0, 150.0, clip)
            })
        });
        let nested = scene.insert(SceneNode {
            parent: Some(left),
            transform: Affine2D::translate(40.0, 40.0) * Affine2D::rotate(0.4),
            ..frame(50.0, 50.0, true)
        });
        let [in_left, in_right, in_nested] = [left, right, nested].map(|parent| {
            let shapes = (0..100u8).map(|i| SceneNode {
                parent: Some(parent),
                z_order: i32::from(i % 3),
                ..rect_at(
                    f32::from(i % 10) * 18.0,
                    f32::from(i / 10) * 18.0,
                    14.0,
                    14.0,
                )
            });
            let ids: Vec<NodeId> = shapes.map(|shape| scene.insert(shape)).collect();
            ids[42]
        });
        (scene, [left, right, nested, in_left, in_right, in_nested])
    }

    #[test]
    fn moves_match_a_rebuilt_layout() {
        let (mut scene, ids) = artboards();
        assert_matches_rebuild(&scene);
        let structure = scene.structure_version();
        for (step, turn) in [0.0, 0.3, -0.7, 0.0, 1.5].into_iter().enumerate() {
            for (i, id) in ids.into_iter().enumerate() {
                let (step, i) = (step as f32, i as f32);
                // Far enough to leave clipping frames, and to come back into them.
                let x = if step == 1.0 {
                    900.0
                } else {
                    step * 23.0 - i * 9.0
                };
                let transform = Affine2D::translate(x, i * 11.0 - step) * Affine2D::rotate(turn);
                assert!(scene.set_transform(id, transform));
                assert!(scene.outdated.get_mut().is_some());
                // Some updates cover several moves, also of nodes inside each other.
                if step % 2.0 == 0.0 || i == 5.0 {
                    assert_matches_rebuild(&scene);
                }
            }
        }
        assert_eq!(scene.structure_version(), structure);
    }

    #[test]
    fn edits_in_place_match_a_rebuilt_layout() {
        let (mut scene, [left, _, nested, in_left, ..]) = artboards();
        scene.bounds();
        scene.update(left, |node| node.opacity = 0.2);
        assert_matches_rebuild(&scene);
        scene.update(nested, |node| node.shape = frame(90.0, 20.0, false).shape);
        assert_matches_rebuild(&scene);
        scene.update(in_left, |node| {
            node.stroke = Some(Stroke::new(Color::BLACK, 30.0));
        });
        assert_matches_rebuild(&scene);
        assert!(scene.layout.get().is_some());

        scene.update(nested, |node| node.visible = false);
        scene.bounds();
        scene.set_transform(nested, Affine2D::identity());
        assert_matches_rebuild(&scene);
        scene.remove(in_left);
        assert_matches_rebuild(&scene);
    }

    #[test]
    fn changes_keep_the_most_drastic_edit() {
        let mut scene = Scene::new();
        let id = scene.insert(rect_at(0.0, 0.0, 10.0, 10.0));
        let changes = |scene: &Scene| scene.changes().collect::<Vec<_>>();
        assert_eq!(changes(&scene), [(id, Change::Geometry)]);
        scene.clear_dirty();
        scene.set_transform(id, Affine2D::translate(1.0, 0.0));
        scene.upsert(id, rect_at(2.0, 0.0, 10.0, 10.0));
        assert_eq!(changes(&scene), [(id, Change::Moved)]);
        scene.update(id, |node| node.opacity = 0.5);
        scene.set_transform(id, Affine2D::translate(3.0, 0.0));
        assert_eq!(changes(&scene), [(id, Change::Style)]);
        scene.remove(id);
        assert!(changes(&scene).is_empty());
    }

    #[test]
    fn subtrees_resolve_without_outer_clips() {
        let (scene, [left, _, nested, ..]) = artboards();
        let apart = scene.resolve_unclipped(nested);
        assert_eq!(apart.len(), 101);
        assert_eq!(apart[0].clip, None);
        assert_eq!(apart[0].opacity, 0.5);
        assert_eq!(apart[0].world, scene.resolved(nested).unwrap().world);
        assert!(apart[1..].iter().all(|node| node.clip == Some(nested)));
        // Outermost frames have nothing above them to leave out.
        for node in scene.resolve_unclipped(left) {
            assert_eq!(scene.resolved(node.id), Some(&node));
        }
    }

    fn image(width: f32, height: f32) -> SceneNode {
        SceneNode::new(Shape::Image {
            image_id: 7,
            width,
            height,
            uv: Shape::FULL_UV,
            pixelated: false,
        })
    }

    #[test]
    fn images_are_solid_while_they_show() {
        let mut scene = Scene::new();
        let id = scene.insert(SceneNode {
            transform: Affine2D::translate(10.0, 10.0),
            // Does not apply to images, so it must not widen the bounds.
            stroke: Some(Stroke::new(Color::BLACK, 50.0)),
            ..image(40.0, 20.0)
        });
        let area = Aabb::from_xywh(10.0, 10.0, 40.0, 20.0);
        assert_eq!(scene.bounds(), area);
        assert_eq!(scene.hit_test(v(49.0, 29.0)), Some(id));
        assert_eq!(scene.hit_test(v(51.0, 29.0)), None);

        scene.set_transform(id, Affine2D::translate(100.0, 0.0));
        assert_eq!(scene.hit_test(v(110.0, 10.0)), Some(id));
        scene.update(id, |node| node.opacity = 0.0);
        assert_eq!(scene.hit_test(v(110.0, 10.0)), None);
        scene.update(id, |node| (node.opacity, node.visible) = (1.0, false));
        assert_eq!(scene.hit_test(v(110.0, 10.0)), None);
    }

    #[test]
    fn groups_move_their_children_without_being_hit() {
        let mut scene = Scene::new();
        let outer = scene.insert(SceneNode::new(Shape::Group));
        let inner = scene.insert(SceneNode {
            parent: Some(outer),
            transform: Affine2D::translate(100.0, 0.0),
            fill: Some(Color::BLACK.into()),
            stroke: Some(Stroke::new(Color::BLACK, 50.0)),
            ..SceneNode::new(Shape::Group)
        });
        assert!(scene.bounds().is_empty());
        let children = [0.0, 50.0].map(|x| {
            scene.insert(SceneNode {
                parent: Some(inner),
                ..rect_at(x, 0.0, 10.0, 10.0)
            })
        });
        assert_eq!(scene.query_visible(Aabb::INFINITE), children);
        assert_eq!(scene.bounds(), Aabb::from_xywh(100.0, 0.0, 60.0, 10.0));
        assert_eq!(scene.hit_test(v(105.0, 5.0)), Some(children[0]));
        assert_eq!(scene.hit_test(v(130.0, 5.0)), None);
        assert_eq!(scene.draw_range(inner), 1..4);

        scene.set_transform(outer, Affine2D::translate(0.0, 70.0));
        assert_eq!(scene.hit_test(v(155.0, 75.0)), Some(children[1]));
        assert_matches_rebuild(&scene);
        scene.remove(outer);
        assert!(scene.is_empty());
    }

    #[test]
    fn faded_containers_keep_their_opacity_to_themselves() {
        let mut scene = Scene::new();
        let faded = |node| SceneNode {
            opacity: 0.5,
            ..node
        };
        let within = |parent, node| SceneNode {
            parent: Some(parent),
            ..node
        };
        let outer = scene.insert(faded(SceneNode::new(Shape::Group)));
        // Not a container, so its opacity goes to its children.
        let plain = scene.insert(within(outer, faded(rect_at(0.0, 0.0, 10.0, 10.0))));
        let inner = scene.insert(within(plain, faded(frame(10.0, 10.0, false))));
        let leaf = scene.insert(within(inner, faded(rect_at(0.0, 0.0, 10.0, 10.0))));
        let state = |scene: &Scene, id| {
            let node = scene.resolved(id).unwrap();
            (node.group, node.group_opacity, node.opacity)
        };
        assert_eq!(state(&scene, outer), (None, 0.5, 0.5));
        assert_eq!(state(&scene, plain), (Some(outer), 0.5, 0.25));
        assert_eq!(state(&scene, inner), (Some(outer), 0.25, 0.125));
        assert_eq!(state(&scene, leaf), (Some(inner), 0.5, 0.0625));
        let groups = scene.groups_from(Some(inner)).map(|group| group.id);
        assert_eq!(groups.collect::<Vec<_>>(), [inner, outer]);

        // Moving and fading in place keeps track of it.
        scene.set_transform(inner, Affine2D::translate(5.0, 0.0));
        assert_matches_rebuild(&scene);
        scene.update(outer, |node| node.opacity = 1.0);
        assert_matches_rebuild(&scene);
        assert_eq!(state(&scene, inner), (None, 0.25, 0.25));
    }

    #[test]
    fn rounded_frames_clip_and_hit_along_their_corners() {
        let mut scene = Scene::new();
        let parent = scene.insert(SceneNode::new(Shape::Frame {
            width: 100.0,
            height: 100.0,
            radii: [40.0, 0.0, 0.0, 0.0],
            background: None,
            clip: true,
            show_checkerboard: false,
        }));
        let child = scene.insert(SceneNode {
            parent: Some(parent),
            ..rect_at(0.0, 0.0, 50.0, 100.0)
        });
        assert_eq!(scene.hit_test(v(3.0, 3.0)), None);
        assert_eq!(scene.hit_test(v(20.0, 20.0)), Some(child));
        assert_eq!(scene.hit_test(v(3.0, 97.0)), Some(child));
        assert_eq!(scene.hit_test(v(97.0, 3.0)), Some(parent));
    }

    #[test]
    fn hits_rounded_rects() {
        let mut scene = Scene::new();
        let id = scene.insert(SceneNode {
            transform: Affine2D::translate(100.0, 100.0),
            ..filled(Shape::Rect {
                width: 100.0,
                height: 60.0,
                radii: [20.0, 0.0, 0.0, 0.0],
            })
        });
        assert_eq!(scene.hit_test(v(150.0, 130.0)), Some(id));
        assert_eq!(scene.hit_test(v(102.0, 102.0)), None);
        assert_eq!(scene.hit_test(v(108.0, 108.0)), Some(id));
        assert_eq!(scene.hit_test(v(198.0, 102.0)), Some(id));
    }

    #[test]
    fn hits_ellipses_and_their_strokes() {
        let mut scene = Scene::new();
        let id = scene.insert(filled(Shape::Ellipse { rx: 50.0, ry: 20.0 }));
        assert_eq!(scene.hit_test(v(-49.0, 0.0)), Some(id));
        assert_eq!(scene.hit_test(v(40.0, 15.0)), None);

        scene.update(id, |node| {
            node.fill = None;
            node.stroke = Some(Stroke {
                position: StrokePosition::Outside,
                ..Stroke::new(Color::BLACK, 4.0)
            });
        });
        assert_eq!(scene.hit_test(v(0.0, 0.0)), None);
        assert_eq!(scene.hit_test(v(0.0, 19.0)), None);
        assert_eq!(scene.hit_test(v(0.0, 23.0)), Some(id));
        assert_eq!(scene.hit_test(v(0.0, 25.0)), None);
    }

    #[test]
    fn hits_paths_by_fill_rule() {
        let mut scene = Scene::new();
        let below = scene.insert(rect_at(0.0, 0.0, 30.0, 30.0));
        let path = scene.insert(filled(Shape::Path(nested_squares(FillRule::EvenOdd))));
        assert_eq!(scene.hit_test(v(5.0, 15.0)), Some(path));
        assert_eq!(scene.hit_test(v(15.0, 15.0)), Some(below));

        scene.update(path, |node| {
            node.shape = Shape::Path(nested_squares(FillRule::NonZero));
        });
        assert_eq!(scene.hit_test(v(15.0, 15.0)), Some(path));
    }

    fn stroked(shape: Shape, width: f32, position: StrokePosition) -> SceneNode {
        SceneNode {
            stroke: Some(Stroke {
                position,
                ..Stroke::new(Color::BLACK, width)
            }),
            ..SceneNode::new(shape)
        }
    }

    /// Open path along the X axis.
    fn line(length: f32) -> Shape {
        let mut builder = PathBuilder::new();
        builder.move_to(v(0.0, 0.0)).line_to(v(length, 0.0));
        Shape::Path(builder.build())
    }

    #[test]
    fn all_hits_come_topmost_first() {
        let mut scene = Scene::new();
        let top = scene.insert(SceneNode {
            z_order: 5,
            ..rect_at(0.0, 0.0, 20.0, 20.0)
        });
        let artboard = scene.insert(frame(100.0, 100.0, false));
        let group = scene.insert(SceneNode {
            parent: Some(artboard),
            ..SceneNode::new(Shape::Group)
        });
        let within = |parent, node| SceneNode {
            parent: Some(parent),
            ..node
        };
        let inner = scene.insert(within(group, SceneNode::new(Shape::Group)));
        let deep = scene.insert(within(inner, rect_at(0.0, 0.0, 10.0, 10.0)));
        let picture = scene.insert(within(group, image(10.0, 10.0)));
        let hidden = scene.insert(SceneNode {
            visible: false,
            ..within(artboard, rect_at(0.0, 0.0, 10.0, 10.0))
        });
        let unpainted = SceneNode {
            fill: None,
            ..rect_at(0.0, 0.0, 10.0, 10.0)
        };
        scene.insert(within(artboard, unpainted));

        for tolerance in [0.0, 3.0] {
            assert_eq!(
                scene.hit_test_all(v(5.0, 5.0), tolerance),
                [top, picture, deep, artboard]
            );
            assert_eq!(
                scene.hit_test_all(v(15.0, 15.0), tolerance),
                [top, artboard]
            );
            assert!(scene.hit_test_all(v(500.0, 5.0), tolerance).is_empty());
        }
        scene.update(hidden, |node| node.visible = true);
        assert_eq!(scene.hit_test_all(v(5.0, 5.0), 0.0)[1], hidden);
        scene.update(group, |node| node.visible = false);
        assert_eq!(
            scene.hit_test_all(v(5.0, 5.0), 0.0),
            [top, hidden, artboard]
        );
    }

    #[test]
    fn tolerance_stops_at_clipping_frames() {
        let mut scene = Scene::new();
        let parent = scene.insert(SceneNode::new(Shape::Frame {
            width: 100.0,
            height: 100.0,
            radii: [40.0, 0.0, 0.0, 0.0],
            background: None,
            clip: true,
            show_checkerboard: false,
        }));
        let child = |node| SceneNode {
            parent: Some(parent),
            ..node
        };
        let edge = scene.insert(child(stroked(line(100.0), 1.0, StrokePosition::Center)));
        let outside = scene.insert(child(SceneNode {
            transform: Affine2D::translate(0.0, 103.0),
            ..stroked(line(100.0), 1.0, StrokePosition::Center)
        }));
        assert_eq!(scene.hit_test_all(v(70.0, 3.0), 4.0), [edge, parent]);
        // Above the frame, and in its rounded corner.
        assert!(scene.hit_test_all(v(70.0, -1.0), 4.0).is_empty());
        assert!(scene.hit_test_all(v(3.0, 3.0), 4.0).is_empty());
        // Nothing to see there, however close it is.
        assert_eq!(scene.hit_test_all(v(70.0, 99.5), 4.0), [parent]);
        scene.update(parent, |node| node.shape = frame(100.0, 100.0, false).shape);
        assert_eq!(scene.hit_test_all(v(70.0, 99.5), 4.0), [outside, parent]);
    }

    #[test]
    fn tolerance_widens_thin_strokes() {
        let square = Shape::Rect {
            width: 50.0,
            height: 50.0,
            radii: [0.0; 4],
        };
        let mut outline = PathBuilder::new();
        outline
            .move_to(v(0.0, 0.0))
            .line_to(v(50.0, 0.0))
            .line_to(v(50.0, 50.0))
            .line_to(v(0.0, 50.0))
            .close();
        let outline = Shape::Path(outline.build());
        // Hits along the left edge with a tolerance of 4, as the first and last X.
        for (width, position, first, last) in [
            (1.0, StrokePosition::Center, -4.0, 4.0),
            (2.0, StrokePosition::Inside, -3.0, 5.0),
            (2.0, StrokePosition::Outside, -5.0, 3.0),
            // Already wide enough.
            (20.0, StrokePosition::Center, -10.0, 10.0),
            (20.0, StrokePosition::Inside, 0.0, 20.0),
        ] {
            for shape in [&square, &outline] {
                let mut scene = Scene::new();
                let id = scene.insert(stroked(shape.clone(), width, position));
                let hit = |x| scene.hit_test_with_tolerance(v(x, 25.0), 4.0);
                let context = format!("{width} {position:?} {shape:?}");
                assert_eq!(hit(first + 0.1), Some(id), "{context}");
                assert_eq!(hit(last - 0.1), Some(id), "{context}");
                assert_eq!(hit(first - 0.1), None, "{context}");
                assert_eq!(hit(last + 0.1), None, "{context}");
            }
        }
    }

    #[test]
    fn tolerance_only_applies_to_strokes() {
        let mut scene = Scene::new();
        let id = scene.insert(rect_at(0.0, 0.0, 10.0, 10.0));
        let hit = |scene: &Scene, x, tolerance| {
            scene.hit_test_with_tolerance(v(x, 5.0), tolerance) == Some(id)
        };
        assert!(hit(&scene, 9.0, 5.0));
        assert!(!hit(&scene, 12.0, 5.0));
        scene.update(id, |node| {
            node.stroke = Some(Stroke::new(Color::BLACK, 1.0))
        });
        assert!(hit(&scene, 12.0, 5.0));
        for tolerance in [0.0, -5.0, f32::NAN] {
            assert!(!hit(&scene, 12.0, tolerance));
        }
        scene.update(id, |node| (node.fill, node.stroke) = (None, None));
        assert!(!hit(&scene, 5.0, 50.0));

        // Neither painted, nor painted with an invisible stroke.
        scene.update(id, |node| node.shape = line(10.0));
        assert!(!hit(&scene, 5.0, 50.0));
        scene.update(id, |node| {
            node.stroke = Some(Stroke::new(Color::BLACK, 0.0))
        });
        assert!(!hit(&scene, 5.0, 50.0));
    }

    #[test]
    fn tolerance_is_measured_in_world_units() {
        let ellipse = Shape::Ellipse { rx: 5.0, ry: 5.0 };
        let turned = Affine2D::rotate(FRAC_PI_4);
        for (shape, transform, hit, miss) in [
            (
                line(10.0),
                Affine2D::scale(0.01, 0.01),
                v(0.05, 2.9),
                v(0.05, 3.1),
            ),
            (
                line(10.0),
                Affine2D::scale(50.0, 50.0),
                v(250.0, -2.9),
                v(250.0, -3.1),
            ),
            (
                line(10.0),
                turned * Affine2D::scale(100.0, 0.1),
                v(300.0, 304.1),
                v(300.0, 304.4),
            ),
            (
                ellipse,
                Affine2D::scale(20.0, 1.0),
                v(0.0, 7.9),
                v(0.0, 8.1),
            ),
        ] {
            let mut scene = Scene::new();
            let id = scene.insert(SceneNode {
                transform,
                ..stroked(shape, 0.01, StrokePosition::Center)
            });
            assert_eq!(scene.hit_test_with_tolerance(hit, 3.0), Some(id));
            assert_eq!(scene.hit_test_with_tolerance(miss, 3.0), None);
        }
    }

    #[test]
    fn gaps_between_dashes_are_not_hit() {
        let dashed = |shape, cap, position| SceneNode {
            stroke: Some(Stroke {
                position,
                cap,
                dash_array: vec![20.0, 20.0],
                dash_offset: -10.0,
                ..Stroke::new(Color::BLACK, 8.0)
            }),
            ..SceneNode::new(shape)
        };
        // Whether a stroke covers X, with dashes from 90 to 110 and 130 to 150 along the X axis.
        for (cap, position, y, hits) in [
            (
                StrokeCap::Butt,
                StrokePosition::Center,
                0.1,
                [false, true, false, true],
            ),
            (StrokeCap::Round, StrokePosition::Center, 0.1, [true; 4]),
            (
                StrokeCap::Round,
                StrokePosition::Center,
                3.9,
                [false, true, false, true],
            ),
            (StrokeCap::Square, StrokePosition::Center, 3.9, [true; 4]),
            (StrokeCap::Round, StrokePosition::Inside, 4.0, [true; 4]),
            (
                StrokeCap::Round,
                StrokePosition::Inside,
                7.9,
                [false, true, false, true],
            ),
            (StrokeCap::Square, StrokePosition::Inside, 7.9, [true; 4]),
            (StrokeCap::Square, StrokePosition::Inside, -0.5, [false; 4]),
            (StrokeCap::Square, StrokePosition::Outside, -7.9, [true; 4]),
        ] {
            let rect = Shape::Rect {
                width: 200.0,
                height: 200.0,
                radii: [0.0; 4],
            };
            let path = Shape::Path(rect.outline().unwrap().into_owned());
            for shape in [rect, path] {
                let mut scene = Scene::new();
                let id = scene.insert(dashed(shape, cap, position));
                let actual =
                    [86.5, 100.0, 113.5, 140.0].map(|x| scene.hit_test(v(x, y)) == Some(id));
                assert_eq!(actual, hits, "{cap:?} {position:?} at {y}");
                assert_eq!(scene.hit_test(v(120.0, y)), None);
            }
        }
    }

    #[test]
    fn tolerance_reaches_around_every_dash() {
        let mut scene = Scene::new();
        let thin = |shape| SceneNode {
            transform: Affine2D::scale(2.0, 2.0),
            stroke: Some(Stroke {
                dash_array: vec![10.0, 10.0],
                ..Stroke::new(Color::BLACK, 0.5)
            }),
            ..SceneNode::new(shape)
        };
        let id = scene.insert(thin(line(100.0)));
        // In world units, dashes run from 0 to 20 and 40 to 60.
        for (x, y, hit) in [
            (10.0, 3.9, true),
            (23.9, 0.0, true),
            (23.0, 3.5, false),
            (30.0, 0.0, false),
            (36.1, 0.0, true),
        ] {
            let expected = hit.then_some(id);
            assert_eq!(
                scene.hit_test_with_tolerance(v(x, y), 4.0),
                expected,
                "{x}, {y}"
            );
        }
        scene.remove(id);

        let circle = Shape::Ellipse { rx: 20.0, ry: 20.0 };
        let id = scene.insert(thin(circle));
        let at = |degrees: f32| v(40.0, 0.0).rotate(degrees.to_radians());
        assert_eq!(scene.hit_test_with_tolerance(at(14.0), 4.0), Some(id));
        assert_eq!(scene.hit_test_with_tolerance(at(43.0), 4.0), None);
        assert_eq!(scene.hit_test(at(72.0)), Some(id));
        assert_eq!(scene.hit_test(at(43.0)), None);
    }

    #[test]
    fn marquee_ignores_empty_corners() {
        let mut scene = Scene::new();
        let diamond = scene.insert(SceneNode {
            transform: Affine2D::rotate(FRAC_PI_4),
            ..rect_at(0.0, 0.0, 100.0, 100.0)
        });
        let corner = Aabb::from_xywh(-70.0, 0.0, 20.0, 20.0);
        assert_eq!(scene.query_visible(corner), [diamond]);
        assert!(scene.query_rect(corner).is_empty());
        let middle = Aabb::from_xywh(-5.0, 60.0, 10.0, 10.0);
        assert_eq!(scene.query_rect(middle), [diamond]);
    }

    #[test]
    fn group_clip_paths_clip_hits_and_bounds() {
        let mut scene = Scene::new();
        // Donut clip path with even-odd hole in the center.
        let mut ring = PathBuilder::new();
        ring.move_to(v(0.0, 0.0))
            .line_to(v(100.0, 0.0))
            .line_to(v(100.0, 100.0))
            .line_to(v(0.0, 100.0))
            .close()
            .move_to(v(30.0, 30.0))
            .line_to(v(70.0, 30.0))
            .line_to(v(70.0, 70.0))
            .line_to(v(30.0, 70.0))
            .close();
        let clip_path = ring.fill_rule(FillRule::EvenOdd).build();

        let group = scene.insert(SceneNode {
            transform: Affine2D::translate(10.0, 20.0),
            clip_path: Some(clip_path),
            ..SceneNode::new(Shape::Group)
        });
        let child = scene.insert(SceneNode {
            parent: Some(group),
            ..rect_at(-50.0, -50.0, 200.0, 200.0)
        });

        // Bounds are clipped to the clip path's world AABB.
        assert_eq!(
            scene.resolved(child).unwrap().bounds,
            Aabb::from_xywh(10.0, 20.0, 100.0, 100.0)
        );
        // Inside the outer ring hits.
        assert_eq!(scene.hit_test(v(25.0, 35.0)), Some(child));
        // Inside the even-odd hole misses.
        assert_eq!(scene.hit_test(v(60.0, 70.0)), None);
        // Outside the clip path misses.
        assert_eq!(scene.hit_test(v(5.0, 25.0)), None);

        // Nested clip path intersects with parent clip path.
        let inner = scene.insert(SceneNode {
            parent: Some(group),
            clip_path: Some(PathData::rounded_rect(50.0, 50.0, [0.0; 4])),
            ..SceneNode::new(Shape::Group)
        });
        let nested_child = scene.insert(SceneNode {
            parent: Some(inner),
            ..rect_at(0.0, 0.0, 100.0, 100.0)
        });
        assert_eq!(scene.hit_test(v(25.0, 35.0)), Some(nested_child));
        // Inside outer ring, outside inner 50x50 clip -> falls through to `child`.
        assert_eq!(scene.hit_test(v(90.0, 90.0)), Some(child));
        // Inside outer hole (40..80, 50..90), even where inner 50x50 covers (40..60, 50..70) -> misses both.
        assert_eq!(scene.hit_test(v(50.0, 60.0)), None);
    }
}
