use std::cell::OnceCell;
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap};

use plate_math::{Aabb, Affine2D, Vec2};

use crate::{NodeId, SceneNode, Shape, SpatialIndex, Stroke};

/// Retained scene graph.
///
/// Nodes are replaced rather than mutated in place, so every edit is compared with what it
/// replaces. Edits that change nothing cost nothing downstream.
#[derive(Clone, Debug)]
pub struct Scene {
    entries: HashMap<NodeId, Entry>,
    /// `(parent, child)` pairs. Parents may not exist yet.
    edges: BTreeSet<(NodeId, NodeId)>,
    next_id: u64,
    next_order: u64,
    version: u64,
    /// Rebuilt on the first query after an edit that affects layout.
    layout: OnceCell<Layout>,
}

#[derive(Clone, Debug)]
struct Entry {
    node: SceneNode,
    local_bounds: Aabb,
    order: u64,
    geometry_dirty: bool,
    style_dirty: bool,
}

/// Visible nodes in draw order, with inherited state applied.
#[derive(Clone, Debug)]
struct Layout {
    nodes: Vec<ResolvedNode>,
    slots: HashMap<NodeId, usize>,
    index: SpatialIndex,
}

/// A visible node with everything it inherits from its ancestors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedNode {
    pub id: NodeId,
    /// Local space to world space.
    pub world: Affine2D,
    /// Own opacity multiplied by every ancestor's.
    pub opacity: f32,
    /// World bounds including stroke, cut to clipping frames.
    pub bounds: Aabb,
    /// Nearest ancestor frame that clips this node. Follow its own `clip` for the next one.
    pub clip: Option<NodeId>,
}

/// What a node passes down to its children.
#[derive(Clone, Copy)]
struct Inherited {
    world: Affine2D,
    opacity: f32,
    clip: Option<NodeId>,
    clip_bounds: Aabb,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            edges: BTreeSet::new(),
            next_id: 1,
            next_order: 0,
            version: 0,
            layout: OnceCell::new(),
        }
    }
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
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
        let Some(entry) = self.entries.get_mut(&id) else {
            if let Some(parent) = node.parent {
                self.edges.insert((parent, id));
            }
            self.entries.insert(
                id,
                Entry {
                    local_bounds: node.local_bounds(),
                    node,
                    order: self.next_order,
                    geometry_dirty: true,
                    style_dirty: true,
                },
            );
            self.next_id = self.next_id.max(id.0.saturating_add(1));
            self.next_order += 1;
            self.touch(true);
            return true;
        };

        let old = &entry.node;
        if *old == node {
            return false;
        }
        let outline_changed =
            old.shape != node.shape || !same_outline(old.stroke.as_ref(), node.stroke.as_ref());
        let layout_changed = outline_changed
            || old.parent != node.parent
            || old.z_order != node.z_order
            || old.transform != node.transform
            || old.visible != node.visible
            || old.opacity != node.opacity;

        if old.parent != node.parent {
            if let Some(parent) = old.parent {
                self.edges.remove(&(parent, id));
            }
            if let Some(parent) = node.parent {
                self.edges.insert((parent, id));
            }
        }
        if outline_changed {
            entry.local_bounds = node.local_bounds();
            entry.geometry_dirty = true;
        }
        entry.style_dirty = true;
        entry.node = node;
        self.touch(layout_changed);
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

    /// Moves a node. Returns whether anything changed.
    pub fn set_transform(&mut self, id: NodeId, transform: Affine2D) -> bool {
        let Some(entry) = self.entries.get_mut(&id) else {
            return false;
        };
        if entry.node.transform == transform {
            return false;
        }
        entry.node.transform = transform;
        entry.style_dirty = true;
        self.touch(true);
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
            if let Some(parent) = entry.node.parent {
                self.edges.remove(&(parent, id));
            }
            pending.extend(self.children(id));
        }
        self.touch(true);
        true
    }

    /// Removes every node. IDs already used stay retired.
    pub fn clear(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        self.entries.clear();
        self.edges.clear();
        self.touch(true);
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

    /// Nodes whose outline changed and needs repacking: the shape, or the stroke's width,
    /// position, join, cap, or miter limit.
    pub fn geometry_dirty(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.entries
            .values()
            .filter(|entry| entry.geometry_dirty)
            .map(|entry| entry.node.id)
    }

    /// Nodes with any change at all, including new nodes and geometry changes.
    /// Descendants are not listed when only an ancestor changed.
    pub fn style_dirty(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.entries
            .values()
            .filter(|entry| entry.style_dirty)
            .map(|entry| entry.node.id)
    }

    /// Marks every node as consumed by the renderer.
    pub fn clear_dirty(&mut self) {
        for entry in self.entries.values_mut() {
            entry.geometry_dirty = false;
            entry.style_dirty = false;
        }
    }

    /// Inherited state of a node, or `None` when it is hidden or missing.
    pub fn resolved(&self, id: NodeId) -> Option<&ResolvedNode> {
        let layout = self.layout();
        layout.slots.get(&id).map(|slot| &layout.nodes[*slot])
    }

    /// Visible nodes touching `view`, in draw order.
    pub fn query_visible(&self, view: Aabb) -> Vec<NodeId> {
        self.candidates(view).map(|node| node.id).collect()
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
    /// skipped, except frames, which always count as solid.
    pub fn hit_test(&self, world_point: Vec2) -> Option<NodeId> {
        self.candidates(Aabb::from_points([world_point]))
            .rev()
            .find(|node| {
                node.world.inverse().is_some_and(|inverse| {
                    self.entries[&node.id]
                        .node
                        .contains_local(inverse.transform_point(world_point))
                }) && self.inside_clips(node, world_point)
            })
            .map(|node| node.id)
    }

    /// Visible nodes touching a marquee, in draw order. Tests each node's own oriented box, so
    /// empty corners around rotated shapes are not selected.
    pub fn query_rect(&self, world_rect: Aabb) -> Vec<NodeId> {
        self.candidates(world_rect)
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
    fn candidates(&self, area: Aabb) -> impl DoubleEndedIterator<Item = &ResolvedNode> {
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
            let inverse = self.resolved(id).and_then(|frame| frame.world.inverse());
            let bounds = self.entries[&id].node.shape.bounds();
            inverse
                .is_some_and(|inverse| bounds.contains_point(inverse.transform_point(world_point)))
        })
    }

    fn touch(&mut self, layout_changed: bool) {
        self.version += 1;
        if layout_changed {
            self.layout.take();
        }
    }

    fn layout(&self) -> &Layout {
        self.layout.get_or_init(|| self.build_layout())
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

        let root = Inherited {
            world: Affine2D::identity(),
            opacity: 1.0,
            clip: None,
            clip_bounds: Aabb::INFINITE,
        };
        let mut stack: Vec<(&Entry, Inherited)> =
            roots.into_iter().map(|entry| (entry, root)).collect();
        let mut nodes = Vec::with_capacity(self.entries.len());

        while let Some((entry, parent)) = stack.pop() {
            let node = &entry.node;
            if !node.visible {
                continue;
            }
            let world = parent.world * node.transform;
            let opacity = parent.opacity * node.opacity;
            nodes.push(ResolvedNode {
                id: node.id,
                world,
                opacity,
                bounds: world
                    .transform_aabb(entry.local_bounds)
                    .intersection(parent.clip_bounds),
                clip: parent.clip,
            });

            let mut children: Vec<&Entry> = self
                .children(node.id)
                .filter_map(|child| self.entries.get(&child))
                .collect();
            sort(&mut children);

            let mut inherited = Inherited {
                world,
                opacity,
                ..parent
            };
            if matches!(node.shape, Shape::Frame { clip: true, .. }) {
                inherited.clip = Some(node.id);
                inherited.clip_bounds = world
                    .transform_aabb(node.shape.bounds())
                    .intersection(parent.clip_bounds);
            }
            stack.extend(children.into_iter().map(|entry| (entry, inherited)));
        }

        Layout {
            slots: nodes
                .iter()
                .enumerate()
                .map(|(slot, node)| (node.id, slot))
                .collect(),
            index: SpatialIndex::build(nodes.iter().map(|node| node.bounds).collect()),
            nodes,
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
    use crate::{FillRule, PathBuilder, PathData, StrokePosition};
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
}
