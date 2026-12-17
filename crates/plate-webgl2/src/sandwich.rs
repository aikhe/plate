use std::collections::HashSet;

use plate_math::{Aabb, Affine2D, Vec2};
use plate_scene::{Camera, Change, NodeId, ResolvedNode, Scene};

use crate::cache_fbo::{Frame, LayerView};
use crate::draw_list::{collect_clips, ClipMask};

/// Nodes from which drawing a frame again costs more than copying the parts that stand still.
const DENSE_NODES: usize = 500;

/// Most nodes that are drawn one by one between the two copies.
const MAX_LIVE_NODES: usize = 500;

/// Longest side of a copy of active nodes, in device pixels, unless the viewport is longer.
const MAX_MOVING_SIZE: i32 = 4096;

/// Empty pixels around a copy of active nodes, for antialiased edges.
const PADDING: f64 = 4.0;

/// How far a copy of active nodes may be off, in device pixels.
const MAX_DRIFT: f32 = 0.25;

/// What goes between the copies of everything below and above it.
#[derive(Debug)]
pub enum Middle {
    /// Drawn anew whenever something changes, in draw order.
    Live(Vec<NodeId>),
    /// Copied as a whole, since there are too many nodes.
    Moving(Moving),
}

/// A copy of active nodes that follows them around.
#[derive(Debug)]
pub struct Moving {
    pub view: LayerView,
    /// What the frames above the nodes leave to them, as returned by [`collect_clips`].
    pub clip: Option<(Aabb, Vec<ClipMask>)>,
    /// World area of the nodes when they were copied.
    extent: Aabb,
    /// Topmost active nodes, and where they were when they were copied.
    tops: Vec<(NodeId, Affine2D)>,
    /// World distance they moved since.
    offset: Vec2,
}

impl Moving {
    /// Moves the copy along. Returns false if it no longer has what the frame shows.
    fn follow(&mut self, frame: &Frame<'_>) -> bool {
        let Frame { scene, camera, .. } = frame;
        let is_top = |id| self.tops.iter().any(|(top, _)| *top == id);
        let has_only_moved = scene
            .changes()
            .all(|(id, change)| change == Change::Moved && is_top(id));
        if !has_only_moved {
            return false;
        }

        let max_drift = MAX_DRIFT / camera.pixel_scale();
        let size = self.extent.width().max(self.extent.height());
        let mut offsets = self.tops.iter().map(|(id, before)| {
            // Resolving the node would do the same for everything in it.
            let after = scene.world_transform(*id)?;
            let turn = [
                after.a - before.a,
                after.b - before.b,
                after.c - before.c,
                after.d - before.d,
            ];
            let turn = turn.iter().fold(0.0, |max: f32, part| max.max(part.abs()));
            let stretch = before.a.hypot(before.b).max(before.c.hypot(before.d));
            let offset = Vec2::new(after.tx - before.tx, after.ty - before.ty);
            (turn * size <= max_drift * stretch).then_some(offset)
        });
        let Some(Some(offset)) = offsets.next() else {
            return false;
        };
        if !offsets.all(|other| other.is_some_and(|other| other.distance(offset) <= max_drift)) {
            return false;
        }
        self.offset = offset;
        let shown = self
            .camera(camera)
            .visible_world_aabb()
            .intersection(self.extent);
        shown.is_empty() || self.view.area().contains(shown)
    }

    /// The frame's camera, as seen from nodes that never moved.
    fn camera(&self, camera: &Camera) -> Camera {
        Camera {
            x: camera.x - self.offset.x,
            y: camera.y - self.offset.y,
            ..*camera
        }
    }

    /// Left, top, width, and height on a camera's screen, in device pixels.
    pub fn place(&self, camera: &Camera) -> [f32; 4] {
        self.view.place(&self.camera(camera))
    }
}

/// What has to be drawn before a frame can be put together. Nodes are in draw order.
#[derive(Debug, Default)]
pub struct Plan {
    /// Nodes to copy below and above the middle.
    pub surroundings: Option<[Vec<ResolvedNode>; 2]>,
    /// Nodes in the middle, if they have to be drawn again.
    pub middle: Option<Vec<ResolvedNode>>,
}

/// What a frame shows apart from the active nodes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Backdrop {
    camera: Camera,
    size: [i32; 2],
    structure: u64,
}

/// Decides how to draw a dense scene while a few nodes are being edited: everything below and above
/// them is copied once, so that only the nodes in between have to be drawn every frame.
#[derive(Debug, Default)]
pub struct Sandwich {
    /// What the caller considers active.
    ids: Vec<NodeId>,
    /// Those nodes with all of their descendants.
    active: HashSet<NodeId>,
    /// Active nodes without an active parent, in draw order.
    tops: Vec<NodeId>,
    /// The last frame, and its scene version.
    last: Option<(Backdrop, u64)>,
    /// Gone while there are no copies of the surroundings.
    middle: Option<Middle>,
}

impl Sandwich {
    pub fn set_active(&mut self, ids: &[NodeId]) {
        if self.ids != ids {
            *self = Self {
                ids: ids.to_vec(),
                ..Self::default()
            };
        }
    }

    /// Forgets all copies, so that the next frame makes new ones.
    pub fn restart(&mut self) {
        self.middle = None;
        self.last = None;
    }

    /// Stops until other nodes become active.
    pub fn give_up(&mut self) {
        *self = Self::default();
    }

    pub fn middle(&self) -> Option<&Middle> {
        self.middle.as_ref()
    }

    /// The active nodes and all of their descendants.
    pub fn active(&self) -> &HashSet<NodeId> {
        &self.active
    }

    /// Returns `None` if the frame has to be drawn some other way. Reads the scene's dirty flags, so
    /// clear them only after this.
    pub fn plan(&mut self, frame: &Frame<'_>) -> Option<Plan> {
        if self.ids.is_empty() {
            return None;
        }
        let scene = frame.scene;
        let backdrop = Backdrop {
            camera: *frame.camera,
            size: [frame.width, frame.height],
            structure: scene.structure_version(),
        };
        let last = self.last.replace((backdrop, scene.version()));
        if last.map(|(last, _)| last.structure) != Some(backdrop.structure) {
            self.collect_active(scene);
        }
        let is_edited = last.is_some_and(|(_, version)| version != scene.version());
        let is_still = last.is_none_or(|(last, _)| {
            let mut changes = scene.changes();
            last == backdrop && (!is_edited || changes.all(|(id, _)| self.active.contains(&id)))
        });
        if !is_still {
            // New copies would be outdated by the next frame if the camera keeps moving.
            self.middle = None;
            return None;
        }

        let Some(middle) = &mut self.middle else {
            let (middle, plan) = self.split(frame)?;
            self.middle = Some(middle);
            return Some(plan);
        };
        if !is_edited {
            return Some(Plan::default());
        }
        let nodes = match middle {
            Middle::Live(ids) => live_nodes(frame, ids),
            Middle::Moving(moving) => {
                if moving.follow(frame) {
                    return Some(Plan::default());
                }
                // The surroundings are still good.
                self.middle = None;
                let (moving, nodes) = self.copy_active(frame)?;
                self.middle = Some(Middle::Moving(moving));
                nodes
            }
        };
        Some(Plan {
            surroundings: None,
            middle: Some(nodes),
        })
    }

    fn collect_active(&mut self, scene: &Scene) {
        self.active.clear();
        let mut pending = self.ids.clone();
        while let Some(id) = pending.pop() {
            if self.active.insert(id) {
                pending.extend(scene.children(id));
            }
        }
        let has_active_parent = |id: &NodeId| {
            let parent = scene.get(*id).and_then(|node| node.parent);
            parent.is_some_and(|parent| self.active.contains(&parent))
        };
        let mut tops: Vec<(usize, NodeId)> = self
            .ids
            .iter()
            .filter(|id| !has_active_parent(id))
            .filter_map(|id| Some((scene.draw_index(*id)?, *id)))
            .collect();
        tops.sort_unstable();
        tops.dedup();
        self.tops = tops.into_iter().map(|(_, id)| id).collect();
    }

    /// Sorts everything on screen into what is below, between, and above the active nodes.
    fn split(&self, frame: &Frame<'_>) -> Option<(Middle, Plan)> {
        let scene = frame.scene;
        if frame.visible_nodes() + self.active.len() < DENSE_NODES {
            return None;
        }
        let place = |id: NodeId| Some((scene.draw_index(id)?, id));
        let mut middle: Vec<(usize, NodeId)> =
            self.active.iter().copied().filter_map(place).collect();
        let mut first = middle.iter().min()?.0;
        let mut last = middle.iter().max()?.0;
        // Groups that fade as a whole cannot be split between copies, so they stay in the middle.
        for id in &self.tops {
            let group = scene.resolved(*id).and_then(|top| top.group);
            if let Some(outermost) = scene.groups_from(group).last() {
                let range = scene.draw_range(outermost.id);
                first = first.min(range.start);
                last = last.max(range.end - 1);
            }
        }

        let active_count = middle.len();
        let (mut below, mut above) = (Vec::new(), Vec::new());
        for node in scene.resolved_in(frame.camera.visible_world_aabb()) {
            if self.active.contains(&node.id) {
                continue;
            }
            let place = place(node.id)?;
            if place.0 < first {
                below.push(*node);
            } else if place.0 > last {
                above.push(*node);
            } else {
                middle.push(place);
            }
        }
        if below.len() + above.len() + middle.len() < DENSE_NODES {
            return None;
        }

        let (middle, nodes) = if middle.len() < MAX_LIVE_NODES {
            middle.sort_unstable();
            let ids: Vec<NodeId> = middle.into_iter().map(|(_, id)| id).collect();
            let nodes = live_nodes(frame, &ids);
            (Middle::Live(ids), nodes)
        } else if middle.len() == active_count {
            let (moving, nodes) = self.copy_active(frame)?;
            (Middle::Moving(moving), nodes)
        } else {
            // Too many nodes would have to stay between active ones.
            return None;
        };
        let plan = Plan {
            surroundings: Some([below, above]),
            middle: Some(nodes),
        };
        Some((middle, plan))
    }

    /// Prepares a copy of the active nodes where they are now. Covers all of them if possible, or
    /// else as much around the viewport as the size limit allows.
    fn copy_active(&self, frame: &Frame<'_>) -> Option<(Moving, Vec<ResolvedNode>)> {
        let Frame { scene, camera, .. } = frame;
        let mut tops = Vec::with_capacity(self.tops.len());
        let mut nodes = Vec::new();
        let mut outer_clip = None;
        for id in &self.tops {
            let top = scene.resolved(*id)?;
            // One copy can only be clipped one way.
            if *outer_clip.get_or_insert(top.clip) != top.clip {
                return None;
            }
            tops.push((*id, top.world));
            nodes.extend(scene.resolve_unclipped(*id));
        }
        let extent = nodes
            .iter()
            .filter(|node| !node.bounds.is_empty())
            .fold(Aabb::EMPTY, |all, node| all.union(node.bounds));
        if extent.is_empty() {
            return None;
        }

        let scale = f64::from(camera.pixel_scale());
        let side = |low: f32, high: f32, start: f32, viewport: i32| {
            let pixel = |world: f32| (f64::from(world) - f64::from(start)) * scale;
            let low = pixel(low).floor() - PADDING;
            let high = pixel(high).ceil() + PADDING;
            let limit = viewport
                .max(MAX_MOVING_SIZE)
                .min(frame.max_texture_size as i32);
            if high - low <= f64::from(limit) {
                return Some((low, (high - low) as i32));
            }
            let centered = f64::from((viewport - limit) / 2);
            let start = centered.max(low).min(high - f64::from(limit));
            start.is_finite().then_some((start, limit))
        };
        let (left, width) = side(extent.min.x, extent.max.x, camera.x, frame.width)?;
        let (top, height) = side(extent.min.y, extent.max.y, camera.y, frame.height)?;
        let view = LayerView::new(camera, [left, top], [width, height]);

        let area = view.area();
        nodes.retain(|node| node.bounds.intersects(area));
        let moving = Moving {
            view,
            clip: outer_clip.flatten().map(|clip| {
                let mut masks = Vec::new();
                let area = collect_clips(scene, clip, |_| true, &mut masks);
                (area, masks)
            }),
            extent,
            tops,
            offset: Vec2::ZERO,
        };
        Some((moving, nodes))
    }
}

/// Current state of the nodes that are on screen.
fn live_nodes(frame: &Frame<'_>, ids: &[NodeId]) -> Vec<ResolvedNode> {
    let view = frame.camera.visible_world_aabb();
    ids.iter()
        .filter_map(|id| frame.scene.resolved(*id))
        .filter(|node| node.bounds.intersects(view))
        .copied()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use plate_math::Color;
    use plate_scene::{SceneNode, Shape};

    fn square(parent: Option<NodeId>, i: u16) -> SceneNode {
        let (x, y) = (f32::from(i % 40) * 10.0, f32::from(i / 40) * 10.0);
        SceneNode {
            parent,
            transform: Affine2D::translate(x, y),
            fill: Some(Color::BLACK.into()),
            ..SceneNode::new(Shape::Rect {
                width: 10.0,
                height: 10.0,
                radii: [0.0; 4],
            })
        }
    }

    fn artboard(x: f32) -> SceneNode {
        SceneNode {
            transform: Affine2D::translate(x, 0.0),
            ..SceneNode::new(Shape::Frame {
                width: 400.0,
                height: 400.0,
                radii: [0.0; 4],
                background: Some(Color::WHITE),
                clip: true,
                show_checkerboard: false,
            })
        }
    }

    struct Session {
        scene: Scene,
        camera: Camera,
        sandwich: Sandwich,
    }

    impl Session {
        fn new(scene: Scene) -> Self {
            Self {
                scene,
                camera: Camera::new(1000.0, 1000.0, 1.0),
                sandwich: Sandwich::default(),
            }
        }

        /// Plans a frame, and consumes the dirty flags like drawing it would.
        fn plan(&mut self) -> Option<Plan> {
            let plan = self.sandwich.plan(&Frame {
                scene: &self.scene,
                camera: &self.camera,
                width: 1000,
                height: 1000,
                interactive: false,
                max_texture_size: 8192,
            });
            self.scene.clear_dirty();
            plan
        }

        fn shift(&mut self, id: NodeId, x: f32) {
            let before = self.scene.get(id).unwrap().transform;
            let moved = Affine2D::translate(x, 0.0) * before;
            assert!(self.scene.set_transform(id, moved));
        }

        fn moving(&self) -> &Moving {
            match self.sandwich.middle() {
                Some(Middle::Moving(moving)) => moving,
                other => panic!("expected a copy, got {other:?}"),
            }
        }
    }

    /// Two artboards with 800 squares each. Returns their IDs.
    fn two_artboards() -> (Session, [NodeId; 2]) {
        let mut scene = Scene::new();
        let ids = [0.0, 500.0].map(|x| {
            let id = scene.insert(artboard(x));
            for i in 0..800 {
                scene.insert(square(Some(id), i));
            }
            id
        });
        (Session::new(scene), ids)
    }

    fn draw_indices(session: &Session, nodes: &[ResolvedNode]) -> Vec<usize> {
        let index = |node: &ResolvedNode| session.scene.draw_index(node.id).unwrap();
        nodes.iter().map(index).collect()
    }

    #[test]
    fn surroundings_are_only_copied_once() {
        let (mut session, _) = two_artboards();
        assert!(session.plan().is_none());
        // IDs start at one, and draw indices at zero.
        let id = NodeId(301);
        session.sandwich.set_active(&[id]);
        let plan = session.plan().unwrap();
        let [below, above] = plan.surroundings.unwrap();
        assert_eq!(draw_indices(&session, &below), Vec::from_iter(0..300));
        assert_eq!(draw_indices(&session, &above), Vec::from_iter(301..1602));
        assert_eq!(plan.middle.unwrap()[0].id, id);

        for _ in 0..3 {
            session.shift(id, 7.0);
            let plan = session.plan().unwrap();
            assert!(plan.surroundings.is_none());
            let resolved = *session.scene.resolved(id).unwrap();
            assert_eq!(plan.middle.unwrap(), [resolved]);
        }
        // Other edits are fine too, and a frame without any draws nothing.
        session.scene.update(id, |node| node.opacity = 0.5);
        assert_eq!(session.plan().unwrap().middle.unwrap()[0].opacity, 0.5);
        assert!(session.plan().unwrap().middle.is_none());

        session.sandwich.set_active(&[]);
        assert!(session.plan().is_none());
        assert!(session.sandwich.middle().is_none());
    }

    #[test]
    fn active_nodes_return_to_the_screen() {
        let (mut session, _) = two_artboards();
        let id = session.scene.insert(square(None, 0));
        session.sandwich.set_active(&[id]);
        for (x, drawn) in [(1.0, 1), (-900.0, 0), (900.0, 1)] {
            let moved = Affine2D::translate(x, 5.0);
            assert!(session.scene.set_transform(id, moved));
            let nodes = session.plan().unwrap().middle.unwrap();
            assert_eq!(nodes.len(), drawn, "{x}");
        }
    }

    #[test]
    fn other_changes_start_over() {
        let (mut session, [left, _]) = two_artboards();
        session.sandwich.set_active(&[NodeId(301)]);
        session.plan().unwrap();
        let is_full = |plan: Option<Plan>| plan.is_some_and(|plan| plan.surroundings.is_some());

        // Nothing is copied while something else moves, only right after.
        for step in 0..2 {
            session.camera.pan_screen(5.0, 0.0);
            assert!(session.plan().is_none(), "{step}");
        }
        assert!(is_full(session.plan()));
        for other in [left, NodeId(500)] {
            session.shift(other, 1.0);
            assert!(session.plan().is_none());
            assert!(is_full(session.plan()));
        }
        session.scene.remove(NodeId(700));
        assert!(session.plan().is_none());
        assert!(is_full(session.plan()));
        session.sandwich.restart();
        assert!(is_full(session.plan()));
        session.sandwich.give_up();
        assert!(session.plan().is_none());
    }

    #[test]
    fn nodes_between_active_ones_stay_in_order() {
        let (mut session, _) = two_artboards();
        session.sandwich.set_active(&[NodeId(310), NodeId(301)]);
        let middle = session.plan().unwrap().middle.unwrap();
        assert_eq!(draw_indices(&session, &middle), Vec::from_iter(300..310));

        // Too many in between to draw them every time.
        session.sandwich.set_active(&[NodeId(10), NodeId(1000)]);
        assert!(session.plan().is_none());
    }

    #[test]
    fn faded_groups_stay_in_one_piece() {
        let mut scene = Scene::new();
        for i in 0..600 {
            scene.insert(square(None, i));
        }
        let faded = |parent| SceneNode {
            parent,
            opacity: 0.5,
            ..SceneNode::new(Shape::Group)
        };
        let outer = scene.insert(faded(None));
        let inner = scene.insert(faded(Some(outer)));
        let mut ids = Vec::new();
        for parent in [inner, outer] {
            ids.extend((0..10).map(|i| scene.insert(square(Some(parent), i))));
        }
        let mut session = Session::new(scene);
        for active in [ids[5], ids[15], inner] {
            session.sandwich.set_active(&[active]);
            let plan = session.plan().unwrap();
            let [below, above] = plan.surroundings.unwrap();
            assert_eq!((below.len(), above.len()), (600, 0));
            assert_eq!(plan.middle.unwrap().len(), 20);
        }
    }

    #[test]
    fn sparse_scenes_are_left_alone() {
        let mut scene = Scene::new();
        let ids: Vec<NodeId> = (0..100).map(|i| scene.insert(square(None, i))).collect();
        let mut session = Session::new(scene);
        session.sandwich.set_active(&ids[..1]);
        assert!(session.plan().is_none());
        session.sandwich.set_active(&[NodeId(12345)]);
        assert!(session.plan().is_none());
    }

    #[test]
    fn dense_frames_move_as_one_copy() {
        let (mut session, [left, right]) = two_artboards();
        session.sandwich.set_active(&[left]);
        let plan = session.plan().unwrap();
        let [below, above] = plan.surroundings.unwrap();
        assert_eq!((below.len(), above.len()), (0, 801));
        assert_eq!(plan.middle.unwrap().len(), 801);
        let before = session.moving().place(&session.camera);
        assert_eq!(before, [-4.0, -4.0, 408.0, 408.0]);

        session.shift(left, 30.0);
        let plan = session.plan().unwrap();
        assert!(plan.surroundings.is_none() && plan.middle.is_none());
        let after = session.moving().place(&session.camera);
        assert_eq!(after, [26.0, -4.0, 408.0, 408.0]);

        // Turning it needs a new copy of it, but the rest stays.
        let turned = Affine2D::rotate(0.2);
        session.scene.set_transform(left, turned);
        let plan = session.plan().unwrap();
        assert!(plan.surroundings.is_none() && plan.middle.is_some());
        // So does a change to one of its children.
        session.shift(NodeId(5), 1.0);
        assert!(session.plan().unwrap().middle.is_some());

        // Both artboards fit one copy as long as they move together.
        session.sandwich.set_active(&[right, left]);
        session.plan().unwrap();
        session.shift(left, 10.0);
        session.shift(right, 10.0);
        assert!(session.plan().unwrap().middle.is_none());
        session.shift(right, 10.0);
        assert!(session.plan().unwrap().middle.is_some());
    }

    #[test]
    fn nested_frames_are_copied_whole_and_clipped_later() {
        let mut scene = Scene::new();
        let outer = scene.insert(artboard(0.0));
        let inner = scene.insert(SceneNode {
            parent: Some(outer),
            ..artboard(200.0)
        });
        for i in 0..800 {
            scene.insert(square(Some(inner), i));
        }
        let mut session = Session::new(scene);
        session.sandwich.set_active(&[inner]);
        assert_eq!(session.plan().unwrap().middle.unwrap().len(), 801);
        let moving = session.moving();
        assert_eq!(moving.view.width, 408);
        let (area, masks) = moving.clip.as_ref().unwrap();
        assert_eq!(*area, Aabb::from_xywh(0.0, 0.0, 400.0, 400.0));
        assert!(masks.is_empty());
    }

    #[test]
    fn huge_frames_are_copied_around_the_viewport() {
        let (mut session, [left, _]) = two_artboards();
        session.camera.zoom = 40.0;
        (session.camera.x, session.camera.y) = (100.0, 2.0);
        session.sandwich.set_active(&[left]);
        session.plan().unwrap();
        let view = session.moving().view;
        assert_eq!((view.width, view.height), (4096, 4096));
        let area = view.area();
        assert!(area.contains(session.camera.visible_world_aabb()));
        // Starts at the edge of the frame instead of wasting pixels above it.
        assert_eq!(area.min.y, -0.1);

        session.shift(left, 30.0);
        assert!(session.plan().unwrap().middle.is_none());
        session.shift(left, 30.0);
        let plan = session.plan().unwrap();
        assert!(plan.surroundings.is_none() && plan.middle.is_some());
    }
}
