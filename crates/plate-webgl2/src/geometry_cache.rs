use std::collections::HashMap;

use plate_geometry::{stroke_to_quads, GradientAtlas, SlugAtlas, SlugShapeHandle};
use plate_math::{Aabb, QuadBezier};
use plate_scene::{Change, FillRule, GradientStop, NodeId, PathCmd, PathData, Scene, Stroke};

/// Curves may be off by this many device pixels.
const PIXEL_TOLERANCE: f32 = 0.15;

/// Rows a Slug texture may fill before old shapes are thrown out.
const MIN_SLUG_ROWS: u32 = 2048;
/// Rows a gradient atlas (16 ramps/row) may fill before old ramps are thrown out.
const MIN_GRADIENT_ROWS: u32 = 256;

/// Which paint of a node a gradient belongs to.
#[derive(Clone, Copy, Debug)]
pub enum PaintSlot {
    Fill,
    Stroke,
}

#[derive(Clone, Copy, Debug)]
struct Packed {
    shape: SlugShapeHandle,
    /// Device pixels per local unit this is accurate for.
    detail: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Entry {
    fill: Option<Packed>,
    stroke: Option<Packed>,
    clip: Option<Packed>,
    /// Gradient rows by [`PaintSlot`].
    rows: [Option<u32>; 2],
}

/// Packs paths and gradients on first use and remembers where they went.
///
/// The atlases only ever grow, so edits leave dead data behind. Once an atlas has doubled since the
/// last cleanup, it starts over with whatever is still visible.
#[derive(Debug)]
pub struct GeometryCache {
    pub slug: SlugAtlas,
    pub gradients: GradientAtlas,
    entries: HashMap<NodeId, Entry>,
    epoch: u32,
    /// Scene version and structure version of the last sync.
    synced: [u64; 2],
    max_slug_rows: u32,
    max_gradient_rows: u32,
}

impl Default for GeometryCache {
    fn default() -> Self {
        Self {
            slug: SlugAtlas::default(),
            gradients: GradientAtlas::default(),
            entries: HashMap::new(),
            epoch: 0,
            synced: [0; 2],
            max_slug_rows: MIN_SLUG_ROWS,
            max_gradient_rows: MIN_GRADIENT_ROWS,
        }
    }
}

impl GeometryCache {
    /// Counts cleanups. Rows uploaded in an earlier epoch are stale.
    pub fn epoch(&self) -> u32 {
        self.epoch
    }

    /// Checks if nothing is packed, not even leftovers.
    pub fn is_empty(&self) -> bool {
        self.slug.curves.is_empty() && self.gradients.is_empty()
    }

    /// Forgets whatever changed in the scene, and consumes its dirty flags.
    pub fn sync(&mut self, scene: &mut Scene) {
        let [version, structure] = self.synced;
        self.synced = [scene.version(), scene.structure_version()];
        if self.synced[0] == version {
            return;
        }
        for (id, change) in scene.changes() {
            match change {
                Change::Moved => {}
                Change::Style => {
                    if let Some(entry) = self.entries.get_mut(&id) {
                        entry.rows = [None; 2];
                    }
                }
                Change::Geometry => {
                    self.entries.remove(&id);
                }
            }
        }
        scene.clear_dirty();
        // Checking every entry is slow, and only needed once nodes may be gone.
        if self.synced[1] != structure {
            self.entries.retain(|id, _| scene.get(*id).is_some());
        }
        // A replaced scene leaves nothing worth keeping.
        if self.entries.is_empty() && !self.is_empty() {
            self.reset();
        }
    }

    /// Checks if an atlas outgrew its budget or the largest texture.
    pub fn is_over_budget(&self, max_texture_size: u32) -> bool {
        self.slug_rows() > self.max_slug_rows.min(max_texture_size)
            || self.gradients.height() > self.max_gradient_rows.min(max_texture_size)
    }

    /// Drops everything. Shapes are packed again when they are next drawn.
    pub fn reset(&mut self) {
        self.slug.reset();
        self.gradients.reset();
        self.entries.clear();
        self.epoch += 1;
    }

    /// Makes room for twice of what is in use. Call after repacking what a reset dropped.
    ///
    /// Never shrinks, since textures do not either. Otherwise zooming out of a small part of a huge
    /// scene would overrun the budget again and pack everything twice.
    pub fn rebudget(&mut self) {
        self.max_slug_rows = self.max_slug_rows.max(self.slug_rows() * 2);
        self.max_gradient_rows = self.max_gradient_rows.max(self.gradients.height() * 2);
    }

    /// Fill outline, accurate at `scale` device pixels per local unit.
    pub fn fill(&mut self, id: NodeId, path: &PathData, scale: f32) -> SlugShapeHandle {
        let entry = self.entries.entry(id).or_default();
        if let Some(packed) = entry.fill.filter(|packed| packed.detail >= scale) {
            return packed.shape;
        }
        let needed = detail_for(scale);
        let curves = path.to_quad_beziers(tolerance(path.bounds(), needed));
        let shape = pack(&mut self.slug, &curves, path.fill_rule);
        // Only cubics depend on the zoom level. Everything else converts exactly.
        let has_cubics = path
            .commands
            .iter()
            .any(|command| matches!(command, PathCmd::CubicTo(..)));
        let detail = if has_cubics { needed } else { f32::INFINITY };
        entry.fill = Some(Packed { shape, detail });
        shape
    }

    /// Clip path outline, accurate at `scale` device pixels per local unit.
    pub fn clip(&mut self, id: NodeId, path: &PathData, scale: f32) -> SlugShapeHandle {
        let entry = self.entries.entry(id).or_default();
        if let Some(packed) = entry.clip.filter(|packed| packed.detail >= scale) {
            return packed.shape;
        }
        let needed = detail_for(scale);
        let curves = path.to_quad_beziers(tolerance(path.bounds(), needed));
        let shape = pack(&mut self.slug, &curves, path.fill_rule);
        let has_cubics = path
            .commands
            .iter()
            .any(|command| matches!(command, PathCmd::CubicTo(..)));
        let detail = if has_cubics { needed } else { f32::INFINITY };
        entry.clip = Some(Packed { shape, detail });
        shape
    }

    /// Stroke outline, accurate at `scale` device pixels per local unit.
    pub fn stroke(
        &mut self,
        id: NodeId,
        path: &PathData,
        stroke: &Stroke,
        scale: f32,
    ) -> SlugShapeHandle {
        let entry = self.entries.entry(id).or_default();
        if let Some(packed) = entry.stroke.filter(|packed| packed.detail >= scale) {
            return packed.shape;
        }
        let detail = detail_for(scale);
        let curves = stroke_to_quads(path, stroke, tolerance(path.bounds(), detail));
        let shape = pack(&mut self.slug, &curves, FillRule::NonZero);
        entry.stroke = Some(Packed { shape, detail });
        shape
    }

    /// Row of a node's gradient ramp.
    pub fn gradient(&mut self, id: NodeId, slot: PaintSlot, stops: &[GradientStop]) -> u32 {
        let entry = self.entries.entry(id).or_default();
        *entry.rows[slot as usize].get_or_insert_with(|| self.gradients.pack(stops))
    }

    fn slug_rows(&self) -> u32 {
        self.slug.curves.height().max(self.slug.bands.height())
    }
}

/// Rounds up to a power of four, so zooming repacks a shape only now and then.
fn detail_for(scale: f32) -> f32 {
    let detail = 4f32.powf(scale.max(1.0).log(4.0).ceil());
    detail.max(scale)
}

/// Allowed error in local units, but never finer than `f32` can hold at these coordinates.
fn tolerance(bounds: Aabb, detail: f32) -> f32 {
    let largest = [bounds.min.x, bounds.min.y, bounds.max.x, bounds.max.y]
        .into_iter()
        .filter(|value| value.is_finite())
        .fold(0.0, |largest: f32, value| largest.max(value.abs()));
    (PIXEL_TOLERANCE / detail).max(largest * 5e-7)
}

fn pack(atlas: &mut SlugAtlas, curves: &[QuadBezier], fill_rule: FillRule) -> SlugShapeHandle {
    let bounds = curves
        .iter()
        .fold(Aabb::EMPTY, |bounds, curve| bounds.union(curve.bounds()));
    atlas.pack(curves, bounds, fill_rule)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plate_math::{Color, Vec2};
    use plate_scene::{PathBuilder, SceneNode, Shape};

    fn blob(cubic: bool) -> PathData {
        let [a, b, c] = [(0.0, 100.0), (100.0, 100.0), (100.0, 0.0)].map(|(x, y)| Vec2::new(x, y));
        let mut builder = PathBuilder::new();
        builder.move_to(Vec2::ZERO);
        if cubic {
            builder.cubic_to(a, b, c);
        } else {
            builder.quad_to(b, c);
        }
        builder.close().build()
    }

    #[test]
    fn repacks_only_when_zoomed_past_the_detail() {
        let mut cache = GeometryCache::default();
        let id = NodeId(1);
        let coarse = cache.fill(id, &blob(true), 1.5);
        for scale in [4.0, 0.01] {
            assert_eq!(cache.fill(id, &blob(true), scale), coarse);
        }
        let fine = cache.fill(id, &blob(true), 300.0);
        assert!(fine.curve_count > coarse.curve_count);

        let exact = cache.fill(NodeId(2), &blob(false), 1.0);
        assert_eq!(cache.fill(NodeId(2), &blob(false), 1e5), exact);
    }

    #[test]
    fn sync_forgets_changed_and_removed_nodes() {
        let mut scene = Scene::new();
        let node = |cubic| SceneNode {
            fill: Some(Color::BLACK.into()),
            ..SceneNode::new(Shape::Path(blob(cubic)))
        };
        let [edited, faded, removed] = [0; 3].map(|_| scene.insert(node(true)));
        let mut cache = GeometryCache::default();
        cache.sync(&mut scene);
        for id in [edited, faded, removed] {
            cache.fill(id, &blob(true), 1.0);
        }
        let packed = cache.slug.curves.len();

        scene.upsert(edited, node(false));
        scene.update(faded, |node| node.opacity = 0.5);
        scene.remove(removed);
        cache.sync(&mut scene);
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(scene.style_dirty().count(), 0);

        cache.fill(faded, &blob(true), 1.0);
        assert_eq!(cache.slug.curves.len(), packed);
        cache.fill(edited, &blob(false), 1.0);
        assert!(cache.slug.curves.len() > packed);

        scene.clear();
        cache.sync(&mut scene);
        assert!(cache.is_empty());
        assert_eq!(cache.epoch(), 1);
    }
}
