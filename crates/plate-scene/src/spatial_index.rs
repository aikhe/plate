use plate_math::{Aabb, Vec2};

const LEAF_SIZE: usize = 8;

/// Static bounding volume hierarchy over a list of boxes.
#[derive(Clone, Debug, Default)]
pub struct SpatialIndex {
    nodes: Vec<BvhNode>,
    /// Box indices, grouped so every leaf owns a contiguous run.
    items: Vec<u32>,
    bounds: Vec<Aabb>,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Aabb,
    kind: NodeKind,
}

#[derive(Clone, Copy, Debug)]
enum NodeKind {
    Leaf {
        start: usize,
        end: usize,
    },
    /// The left child directly follows its parent.
    Branch {
        right: usize,
    },
}

impl SpatialIndex {
    /// Builds the tree. Empty boxes are never returned by queries.
    pub fn build(bounds: Vec<Aabb>) -> Self {
        let mut items: Vec<u32> = (0u32..)
            .zip(&bounds)
            .filter(|(_, bounds)| !bounds.is_empty())
            .map(|(item, _)| item)
            .collect();
        let mut nodes = Vec::new();
        if !items.is_empty() {
            build_node(&mut nodes, &mut items, 0, &bounds);
        }
        Self {
            nodes,
            items,
            bounds,
        }
    }

    /// Indices of boxes touching `area`, in ascending order.
    pub fn query(&self, area: Aabb) -> Vec<u32> {
        let mut found = Vec::new();
        let mut stack = Vec::new();
        if !self.nodes.is_empty() {
            stack.push(0);
        }
        while let Some(index) = stack.pop() {
            let node = &self.nodes[index];
            if !node.bounds.intersects(area) {
                continue;
            }
            match node.kind {
                NodeKind::Branch { right } => stack.extend([right, index + 1]),
                NodeKind::Leaf { start, end } => found.extend(
                    self.items[start..end]
                        .iter()
                        .filter(|item| self.bounds[**item as usize].intersects(area)),
                ),
            }
        }
        found.sort_unstable();
        found
    }
}

/// Splits items at the median center along the widest axis, which bounds the depth at `log2(n)`.
fn build_node(nodes: &mut Vec<BvhNode>, items: &mut [u32], start: usize, bounds: &[Aabb]) {
    let total = items.iter().fold(Aabb::EMPTY, |total, item| {
        total.union(bounds[*item as usize])
    });
    let index = nodes.len();
    nodes.push(BvhNode {
        bounds: total,
        kind: NodeKind::Leaf {
            start,
            end: start + items.len(),
        },
    });
    if items.len() <= LEAF_SIZE {
        return;
    }

    let axis: fn(Vec2) -> f32 = if total.width() >= total.height() {
        |center| center.x
    } else {
        |center| center.y
    };
    let center = |item: &u32| axis(bounds[*item as usize].center());
    let middle = items.len() / 2;
    items.select_nth_unstable_by(middle, |a, b| center(a).total_cmp(&center(b)));

    let (left, right) = items.split_at_mut(middle);
    build_node(nodes, left, start, bounds);
    nodes[index].kind = NodeKind::Branch { right: nodes.len() };
    build_node(nodes, right, start + middle, bounds);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_linear_scan() {
        let boxes: Vec<Aabb> = (0..500u16)
            .map(|i| {
                let i = f32::from(i);
                let (x, y) = (i * 37.0 % 1000.0, i * 91.0 % 700.0);
                Aabb::from_xywh(x, y, i % 13.0, i % 29.0)
            })
            .chain([Aabb::EMPTY])
            .collect();
        let index = SpatialIndex::build(boxes.clone());
        for area in [
            Aabb::from_xywh(100.0, 100.0, 250.0, 80.0),
            Aabb::from_xywh(500.0, 300.0, 0.0, 0.0),
            Aabb::from_xywh(-50.0, -50.0, 10.0, 10.0),
            Aabb::INFINITE,
        ] {
            let expected: Vec<u32> = (0u32..)
                .zip(&boxes)
                .filter(|(_, bounds)| bounds.intersects(area))
                .map(|(i, _)| i)
                .collect();
            assert_eq!(index.query(area), expected);
        }
        assert!(SpatialIndex::default().query(Aabb::INFINITE).is_empty());
    }
}
