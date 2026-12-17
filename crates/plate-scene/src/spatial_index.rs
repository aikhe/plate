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
    /// Range of `items` below this node.
    start: usize,
    end: usize,
    /// Right child of a branch. The left one directly follows its parent.
    right: Option<usize>,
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

    /// Union of all boxes.
    pub fn extent(&self) -> Aabb {
        self.nodes.first().map_or(Aabb::EMPTY, |root| root.bounds)
    }

    /// Number of boxes touching `area`. Much cheaper than a query when most of them are inside.
    pub fn count(&self, area: Aabb) -> usize {
        let mut count = 0;
        self.visit(area, |node| {
            let is_inside = area.contains(node.bounds);
            if is_inside {
                count += node.end - node.start;
            } else if node.right.is_none() {
                count += self.touching(node, area).count();
            }
            !is_inside
        });
        count
    }

    /// Indices of boxes touching `area`, in ascending order.
    pub fn query(&self, area: Aabb) -> Vec<u32> {
        let mut found = Vec::new();
        self.visit(area, |node| {
            if node.right.is_none() {
                found.extend(self.touching(node, area));
            }
            true
        });
        found.sort_unstable();
        found
    }

    /// Walks every node touching `area`, going below those where `enter` returns true.
    fn visit(&self, area: Aabb, mut enter: impl FnMut(&BvhNode) -> bool) {
        let mut stack = Vec::new();
        if !self.nodes.is_empty() {
            stack.push(0);
        }
        while let Some(index) = stack.pop() {
            let node = &self.nodes[index];
            if !node.bounds.intersects(area) || !enter(node) {
                continue;
            }
            if let Some(right) = node.right {
                stack.extend([right, index + 1]);
            }
        }
    }

    fn touching(&self, leaf: &BvhNode, area: Aabb) -> impl Iterator<Item = u32> + '_ {
        let items = self.items[leaf.start..leaf.end].iter().copied();
        items.filter(move |item| self.bounds[*item as usize].intersects(area))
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
        start,
        end: start + items.len(),
        right: None,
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
    nodes[index].right = Some(nodes.len());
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
            assert_eq!(index.count(area), expected.len());
        }
        let extent = boxes.iter().fold(Aabb::EMPTY, |all, b| all.union(*b));
        assert_eq!(index.extent(), extent);
        assert!(SpatialIndex::default().query(Aabb::INFINITE).is_empty());
    }
}
