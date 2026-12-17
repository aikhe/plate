use plate_math::{Aabb, Vec2};

const LEAF_SIZE: usize = 8;

/// Bounding volume hierarchy over a list of boxes, which may move but not come or go.
#[derive(Clone, Debug, Default)]
pub struct SpatialIndex {
    /// Parents come before their children.
    nodes: Vec<BvhNode>,
    /// Box indices, grouped so every leaf owns a contiguous run.
    items: Vec<u32>,
    /// Empty boxes are all stored as [`Aabb::EMPTY`], so they never stretch a union.
    bounds: Vec<Aabb>,
    /// Leaf holding each box.
    leaves: Vec<usize>,
    /// Updates since the tree was built.
    updates: usize,
}

#[derive(Clone, Copy, Debug)]
struct BvhNode {
    bounds: Aabb,
    /// Number of boxes below this node, not counting empty ones.
    count: usize,
    /// Range of `items` below this node.
    start: usize,
    end: usize,
    parent: Option<usize>,
    /// Right child of a branch. The left one directly follows its parent.
    right: Option<usize>,
}

impl SpatialIndex {
    /// Builds the tree. Empty boxes are never returned by queries.
    pub fn build(mut bounds: Vec<Aabb>) -> Self {
        for bounds in &mut bounds {
            *bounds = normalize(*bounds);
        }
        let mut items: Vec<u32> = (0u32..).zip(&bounds).map(|(item, _)| item).collect();
        let mut nodes = Vec::new();
        if !items.is_empty() {
            build_node(&mut nodes, &mut items, 0, None, &bounds);
        }
        let mut leaves = vec![0; bounds.len()];
        for (index, node) in nodes.iter().enumerate() {
            if node.right.is_none() {
                for item in &items[node.start..node.end] {
                    leaves[*item as usize] = index;
                }
            }
        }
        let mut index = Self {
            nodes,
            items,
            bounds,
            leaves,
            updates: 0,
        };
        index.refit_all();
        index
    }

    /// Replaces consecutive boxes, starting at `first`. Moving a few of them only touches the
    /// nodes above each.
    pub fn update(&mut self, first: usize, bounds: impl ExactSizeIterator<Item = Aabb>) {
        // Stretched nodes slow queries down. This is rare enough to cost nothing on average.
        self.updates += 1;
        let is_worn = self.updates > self.bounds.len();
        let is_bulk = is_worn || bounds.len() * LEAF_SIZE > self.bounds.len();
        for (item, bounds) in (first..).zip(bounds) {
            self.bounds[item] = normalize(bounds);
            if !is_bulk {
                let mut above = Some(self.leaves[item]);
                while let Some(index) = above {
                    self.refit(index);
                    above = self.nodes[index].parent;
                }
            }
        }
        if is_worn {
            *self = Self::build(std::mem::take(&mut self.bounds));
        } else if is_bulk {
            self.refit_all();
        }
    }

    fn refit_all(&mut self) {
        for index in (0..self.nodes.len()).rev() {
            self.refit(index);
        }
    }

    /// Fits a node to whatever is directly below it.
    fn refit(&mut self, index: usize) {
        let node = self.nodes[index];
        let (bounds, count) = if let Some(right) = node.right {
            let [left, right] = [index + 1, right].map(|child| self.nodes[child]);
            (left.bounds.union(right.bounds), left.count + right.count)
        } else {
            let boxes = self.items[node.start..node.end]
                .iter()
                .map(|item| self.bounds[*item as usize]);
            boxes.fold((Aabb::EMPTY, 0), |(total, count), bounds| {
                (total.union(bounds), count + usize::from(!bounds.is_empty()))
            })
        };
        self.nodes[index].bounds = bounds;
        self.nodes[index].count = count;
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
                count += node.count;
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

fn normalize(bounds: Aabb) -> Aabb {
    if bounds.is_empty() {
        Aabb::EMPTY
    } else {
        bounds
    }
}

/// Splits items at the median center along the widest axis, which bounds the depth at `log2(n)`.
fn build_node(
    nodes: &mut Vec<BvhNode>,
    items: &mut [u32],
    start: usize,
    parent: Option<usize>,
    bounds: &[Aabb],
) {
    let total = items.iter().fold(Aabb::EMPTY, |total, item| {
        total.union(bounds[*item as usize])
    });
    let index = nodes.len();
    nodes.push(BvhNode {
        bounds: total,
        count: 0,
        start,
        end: start + items.len(),
        parent,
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
    build_node(nodes, left, start, Some(index), bounds);
    nodes[index].right = Some(nodes.len());
    build_node(nodes, right, start + middle, Some(index), bounds);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxes() -> Vec<Aabb> {
        (0..500u16)
            .map(|i| {
                let i = f32::from(i);
                let (x, y) = (i * 37.0 % 1000.0, i * 91.0 % 700.0);
                Aabb::from_xywh(x, y, i % 13.0, i % 29.0)
            })
            // Inverted, like a shape outside of its clipping frame.
            .chain([Aabb::EMPTY, Aabb::from_xywh(5000.0, 0.0, -10.0, 5.0)])
            .collect()
    }

    fn assert_matches_scan(index: &SpatialIndex, boxes: &[Aabb]) {
        for area in [
            Aabb::from_xywh(100.0, 100.0, 250.0, 80.0),
            Aabb::from_xywh(500.0, 300.0, 0.0, 0.0),
            Aabb::from_xywh(-50.0, -50.0, 10.0, 10.0),
            Aabb::INFINITE,
        ] {
            let expected: Vec<u32> = (0u32..)
                .zip(boxes)
                .filter(|(_, bounds)| bounds.intersects(area))
                .map(|(i, _)| i)
                .collect();
            assert_eq!(index.query(area), expected);
            assert_eq!(index.count(area), expected.len());
        }
        let solid = boxes.iter().filter(|bounds| !bounds.is_empty());
        let extent = solid.fold(Aabb::EMPTY, |all, b| all.union(*b));
        assert_eq!(index.extent(), extent);
    }

    #[test]
    fn updates_match_a_linear_scan() {
        let mut boxes = boxes();
        let mut index = SpatialIndex::build(boxes.clone());
        // One box, a few, and nearly all of them. Enough rounds to rebuild the tree once.
        for round in 0..400usize {
            let x = round as f32;
            for (first, count) in [(round, 1), (round, 20), (2, 490)] {
                for bounds in &mut boxes[first..first + count] {
                    *bounds = match round % 3 {
                        0 => Aabb::from_xywh(x * 7.0 - 300.0, bounds.min.y, 20.0, 10.0),
                        1 => Aabb::EMPTY,
                        _ => Aabb::from_xywh(x, 900.0 - x, 5.0, 300.0),
                    };
                }
                index.update(first, boxes[first..first + count].iter().copied());
                if round % 20 < 3 {
                    assert_matches_scan(&index, &boxes);
                }
            }
        }
    }

    #[test]
    fn matches_a_linear_scan() {
        let boxes = boxes();
        assert_matches_scan(&SpatialIndex::build(boxes.clone()), &boxes);
        assert!(SpatialIndex::default().query(Aabb::INFINITE).is_empty());
    }
}
