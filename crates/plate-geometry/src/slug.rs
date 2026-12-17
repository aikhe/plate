use plate_math::{root_code, Aabb, QuadBezier, Vec2, ROOT_FIRST, ROOT_SECOND};
use plate_scene::FillRule;

use crate::{BandAtlas, CurveAtlas, ATLAS_WIDTH};

/// Most bands a shape can have along each axis.
pub const MAX_BANDS: u32 = 32;

/// Curve and band textures shared by all packed shapes.
///
/// A shape takes one contiguous run of band texels:
///
/// ```text
/// band_offset            h_bands headers   [curve_count, list_offset, 0, 0]
/// band_offset + h_bands  v_bands headers   [curve_count, list_offset, 0, 0]
/// list_offset + k        curve references  [curve_x, curve_y, 0, 0]
/// ```
///
/// A curve takes two curve texels on the same row: `[p0, p1]` at `(curve_x, curve_y)` and
/// `[p2, 0, 0]` right after it.
#[derive(Clone, Debug, Default)]
pub struct SlugAtlas {
    pub curves: CurveAtlas,
    pub bands: BandAtlas,
}

/// Everything the shader needs to find and evaluate a packed shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlugShapeHandle {
    pub bounds: Aabb,
    /// Linear index of the first band header.
    pub band_offset: u32,
    pub h_bands: u32,
    pub v_bands: u32,
    pub fill_rule: FillRule,
    pub curve_count: u32,
}

impl SlugShapeHandle {
    /// Bands per local unit, as `(v_bands / width, h_bands / height)`. Band indices are
    /// `floor((point - bounds.min) * band_scale)`, clamped to the band counts.
    pub fn band_scale(&self) -> Vec2 {
        Vec2::new(
            band_scale(self.bounds.width(), self.v_bands),
            band_scale(self.bounds.height(), self.h_bands),
        )
    }
}

impl SlugAtlas {
    /// Packs closed contours. `bounds` must contain every curve.
    pub fn pack(
        &mut self,
        curves: &[QuadBezier],
        bounds: Aabb,
        fill_rule: FillRule,
    ) -> SlugShapeHandle {
        let curves: Vec<QuadBezier> = curves
            .iter()
            .filter(|curve| curve.p0 != curve.p1 || curve.p1 != curve.p2)
            .copied()
            .collect();
        let curve_count = curves.len() as u32;

        let texels: Vec<[f32; 4]> = curves
            .iter()
            .flat_map(|QuadBezier { p0, p1, p2 }| {
                [[p0.x, p0.y, p1.x, p1.y], [p2.x, p2.y, 0.0, 0.0]]
            })
            .collect();
        let first_curve = self.curves.append(&texels);

        let h_bands = band_count(curve_count, bounds.height());
        let v_bands = band_count(curve_count, bounds.width());
        let transposed: Vec<QuadBezier> = curves.iter().map(QuadBezier::transpose).collect();
        let mut lists = assign_bands(&curves, bounds.min.y, bounds.max.y, h_bands);
        lists.extend(assign_bands(
            &transposed,
            bounds.min.x,
            bounds.max.x,
            v_bands,
        ));

        let band_offset = self.bands.len();
        let mut list_offset = band_offset + h_bands + v_bands;
        let mut texels = Vec::new();
        for list in &lists {
            let count = list.len() as u32;
            texels.push([count, list_offset, 0, 0]);
            list_offset += count;
        }
        texels.extend(lists.iter().flatten().map(|curve| {
            let [x, y] = CurveAtlas::coords(first_curve + curve * 2);
            [x, y, 0, 0]
        }));
        self.bands.append(&texels);

        SlugShapeHandle {
            bounds,
            band_offset,
            h_bands,
            v_bands,
            fill_rule,
            curve_count,
        }
    }

    /// Drops every shape. All handles become invalid.
    pub fn reset(&mut self) {
        self.curves.reset();
        self.bands.reset();
    }
}

/// Grows with the square root of the curve count: 4 bands for a rectangle, 32 from 256 curves.
fn band_count(curve_count: u32, size: f32) -> u32 {
    if curve_count == 0 || size <= 0.0 {
        return 1;
    }
    let count = (curve_count as f32).sqrt() * 2.0;
    (count.ceil() as u32).clamp(4, MAX_BANDS)
}

fn band_scale(size: f32, count: u32) -> f32 {
    if size > 0.0 {
        count as f32 / size
    } else {
        0.0
    }
}

/// Lists the curves touching each horizontal band, sorted by descending max X so a ray toward +X
/// can stop at the first curve behind it.
fn assign_bands(curves: &[QuadBezier], min: f32, max: f32, count: u32) -> Vec<Vec<u32>> {
    let scale = band_scale(max - min, count);
    // Keeps curves on a band edge in both bands when the shader rounds differently.
    let margin = (max - min) * 1e-4 + min.abs().max(max.abs()) * 1e-6;
    let band = |y: f32| ((y - min) * scale).clamp(0.0, (count - 1) as f32) as usize;

    let mut order: Vec<(f32, u32, &QuadBezier)> = (0u32..)
        .zip(curves)
        .filter(|(_, curve)| curve.p0.y != curve.p1.y || curve.p1.y != curve.p2.y)
        .map(|(index, curve)| (curve.p0.x.max(curve.p1.x).max(curve.p2.x), index, curve))
        .collect();
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut bands = vec![Vec::new(); count as usize];
    for (_, index, curve) in order {
        let bounds = curve.bounds();
        for list in &mut bands[band(bounds.min.y - margin)..=band(bounds.max.y + margin)] {
            list.push(index);
        }
    }
    bands
}

/// Reference version of the Slug fragment shader. Returns antialiased coverage in `0..=1`.
///
/// Reads the packed textures exactly as the GPU does. `pixels_per_unit` is `1 / fwidth(point)`.
pub fn eval_slug_coverage(
    atlas: &SlugAtlas,
    shape: &SlugShapeHandle,
    point: Vec2,
    pixels_per_unit: Vec2,
) -> f32 {
    let from_min = (point - shape.bounds.min).max(Vec2::ZERO);
    let scale = shape.band_scale();
    let h_band = ((from_min.y * scale.y) as u32).min(shape.h_bands - 1);
    let v_band = ((from_min.x * scale.x) as u32).min(shape.v_bands - 1);

    let (x_cover, x_weight) = ray_coverage(
        atlas,
        shape.band_offset + h_band,
        pixels_per_unit.x,
        |curve| curve.translate(-point),
    );
    // Swapping axes mirrors the curve, which flips the winding sign.
    let (y_cover, y_weight) = ray_coverage(
        atlas,
        shape.band_offset + shape.h_bands + v_band,
        pixels_per_unit.y,
        |curve| curve.translate(-point).transpose(),
    );
    let y_cover = -y_cover;

    let weighted =
        (x_cover * x_weight + y_cover * y_weight).abs() / (x_weight + y_weight).max(1.0 / 65536.0);
    let coverage = weighted.max(x_cover.abs().min(y_cover.abs()));
    match shape.fill_rule {
        FillRule::NonZero => coverage.min(1.0),
        FillRule::EvenOdd => 1.0 - (1.0 - (coverage * 0.5).fract() * 2.0).abs(),
    }
}

/// Walks one band along +X from the origin. Returns the signed coverage, and how much to trust it
/// based on how close the nearest crossing is to the pixel center.
fn ray_coverage(
    atlas: &SlugAtlas,
    header: u32,
    pixels_per_unit: f32,
    to_ray_space: impl Fn(QuadBezier) -> QuadBezier,
) -> (f32, f32) {
    let [count, list_offset, ..] = atlas.bands.texel(header);
    let mut coverage = 0.0;
    let mut weight = 0.0f32;

    for reference in list_offset..list_offset + count {
        let [x, y, ..] = atlas.bands.texel(reference);
        let index = y * ATLAS_WIDTH + x;
        let [x0, y0, x1, y1] = atlas.curves.texel(index);
        let [x2, y2, ..] = atlas.curves.texel(index + 1);
        let curve = to_ray_space(QuadBezier::new(
            Vec2::new(x0, y0),
            Vec2::new(x1, y1),
            Vec2::new(x2, y2),
        ));

        if curve.p0.x.max(curve.p1.x).max(curve.p2.x) * pixels_per_unit < -0.5 {
            break;
        }
        let code = root_code(curve.p0.y, curve.p1.y, curve.p2.y);
        if code == 0 {
            continue;
        }
        let [first, second] = curve.solve_horizontal().map(|x| x * pixels_per_unit);
        if code & ROOT_FIRST != 0 {
            coverage += (first + 0.5).clamp(0.0, 1.0);
            weight = weight.max((1.0 - first.abs() * 2.0).clamp(0.0, 1.0));
        }
        if code & ROOT_SECOND != 0 {
            coverage -= (second + 0.5).clamp(0.0, 1.0);
            weight = weight.max((1.0 - second.abs() * 2.0).clamp(0.0, 1.0));
        }
    }
    (coverage, weight)
}

#[cfg(test)]
mod tests {
    use super::*;
    use plate_math::winding_number;
    use plate_scene::{PathBuilder, PathData};

    const UNIT: Vec2 = Vec2::new(1.0, 1.0);
    const CENTER: Vec2 = Vec2::new(50.0, 50.0);

    const fn v(x: f32, y: f32) -> Vec2 {
        Vec2::new(x, y)
    }

    /// Appends a circle made of four cubics.
    fn circle(builder: &mut PathBuilder, radius: f32, reverse: bool) {
        let k = 0.552_284_8;
        let spin = if reverse { -1.0 } else { 1.0 };
        let at = |x: f32, y: f32| CENTER + v(x, y * spin) * radius;
        builder
            .move_to(at(1.0, 0.0))
            .cubic_to(at(1.0, k), at(k, 1.0), at(0.0, 1.0))
            .cubic_to(at(-k, 1.0), at(-1.0, k), at(-1.0, 0.0))
            .cubic_to(at(-1.0, -k), at(-k, -1.0), at(0.0, -1.0))
            .cubic_to(at(k, -1.0), at(1.0, -k), at(1.0, 0.0))
            .close();
    }

    /// Letter O with an outer radius of 40 and an inner radius of 20.
    fn ring(reverse_hole: bool, fill_rule: FillRule) -> PathData {
        let mut builder = PathBuilder::new();
        circle(&mut builder, 40.0, false);
        circle(&mut builder, 20.0, reverse_hole);
        builder.fill_rule(fill_rule).build()
    }

    fn pack(atlas: &mut SlugAtlas, path: &PathData) -> SlugShapeHandle {
        atlas.pack(&path.to_quad_beziers(0.01), path.bounds(), path.fill_rule)
    }

    /// Area of a pixel covered by the ring, by supersampling.
    fn ring_area(pixel: Vec2, hole: bool) -> f32 {
        const SIDE: u8 = 16;
        let offset = |i: u8| (f32::from(i) + 0.5) / f32::from(SIDE) - 0.5;
        let inside = (0..SIDE)
            .flat_map(|x| (0..SIDE).map(move |y| v(offset(x), offset(y))))
            .filter(|offset| {
                let radius = (pixel + *offset).distance(CENTER);
                radius <= 40.0 && (!hole || radius >= 20.0)
            })
            .count();
        inside as f32 / (f32::from(SIDE) * f32::from(SIDE))
    }

    #[test]
    fn ring_coverage_matches_its_area() {
        let cases = [
            (false, FillRule::EvenOdd, true),
            (true, FillRule::EvenOdd, true),
            (true, FillRule::NonZero, true),
            (false, FillRule::NonZero, false),
        ];
        let mut atlas = SlugAtlas::default();
        for (reverse_hole, fill_rule, has_hole) in cases {
            let shape = pack(&mut atlas, &ring(reverse_hole, fill_rule));
            let coverage = |p| eval_slug_coverage(&atlas, &shape, p, UNIT);
            assert_eq!(coverage(CENTER), if has_hole { 0.0 } else { 1.0 });
            assert_eq!(coverage(v(20.0, 50.0)), 1.0);
            assert_eq!(coverage(v(12.0, 12.0)), 0.0);

            for y in 5..95u8 {
                for x in 5..95u8 {
                    let pixel = v(f32::from(x) + 0.37, f32::from(y) + 0.61);
                    let (actual, expected) = (coverage(pixel), ring_area(pixel, has_hole));
                    assert!(
                        (actual - expected).abs() < 0.15,
                        "{fill_rule:?} at {pixel:?}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn edges_are_antialiased_at_any_zoom() {
        let path = ring(false, FillRule::EvenOdd);
        let mut atlas = SlugAtlas::default();
        let shape = atlas.pack(&path.to_quad_beziers(1e-4), path.bounds(), path.fill_rule);
        // Samples at 45 degrees. At the circle's extremes a ray runs along the edge, where Slug
        // averages in a useless second sample.
        let outward = UNIT.normalize();
        for zoom in [0.5, 1.0, 64.0] {
            let at = |pixels: f32| {
                let point = CENTER + outward * (40.0 + pixels / zoom);
                eval_slug_coverage(&atlas, &shape, point, UNIT * zoom)
            };
            assert!((at(0.0) - 0.5).abs() < 0.05, "{} at {zoom}", at(0.0));
            assert!(at(-0.75) > 0.99);
            assert!(at(0.75) < 0.01);
        }
    }

    #[test]
    fn lines_stay_exact_far_from_the_origin() {
        let corners = [(50.0, 0.0), (100.0, 37.0), (61.0, 100.0), (0.0, 43.0)]
            .map(|(x, y)| v(x + 9000.3, y + 7000.7));
        let curves: Vec<_> = (0..4)
            .map(|i| QuadBezier::from_line(corners[i], corners[(i + 1) % 4]))
            .collect();
        let mut atlas = SlugAtlas::default();
        let shape = atlas.pack(&curves, Aabb::from_points(corners), FillRule::NonZero);
        for y in 0..100u8 {
            for x in 0..100u8 {
                let p = v(f32::from(x) + 9000.0, f32::from(y) + 7000.0);
                if curves.iter().any(|curve| curve.distance(p) < 1.0) {
                    continue;
                }
                let inside = winding_number(&curves, p) != 0;
                let coverage = eval_slug_coverage(&atlas, &shape, p, UNIT);
                assert_eq!(coverage, if inside { 1.0 } else { 0.0 }, "{p:?}");
            }
        }
    }

    #[test]
    fn layout_matches_the_shader_contract() {
        let mut atlas = SlugAtlas::default();
        pack(&mut atlas, &ring(false, FillRule::EvenOdd));
        let used = atlas.bands.len();
        let shape = pack(&mut atlas, &ring(true, FillRule::NonZero));
        assert_eq!(shape.band_offset, used);
        assert!((4..=MAX_BANDS).contains(&shape.h_bands));

        let mut next_list = shape.band_offset + shape.h_bands + shape.v_bands;
        for band in 0..shape.h_bands + shape.v_bands {
            let [count, list_offset, ..] = atlas.bands.texel(shape.band_offset + band);
            assert_eq!(list_offset, next_list);
            next_list += count;

            let farthest: Vec<f32> = (list_offset..next_list)
                .map(|reference| {
                    let [x, y, ..] = atlas.bands.texel(reference);
                    assert_eq!(x % 2, 0);
                    let [x0, y0, x1, y1] = atlas.curves.texel(y * ATLAS_WIDTH + x);
                    let [x2, y2, ..] = atlas.curves.texel(y * ATLAS_WIDTH + x + 1);
                    if band < shape.h_bands {
                        x0.max(x1).max(x2)
                    } else {
                        y0.max(y1).max(y2)
                    }
                })
                .collect();
            assert!(farthest.is_sorted_by(|a, b| a >= b));
        }
        assert_eq!(atlas.bands.len(), next_list);
    }

    #[test]
    fn curves_wrap_to_new_rows() {
        let mut atlas = SlugAtlas::default();
        let path = ring(false, FillRule::EvenOdd);
        while atlas.curves.height() < 3 || atlas.bands.height() < 3 {
            pack(&mut atlas, &path);
        }
        let shape = pack(&mut atlas, &path);
        assert_eq!(
            atlas.curves.data().len() as u32,
            atlas.curves.height() * ATLAS_WIDTH * 4
        );
        assert_eq!(eval_slug_coverage(&atlas, &shape, v(20.0, 50.0), UNIT), 1.0);
        assert_eq!(eval_slug_coverage(&atlas, &shape, CENTER, UNIT), 0.0);

        atlas.bands.mark_clean();
        assert!(!atlas.bands.is_dirty());
        atlas.reset();
        assert!(atlas.bands.is_dirty() && atlas.bands.is_empty());
    }

    #[test]
    fn degenerate_shapes_are_empty() {
        let mut atlas = SlugAtlas::default();
        let p = v(5.0, 5.0);
        let dot = [QuadBezier::new(p, p, p)];
        let line = [
            QuadBezier::from_line(p, v(9.0, 5.0)),
            QuadBezier::from_line(v(9.0, 5.0), p),
        ];
        for (curves, bounds, count) in [
            (&[][..], Aabb::EMPTY, 0),
            (&dot[..], Aabb::from_points([p]), 0),
            (&line[..], Aabb::from_xywh(5.0, 5.0, 4.0, 0.0), 2),
        ] {
            let shape = atlas.pack(curves, bounds, FillRule::NonZero);
            assert_eq!(shape.curve_count, count);
            for point in [p, v(7.0, 5.0), v(7.0, 5.3)] {
                assert_eq!(eval_slug_coverage(&atlas, &shape, point, UNIT), 0.0);
            }
        }
    }
}
