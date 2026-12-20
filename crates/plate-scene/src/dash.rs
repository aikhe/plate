//! Cuts outlines into dashes, the way SVG `stroke-dasharray` does.

use plate_math::{Affine2D, Vec2};

use crate::{Contour, Stroke};

/// A contour that would fall into more dashes than this stays solid. They would be far too small to
/// tell apart, and take more curves than a GPU can walk.
const MAX_DASHES: f64 = 65536.0;

/// Share of a contour's length that rounding may move a dash by.
const ROUNDING: f64 = 1e-6;

impl Contour {
    /// Cuts the contour where the stroke has gaps. Solid strokes keep it whole.
    ///
    /// A dash that runs across the start of a closed contour stays in one piece, so the corner there
    /// gets a join like any other.
    #[must_use]
    pub fn dashes(self, stroke: &Stroke) -> Vec<Self> {
        if !stroke.is_dashed() {
            return vec![self];
        }
        let mut total = 0.0;
        let starts: Vec<f64> = self
            .curves
            .iter()
            .map(|curve| {
                let start = total;
                total += curve.length();
                start
            })
            .collect();
        let Some(ranges) = dash_ranges(stroke, total) else {
            return vec![self];
        };
        let is_whole = ranges == [[0.0, total]];
        if is_whole {
            return vec![self];
        }

        let runs_across_start = self.closed
            && ranges.first().is_some_and(|[from, _]| *from == 0.0)
            && ranges.last().is_some_and(|[_, to]| *to == total);
        let mut dashes: Vec<Self> = ranges
            .into_iter()
            .map(|range| self.cut(&starts, range, total * ROUNDING))
            .collect();
        if runs_across_start {
            if let Some(mut last) = dashes.pop() {
                last.curves.append(&mut dashes[0].curves);
                dashes[0] = last;
            }
        }
        dashes
    }

    /// The part between two distances from the start. `starts` has the distance of every curve.
    fn cut(&self, starts: &[f64], [from, to]: [f64; 2], slack: f64) -> Self {
        let first = starts
            .partition_point(|start| *start <= from + slack)
            .saturating_sub(1);
        let param = |index: usize, at: f64| self.curves[index].param_at_length(at - starts[index]);
        let t0 = param(first, from);
        let curves = (first..self.curves.len())
            .take_while(|index| starts[*index] + slack < to)
            .filter_map(|index| {
                let start = if index == first { t0 } else { 0.0 };
                let end = param(index, to);
                (end > start).then(|| self.curves[index].between(start, end))
            })
            .collect();
        Self {
            start: self.curves[first].eval(t0),
            curves,
            closed: false,
            direction: self.curves[first].tangent(t0),
        }
    }

    /// How far a point is past an open end, and how far to the side. Has one pair for every curve
    /// within `reach`, all measured after `transform`.
    pub(crate) fn offsets<'a>(
        &'a self,
        point: Vec2,
        transform: &'a Affine2D,
        reach: f32,
    ) -> impl Iterator<Item = [f32; 2]> + 'a {
        /// How close to 0 or 1 the closest point's parameter has to be to count as an end.
        const END: f32 = 1e-5;

        let from_end = move |end: Vec2, outward: Vec2| {
            let delta = point - end;
            [delta.dot(outward), delta.cross(outward).abs()]
        };
        let dot = self.curves.is_empty().then(|| {
            let start = transform.transform_point(self.start);
            let next = transform.transform_point(self.start + self.direction);
            let [along, aside] = from_end(start, (next - start).normalize());
            // Both ends are here, so everything is past one of them.
            [along.abs().max(f32::MIN_POSITIVE), aside]
        });
        let is_last = move |index| index + 1 == self.curves.len();
        let curves = self.curves.iter().enumerate();
        let offsets = curves
            .map(|(index, curve)| (index, curve.transform(transform)))
            .filter(move |(_, curve)| curve.bounds().expand(reach).contains_point(point))
            .map(move |(index, curve)| {
                let t = curve.nearest(point);
                let past_end = if self.closed {
                    None
                } else if index == 0 && t < END {
                    Some(from_end(curve.p0, -curve.tangent(0.0)))
                } else if is_last(index) && t > 1.0 - END {
                    Some(from_end(curve.p2, curve.tangent(1.0)))
                } else {
                    None
                };
                past_end
                    .filter(|[past, _]| *past > 0.0)
                    .unwrap_or_else(|| [0.0, curve.eval(t).distance(point)])
            });
        dot.into_iter().chain(offsets)
    }
}

/// Start and end of every dash along a contour of length `total`. `None` if it has to stay solid.
fn dash_ranges(stroke: &Stroke, total: f64) -> Option<Vec<[f64; 2]>> {
    let lengths: Vec<f64> = stroke.dash_array.iter().copied().map(f64::from).collect();
    let repeats = 1 + lengths.len() % 2;
    let period = lengths.iter().sum::<f64>() * repeats as f64;
    let count = total / period * (lengths.len() * repeats / 2) as f64;
    // Also catches contours without a length, and lengths that overflowed.
    let is_possible = total > 0.0 && count <= MAX_DASHES;
    if !is_possible {
        return None;
    }

    let offset = f64::from(stroke.dash_offset).rem_euclid(period);
    let mut skipped = if offset.is_finite() { offset } else { 0.0 };
    // Even entries are dashes, odd ones are gaps.
    let mut index = 0;
    let length = |index: usize| lengths[index % lengths.len()];
    // Dashes may have no length, and still show their caps.
    while skipped > length(index) || skipped == length(index) && skipped > 0.0 {
        skipped -= length(index);
        index += 1;
    }

    let mut ranges = Vec::with_capacity(count as usize + 2);
    let last = total * (1.0 - ROUNDING);
    let mut at = 0.0;
    let mut left = length(index) - skipped;
    while at < last {
        let end = at + left;
        if index % 2 == 0 {
            ranges.push([at, if end > last { total } else { end }]);
        }
        at = end;
        index += 1;
        left = length(index);
    }
    Some(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PathBuilder, PathData};
    use plate_math::Color;

    const fn v(x: f32, y: f32) -> Vec2 {
        Vec2::new(x, y)
    }

    fn dashed(dash_array: &[f32], dash_offset: f32) -> Stroke {
        Stroke {
            dash_array: dash_array.to_vec(),
            dash_offset,
            ..Stroke::new(Color::BLACK, 2.0)
        }
    }

    fn dashes(path: &PathData, stroke: &Stroke) -> Vec<Contour> {
        let contours = path.contours(0.01).into_iter();
        contours
            .flat_map(|contour| contour.dashes(stroke))
            .collect()
    }

    /// Where the dashes of a line that is 100 long start and end.
    fn on_line(dash_array: &[f32], dash_offset: f32) -> Vec<[f32; 2]> {
        let line = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .line_to(v(60.0, 0.0))
            .line_to(v(100.0, 0.0))
            .build();
        let ends = |dash: &Contour| {
            let end = dash.curves.last().map_or(dash.start, |curve| curve.p2);
            [dash.start.x, end.x].map(|x| (x * 100.0).round() / 100.0)
        };
        let stroke = dashed(dash_array, dash_offset);
        dashes(&line, &stroke).iter().map(ends).collect()
    }

    #[test]
    fn dashes_follow_the_pattern() {
        assert_eq!(on_line(&[30.0, 20.0], 0.0), [[0.0, 30.0], [50.0, 80.0]]);
        // Lists with an odd length run twice, so dashes and gaps trade places.
        let odd = [[0.0, 20.0], [40.0, 60.0], [80.0, 100.0]];
        assert_eq!(on_line(&[20.0], 0.0), odd);
        let uneven = [[0.0, 10.0], [30.0, 60.0], [70.0, 90.0]];
        assert_eq!(on_line(&[10.0, 20.0, 30.0], 0.0), uneven);
        assert_eq!(on_line(&[0.0, 40.0], 0.0), [[0.0; 2], [40.0; 2], [80.0; 2]]);
    }

    #[test]
    fn offsets_wrap_both_ways() {
        let shifted = [[0.0, 20.0], [40.0, 70.0], [90.0, 100.0]];
        for offset in [10.0, 60.0, -40.0, -540.0] {
            assert_eq!(on_line(&[30.0, 20.0], offset), shifted, "{offset}");
        }
        let in_gap = [[10.0, 40.0], [60.0, 90.0]];
        assert_eq!(on_line(&[30.0, 20.0], -10.0), in_gap);
        // The period of an odd list is twice its sum.
        assert_eq!(on_line(&[20.0], 20.0), [[20.0, 40.0], [60.0, 80.0]]);
        assert_eq!(on_line(&[20.0], -20.0), on_line(&[20.0], 20.0));
        assert_eq!(on_line(&[30.0, 20.0], 1e-30), on_line(&[30.0, 20.0], 0.0));
        for offset in [f32::NAN, f32::INFINITY] {
            assert_eq!(on_line(&[30.0, 20.0], offset).len(), 2);
        }
    }

    #[test]
    fn invalid_patterns_are_solid() {
        for dash_array in [
            &[][..],
            &[0.0],
            &[0.0, 0.0],
            &[5.0, -5.0],
            &[-1.0, 20.0],
            &[f32::NAN, 1.0],
            &[5.0, f32::INFINITY],
            // Without gaps.
            &[5.0, 0.0],
            // Far too many.
            &[1e-6, 1e-6],
            &[f32::MIN_POSITIVE; 2],
            // Longer than the line.
            &[500.0, 10.0],
        ] {
            assert_eq!(on_line(dash_array, 0.0), [[0.0, 100.0]], "{dash_array:?}");
        }
        let dot = PathBuilder::new().move_to(v(1.0, 1.0)).close().build();
        assert_eq!(dashes(&dot, &dashed(&[5.0, 5.0], 0.0)).len(), 1);
    }

    #[test]
    fn closed_contours_keep_the_dash_across_their_start() {
        let square = PathData::rounded_rect(100.0, 100.0, [0.0; 4]);
        let parts = dashes(&square, &dashed(&[60.0, 40.0], 30.0));
        assert_eq!(parts.len(), 4);
        for dash in &parts {
            // Each goes around one corner.
            assert_eq!((dash.curves.len(), dash.closed), (2, false));
        }
        let first = &parts[0];
        assert_eq!(first.start, v(0.0, 30.0));
        assert_eq!(first.curves[1].p2, v(30.0, 0.0));

        // Corners right between two dashes belong to neither.
        let parts = dashes(&square, &dashed(&[100.0, 100.0], 0.0));
        let counts: Vec<usize> = parts.iter().map(|dash| dash.curves.len()).collect();
        assert_eq!(counts, [1, 1]);
        assert!(dashes(&square, &dashed(&[500.0, 1.0], 0.0))[0].closed);
    }

    #[test]
    fn dashes_have_even_lengths_on_curves() {
        let path = PathBuilder::new()
            .move_to(v(0.0, 0.0))
            .cubic_to(v(90.0, 60.0), v(-30.0, 60.0), v(60.0, 0.0))
            .quad_to(v(80.0, 2.0), v(60.0, 50.0))
            .build();
        let parts = dashes(&path, &dashed(&[7.0, 3.0], 0.0));
        assert!(parts.len() > 10);
        for dash in &parts[..parts.len() - 1] {
            let length: f64 = dash.curves.iter().map(|curve| curve.length()).sum();
            assert!((length - 7.0).abs() < 1e-3, "{length}");
            assert!(dash.curves.windows(2).all(|pair| pair[0].p2 == pair[1].p0));
        }
    }
}
