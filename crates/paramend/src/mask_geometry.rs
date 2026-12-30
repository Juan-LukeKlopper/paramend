//! Lossless boundary tracing on a bounded binary mask grid.
//!
//! Rings follow cell edges, not interpolated probability contours. Exterior and
//! hole rings have opposite winding. Diagonal contacts remain separate components.
use anyhow::{Result, ensure};
use std::collections::BTreeSet;
type Edge = (usize, usize, usize, usize);
fn direction(e: Edge) -> usize {
    if e.2 > e.0 {
        0
    } else if e.3 > e.1 {
        1
    } else if e.2 < e.0 {
        2
    } else {
        3
    }
}
/// Trace all rings of a row-major binary raster. Coordinates are grid corners.
/// The first corner is repeated at the end of each ring. Maximum grid is 128².
/// This is not a marching-squares contour of the underlying probability field.
pub fn trace(bitmap: &[bool], size: [usize; 2]) -> Result<Vec<Vec<[usize; 2]>>> {
    let [h, w] = size;
    ensure!(
        h > 0 && w > 0 && h <= 128 && w <= 128 && bitmap.len() == h * w,
        "invalid mask trace dimensions"
    );
    let mut edges = BTreeSet::new();
    for y in 0..h {
        for x in 0..w {
            if !bitmap[y * w + x] {
                continue;
            }
            if y == 0 || !bitmap[(y - 1) * w + x] {
                edges.insert((x, y, x + 1, y));
            }
            if x + 1 == w || !bitmap[y * w + x + 1] {
                edges.insert((x + 1, y, x + 1, y + 1));
            }
            if y + 1 == h || !bitmap[(y + 1) * w + x] {
                edges.insert((x + 1, y + 1, x, y + 1));
            }
            if x == 0 || !bitmap[y * w + x - 1] {
                edges.insert((x, y + 1, x, y));
            }
        }
    }
    let mut rings = Vec::new();
    while let Some(first) = edges.pop_first() {
        let mut ring = vec![[first.0, first.1], [first.2, first.3]];
        let mut edge = first;
        while (edge.2, edge.3) != (first.0, first.1) {
            let dir = direction(edge);
            let (x, y) = (edge.2, edge.3);
            let next = edges
                .range((x, y, 0, 0)..=(x, y, usize::MAX, usize::MAX))
                .min_by_key(|e| match (direction(**e) + 4 - dir) % 4 {
                    1 => 0,
                    0 => 1,
                    3 => 2,
                    _ => 3,
                })
                .copied()
                .ok_or_else(|| anyhow::anyhow!("open mask boundary"))?;
            edges.remove(&next);
            ring.push([next.2, next.3]);
            edge = next;
        }
        // Remove collinear interior points. The closed raster boundary is unchanged.
        let mut simple = Vec::new();
        let n = ring.len() - 1;
        for i in 0..n {
            let a = ring[(i + n - 1) % n];
            let b = ring[i];
            let c = ring[(i + 1) % n];
            if (a[0] == b[0] && b[0] == c[0]) || (a[1] == b[1] && b[1] == c[1]) {
                continue;
            }
            simple.push(b);
        }
        if let Some(first) = simple.first().copied() {
            simple.push(first);
            rings.push(simple);
        }
    }
    Ok(rings)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn holes_and_diagonal_components_remain_distinct() -> Result<()> {
        let mut hole = vec![true; 9];
        hole[4] = false;
        let rings = trace(&hole, [3, 3])?;
        assert_eq!(rings.len(), 2);
        let area = |r: &Vec<[usize; 2]>| {
            r.windows(2)
                .map(|p| (p[0][0] * p[1][1]) as i32 - (p[1][0] * p[0][1]) as i32)
                .sum::<i32>()
        };
        assert!(area(&rings[0]) * area(&rings[1]) < 0);
        assert_eq!(trace(&[true, false, false, true], [2, 2])?.len(), 2);
        assert!(trace(&[false; 6], [2, 3])?.is_empty());
        Ok(())
    }
}
