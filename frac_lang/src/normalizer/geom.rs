/// 2-D point as a plain array for arithmetic convenience.
pub type Point2 = [f64; 2];

const EPS: f64 = 1e-9;

// ── Basic geometry ────────────────────────────────────────────────────────────

pub fn add(a: Point2, b: Point2) -> Point2 { [a[0]+b[0], a[1]+b[1]] }
pub fn sub(a: Point2, b: Point2) -> Point2 { [a[0]-b[0], a[1]-b[1]] }
pub fn scale(a: Point2, t: f64) -> Point2  { [a[0]*t, a[1]*t] }
pub fn lerp(a: Point2, b: Point2, t: f64) -> Point2 { add(a, scale(sub(b, a), t)) }
pub fn dot(a: Point2, b: Point2) -> f64 { a[0]*b[0] + a[1]*b[1] }
pub fn cross(a: Point2, b: Point2) -> f64 { a[0]*b[1] - a[1]*b[0] }
pub fn dist(a: Point2, b: Point2) -> f64 { let d = sub(b, a); (d[0]*d[0]+d[1]*d[1]).sqrt() }
pub fn dist_sq(a: Point2, b: Point2) -> f64 { let d = sub(b, a); d[0]*d[0]+d[1]*d[1] }
pub fn angle(v: Point2) -> f64 { v[1].atan2(v[0]) }

/// Rotate a point by `theta` radians about the origin.
pub fn rotate(p: Point2, theta: f64) -> Point2 {
    let (c, s) = (theta.cos(), theta.sin());
    [c*p[0] - s*p[1], s*p[0] + c*p[1]]
}

/// Reflect a point about the line through the origin at angle `axis_angle`.
pub fn reflect(p: Point2, axis_angle: f64) -> Point2 {
    let (c, s) = ((2.0*axis_angle).cos(), (2.0*axis_angle).sin());
    [c*p[0] + s*p[1], s*p[0] - c*p[1]]
}

/// Centroid of a point set.
pub fn centroid(pts: &[Point2]) -> Point2 {
    let n = pts.len() as f64;
    let sx: f64 = pts.iter().map(|p| p[0]).sum();
    let sy: f64 = pts.iter().map(|p| p[1]).sum();
    [sx/n, sy/n]
}

/// Translate all points by -centroid(pts).
pub fn center_polygon(pts: &[Point2]) -> Vec<Point2> {
    let c = centroid(pts);
    pts.iter().map(|p| sub(*p, c)).collect()
}

// ── Polygon area / winding ────────────────────────────────────────────────────

/// Signed area (positive = CCW).
pub fn signed_area(poly: &[Point2]) -> f64 {
    let n = poly.len();
    let mut a = 0.0;
    for i in 0..n {
        a += cross(poly[i], poly[(i+1)%n]);
    }
    a * 0.5
}

pub fn area(poly: &[Point2]) -> f64 { signed_area(poly).abs() }
pub fn is_ccw(poly: &[Point2]) -> bool { signed_area(poly) > 0.0 }

/// Reverse vertex order to flip winding.
pub fn ensure_ccw(mut poly: Vec<Point2>) -> Vec<Point2> {
    if !is_ccw(&poly) { poly.reverse(); }
    poly
}

/// True if `poly` is a convex polygon (all non-colinear turns share the same sign).
pub fn is_convex(poly: &[Point2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return true;
    }
    let mut sign = 0.0_f64;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let c = poly[(i + 2) % n];
        let z = cross(sub(b, a), sub(c, b));
        if z.abs() > EPS {
            if sign == 0.0 {
                sign = z;
            } else if sign * z < 0.0 {
                return false;
            }
        }
    }
    true
}

/// Squared Euclidean distance from point `p` to closed segment `ab`.
#[inline]
pub fn point_to_segment_dist_sq(p: Point2, a: Point2, b: Point2) -> f64 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len_sq = abx * abx + aby * aby;
    if len_sq <= 1e-24 {
        let dx = p[0] - a[0];
        let dy = p[1] - a[1];
        return dx * dx + dy * dy;
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0);
    let dx = p[0] - (a[0] + t * abx);
    let dy = p[1] - (a[1] + t * aby);
    dx * dx + dy * dy
}

/// Even-odd ray-casting point-in-polygon test (handles convex and concave simple polygons).
/// Points on the boundary (within 1e-9) count as inside.
pub fn point_in_polygon(pt: Point2, poly: &[Point2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = poly[i];
        let b = poly[j];
        if point_to_segment_dist_sq(pt, a, b) <= 1e-18 {
            return true;
        }
        if ((a[1] > pt[1]) != (b[1] > pt[1]))
            && (pt[0] < a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Signed Euclidean distance from `pt` to the boundary of simple polygon `poly`:
/// positive when strictly inside, negative when outside, `0.0` on the boundary.
pub fn signed_distance_to_polygon(pt: Point2, poly: &[Point2]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return f64::NEG_INFINITY;
    }
    let mut min_dist_sq = f64::INFINITY;
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = poly[i];
        let b = poly[j];
        let d2 = point_to_segment_dist_sq(pt, a, b);
        if d2 < min_dist_sq {
            min_dist_sq = d2;
        }
        if ((a[1] > pt[1]) != (b[1] > pt[1]))
            && (pt[0] < a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
        {
            inside = !inside;
        }
        j = i;
    }
    let d = min_dist_sq.sqrt();
    if d <= 1e-12 {
        0.0
    } else if inside {
        d
    } else {
        -d
    }
}

/// Area-weighted centroid (center of mass) of a simple polygon.
/// Falls back to vertex-average `centroid` if the area is degenerate.
pub fn area_centroid(poly: &[Point2]) -> Point2 {
    let n = poly.len();
    if n < 3 {
        return centroid(poly);
    }
    let mut a2 = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for i in 0..n {
        let p0 = poly[i];
        let p1 = poly[(i + 1) % n];
        let c = cross(p0, p1);
        a2 += c;
        cx += (p0[0] + p1[0]) * c;
        cy += (p0[1] + p1[1]) * c;
    }
    if a2.abs() < 1e-15 {
        centroid(poly)
    } else {
        let denom = 3.0 * a2;
        [cx / denom, cy / denom]
    }
}

/// Ear-clipping triangulation of a simple (convex or concave) polygon.
/// Handles both CCW and CW winding. Returns triangle vertex index triples (`u32`).
pub fn triangulate_indices(poly: &[Point2]) -> Vec<u32> {
    let n = poly.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![0, 1, 2];
    }

    let mut ring: Vec<usize> = (0..n).collect();
    if signed_area(poly) < 0.0 {
        ring.reverse();
    }

    let mut indices = Vec::with_capacity((n - 2) * 3);
    let mut guard = n * n;

    while ring.len() > 3 && guard > 0 {
        guard -= 1;
        let m = ring.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = ring[(i + m - 1) % m];
            let curr = ring[i];
            let next = ring[(i + 1) % m];
            let a = poly[prev];
            let b = poly[curr];
            let c = poly[next];

            // Must be a strictly convex (CCW) ear corner.
            if cross2_pts(a, b, c) <= 1e-12 {
                continue;
            }
            // No other polygon vertex may lie inside or on triangle (a, b, c).
            let mut contains_other = false;
            for &vi in &ring {
                if vi == prev || vi == curr || vi == next { continue; }
                if point_in_tri(poly[vi], a, b, c) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                indices.push(prev as u32);
                indices.push(curr as u32);
                indices.push(next as u32);
                ring.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate fallback: fan from ring[0].
            for i in 1..(ring.len() - 1) {
                indices.push(ring[0] as u32);
                indices.push(ring[i] as u32);
                indices.push(ring[i + 1] as u32);
            }
            return indices;
        }
    }

    if ring.len() == 3 {
        indices.push(ring[0] as u32);
        indices.push(ring[1] as u32);
        indices.push(ring[2] as u32);
    }

    indices
}

#[inline]
fn cross2_pts(a: Point2, b: Point2, c: Point2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn point_in_tri(p: Point2, a: Point2, b: Point2, c: Point2) -> bool {
    let c1 = cross2_pts(a, b, p);
    let c2 = cross2_pts(b, c, p);
    let c3 = cross2_pts(c, a, p);
    c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12
}

/// Pole of inaccessibility (visual center) of a simple polygon:
/// returns `(center, radius)` of the largest inscribed circle inside `poly`.
///
/// Seeds candidates from the area centroid and ear-triangle incenters/centroids,
/// then refines via quadtree branch-and-bound (Mapbox `polylabel` algorithm) so
/// it reliably finds a strictly interior point even for thin concave slivers.
pub fn pole_of_inaccessibility(poly: &[Point2]) -> (Point2, f64) {
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    let n = poly.len();
    if n < 3 {
        return (if n == 0 { [0.0, 0.0] } else { centroid(poly) }, 0.0);
    }

    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in poly {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let width = max_x - min_x;
    let height = max_y - min_y;
    let max_dim = width.max(height);
    if max_dim < 1e-12 {
        return (poly[0], 0.0);
    }
    let precision = (max_dim * 1e-4).max(1e-9);

    let mut best_pt = area_centroid(poly);
    let mut best_d = signed_distance_to_polygon(best_pt, poly);

    let mut consider = |p: Point2| {
        let d = signed_distance_to_polygon(p, poly);
        if d > best_d {
            best_pt = p;
            best_d = d;
        }
    };

    // Bounding-box center
    consider([(min_x + max_x) * 0.5, (min_y + max_y) * 0.5]);

    // Ear-triangle centroids & incenters guarantee an interior seed even for very thin arms.
    let tris = triangulate_indices(poly);
    for tri in tris.chunks_exact(3) {
        let a = poly[tri[0] as usize];
        let b = poly[tri[1] as usize];
        let c = poly[tri[2] as usize];
        consider([(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0]);
        let la = dist(b, c);
        let lb = dist(c, a);
        let lc = dist(a, b);
        let perim = la + lb + lc;
        if perim > 1e-12 {
            consider([
                (la * a[0] + lb * b[0] + lc * c[0]) / perim,
                (la * a[1] + lb * b[1] + lc * c[1]) / perim,
            ]);
        }
    }

    #[derive(Clone, Copy)]
    struct Cell {
        x: f64,
        y: f64,
        h: f64,
        max_d: f64,
    }
    impl PartialEq for Cell {
        fn eq(&self, other: &Self) -> bool {
            self.max_d.to_bits() == other.max_d.to_bits()
                && self.x.to_bits() == other.x.to_bits()
                && self.y.to_bits() == other.y.to_bits()
                && self.h.to_bits() == other.h.to_bits()
        }
    }
    impl Eq for Cell {}
    impl PartialOrd for Cell {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Cell {
        fn cmp(&self, other: &Self) -> Ordering {
            self.max_d
                .total_cmp(&other.max_d)
                .then_with(|| self.x.total_cmp(&other.x))
                .then_with(|| self.y.total_cmp(&other.y))
                .then_with(|| self.h.total_cmp(&other.h))
        }
    }

    let make_cell = |x: f64, y: f64, h: f64, best_pt: &mut Point2, best_d: &mut f64| -> Cell {
        let d = signed_distance_to_polygon([x, y], poly);
        if d > *best_d {
            *best_pt = [x, y];
            *best_d = d;
        }
        Cell { x, y, h, max_d: d + h * std::f64::consts::SQRT_2 }
    };

    let cell_size = width.min(height).max(max_dim / 32.0);
    let h0 = cell_size * 0.5;
    let mut heap = BinaryHeap::new();

    let mut x = min_x;
    while x < max_x {
        let mut y = min_y;
        while y < max_y {
            let cell = make_cell(x + h0, y + h0, h0, &mut best_pt, &mut best_d);
            heap.push(cell);
            y += cell_size;
        }
        x += cell_size;
    }

    let mut iters = 0usize;
    while let Some(cell) = heap.pop() {
        if cell.max_d - best_d <= precision || iters >= 4096 {
            break;
        }
        iters += 1;
        let h = cell.h * 0.5;
        if h <= 1e-12 {
            continue;
        }
        for &(dx, dy) in &[(-h, -h), (h, -h), (-h, h), (h, h)] {
            let child = make_cell(cell.x + dx, cell.y + dy, h, &mut best_pt, &mut best_d);
            if child.max_d > best_d + precision {
                heap.push(child);
            }
        }
    }

    (best_pt, best_d.max(0.0))
}

/// Return a representative interior point of `poly`.
///
/// For convex polygons this returns the vertex-average `centroid` (preserving
/// exact backwards-compatibility with existing patterns). For concave polygons
/// this returns the pole of inaccessibility (largest inscribed circle center),
/// guaranteeing the point lies strictly inside the polygon.
pub fn interior_point(poly: &[Point2]) -> Point2 {
    if poly.len() < 3 || is_convex(poly) {
        centroid(poly)
    } else {
        pole_of_inaccessibility(poly).0
    }
}

// ── Segment intersection ──────────────────────────────────────────────────────

/// Parametric intersection of open segments AB and CD.
/// Returns (t, u) ∈ (0,1)² for a proper (interior) crossing, else None.
pub fn segment_intersection(a: Point2, b: Point2, c: Point2, d: Point2) -> Option<(f64, f64)> {
    let ab = sub(b, a);
    let cd = sub(d, c);
    let denom = cross(ab, cd);
    if denom.abs() < EPS { return None; }
    let ac = sub(c, a);
    let t = cross(ac, cd) / denom;
    let u = cross(ac, ab) / denom;
    if t > EPS && t < 1.0-EPS && u > EPS && u < 1.0-EPS {
        Some((t, u))
    } else {
        None
    }
}

/// True if point P lies on segment AB (within EPS).
pub fn point_on_segment(p: Point2, a: Point2, b: Point2) -> bool {
    let ab = sub(b, a);
    let ap = sub(p, a);
    let cross_val = cross(ab, ap);
    if cross_val.abs() > EPS * (dist_sq(a, b).sqrt() + 1.0) { return false; }
    let t = if ab[0].abs() > ab[1].abs() { ap[0] / ab[0] } else { ap[1] / ab[1] };
    t >= -EPS && t <= 1.0+EPS
}

// ── Similarity transform fitting ──────────────────────────────────────────────

/// Apply affine transform [a,b,c,d,e,f] to a point:
///   x' = a*x + b*y + c
///   y' = d*x + e*y + f
pub fn apply_transform(t: &[f64; 6], p: Point2) -> Point2 {
    [t[0]*p[0] + t[1]*p[1] + t[2],
     t[3]*p[0] + t[4]*p[1] + t[5]]
}

/// Shear of an affine transform: the cosine of the angle between the two
/// linear-part column vectors. Zero means orthogonal columns (pure
/// rotation+scale, no shear); magnitude approaches 1 as the basis collapses.
/// Sign indicates direction of skew.
pub fn shear_of(t: &[f64; 6]) -> f64 {
    let col0_len_sq = t[0]*t[0] + t[3]*t[3];
    let col1_len_sq = t[1]*t[1] + t[4]*t[4];
    let denom = (col0_len_sq * col1_len_sq).sqrt();
    if denom < 1e-15 { 0.0 } else { (t[0]*t[1] + t[3]*t[4]) / denom }
}

/// Compose two affine transforms: apply `inner` then `outer`.
pub fn compose_transforms(outer: &[f64; 6], inner: &[f64; 6]) -> [f64; 6] {
    [
        outer[0]*inner[0] + outer[1]*inner[3],
        outer[0]*inner[1] + outer[1]*inner[4],
        outer[0]*inner[2] + outer[1]*inner[5] + outer[2],
        outer[3]*inner[0] + outer[4]*inner[3],
        outer[3]*inner[1] + outer[4]*inner[4],
        outer[3]*inner[2] + outer[4]*inner[5] + outer[5],
    ]
}

pub const IDENTITY_TRANSFORM: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// Fit an affine transform mapping `src[0..3]` exactly to `dst[0..3]`.
/// Returns None if the source triangle is degenerate.
pub fn fit_affine_3(src: [Point2; 3], dst: [Point2; 3]) -> Option<[f64; 6]> {
    // Solve 2 independent 3×3 systems (one for x', one for y'):
    //   [sx0 sy0 1] [a b c]^T = dx0, etc.
    let m = [
        [src[0][0], src[0][1], 1.0],
        [src[1][0], src[1][1], 1.0],
        [src[2][0], src[2][1], 1.0],
    ];
    let det = m[0][0]*(m[1][1]*m[2][2] - m[1][2]*m[2][1])
            - m[0][1]*(m[1][0]*m[2][2] - m[1][2]*m[2][0])
            + m[0][2]*(m[1][0]*m[2][1] - m[1][1]*m[2][0]);
    if det.abs() < EPS { return None; }
    let inv = 1.0 / det;

    let solve = |rhs: [f64; 3]| -> [f64; 3] {
        let r0 = rhs[0]; let r1 = rhs[1]; let r2 = rhs[2];
        let c0 = inv * (r0*(m[1][1]*m[2][2]-m[1][2]*m[2][1])
                      - m[0][1]*(r1*m[2][2]-m[1][2]*r2)
                      + m[0][2]*(r1*m[2][1]-m[1][1]*r2));
        let c1 = inv * (m[0][0]*(r1*m[2][2]-m[1][2]*r2)
                      - r0*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
                      + m[0][2]*(m[1][0]*r2-r1*m[2][0]));
        let c2 = inv * (m[0][0]*(m[1][1]*r2-r1*m[2][1])
                      - m[0][1]*(m[1][0]*r2-r1*m[2][0])
                      + r0*(m[1][0]*m[2][1]-m[1][1]*m[2][0]));
        [c0, c1, c2]
    };

    let [a, b, c] = solve([dst[0][0], dst[1][0], dst[2][0]]);
    let [d, e, f] = solve([dst[0][1], dst[1][1], dst[2][1]]);
    Some([a, b, c, d, e, f])
}

/// Fit the least-squares 2D affine transform mapping `src[i] -> dst[i]` across all
/// `n >= 3` vertex pairs (identical to `fit_affine_3` when `n == 3`, and avoids
/// 3-point noise amplification when `n >= 4`).
pub fn fit_affine_lsq(src: &[Point2], dst: &[Point2]) -> Option<[f64; 6]> {
    let n = src.len();
    if n < 3 || dst.len() != n {
        return None;
    }
    if n == 3 {
        return fit_affine_3([src[0], src[1], src[2]], [dst[0], dst[1], dst[2]]);
    }
    // Normal equations: M * [a, b, c]^T = rx, M * [d, e, f]^T = ry
    let mut m = [[0.0f64; 3]; 3];
    let mut rx = [0.0f64; 3];
    let mut ry = [0.0f64; 3];
    for i in 0..n {
        let v = [src[i][0], src[i][1], 1.0];
        for r in 0..3 {
            rx[r] += v[r] * dst[i][0];
            ry[r] += v[r] * dst[i][1];
            for c in 0..3 {
                m[r][c] += v[r] * v[c];
            }
        }
    }
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if det.abs() < EPS {
        return None;
    }
    let inv = 1.0 / det;
    let solve = |rhs: [f64; 3]| -> [f64; 3] {
        let r0 = rhs[0];
        let r1 = rhs[1];
        let r2 = rhs[2];
        let c0 = inv
            * (r0 * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (r1 * m[2][2] - m[1][2] * r2)
                + m[0][2] * (r1 * m[2][1] - m[1][1] * r2));
        let c1 = inv
            * (m[0][0] * (r1 * m[2][2] - m[1][2] * r2)
                - r0 * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * r2 - r1 * m[2][0]));
        let c2 = inv
            * (m[0][0] * (m[1][1] * r2 - r1 * m[2][1])
                - m[0][1] * (m[1][0] * r2 - r1 * m[2][0])
                + r0 * (m[1][0] * m[2][1] - m[1][1] * m[2][0]));
        [c0, c1, c2]
    };
    let [a, b, c] = solve(rx);
    let [d, e, f] = solve(ry);
    Some([a, b, c, d, e, f])
}

/// Find an affine transform that maps `canonical` polygon (by some cyclic rotation
/// and optional reflection) to `actual` polygon.  Both must have the same number of
/// vertices.  Returns the transform and the rotation offset (which canonical vertex
/// maps to `actual[0]`).
///
/// Among all valid alignments, selects the **canonical orientation** per
/// spec §8.6: lexicographic minimum of (|shear|, |log stretch|, |rotation|),
/// with a final tiebreak preferring non-reflected over reflected.
pub fn fit_affine_to_polygon(
    canonical: &[Point2],
    actual: &[Point2],
) -> Option<([f64; 6], usize)> {
    let n = canonical.len();
    if n != actual.len() || n < 3 { return None; }

    // (transform, offset, reflected, |shear|, |log stretch|, |angle|)
    let mut best: Option<([f64; 6], usize, bool, f64, f64, f64)> = None;

    let mut try_candidate = |t: [f64; 6], offset: usize, reflected: bool| {
        let shear = shear_of(&t).abs();
        let col0_len = (t[0]*t[0] + t[3]*t[3]).sqrt();
        let col1_len = (t[1]*t[1] + t[4]*t[4]).sqrt();
        let stretch = if col0_len > 1e-15 && col1_len > 1e-15 {
            (col1_len / col0_len).ln().abs()
        } else { f64::INFINITY };
        let angle = t[3].atan2(t[0]).abs();
        let tol = 1e-9;
        let is_better = match best {
            None => true,
            Some((_, _, prev_refl, prev_shear, prev_stretch, prev_angle)) => {
                if shear < prev_shear - tol { true }
                else if shear > prev_shear + tol { false }
                else if stretch < prev_stretch - tol { true }
                else if stretch > prev_stretch + tol { false }
                else if angle < prev_angle - tol { true }
                else if angle > prev_angle + tol { false }
                else { !reflected && prev_refl }
            }
        };
        if is_better {
            best = Some((t, offset, reflected, shear, stretch, angle));
        }
    };

    // Scale-relative vertex tolerance (0.1% of polygon diameter, floor 1e-6) combined
    // with all-vertex least-squares fitting so polygons with small decimal rounding
    // across multi-step stamps still match accurately while distinct shapes fail cleanly.
    let actual_scale = {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &[x, y] in actual {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        (max_x - min_x).max(max_y - min_y).max(1e-9)
    };
    let match_tol = (actual_scale * 1e-3).max(1e-6);

    let can_rev: Vec<Point2> = canonical.iter().copied().rev().collect();
    let mut src_buf: Vec<Point2> = Vec::with_capacity(n);

    for offset in 0..n {
        // Direct orientation: src_buf[k] = canonical[(offset + k) % n] maps to actual[k]
        src_buf.clear();
        for k in 0..n {
            src_buf.push(canonical[(offset + k) % n]);
        }
        if let Some(t) = fit_affine_lsq(&src_buf, actual) {
            if src_buf.iter().enumerate().all(|(k, &p)| {
                dist(apply_transform(&t, p), actual[k]) < match_tol
            }) {
                try_candidate(t, offset, false);
            }
        }

        // Reflected orientation: can_rev[(offset + k) % n] maps to actual[k]
        src_buf.clear();
        for k in 0..n {
            src_buf.push(can_rev[(offset + k) % n]);
        }
        if let Some(t) = fit_affine_lsq(&src_buf, actual) {
            if src_buf.iter().enumerate().all(|(k, &p)| {
                dist(apply_transform(&t, p), actual[k]) < match_tol
            }) {
                let orig_offset = (n - offset) % n;
                try_candidate(t, orig_offset, true);
            }
        }
    }

    best.map(|(t, offset, _, _, _, _)| (t, offset))
}

// ── Affine invariants (§3.3) ──────────────────────────────────────────────────

/// Compute the canonical affine-invariant tuple for a polygon.
///
/// The result is a `(2n − 6)`-tuple (empty for n ≤ 3).  Two polygons belong
/// to the same affine equivalence class iff their invariant tuples are equal
/// (within floating-point tolerance).
///
/// Construction: enumerate all 2n labellings (n cyclic rotations × 2
/// orientations), compute affine coordinates of remaining vertices in the
/// basis formed by the first three, and return the lex-min tuple.
pub fn compute_affine_invariants(poly: &[Point2]) -> Vec<f64> {
    let n = poly.len();
    if n < 3 { return vec![]; }
    // 2n - 6 coordinates; for n == 3 that's 0.
    let coord_count = 2 * n - 6;
    if coord_count == 0 { return vec![]; }

    let mut min_tuple: Option<Vec<f64>> = None;

    for start in 0..n {
        for &reversed in &[false, true] {
            let labelling: Vec<Point2> = (0..n)
                .map(|i| if reversed {
                    poly[(start + n - i) % n]
                } else {
                    poly[(start + i) % n]
                })
                .collect();

            // Affine map sending labelling[0]→(0,0), labelling[1]→(1,0), labelling[2]→(0,1).
            let src = [labelling[0], labelling[1], labelling[2]];
            let dst = [[0.0_f64, 0.0], [1.0, 0.0], [0.0, 1.0]];
            let Some(t) = fit_affine_3(src, dst) else { continue };

            let mut coords: Vec<f64> = Vec::with_capacity(coord_count);
            for i in 3..n {
                let p = apply_transform(&t, labelling[i]);
                coords.push(p[0]);
                coords.push(p[1]);
            }

            if min_tuple.is_none() || coords < *min_tuple.as_ref().unwrap() {
                min_tuple = Some(coords);
            }
        }
    }

    min_tuple.unwrap_or_default()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_signed_area_square() {
        let sq = [[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        assert!((signed_area(&sq) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_signed_area_cw_is_negative() {
        let sq = [[0.0,0.0],[0.0,1.0],[1.0,1.0],[1.0,0.0]];
        assert!(signed_area(&sq) < 0.0);
    }

    #[test]
    fn test_segment_intersection() {
        let a=[0.0,0.0]; let b=[1.0,1.0];
        let c=[0.0,1.0]; let d=[1.0,0.0];
        let r = segment_intersection(a,b,c,d);
        assert!(r.is_some());
        let (t, u) = r.unwrap();
        assert!((t-0.5).abs() < 1e-9);
        assert!((u-0.5).abs() < 1e-9);
    }

    #[test]
    fn test_no_intersection_parallel() {
        let a=[0.0,0.0]; let b=[1.0,0.0];
        let c=[0.0,1.0]; let d=[1.0,1.0];
        assert!(segment_intersection(a,b,c,d).is_none());
    }

    #[test]
    fn test_fit_affine_identity() {
        let sq: Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        let (t, offset) = fit_affine_to_polygon(&sq, &sq).unwrap();
        assert_eq!(offset, 0);
        for p in &sq {
            let tp = apply_transform(&t, *p);
            assert!(dist(tp, *p) < 1e-9);
        }
    }

    #[test]
    fn test_fit_affine_scaled() {
        let can: Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        let actual: Vec<Point2> = vec![[1.0,2.0],[1.5,2.0],[1.5,2.5],[1.0,2.5]];
        let (t, _) = fit_affine_to_polygon(&can, &actual).unwrap();
        for (i, p) in can.iter().enumerate() {
            assert!(dist(apply_transform(&t, *p), actual[i]) < 1e-6);
        }
    }

    #[test]
    fn test_fit_affine_matches_sheared_quad() {
        // Affine matching: a unit square should map to an arbitrary
        // parallelogram (they are affine-equivalent).
        let can: Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        let actual: Vec<Point2> = vec![[0.0,0.0],[2.0,0.0],[3.0,1.0],[1.0,1.0]];
        let fit = fit_affine_to_polygon(&can, &actual);
        assert!(fit.is_some(), "parallelogram should affine-match square");
    }

    #[test]
    fn test_affine_invariants_triangle() {
        // Any non-degenerate triangle → empty tuple
        let tri = [[0.0,0.0],[1.0,0.0],[0.5,1.0]];
        assert!(compute_affine_invariants(&tri).is_empty());
    }

    #[test]
    fn test_affine_invariants_unit_square() {
        // Unit square → (-1, 1) per spec §3.3 examples
        let sq: Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        let inv = compute_affine_invariants(&sq);
        assert_eq!(inv.len(), 2);
        assert!((inv[0] - (-1.0)).abs() < 1e-9, "inv[0] = {}", inv[0]);
        assert!((inv[1] - 1.0).abs() < 1e-9,    "inv[1] = {}", inv[1]);
    }

    #[test]
    fn test_affine_invariants_sheared_parallelogram_matches_square() {
        // Any parallelogram is affinely equivalent to the unit square.
        let sq:   Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        let para: Vec<Point2> = vec![[0.0,0.0],[2.0,0.0],[3.0,1.0],[1.0,1.0]];
        let inv_sq   = compute_affine_invariants(&sq);
        let inv_para = compute_affine_invariants(&para);
        assert_eq!(inv_sq.len(), inv_para.len());
        for (a, b) in inv_sq.iter().zip(inv_para.iter()) {
            assert!((a - b).abs() < 1e-9, "invariants differ: {:?} vs {:?}", inv_sq, inv_para);
        }
    }

    #[test]
    fn test_affine_invariants_non_parallelogram_quad() {
        // (0,0)(1,0)(1,1)(0,2) → (-2, 1) per spec §3.3 examples
        let quad: Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,2.0]];
        let inv = compute_affine_invariants(&quad);
        assert_eq!(inv.len(), 2);
        assert!((inv[0] - (-2.0)).abs() < 1e-9, "inv[0] = {}", inv[0]);
        assert!((inv[1] - 1.0).abs() < 1e-9,    "inv[1] = {}", inv[1]);
    }

    #[test]
    fn test_affine_invariants_distinguishes_non_equivalent_quads() {
        let sq:   Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        let quad: Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,2.0]];
        let inv_sq   = compute_affine_invariants(&sq);
        let inv_quad = compute_affine_invariants(&quad);
        assert_ne!(inv_sq, inv_quad);
    }

    #[test]
    fn test_fit_affine_rejects_non_affine_equivalent() {
        // A regular pentagon cannot affine-match a square (different vertex count).
        let can: Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        let actual: Vec<Point2> = vec![[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.5,1.5],[0.0,1.0]];
        assert!(fit_affine_to_polygon(&can, &actual).is_none());
    }

    #[test]
    fn test_is_convex_convex_and_concave() {
        let sq = [[0.0,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        let sq_cw = [[0.0,0.0],[0.0,1.0],[1.0,1.0],[1.0,0.0]];
        let l_shape = [[0.0,0.0],[2.0,0.0],[2.0,1.0],[1.0,1.0],[1.0,2.0],[0.0,2.0]];
        let dart = [[0.0,0.0],[1.0,0.4],[0.35,0.0],[1.0,-0.4]];
        assert!(is_convex(&sq));
        assert!(is_convex(&sq_cw));
        assert!(!is_convex(&l_shape));
        assert!(!is_convex(&dart));
    }

    #[test]
    fn test_pole_of_inaccessibility_l_tromino() {
        // Classic L-tromino: vertex centroid (1,1) sits directly on the reflex corner!
        let l_shape = [[0.0,0.0],[2.0,0.0],[2.0,1.0],[1.0,1.0],[1.0,2.0],[0.0,2.0]];
        assert!((signed_distance_to_polygon(centroid(&l_shape), &l_shape)).abs() < 1e-9);

        let (pt, r) = pole_of_inaccessibility(&l_shape);
        let expected_r = 2.0 - std::f64::consts::SQRT_2; // ≈ 0.585786
        assert!((r - expected_r).abs() < 1e-3, "r = {r}, expected {expected_r}");
        assert!((pt[0] - expected_r).abs() < 2e-3, "pt = {pt:?}");
        assert!((pt[1] - expected_r).abs() < 2e-3, "pt = {pt:?}");
        assert!(signed_distance_to_polygon(pt, &l_shape) > 0.5);
    }

    #[test]
    fn test_interior_point_thin_c_shape() {
        // Thin C-shape where BOTH vertex centroid and area centroid lie OUTSIDE the polygon.
        let c_shape = [
            [0.0, 0.0], [2.0, 0.0], [2.0, 0.1], [0.1, 0.1],
            [0.1, 1.9], [2.0, 1.9], [2.0, 2.0], [0.0, 2.0],
        ];
        assert!(signed_distance_to_polygon(centroid(&c_shape), &c_shape) < 0.0);
        assert!(signed_distance_to_polygon(area_centroid(&c_shape), &c_shape) < 0.0);

        let ip = interior_point(&c_shape);
        let d = signed_distance_to_polygon(ip, &c_shape);
        assert!(d > 0.045, "interior_point {ip:?} should lie strictly inside C-shape (d={d})");
    }

    #[test]
    fn test_interior_point_convex_preserves_centroid() {
        let trap = [[0.0,0.0],[2.0,0.0],[1.5,1.0],[0.5,1.0]];
        let ip = interior_point(&trap);
        let c = centroid(&trap);
        assert!(dist(ip, c) < 1e-12);
    }
}
