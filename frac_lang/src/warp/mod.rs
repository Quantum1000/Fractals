//! Composable 2D smooth & conformal warps, curved edges (`Arc` / `Bezier`),
//! transfinite Coons/Gregory curvilinear patches, Jacobian differential metrics,
//! and adaptive screen-space curved-mesh tessellation.
//!
//! Pure-affine fractals stay on the zero-allocation `WarpChain::Affine([f64; 6])`
//! fast path. Any pattern, tile, or child rule that attaches a non-affine warp
//! (or curved boundary edges) seamlessly composes into a `WarpChain::Chain`
//! with exact conformal/smooth composition and adaptive GPU triangulation.

use crate::normalizer::geom;

/// A single 2D boundary curve segment between `a` and `b`.
#[derive(Clone, Debug, PartialEq)]
pub enum CurveEdge {
    /// Straight line segment `a -> b`.
    Line { a: [f64; 2], b: [f64; 2] },
    /// Circular arc `a -> b` defined by DXF-style `bulge = tan(sweep_angle / 4)`.
    ///
    /// - `bulge == 0`: straight line.
    /// - `bulge > 0`: curves to the right of `a -> b` (outward on a CCW polygon).
    /// - `bulge < 0`: curves to the left of `a -> b` (inward on a CCW polygon).
    /// - `bulge = sqrt(2) - 1 ≈ 0.41421356`: exact 90° quarter-circle arc.
    /// - `bulge = 1.0`: exact 180° semicircle.
    Arc { a: [f64; 2], b: [f64; 2], bulge: f64 },
    /// Cubic Bézier curve `a -> b` with control points `c1, c2`.
    Bezier { a: [f64; 2], c1: [f64; 2], c2: [f64; 2], b: [f64; 2] },
}

impl CurveEdge {
    pub fn start(&self) -> [f64; 2] {
        match *self {
            CurveEdge::Line { a, .. }
            | CurveEdge::Arc { a, .. }
            | CurveEdge::Bezier { a, .. } => a,
        }
    }

    pub fn end(&self) -> [f64; 2] {
        match *self {
            CurveEdge::Line { b, .. }
            | CurveEdge::Arc { b, .. }
            | CurveEdge::Bezier { b, .. } => b,
        }
    }

    pub fn is_straight(&self) -> bool {
        match *self {
            CurveEdge::Line { .. } => true,
            CurveEdge::Arc { bulge, .. } => bulge.abs() < 1e-9,
            CurveEdge::Bezier { a, c1, c2, b } => {
                let ab = geom::sub(b, a);
                let l = geom::dist(a, b).max(1e-12);
                let d1 = geom::cross(ab, geom::sub(c1, a)).abs() / l;
                let d2 = geom::cross(ab, geom::sub(c2, a)).abs() / l;
                d1 < 1e-8 && d2 < 1e-8
            }
        }
    }

    /// Return the exact same geometric curve traversed from `b` back to `a`.
    pub fn reversed(&self) -> Self {
        match *self {
            CurveEdge::Line { a, b } => CurveEdge::Line { a: b, b: a },
            CurveEdge::Arc { a, b, bulge } => CurveEdge::Arc { a: b, b: a, bulge: -bulge },
            CurveEdge::Bezier { a, c1, c2, b } => CurveEdge::Bezier { a: b, c1: c2, c2: c1, b: a },
        }
    }

    /// Apply a 2D affine transform to this curve (exact for `Line` and `Bezier`,
    /// similarity-preserving for `Arc` with bulge sign flipping under reflections).
    pub fn transform_affine(&self, xf: &[f64; 6]) -> Self {
        match *self {
            CurveEdge::Line { a, b } => CurveEdge::Line {
                a: geom::apply_transform(xf, a),
                b: geom::apply_transform(xf, b),
            },
            CurveEdge::Arc { a, b, bulge } => {
                let det = xf[0] * xf[4] - xf[1] * xf[3];
                CurveEdge::Arc {
                    a: geom::apply_transform(xf, a),
                    b: geom::apply_transform(xf, b),
                    bulge: if det < 0.0 { -bulge } else { bulge },
                }
            }
            CurveEdge::Bezier { a, c1, c2, b } => CurveEdge::Bezier {
                a: geom::apply_transform(xf, a),
                c1: geom::apply_transform(xf, c1),
                c2: geom::apply_transform(xf, c2),
                b: geom::apply_transform(xf, b),
            },
        }
    }

    /// Evaluate the curve at parameter `t in [0, 1]`.
    pub fn eval(&self, t: f64) -> [f64; 2] {
        let t = t.clamp(0.0, 1.0);
        match *self {
            CurveEdge::Line { a, b } => geom::lerp(a, b, t),
            CurveEdge::Arc { a, b, bulge } => {
                if bulge.abs() < 1e-9 {
                    return geom::lerp(a, b, t);
                }
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let chord = (dx * dx + dy * dy).sqrt();
                if chord < 1e-12 {
                    return a;
                }
                // Sweep angle theta = 4 * atan(bulge).
                // For bulge > 0, the arc bows to the RIGHT of a -> b, so the circle
                // center sits to the LEFT of a -> b (for |theta| < pi), and sweeping
                // from `a` to `b` goes CCW (+theta).
                let theta = 4.0 * bulge.atan();
                let half_theta = 0.5 * theta;
                let sin_half = half_theta.sin();
                if sin_half.abs() < 1e-12 {
                    return geom::lerp(a, b, t);
                }
                let radius = (0.5 * chord) / sin_half.abs();
                // Signed distance from chord midpoint along left normal (-dy/chord, dx/chord):
                // Positive bulge -> center is on the left when theta < pi (cot(half_theta) > 0),
                // negative when theta > pi (cot(half_theta) < 0).
                let cot_half = half_theta.cos() / sin_half;
                let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                let left_nx = -dy / chord;
                let left_ny = dx / chord;
                let offset = 0.5 * chord * cot_half;
                let cx = mid[0] + left_nx * offset;
                let cy = mid[1] + left_ny * offset;

                let start_ang = (a[1] - cy).atan2(a[0] - cx);
                let ang = start_ang + theta * t;
                [cx + radius * ang.cos(), cy + radius * ang.sin()]
            }
            CurveEdge::Bezier { a, c1, c2, b } => {
                let u = 1.0 - t;
                let u2 = u * u;
                let t2 = t * t;
                let b0 = u2 * u;
                let b1 = 3.0 * u2 * t;
                let b2 = 3.0 * u * t2;
                let b3 = t2 * t;
                [
                    b0 * a[0] + b1 * c1[0] + b2 * c2[0] + b3 * b[0],
                    b0 * a[1] + b1 * c1[1] + b2 * c2[1] + b3 * b[1],
                ]
            }
        }
    }

    /// Approximate arc length of this edge (exact for `Line` and `Arc`, 8-step polyline for `Bezier`).
    pub fn approx_length(&self) -> f64 {
        match *self {
            CurveEdge::Line { a, b } => geom::dist(a, b),
            CurveEdge::Arc { a, b, bulge } => {
                let chord = geom::dist(a, b);
                if bulge.abs() < 1e-9 || chord < 1e-12 {
                    return chord;
                }
                let theta = 4.0 * bulge.atan().abs();
                let sin_half = (0.5 * theta).sin();
                if sin_half < 1e-12 {
                    chord
                } else {
                    (0.5 * chord / sin_half) * theta
                }
            }
            CurveEdge::Bezier { .. } => {
                let mut len = 0.0;
                let mut prev = self.eval(0.0);
                for k in 1..=8 {
                    let cur = self.eval(k as f64 / 8.0);
                    len += geom::dist(prev, cur);
                    prev = cur;
                }
                len
            }
        }
    }

    /// Maximum distance between the curve midpoint and the chord midpoint.
    pub fn sagitta(&self) -> f64 {
        let mid_chord = geom::lerp(self.start(), self.end(), 0.5);
        geom::dist(self.eval(0.5), mid_chord)
    }

    /// Sample `segments + 1` points along the curve from `t = 0` to `t = 1`.
    pub fn sample_points(&self, segments: usize) -> Vec<[f64; 2]> {
        let segs = segments.max(1);
        (0..=segs)
            .map(|k| self.eval(k as f64 / segs as f64))
            .collect()
    }
}

// ── Complex number helpers for Möbius & Bipolar conformal warps ───────────────

#[inline]
fn c_add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn c_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn c_div(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let denom = b[0] * b[0] + b[1] * b[1];
    if denom < 1e-24 {
        [0.0, 0.0]
    } else {
        [(a[0] * b[0] + a[1] * b[1]) / denom, (a[1] * b[0] - a[0] * b[1]) / denom]
    }
}

#[inline]
fn c_conj(a: [f64; 2]) -> [f64; 2] {
    [a[0], -a[1]]
}

#[inline]
fn c_tanh(z: [f64; 2]) -> [f64; 2] {
    // tanh(x + iy) = (sinh(2x) + i sin(2y)) / (cosh(2x) + cos(2y))
    // Clamp denominator away from the simple poles at (0, ±pi/2) so Blueprint/GPU never see 1e15/NaN.
    let x2 = (2.0 * z[0]).clamp(-30.0, 30.0);
    let y2 = 2.0 * z[1];
    let denom = x2.cosh() + y2.cos();
    let safe_denom = denom.max(1e-3);
    let rx = (x2.sinh() / safe_denom).clamp(-12.0, 12.0);
    let ry = (y2.sin() / safe_denom).clamp(-12.0, 12.0);
    [rx, ry]
}

/// Universal containing boundary shape `∂T` used to clip Type-2 coordinate charts
/// (`log_polar`, `polar`, `bipolar`, etc.) without ever distorting the tile's outer perimeter.
#[derive(Clone, Debug, PartialEq)]
pub enum ClipShape {
    /// Exact mathematical circle `(center, radius)`.
    Circle { center: [f64; 2], radius: f64 },
    /// Closed CCW polygon (or densely sampled curved-edge boundary loop).
    Polygon(Vec<[f64; 2]>),
}

impl ClipShape {
    /// Build the exact `ClipShape` for any tile (exact circle, curved-edge loop, or polygon).
    pub fn from_tile(
        canonical: &[[f64; 2]],
        edge_curves: &[CurveEdge],
        circle: Option<([f64; 2], f64)>,
    ) -> Self {
        if let Some((center, radius)) = circle {
            return ClipShape::Circle { center, radius: radius.abs().max(1e-4) };
        }
        if !edge_curves.is_empty() && edge_curves.iter().any(|e| !e.is_straight()) {
            let mut pts = Vec::new();
            let segs_per_edge = (64usize / edge_curves.len().max(1)).clamp(4, 16);
            for e in edge_curves {
                let n = if e.is_straight() { 1 } else { segs_per_edge };
                for k in 0..n {
                    pts.push(e.eval(k as f64 / n as f64));
                }
            }
            return ClipShape::Polygon(pts);
        }
        ClipShape::Polygon(canonical.to_vec())
    }

    /// Exact point-in-shape containment test in `f64`.
    pub fn contains(&self, pt: [f64; 2]) -> bool {
        match self {
            ClipShape::Circle { center, radius } => {
                let dx = pt[0] - center[0];
                let dy = pt[1] - center[1];
                dx * dx + dy * dy <= (radius + 1e-9) * (radius + 1e-9)
            }
            ClipShape::Polygon(poly) => {
                let n = poly.len();
                if n < 3 {
                    return false;
                }
                // Boundary edge tolerance first so points right on ∂T always count as inside
                for i in 0..n {
                    let a = poly[i];
                    let b = poly[(i + 1) % n];
                    let abx = b[0] - a[0];
                    let aby = b[1] - a[1];
                    let len_sq = abx * abx + aby * aby;
                    let t = if len_sq > 1e-18 {
                        (((pt[0] - a[0]) * abx + (pt[1] - a[1]) * aby) / len_sq).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let dx = pt[0] - (a[0] + t * abx);
                    let dy = pt[1] - (a[1] + t * aby);
                    if dx * dx + dy * dy <= 1e-16 {
                        return true;
                    }
                }
                let mut inside = false;
                let mut j = n - 1;
                for i in 0..n {
                    let (xi, yi) = (poly[i][0], poly[i][1]);
                    let (xj, yj) = (poly[j][0], poly[j][1]);
                    if ((yi > pt[1]) != (yj > pt[1]))
                        && (pt[0] < (xj - xi) * (pt[1] - yi) / (yj - yi) + xi)
                    {
                        inside = !inside;
                    }
                    j = i;
                }
                inside
            }
        }
    }

    /// Exact axis-aligned bounding box `[min_x, min_y, max_x, max_y]`.
    pub fn bounds(&self) -> [f64; 4] {
        match self {
            ClipShape::Circle { center, radius } => [
                center[0] - radius,
                center[1] - radius,
                center[0] + radius,
                center[1] + radius,
            ],
            ClipShape::Polygon(poly) => {
                let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                for &[x, y] in poly {
                    b[0] = b[0].min(x);
                    b[1] = b[1].min(y);
                    b[2] = b[2].max(x);
                    b[3] = b[3].max(y);
                }
                if b[0].is_finite() { b } else { [0.0, 0.0, 1.0, 1.0] }
            }
        }
    }

    /// Center and maximum distance from center to any boundary point.
    pub fn center_and_max_radius(&self) -> ([f64; 2], f64) {
        match self {
            ClipShape::Circle { center, radius } => (*center, *radius),
            ClipShape::Polygon(poly) => {
                if poly.is_empty() {
                    return ([0.5, 0.5], 0.5);
                }
                let c = geom::interior_point(poly);
                let mut r_max = 0.0_f64;
                for &p in poly {
                    r_max = r_max.max(geom::dist(p, c));
                }
                (c, r_max.max(1e-4))
            }
        }
    }

    /// Sample `samples` evenly spaced points along the closed boundary `∂T`.
    pub fn sample_boundary(&self, samples: usize) -> Vec<[f64; 2]> {
        let n = samples.max(16);
        match self {
            ClipShape::Circle { center, radius } => (0..n)
                .map(|i| {
                    let ang = std::f64::consts::TAU * (i as f64 / n as f64);
                    [center[0] + radius * ang.cos(), center[1] + radius * ang.sin()]
                })
                .collect(),
            ClipShape::Polygon(poly) => {
                let m = poly.len();
                if m < 2 {
                    return poly.clone();
                }
                let mut cum = Vec::with_capacity(m + 1);
                cum.push(0.0_f64);
                let mut total = 0.0_f64;
                for i in 0..m {
                    total += geom::dist(poly[i], poly[(i + 1) % m]);
                    cum.push(total);
                }
                if total < 1e-12 {
                    return poly.clone();
                }
                let mut out = Vec::with_capacity(n);
                for k in 0..n {
                    let target = (k as f64 / n as f64) * total;
                    let mut ei = m - 1;
                    for i in 0..m {
                        if target <= cum[i + 1] + 1e-12 {
                            ei = i;
                            break;
                        }
                    }
                    let seg = (cum[ei + 1] - cum[ei]).max(1e-12);
                    let t = ((target - cum[ei]) / seg).clamp(0.0, 1.0);
                    out.push(geom::lerp(poly[ei], poly[(ei + 1) % m], t));
                }
                out
            }
        }
    }
}

/// One composable 2D warp operation `W: R^2 -> R^2`.
#[derive(Clone, Debug, PartialEq)]
pub enum WarpOp {
    /// Standard 2D affine `[a, b, c, d, e, f]`.
    Affine([f64; 6]),
    /// Conformal Möbius transformation `z -> (a*z + b) / (c*z + d)`
    /// (or anti-conformal `z -> (a*conj(z) + b) / (c*conj(z) + d)` when `conj == true`,
    /// which represents exact circle inversions!).
    Mobius {
        a: [f64; 2],
        b: [f64; 2],
        c: [f64; 2],
        d: [f64; 2],
        conj: bool,
    },
    /// Conformal / logarithmic spiral map from `[0, 1]^2`:
    ///
    /// `w = (radial_offset + growth * u) + i * (angle_offset + 2*pi*turns * u + strip_angle * v)`
    /// `z = origin + exp(w)`
    ///
    /// Maps a straight rectangular tiling into a razor-sharp smooth logarithmic/golden spiral
    /// (conformal when `turns == 0 && growth == strip_angle`, or exact log-spiral for any `turns`).
    LogPolar {
        turns: f64,
        growth: f64,
        strip_angle: f64,
        radial_offset: f64,
        angle_offset: f64,
        origin: [f64; 2],
    },
    /// Smooth polar annulus / wedge map from `[0, 1]^2`:
    /// `r = r0 + (r1 - r0) * u`, `theta = a0 + (a1 - a0) * v`.
    Polar {
        r0: f64,
        r1: f64,
        a0: f64,
        a1: f64,
        origin: [f64; 2],
    },
    /// Conformal bipolar / double-spiral source-to-sink map:
    /// `z = origin + focus * tanh((scale_u*(u-0.5) + i*scale_v*(v-0.5)) * exp(i*twist))`.
    /// Diverges smoothly from `-focus` and converges asymptotically into `+focus` with zero gaps.
    Bipolar {
        focus: f64,
        scale_u: f64,
        scale_v: f64,
        twist: f64,
        origin: [f64; 2],
    },
    /// Watertight boundary-fixing radial vortex swirl inside `boundary` around `origin`.
    /// Every point on `∂boundary` maps strictly to itself (`W(p) = p`), guaranteeing zero gaps.
    Swirl {
        strength: f64,
        falloff: f64,
        origin: [f64; 2],
        boundary: Vec<[f64; 2]>,
    },
    /// Watertight boundary-fixing radial pinch/bulge lens inside `boundary` around `origin`.
    /// `strength > 0` bulges outward (fisheye), `strength < 0` pinches inward; `W(p) = p` on `∂boundary`.
    Pinch {
        strength: f64,
        origin: [f64; 2],
        boundary: Vec<[f64; 2]>,
    },
    /// Watertight boundary-fixing angular ripple/wave inside `boundary`.
    /// Guaranteed bijective with `W(p) = p` identically on `∂boundary`.
    Wave {
        strength: f64,
        freq: f64,
        phase: f64,
        origin: [f64; 2],
        boundary: Vec<[f64; 2]>,
    },
    /// Boundary-preserving logarithmic spiral map on any closed curved-edge loop `edges`:
    ///
    /// - `u = 0`: lies **exact** on `∂T` (a square stays a square, a circle-square stays a circle-square!).
    /// - `u >= 0`: scales exponentially inward `r_scale = exp(-growth * u)` while twisting along
    ///   the perimeter by `turns * u`.
    /// - Seamless under rightward `peel (1.0, 0.0)` (`u -> u + 1`) all the way to `u -> +∞` with ZERO center hole!
    /// - `core_roundness in [0, 1]` optionally transitions the inner spiral toward a pure circle as `u -> +∞`.
    PerimeterSpiral {
        edges: Vec<CurveEdge>,
        cum_lengths: Vec<f64>,
        total_length: f64,
        center: [f64; 2],
        mean_radius: f64,
        turns: f64,
        growth: f64,
        core_roundness: f64,
        angle_offset: f64,
    },
    /// Transfinite Coons patch mapping `[0, 1]^2` bijectively onto any curvilinear quad
    /// bounded by 4 curves (`bottom` u:0->1, `right` v:0->1, `top` u:0->1, `left` v:0->1).
    /// Guaranteed watertight along all 4 shared curved boundaries.
    CoonsQuad {
        bottom: CurveEdge,
        right: CurveEdge,
        top: CurveEdge,
        left: CurveEdge,
    },
    /// Transfinite triangular Coons patch mapping the canonical right triangle
    /// `(u >= 0, v >= 0, u + v <= 1)` bijectively onto any curvilinear triangle
    /// bounded by `e0 (v0->v1)`, `e1 (v1->v2)`, `e2 (v2->v0)`.
    CurvedTri {
        e0: CurveEdge,
        e1: CurveEdge,
        e2: CurveEdge,
    },
    /// Star-shaped radial boundary-conforming warp for ANY curvilinear N-gon (`N >= 3`),
    /// mapping the straight canonical N-gon bijectively onto the curved boundary loop `edges`
    /// while matching every arc and straight edge to machine precision (`< 1e-14`).
    CurvedNgon {
        canonical: Vec<[f64; 2]>,
        center: [f64; 2],
        edges: Vec<CurveEdge>,
    },
    /// Smooth perimeter-parallel radial map on any closed curved-edge loop `edges`
    /// (for example, 3/4 circle + 1/4 square!):
    ///
    /// Maps `(u, v) in [0, 1]^2` where `v` traverses the closed boundary loop `Gamma(v)`
    /// by normalized arc length, and `u in [0, 1]` moves radially from `center` to `Gamma(v)`.
    /// Constant-`u` curves remain parallel to the perimeter (circular arcs smoothly turning into
    /// orthogonal straight lines in the square quadrant), while `core_roundness in [0, 1]`
    /// optionally blends the inner core toward a smooth circle as `u -> 0`.
    RadialPerimeter {
        edges: Vec<CurveEdge>,
        cum_lengths: Vec<f64>,
        total_length: f64,
        center: [f64; 2],
        mean_radius: f64,
        core_roundness: f64,
        twist: f64,
    },
}

impl WarpOp {
    /// Construct an exact circle inversion across circle `(center, radius)`:
    /// `z -> center + radius^2 / conj(z - center)`.
    pub fn circle_inversion(center: [f64; 2], radius: f64) -> Self {
        // c + r^2 / (conj(z) - conj(c))
        // = (c * conj(z) + (r^2 - |c|^2)) / (1 * conj(z) - conj(c))
        let r2_minus_c2 = radius * radius - (center[0] * center[0] + center[1] * center[1]);
        WarpOp::Mobius {
            a: center,
            b: [r2_minus_c2, 0.0],
            c: [1.0, 0.0],
            d: [-center[0], center[1]], // -conj(center)
            conj: true,
        }
    }

    /// Construct a `PerimeterSpiral` warp from a closed loop of `CurveEdge`s.
    pub fn perimeter_spiral(
        edges: Vec<CurveEdge>,
        center: [f64; 2],
        turns: f64,
        growth: f64,
        core_roundness: f64,
        angle_offset: f64,
    ) -> Self {
        let mut cum_lengths = Vec::with_capacity(edges.len() + 1);
        cum_lengths.push(0.0);
        let mut total = 0.0;
        let mut r_sum = 0.0;
        let mut r_cnt = 0usize;
        for e in &edges {
            total += e.approx_length();
            cum_lengths.push(total);
            for k in 0..4 {
                let p = e.eval(k as f64 / 4.0);
                r_sum += geom::dist(p, center);
                r_cnt += 1;
            }
        }
        let mean_radius = if r_cnt > 0 { (r_sum / r_cnt as f64).max(1e-6) } else { 1.0 };
        WarpOp::PerimeterSpiral {
            edges,
            cum_lengths,
            total_length: total.max(1e-12),
            center,
            mean_radius,
            turns,
            growth: growth.abs().max(0.05),
            core_roundness: core_roundness.clamp(0.0, 1.0),
            angle_offset,
        }
    }

    /// Construct a `RadialPerimeter` warp from a closed loop of `CurveEdge`s.
    pub fn radial_perimeter(
        edges: Vec<CurveEdge>,
        center: [f64; 2],
        core_roundness: f64,
        twist: f64,
    ) -> Self {
        let mut cum_lengths = Vec::with_capacity(edges.len() + 1);
        cum_lengths.push(0.0);
        let mut total = 0.0;
        let mut r_sum = 0.0;
        let mut r_cnt = 0usize;
        for e in &edges {
            total += e.approx_length();
            cum_lengths.push(total);
            for k in 0..4 {
                let p = e.eval(k as f64 / 4.0);
                r_sum += geom::dist(p, center);
                r_cnt += 1;
            }
        }
        let mean_radius = if r_cnt > 0 { (r_sum / r_cnt as f64).max(1e-6) } else { 1.0 };
        WarpOp::RadialPerimeter {
            edges,
            cum_lengths,
            total_length: total.max(1e-12),
            center,
            mean_radius,
            core_roundness: core_roundness.clamp(0.0, 1.0),
            twist,
        }
    }

    /// Construct a `RadialPerimeter` warp for the 3/4-circle + 1/4-square mixed shape:
    /// Quadrant I is `[0, r] × [0, r]` (straight orthogonal edges meeting at `(r, r)`),
    /// Quadrants II, III, IV are smooth circular arcs of radius `r`.
    pub fn circle_square_mix(radius: f64, core_roundness: f64, twist: f64) -> Self {
        let r = radius.max(1e-4);
        let q_bulge = 2.0_f64.sqrt() - 1.0; // tan(90° / 4) = exact 90° quarter-circle arc
        let edges = vec![
            CurveEdge::Line { a: [r, 0.0], b: [r, r] },
            CurveEdge::Line { a: [r, r], b: [0.0, r] },
            CurveEdge::Arc { a: [0.0, r], b: [-r, 0.0], bulge: q_bulge },
            CurveEdge::Arc { a: [-r, 0.0], b: [0.0, -r], bulge: q_bulge },
            CurveEdge::Arc { a: [0.0, -r], b: [r, 0.0], bulge: q_bulge },
        ];
        Self::radial_perimeter(edges, [0.0, 0.0], core_roundness, twist)
    }

    /// Evaluate `W(p)`.
    pub fn eval(&self, p: [f64; 2]) -> [f64; 2] {
        match self {
            WarpOp::Affine(m) => geom::apply_transform(m, p),
            WarpOp::Mobius { a, b, c, d, conj } => {
                let z = if *conj { c_conj(p) } else { p };
                let num = c_add(c_mul(*a, z), *b);
                let den = c_add(c_mul(*c, z), *d);
                c_div(num, den)
            }
            WarpOp::LogPolar {
                turns,
                growth,
                strip_angle,
                radial_offset,
                angle_offset,
                origin,
            } => {
                let u = p[0];
                let v = p[1];
                let re = (radial_offset + growth * u).clamp(-18.0, 18.0);
                let im = angle_offset + std::f64::consts::TAU * turns * u + strip_angle * v;
                let r = re.exp();
                [origin[0] + r * im.cos(), origin[1] + r * im.sin()]
            }
            WarpOp::Polar { r0, r1, a0, a1, origin } => {
                let r = r0 + (r1 - r0) * p[0];
                let ang = a0 + (a1 - a0) * p[1];
                [origin[0] + r * ang.cos(), origin[1] + r * ang.sin()]
            }
            WarpOp::Bipolar { focus, scale_u, scale_v, twist, origin } => {
                let du = scale_u * (p[0] - 0.5);
                let dv = scale_v * (p[1] - 0.5);
                let (st, ct) = twist.sin_cos();
                let w = [du * ct - dv * st, du * st + dv * ct];
                let t = c_tanh(w);
                [origin[0] + focus * t[0], origin[1] + focus * t[1]]
            }
            WarpOp::Swirl { strength, falloff, origin, boundary } => {
                if strength.abs() < 1e-12 {
                    return p;
                }
                let f = falloff.abs().max(0.08);
                let inv_f2 = 1.0 / (f * f);
                let e1 = (-inv_f2).exp();
                let denom = (1.0 - e1).max(1e-12);
                eval_boundary_fixing_disk_warp(boundary, *origin, p, |q| {
                    let r2 = (q[0] * q[0] + q[1] * q[1]).min(1.0);
                    let w = (((-r2 * inv_f2).exp() - e1) / denom).max(0.0);
                    let ang = strength * w;
                    let (s, c) = ang.sin_cos();
                    [q[0] * c - q[1] * s, q[0] * s + q[1] * c]
                })
            }
            WarpOp::Pinch { strength, origin, boundary } => {
                if strength.abs() < 1e-12 {
                    return p;
                }
                let alpha = (-strength).clamp(-4.0, 4.0).exp();
                eval_boundary_fixing_disk_warp(boundary, *origin, p, |q| {
                    let r = (q[0] * q[0] + q[1] * q[1]).sqrt();
                    if r < 1e-12 || r >= 1.0 - 1e-12 {
                        return q;
                    }
                    let r_new = r.powf(alpha).min(1.0);
                    let s = r_new / r;
                    [q[0] * s, q[1] * s]
                })
            }
            WarpOp::Wave { strength, freq, phase, origin, boundary } => {
                if strength.abs() < 1e-12 {
                    return p;
                }
                eval_boundary_fixing_disk_warp(boundary, *origin, p, |q| {
                    let r = (q[0] * q[0] + q[1] * q[1]).sqrt();
                    if r < 1e-12 || r >= 1.0 - 1e-12 {
                        return q;
                    }
                    // Strictly zero at r=1, smooth angular ripple guaranteed bijective for any strength.
                    let env = 1.0 - r * r;
                    let ang = strength * env * (freq * std::f64::consts::TAU * r + phase).sin();
                    let (s, c) = ang.sin_cos();
                    [q[0] * c - q[1] * s, q[0] * s + q[1] * c]
                })
            }
            WarpOp::PerimeterSpiral {
                edges,
                cum_lengths,
                total_length,
                center,
                mean_radius,
                turns,
                growth,
                core_roundness,
                angle_offset,
            } => {
                if edges.is_empty() {
                    return p;
                }
                // u = 0 -> exact outer tile boundary, u -> +inf (rightward peel) -> exact center!
                let r_scale = (-growth * p[0]).clamp(-18.0, 4.0).exp();
                let v = (p[1] + turns * p[0] + angle_offset / std::f64::consts::TAU).rem_euclid(1.0);
                let target_s = v * total_length;
                let mut edge_idx = edges.len() - 1;
                for i in 0..edges.len() {
                    if target_s <= cum_lengths[i + 1] + 1e-12 {
                        edge_idx = i;
                        break;
                    }
                }
                let seg_len = (cum_lengths[edge_idx + 1] - cum_lengths[edge_idx]).max(1e-12);
                let local_t = ((target_s - cum_lengths[edge_idx]) / seg_len).clamp(0.0, 1.0);
                let perim = edges[edge_idx].eval(local_t);
                let rel = [perim[0] - center[0], perim[1] - center[1]];
                let r_perim = (rel[0] * rel[0] + rel[1] * rel[1]).sqrt().max(1e-12);
                // At r_scale = 1 (u = 0), blend = 0 -> EXACT outer tile boundary!
                // As r_scale -> 0 (inner spiral), blend -> core_roundness -> smooth circular spiral!
                let blend = *core_roundness * (1.0 - r_scale.clamp(0.0, 1.0));
                let eff_r = (r_perim * (1.0 - blend) + mean_radius * blend) * r_scale;
                let scale = eff_r / r_perim;
                [center[0] + rel[0] * scale, center[1] + rel[1] * scale]
            }
            WarpOp::CoonsQuad { bottom, right, top, left } => {
                let u = p[0];
                let v = p[1];
                let cb = bottom.eval(u);
                let ct = top.eval(u);
                let cl = left.eval(v);
                let cr = right.eval(v);
                let p00 = bottom.start();
                let p10 = bottom.end();
                let p01 = top.start();
                let p11 = top.end();
                let u1 = 1.0 - u;
                let v1 = 1.0 - v;
                let x = v1 * cb[0] + v * ct[0] + u1 * cl[0] + u * cr[0]
                    - (u1 * v1 * p00[0] + u * v1 * p10[0] + u * v * p11[0] + u1 * v * p01[0]);
                let y = v1 * cb[1] + v * ct[1] + u1 * cl[1] + u * cr[1]
                    - (u1 * v1 * p00[1] + u * v1 * p10[1] + u * v * p11[1] + u1 * v * p01[1]);
                [x, y]
            }
            WarpOp::CurvedTri { e0, e1, e2 } => {
                // Canonical right triangle: v0 = (0, 0), v1 = (1, 0), v2 = (0, 1).
                // Barycentric coordinates: w1 = u, w2 = v, w0 = 1 - u - v.
                // Edge e0: v0 -> v1 (w2 = 0), e1: v1 -> v2 (w0 = 0), e2: v2 -> v0 (w1 = 0).
                // Linear base + smooth transfinite edge-displacement blending (exact on all 3 edges!).
                let w1 = p[0];
                let w2 = p[1];
                let w0 = 1.0 - w1 - w2;
                let v0 = e0.start();
                let v1 = e0.end();
                let v2 = e1.end();

                let base = [
                    w0 * v0[0] + w1 * v1[0] + w2 * v2[0],
                    w0 * v0[1] + w1 * v1[1] + w2 * v2[1],
                ];

                // Edge displacements delta_k(t) = e_k(t) - lerp(start, end, t), weighted so
                // delta_k vanishes on the other two edges and equals 1 on edge k!
                let mut out = base;
                let s01 = w0 + w1;
                if s01 > 1e-9 {
                    let t0 = (w1 / s01).clamp(0.0, 1.0);
                    let pt = e0.eval(t0);
                    let lin = geom::lerp(v0, v1, t0);
                    let weight = s01 * s01; // 1 on e0 (w2=0), 0 at v2
                    // Keep zero at endpoints v0, v1 automatically since pt - lin == 0 at t=0,1!
                    out[0] += (pt[0] - lin[0]) * weight;
                    out[1] += (pt[1] - lin[1]) * weight;
                }
                let s12 = w1 + w2;
                if s12 > 1e-9 {
                    let t1 = (w2 / s12).clamp(0.0, 1.0);
                    let pt = e1.eval(t1);
                    let lin = geom::lerp(v1, v2, t1);
                    let weight = s12 * s12;
                    out[0] += (pt[0] - lin[0]) * weight;
                    out[1] += (pt[1] - lin[1]) * weight;
                }
                let s20 = w2 + w0;
                if s20 > 1e-9 {
                    let t2 = (w0 / s20).clamp(0.0, 1.0);
                    let pt = e2.eval(t2);
                    let lin = geom::lerp(v2, v0, t2);
                    let weight = s20 * s20;
                    out[0] += (pt[0] - lin[0]) * weight;
                    out[1] += (pt[1] - lin[1]) * weight;
                }
                out
            }
            WarpOp::CurvedNgon { canonical, center, edges } => {
                let n = canonical.len();
                if n < 3 || edges.len() != n {
                    return p;
                }
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let dist = (dx * dx + dy * dy).sqrt();
                if dist < 1e-12 {
                    return *center;
                }
                let dir = [dx / dist, dy / dist];
                // Find the canonical edge intersected by ray `center + t * dir` (`t > 0`)
                let mut best_t = f64::INFINITY;
                let mut best_edge = 0usize;
                let mut best_s = 0.0_f64;
                for i in 0..n {
                    let a = canonical[i];
                    let b = canonical[(i + 1) % n];
                    let abx = b[0] - a[0];
                    let aby = b[1] - a[1];
                    let denom = dir[0] * aby - dir[1] * abx;
                    if denom.abs() < 1e-14 {
                        continue;
                    }
                    let qx = a[0] - center[0];
                    let qy = a[1] - center[1];
                    let t = (qx * aby - qy * abx) / denom;
                    let s = (qx * dir[1] - qy * dir[0]) / denom;
                    if t > 1e-12 && s >= -1e-7 && s <= 1.0 + 1e-7 && t < best_t {
                        best_t = t;
                        best_edge = i;
                        best_s = s.clamp(0.0, 1.0);
                    }
                }
                if !best_t.is_finite() || best_t < 1e-12 {
                    return p;
                }
                let rho = (dist / best_t).clamp(0.0, 1.5);
                let curved_b = edges[best_edge].eval(best_s);
                [
                    center[0] + rho * (curved_b[0] - center[0]),
                    center[1] + rho * (curved_b[1] - center[1]),
                ]
            }
            WarpOp::RadialPerimeter {
                edges,
                cum_lengths,
                total_length,
                center,
                mean_radius,
                core_roundness,
                twist,
            } => {
                if edges.is_empty() {
                    return p;
                }
                let u = p[0];
                let v = p[1].rem_euclid(1.0);
                let target_s = v * total_length;
                // Locate edge containing arc-length `target_s`
                let mut edge_idx = edges.len() - 1;
                for i in 0..edges.len() {
                    if target_s <= cum_lengths[i + 1] + 1e-12 {
                        edge_idx = i;
                        break;
                    }
                }
                let seg_len = (cum_lengths[edge_idx + 1] - cum_lengths[edge_idx]).max(1e-12);
                let local_t = ((target_s - cum_lengths[edge_idx]) / seg_len).clamp(0.0, 1.0);
                let perim = edges[edge_idx].eval(local_t);
                let rel = [perim[0] - center[0], perim[1] - center[1]];
                let r_perim = (rel[0] * rel[0] + rel[1] * rel[1]).sqrt().max(1e-12);

                // Smoothly blend between exact perimeter shape (u=1) and optional circular core (u->0)
                let blend = *core_roundness * (1.0 - u.clamp(0.0, 1.0));
                let eff_r = (r_perim * (1.0 - blend) + mean_radius * blend) * u;
                let scale = eff_r / r_perim;
                let mut dx = rel[0] * scale;
                let mut dy = rel[1] * scale;

                if twist.abs() > 1e-9 {
                    let ang = twist * (1.0 - u);
                    let (s, c) = ang.sin_cos();
                    let rx = dx * c - dy * s;
                    let ry = dx * s + dy * c;
                    dx = rx;
                    dy = ry;
                }
                [center[0] + dx, center[1] + dy]
            }
        }
    }

    /// Universal pulled-back boundary curve `W^{-1}(∂T)` in unwarped `(u, v)` coordinates for
    /// ANY containing shape `clip` (`ClipShape::Circle` or `ClipShape::Polygon`) and ANY
    /// analytically invertible chart warp (`LogPolar`, `PerimeterSpiral`, `Polar`, `Bipolar`).
    ///
    /// Returns `(continuous_unwrapped_polyline, max_u)`:
    /// - For periodic-`v` warps, the polyline is smoothly unwrapped across `v ∈ R` so repeating it
    ///   at integer shifts `(0, k)` tiles the infinite unwrapped cylinder with ZERO broken seams!
    /// - For non-periodic warps, returns the closed boundary loop in `(u, v)` space.
    pub fn boundary_uv_curve_continuous(
        &self,
        clip: &ClipShape,
        samples: usize,
    ) -> Option<(Vec<[f64; 2]>, f64)> {
        if !self.is_chart_warp() {
            return None;
        }
        let pts = clip.sample_boundary(samples.max(96));
        if pts.len() < 3 {
            return None;
        }
        let periodic_v = self.is_periodic_v();
        let mut curve = Vec::with_capacity(pts.len() + 1);
        let mut max_u = f64::NEG_INFINITY;
        let mut prev_v: Option<f64> = None;

        for k in 0..=pts.len() {
            let wp = pts[k % pts.len()];
            let Some(([u, v_raw], _)) = self.invert_analytic(wp) else {
                continue;
            };
            if !u.is_finite() || !v_raw.is_finite() {
                continue;
            }
            max_u = max_u.max(u);
            let v = if periodic_v {
                if let Some(pv) = prev_v {
                    let dv = (v_raw - pv.rem_euclid(1.0) + 0.5).rem_euclid(1.0) - 0.5;
                    pv + dv
                } else {
                    v_raw.rem_euclid(1.0)
                }
            } else {
                v_raw
            };
            prev_v = Some(v);
            curve.push([u, v]);
        }
        if curve.len() < 2 || !max_u.is_finite() {
            return None;
        }
        Some((curve, max_u))
    }

    /// Returns `true` if this warp is a strictly boundary-fixing interior deformation (Type 1: `T -> T`, `W|_∂T = id`).
    pub fn is_interior_warp(&self) -> bool {
        matches!(self, WarpOp::Swirl { .. } | WarpOp::Pinch { .. } | WarpOp::Wave { .. })
    }

    /// Returns `true` if this warp is an intrinsic coordinate chart (Type 2: `Ω -> R^2`)
    /// rather than a boundary-fixing interior deformation (Type 1: `T -> T`).
    pub fn is_chart_warp(&self) -> bool {
        matches!(
            self,
            WarpOp::LogPolar { .. }
                | WarpOp::PerimeterSpiral { .. }
                | WarpOp::RadialPerimeter { .. }
                | WarpOp::Polar { .. }
                | WarpOp::Bipolar { .. }
        )
    }

    /// Returns `true` if the `v` coordinate of this warp wraps periodically with period 1 (`v ∈ S^1`).
    pub fn is_periodic_v(&self) -> bool {
        match self {
            WarpOp::LogPolar { strip_angle, .. } => {
                (strip_angle.abs() - std::f64::consts::TAU).abs() < 1e-3
            }
            WarpOp::PerimeterSpiral { .. }
            | WarpOp::RadialPerimeter { .. } => true,
            WarpOp::Polar { a0, a1, .. } => {
                ((a1 - a0).abs() - std::f64::consts::TAU).abs() < 1e-3
            }
            WarpOp::Bipolar { scale_v, .. } => {
                (scale_v.abs() - std::f64::consts::PI).abs() < 1e-3
            }
            _ => false,
        }
    }

    /// Exact analytical inverse `world_xy -> (uv, inside_domain)` for chart warps,
    /// affine/Möbius warps, and boundary-fixing interior warps (`Swirl`, `Pinch`).
    /// Returns `None` only for warps requiring numerical inversion (`CoonsQuad`, `CurvedTri`, `Wave`).
    pub fn invert_analytic(&self, world: [f64; 2]) -> Option<([f64; 2], bool)> {
        let tau = std::f64::consts::TAU;
        match self {
            WarpOp::Affine(m) => {
                let det = m[0] * m[4] - m[1] * m[3];
                if det.abs() < 1e-14 {
                    return None;
                }
                let dx = world[0] - m[2];
                let dy = world[1] - m[5];
                Some(([(m[4] * dx - m[1] * dy) / det, (-m[3] * dx + m[0] * dy) / det], true))
            }
            WarpOp::Mobius { a, b, c, d, conj } => {
                // z = (a * w + b) / (c * w + d) => w = (d * z - b) / (-c * z + a)
                let num = c_add(c_mul(*d, world), [-b[0], -b[1]]);
                let den = c_add(c_mul([-c[0], -c[1]], world), *a);
                let mut w = c_div(num, den);
                if *conj {
                    w = c_conj(w);
                }
                Some((w, w[0].is_finite() && w[1].is_finite()))
            }
            WarpOp::Swirl { strength, falloff, origin, boundary } => {
                if strength.abs() < 1e-12 {
                    return Some((world, true));
                }
                let inv = WarpOp::Swirl {
                    strength: -*strength,
                    falloff: *falloff,
                    origin: *origin,
                    boundary: boundary.clone(),
                };
                Some((inv.eval(world), true))
            }
            WarpOp::Pinch { strength, origin, boundary } => {
                if strength.abs() < 1e-12 {
                    return Some((world, true));
                }
                let inv = WarpOp::Pinch {
                    strength: -*strength,
                    origin: *origin,
                    boundary: boundary.clone(),
                };
                Some((inv.eval(world), true))
            }
            WarpOp::LogPolar { turns, growth, strip_angle, radial_offset, angle_offset, origin } => {
                if growth.abs() < 1e-9 || strip_angle.abs() < 1e-9 {
                    return None;
                }
                let dx = world[0] - origin[0];
                let dy = world[1] - origin[1];
                let r = (dx * dx + dy * dy).sqrt();
                let u = (r.max(1e-12).ln() - radial_offset) / growth;
                let ang = dy.atan2(dx);
                let v = ((ang - angle_offset - tau * turns * u) / strip_angle).rem_euclid(1.0);
                let inside = if *growth < 0.0 { u >= -1e-6 } else { u <= 1.0 + 1e-6 };
                Some(([u, v], inside))
            }
            WarpOp::PerimeterSpiral {
                edges,
                cum_lengths,
                total_length,
                center,
                mean_radius,
                turns,
                growth,
                core_roundness,
                angle_offset,
            } => {
                let g = growth.abs().max(1e-9);
                let dx = world[0] - center[0];
                let dy = world[1] - center[1];
                let r = (dx * dx + dy * dy).sqrt();
                if r < 1e-12 {
                    return Some(([18.0 / g, 0.0], true));
                }
                let dir = [dx / r, dy / r];
                let (r_perim, v_perim) =
                    ray_intersect_curve_loop(edges, cum_lengths, *total_length, *center, dir)?;
                let inside = r <= r_perim + 1e-9;
                // Solve eff_r(s) = (r_perim*(1 - c*(1-s)) + mean_radius*c*(1-s))*s = r
                // <=> a*s^2 + b*s - r = 0 via numerically exact Citardauq formula.
                let c = *core_roundness;
                let a = c * (r_perim - *mean_radius);
                let b = r_perim * (1.0 - c) + *mean_radius * c;
                let disc = (b * b + 4.0 * a * r).max(0.0).sqrt();
                let s = ((2.0 * r) / (b + disc).max(1e-12)).clamp(1e-12, 1.0 + 1e-6);
                let u = (-s.ln() / g).max(0.0);
                let v = (v_perim - turns * u - angle_offset / tau).rem_euclid(1.0);
                Some(([u, v], inside))
            }
            WarpOp::RadialPerimeter {
                edges,
                cum_lengths,
                total_length,
                center,
                mean_radius,
                core_roundness,
                twist,
            } => {
                let dx = world[0] - center[0];
                let dy = world[1] - center[1];
                let r = (dx * dx + dy * dy).sqrt();
                if r < 1e-12 {
                    return Some(([0.0, 0.0], true));
                }
                let base_ang = dy.atan2(dx);
                let c = *core_roundness;
                let mut u = 0.5_f64;
                let mut v_perim = 0.0_f64;
                let mut r_perim = 1.0_f64;
                let iters = if twist.abs() > 1e-9 { 8 } else { 1 };
                for _ in 0..iters {
                    let ang = base_ang - twist * (1.0 - u);
                    let dir = [ang.cos(), ang.sin()];
                    let (rp, vp) =
                        ray_intersect_curve_loop(edges, cum_lengths, *total_length, *center, dir)?;
                    r_perim = rp;
                    v_perim = vp;
                    let a = c * (r_perim - *mean_radius);
                    let b = r_perim * (1.0 - c) + *mean_radius * c;
                    let disc = (b * b + 4.0 * a * r).max(0.0).sqrt();
                    u = (2.0 * r) / (b + disc).max(1e-12);
                }
                let inside = u <= 1.0 + 1e-7 && r <= r_perim + 1e-7;
                Some(([u.clamp(0.0, 1.0), v_perim], inside))
            }
            WarpOp::Polar { r0, r1, a0, a1, origin } => {
                let dr = r1 - r0;
                let da = a1 - a0;
                if dr.abs() < 1e-9 || da.abs() < 1e-9 {
                    return None;
                }
                let dx = world[0] - origin[0];
                let dy = world[1] - origin[1];
                let r = (dx * dx + dy * dy).sqrt();
                let u = (r - r0) / dr;
                let ang = dy.atan2(dx);
                let v = ((ang - a0).rem_euclid(tau)) / da;
                let inside = u >= -1e-6 && u <= 1.0 + 1e-6 && v >= -1e-6 && v <= 1.0 + 1e-6;
                Some(([u, v], inside))
            }
            WarpOp::Bipolar { focus, scale_u, scale_v, twist, origin } => {
                if focus.abs() < 1e-9 || scale_u.abs() < 1e-9 || scale_v.abs() < 1e-9 {
                    return None;
                }
                // z = (world - origin) / focus; w = atanh(z) = 0.5 * ln((1+z)/(1-z))
                let z = [(world[0] - origin[0]) / focus, (world[1] - origin[1]) / focus];
                let num = [1.0 + z[0], z[1]];
                let den = [1.0 - z[0], -z[1]];
                let q = c_div(num, den);
                let mag = (q[0] * q[0] + q[1] * q[1]).sqrt().max(1e-18);
                let w = [0.5 * mag.ln(), 0.5 * q[1].atan2(q[0])];
                // Un-rotate by -twist
                let (st, ct) = (-twist).sin_cos();
                let du = w[0] * ct - w[1] * st;
                let dv = w[0] * st + w[1] * ct;
                let u = du / scale_u + 0.5;
                let v = dv / scale_v + 0.5;
                let inside = u >= -1e-6 && u <= 1.0 + 1e-6 && v >= -1e-6 && v <= 1.0 + 1e-6;
                Some(([u, v], inside))
            }
            _ => None,
        }
    }

    /// Compose two Möbius transforms `outer ∘ inner` into a single exact `WarpOp::Mobius`.
    fn compose_mobius(outer: &WarpOp, inner: &WarpOp) -> Option<WarpOp> {
        let (
            WarpOp::Mobius { a: a1, b: b1, c: c1, d: d1, conj: conj1 },
            WarpOp::Mobius { a: a2, b: b2, c: c2, d: d2, conj: conj2 },
        ) = (outer, inner)
        else {
            return None;
        };
        let (a2e, b2e, c2e, d2e) = if *conj1 {
            (c_conj(*a2), c_conj(*b2), c_conj(*c2), c_conj(*d2))
        } else {
            (*a2, *b2, *c2, *d2)
        };
        let a = c_add(c_mul(*a1, a2e), c_mul(*b1, c2e));
        let b = c_add(c_mul(*a1, b2e), c_mul(*b1, d2e));
        let c = c_add(c_mul(*c1, a2e), c_mul(*d1, c2e));
        let d = c_add(c_mul(*c1, b2e), c_mul(*d1, d2e));
        // Normalize coefficients to prevent overflow/underflow after deep compositions
        let norm = (a[0] * a[0] + a[1] * a[1]
            + b[0] * b[0] + b[1] * b[1]
            + c[0] * c[0] + c[1] * c[1]
            + d[0] * d[0] + d[1] * d[1])
            .sqrt()
            .max(1e-18);
        let inv = 1.0 / norm;
        Some(WarpOp::Mobius {
            a: [a[0] * inv, a[1] * inv],
            b: [b[0] * inv, b[1] * inv],
            c: [c[0] * inv, c[1] * inv],
            d: [d[0] * inv, d[1] * inv],
            conj: *conj1 ^ *conj2,
        })
    }
}

/// A composable 2D warp chain.
///
/// Pure-affine fractals stay on `WarpChain::Affine([f64; 6])` (zero heap allocation).
#[derive(Clone, Debug, PartialEq)]
pub enum WarpChain {
    /// Zero-allocation fast path for pure 2D affine transforms.
    Affine([f64; 6]),
    /// General chain applied right-to-left (`ops[0]` is outermost, `ops.last()` is innermost).
    Chain(Vec<WarpOp>),
}

impl Default for WarpChain {
    fn default() -> Self {
        WarpChain::Affine(geom::IDENTITY_TRANSFORM)
    }
}

/// Local differential geometry metrics of a warp `F` at a point `p` (from SVD of `J_F(p)`).
#[derive(Clone, Copy, Debug)]
pub struct DiffMetrics {
    /// `sqrt(|det(J_F)|)` — local area-equivalent linear scale.
    pub scale: f64,
    /// `sigma_max / sigma_min` (>= 1.0; 1.0 for exact conformal/similarity maps).
    pub stretch: f64,
    /// Off-diagonal angle shear `dot(col0, col1) / (|col0| * |col1|)`.
    pub shear: f64,
    /// Rotation angle of the first Jacobian column in radians.
    pub orientation: f64,
    /// Signed determinant of `J_F` (`< 0` means orientation-reversing reflection).
    pub det: f64,
    /// Smallest singular value `sigma_min(J_F)` (minimum thickness scale).
    pub sigma_min: f64,
    /// Largest singular value `sigma_max(J_F)`.
    pub sigma_max: f64,
}

impl WarpChain {
    pub fn identity() -> Self {
        WarpChain::Affine(geom::IDENTITY_TRANSFORM)
    }

    pub fn from_op(op: WarpOp) -> Self {
        match op {
            WarpOp::Affine(m) => WarpChain::Affine(m),
            other => WarpChain::Chain(vec![other]),
        }
    }

    #[inline]
    pub fn is_pure_affine(&self) -> bool {
        matches!(self, WarpChain::Affine(_))
    }

    #[inline]
    pub fn as_affine(&self) -> Option<[f64; 6]> {
        match *self {
            WarpChain::Affine(m) => Some(m),
            WarpChain::Chain(_) => None,
        }
    }

    /// Compose `self ∘ inner_affine` (keeping `WarpChain::Affine` zero-allocation when possible).
    pub fn compose_affine(&self, inner: &[f64; 6]) -> Self {
        match self {
            WarpChain::Affine(outer) => WarpChain::Affine(geom::compose_transforms(outer, inner)),
            WarpChain::Chain(ops) => {
                let mut next = ops.clone();
                if let Some(WarpOp::Affine(last)) = next.last_mut() {
                    *last = geom::compose_transforms(last, inner);
                } else {
                    next.push(WarpOp::Affine(*inner));
                }
                WarpChain::Chain(next)
            }
        }
    }

    /// Compose `self ∘ inner_op` (fusing adjacent `Affine` or `Mobius` steps automatically).
    pub fn compose_op(&self, inner: &WarpOp) -> Self {
        match inner {
            WarpOp::Affine(m) => self.compose_affine(m),
            _ => match self {
                WarpChain::Affine(outer) => {
                    if *outer == geom::IDENTITY_TRANSFORM {
                        WarpChain::Chain(vec![inner.clone()])
                    } else {
                        WarpChain::Chain(vec![WarpOp::Affine(*outer), inner.clone()])
                    }
                }
                WarpChain::Chain(ops) => {
                    let mut next = ops.clone();
                    if let Some(last) = next.last() {
                        if let Some(fused) = WarpOp::compose_mobius(last, inner) {
                            *next.last_mut().unwrap() = fused;
                            return WarpChain::Chain(next);
                        }
                    }
                    next.push(inner.clone());
                    WarpChain::Chain(next)
                }
            },
        }
    }

    /// Compose `self ∘ other` (apply `other` first, then `self`).
    pub fn compose_chain(&self, other: &WarpChain) -> Self {
        match other {
            WarpChain::Affine(m) => self.compose_affine(m),
            WarpChain::Chain(ops) => {
                let mut acc = self.clone();
                for op in ops {
                    acc = acc.compose_op(op);
                }
                acc
            }
        }
    }

    /// Evaluate the composed warp at point `p`.
    #[inline]
    pub fn eval(&self, p: [f64; 2]) -> [f64; 2] {
        match self {
            WarpChain::Affine(m) => geom::apply_transform(m, p),
            WarpChain::Chain(ops) => {
                let mut cur = p;
                for op in ops.iter().rev() {
                    cur = op.eval(cur);
                }
                cur
            }
        }
    }

    /// Compute the 2×2 Jacobian `[dx/du, dx/dv, dy/du, dy/dv]` at point `p`.
    pub fn jacobian(&self, p: [f64; 2]) -> [f64; 4] {
        match self {
            WarpChain::Affine(m) => [m[0], m[1], m[3], m[4]],
            WarpChain::Chain(_) => {
                let h = 1e-5;
                let px_p = self.eval([p[0] + h, p[1]]);
                let px_m = self.eval([p[0] - h, p[1]]);
                let py_p = self.eval([p[0], p[1] + h]);
                let py_m = self.eval([p[0], p[1] - h]);
                let inv_2h = 0.5 / h;
                [
                    (px_p[0] - px_m[0]) * inv_2h,
                    (py_p[0] - py_m[0]) * inv_2h,
                    (px_p[1] - px_m[1]) * inv_2h,
                    (py_p[1] - py_m[1]) * inv_2h,
                ]
            }
        }
    }

    /// Compute local differential metrics ignoring trailing boundary-fixing interior warps
    /// (`Swirl`, `Pinch`, `Wave`), so two adjacent tiles sharing a boundary edge always measure
    /// consistent boundary size even when one has a strong interior swirl and the other does not.
    pub fn boundary_diff_metrics(&self, p: [f64; 2]) -> DiffMetrics {
        match self {
            WarpChain::Affine(_) => self.diff_metrics(p),
            WarpChain::Chain(ops) => {
                let mut end = ops.len();
                while end > 0 && ops[end - 1].is_interior_warp() {
                    end -= 1;
                }
                if end == ops.len() {
                    self.diff_metrics(p)
                } else if end == 0 {
                    WarpChain::identity().diff_metrics(p)
                } else {
                    WarpChain::Chain(ops[..end].to_vec()).diff_metrics(p)
                }
            }
        }
    }

    /// Compute local differential metrics (`scale`, `stretch`, `shear`, `orientation`, singular values)
    /// from the 2×2 Jacobian at `p`.
    pub fn diff_metrics(&self, p: [f64; 2]) -> DiffMetrics {
        let [a, b, d, e] = self.jacobian(p);
        let det = a * e - b * d;
        let scale = det.abs().sqrt();
        let orientation = d.atan2(a);

        // Singular values of 2x2 matrix [[a, b], [d, e]]
        let s1 = a * a + b * b + d * d + e * e;
        let disc = ((s1 * s1) - 4.0 * det * det).max(0.0).sqrt();
        let sigma_max = (0.5 * (s1 + disc)).max(0.0).sqrt();
        let sigma_min = (0.5 * (s1 - disc)).max(0.0).sqrt();
        let stretch = if sigma_min > 1e-12 {
            (sigma_max / sigma_min).min(1e6)
        } else {
            1e6
        };

        let len0 = (a * a + d * d).sqrt();
        let len1 = (b * b + e * e).sqrt();
        let shear = if len0 > 1e-12 && len1 > 1e-12 {
            (a * b + d * e) / (len0 * len1)
        } else {
            0.0
        };

        DiffMetrics {
            scale,
            stretch,
            shear,
            orientation,
            det,
            sigma_min,
            sigma_max,
        }
    }

    /// Compute a conservative axis-aligned world bounding box `[min_x, min_y, max_x, max_y]`
    /// by sampling the tile's canonical polygon vertices, edge midpoints, and interior center.
    pub fn conservative_bounds(&self, canonical: &[[f64; 2]]) -> [f64; 4] {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;

        let mut push = |pt: [f64; 2]| {
            if pt[0].is_finite() && pt[1].is_finite() {
                min_x = min_x.min(pt[0]);
                min_y = min_y.min(pt[1]);
                max_x = max_x.max(pt[0]);
                max_y = max_y.max(pt[1]);
            }
        };

        let n = canonical.len();
        if n == 0 {
            return [0.0, 0.0, 0.0, 0.0];
        }

        // Sample vertices + 3 interior points per edge + center (handles curved warps accurately)
        let mut cx = 0.0;
        let mut cy = 0.0;
        for i in 0..n {
            let a = canonical[i];
            let b = canonical[(i + 1) % n];
            cx += a[0];
            cy += a[1];
            push(self.eval(a));
            if !self.is_pure_affine() {
                push(self.eval(geom::lerp(a, b, 0.25)));
                push(self.eval(geom::lerp(a, b, 0.5)));
                push(self.eval(geom::lerp(a, b, 0.75)));
            }
        }
        if !self.is_pure_affine() {
            let center = [cx / n as f64, cy / n as f64];
            push(self.eval(center));
            for &v in canonical {
                push(self.eval(geom::lerp(center, v, 0.5)));
            }
            // Slight safety margin (8%) for non-affine curvature overshoot between samples
            let pad_x = (max_x - min_x) * 0.08 + 1e-6;
            let pad_y = (max_y - min_y) * 0.08 + 1e-6;
            min_x -= pad_x;
            max_x += pad_x;
            min_y -= pad_y;
            max_y += pad_y;
        }

        if !min_x.is_finite() {
            [0.0, 0.0, 0.0, 0.0]
        } else {
            [min_x, min_y, max_x, max_y]
        }
    }

    /// Invert `world_pt -> local_pt` such that `self.eval(local_pt) ≈ world_pt`.
    ///
    /// Uses exact 2×2 matrix inverse for `WarpChain::Affine`, and damped Newton-Raphson
    /// (with multi-start grid fallback inside `domain_bounds` `[min_x, min_y, max_x, max_y]`)
    /// for general non-affine chains. Returns `Some(local_pt)` when residual `< tol`.
    pub fn invert(
        &self,
        world_pt: [f64; 2],
        domain_bounds: [f64; 4],
        initial_guess: Option<[f64; 2]>,
    ) -> Option<[f64; 2]> {
        match self {
            WarpChain::Affine(m) => {
                let det = m[0] * m[4] - m[1] * m[3];
                if det.abs() < 1e-14 {
                    return None;
                }
                let dx = world_pt[0] - m[2];
                let dy = world_pt[1] - m[5];
                Some([(m[4] * dx - m[1] * dy) / det, (-m[3] * dx + m[0] * dy) / det])
            }
            WarpChain::Chain(_) => {
                let [min_x, min_y, max_x, max_y] = domain_bounds;
                let w = (max_x - min_x).max(1e-6);
                let h = (max_y - min_y).max(1e-6);

                let try_newton = |start: [f64; 2]| -> Option<([f64; 2], f64)> {
                    let mut p = start;
                    let mut cur = self.eval(p);
                    let mut err = geom::dist(cur, world_pt);
                    if !err.is_finite() {
                        return None;
                    }
                    for _ in 0..16 {
                        if err < 1e-8 {
                            return Some((p, err));
                        }
                        let [j00, j01, j10, j11] = self.jacobian(p);
                        let det = j00 * j11 - j01 * j10;
                        if det.abs() < 1e-14 || !det.is_finite() {
                            break;
                        }
                        let rx = world_pt[0] - cur[0];
                        let ry = world_pt[1] - cur[1];
                        let du = (j11 * rx - j01 * ry) / det;
                        let dv = (-j10 * rx + j00 * ry) / det;
                        if !du.is_finite() || !dv.is_finite() {
                            break;
                        }
                        // Backtracking line search
                        let mut step = 1.0;
                        let mut accepted = false;
                        for _ in 0..6 {
                            let cand = [p[0] + step * du, p[1] + step * dv];
                            let fcand = self.eval(cand);
                            let cerr = geom::dist(fcand, world_pt);
                            if cerr.is_finite() && cerr < err {
                                p = cand;
                                cur = fcand;
                                err = cerr;
                                accepted = true;
                                break;
                            }
                            step *= 0.5;
                        }
                        if !accepted {
                            break;
                        }
                    }
                    Some((p, err))
                };

                let mut best: Option<([f64; 2], f64)> = None;
                let update_best = |best: &mut Option<([f64; 2], f64)>, start: [f64; 2]| {
                    if let Some((pt, err)) = try_newton(start) {
                        if best.map_or(true, |(_, be)| err < be) {
                            *best = Some((pt, err));
                        }
                    }
                };

                if let Some(g) = initial_guess {
                    update_best(&mut best, g);
                    if let Some((pt, err)) = best {
                        if err < 1e-6 {
                            return Some(pt);
                        }
                    }
                }

                // Multi-start 5x5 grid in domain_bounds so periodic warps (LogPolar, PerimeterSpiral)
                // always find the exact branch inside the tile.
                let mut best_seed = [0.5 * (min_x + max_x), 0.5 * (min_y + max_y)];
                let mut best_seed_err = f64::INFINITY;
                let mut seeds = Vec::with_capacity(25);
                for j in 0..5 {
                    let v = min_y + h * (j as f64 + 0.5) / 5.0;
                    for i in 0..5 {
                        let u = min_x + w * (i as f64 + 0.5) / 5.0;
                        let f = self.eval([u, v]);
                        let e = geom::dist(f, world_pt);
                        if e.is_finite() {
                            seeds.push(([u, v], e));
                            if e < best_seed_err {
                                best_seed_err = e;
                                best_seed = [u, v];
                            }
                        }
                    }
                }
                seeds.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                update_best(&mut best, best_seed);
                for (seed, _) in seeds.into_iter().skip(1).take(4) {
                    if best.map_or(false, |(_, e)| e < 1e-6) {
                        break;
                    }
                    update_best(&mut best, seed);
                }

                let tol = (w.max(h) * 1e-3).max(1e-4);
                best.and_then(|(pt, err)| if err < tol { Some(pt) } else { None })
            }
        }
    }

    /// Exact step-by-step inverse `world_pt -> (local_pt, inside_domain)`.
    ///
    /// Walks `ops` from outer to inner, applying O(1) analytical inverses (`invert_analytic`)
    /// whenever available (`Affine`, `Mobius`, `LogPolar`, `LogPolarSquare`, `PerimeterSpiral`,
    /// `RadialPerimeter`, `Polar`, `Bipolar`, `Swirl`, `Pinch`) and falling back to damped
    /// Newton-Raphson ONLY for the remaining non-analytic suffix (`CoonsQuad`, `CurvedTri`, `Wave`).
    pub fn invert_exact(
        &self,
        world_pt: [f64; 2],
        domain_bounds: [f64; 4],
    ) -> Option<([f64; 2], bool)> {
        match self {
            WarpChain::Affine(m) => {
                WarpOp::Affine(*m).invert_analytic(world_pt)
            }
            WarpChain::Chain(ops) => {
                let mut cur = world_pt;
                let mut all_inside = true;
                for (i, op) in ops.iter().enumerate() {
                    if let Some((next, inside)) = op.invert_analytic(cur) {
                        cur = next;
                        all_inside &= inside;
                    } else {
                        let rem = WarpChain::Chain(ops[i..].to_vec());
                        let local = rem.invert(cur, domain_bounds, None)?;
                        return Some((local, all_inside));
                    }
                }
                Some((cur, all_inside))
            }
        }
    }
}

/// Intersect a ray `center + t * dir` (`t > 0`, unit `dir`) with a closed curve loop `edges`.
/// Returns `(r_perim, v_perim)` where `r_perim = t` and `v_perim ∈ [0, 1)` is normalized arc-length.
fn ray_intersect_curve_loop(
    edges: &[CurveEdge],
    cum_lengths: &[f64],
    total_length: f64,
    center: [f64; 2],
    dir: [f64; 2],
) -> Option<(f64, f64)> {
    if edges.is_empty() || total_length < 1e-12 {
        return None;
    }
    let mut best_t = f64::INFINITY;
    let mut best_v = 0.0_f64;

    for (i, edge) in edges.iter().enumerate() {
        let seg_len = (cum_lengths[i + 1] - cum_lengths[i]).max(1e-12);
        match *edge {
            CurveEdge::Line { a, b } => {
                let abx = b[0] - a[0];
                let aby = b[1] - a[1];
                let denom = dir[0] * aby - dir[1] * abx;
                if denom.abs() < 1e-14 {
                    continue;
                }
                let qx = a[0] - center[0];
                let qy = a[1] - center[1];
                let t = (qx * aby - qy * abx) / denom;
                let s = (qx * dir[1] - qy * dir[0]) / denom;
                if t > 1e-12 && s >= -1e-7 && s <= 1.0 + 1e-7 && t < best_t {
                    best_t = t;
                    let s_clamped = s.clamp(0.0, 1.0);
                    best_v = ((cum_lengths[i] + s_clamped * seg_len) / total_length).rem_euclid(1.0);
                }
            }
            CurveEdge::Arc { .. } | CurveEdge::Bezier { .. } => {
                const SAMPLES: usize = 16;
                let mut prev_s = 0.0;
                let prev_p = edge.eval(0.0);
                let mut prev_cross =
                    dir[0] * (prev_p[1] - center[1]) - dir[1] * (prev_p[0] - center[0]);
                for k in 1..=SAMPLES {
                    let cur_s = k as f64 / SAMPLES as f64;
                    let cur_p = edge.eval(cur_s);
                    let cur_cross =
                        dir[0] * (cur_p[1] - center[1]) - dir[1] * (cur_p[0] - center[0]);
                    if prev_cross == 0.0
                        || cur_cross == 0.0
                        || (prev_cross < 0.0) != (cur_cross < 0.0)
                    {
                        let mut lo = prev_s;
                        let mut hi = cur_s;
                        let mut c_lo = prev_cross;
                        for _ in 0..32 {
                            let mid = 0.5 * (lo + hi);
                            let mp = edge.eval(mid);
                            let c_mid =
                                dir[0] * (mp[1] - center[1]) - dir[1] * (mp[0] - center[0]);
                            if (c_lo < 0.0) == (c_mid < 0.0) {
                                lo = mid;
                                c_lo = c_mid;
                            } else {
                                hi = mid;
                            }
                        }
                        let s_hit = 0.5 * (lo + hi);
                        let p_hit = edge.eval(s_hit);
                        let dot = dir[0] * (p_hit[0] - center[0]) + dir[1] * (p_hit[1] - center[1]);
                        if dot > 1e-12 && dot < best_t {
                            best_t = dot;
                            best_v = ((cum_lengths[i] + s_hit * seg_len) / total_length).rem_euclid(1.0);
                        }
                    }
                    prev_s = cur_s;
                    prev_cross = cur_cross;
                }
            }
        }
    }

    if best_t.is_finite() {
        Some((best_t, best_v))
    } else {
        None
    }
}

// ── Watertight boundary-fixing polygon <-> unit-disk conjugation ──────────────

/// Detect whether `poly` is an axis-aligned rectangle; returns `(min_x, min_y, max_x, max_y)`.
fn axis_aligned_rect_bounds(poly: &[[f64; 2]]) -> Option<[f64; 4]> {
    if poly.len() != 4 {
        return None;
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
    if max_x - min_x < 1e-9 || max_y - min_y < 1e-9 {
        return None;
    }
    // Every vertex must sit at one of the 4 bounding box corners.
    for &[x, y] in poly {
        let on_x = (x - min_x).abs() < 1e-7 || (x - max_x).abs() < 1e-7;
        let on_y = (y - min_y).abs() < 1e-7 || (y - max_y).abs() < 1e-7;
        if !(on_x && on_y) {
            return None;
        }
    }
    Some([min_x, min_y, max_x, max_y])
}

/// Fong's exact `C^∞` elliptical grid mapping `[-1, 1]^2 -> closed unit disk D`.
#[inline]
fn fong_square_to_disk(x: f64, y: f64) -> [f64; 2] {
    [
        x * (1.0 - 0.5 * y * y).max(0.0).sqrt(),
        y * (1.0 - 0.5 * x * x).max(0.0).sqrt(),
    ]
}

/// Exact analytical inverse of Fong's elliptical grid mapping `D -> [-1, 1]^2`.
#[inline]
fn fong_disk_to_square(u: f64, v: f64) -> [f64; 2] {
    let u2 = u * u;
    let v2 = v * v;
    let k = 2.0 * std::f64::consts::SQRT_2;
    let a = 2.0 + u2 - v2;
    let b = 2.0 - u2 + v2;
    let x = 0.5 * ((a + k * u).max(0.0).sqrt() - (a - k * u).max(0.0).sqrt());
    let y = 0.5 * ((b + k * v).max(0.0).sqrt() - (b - k * v).max(0.0).sqrt());
    [x.clamp(-1.0, 1.0), y.clamp(-1.0, 1.0)]
}

/// Exact distance from interior `origin` along unit ray `dir` to the boundary of polygon `poly`.
fn ray_boundary_dist(poly: &[[f64; 2]], origin: [f64; 2], dir: [f64; 2]) -> Option<f64> {
    let n = poly.len();
    if n < 3 {
        return None;
    }
    let mut best_t = f64::INFINITY;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let e = [b[0] - a[0], b[1] - a[1]];
        let denom = dir[0] * e[1] - dir[1] * e[0];
        if denom.abs() < 1e-14 {
            continue;
        }
        let oa = [a[0] - origin[0], a[1] - origin[1]];
        let t = (oa[0] * e[1] - oa[1] * e[0]) / denom;
        let s = (oa[0] * dir[1] - oa[1] * dir[0]) / denom;
        if t > 1e-12 && s >= -1e-9 && s <= 1.0 + 1e-9 && t < best_t {
            best_t = t;
        }
    }
    if best_t.is_finite() {
        Some(best_t)
    } else {
        None
    }
}

/// Apply any disk homeomorphism `f_disk: D -> D` (fixing `∂D`) inside `boundary` via
/// conjugation `Φ^{-1} ∘ f_disk ∘ Φ`, guaranteeing `W(p) = p` identically on `∂boundary`!
///
/// Uses `C^∞` Fong elliptical mapping when `boundary` is an axis-aligned rectangle with
/// centered `origin`, and exact star-shaped ray-boundary conjugation for triangles,
/// pentagons, arbitrary N-gons, or off-center origins.
fn eval_boundary_fixing_disk_warp<F>(
    boundary: &[[f64; 2]],
    origin: [f64; 2],
    p: [f64; 2],
    f_disk: F,
) -> [f64; 2]
where
    F: Fn([f64; 2]) -> [f64; 2],
{
    const DEFAULT_UNIT_SQUARE: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let poly: &[[f64; 2]] = if boundary.len() >= 3 { boundary } else { &DEFAULT_UNIT_SQUARE };

    // Fast C^∞ path for centered rectangles/squares (e.g. unit square [0,1]^2):
    if let Some([min_x, min_y, max_x, max_y]) = axis_aligned_rect_bounds(poly) {
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let hx = 0.5 * (max_x - min_x);
        let hy = 0.5 * (max_y - min_y);
        if (origin[0] - cx).abs() < 1e-5 * hx && (origin[1] - cy).abs() < 1e-5 * hy {
            let x = (p[0] - cx) / hx;
            let y = (p[1] - cy) / hy;
            if x.abs() >= 1.0 - 1e-11 || y.abs() >= 1.0 - 1e-11 {
                return p;
            }
            let q = fong_square_to_disk(x, y);
            let q2 = f_disk(q);
            let [x2, y2] = fong_disk_to_square(q2[0], q2[1]);
            return [cx + x2 * hx, cy + y2 * hy];
        }
    }

    // General polygon / off-center path: exact ray-boundary bijection Φ: T <-> D
    let dx = p[0] - origin[0];
    let dy = p[1] - origin[1];
    let dist = (dx * dx + dy * dy).sqrt();
    if dist < 1e-12 {
        return p;
    }
    let dir = [dx / dist, dy / dist];
    let Some(r_bound) = ray_boundary_dist(poly, origin, dir) else {
        return p;
    };
    let r_norm = dist / r_bound;
    if r_norm >= 1.0 - 1e-11 {
        return p;
    }
    let q = [r_norm * dir[0], r_norm * dir[1]];
    let q2 = f_disk(q);
    let r2 = (q2[0] * q2[0] + q2[1] * q2[1]).sqrt();
    if r2 < 1e-12 {
        return origin;
    }
    let dir2 = [q2[0] / r2, q2[1] / r2];
    let Some(r_bound2) = ray_boundary_dist(poly, origin, dir2) else {
        return p;
    };
    let out_r = r2.min(1.0) * r_bound2;
    [origin[0] + out_r * dir2[0], origin[1] + out_r * dir2[1]]
}

/// Build an intrinsic canonical curved-boundary warp for a tile whose canonical polygon
/// has one or more curved `edge` overrides (`Arc` or `Bezier`).
///
/// - 4-sided tile -> `WarpOp::CoonsQuad` (exact mapping from `[0, 1]^2` onto the 4 boundary curves).
/// - 3-sided tile -> `WarpOp::CurvedTri` (exact mapping from the right triangle onto the 3 boundary curves).
/// - N-sided tile (N >= 5) -> `None` (handled directly via curved edge sampling during tessellation).
pub fn build_canonical_curve_warp(
    canonical: &[[f64; 2]],
    edges: &[CurveEdge],
) -> Option<WarpOp> {
    if edges.len() != canonical.len() || edges.iter().all(|e| e.is_straight()) {
        return None;
    }
    match edges.len() {
        4 => {
            // Canonical quad vertices are CCW: v0=(0,0), v1=(1,0), v2=(1,1), v3=(0,1).
            // Edge 0: v0->v1 (bottom, u: 0->1)
            // Edge 1: v1->v2 (right,  v: 0->1)
            // Edge 2: v2->v3 (top,    u: 1->0) -> reverse for u: 0->1!
            // Edge 3: v3->v0 (left,   v: 1->0) -> reverse for v: 0->1!
            Some(WarpOp::CoonsQuad {
                bottom: edges[0].clone(),
                right: edges[1].clone(),
                top: edges[2].reversed(),
                left: edges[3].reversed(),
            })
        }
        3 => Some(WarpOp::CurvedTri {
            e0: edges[0].clone(),
            e1: edges[1].clone(),
            e2: edges[2].clone(),
        }),
        n if n >= 5 => Some(WarpOp::CurvedNgon {
            canonical: canonical.to_vec(),
            center: geom::interior_point(canonical),
            edges: edges.to_vec(),
        }),
        _ => None,
    }
}

/// Output vertex of adaptive curved-patch tessellation ready for GPU upload.
#[derive(Clone, Copy, Debug)]
pub struct WarpedTessVertex {
    pub world_pos: [f32; 2],
    pub local_uv: [f32; 2],
    /// Unit outward world-space normal on tile boundary vertices (`[0, 0]` for interior vertices),
    /// enabling exact GPU sub-pixel dilation to eliminate hairline cracks across curved cuts/T-junctions.
    pub outward_dir: [f32; 2],
}

/// Compute adaptive power-of-2 subdivision count `1..=max_subdiv` for a single edge `a -> b`
/// purely from `warp.eval` along that edge (target `<= 0.15 px` sagitta error).
///
/// Because this depends ONLY on the edge curve in world space and is symmetric under `a <-> b`,
/// two adjacent tiles sharing an edge at the same depth ALWAYS pick the exact same subdivision
/// count and identical boundary vertices — eliminating curved-edge cracks completely!
pub fn edge_adaptive_subdiv(
    a: [f64; 2],
    b: [f64; 2],
    warp: &WarpChain,
    px_per_world: f64,
    max_subdiv: u32,
) -> u32 {
    if max_subdiv <= 1 {
        return 1;
    }
    let fa = warp.eval(a);
    let fb = warp.eval(b);
    let fm = warp.eval(geom::lerp(a, b, 0.5));
    let fq1 = warp.eval(geom::lerp(a, b, 0.25));
    let fq3 = warp.eval(geom::lerp(a, b, 0.75));
    let mut max_err = 0.0_f64;
    let e0 = geom::dist(fm, geom::lerp(fa, fb, 0.5));
    if e0.is_finite() {
        max_err = max_err.max(e0);
    }
    let e1 = geom::dist(fq1, geom::lerp(fa, fm, 0.5));
    let e3 = geom::dist(fq3, geom::lerp(fm, fb, 0.5));
    if e1.is_finite() {
        max_err = max_err.max(e1 * 2.5);
    }
    if e3.is_finite() {
        max_err = max_err.max(e3 * 2.5);
    }
    let err_px = max_err * px_per_world.max(1.0);
    let target_err = 0.15;
    if err_px <= target_err {
        return 1;
    }
    let needed = (err_px / target_err).sqrt().ceil() as u32;
    let mut pow2 = 1u32;
    while pow2 < needed && pow2 < max_subdiv {
        pow2 <<= 1;
    }
    pow2.clamp(1, max_subdiv)
}

/// Adaptive crack-free tessellation of a warped polygon:
///
/// - Each boundary edge `k` is subdivided purely by its own world-space curvature error
///   (`edge_adaptive_subdiv`), so two neighbors sharing edge `k` emit identical boundary
///   vertices even when one has a strong interior warp (`Swirl`/`Pinch`/`Wave`) and the
///   other does not!
/// - Interior resolution is chosen independently to resolve interior warps smoothly and
///   stitched seamlessly to the boundary edges with zero T-junctions.
pub fn tessellate_warped_polygon_adaptive(
    canonical: &[[f64; 2]],
    warp: &WarpChain,
    px_per_world: f64,
    max_subdiv: u32,
    out_verts: &mut Vec<WarpedTessVertex>,
    out_indices: &mut Vec<u32>,
) {
    let n = canonical.len();
    if n < 3 {
        return;
    }
    let edge_cap = max_subdiv.clamp(1, 32);
    let mut edge_subs = Vec::with_capacity(n);
    let mut max_edge_sub = 1u32;
    for i in 0..n {
        let s = edge_adaptive_subdiv(
            canonical[i],
            canonical[(i + 1) % n],
            warp,
            px_per_world,
            edge_cap,
        );
        max_edge_sub = max_edge_sub.max(s);
        edge_subs.push(s as usize);
    }

    // Measure interior curvature (cross diagonals & interior mid-samples) to catch boundary-fixing
    // interior warps like Swirl/Pinch/Wave whose boundary edges are straight!
    let mut int_err = 0.0_f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &[x, y] in canonical {
        cx += x;
        cy += y;
    }
    let center = [cx / n as f64, cy / n as f64];
    let fc = warp.eval(center);
    for i in 0..n {
        let a = canonical[i];
        let fa = warp.eval(a);
        let fm = warp.eval(geom::lerp(center, a, 0.5));
        let e = geom::dist(fm, geom::lerp(fc, fa, 0.5));
        if e.is_finite() {
            int_err = int_err.max(e);
        }
        let mid_e = geom::lerp(a, canonical[(i + 1) % n], 0.5);
        let fme = warp.eval(mid_e);
        let fmi = warp.eval(geom::lerp(center, mid_e, 0.5));
        let e2 = geom::dist(fmi, geom::lerp(fc, fme, 0.5));
        if e2.is_finite() {
            int_err = int_err.max(e2);
        }
    }
    let int_err_px = int_err * px_per_world.max(1.0);
    let int_needed = if int_err_px <= 0.25 {
        1u32
    } else {
        ((int_err_px / 0.25).sqrt().ceil() as u32).clamp(2, max_subdiv.min(24))
    };

    let v_start = out_verts.len();
    let i_start = out_indices.len();

    // Fast path: all edges have the same subdiv and match interior -> regular grid/barycentric!
    if edge_subs.iter().all(|&e| e == max_edge_sub as usize) && int_needed <= max_edge_sub {
        tessellate_warped_polygon(canonical, warp, max_edge_sub, out_verts, out_indices);
        return;
    }

    if n == 4 {
        let s = int_needed.max(max_edge_sub).clamp(2, max_subdiv.min(24)) as usize;
        tessellate_quad_edge_matched(canonical, warp, &edge_subs, s, out_verts, out_indices);
    } else {
        // For triangles and N-gons: sample exact per-edge boundary points and zipper cleanly
        // to an interior fan/rings so shared edges always have bit-identical vertices!
        let rings = int_needed.max(1).min(12) as usize;
        tessellate_ngon_edge_matched(canonical, warp, &edge_subs, rings, out_verts, out_indices);
    }
    compute_mesh_boundary_normals(out_verts, v_start, &out_indices[i_start..]);
}

/// Populate `outward_dir` for every boundary vertex of a newly tessellated mesh slice
/// (`out_verts[v_start..]`, `indices` referencing absolute vertex indices).
fn compute_mesh_boundary_normals(verts: &mut [WarpedTessVertex], v_start: usize, indices: &[u32]) {
    let v_count = verts.len().saturating_sub(v_start);
    if v_count < 3 || indices.len() < 3 {
        return;
    }
    let mut area2 = 0.0_f32;
    let mut edge_set = std::collections::HashSet::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        let pa = verts[a as usize].world_pos;
        let pb = verts[b as usize].world_pos;
        let pc = verts[c as usize].world_pos;
        area2 += (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
        edge_set.insert((a, b));
        edge_set.insert((b, c));
        edge_set.insert((c, a));
    }
    let s = if area2 >= 0.0 { 1.0_f32 } else { -1.0_f32 };
    for &(a, b) in &edge_set {
        if edge_set.contains(&(b, a)) {
            continue;
        }
        let pa = verts[a as usize].world_pos;
        let pb = verts[b as usize].world_pos;
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let len = (dx * dx + dy * dy).sqrt();
        if len < 1e-10 {
            continue;
        }
        let nx = (dy * s) / len;
        let ny = (-dx * s) / len;
        verts[a as usize].outward_dir[0] += nx;
        verts[a as usize].outward_dir[1] += ny;
        verts[b as usize].outward_dir[0] += nx;
        verts[b as usize].outward_dir[1] += ny;
    }
    for v in &mut verts[v_start..] {
        let len = (v.outward_dir[0] * v.outward_dir[0] + v.outward_dir[1] * v.outward_dir[1]).sqrt();
        if len > 1e-6 {
            v.outward_dir[0] /= len;
            v.outward_dir[1] /= len;
        }
    }
}

/// Zipper an outer boundary chain `outer[0..=ne]` (parameterized `0..=1`) with an inner chain
/// `inner[0..=ni-1]` (parameterized at `inner_ts`, subset of `(0, 1)`), producing CCW triangles
/// connecting `outer` (bottom/outer) to `inner` (top/inner).
fn zipper_border_strip(
    outer: &[u32],
    inner: &[u32],
    inner_ts: &[f64],
    out_indices: &mut Vec<u32>,
) {
    debug_assert!(outer.len() >= 2 && !inner.is_empty() && inner.len() == inner_ts.len());
    let ne = outer.len() - 1;
    let ni = inner.len();
    let mut oi = 0usize;
    let mut ii = 0usize;
    while oi < ne || ii + 1 < ni {
        if ii + 1 >= ni {
            // Advance outer
            out_indices.extend_from_slice(&[outer[oi], outer[oi + 1], inner[ii]]);
            oi += 1;
        } else if oi >= ne {
            // Advance inner
            out_indices.extend_from_slice(&[outer[oi], inner[ii + 1], inner[ii]]);
            ii += 1;
        } else {
            let t_o_next = (oi + 1) as f64 / ne as f64;
            let t_i_next = inner_ts[ii + 1];
            if t_o_next <= t_i_next {
                out_indices.extend_from_slice(&[outer[oi], outer[oi + 1], inner[ii]]);
                oi += 1;
            } else {
                out_indices.extend_from_slice(&[outer[oi], inner[ii + 1], inner[ii]]);
                ii += 1;
            }
        }
    }
}

/// Tessellate a quad with exact per-edge boundary subdivisions `edge_subs[0..4]` and
/// an inner `(s-1) × (s-1)` grid (`s >= 2`), stitched via 4 zero-T-junction zipper bands.
fn tessellate_quad_edge_matched(
    canonical: &[[f64; 2]],
    warp: &WarpChain,
    edge_subs: &[usize],
    s: usize,
    out_verts: &mut Vec<WarpedTessVertex>,
    out_indices: &mut Vec<u32>,
) {
    let p00 = canonical[0];
    let p10 = canonical[1];
    let p11 = canonical[2];
    let p01 = canonical[3];

    let push_pt = |local: [f64; 2], verts: &mut Vec<WarpedTessVertex>| -> u32 {
        let id = verts.len() as u32;
        let w = warp.eval(local);
        verts.push(WarpedTessVertex {
            world_pos: [w[0] as f32, w[1] as f32],
            local_uv: [local[0] as f32, local[1] as f32],
            outward_dir: [0.0, 0.0],
        });
        id
    };

    // 4 shared corner vertices
    let c0 = push_pt(p00, out_verts);
    let c1 = push_pt(p10, out_verts);
    let c2 = push_pt(p11, out_verts);
    let c3 = push_pt(p01, out_verts);
    let corners = [c0, c1, c2, c3];

    // 4 boundary chains using exact per-edge subdivision counts
    let mut chains: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for e in 0..4 {
        let a = canonical[e];
        let b = canonical[(e + 1) % 4];
        let ne = edge_subs[e].max(1);
        let mut ch = Vec::with_capacity(ne + 1);
        ch.push(corners[e]);
        for k in 1..ne {
            let t = k as f64 / ne as f64;
            ch.push(push_pt(geom::lerp(a, b, t), out_verts));
        }
        ch.push(corners[(e + 1) % 4]);
        chains[e] = ch;
    }

    // Inner (s-1) × (s-1) grid at i = 1..s, j = 1..s
    let inner_n = s - 1;
    let inner_base = out_verts.len() as u32;
    for j in 1..s {
        let v = j as f64 / s as f64;
        let v1 = 1.0 - v;
        for i in 1..s {
            let u = i as f64 / s as f64;
            let u1 = 1.0 - u;
            let local = [
                u1 * v1 * p00[0] + u * v1 * p10[0] + u * v * p11[0] + u1 * v * p01[0],
                u1 * v1 * p00[1] + u * v1 * p10[1] + u * v * p11[1] + u1 * v * p01[1],
            ];
            push_pt(local, out_verts);
        }
    }
    let inner_id = |i0: usize, j0: usize| -> u32 { inner_base + (j0 * inner_n + i0) as u32 };

    // Triangulate interior quads
    for j0 in 0..inner_n.saturating_sub(1) {
        for i0 in 0..inner_n.saturating_sub(1) {
            let a = inner_id(i0, j0);
            let b = inner_id(i0 + 1, j0);
            let c = inner_id(i0 + 1, j0 + 1);
            let d = inner_id(i0, j0 + 1);
            out_indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let ts: Vec<f64> = (1..s).map(|k| k as f64 / s as f64).collect();
    let bottom_inner: Vec<u32> = (0..inner_n).map(|i0| inner_id(i0, 0)).collect();
    let right_inner: Vec<u32> = (0..inner_n).map(|j0| inner_id(inner_n - 1, j0)).collect();
    let top_inner: Vec<u32> = (0..inner_n).rev().map(|i0| inner_id(i0, inner_n - 1)).collect();
    let left_inner: Vec<u32> = (0..inner_n).rev().map(|j0| inner_id(0, j0)).collect();

    zipper_border_strip(&chains[0], &bottom_inner, &ts, out_indices);
    zipper_border_strip(&chains[1], &right_inner, &ts, out_indices);
    zipper_border_strip(&chains[2], &top_inner, &ts, out_indices);
    zipper_border_strip(&chains[3], &left_inner, &ts, out_indices);
}

/// Tessellate a triangle or N-gon with exact per-edge boundary subdivisions `edge_subs`
/// and `rings` concentric interior rings toward `interior_point(canonical)`.
fn tessellate_ngon_edge_matched(
    canonical: &[[f64; 2]],
    warp: &WarpChain,
    edge_subs: &[usize],
    rings: usize,
    out_verts: &mut Vec<WarpedTessVertex>,
    out_indices: &mut Vec<u32>,
) {
    let n = canonical.len();
    let center = geom::interior_point(canonical);
    let push_pt = |local: [f64; 2], verts: &mut Vec<WarpedTessVertex>| -> u32 {
        let id = verts.len() as u32;
        let w = warp.eval(local);
        verts.push(WarpedTessVertex {
            world_pos: [w[0] as f32, w[1] as f32],
            local_uv: [local[0] as f32, local[1] as f32],
            outward_dir: [0.0, 0.0],
        });
        id
    };

    // Build exact outer boundary loop in CCW order
    let mut outer_pts = Vec::new();
    for i in 0..n {
        let a = canonical[i];
        let b = canonical[(i + 1) % n];
        let ne = edge_subs[i].max(1);
        for k in 0..ne {
            let t = k as f64 / ne as f64;
            outer_pts.push(geom::lerp(a, b, t));
        }
    }
    let m = outer_pts.len();
    let c_id = push_pt(center, out_verts);

    let r_count = rings.max(1);
    let mut ring_ids: Vec<Vec<u32>> = Vec::with_capacity(r_count);
    for r in 1..=r_count {
        let frac = r as f64 / r_count as f64;
        let mut ids = Vec::with_capacity(m);
        for &bp in &outer_pts {
            let pt = if r == r_count { bp } else { geom::lerp(center, bp, frac) };
            ids.push(push_pt(pt, out_verts));
        }
        ring_ids.push(ids);
    }

    // Center fan to innermost ring
    let first = &ring_ids[0];
    for k in 0..m {
        out_indices.extend_from_slice(&[c_id, first[k], first[(k + 1) % m]]);
    }
    // Quads between successive rings
    for r in 0..r_count - 1 {
        let r0 = &ring_ids[r];
        let r1 = &ring_ids[r + 1];
        for k in 0..m {
            let k1 = (k + 1) % m;
            out_indices.extend_from_slice(&[r0[k], r1[k], r1[k1], r0[k], r1[k1], r0[k1]]);
        }
    }
}

/// Choose an adaptive grid/edge subdivision count `1..=max_subdiv` based on
/// the worst-case screen-space curvature sagitta across boundary edges and diagonals.
pub fn choose_adaptive_subdiv(
    canonical: &[[f64; 2]],
    warp: &WarpChain,
    px_per_world: f64,
    max_subdiv: u32,
) -> u32 {
    let n = canonical.len();
    if n < 3 || max_subdiv <= 1 {
        return 1;
    }
    let mut max_err_world = 0.0_f64;
    for i in 0..n {
        let a = canonical[i];
        let b = canonical[(i + 1) % n];
        let fa = warp.eval(a);
        let fb = warp.eval(b);
        let fm = warp.eval(geom::lerp(a, b, 0.5));
        let err = geom::dist(fm, geom::lerp(fa, fb, 0.5));
        if err.is_finite() {
            max_err_world = max_err_world.max(err);
        }
        // Also check 1/4 and 3/4 points to catch S-curves (e.g. Bipolar / Swirl / inflection Bezier)
        let fq1 = warp.eval(geom::lerp(a, b, 0.25));
        let fq3 = warp.eval(geom::lerp(a, b, 0.75));
        let e1 = geom::dist(fq1, geom::lerp(fa, fm, 0.5));
        let e3 = geom::dist(fq3, geom::lerp(fm, fb, 0.5));
        if e1.is_finite() {
            max_err_world = max_err_world.max(e1 * 2.0);
        }
        if e3.is_finite() {
            max_err_world = max_err_world.max(e3 * 2.0);
        }
    }
    // Diagonal curvature check for quads/n-gons
    if n >= 4 {
        let a = canonical[0];
        let b = canonical[n / 2];
        let fa = warp.eval(a);
        let fb = warp.eval(b);
        let fm = warp.eval(geom::lerp(a, b, 0.5));
        let err = geom::dist(fm, geom::lerp(fa, fb, 0.5));
        if err.is_finite() {
            max_err_world = max_err_world.max(err);
        }
    }

    let err_px = max_err_world * px_per_world.max(1.0);
    // For a smooth curve, splitting into N segments reduces sagitta by ~1 / N^2.
    // Target <= 0.45 px sagitta error.
    let target_err = 0.45;
    if err_px <= target_err {
        return 1;
    }
    let needed = (err_px / target_err).sqrt().ceil() as u32;
    // Round up to a clean power-of-2 / even step for crisp shared-edge alignment
    let snapped = if needed <= 2 {
        2
    } else if needed <= 4 {
        4
    } else if needed <= 8 {
        8
    } else if needed <= 12 {
        12
    } else {
        needed.min(max_subdiv)
    };
    snapped.clamp(1, max_subdiv)
}

/// Tessellate a canonical polygon (3-gon, 4-gon, or N-gon) through `warp` into
/// screen-smooth triangles, appending vertices & triangle indices (3 indices per tri).
///
/// For 4-gons (such as `[0, 1]^2`), uses a regular `(subdiv+1) × (subdiv+1)` bilinear grid
/// so `LogPolar`, `Polar`, `Bipolar`, `CoonsQuad`, and `RadialPerimeter` stay seamlessly smooth.
/// For 3-gons, uses a barycentric triangular grid of order `subdiv`.
/// For N-gons (N >= 5), fans from `geom::interior_point(canonical)` with barycentric order `subdiv`.
pub fn tessellate_warped_polygon(
    canonical: &[[f64; 2]],
    warp: &WarpChain,
    subdiv: u32,
    out_verts: &mut Vec<WarpedTessVertex>,
    out_indices: &mut Vec<u32>,
) {
    let n = canonical.len();
    if n < 3 {
        return;
    }
    let s = subdiv.max(1) as usize;
    let base_v = out_verts.len() as u32;
    let v_start = out_verts.len();
    let i_start = out_indices.len();

    if n == 4 {
        // Bilinear grid over quad (v0=BL, v1=BR, v2=TR, v3=TL)
        let p00 = canonical[0];
        let p10 = canonical[1];
        let p11 = canonical[2];
        let p01 = canonical[3];
        let stride = s + 1;
        out_verts.reserve(stride * stride);
        for j in 0..=s {
            let v = j as f64 / s as f64;
            let v1 = 1.0 - v;
            for i in 0..=s {
                let u = i as f64 / s as f64;
                let u1 = 1.0 - u;
                let local = [
                    u1 * v1 * p00[0] + u * v1 * p10[0] + u * v * p11[0] + u1 * v * p01[0],
                    u1 * v1 * p00[1] + u * v1 * p10[1] + u * v * p11[1] + u1 * v * p01[1],
                ];
                let w = warp.eval(local);
                out_verts.push(WarpedTessVertex {
                    world_pos: [w[0] as f32, w[1] as f32],
                    local_uv: [local[0] as f32, local[1] as f32],
                    outward_dir: [0.0, 0.0],
                });
            }
        }
        out_indices.reserve(s * s * 6);
        for j in 0..s {
            for i in 0..s {
                let a = base_v + (j * stride + i) as u32;
                let b = a + 1;
                let c = a + stride as u32 + 1;
                let d = a + stride as u32;
                out_indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
    } else if n == 3 {
        tessellate_warped_triangle(canonical[0], canonical[1], canonical[2], warp, s, out_verts, out_indices);
    } else {
        // Fan from interior point for N >= 5 (supports both convex and star-shaped curved N-gons)
        let center = geom::interior_point(canonical);
        for k in 0..n {
            tessellate_warped_triangle(
                center,
                canonical[k],
                canonical[(k + 1) % n],
                warp,
                s,
                out_verts,
                out_indices,
            );
        }
    }
    compute_mesh_boundary_normals(out_verts, v_start, &out_indices[i_start..]);
}

/// Tessellate a single canonical triangle `(p0, p1, p2)` with barycentric order `s`.
fn tessellate_warped_triangle(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    warp: &WarpChain,
    s: usize,
    out_verts: &mut Vec<WarpedTessVertex>,
    out_indices: &mut Vec<u32>,
) {
    let base_v = out_verts.len() as u32;
    // Row j has (s - j + 1) vertices: i in 0..=(s - j).
    let mut row_starts = Vec::with_capacity(s + 1);
    let mut cur = base_v;
    for j in 0..=s {
        row_starts.push(cur);
        let v = j as f64 / s as f64;
        for i in 0..=(s - j) {
            let u = i as f64 / s as f64;
            let w0 = 1.0 - u - v;
            let local = [
                w0 * p0[0] + u * p1[0] + v * p2[0],
                w0 * p0[1] + u * p1[1] + v * p2[1],
            ];
            let wp = warp.eval(local);
            out_verts.push(WarpedTessVertex {
                world_pos: [wp[0] as f32, wp[1] as f32],
                local_uv: [local[0] as f32, local[1] as f32],
                outward_dir: [0.0, 0.0],
            });
            cur += 1;
        }
    }
    for j in 0..s {
        let r0 = row_starts[j];
        let r1 = row_starts[j + 1];
        let cols = s - j;
        for i in 0..cols {
            let a = r0 + i as u32;
            let b = r0 + (i + 1) as u32;
            let c = r1 + i as u32;
            out_indices.extend_from_slice(&[a, b, c]);
            if i + 1 < cols {
                let d = r1 + (i + 1) as u32;
                out_indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
}

/// Sample the warped boundary polyline of a canonical polygon (for Blueprint preview & click picking).
pub fn sample_warped_boundary(canonical: &[[f64; 2]], warp: &WarpChain, segs_per_edge: usize) -> Vec<[f64; 2]> {
    let n = canonical.len();
    if n < 3 {
        return Vec::new();
    }
    let s = if warp.is_pure_affine() { 1 } else { segs_per_edge.max(1) };
    let mut out = Vec::with_capacity(n * s);
    for i in 0..n {
        let a = canonical[i];
        let b = canonical[(i + 1) % n];
        for k in 0..s {
            let t = k as f64 / s as f64;
            out.push(warp.eval(geom::lerp(a, b, t)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quarter_circle_arc_hits_exact_unit_circle() {
        let bulge = 2.0_f64.sqrt() - 1.0;
        let arc = CurveEdge::Arc { a: [1.0, 0.0], b: [0.0, 1.0], bulge };
        for k in 0..=8 {
            let p = arc.eval(k as f64 / 8.0);
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 1.0).abs() < 1e-9, "arc point {p:?} should lie on unit circle (r={r})");
        }
        let mid = arc.eval(0.5);
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        assert!((mid[0] - inv_s2).abs() < 1e-9 && (mid[1] - inv_s2).abs() < 1e-9);
    }

    #[test]
    fn mobius_composition_matches_sequential_evaluation_and_is_conformal() {
        let m1 = WarpOp::Mobius {
            a: [1.0, 0.2],
            b: [0.1, -0.3],
            c: [0.25, 0.15],
            d: [1.0, 0.0],
            conj: false,
        };
        let m2 = WarpOp::circle_inversion([2.0, 0.5], 1.2);
        let chain = WarpChain::from_op(m1.clone()).compose_op(&m2);
        // Should fuse into a single Mobius op!
        assert!(matches!(&chain, WarpChain::Chain(v) if v.len() == 1));
        let p = [0.35, 0.62];
        let expected = m1.eval(m2.eval(p));
        let actual = chain.eval(p);
        assert!(geom::dist(expected, actual) < 1e-9, "expected {expected:?}, got {actual:?}");

        let metrics = chain.diff_metrics(p);
        assert!((metrics.stretch - 1.0).abs() < 1e-4, "Möbius must be conformal (stretch=1), got {}", metrics.stretch);
        assert!(metrics.shear.abs() < 1e-4, "Möbius must have zero shear, got {}", metrics.shear);
    }

    #[test]
    fn circle_square_mix_is_exact_square_in_q1_and_exact_circle_in_q2_q3_q4() {
        let w = WarpOp::circle_square_mix(1.0, 0.0, 0.0);
        // Sample around u = 0.6 (interior ring parallel to perimeter)
        let mut saw_square_right = false;
        let mut saw_square_top = false;
        let mut saw_circle = false;
        for k in 0..200 {
            let v = k as f64 / 200.0;
            let p = w.eval([0.6, v]);
            if p[0] > 0.05 && p[1] > 0.05 {
                // Inside Q1 square: either x == 0.6 or y == 0.6!
                let on_right = (p[0] - 0.6).abs() < 1e-6 && p[1] <= 0.6 + 1e-6;
                let on_top = (p[1] - 0.6).abs() < 1e-6 && p[0] <= 0.6 + 1e-6;
                assert!(on_right || on_top, "Q1 point {p:?} must lie on orthogonal square ring u=0.6");
                saw_square_right |= on_right;
                saw_square_top |= on_top;
            } else if p[0] < -0.05 || p[1] < -0.05 {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                assert!((r - 0.6).abs() < 1e-6, "circle-quadrant point {p:?} must have radius 0.6 (got {r})");
                saw_circle = true;
            }
        }
        assert!(saw_square_right && saw_square_top && saw_circle);
    }

    #[test]
    fn coons_quad_and_curved_tri_match_curved_boundaries_watertight() {
        let bulge = 0.35;
        let top = CurveEdge::Arc { a: [0.0, 1.0], b: [1.0, 1.0], bulge };
        let quad = WarpOp::CoonsQuad {
            bottom: CurveEdge::Line { a: [0.0, 0.0], b: [1.0, 0.0] },
            right: CurveEdge::Line { a: [1.0, 0.0], b: [1.0, 1.0] },
            top: top.clone(),
            left: CurveEdge::Line { a: [0.0, 0.0], b: [0.0, 1.0] },
        };
        for k in 0..=10 {
            let u = k as f64 / 10.0;
            let on_quad = quad.eval([u, 1.0]);
            let on_edge = top.eval(u);
            assert!(geom::dist(on_quad, on_edge) < 1e-9);
        }

        let e0 = CurveEdge::Arc { a: [0.0, 0.0], b: [1.0, 0.0], bulge: -0.3 };
        let e1 = CurveEdge::Arc { a: [1.0, 0.0], b: [0.0, 1.0], bulge: -0.3 };
        let e2 = CurveEdge::Arc { a: [0.0, 1.0], b: [0.0, 0.0], bulge: -0.3 };
        let tri = WarpOp::CurvedTri { e0: e0.clone(), e1: e1.clone(), e2: e2.clone() };
        for k in 0..=10 {
            let t = k as f64 / 10.0;
            assert!(geom::dist(tri.eval([t, 0.0]), e0.eval(t)) < 1e-9);
            assert!(geom::dist(tri.eval([1.0 - t, t]), e1.eval(t)) < 1e-9);
            assert!(geom::dist(tri.eval([0.0, 1.0 - t]), e2.eval(t)) < 1e-9);
        }
    }

    #[test]
    fn interior_warps_fix_entire_tile_boundary_watertight() {
        let sq = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let tri = vec![[0.0, 0.0], [1.0, 0.0], [0.35, 0.9]];
        let ops = [
            WarpOp::Swirl { strength: 2.8, falloff: 0.55, origin: [0.5, 0.5], boundary: sq.clone() },
            WarpOp::Pinch { strength: 1.4, origin: [0.5, 0.5], boundary: sq.clone() },
            WarpOp::Wave { strength: 1.8, freq: 2.0, phase: 0.4, origin: [0.5, 0.5], boundary: sq.clone() },
            WarpOp::Swirl { strength: -2.2, falloff: 0.4, origin: [0.45, 0.3], boundary: tri.clone() },
        ];
        for (idx, op) in ops.iter().enumerate() {
            let poly = if idx < 3 { &sq } else { &tri };
            for e in 0..poly.len() {
                let a = poly[e];
                let b = poly[(e + 1) % poly.len()];
                for k in 0..=20 {
                    let p = geom::lerp(a, b, k as f64 / 20.0);
                    let q = op.eval(p);
                    assert!(
                        geom::dist(p, q) < 1e-10,
                        "op #{idx} perturbed boundary point {p:?} -> {q:?}"
                    );
                }
            }
        }
        // Verify interior actually moves on swirl!
        let moved = ops[0].eval([0.65, 0.5]);
        assert!(geom::dist(moved, [0.65, 0.5]) > 0.05, "swirl interior should rotate");
    }

    #[test]
    fn perimeter_spiral_keeps_outer_square_and_matches_peel_seam() {
        let sq_edges = vec![
            CurveEdge::Line { a: [0.0, 0.0], b: [1.0, 0.0] },
            CurveEdge::Line { a: [1.0, 0.0], b: [1.0, 1.0] },
            CurveEdge::Line { a: [1.0, 1.0], b: [0.0, 1.0] },
            CurveEdge::Line { a: [0.0, 1.0], b: [0.0, 0.0] },
        ];
        let sp = WarpOp::perimeter_spiral(sq_edges, [0.5, 0.5], 0.5, 1.2, 0.6, 0.0);
        // At u = 0, every point lies strictly on the unit square perimeter!
        for k in 0..=40 {
            let v = k as f64 / 40.0;
            let p = sp.eval([0.0, v]);
            let on_edge = p[0].abs() < 1e-9
                || (p[0] - 1.0).abs() < 1e-9
                || p[1].abs() < 1e-9
                || (p[1] - 1.0).abs() < 1e-9;
            assert!(on_edge, "u=0 point {p:?} must lie on exact outer square boundary");
        }
        // Seam between band 0 (u=1) and rightward peeled band 1 (u' = 0 + 1 = 1) matches identically!
        let band0 = WarpChain::from_op(sp.clone());
        let band1 = band0.compose_affine(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        for k in 0..=20 {
            let v = k as f64 / 20.0;
            assert!(geom::dist(band0.eval([1.0, v]), band1.eval([0.0, v])) < 1e-12);
        }
        // Deep rightward peeled core approaches exact center (0.5, 0.5)
        let deep = sp.eval([12.0, 0.3]);
        assert!(geom::dist(deep, [0.5, 0.5]) < 1e-5);
    }

    #[test]
    fn log_polar_square_boundary_curve_maps_exact_onto_unit_square() {
        let r_max = 0.5 * std::f64::consts::SQRT_2;
        let op = WarpOp::LogPolar {
            turns: 0.75,
            growth: -1.4,
            strip_angle: std::f64::consts::TAU,
            radial_offset: r_max.ln(),
            angle_offset: 0.0,
            origin: [0.5, 0.5],
        };
        let clip = ClipShape::Polygon(vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
        let (curve, max_u) = op.boundary_uv_curve_continuous(&clip, 200).expect("boundary curve");
        assert!(curve.len() >= 200);
        assert!(max_u > 0.2);
        for &uv in &curve {
            let p = op.eval(uv);
            let on_sq = p[0].abs() < 1e-6
                || (p[0] - 1.0).abs() < 1e-6
                || p[1].abs() < 1e-6
                || (p[1] - 1.0).abs() < 1e-6;
            assert!(on_sq, "uv {uv:?} -> world {p:?} must lie on exact [0,1]^2 boundary!");
        }
    }

    #[test]
    fn adaptive_tessellation_produces_matching_shared_curved_edge_vertices() {
        let sq = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        // Shared curved cut between left [0..0.5] and right [0.5..1]
        let shared_arc = CurveEdge::Arc { a: [0.5, 0.0], b: [0.5, 1.0], bulge: 0.25 };
        let left_coons = WarpOp::CoonsQuad {
            bottom: CurveEdge::Line { a: [0.0, 0.0], b: [0.5, 0.0] },
            right: shared_arc.clone(),
            top: CurveEdge::Line { a: [0.0, 1.0], b: [0.5, 1.0] },
            left: CurveEdge::Line { a: [0.0, 0.0], b: [0.0, 1.0] },
        };
        let right_coons = WarpOp::CoonsQuad {
            bottom: CurveEdge::Line { a: [0.5, 0.0], b: [1.0, 0.0] },
            right: CurveEdge::Line { a: [1.0, 0.0], b: [1.0, 1.0] },
            top: CurveEdge::Line { a: [0.5, 1.0], b: [1.0, 1.0] },
            left: shared_arc.clone(),
        };
        // Right tile also has a strong boundary-fixing swirl!
        let swirl = WarpOp::Swirl {
            strength: 2.5,
            falloff: 0.5,
            origin: [0.5, 0.5],
            boundary: sq.clone(),
        };
        let left_warp = WarpChain::from_op(left_coons);
        let right_warp = WarpChain::from_op(right_coons).compose_op(&swirl);

        let (mut lv, mut li) = (Vec::new(), Vec::new());
        let (mut rv, mut ri) = (Vec::new(), Vec::new());
        tessellate_warped_polygon_adaptive(&sq, &left_warp, 800.0, 32, &mut lv, &mut li);
        tessellate_warped_polygon_adaptive(&sq, &right_warp, 800.0, 32, &mut rv, &mut ri);

        // Extract boundary vertices along right edge of left tile (u == 1) and left edge of right tile (u == 0)
        let mut left_shared: Vec<[f32; 2]> = lv
            .iter()
            .filter(|v| (v.local_uv[0] - 1.0).abs() < 1e-5)
            .map(|v| v.world_pos)
            .collect();
        let mut right_shared: Vec<[f32; 2]> = rv
            .iter()
            .filter(|v| v.local_uv[0].abs() < 1e-5)
            .map(|v| v.world_pos)
            .collect();
        left_shared.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap());
        right_shared.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap());
        assert_eq!(left_shared.len(), right_shared.len(), "shared edge must have identical vertex counts");
        assert!(left_shared.len() >= 5, "curved edge must be smoothly subdivided");
        for (a, b) in left_shared.iter().zip(right_shared.iter()) {
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            assert!(d < 1e-5, "shared curved edge mismatch: {a:?} vs {b:?}");
        }
    }

    #[test]
    fn warp_chain_invert_roundtrips_swirl_and_log_polar() {
        let sq = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let swirl = WarpChain::from_op(WarpOp::Swirl {
            strength: 1.5,
            falloff: 0.5,
            origin: [0.5, 0.5],
            boundary: sq,
        });
        let pt = [0.62, 0.37];
        let wp = swirl.eval(pt);
        let inv = swirl.invert(wp, [0.0, 0.0, 1.0, 1.0], None).expect("invert swirl");
        assert!(geom::dist(inv, pt) < 1e-5, "expected {pt:?}, got {inv:?}");

        let lp = WarpChain::from_op(WarpOp::LogPolar {
            turns: 1.0,
            growth: 2.0,
            strip_angle: std::f64::consts::TAU,
            radial_offset: -2.0,
            angle_offset: 0.0,
            origin: [0.0, 0.0],
        });
        let pt2 = [0.7, 0.3];
        let wp2 = lp.eval(pt2);
        let inv2 = lp.invert(wp2, [0.0, 0.0, 1.0, 1.0], None).expect("invert log_polar");
        assert!(geom::dist(lp.eval(inv2), wp2) < 1e-5);
    }
}
