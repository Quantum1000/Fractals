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
    let x2 = (2.0 * z[0]).clamp(-30.0, 30.0);
    let y2 = 2.0 * z[1];
    let denom = x2.cosh() + y2.cos();
    if denom.abs() < 1e-18 {
        [z[0].signum(), 0.0]
    } else {
        [x2.sinh() / denom, y2.sin() / denom]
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
    /// Smooth radial vortex swirl around `origin`.
    Swirl {
        strength: f64,
        falloff: f64,
        origin: [f64; 2],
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
            WarpOp::Swirl { strength, falloff, origin } => {
                let dx = p[0] - origin[0];
                let dy = p[1] - origin[1];
                let r2 = dx * dx + dy * dy;
                let inv_f2 = 1.0 / (falloff.abs().max(1e-6)).powi(2);
                let ang = strength * (-r2 * inv_f2).exp();
                let (s, c) = ang.sin_cos();
                [origin[0] + dx * c - dy * s, origin[1] + dx * s + dy * c]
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
        _ => None,
    }
}

/// Output vertex of adaptive curved-patch tessellation ready for GPU upload.
#[derive(Clone, Copy, Debug)]
pub struct WarpedTessVertex {
    pub world_pos: [f32; 2],
    pub local_uv: [f32; 2],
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
}
