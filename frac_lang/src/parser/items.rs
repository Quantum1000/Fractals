//! Declaration parsing: `tile`, `partition`, `fn`, `pattern` and their bodies.

use crate::ast::*;
use crate::lexer::Token;
use super::{Parser, parse_symmetry_group_str};

impl Parser {
    // -----------------------------------------------------------------------
    // Tile declaration:
    //   tile <name> {
    //     sides <n>
    //     canonical <point> ...
    //     [symmetry <group>]
    //   }
    // -----------------------------------------------------------------------

    pub(super) fn parse_tile_decl(&mut self) -> TileDecl {
        self.expect(&Token::KwTile);
        let name = self.expect_tile_ref();
        self.expect(&Token::LBrace);

        let mut sides: Option<Spanned<u32>> = None;
        let mut canonical: Vec<Spanned<Point>> = Vec::new();
        let mut canonical_exprs: Vec<Option<GeomPoint>> = Vec::new();
        let mut edge_curves: Vec<Spanned<TileEdgeCurve>> = Vec::new();
        let mut circle: Option<Spanned<TileCircle>> = None;
        let mut warp: Option<Spanned<WarpCall>> = None;
        let mut symmetry: Option<Spanned<SymmetryGroup>> = None;

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            match self.peek().node.clone() {
                Token::Ident(ref s) if s == "sides" => {
                    let start = self.current_span().start;
                    self.advance();
                    let n = self.expect_u32();
                    sides = Some(Spanned::new(n, Span { start, end: self.current_span().start }));
                }
                Token::Ident(ref s) if s == "circle" => {
                    let start = self.current_span().start;
                    self.advance();
                    let mut center = Point { x: 0.5, y: 0.5 };
                    let mut radius = 0.5_f64;
                    let mut saw_center = false;
                    if self.at(&Token::LParen) {
                        let (pt, _) = self.parse_point_or_geom_expr();
                        center = pt.node;
                        saw_center = true;
                    }
                    if matches!(self.peek().node, Token::Ident(ref r) if r == "radius" || r == "r") {
                        self.advance();
                        radius = self.parse_number_f64().abs().max(1e-4);
                        if !saw_center {
                            center = Point { x: 0.0, y: 0.0 };
                        }
                    } else if matches!(self.peek().node, Token::Float(_) | Token::Int(_)) {
                        radius = self.parse_number_f64().abs().max(1e-4);
                        if !saw_center {
                            center = Point { x: 0.0, y: 0.0 };
                        }
                    }
                    let end = self.current_span().start;
                    let sp = Span { start, end };
                    circle = Some(Spanned::new(TileCircle { center, radius }, sp));
                    // Synthesize exact 4-arc CCW circle representation for downstream geometry & topology
                    let q_bulge = 2.0_f64.sqrt() - 1.0;
                    if sides.is_none() {
                        sides = Some(Spanned::new(4, sp));
                    }
                    if canonical.is_empty() {
                        let pts = [
                            Point { x: center.x + radius, y: center.y },
                            Point { x: center.x, y: center.y + radius },
                            Point { x: center.x - radius, y: center.y },
                            Point { x: center.x, y: center.y - radius },
                        ];
                        for p in pts {
                            canonical.push(Spanned::new(p, sp));
                            canonical_exprs.push(None);
                        }
                    }
                    if edge_curves.is_empty() {
                        for i in 0..4u32 {
                            edge_curves.push(Spanned::new(
                                TileEdgeCurve {
                                    edge_index: Spanned::new(i, sp),
                                    curve: EdgeCurve::Arc { bulge: q_bulge, bulge_expr: None },
                                },
                                sp,
                            ));
                        }
                    }
                    if symmetry.is_none() {
                        symmetry = Some(Spanned::new(SymmetryGroup::Dihedral(4), sp));
                    }
                }
                Token::Ident(ref s) if s == "canonical" => {
                    self.advance();
                    while self.starts_canonical_point() {
                        let (pt, expr) = self.parse_point_or_geom_expr();
                        canonical.push(pt);
                        canonical_exprs.push(expr);
                    }
                }
                Token::KwEdge => {
                    let start = self.current_span().start;
                    self.advance();
                    let idx_start = self.current_span().start;
                    let idx = self.expect_u32();
                    let idx_end = self.current_span().start;
                    let curve = self.parse_optional_edge_curve();
                    let end = self.current_span().start;
                    edge_curves.push(Spanned::new(
                        TileEdgeCurve {
                            edge_index: Spanned::new(idx, Span { start: idx_start, end: idx_end }),
                            curve,
                        },
                        Span { start, end },
                    ));
                }
                Token::Ident(ref s) if s == "warp" => {
                    warp = Some(self.parse_warp_call());
                }
                Token::Ident(ref s) if s == "symmetry" => {
                    let start = self.current_span().start;
                    self.advance();
                    let g = self.parse_symmetry_group();
                    symmetry = Some(Spanned::new(g, Span { start, end: self.current_span().start }));
                }
                _ => {
                    let span = self.current_span();
                    self.error(format!("unexpected token in tile block: {}", self.peek().node.describe()), span);
                    self.advance();
                }
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);

        let sides = sides.unwrap_or_else(|| {
            let span = self.current_span();
            self.error("tile block missing `sides`", span);
            Spanned::new(0, span)
        });

        let has_any_expr = canonical_exprs.iter().any(|e| e.is_some());
        if !has_any_expr {
            canonical_exprs.clear();
        }

        TileDecl { name, sides, canonical, canonical_exprs, edge_curves, circle, warp, symmetry }
    }

    fn starts_canonical_point(&self) -> bool {
        match &self.peek().node {
            Token::LParen => true,
            Token::Ident(s) if s != "sides" && s != "symmetry" && s != "canonical" && s != "warp" => true,
            _ => false,
        }
    }

    /// Parse an optional curve modifier: `arc <geom_scalar>` or `bezier <geom_point> <geom_point>`.
    fn parse_optional_edge_curve(&mut self) -> EdgeCurve {
        match self.peek().node.clone() {
            Token::Ident(ref s) if s == "arc" => {
                self.advance();
                let gs = self.parse_geom_scalar();
                if let Some(val) = geom_scalar_as_literal(&gs) {
                    EdgeCurve::Arc { bulge: val, bulge_expr: None }
                } else {
                    EdgeCurve::Arc { bulge: 0.0, bulge_expr: Some(gs) }
                }
            }
            Token::Ident(ref s) if s == "bezier" => {
                self.advance();
                let (p1, e1) = self.parse_point_or_geom_expr();
                let (p2, e2) = self.parse_point_or_geom_expr();
                EdgeCurve::Bezier {
                    c1: p1.node,
                    c2: p2.node,
                    c1_expr: e1,
                    c2_expr: e2,
                }
            }
            _ => EdgeCurve::Line,
        }
    }

    /// Parse `warp <kind>(<args...>)`.
    fn parse_warp_call(&mut self) -> Spanned<WarpCall> {
        let start = self.current_span().start;
        self.advance(); // consume `warp`
        let kind = self.expect_ident();
        let args = if self.at(&Token::LParen) {
            self.parse_call_args()
        } else {
            Vec::new()
        };
        self.eat(&Token::Semicolon);
        let end = self.current_span().start;
        Spanned::new(WarpCall { kind, args }, Span { start, end })
    }

    pub(super) fn expect_u32(&mut self) -> u32 {
        match self.peek().node.clone() {
            Token::Int(n) => { self.advance(); n as u32 }
            _ => {
                let span = self.current_span();
                self.error(format!("expected integer, found {}", self.peek().node.describe()), span);
                0
            }
        }
    }

    /// Parse a point literal `(x, y)` or symbolic geometry expression (e.g. `lerp(v0, v1, 1/phi)`).
    /// Plain numeric `(x, y)` returns `(Spanned<Point>, None)` for fast-path backwards compatibility.
    pub(super) fn parse_point_or_geom_expr(&mut self) -> (Spanned<Point>, Option<GeomPoint>) {
        let start = self.current_span().start;
        let gp = self.parse_geom_point();
        let end = self.current_span().start;
        if let GeomPoint::Coords(ref ex, ref ey) = gp {
            if let (Some(x), Some(y)) = (geom_scalar_as_literal(ex), geom_scalar_as_literal(ey)) {
                return (Spanned::new(Point { x, y }, Span { start, end }), None);
            }
        }
        (Spanned::new(Point { x: 0.0, y: 0.0 }, Span { start, end }), Some(gp))
    }

    pub(super) fn parse_geom_point(&mut self) -> GeomPoint {
        let mut lhs = self.parse_geom_point_primary();
        loop {
            if self.eat(&Token::Plus) {
                let rhs = self.parse_geom_point_primary();
                lhs = GeomPoint::Add(Box::new(lhs), Box::new(rhs));
            } else if self.at(&Token::Minus) {
                // Only treat `-` as point subtraction when followed by a point starter (not `--`!)
                self.advance();
                let rhs = self.parse_geom_point_primary();
                lhs = GeomPoint::Sub(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_geom_segment(&mut self) -> (GeomPoint, GeomPoint) {
        let a = self.parse_geom_point();
        self.expect(&Token::DashDash);
        let b = self.parse_geom_point();
        (a, b)
    }

    fn parse_geom_sign_arg(&mut self) -> i8 {
        if self.eat(&Token::Plus) {
            if let Token::Int(n) = self.peek().node {
                self.advance();
                if n == 0 { return 1; }
            }
            return 1;
        }
        if self.eat(&Token::Minus) {
            if let Token::Int(_) = self.peek().node {
                self.advance();
            }
            return -1;
        }
        if let Token::Int(n) = self.peek().node {
            self.advance();
            return if n == 0 { -1 } else { 1 };
        }
        1
    }

    fn parse_geom_point_primary(&mut self) -> GeomPoint {
        match self.peek().node.clone() {
            Token::LParen => {
                self.advance();
                let ex = self.parse_geom_scalar();
                self.expect(&Token::Comma);
                let ey = self.parse_geom_scalar();
                self.expect(&Token::RParen);
                GeomPoint::Coords(Box::new(ex), Box::new(ey))
            }
            Token::KwChild => {
                // Cross-partition child vertex ref: `child.<idx_or_name>.<vert>`
                self.advance();
                self.expect(&Token::Dot);
                let child = self.expect_ident_or_u32_string();
                self.expect(&Token::Dot);
                let vertex = self.expect_ident_string();
                GeomPoint::Ref(GeomVertRef::Child { child, vertex })
            }
            Token::Ident(name) => {
                // Cross-partition `parent.<vert>` or `sibling.<idx_or_name>.<vert>`
                if name == "parent" && self.peek2().node == Token::Dot {
                    self.advance();
                    self.advance();
                    let vertex = self.expect_ident_string();
                    return GeomPoint::Ref(GeomVertRef::Parent(vertex));
                }
                if name == "sibling" && self.peek2().node == Token::Dot {
                    self.advance();
                    self.advance();
                    let sibling = self.expect_ident_or_u32_string();
                    self.expect(&Token::Dot);
                    let vertex = self.expect_ident_string();
                    return GeomPoint::Ref(GeomVertRef::Sibling { sibling, vertex });
                }

                // Geometry constructor call: `lerp(...)`, `mid(...)`, `foot(...)`, `intersect(...)`,
                // `parallel(...)`, `offset(...)`, `circle_hit(...)`, `circle_line(...)`, `rot(...)`
                if self.peek2().node == Token::LParen {
                    self.advance(); // ident
                    self.advance(); // '('
                    let gp = match name.as_str() {
                        "lerp" => {
                            let a = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let b = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let t = self.parse_geom_scalar();
                            GeomPoint::Lerp { a: Box::new(a), b: Box::new(b), t: Box::new(t) }
                        }
                        "mid" => {
                            let a = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let b = self.parse_geom_point();
                            GeomPoint::Mid(Box::new(a), Box::new(b))
                        }
                        "foot" => {
                            let p = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let (a, b) = self.parse_geom_segment();
                            GeomPoint::Foot { p: Box::new(p), a: Box::new(a), b: Box::new(b) }
                        }
                        "intersect" => {
                            let (a, b) = self.parse_geom_segment();
                            self.expect(&Token::Comma);
                            let (c, d) = self.parse_geom_segment();
                            GeomPoint::Intersect {
                                a: Box::new(a),
                                b: Box::new(b),
                                c: Box::new(c),
                                d: Box::new(d),
                            }
                        }
                        "parallel" => {
                            let p = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let (a, b) = self.parse_geom_segment();
                            self.expect(&Token::Comma);
                            let (e0, e1) = self.parse_geom_segment();
                            GeomPoint::Parallel {
                                p: Box::new(p),
                                a: Box::new(a),
                                b: Box::new(b),
                                e0: Box::new(e0),
                                e1: Box::new(e1),
                            }
                        }
                        "offset" => {
                            let p = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let (a, b) = self.parse_geom_segment();
                            self.expect(&Token::Comma);
                            let d = self.parse_geom_scalar();
                            GeomPoint::Offset {
                                p: Box::new(p),
                                a: Box::new(a),
                                b: Box::new(b),
                                d: Box::new(d),
                            }
                        }
                        "circle_hit" => {
                            let c1 = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let r1 = self.parse_geom_scalar();
                            self.expect(&Token::Comma);
                            let c2 = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let r2 = self.parse_geom_scalar();
                            let sign = if self.eat(&Token::Comma) {
                                self.parse_geom_sign_arg()
                            } else {
                                1
                            };
                            GeomPoint::CircleHit {
                                c1: Box::new(c1),
                                r1: Box::new(r1),
                                c2: Box::new(c2),
                                r2: Box::new(r2),
                                sign,
                            }
                        }
                        "circle_line" => {
                            let c = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let r = self.parse_geom_scalar();
                            self.expect(&Token::Comma);
                            let (a, b) = self.parse_geom_segment();
                            let sign = if self.eat(&Token::Comma) {
                                self.parse_geom_sign_arg()
                            } else {
                                1
                            };
                            GeomPoint::CircleLine {
                                c: Box::new(c),
                                r: Box::new(r),
                                a: Box::new(a),
                                b: Box::new(b),
                                sign,
                            }
                        }
                        "rot" => {
                            let p = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let origin = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let angle = self.parse_geom_scalar();
                            GeomPoint::Rot {
                                p: Box::new(p),
                                origin: Box::new(origin),
                                angle: Box::new(angle),
                            }
                        }
                        _ => {
                            let span = self.current_span();
                            self.error(format!("unknown geometry constructor `{name}`"), span);
                            GeomPoint::Coords(Box::new(GeomScalar::Number(0.0)), Box::new(GeomScalar::Number(0.0)))
                        }
                    };
                    self.expect(&Token::RParen);
                    return gp;
                }

                // Local vertex reference (`v0`, `a`, `mid`, ...)
                self.advance();
                GeomPoint::Ref(GeomVertRef::Local(name))
            }
            _ => {
                let span = self.current_span();
                self.error(format!("expected point or geometry expression, found {}", self.peek().node.describe()), span);
                GeomPoint::Coords(Box::new(GeomScalar::Number(0.0)), Box::new(GeomScalar::Number(0.0)))
            }
        }
    }

    pub(super) fn parse_geom_scalar(&mut self) -> GeomScalar {
        let mut lhs = self.parse_geom_scalar_mul();
        loop {
            if self.eat(&Token::Plus) {
                let rhs = self.parse_geom_scalar_mul();
                lhs = GeomScalar::BinOp { op: GeomBinOp::Add, lhs: Box::new(lhs), rhs: Box::new(rhs) };
            } else if self.eat(&Token::Minus) {
                let rhs = self.parse_geom_scalar_mul();
                lhs = GeomScalar::BinOp { op: GeomBinOp::Sub, lhs: Box::new(lhs), rhs: Box::new(rhs) };
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_geom_scalar_mul(&mut self) -> GeomScalar {
        let mut lhs = self.parse_geom_scalar_unary();
        loop {
            if self.eat(&Token::Star) {
                let rhs = self.parse_geom_scalar_unary();
                lhs = GeomScalar::BinOp { op: GeomBinOp::Mul, lhs: Box::new(lhs), rhs: Box::new(rhs) };
            } else if self.eat(&Token::Slash) {
                let rhs = self.parse_geom_scalar_unary();
                lhs = GeomScalar::BinOp { op: GeomBinOp::Div, lhs: Box::new(lhs), rhs: Box::new(rhs) };
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_geom_scalar_unary(&mut self) -> GeomScalar {
        if self.eat(&Token::Minus) {
            let inner = self.parse_geom_scalar_unary();
            return GeomScalar::Neg(Box::new(inner));
        }
        if self.eat(&Token::Plus) {
            return self.parse_geom_scalar_unary();
        }
        match self.peek().node.clone() {
            Token::Float(f) => {
                self.advance();
                GeomScalar::Number(f)
            }
            Token::Int(n) => {
                self.advance();
                GeomScalar::Number(n as f64)
            }
            Token::LParen => {
                self.advance();
                let inner = self.parse_geom_scalar();
                self.expect(&Token::RParen);
                inner
            }
            Token::Ident(name) => {
                if self.peek2().node == Token::LParen {
                    self.advance(); // ident
                    self.advance(); // '('
                    let res = match name.as_str() {
                        "dist" => {
                            let a = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let b = self.parse_geom_point();
                            GeomScalar::Dist(Box::new(a), Box::new(b))
                        }
                        "angle" => {
                            let a = self.parse_geom_point();
                            self.expect(&Token::Comma);
                            let b = self.parse_geom_point();
                            GeomScalar::Angle(Box::new(a), Box::new(b))
                        }
                        "x" => {
                            let p = self.parse_geom_point();
                            GeomScalar::CoordX(Box::new(p))
                        }
                        "y" => {
                            let p = self.parse_geom_point();
                            GeomScalar::CoordY(Box::new(p))
                        }
                        _ => {
                            let mut args = Vec::new();
                            if !self.at(&Token::RParen) {
                                args.push(self.parse_geom_scalar());
                                while self.eat(&Token::Comma) {
                                    args.push(self.parse_geom_scalar());
                                }
                            }
                            GeomScalar::Call { func: name, args }
                        }
                    };
                    self.expect(&Token::RParen);
                    res
                } else {
                    self.advance();
                    GeomScalar::Ident(name)
                }
            }
            _ => {
                let span = self.current_span();
                self.error(format!("expected numeric or geometry scalar expression, found {}", self.peek().node.describe()), span);
                GeomScalar::Number(0.0)
            }
        }
    }

    fn expect_ident_or_u32_string(&mut self) -> String {
        match self.peek().node.clone() {
            Token::Ident(s) => { self.advance(); s }
            Token::Int(n) => { self.advance(); n.to_string() }
            _ => {
                let span = self.current_span();
                self.error(format!("expected identifier or child index, found {}", self.peek().node.describe()), span);
                String::new()
            }
        }
    }

    fn expect_ident_string(&mut self) -> String {
        match self.peek().node.clone() {
            Token::Ident(s) => { self.advance(); s }
            _ => {
                let span = self.current_span();
                self.error(format!("expected identifier, found {}", self.peek().node.describe()), span);
                String::new()
            }
        }
    }

    pub(super) fn parse_number_f64(&mut self) -> f64 {
        match self.peek().node.clone() {
            Token::Float(f) => { self.advance(); f }
            Token::Int(n)   => { self.advance(); n as f64 }
            Token::Minus    => {
                self.advance();
                -self.parse_number_f64()
            }
            _ => {
                let span = self.current_span();
                self.error(format!("expected number, found {}", self.peek().node.describe()), span);
                0.0
            }
        }
    }

    fn parse_symmetry_group(&mut self) -> SymmetryGroup {
        match self.peek().node.clone() {
            Token::Ident(s) => {
                self.advance();
                parse_symmetry_group_str(&s).unwrap_or_else(|| {
                    let span = self.current_span();
                    self.error(format!("unknown symmetry group `{s}`; expected `trivial`, `cn`, or `dn`"), span);
                    SymmetryGroup::Trivial
                })
            }
            _ => {
                let span = self.current_span();
                self.error(format!("expected symmetry group, found {}", self.peek().node.describe()), span);
                SymmetryGroup::Trivial
            }
        }
    }

    // -----------------------------------------------------------------------
    // Partition declaration:
    //   partition <tile>.<name> {
    //     edge <name> = <point>
    //     interior <name> = <point>
    //     cut <vertex> -- <vertex>
    //     child <n> = <name>
    //   }
    // -----------------------------------------------------------------------

    pub(super) fn parse_partition_decl(&mut self) -> PartitionDecl {
        self.expect(&Token::KwPartition);
        let tile = self.expect_tile_ref();
        self.expect(&Token::Dot);

        // Distinguish `tile.name { }` from `tile.class.name { }` (§3.4).
        let tile_is_class = if matches!(self.peek().node, Token::Ident(ref s) if s == "class")
            && matches!(self.peek2().node, Token::Dot)
        {
            self.advance(); // consume 'class'
            self.advance(); // consume '.'
            true
        } else {
            false
        };

        let name = self.expect_partition_ref();
        self.expect(&Token::LBrace);

        let mut vertices = Vec::new();
        let mut guides = Vec::new();
        let mut cuts = Vec::new();
        let mut child_names = Vec::new();
        let mut peels = Vec::new();

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            match self.peek().node.clone() {
                Token::KwEdge | Token::KwInterior => {
                    let start = self.current_span().start;
                    let kind = if self.peek().node == Token::KwEdge {
                        self.advance(); VertexKind::Edge
                    } else {
                        self.advance(); VertexKind::Interior
                    };
                    let vname = self.expect_vertex_ref();
                    self.expect(&Token::Equals);
                    let (pos, expr) = self.parse_point_or_geom_expr();
                    let end = self.current_span().start;
                    vertices.push(Spanned::new(PartitionVertex { kind, name: vname, pos, expr }, Span { start, end }));
                }
                Token::Ident(ref s) if s == "aux" => {
                    let start = self.current_span().start;
                    self.advance();
                    let vname = self.expect_vertex_ref();
                    self.expect(&Token::Equals);
                    let (pos, expr) = self.parse_point_or_geom_expr();
                    let end = self.current_span().start;
                    vertices.push(Spanned::new(
                        PartitionVertex { kind: VertexKind::Aux, name: vname, pos, expr },
                        Span { start, end },
                    ));
                }
                Token::Ident(ref s) if s == "guide" => {
                    let start = self.current_span().start;
                    self.advance();
                    let from = self.expect_vertex_ref();
                    self.expect(&Token::DashDash);
                    let to = self.expect_vertex_ref();
                    let curve = self.parse_optional_edge_curve();
                    let end = self.current_span().start;
                    guides.push(Spanned::new(Cut { from, to, curve }, Span { start, end }));
                }
                Token::KwCut => {
                    let start = self.current_span().start;
                    self.advance();
                    let from = self.expect_vertex_ref();
                    self.expect(&Token::DashDash);
                    let to = self.expect_vertex_ref();
                    let curve = self.parse_optional_edge_curve();
                    let end = self.current_span().start;
                    cuts.push(Spanned::new(Cut { from, to, curve }, Span { start, end }));
                }
                Token::Ident(ref s) if s == "peel" => {
                    // peel (dx, dy) [as name] [: tile]
                    let start = self.current_span().start;
                    self.advance();
                    let (shift, _) = self.parse_point_or_geom_expr();
                    let pname = if self.eat(&Token::KwAs) {
                        Some(self.expect_child_name_ref())
                    } else {
                        None
                    };
                    let ptile = if self.eat(&Token::Colon) {
                        Some(self.expect_tile_ref())
                    } else {
                        None
                    };
                    let end = self.current_span().start;
                    peels.push(Spanned::new(
                        PeelDecl { shift, name: pname, tile: ptile },
                        Span { start, end },
                    ));
                }
                Token::KwChild => {
                    // §4.6 forms:
                    //   child N = name
                    //   child N = name : tile
                    //   child N : tile
                    let start = self.current_span().start;
                    self.advance();
                    let index = self.expect_u32();
                    let index_span = Span { start, end: self.current_span().start };

                    let (cname, tile_override) = if self.eat(&Token::Equals) {
                        // child N = name [: tile]
                        let nm = self.expect_child_name_ref();
                        let tile_ov = if self.eat(&Token::Colon) {
                            Some(self.expect_tile_ref())
                        } else {
                            None
                        };
                        (Some(nm), tile_ov)
                    } else if self.eat(&Token::Colon) {
                        // child N : tile  (no name)
                        (None, Some(self.expect_tile_ref()))
                    } else {
                        let span = self.current_span();
                        self.error(
                            format!("expected `=` or `:` after child index, found {}", self.peek().node.describe()),
                            span,
                        );
                        (None, None)
                    };

                    let end = self.current_span().start;
                    child_names.push(Spanned::new(
                        ChildName { index: Spanned::new(index, index_span), name: cname, tile_override },
                        Span { start, end },
                    ));
                }
                _ => {
                    let span = self.current_span();
                    self.error(format!("unexpected token in partition block: {}", self.peek().node.describe()), span);
                    self.advance();
                }
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);
        PartitionDecl { tile, tile_is_class, name, vertices, guides, cuts, child_names, peels }
    }

    // -----------------------------------------------------------------------
    // Type expressions (v2):
    //   float [(lo..hi)] | bool | vec2 | vec3 | vec4 | color | perm
    //   | group_elem [(d4)] | tile_ref | list(T) | StructName
    //   followed by optional `?`
    // -----------------------------------------------------------------------

    pub(super) fn parse_type_expr(&mut self) -> Spanned<TypeExpr> {
        let start = self.current_span().start;
        let kind = match self.peek().node.clone() {
            Token::KwColor => {
                self.advance();
                TypeExprKind::Color
            }
            Token::KwPerm => {
                self.advance();
                TypeExprKind::Perm
            }
            Token::Ident(ref s) if s == "float" => {
                self.advance();
                let range = if self.eat(&Token::LParen) {
                    let lo = self.parse_number_f64();
                    self.expect(&Token::DotDot);
                    let hi = self.parse_number_f64();
                    self.expect(&Token::RParen);
                    Some((lo, hi))
                } else {
                    None
                };
                TypeExprKind::Float { range }
            }
            Token::Ident(ref s) if s == "bool" => { self.advance(); TypeExprKind::Bool }
            Token::Ident(ref s) if s == "vec2" => { self.advance(); TypeExprKind::Vec2 }
            Token::Ident(ref s) if s == "vec3" => { self.advance(); TypeExprKind::Vec3 }
            Token::Ident(ref s) if s == "vec4" => { self.advance(); TypeExprKind::Vec4 }
            Token::Ident(ref s) if s == "tile_ref" => { self.advance(); TypeExprKind::TileRef }
            Token::Ident(ref s) if s == "group_elem" => {
                self.advance();
                let g = if self.eat(&Token::LParen) {
                    let grp = self.parse_symmetry_group();
                    self.expect(&Token::RParen);
                    Some(grp)
                } else {
                    None
                };
                TypeExprKind::GroupElem(g)
            }
            Token::Ident(ref s) if s == "list" => {
                self.advance();
                self.expect(&Token::LParen);
                let inner = self.parse_type_expr();
                self.expect(&Token::RParen);
                TypeExprKind::List(Box::new(inner.node))
            }
            Token::Ident(s) => {
                self.advance();
                TypeExprKind::Named(s)
            }
            _ => {
                let span = self.current_span();
                self.error(format!("expected type name, found {}", self.peek().node.describe()), span);
                if !self.at(&Token::Eof) && !self.at(&Token::RBrace) && !self.at(&Token::RParen) {
                    self.advance();
                }
                TypeExprKind::Float { range: None }
            }
        };
        let nullable = self.eat(&Token::Question);
        let end = self.current_span().start;
        Spanned::new(TypeExpr { kind, nullable }, Span { start, end })
    }

    // name [: Type] [= expr]
    fn parse_field_decl(&mut self) -> Spanned<FieldDecl> {
        let start = self.current_span().start;
        let name = self.expect_var_ref();
        let ty = if self.eat(&Token::Colon) {
            Some(self.parse_type_expr())
        } else {
            None
        };
        let default = if self.eat(&Token::Equals) {
            Some(self.parse_expr())
        } else {
            None
        };
        let end = self.current_span().start;
        Spanned::new(FieldDecl { name, ty, default }, Span { start, end })
    }

    // params { <field_decl> ... }
    fn parse_params_block(&mut self) -> ParamsBlock {
        self.expect(&Token::LBrace);
        let mut params = Vec::new();
        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            while self.eat(&Token::Semicolon) {}
            if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
            params.push(self.parse_field_decl());
            self.eat(&Token::Semicolon);
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);
        ParamsBlock { params }
    }

    // [mut] fn <name>(<param>, ...) [-> <Type>] { <body> }
    fn parse_method_decl(&mut self) -> Spanned<MethodDecl> {
        let start = self.current_span().start;
        let is_mut = self.eat(&Token::KwMut);
        self.expect(&Token::KwFn);
        let name = self.expect_func_ref();
        self.expect(&Token::LParen);
        let mut params = Vec::new();
        while !self.at(&Token::RParen) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            params.push(self.parse_field_decl());
            if !self.eat(&Token::Comma) { break; }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RParen);
        let return_ty = if self.eat(&Token::Arrow) {
            Some(self.parse_type_expr())
        } else {
            None
        };
        let body = if is_mut {
            MethodBody::Stmts(self.parse_stmt_block())
        } else {
            MethodBody::Expr(self.parse_expr_block())
        };
        let end = self.current_span().start;
        Spanned::new(MethodDecl { is_mut, name, params, return_ty, body }, Span { start, end })
    }

    // -----------------------------------------------------------------------
    // Struct declaration (v2):
    //   struct <Name> {
    //     <field>: <Type> [= <expr>]
    //     [mut] fn <name>(...) [-> <Type>] { ... }
    //   }
    // -----------------------------------------------------------------------

    pub(super) fn parse_struct_decl(&mut self) -> StructDecl {
        self.expect(&Token::KwStruct);
        let name = self.expect_type_ref();
        self.expect(&Token::LBrace);

        let mut fields = Vec::new();
        let mut methods = Vec::new();

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            while self.eat(&Token::Semicolon) {}
            if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
            match self.peek().node {
                Token::KwFn | Token::KwMut => {
                    methods.push(self.parse_method_decl());
                }
                Token::Ident(_) => {
                    fields.push(self.parse_field_decl());
                    self.eat(&Token::Semicolon);
                }
                _ => {
                    let span = self.current_span();
                    self.error(format!("unexpected token in struct block: {}", self.peek().node.describe()), span);
                    self.advance();
                }
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);
        StructDecl { name, fields, methods }
    }

    // -----------------------------------------------------------------------
    // Scheme declaration (v2):
    //   scheme <Name> {
    //     [params { ... }]
    //     [state { ... }]
    //     [on_split { ... }]
    //     [mut] fn <name>(...) ...
    //     [shade { ... }]
    //   }
    // -----------------------------------------------------------------------

    pub(super) fn parse_scheme_decl(&mut self) -> SchemeDecl {
        self.expect(&Token::KwScheme);
        let name = self.expect_type_ref();
        self.expect(&Token::LBrace);

        let mut params = None;
        let mut state = None;
        let mut on_split = None;
        let mut methods = Vec::new();
        let mut shade = None;

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            while self.eat(&Token::Semicolon) {}
            if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
            match self.peek().node {
                Token::KwParams => {
                    let start = self.current_span().start;
                    self.advance();
                    let block = self.parse_params_block();
                    let end = self.current_span().start;
                    params = Some(Spanned::new(block, Span { start, end }));
                }
                Token::KwState => {
                    let start = self.current_span().start;
                    self.advance();
                    let block = self.parse_state_block();
                    let end = self.current_span().start;
                    state = Some(Spanned::new(block, Span { start, end }));
                }
                Token::KwOnSplit => {
                    let start = self.current_span().start;
                    self.advance();
                    let stmts = self.parse_stmt_block();
                    let end = self.current_span().start;
                    on_split = Some(Spanned::new(stmts, Span { start, end }));
                }
                Token::KwFn | Token::KwMut => {
                    methods.push(self.parse_method_decl());
                }
                Token::KwShade => {
                    self.advance();
                    shade = Some(self.parse_expr_block());
                }
                _ => {
                    let span = self.current_span();
                    self.error(format!("unexpected token in scheme block: {}", self.peek().node.describe()), span);
                    self.advance();
                }
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);
        SchemeDecl { name, params, state, on_split, methods, shade }
    }

    // -----------------------------------------------------------------------
    // Statements (v2)
    // -----------------------------------------------------------------------

    fn parse_stmt_block(&mut self) -> Vec<Spanned<Stmt>> {
        self.expect(&Token::LBrace);
        let mut stmts = Vec::new();
        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            while self.eat(&Token::Semicolon) {}
            if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
            stmts.push(self.parse_stmt());
            self.eat(&Token::Semicolon);
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);
        stmts
    }

    fn parse_stmt(&mut self) -> Spanned<Stmt> {
        let start = self.current_span().start;
        match self.peek().node.clone() {
            Token::KwLet => {
                self.advance();
                let name = self.expect_var_ref();
                self.expect(&Token::Equals);
                let value = self.parse_expr();
                let end = self.current_span().start;
                Spanned::new(Stmt::Let(LetBinding { name, value }), Span { start, end })
            }
            Token::KwIf => {
                self.advance();
                let condition = self.parse_expr_no_struct();
                let then_stmts = self.parse_stmt_block();
                let else_stmts = if self.eat(&Token::KwElse) {
                    if self.at(&Token::KwIf) {
                        vec![self.parse_stmt()]
                    } else {
                        self.parse_stmt_block()
                    }
                } else {
                    Vec::new()
                };
                let end = self.current_span().start;
                Spanned::new(Stmt::If { condition, then_stmts, else_stmts }, Span { start, end })
            }
            Token::Ident(_) => self.parse_ident_stmt(),
            _ => {
                let span = self.current_span();
                self.error(format!("expected statement, found {}", self.peek().node.describe()), span);
                if !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
                    self.advance();
                }
                Spanned::new(
                    Stmt::Assign {
                        target: Spanned::new(LValue { base: VarRef(Spanned::new(String::new(), span)), fields: Vec::new() }, span),
                        value: Spanned::new(Expr::None, span),
                    },
                    span,
                )
            }
        }
    }

    /// Parse `a[.b...] = expr` or `[a[.b...].]method(args...)`.
    fn parse_ident_stmt(&mut self) -> Spanned<Stmt> {
        let start = self.current_span().start;
        let first = self.expect_ident();
        let mut segments = vec![first];
        while self.eat(&Token::Dot) {
            segments.push(self.expect_ident());
        }
        if self.at(&Token::LParen) {
            let method_ident = segments.pop().expect("segments non-empty");
            let receiver = if segments.is_empty() {
                None
            } else {
                let recv_end = segments.last().unwrap().span.end;
                let base = VarRef(segments.remove(0));
                Some(Spanned::new(LValue { base, fields: segments }, Span { start, end: recv_end }))
            };
            let args = self.parse_call_args();
            let end = self.current_span().start;
            Spanned::new(
                Stmt::Call { receiver, method: FuncRef(method_ident), args },
                Span { start, end },
            )
        } else {
            let lval_end = segments.last().unwrap().span.end;
            let base = VarRef(segments.remove(0));
            let target = Spanned::new(LValue { base, fields: segments }, Span { start, end: lval_end });
            self.expect(&Token::Equals);
            let value = self.parse_expr();
            let end = self.current_span().start;
            Spanned::new(Stmt::Assign { target, value }, Span { start, end })
        }
    }

    // -----------------------------------------------------------------------
    // Function declaration:
    //   fn <name>(<param> [: <Type>] [= <expr>], ...) [-> <Type>] { <expr> }
    // -----------------------------------------------------------------------

    pub(super) fn parse_function_decl(&mut self) -> FunctionDecl {
        self.expect(&Token::KwFn);
        let name = self.expect_func_ref();
        self.expect(&Token::LParen);
        let mut params = Vec::new();
        while !self.at(&Token::RParen) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            params.push(self.parse_field_decl());
            if !self.eat(&Token::Comma) {
                break;
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RParen);
        let return_ty = if self.eat(&Token::Arrow) {
            Some(self.parse_type_expr())
        } else {
            None
        };
        let body = self.parse_expr_block();
        FunctionDecl { name, params, return_ty, body }
    }

    // -----------------------------------------------------------------------
    // Pattern declaration:
    //   pattern {
    //     root <tile>
    //     [params { ... }]
    //     [use <Scheme> [as <alias>] [{ <param> = <expr> ... }]]
    //     [state { ... }]
    //     color ( <expr>, <expr>, <expr>, <expr> ) | shade <alias> | shade { ... }
    //     rule <tile> { ... }  |  rule <tile> -> <tile>.<part> { ... }
    //   }
    // -----------------------------------------------------------------------

    pub(super) fn parse_pattern_decl(&mut self) -> PatternDecl {
        self.expect(&Token::KwPattern);
        self.expect(&Token::LBrace);

        let mut root: Option<TileRef> = None;
        let mut warp: Option<Spanned<WarpCall>> = None;
        let mut params: Option<Spanned<ParamsBlock>> = None;
        let mut uses: Vec<Spanned<SchemeUse>> = Vec::new();
        let mut state: Option<Spanned<StateBlock>> = None;
        let mut shade: Option<Spanned<ShadeSpec>> = None;
        let mut rules = Vec::new();

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            while self.eat(&Token::Semicolon) {}
            if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
            match self.peek().node.clone() {
                Token::KwRoot => {
                    self.advance();
                    root = Some(self.expect_tile_ref());
                }
                Token::Ident(ref s) if s == "warp" => {
                    warp = Some(self.parse_warp_call());
                }
                Token::KwParams => {
                    let start = self.current_span().start;
                    self.advance();
                    let block = self.parse_params_block();
                    let end = self.current_span().start;
                    params = Some(Spanned::new(block, Span { start, end }));
                }
                Token::KwUse => {
                    uses.push(self.parse_scheme_use());
                }
                Token::KwState => {
                    let start = self.current_span().start;
                    self.advance();
                    let block = self.parse_state_block();
                    let end = self.current_span().start;
                    state = Some(Spanned::new(block, Span { start, end }));
                }
                Token::KwColor => {
                    let start = self.current_span().start;
                    self.advance();
                    let ce = self.parse_color_expr();
                    let end = self.current_span().start;
                    let span = Span { start, end };
                    shade = Some(Spanned::new(
                        ShadeSpec::LegacyColor(Spanned::new(ce, span)),
                        span,
                    ));
                }
                Token::KwShade => {
                    let start = self.current_span().start;
                    self.advance();
                    let spec = if self.at(&Token::LBrace) {
                        ShadeSpec::Expr(self.parse_expr_block())
                    } else {
                        ShadeSpec::Scheme(self.expect_var_ref())
                    };
                    let end = self.current_span().start;
                    shade = Some(Spanned::new(spec, Span { start, end }));
                }
                Token::KwRule => {
                    let start = self.current_span().start;
                    let rule = self.parse_rule_decl();
                    let end = self.current_span().start;
                    rules.push(Spanned::new(rule, Span { start, end }));
                }
                _ => {
                    let span = self.current_span();
                    self.error(format!("unexpected token in pattern block: {}", self.peek().node.describe()), span);
                    self.advance();
                }
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);

        let dummy_span = self.current_span();

        let root = root.unwrap_or_else(|| {
            self.error("pattern block missing `root`", dummy_span);
            TileRef(Spanned::new(String::new(), dummy_span))
        });
        // `state` is optional in v2 when schemes provide state (defaults to empty).
        let state = state.unwrap_or_else(|| {
            Spanned::new(StateBlock { vars: Vec::new() }, dummy_span)
        });
        let shade = shade.unwrap_or_else(|| {
            self.error("pattern block missing `color` or `shade`", dummy_span);
            let err_expr = Spanned::new(Expr::None, dummy_span);
            Spanned::new(
                ShadeSpec::LegacyColor(Spanned::new(ColorExpr {
                    r: err_expr.clone(), g: err_expr.clone(),
                    b: err_expr.clone(), a: err_expr,
                }, dummy_span)),
                dummy_span,
            )
        });

        PatternDecl { root, warp, params, uses, state, shade, rules }
    }

    // use <Scheme> [as <alias>] [{ <param> = <expr> ... }]
    fn parse_scheme_use(&mut self) -> Spanned<SchemeUse> {
        let start = self.current_span().start;
        self.expect(&Token::KwUse);
        let scheme = self.expect_type_ref();
        let alias = if self.eat(&Token::KwAs) {
            self.expect_var_ref()
        } else {
            VarRef(scheme.0.clone())
        };
        let mut param_overrides = Vec::new();
        if self.eat(&Token::LBrace) {
            while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
                let _lp = self.pos;
                while self.eat(&Token::Semicolon) {}
                if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
                param_overrides.push(self.parse_state_update());
                self.eat(&Token::Semicolon);
                self.ensure_progress(_lp);
            }
            self.expect(&Token::RBrace);
        }
        let end = self.current_span().start;
        Spanned::new(SchemeUse { scheme, alias, param_overrides }, Span { start, end })
    }

    // state { <var> [: <Type>] [= <expr>] ... }
    fn parse_state_block(&mut self) -> StateBlock {
        self.expect(&Token::LBrace);
        let mut vars = Vec::new();
        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            while self.eat(&Token::Semicolon) {}
            if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
            let start = self.current_span().start;
            let name = self.expect_var_ref();
            let ty = if self.eat(&Token::Colon) {
                Some(self.parse_type_expr())
            } else {
                None
            };
            let initial = if self.eat(&Token::Equals) {
                Some(self.parse_expr())
            } else {
                None
            };
            self.eat(&Token::Semicolon);
            let end = self.current_span().start;
            vars.push(Spanned::new(StateVar { name, ty, initial }, Span { start, end }));
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);
        StateBlock { vars }
    }

    // color ( <r>, <g>, <b>, <a> )
    fn parse_color_expr(&mut self) -> ColorExpr {
        self.expect(&Token::LParen);
        let r = self.parse_expr();
        self.expect(&Token::Comma);
        let g = self.parse_expr();
        self.expect(&Token::Comma);
        let b = self.parse_expr();
        self.expect(&Token::Comma);
        let a = self.parse_expr();
        self.expect(&Token::RParen);
        ColorExpr { r, g, b, a }
    }

    // rule <tile> { <rule_body> }
    // rule <tile>.class { <rule_body> }   (§7.3.1 class-level rule)
    // rule <tile> -> <tile>.<part> { <substitution> }   (shorthand)
    fn parse_rule_decl(&mut self) -> RuleDecl {
        self.expect(&Token::KwRule);
        let tile = self.expect_tile_ref();

        // Detect `tile.class { }` form (§7.3.1).
        let tile_is_class = if self.at(&Token::Dot)
            && matches!(self.peek2().node, Token::Ident(ref s) if s == "class")
        {
            self.advance(); // consume '.'
            self.advance(); // consume 'class'
            true
        } else {
            false
        };

        let start = self.current_span().start;
        let body = if self.at(&Token::Arrow) {
            // Shorthand: rule quad -> quad.split { ... }
            let sub = self.parse_substitution();
            let end = self.current_span().start;
            Spanned::new(RuleBody::Substitute(sub), Span { start, end })
        } else {
            self.expect(&Token::LBrace);
            let body = self.parse_rule_body();
            self.expect(&Token::RBrace);
            body
        };

        RuleDecl { tile, tile_is_class, body }
    }

    // rule_body = if_branch | substitution
    fn parse_rule_body(&mut self) -> Spanned<RuleBody> {
        let start = self.current_span().start;
        if self.at(&Token::KwIf) {
            self.advance();
            let condition = self.parse_expr_no_struct();
            self.expect(&Token::LBrace);
            let then_branch = self.parse_rule_body();
            self.expect(&Token::RBrace);
            self.expect(&Token::KwElse);
            self.expect(&Token::LBrace);
            let else_branch = self.parse_rule_body();
            self.expect(&Token::RBrace);
            let end = self.current_span().start;
            Spanned::new(RuleBody::If {
                condition,
                then_branch: Box::new(then_branch),
                else_branch: Box::new(else_branch),
            }, Span { start, end })
        } else if self.at(&Token::Arrow) {
            let sub = self.parse_substitution();
            let end = self.current_span().start;
            Spanned::new(RuleBody::Substitute(sub), Span { start, end })
        } else {
            let span = self.current_span();
            self.error(
                format!("expected `if` or `->` in rule body, found {}", self.peek().node.describe()),
                span,
            );
            let end = self.current_span().start;
            Spanned::new(RuleBody::Substitute(Spanned::new(
                Substitution {
                    tile: TileRef(Spanned::new(String::new(), span)),
                    partition: PartitionRef(Spanned::new(String::new(), span)),
                    stmts: Vec::new(),
                    child_injections: Vec::new(),
                    slot_orders: Vec::new(),
                },
                span,
            )), Span { start, end })
        }
    }

    // -> <tile>.<partition> { <stmts> <child_injections> <slot_orders> }
    fn parse_substitution(&mut self) -> Spanned<Substitution> {
        let start = self.current_span().start;
        self.expect(&Token::Arrow);
        let tile = self.expect_tile_ref();
        self.expect(&Token::Dot);
        let partition = self.expect_partition_ref();
        self.expect(&Token::LBrace);

        let mut stmts = Vec::new();
        let mut child_injections = Vec::new();
        let mut slot_orders = Vec::new();

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            while self.eat(&Token::Semicolon) {}
            if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
            match self.peek().node.clone() {
                Token::KwChild => {
                    let ci = self.parse_child_injection();
                    child_injections.push(ci);
                }
                Token::KwSlotOrder => {
                    let so = self.parse_slot_order();
                    slot_orders.push(so);
                }
                Token::Ident(_) | Token::KwLet | Token::KwIf => {
                    stmts.push(self.parse_stmt());
                    self.eat(&Token::Semicolon);
                }
                _ => {
                    let span = self.current_span();
                    self.error(
                        format!("unexpected token in substitution block: {}", self.peek().node.describe()),
                        span,
                    );
                    self.advance();
                }
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);
        let end = self.current_span().start;
        Spanned::new(Substitution { tile, partition, stmts, child_injections, slot_orders },
            Span { start, end })
    }

    // <var> = <expr>
    fn parse_state_update(&mut self) -> Spanned<StateUpdate> {
        let start = self.current_span().start;
        let var = self.expect_var_ref();
        self.expect(&Token::Equals);
        let value = self.parse_expr();
        let end = self.current_span().start;
        Spanned::new(StateUpdate { var, value }, Span { start, end })
    }

    fn parse_child_ref(&mut self) -> Spanned<ChildRef> {
        match self.peek().node.clone() {
            Token::Int(n) => {
                let span = self.current_span();
                self.advance();
                Spanned::new(ChildRef::Index(n as u32), span)
            }
            Token::Ident(_) => {
                let s = self.expect_ident();
                let span = s.span;
                Spanned::new(ChildRef::Name(ChildNameRef(s)), span)
            }
            _ => {
                let span = self.current_span();
                self.error(format!("expected child name or index, found {}", self.peek().node.describe()), span);
                Spanned::new(ChildRef::Index(0), span)
            }
        }
    }

    fn parse_child_ref_list(&mut self) -> Vec<Spanned<ChildRef>> {
        let mut refs = vec![self.parse_child_ref()];
        while self.eat(&Token::Comma) {
            if self.at(&Token::LBrace) || self.at(&Token::Eof) { break; }
            refs.push(self.parse_child_ref());
        }
        refs
    }

    // child (* | !<ref>,... | <ref>,...) { [<stmt> ...] [alignment = <expr>] [tile = <expr>] }
    fn parse_child_injection(&mut self) -> Spanned<ChildInjection> {
        let start = self.current_span().start;
        self.expect(&Token::KwChild);

        let sel_start = self.current_span().start;
        let sel_node = if self.eat(&Token::Star) {
            ChildSelector::All
        } else if self.eat(&Token::Bang) {
            ChildSelector::Except(self.parse_child_ref_list())
        } else {
            ChildSelector::List(self.parse_child_ref_list())
        };
        let sel_end = self.current_span().start;
        let selector = Spanned::new(sel_node, Span { start: sel_start, end: sel_end });

        self.expect(&Token::LBrace);
        let mut stmts = Vec::new();
        let mut alignment = None;
        let mut tile_override = None;
        let mut warp = None;

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            while self.eat(&Token::Semicolon) {}
            if self.at(&Token::RBrace) || self.at(&Token::Eof) { break; }
            match self.peek().node.clone() {
                Token::KwAlignment => {
                    let astart = self.current_span().start;
                    self.advance();
                    self.expect(&Token::Equals);
                    let expr = self.parse_expr();
                    let aend = self.current_span().start;
                    alignment = Some(Spanned::new(expr.node, Span { start: astart, end: aend }));
                    self.eat(&Token::Semicolon);
                }
                // `tile = <expr>` — §7.3.4 tile-type injection
                Token::KwTile => {
                    let tstart = self.current_span().start;
                    self.advance();
                    self.expect(&Token::Equals);
                    let expr = self.parse_expr();
                    let tend = self.current_span().start;
                    tile_override = Some(Spanned::new(expr.node, Span { start: tstart, end: tend }));
                    self.eat(&Token::Semicolon);
                }
                Token::Ident(ref s) if s == "warp" && matches!(self.peek2().node, Token::Ident(_)) => {
                    warp = Some(self.parse_warp_call());
                }
                Token::Ident(_) | Token::KwLet | Token::KwIf => {
                    stmts.push(self.parse_stmt());
                    self.eat(&Token::Semicolon);
                }
                _ => {
                    let span = self.current_span();
                    self.error(format!("unexpected token in child block: {}", self.peek().node.describe()), span);
                    self.advance();
                }
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RBrace);
        let end = self.current_span().start;
        Spanned::new(ChildInjection { selector, stmts, alignment, tile_override, warp }, Span { start, end })
    }

    // slot_order [<tile> | <tile>.class] = <expr>
    fn parse_slot_order(&mut self) -> Spanned<SlotOrder> {
        let start = self.current_span().start;
        self.expect(&Token::KwSlotOrder);

        // Determine the target: just `= expr` means All; otherwise an ident
        // optionally followed by `.class`.
        let target = if self.at(&Token::Equals) {
            TileClassRef::All
        } else {
            let tile = self.expect_tile_ref();
            if self.at(&Token::Dot) && matches!(self.peek2().node, Token::Ident(ref s) if s == "class") {
                self.advance(); // consume '.'
                self.advance(); // consume 'class'
                TileClassRef::Class(tile)
            } else {
                TileClassRef::Tile(tile)
            }
        };

        self.expect(&Token::Equals);
        let value = self.parse_expr();
        let end = self.current_span().start;
        Spanned::new(SlotOrder { target, value }, Span { start, end })
    }
}

fn geom_scalar_as_literal(gs: &GeomScalar) -> Option<f64> {
    match gs {
        GeomScalar::Number(v) => Some(*v),
        GeomScalar::Neg(inner) => geom_scalar_as_literal(inner).map(|v| -v),
        _ => None,
    }
}
