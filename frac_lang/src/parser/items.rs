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
                Token::Ident(ref s) if s == "canonical" => {
                    self.advance();
                    while self.at(&Token::LParen) {
                        canonical.push(self.parse_point());
                    }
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

        TileDecl { name, sides, canonical, symmetry }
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

    pub(super) fn parse_point(&mut self) -> Spanned<Point> {
        let start = self.current_span().start;
        self.expect(&Token::LParen);
        let x = self.parse_number_f64();
        self.expect(&Token::Comma);
        let y = self.parse_number_f64();
        self.expect(&Token::RParen);
        Spanned::new(Point { x, y }, Span { start, end: self.current_span().start })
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
        let mut cuts = Vec::new();
        let mut child_names = Vec::new();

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
                    let pos = self.parse_point();
                    let end = self.current_span().start;
                    vertices.push(Spanned::new(PartitionVertex { kind, name: vname, pos }, Span { start, end }));
                }
                Token::KwCut => {
                    let start = self.current_span().start;
                    self.advance();
                    let from = self.expect_vertex_ref();
                    self.expect(&Token::DashDash);
                    let to = self.expect_vertex_ref();
                    let end = self.current_span().start;
                    cuts.push(Spanned::new(Cut { from, to }, Span { start, end }));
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
        PartitionDecl { tile, tile_is_class, name, vertices, cuts, child_names }
    }

    // -----------------------------------------------------------------------
    // Function declaration:
    //   fn <name>(<param>, ...) { <expr> }
    // -----------------------------------------------------------------------

    pub(super) fn parse_function_decl(&mut self) -> FunctionDecl {
        self.expect(&Token::KwFn);
        let name = self.expect_func_ref();
        self.expect(&Token::LParen);
        let mut params = Vec::new();
        while !self.at(&Token::RParen) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            params.push(self.expect_var_ref());
            if !self.eat(&Token::Comma) {
                break;
            }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RParen);
        self.expect(&Token::LBrace);
        let body = self.parse_expr();
        self.expect(&Token::RBrace);
        FunctionDecl { name, params, body }
    }

    // -----------------------------------------------------------------------
    // Pattern declaration:
    //   pattern {
    //     root <tile>
    //     state { ... }
    //     color ( <expr>, <expr>, <expr>, <expr> )
    //     rule <tile> { ... }  |  rule <tile> -> <tile>.<part> { ... }
    //   }
    // -----------------------------------------------------------------------

    pub(super) fn parse_pattern_decl(&mut self) -> PatternDecl {
        self.expect(&Token::KwPattern);
        self.expect(&Token::LBrace);

        let mut root: Option<TileRef> = None;
        let mut state: Option<Spanned<StateBlock>> = None;
        let mut color: Option<Spanned<ColorExpr>> = None;
        let mut rules = Vec::new();

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            match self.peek().node.clone() {
                Token::KwRoot => {
                    self.advance();
                    root = Some(self.expect_tile_ref());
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
                    color = Some(Spanned::new(ce, Span { start, end }));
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
        let state = state.unwrap_or_else(|| {
            self.error("pattern block missing `state`", dummy_span);
            Spanned::new(StateBlock { vars: Vec::new() }, dummy_span)
        });
        let color = color.unwrap_or_else(|| {
            self.error("pattern block missing `color`", dummy_span);
            let err_expr = Spanned::new(Expr::None, dummy_span);
            Spanned::new(ColorExpr {
                r: err_expr.clone(), g: err_expr.clone(),
                b: err_expr.clone(), a: err_expr,
            }, dummy_span)
        });

        PatternDecl { root, state, color, rules }
    }

    // state { <var> [= <expr>] ... }
    fn parse_state_block(&mut self) -> StateBlock {
        self.expect(&Token::LBrace);
        let mut vars = Vec::new();
        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            let start = self.current_span().start;
            let name = self.expect_var_ref();
            let initial = if self.eat(&Token::Equals) {
                Some(self.parse_expr())
            } else {
                None
            };
            let end = self.current_span().start;
            vars.push(Spanned::new(StateVar { name, initial }, Span { start, end }));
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
            let condition = self.parse_expr();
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
                    updates: Vec::new(),
                    child_injections: Vec::new(),
                    slot_orders: Vec::new(),
                },
                span,
            )), Span { start, end })
        }
    }

    // -> <tile>.<partition> { <updates> <child_injections> <slot_orders> }
    fn parse_substitution(&mut self) -> Spanned<Substitution> {
        let start = self.current_span().start;
        self.expect(&Token::Arrow);
        let tile = self.expect_tile_ref();
        self.expect(&Token::Dot);
        let partition = self.expect_partition_ref();
        self.expect(&Token::LBrace);

        let mut updates = Vec::new();
        let mut child_injections = Vec::new();
        let mut slot_orders = Vec::new();

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            match self.peek().node.clone() {
                Token::KwChild => {
                    let ci = self.parse_child_injection();
                    child_injections.push(ci);
                }
                Token::KwSlotOrder => {
                    let so = self.parse_slot_order();
                    slot_orders.push(so);
                }
                // state update: <var> = <expr>
                Token::Ident(_) => {
                    let upd = self.parse_state_update();
                    updates.push(upd);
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
        Spanned::new(Substitution { tile, partition, updates, child_injections, slot_orders },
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

    // child (<name> | <index>) { [<update> ...] [alignment = <expr>] }
    fn parse_child_injection(&mut self) -> Spanned<ChildInjection> {
        let start = self.current_span().start;
        self.expect(&Token::KwChild);

        let child = match self.peek().node.clone() {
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
        };

        self.expect(&Token::LBrace);
        let mut updates = Vec::new();
        let mut alignment = None;
        let mut tile_override = None;

        while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
            let _lp = self.pos;
            match self.peek().node.clone() {
                Token::KwAlignment => {
                    let start = self.current_span().start;
                    self.advance();
                    self.expect(&Token::Equals);
                    let expr = self.parse_expr();
                    let end = self.current_span().start;
                    alignment = Some(Spanned::new(expr.node, Span { start, end }));
                }
                // `tile = <expr>` — §7.3.4 tile-type injection
                Token::Ident(ref s) if s == "tile" => {
                    let start = self.current_span().start;
                    self.advance(); // consume 'tile'
                    if self.at(&Token::Equals) {
                        self.advance(); // consume '='
                        let expr = self.parse_expr();
                        let end = self.current_span().start;
                        tile_override = Some(Spanned::new(expr.node, Span { start, end }));
                    } else {
                        // Not `tile = ...`; treat as a state variable update named 'tile'.
                        self.expect(&Token::Equals);
                        let value = self.parse_expr();
                        let end = self.current_span().start;
                        updates.push(Spanned::new(
                            StateUpdate {
                                var: VarRef(Spanned::new("tile".into(), Span { start, end })),
                                value,
                            },
                            Span { start, end },
                        ));
                    }
                }
                Token::Ident(_) => {
                    updates.push(self.parse_state_update());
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
        Spanned::new(ChildInjection { child, updates, alignment, tile_override }, Span { start, end })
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
