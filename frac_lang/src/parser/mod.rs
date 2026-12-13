//! Recursive-descent parser for `.frac` source.
//!
//! Split across three submodules:
//! - this file: [`Parser`] state, token-level primitives, top-level dispatch
//!   in [`Parser::parse_file`], and the public [`parse`] entry point.
//! - [`items`]: declaration parsing (tile / partition / fn / pattern + their bodies).
//! - [`exprs`]: expression parsing (Pratt-style precedence climbing).

mod items;
mod exprs;

use crate::ast::*;
use crate::lexer::{Lexer, Token};

// ---------------------------------------------------------------------------
// Parser state
// ---------------------------------------------------------------------------

pub struct Parser {
    pub(super) tokens: Vec<Spanned<Token>>,
    pub(super) pos: usize,
    pub(super) errors: Vec<ParseError>,
    /// Disables `Name { ... }` struct literals while parsing `if` conditions.
    pub(super) allow_struct_literal: bool,
}

impl Parser {
    pub fn new(tokens: Vec<Spanned<Token>>) -> Self {
        Self { tokens, pos: 0, errors: Vec::new(), allow_struct_literal: true }
    }

    // -----------------------------------------------------------------------
    // Token-level primitives
    // -----------------------------------------------------------------------

    pub(super) fn peek(&self) -> &Spanned<Token> {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    pub(super) fn peek2(&self) -> &Spanned<Token> {
        let idx = (self.pos + 1).min(self.tokens.len() - 1);
        &self.tokens[idx]
    }

    pub(super) fn peek3(&self) -> &Spanned<Token> {
        let idx = (self.pos + 2).min(self.tokens.len() - 1);
        &self.tokens[idx]
    }

    pub(super) fn advance(&mut self) -> &Spanned<Token> {
        let tok = &self.tokens[self.pos.min(self.tokens.len() - 1)];
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        tok
    }

    pub(super) fn at(&self, tok: &Token) -> bool {
        std::mem::discriminant(&self.peek().node) == std::mem::discriminant(tok)
    }

    /// Consume a token if it matches, returning its span. Otherwise record an
    /// error and advance one token to provide a synchronization point for
    /// recovery — without advancing, surrounding loops can spin forever on
    /// malformed input.
    pub(super) fn expect(&mut self, expected: &Token) -> Span {
        if self.at(expected) {
            self.advance().span
        } else {
            let span = self.peek().span;
            self.error(
                format!("expected {}, found {}", expected.describe(), self.peek().node.describe()),
                span,
            );
            if !self.at(&Token::Eof) {
                self.advance();
            }
            span
        }
    }

    pub(super) fn eat(&mut self, tok: &Token) -> bool {
        if self.at(tok) {
            self.advance();
            true
        } else {
            false
        }
    }

    pub(super) fn error(&mut self, message: impl Into<String>, span: Span) {
        self.errors.push(ParseError { message: message.into(), span });
    }

    pub(super) fn current_span(&self) -> Span {
        self.peek().span
    }

    /// Defensive guard for block-body loops. If `pos` hasn't advanced since
    /// `before`, the loop body failed to consume any token — without
    /// intervention the loop will spin forever (allocating per iteration).
    /// Record an error and force a one-token advance.
    ///
    /// Apply this at the END of every `while !at(STOP) && !at(Eof)` loop body
    /// so malformed input degrades to a parse error instead of OOM.
    pub(super) fn ensure_progress(&mut self, before: usize) {
        if self.pos == before {
            let span = self.current_span();
            self.error(
                format!("unexpected {}", self.peek().node.describe()),
                span,
            );
            self.advance();
        }
    }

    // -----------------------------------------------------------------------
    // Identifier helpers
    // -----------------------------------------------------------------------

    pub(super) fn expect_ident(&mut self) -> Spanned<String> {
        let span = self.peek().span;
        match self.peek().node.clone() {
            Token::Ident(s) => { self.advance(); Spanned::new(s, span) }
            _ => {
                self.error(format!("expected identifier, found {}", self.peek().node.describe()), span);
                Spanned::new(String::new(), span)
            }
        }
    }

    pub(super) fn expect_tile_ref(&mut self)      -> TileRef      { TileRef(self.expect_ident()) }
    pub(super) fn expect_partition_ref(&mut self) -> PartitionRef { PartitionRef(self.expect_ident()) }
    pub(super) fn expect_vertex_ref(&mut self)    -> VertexRef    { VertexRef(self.expect_ident()) }
    pub(super) fn expect_var_ref(&mut self)       -> VarRef       { VarRef(self.expect_ident()) }
    pub(super) fn expect_func_ref(&mut self)      -> FuncRef      { FuncRef(self.expect_ident()) }
    pub(super) fn expect_child_name_ref(&mut self) -> ChildNameRef { ChildNameRef(self.expect_ident()) }
    pub(super) fn expect_type_ref(&mut self)      -> TypeRef      { TypeRef(self.expect_ident()) }

    // -----------------------------------------------------------------------
    // Top-level parse
    // -----------------------------------------------------------------------

    pub fn parse_file(&mut self) -> File {
        let mut items = Vec::new();
        while !self.at(&Token::Eof) {
            let start = self.current_span().start;
            let item = match &self.peek().node.clone() {
                Token::KwTile      => Item::Tile(self.parse_tile_decl()),
                Token::KwPartition => Item::Partition(self.parse_partition_decl()),
                Token::KwStruct    => Item::Struct(self.parse_struct_decl()),
                Token::KwScheme    => Item::Scheme(self.parse_scheme_decl()),
                Token::KwFn        => Item::Function(self.parse_function_decl()),
                Token::KwPattern   => Item::Pattern(self.parse_pattern_decl()),
                _ => {
                    let span = self.current_span();
                    self.error(
                        format!("expected `tile`, `partition`, `struct`, `scheme`, `fn`, or `pattern`, found {}", self.peek().node.describe()),
                        span,
                    );
                    self.recover_to_item_start();
                    let _ = start;
                    continue;
                }
            };
            let end = self.current_span().start;
            items.push(Spanned::new(item, Span { start, end }));
        }
        File { items }
    }

    /// Skip tokens until we're at the start of a new top-level item or EOF.
    fn recover_to_item_start(&mut self) {
        loop {
            match &self.peek().node {
                Token::KwTile
                | Token::KwPartition
                | Token::KwStruct
                | Token::KwScheme
                | Token::KwFn
                | Token::KwPattern
                | Token::Eof => break,
                _ => { self.advance(); }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Symmetry group string parsing
// ---------------------------------------------------------------------------

pub(super) fn parse_symmetry_group_str(s: &str) -> Option<SymmetryGroup> {
    match s {
        "trivial" => Some(SymmetryGroup::Trivial),
        _ if s.starts_with("d") || s.starts_with("D") => {
            s[1..].parse::<u32>().ok().map(SymmetryGroup::Dihedral)
        }
        _ if s.starts_with("c") || s.starts_with("C") => {
            s[1..].parse::<u32>().ok().map(SymmetryGroup::Cyclic)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

pub fn parse(src: &str) -> (File, Vec<ParseError>) {
    let tokens = Lexer::tokenize(src);
    let mut parser = Parser::new(tokens);
    let file = parser.parse_file();
    (file, parser.errors)
}

/// Parse a standalone scalar geometry expression (e.g. `"1 / phi"`, `"1 / sqrt(2)"`, `"1/3"`).
pub fn parse_geom_scalar_str(src: &str) -> Result<GeomScalar, String> {
    let tokens = Lexer::tokenize(src);
    let mut parser = Parser::new(tokens);
    let scalar = parser.parse_geom_scalar();
    if !parser.at(&Token::Eof) {
        return Err(format!("unexpected trailing token: {}", parser.peek().node.describe()));
    }
    if let Some(err) = parser.errors.first() {
        return Err(err.message.clone());
    }
    Ok(scalar)
}

/// Parse a standalone point geometry expression (e.g. `"lerp(v0, v1, 1 / phi)"`).
pub fn parse_geom_point_str(src: &str) -> Result<GeomPoint, String> {
    let tokens = Lexer::tokenize(src);
    let mut parser = Parser::new(tokens);
    let pt = parser.parse_geom_point();
    if !parser.at(&Token::Eof) {
        return Err(format!("unexpected trailing token: {}", parser.peek().node.describe()));
    }
    if let Some(err) = parser.errors.first() {
        return Err(err.message.clone());
    }
    Ok(pt)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(src: &str) -> File {
        let (file, errors) = parse(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        file
    }

    #[test]
    fn tile_decl_minimal() {
        let file = parse_ok("tile quad { sides 4 canonical (0,0) (1,0) (1,1) (0,1) }");
        assert_eq!(file.items.len(), 1);
        let Item::Tile(ref t) = file.items[0].node else { panic!("expected Tile") };
        assert_eq!(t.name.0.node, "quad");
        assert_eq!(t.sides.node, 4);
        assert_eq!(t.canonical.len(), 4);
        assert!(t.symmetry.is_none());
    }

    #[test]
    fn tile_decl_with_symmetry() {
        let file = parse_ok("tile quad { sides 4 canonical (0,0) (1,0) (1,1) (0,1) symmetry d4 }");
        let Item::Tile(ref t) = file.items[0].node else { panic!() };
        assert_eq!(t.symmetry.as_ref().unwrap().node, SymmetryGroup::Dihedral(4));
    }

    #[test]
    fn partition_decl() {
        let src = r#"
            partition quad.split {
                edge m_top = (0.5, 0)
                interior center = (0.5, 0.5)
                cut m_top -- center
                child 0 = top_left
            }
        "#;
        let file = parse_ok(src);
        let Item::Partition(ref p) = file.items[0].node else { panic!() };
        assert_eq!(p.tile.0.node, "quad");
        assert_eq!(p.name.0.node, "split");
        assert_eq!(p.vertices.len(), 2);
        assert_eq!(p.cuts.len(), 1);
        assert_eq!(p.child_names.len(), 1);
    }

    #[test]
    fn function_decl() {
        let file = parse_ok("fn blend(val, target, factor) { lerp(val, target, factor) }");
        let Item::Function(ref f) = file.items[0].node else { panic!() };
        assert_eq!(f.name.0.node, "blend");
        assert_eq!(f.params.len(), 3);
        assert!(matches!(f.body.node, Expr::Lerp(_, _, _)));
    }

    #[test]
    fn pattern_minimal() {
        let src = r#"
            pattern {
                root quad
                state { r = 0 }
                color (r, r, r, 1)
                rule quad -> quad.split { r = r * 0.5 }
            }
        "#;
        let file = parse_ok(src);
        assert_eq!(file.items.len(), 1);
        let Item::Pattern(ref p) = file.items[0].node else { panic!() };
        assert_eq!(p.root.0.node, "quad");
        assert_eq!(p.state.node.vars.len(), 1);
        assert_eq!(p.rules.len(), 1);
    }

    #[test]
    fn rule_if_else() {
        let src = r#"
            pattern {
                root quad
                state { d = 0 }
                color (d, d, d, 1)
                rule quad {
                    if depth < 3 {
                        -> quad.split { d = depth }
                    } else {
                        -> quad.split { d = 1 }
                    }
                }
            }
        "#;
        let file = parse_ok(src);
        let Item::Pattern(ref p) = file.items[0].node else { panic!() };
        assert!(matches!(p.rules[0].node.body.node, RuleBody::If { .. }));
    }

    #[test]
    fn expr_group_elem() {
        let src = "pattern { root q state {} color (0,0,0,1) rule q -> q.s { p = d4.r90 } }";
        let (file, _) = parse(src);
        let Item::Pattern(ref p) = file.items[0].node else { panic!() };
        let RuleBody::Substitute(ref sub) = p.rules[0].node.body.node else { panic!() };
        let Stmt::Assign { ref value, .. } = sub.node.stmts[0].node else { panic!() };
        assert!(matches!(value.node, Expr::GroupElem { .. }));
    }

    #[test]
    fn expr_null_coalesce() {
        let src = "pattern { root q state {} color (r ? 0, 0, 0, 1) rule q -> q.s {} }";
        let (file, _) = parse(src);
        let Item::Pattern(ref p) = file.items[0].node else { panic!() };
        let ShadeSpec::LegacyColor(ref ce) = p.shade.node else { panic!() };
        assert!(matches!(ce.node.r.node, Expr::NullCoalesce(_, _)));
    }

    #[test]
    fn slot_order_all() {
        let src = "pattern { root q state {} color (0,0,0,1) rule q -> q.s { slot_order = p } }";
        let (file, _) = parse(src);
        let Item::Pattern(ref p) = file.items[0].node else { panic!() };
        let RuleBody::Substitute(ref sub) = p.rules[0].node.body.node else { panic!() };
        assert!(matches!(sub.node.slot_orders[0].node.target, TileClassRef::All));
    }

    #[test]
    fn slot_order_class() {
        let src = "pattern { root q state {} color (0,0,0,1) rule q -> q.s { slot_order quad.class = p } }";
        let (file, _) = parse(src);
        let Item::Pattern(ref p) = file.items[0].node else { panic!() };
        let RuleBody::Substitute(ref sub) = p.rules[0].node.body.node else { panic!() };
        assert!(matches!(sub.node.slot_orders[0].node.target, TileClassRef::Class(_)));
    }

    #[test]
    fn error_recovery_at_top_level() {
        // Junk before a valid declaration — parser should recover and still see the tile.
        let (file, errors) = parse("??? tile quad { sides 4 canonical (0,0) (1,0) (1,1) (0,1) }");
        assert!(!errors.is_empty());
        assert!(file.items.iter().any(|i| matches!(i.node, Item::Tile(_))));
    }
}
