//! Expression parsing (Pratt / precedence climbing).
//!
//! Precedence levels (low → high):
//!   1. null-coalescing  ?
//!   2. logical or       ||
//!   3. logical and      &&
//!   4. equality         == !=
//!   5. comparison       < > <= >=
//!   6. additive         + -
//!   7. multiplicative   * /
//!   8. unary            - !
//!   9. primary          literals, calls, parens, if, keywords

use crate::ast::*;
use crate::lexer::Token;
use super::Parser;

impl Parser {
    pub(super) fn parse_expr(&mut self) -> Spanned<Expr> {
        self.parse_null_coalesce()
    }

    /// Parse an expression with struct literals disabled (used for `if` conditions
    /// so `if flag { ... }` doesn't parse `flag { ... }` as a struct literal).
    pub(super) fn parse_expr_no_struct(&mut self) -> Spanned<Expr> {
        let prev = self.allow_struct_literal;
        self.allow_struct_literal = false;
        let expr = self.parse_expr();
        self.allow_struct_literal = prev;
        expr
    }

    /// Parse `{ [let x = expr [;]]* expr [;] }`.
    /// If there are no `let` bindings, returns the inner expression directly.
    pub(super) fn parse_expr_block(&mut self) -> Spanned<Expr> {
        let start = self.current_span().start;
        self.expect(&Token::LBrace);
        let mut lets = Vec::new();
        while self.at(&Token::KwLet) {
            let lstart = self.current_span().start;
            self.advance(); // consume `let`
            let name = self.expect_var_ref();
            self.expect(&Token::Equals);
            let value = self.parse_expr();
            self.eat(&Token::Semicolon);
            let lend = self.current_span().start;
            lets.push(Spanned::new(LetBinding { name, value }, Span { start: lstart, end: lend }));
        }
        let expr = self.parse_expr();
        self.eat(&Token::Semicolon);
        self.expect(&Token::RBrace);
        let end = self.current_span().start;
        if lets.is_empty() {
            expr
        } else {
            Spanned::new(Expr::Block { lets, expr: Box::new(expr) }, Span { start, end })
        }
    }

    /// Parse `(arg, ...)` where each arg is `expr` or `name = expr`.
    pub(super) fn parse_call_args(&mut self) -> Vec<Spanned<CallArg>> {
        self.expect(&Token::LParen);
        let mut args = Vec::new();
        while !self.at(&Token::RParen)
            && !self.at(&Token::RBrace)
            && !self.at(&Token::Eof)
        {
            let _lp = self.pos;
            let astart = self.current_span().start;
            let arg = if matches!(self.peek().node, Token::Ident(_))
                && matches!(self.peek2().node, Token::Equals)
            {
                let name = self.expect_var_ref();
                self.advance(); // consume '='
                let value = self.parse_expr();
                CallArg { name: Some(name), value }
            } else {
                let value = self.parse_expr();
                CallArg { name: None, value }
            };
            let aend = self.current_span().start;
            args.push(Spanned::new(arg, Span { start: astart, end: aend }));
            if !self.eat(&Token::Comma) { break; }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RParen);
        args
    }

    fn parse_null_coalesce(&mut self) -> Spanned<Expr> {
        let mut lhs = self.parse_or();
        while self.at(&Token::Question) {
            let start = lhs.span.start;
            self.advance();
            let rhs = self.parse_or();
            let end = rhs.span.end;
            lhs = Spanned::new(
                Expr::NullCoalesce(Box::new(lhs), Box::new(rhs)),
                Span { start, end },
            );
        }
        lhs
    }

    fn parse_or(&mut self) -> Spanned<Expr> {
        let mut lhs = self.parse_and();
        while self.at(&Token::PipePipe) {
            let start = lhs.span.start;
            self.advance();
            let rhs = self.parse_and();
            let end = rhs.span.end;
            lhs = Spanned::new(Expr::Or(Box::new(lhs), Box::new(rhs)), Span { start, end });
        }
        lhs
    }

    fn parse_and(&mut self) -> Spanned<Expr> {
        let mut lhs = self.parse_equality();
        while self.at(&Token::AmpAmp) {
            let start = lhs.span.start;
            self.advance();
            let rhs = self.parse_equality();
            let end = rhs.span.end;
            lhs = Spanned::new(Expr::And(Box::new(lhs), Box::new(rhs)), Span { start, end });
        }
        lhs
    }

    fn parse_equality(&mut self) -> Spanned<Expr> {
        let mut lhs = self.parse_comparison();
        loop {
            let start = lhs.span.start;
            let expr = match self.peek().node {
                Token::EqEq => { self.advance(); let r = self.parse_comparison(); Expr::Eq(Box::new(lhs.clone()), Box::new(r.clone())) }
                Token::Ne   => { self.advance(); let r = self.parse_comparison(); Expr::Ne(Box::new(lhs.clone()), Box::new(r.clone())) }
                _ => break,
            };
            let end = self.current_span().start;
            lhs = Spanned::new(expr, Span { start, end });
        }
        lhs
    }

    fn parse_comparison(&mut self) -> Spanned<Expr> {
        let mut lhs = self.parse_additive();
        loop {
            let start = lhs.span.start;
            let expr = match self.peek().node {
                Token::Lt => { self.advance(); let r = self.parse_additive(); Expr::Lt(Box::new(lhs.clone()), Box::new(r)) }
                Token::Gt => { self.advance(); let r = self.parse_additive(); Expr::Gt(Box::new(lhs.clone()), Box::new(r)) }
                Token::Le => { self.advance(); let r = self.parse_additive(); Expr::Le(Box::new(lhs.clone()), Box::new(r)) }
                Token::Ge => { self.advance(); let r = self.parse_additive(); Expr::Ge(Box::new(lhs.clone()), Box::new(r)) }
                _ => break,
            };
            let end = self.current_span().start;
            lhs = Spanned::new(expr, Span { start, end });
        }
        lhs
    }

    fn parse_additive(&mut self) -> Spanned<Expr> {
        let mut lhs = self.parse_multiplicative();
        loop {
            let start = lhs.span.start;
            let expr = match self.peek().node {
                Token::Plus  => { self.advance(); let r = self.parse_multiplicative(); Expr::Add(Box::new(lhs.clone()), Box::new(r)) }
                Token::Minus => { self.advance(); let r = self.parse_multiplicative(); Expr::Sub(Box::new(lhs.clone()), Box::new(r)) }
                _ => break,
            };
            let end = self.current_span().start;
            lhs = Spanned::new(expr, Span { start, end });
        }
        lhs
    }

    fn parse_multiplicative(&mut self) -> Spanned<Expr> {
        let mut lhs = self.parse_unary();
        loop {
            let start = lhs.span.start;
            let expr = match self.peek().node {
                Token::Star  => { self.advance(); let r = self.parse_unary(); Expr::Mul(Box::new(lhs.clone()), Box::new(r)) }
                Token::Slash => { self.advance(); let r = self.parse_unary(); Expr::Div(Box::new(lhs.clone()), Box::new(r)) }
                _ => break,
            };
            let end = self.current_span().start;
            lhs = Spanned::new(expr, Span { start, end });
        }
        lhs
    }

    fn parse_unary(&mut self) -> Spanned<Expr> {
        let start = self.current_span().start;
        match self.peek().node.clone() {
            Token::Minus => {
                self.advance();
                let operand = self.parse_unary();
                let end = operand.span.end;
                Spanned::new(Expr::Neg(Box::new(operand)), Span { start, end })
            }
            Token::Bang => {
                self.advance();
                let operand = self.parse_unary();
                let end = operand.span.end;
                Spanned::new(Expr::Not(Box::new(operand)), Span { start, end })
            }
            _ => self.parse_postfix(),
        }
    }

    /// Postfix: primary expression followed by zero or more `[index]`, `.field`,
    /// or `.method(args...)` accessors.
    fn parse_postfix(&mut self) -> Spanned<Expr> {
        let mut expr = self.parse_primary();
        loop {
            if self.at(&Token::LBracket) {
                let start = expr.span.start;
                self.advance(); // consume '['
                let index = self.parse_expr();
                self.expect(&Token::RBracket);
                let end = self.current_span().start;
                expr = Spanned::new(
                    Expr::Index(Box::new(expr), Box::new(index)),
                    Span { start, end },
                );
            } else if self.at(&Token::Dot) {
                let start = expr.span.start;
                self.advance(); // consume '.'
                let field = self.expect_ident();
                if self.at(&Token::LParen) {
                    let args = self.parse_call_args();
                    let end = self.current_span().start;
                    expr = Spanned::new(
                        Expr::MethodCall {
                            receiver: Box::new(expr),
                            method: FuncRef(field),
                            args,
                        },
                        Span { start, end },
                    );
                } else {
                    let end = self.current_span().start;
                    expr = Spanned::new(
                        Expr::FieldAccess(Box::new(expr), field),
                        Span { start, end },
                    );
                }
            } else {
                break;
            }
        }
        expr
    }

    fn parse_primary(&mut self) -> Spanned<Expr> {
        let start = self.current_span().start;

        match self.peek().node.clone() {
            Token::Float(f) => {
                self.advance();
                Spanned::new(Expr::Float(f), Span { start, end: self.current_span().start })
            }
            Token::Int(n) => {
                self.advance();
                Spanned::new(Expr::Float(n as f64), Span { start, end: self.current_span().start })
            }
            Token::KwNone => {
                self.advance();
                Spanned::new(Expr::None, Span { start, end: self.current_span().start })
            }
            Token::KwTrue => {
                self.advance();
                Spanned::new(Expr::Bool(true), Span { start, end: self.current_span().start })
            }
            Token::KwFalse => {
                self.advance();
                Spanned::new(Expr::Bool(false), Span { start, end: self.current_span().start })
            }
            // `child.canonical_orientation` and `child.index` used as expressions
            Token::KwChild => {
                self.advance();
                self.expect(&Token::Dot);
                let field = self.expect_ident();
                let end = self.current_span().start;
                let span = Span { start, end };
                match field.node.as_str() {
                    "canonical_orientation" => Spanned::new(Expr::ChildCanonicalOrientation, span),
                    "index"                 => Spanned::new(Expr::ChildIndex, span),
                    other => {
                        self.error(format!("unknown child field `{other}`; expected `canonical_orientation` or `index`"), span);
                        Spanned::new(Expr::None, span)
                    }
                }
            }
            Token::KwPerm => {
                self.advance();
                self.expect(&Token::LBracket);
                let mut indices = Vec::new();
                while !self.at(&Token::RBracket)
                    && !self.at(&Token::RBrace)
                    && !self.at(&Token::Eof)
                {
                    let _lp = self.pos;
                    let s = self.current_span();
                    let n = self.expect_u32();
                    indices.push(Spanned::new(n, s));
                    if !self.eat(&Token::Comma) { break; }
                    self.ensure_progress(_lp);
                }
                self.expect(&Token::RBracket);
                Spanned::new(Expr::PermLiteral(indices), Span { start, end: self.current_span().start })
            }
            Token::KwIf => {
                self.advance();
                let condition = self.parse_expr_no_struct();
                let then_expr = self.parse_expr_block();
                self.expect(&Token::KwElse);
                let else_expr = if self.at(&Token::KwIf) {
                    self.parse_primary()
                } else {
                    self.parse_expr_block()
                };
                let end = self.current_span().start;
                Spanned::new(Expr::If {
                    condition: Box::new(condition),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                }, Span { start, end })
            }
            Token::LParen => {
                self.advance();
                let inner = self.parse_expr();
                self.expect(&Token::RParen);
                inner
            }
            // List literal: `[e1, e2, ...]` or `[]`. Bail on `RBrace` so a
            // stray `}` inside an unterminated list doesn't get swallowed
            // (which would break the enclosing block's parser).
            Token::LBracket => {
                self.advance();
                let mut elems = Vec::new();
                while !self.at(&Token::RBracket)
                    && !self.at(&Token::RBrace)
                    && !self.at(&Token::Eof)
                {
                    let _lp = self.pos;
                    elems.push(self.parse_expr());
                    if !self.eat(&Token::Comma) { break; }
                    self.ensure_progress(_lp);
                }
                self.expect(&Token::RBracket);
                Spanned::new(Expr::ListLiteral(elems), Span { start, end: self.current_span().start })
            }
            Token::Ident(name) => {
                self.advance();
                let after_ident = self.current_span().start;

                // Special built-in dotted forms:
                //   pos.x, pos.y
                //   child.canonical_orientation, child.index
                //   dN.elem / cN.elem / trivial.elem (group element literal)
                // Everything else (e.g. `range.lo`, `pal.u.mid()`) falls through
                // to `parse_postfix`!
                if self.at(&Token::Dot) {
                    if let Token::Ident(ref field_name) = self.peek2().node {
                        let is_method = matches!(self.peek3().node, Token::LParen);
                        match (name.as_str(), field_name.as_str()) {
                            ("pos", "x") if !is_method => {
                                self.advance(); self.advance();
                                return Spanned::new(Expr::PosX, Span { start, end: self.current_span().start });
                            }
                            ("pos", "y") if !is_method => {
                                self.advance(); self.advance();
                                return Spanned::new(Expr::PosY, Span { start, end: self.current_span().start });
                            }
                            ("child", "canonical_orientation") if !is_method => {
                                self.advance(); self.advance();
                                return Spanned::new(Expr::ChildCanonicalOrientation, Span { start, end: self.current_span().start });
                            }
                            ("child", "index") if !is_method => {
                                self.advance(); self.advance();
                                return Spanned::new(Expr::ChildIndex, Span { start, end: self.current_span().start });
                            }
                            _ if !is_method && super::parse_symmetry_group_str(&name).is_some() => {
                                self.advance(); // consume '.'
                                let field = self.expect_ident();
                                let end = self.current_span().start;
                                return Spanned::new(Expr::GroupElem {
                                    group: Spanned::new(name, Span { start, end: after_ident }),
                                    element: field,
                                }, Span { start, end });
                            }
                            _ => {}
                        }
                    }
                }

                // Struct literal: `Interval { lo = 0.0, hi = 0.5 }` or `Interval {}`
                if self.allow_struct_literal
                    && self.at(&Token::LBrace)
                    && (matches!(self.peek2().node, Token::RBrace)
                        || (matches!(self.peek2().node, Token::Ident(_))
                            && matches!(self.peek3().node, Token::Equals)))
                {
                    let ty = TypeRef(Spanned::new(name, Span { start, end: after_ident }));
                    self.advance(); // consume '{'
                    let mut fields = Vec::new();
                    while !self.at(&Token::RBrace) && !self.at(&Token::Eof) {
                        let _lp = self.pos;
                        let fstart = self.current_span().start;
                        let fname = self.expect_var_ref();
                        self.expect(&Token::Equals);
                        let fval = self.parse_expr();
                        self.eat(&Token::Comma);
                        self.eat(&Token::Semicolon);
                        let fend = self.current_span().start;
                        fields.push(Spanned::new((fname, fval), Span { start: fstart, end: fend }));
                        self.ensure_progress(_lp);
                    }
                    self.expect(&Token::RBrace);
                    let end = self.current_span().start;
                    return Spanned::new(Expr::StructInit { ty, fields }, Span { start, end });
                }

                // Function call or built-in
                if self.at(&Token::LParen) {
                    return self.parse_call(name, start);
                }

                // Built-in scalar/vector inputs (no dot, no call)
                let expr = match name.as_str() {
                    "local"       => Expr::Local,
                    "scale"       => Expr::Scale,
                    "orientation" => Expr::Orientation,
                    "shear"       => Expr::Shear,
                    "stretch"     => Expr::Stretch,
                    "depth"       => Expr::Depth,
                    "random"      => Expr::Random,
                    _ => Expr::Var(VarRef(Spanned::new(name, Span { start, end: after_ident }))),
                };
                Spanned::new(expr, Span { start, end: after_ident })
            }
            _ => {
                let span = self.current_span();
                self.error(format!("expected expression, found {}", self.peek().node.describe()), span);
                if !self.at(&Token::Eof) { self.advance(); }
                Spanned::new(Expr::None, span)
            }
        }
    }

    // Built-in and user-defined function calls: name(arg, ...)
    fn parse_call(&mut self, name: String, start: usize) -> Spanned<Expr> {
        let mut call_args = self.parse_call_args();
        let end = self.current_span().start;
        let span = Span { start, end };

        let all_positional = call_args.iter().all(|a| a.node.name.is_none());

        // Resolve built-in functions by name (when called positionally); everything
        // else is a user call.
        if all_positional {
            let pop = |v: &mut Vec<Spanned<CallArg>>| v.remove(0).node.value;
            let expr = match (name.as_str(), call_args.len()) {
                ("sin",     1) => Some(Expr::Sin(    Box::new(pop(&mut call_args)))),
                ("cos",     1) => Some(Expr::Cos(    Box::new(pop(&mut call_args)))),
                ("exp",     1) => Some(Expr::Exp(    Box::new(pop(&mut call_args)))),
                ("sqrt",    1) => Some(Expr::Sqrt(   Box::new(pop(&mut call_args)))),
                ("abs",     1) => Some(Expr::Abs(    Box::new(pop(&mut call_args)))),
                ("log",     1) => Some(Expr::Log(    Box::new(pop(&mut call_args)))),
                ("inverse", 1) => Some(Expr::Inverse(Box::new(pop(&mut call_args)))),
                ("len",     1) => Some(Expr::Len(    Box::new(pop(&mut call_args)))),
                ("length",  1) => Some(Expr::Length( Box::new(pop(&mut call_args)))),
                ("concat",  2) => {
                    let a = pop(&mut call_args); let b = pop(&mut call_args);
                    Some(Expr::Concat(Box::new(a), Box::new(b)))
                }
                ("append",  2) => {
                    let x = pop(&mut call_args); let e = pop(&mut call_args);
                    Some(Expr::Append(Box::new(x), Box::new(e)))
                }
                ("compose", 2) => {
                    let a = pop(&mut call_args); let b = pop(&mut call_args);
                    Some(Expr::Compose(Box::new(a), Box::new(b)))
                }
                ("dot", 2) => {
                    let a = pop(&mut call_args); let b = pop(&mut call_args);
                    Some(Expr::Dot(Box::new(a), Box::new(b)))
                }
                ("min", 2) => {
                    let a = pop(&mut call_args); let b = pop(&mut call_args);
                    Some(Expr::Min(Box::new(a), Box::new(b)))
                }
                ("max", 2) => {
                    let a = pop(&mut call_args); let b = pop(&mut call_args);
                    Some(Expr::Max(Box::new(a), Box::new(b)))
                }
                ("vec2", 2) => {
                    let x = pop(&mut call_args); let y = pop(&mut call_args);
                    Some(Expr::Vec2(Box::new(x), Box::new(y)))
                }
                ("vec3", 3) => {
                    let x = pop(&mut call_args); let y = pop(&mut call_args); let z = pop(&mut call_args);
                    Some(Expr::Vec3(Box::new(x), Box::new(y), Box::new(z)))
                }
                ("vec4", 4) => {
                    let x = pop(&mut call_args); let y = pop(&mut call_args);
                    let z = pop(&mut call_args); let w = pop(&mut call_args);
                    Some(Expr::Vec4(Box::new(x), Box::new(y), Box::new(z), Box::new(w)))
                }
                ("rgb", 3) => {
                    let r = pop(&mut call_args); let g = pop(&mut call_args); let b = pop(&mut call_args);
                    Some(Expr::Rgb(Box::new(r), Box::new(g), Box::new(b)))
                }
                ("rgba", 2) | ("rgba", 4) => {
                    let vals = call_args.drain(..).map(|a| a.node.value).collect();
                    Some(Expr::Rgba(vals))
                }
                ("lerp", 3) => {
                    let a = pop(&mut call_args); let b = pop(&mut call_args); let t = pop(&mut call_args);
                    Some(Expr::Lerp(Box::new(a), Box::new(b), Box::new(t)))
                }
                ("clamp", 3) => {
                    let x = pop(&mut call_args); let lo = pop(&mut call_args); let hi = pop(&mut call_args);
                    Some(Expr::Clamp(Box::new(x), Box::new(lo), Box::new(hi)))
                }
                ("smoothstep", 3) => {
                    let e0 = pop(&mut call_args); let e1 = pop(&mut call_args); let x = pop(&mut call_args);
                    Some(Expr::Smoothstep(Box::new(e0), Box::new(e1), Box::new(x)))
                }
                _ => None,
            };
            if let Some(e) = expr {
                return Spanned::new(e, span);
            }
        }

        // Wrong arity for a known built-in or user-defined function call.
        Spanned::new(
            Expr::Call {
                func: FuncRef(Spanned::new(name, span)),
                args: call_args,
            },
            span,
        )
    }
}
