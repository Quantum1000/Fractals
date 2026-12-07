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

    /// Postfix: primary expression followed by zero or more `[index]` accessors.
    fn parse_postfix(&mut self) -> Spanned<Expr> {
        let mut expr = self.parse_primary();
        while self.at(&Token::LBracket) {
            let start = expr.span.start;
            self.advance(); // consume '['
            let index = self.parse_expr();
            self.expect(&Token::RBracket);
            let end = self.current_span().start;
            expr = Spanned::new(
                Expr::Index(Box::new(expr), Box::new(index)),
                Span { start, end },
            );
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
                let condition = self.parse_expr();
                self.expect(&Token::LBrace);
                let then_expr = self.parse_expr();
                self.expect(&Token::RBrace);
                self.expect(&Token::KwElse);
                self.expect(&Token::LBrace);
                let else_expr = self.parse_expr();
                self.expect(&Token::RBrace);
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

                // `ident.something` — could be:
                //   pos.x, pos.y
                //   child.canonical_orientation, child.index
                //   d4.r90  (group element literal)
                if self.at(&Token::Dot) {
                    self.advance(); // consume '.'
                    let field = self.expect_ident();
                    let end = self.current_span().start;
                    let span = Span { start, end };

                    match (name.as_str(), field.node.as_str()) {
                        ("pos", "x") => return Spanned::new(Expr::PosX, span),
                        ("pos", "y") => return Spanned::new(Expr::PosY, span),
                        ("child", "canonical_orientation") => return Spanned::new(Expr::ChildCanonicalOrientation, span),
                        ("child", "index") => return Spanned::new(Expr::ChildIndex, span),
                        _ => {
                            // Treat as group element literal: `group.element`
                            return Spanned::new(Expr::GroupElem {
                                group: Spanned::new(name, Span { start, end: after_ident }),
                                element: field,
                            }, span);
                        }
                    }
                }

                // Function call or built-in
                if self.at(&Token::LParen) {
                    return self.parse_call(name, start);
                }

                // Built-in scalar inputs (no dot, no call)
                let expr = match name.as_str() {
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
        self.expect(&Token::LParen);
        let mut args = Vec::new();
        while !self.at(&Token::RParen)
            && !self.at(&Token::RBrace)
            && !self.at(&Token::Eof)
        {
            let _lp = self.pos;
            args.push(self.parse_expr());
            if !self.eat(&Token::Comma) { break; }
            self.ensure_progress(_lp);
        }
        self.expect(&Token::RParen);
        let end = self.current_span().start;
        let span = Span { start, end };

        // Resolve built-in functions by name; everything else is a user call.
        let expr = match (name.as_str(), args.len()) {
            ("sin",     1) => Expr::Sin(    Box::new(args.remove(0))),
            ("cos",     1) => Expr::Cos(    Box::new(args.remove(0))),
            ("exp",     1) => Expr::Exp(    Box::new(args.remove(0))),
            ("sqrt",    1) => Expr::Sqrt(   Box::new(args.remove(0))),
            ("abs",     1) => Expr::Abs(    Box::new(args.remove(0))),
            ("log",     1) => Expr::Log(    Box::new(args.remove(0))),
            ("inverse", 1) => Expr::Inverse(Box::new(args.remove(0))),
            ("len",     1) => Expr::Len(    Box::new(args.remove(0))),
            ("concat",  2) => {
                let a = args.remove(0); let b = args.remove(0);
                Expr::Concat(Box::new(a), Box::new(b))
            }
            ("append",  2) => {
                let x = args.remove(0); let e = args.remove(0);
                Expr::Append(Box::new(x), Box::new(e))
            }
            ("lerp",    3) => {
                let a = args.remove(0); let b = args.remove(0); let t = args.remove(0);
                Expr::Lerp(Box::new(a), Box::new(b), Box::new(t))
            }
            ("clamp",   3) => {
                let x = args.remove(0); let lo = args.remove(0); let hi = args.remove(0);
                Expr::Clamp(Box::new(x), Box::new(lo), Box::new(hi))
            }
            ("compose", 2) => {
                let a = args.remove(0); let b = args.remove(0);
                Expr::Compose(Box::new(a), Box::new(b))
            }
            _ => {
                // Wrong arity for a known built-in is also caught here as a user call;
                // the type checker will report the error later.
                Expr::Call {
                    func: FuncRef(Spanned::new(name, span)),
                    args,
                }
            }
        };
        Spanned::new(expr, span)
    }
}
