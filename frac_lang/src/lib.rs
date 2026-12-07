pub mod ast;
pub mod lexer;
pub mod parser;
pub mod printer;
pub mod normalizer;
pub mod evaluator;

/// Stable public surface for downstream consumers (GUI, LSP, tests, tools).
///
/// External code should prefer importing from `frac_lang::api::*` over the
/// underlying module paths. The submodules above remain `pub` for now because
/// the LSP's hover layer reaches into deeper AST / normalizer types that the
/// facade intentionally does not re-export.
pub mod api {
    pub use crate::ast::{File, ParseError, Span, Spanned};
    pub use crate::parser::parse;
    pub use crate::normalizer::{normalize, NormalizeError, NormalizedFile};
    pub use crate::evaluator::{evaluate, EvalConfig, RenderTree, Value};
}
