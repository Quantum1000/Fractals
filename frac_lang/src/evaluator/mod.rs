/// Evaluator: expand a normalized pattern into a flat list of colored polygons.

use std::collections::HashMap;
use crate::ast::{FunctionDecl, Item, SchemeDecl, StructDecl};
use crate::normalizer::{NormalizedFile, geom::Point2};

pub mod expr;
mod eval;

// ── Public types ──────────────────────────────────────────────────────────────

/// A single leaf tile ready for rasterization.
#[derive(Debug, Clone)]
pub struct RenderTile {
    /// World-space vertices in CCW order.
    pub polygon: Vec<Point2>,
    /// RGBA color, each component in \[0.0, 1.0\].
    pub color: [f64; 4],
    /// Recursion depth at which this tile was produced (root = 0).
    pub depth: u32,
}

/// The flat collection of leaf tiles produced by `evaluate`.
pub struct RenderTree {
    pub tiles: Vec<RenderTile>,
}

/// Configuration for the evaluator.
pub struct EvalConfig {
    /// Stop expanding at this depth and emit the tile as a leaf.
    pub max_depth: u32,
    /// Seed for the per-tile deterministic RNG.
    pub rng_seed: u64,
    /// Stop expanding when the tile's world-space scale falls below this value.
    /// `None` means no size cutoff (depth-only stopping).
    pub min_size: Option<f64>,
}

/// A runtime value in the evaluator.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Float(f64),
    Bool(bool),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
    Vec4([f64; 4]),
    Color([f64; 4]),
    Perm(Vec<u32>),
    GroupElem { group: String, element: String },
    /// Ordered list — elements are `Option<Value>` so `none` may appear inline.
    List(Vec<Option<Value>>),
    /// Value struct instance.
    Struct {
        ty: String,
        fields: HashMap<String, Option<Value>>,
    },
    /// Instantiated `scheme` carrying immutable params and per-tile state.
    Scheme {
        ty: String,
        params: HashMap<String, Option<Value>>,
        state: HashMap<String, Option<Value>>,
    },
}

/// Collected declarations available to expression & statement evaluation.
pub struct DeclTables {
    pub functions: HashMap<String, FunctionDecl>,
    pub structs: HashMap<String, StructDecl>,
    pub schemes: HashMap<String, SchemeDecl>,
}

// ── Entry point ───────────────────────────────────────────────────────────────

/// Evaluate a normalized pattern and return all leaf tiles.
pub fn evaluate(nf: &NormalizedFile, cfg: &EvalConfig) -> RenderTree {
    let pattern = match nf.file.items.iter().find_map(|i| {
        if let Item::Pattern(p) = &i.node { Some(p) } else { None }
    }) {
        Some(p) => p,
        None => return RenderTree { tiles: vec![] },
    };

    let tables = build_decl_tables(nf);
    let root_tile = pattern.root.0.node.clone();
    let initial_state = eval::init_pattern_state(pattern, &tables);

    let identity = crate::normalizer::geom::IDENTITY_TRANSFORM;
    let mut tiles = Vec::new();
    eval::expand(
        &root_tile,
        &identity,
        initial_state,
        0,
        nf,
        cfg,
        &tables,
        &mut tiles,
    );

    RenderTree { tiles }
}

fn build_decl_tables(nf: &NormalizedFile) -> DeclTables {
    let mut functions = HashMap::new();
    let mut structs = HashMap::new();
    let mut schemes = HashMap::new();
    for item in &nf.file.items {
        match &item.node {
            Item::Function(f) => { functions.insert(f.name.0.node.clone(), f.clone()); }
            Item::Struct(s)   => { structs.insert(s.name.0.node.clone(), s.clone()); }
            Item::Scheme(s)   => { schemes.insert(s.name.0.node.clone(), s.clone()); }
            _ => {}
        }
    }
    DeclTables { functions, structs, schemes }
}
