/// Normalizer: steps 2–8 of the `.frac` normalization pipeline.
///
/// Entry point: `normalize(file) -> Result<NormalizedFile, Vec<NormalizeError>>`

use std::collections::HashMap;
use crate::ast::{File, Item, Span, SymmetryGroup};

pub mod geom;
pub mod geom_eval;
mod symmetry;
pub(crate) mod topology;
pub mod typecheck;
mod acyclicity;
mod group_perm;
pub mod stages;
mod canonicalize;

pub use geom::Point2;
pub use geom_eval::{eval_standalone_scalar, resolve_file_geometry, resolve_file_geometry_preview};
pub use topology::{preview_partition, PartitionPreview, PreviewFace};
pub use typecheck::Type;
pub use stages::{
    LeafChannel, NormalizedField, NormalizedMethod, NormalizedParam, NormalizedScheme,
    NormalizedStruct, ParamStage, PatternInterface,
};

// ── Output types ──────────────────────────────────────────────────────────────

/// All derived data for a single tile type.
pub struct NormalizedTile {
    /// Inferred or declared symmetry group.
    pub symmetry: SymmetryGroup,
    /// Canonical affine-invariant tuple (§3.3); length = max(0, 2n − 6).
    pub invariants: Vec<f64>,
    /// Group-element ↔ vertex-permutation map (step 7).
    pub group_perm: Vec<GroupPermEntry>,
}

pub struct GroupPermEntry {
    /// Human-readable element name, e.g. `"r90"`, `"fh"`.
    pub name: String,
    /// `perm[i]` = the index of original canonical vertex i after applying
    /// this group element.
    pub perm: Vec<usize>,
}

/// All derived data for a single partition.
pub struct NormalizedPartition {
    pub children: Vec<ChildInfo>,
}

/// Derived data for one child slot in a partition.
pub struct ChildInfo {
    /// Name of the tile type this child matches.
    pub tile_type: String,
    /// Polygon vertices in CCW order, in the parent tile's coordinate space.
    pub polygon: Vec<Point2>,
    /// Affine transform [a,b,c,d,e,f] mapping the child tile's canonical polygon
    /// to its actual position inside the parent.
    pub similarity_transform: [f64; 6],
    /// Index of the polygon vertex that corresponds to canonical vertex 0 of the
    /// child tile type (the "anchor vertex").
    pub anchor_vertex: usize,
    /// Normalizer-assigned canonical index (stable across re-parses).
    pub index: u32,
    /// Author-assigned name, if provided via `child N = name`.
    pub name: Option<String>,
    /// Exact curved boundary edges of this child face in parent canonical space
    /// (rotated to start at `anchor_vertex`). Empty when all edges are straight.
    pub edge_curves: Vec<crate::warp::CurveEdge>,
    /// Optional non-affine boundary-conforming warp (`CoonsQuad` / `CurvedTri`) mapping
    /// the child tile's canonical domain bijectively onto this curved face.
    /// `None` when all edges are straight (pure affine fast path).
    pub curve_warp: Option<crate::warp::WarpChain>,
    /// True when this child came from a `peel (dx, dy)` infinite-space remainder declaration.
    pub is_peel: bool,
}

/// The complete output of a successful normalization pass.
pub struct NormalizedFile {
    /// Canonicalized (reformatted) source file.
    pub file: File,
    /// Per-tile derived data.
    pub tiles: HashMap<String, NormalizedTile>,
    /// Per-partition derived data.
    pub partitions: HashMap<(String, String), NormalizedPartition>,
    /// Function names in topological order (callees before callers).
    pub function_order: Vec<String>,
    /// Derived metadata for declared `struct` types (v2).
    pub structs: HashMap<String, NormalizedStruct>,
    /// Derived metadata for declared `scheme` abstractions (v2).
    pub schemes: HashMap<String, NormalizedScheme>,
    /// Stage & UI interface analysis for the file's `pattern`, if present (v2).
    pub pattern_interface: Option<PatternInterface>,
}

// ── Error type ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub enum NormalizeError {
    DuplicateTile { name: String, span: Span },
    DuplicatePartition { tile: String, name: String, span: Span },
    TileWithoutPartition { name: String, span: Span },
    UnknownTile { name: String, span: Span },
    UnknownPartition { tile: String, name: String, span: Span },
    InconsistentSymmetry {
        tile: String,
        declared: SymmetryGroup,
        inferred: SymmetryGroup,
        span: Span,
    },
    NoTileMatch { partition: (String, String), child_index: usize, polygon: Vec<Point2>, span: Span },
    /// The declared cuts do not partition the parent tile (child areas don't
    /// sum to the parent area — e.g. a cut doesn't reach the boundary, or two
    /// declared vertices coincide).
    PartitionIncomplete { partition: (String, String), reason: String, span: Span },
    ChildNameOutOfRange {
        partition: (String, String),
        declared_index: u32,
        child_count: usize,
        span: Span,
    },
    DuplicateFunction { name: String, span: Span },
    DuplicateVertex { partition: (String, String), name: String, span: Span },
    DuplicateState { name: String, span: Span },
    DuplicateParameter { func: String, name: String, span: Span },
    TypeMismatch { expected: String, found: String, span: Span },
    NullableColor { component: &'static str, span: Span },
    RecursiveFunction { cycle: Vec<String>, span: Span },
    UnknownFunction { name: String, span: Span },
    UnknownVariable { name: String, span: Span },
    InvalidSlotOrder { span: Span, reason: String },
    /// A `group.element` literal whose group or member name is not valid
    /// per §9.1 (e.g. `d3.r60`).
    InvalidGroupElement { literal: String, reason: String, span: Span },
    /// An `alignment` element that the child's tile does not have as a
    /// symmetry; the evaluator would silently ignore it.
    AlignmentNotASymmetry { literal: String, tile: String, available: Vec<String>, span: Span },
    WrongArgCount { func: String, expected: usize, found: usize, span: Span },
    InvalidPartitionVertex {
        partition: (String, String),
        name: String,
        reason: String,
        span: Span,
    },
    /// `[]` literal whose element type can't be determined.
    AmbiguousEmptyList { span: Span },
    /// `[a, b, ...]` literal whose elements have differing types.
    ListElementTypeMismatch { expected: String, found: String, span: Span },
    /// A construct the parser accepts (per spec) but the normalizer does not
    /// yet implement. See `spec_deviations.md`.
    Unsupported { feature: &'static str, span: Span },
    // ── v2 struct / scheme errors ───────────────────────────────────────────
    DuplicateStruct { name: String, span: Span },
    DuplicateScheme { name: String, span: Span },
    DuplicateField { owner: String, name: String, span: Span },
    DuplicateMethod { owner: String, name: String, span: Span },
    UnknownType { name: String, span: Span },
    UnknownScheme { name: String, span: Span },
    UnknownField { ty: String, field: String, span: Span },
    UnknownMethod { ty: String, method: String, span: Span },
    ImmutableParam { name: String, span: Span },
    UnknownParam { owner: String, name: String, span: Span },
    MissingRequiredArg { func: String, param: String, span: Span },
    MissingShade { scheme: String, span: Span },
    CyclicStruct { cycle: Vec<String>, span: Span },
    MutabilityMismatch { ty: String, method: String, expected_mut: bool, span: Span },
}

impl std::fmt::Display for NormalizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateTile { name, .. } => write!(f, "duplicate tile '{name}'"),
            Self::DuplicatePartition { tile, name, .. } => write!(f, "duplicate partition '{tile}.{name}'"),
            Self::TileWithoutPartition { name, .. } => write!(f, "tile '{name}' has no partition (§3.1)"),
            Self::UnknownTile { name, .. } => write!(f, "unknown tile '{name}'"),
            Self::UnknownPartition { tile, name, .. } => write!(f, "unknown partition '{tile}.{name}'"),
            Self::InconsistentSymmetry { tile, declared, inferred, .. } =>
                write!(f, "tile '{tile}': declared symmetry {declared:?} is inconsistent with inferred {inferred:?}"),
            Self::PartitionIncomplete { partition, reason, .. } => {
                write!(f, "partition '{}.{}' is incomplete: {reason}", partition.0, partition.1)
            }
            Self::NoTileMatch { partition, child_index, polygon, .. } => {
                write!(f, "partition '{}.{}' child {child_index}: no tile type matches this polygon (vertices: [", partition.0, partition.1)?;
                for (i, p) in polygon.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "({:.4}, {:.4})", p[0], p[1])?;
                }
                write!(f, "]")?;
                let inv = geom::compute_affine_invariants(polygon);
                write!(f, ", invariants: [")?;
                for (i, v) in inv.iter().enumerate() {
                    if i > 0 { write!(f, ", ")?; }
                    write!(f, "{v:.6}")?;
                }
                write!(f, "])")
            }
            Self::ChildNameOutOfRange { partition, declared_index, child_count, .. } =>
                write!(f, "partition '{}.{}': child index {declared_index} out of range (partition has {child_count} children)", partition.0, partition.1),
            Self::DuplicateFunction { name, .. } => write!(f, "duplicate function '{name}'"),
            Self::DuplicateVertex { partition, name, .. } =>
                write!(f, "partition '{}.{}': duplicate vertex name '{name}'", partition.0, partition.1),
            Self::DuplicateState { name, .. } => write!(f, "duplicate state variable '{name}'"),
            Self::DuplicateParameter { func, name, .. } =>
                write!(f, "function '{func}': duplicate parameter '{name}'"),
            Self::TypeMismatch { expected, found, .. } =>
                write!(f, "type mismatch: expected {expected}, found {found}"),
            Self::NullableColor { component, .. } =>
                write!(f, "color component '{component}' may be `none`"),
            Self::RecursiveFunction { cycle, .. } =>
                write!(f, "recursive functions: {:?}", cycle),
            Self::UnknownFunction { name, .. } => write!(f, "unknown function '{name}'"),
            Self::UnknownVariable { name, .. } => write!(f, "unknown variable '{name}'"),
            Self::InvalidSlotOrder { reason, .. } => write!(f, "invalid slot_order: {reason}"),
            Self::WrongArgCount { func, expected, found, .. } =>
                write!(f, "function '{func}': expected {expected} args, found {found}"),
            Self::InvalidGroupElement { literal, reason, .. } =>
                write!(f, "invalid group element '{literal}': {reason}"),
            Self::AlignmentNotASymmetry { literal, tile, available, .. } =>
                write!(f, "'{literal}' is not a symmetry of tile '{tile}' (available: {}); \
                           this alignment would be ignored", available.join(", ")),
            Self::InvalidPartitionVertex { partition, name, reason, .. } =>
                write!(f, "partition '{}.{}' vertex '{name}': {reason}", partition.0, partition.1),
            Self::AmbiguousEmptyList { .. } =>
                write!(f, "empty list `[]` has no inferrable element type"),
            Self::ListElementTypeMismatch { expected, found, .. } =>
                write!(f, "list element type mismatch: expected {expected}, found {found}"),
            Self::Unsupported { feature, .. } =>
                write!(f, "unsupported feature: {feature} (see spec_deviations.md)"),
            Self::DuplicateStruct { name, .. } =>
                write!(f, "duplicate struct '{name}'"),
            Self::DuplicateScheme { name, .. } =>
                write!(f, "duplicate scheme '{name}'"),
            Self::DuplicateField { owner, name, .. } =>
                write!(f, "'{owner}': duplicate field/param '{name}'"),
            Self::DuplicateMethod { owner, name, .. } =>
                write!(f, "'{owner}': duplicate method '{name}'"),
            Self::UnknownType { name, .. } =>
                write!(f, "unknown type '{name}'"),
            Self::UnknownScheme { name, .. } =>
                write!(f, "unknown scheme '{name}'"),
            Self::UnknownField { ty, field, .. } =>
                write!(f, "type '{ty}' has no field '{field}'"),
            Self::UnknownMethod { ty, method, .. } =>
                write!(f, "type '{ty}' has no method '{method}'"),
            Self::ImmutableParam { name, .. } =>
                write!(f, "cannot assign to immutable param '{name}'"),
            Self::UnknownParam { owner, name, .. } =>
                write!(f, "'{owner}' has no parameter named '{name}'"),
            Self::MissingRequiredArg { func, param, .. } =>
                write!(f, "call to '{func}' missing required argument '{param}'"),
            Self::MissingShade { scheme, .. } =>
                write!(f, "scheme '{scheme}' does not define a `shade` block"),
            Self::CyclicStruct { cycle, .. } =>
                write!(f, "cyclic struct definition: {:?}", cycle),
            Self::MutabilityMismatch { ty, method, expected_mut, .. } => {
                if *expected_mut {
                    write!(f, "'{ty}.{method}' is a pure `fn` and cannot be called as a mutating statement")
                } else {
                    write!(f, "'{ty}.{method}' is a `mut fn` and cannot be called inside an expression")
                }
            }
        }
    }
}

// ── Entry point ───────────────────────────────────────────────────────────────

/// Normalize a parsed `.frac` file.
///
/// On success returns a `NormalizedFile` with all derived data.
/// On failure returns all errors encountered (the normalizer continues through
/// errors where possible to report as many issues as it can in one pass).
pub fn normalize(mut file: File) -> Result<NormalizedFile, Vec<NormalizeError>> {
    let mut errors: Vec<NormalizeError> = Vec::new();

    check_unsupported(&file, &mut errors);

    // Check for duplicate tile / partition names.
    check_duplicates(&file, &mut errors);

    // Step 1.5: evaluate symbolic / parametric geometry expressions in declaration order
    // (including cross-partition parent / child / sibling references).
    geom_eval::resolve_file_geometry(&mut file, &mut errors);

    // Step 2: infer / validate symmetries.
    let tile_symmetries = symmetry::infer_symmetries(&file, &mut errors);

    // Build a deterministic list of (tile name, canonical polygon) in source
    // declaration order.  Used by topology for affine matching — the first
    // declared tile whose canonical can be affine-mapped onto a face wins.
    let tile_canonicals: Vec<(String, Vec<Point2>)> = file.items.iter()
        .filter_map(|item| match &item.node {
            Item::Tile(t) => {
                let pts: Vec<Point2> = t.canonical.iter()
                    .map(|p| [p.node.x, p.node.y])
                    .collect();
                Some((t.name.0.node.clone(), pts))
            }
            _ => None,
        })
        .collect();

    // Step 3: compute affine invariants for every tile (§3.3).
    let tile_invariants: std::collections::HashMap<String, Vec<f64>> = tile_canonicals.iter()
        .map(|(name, pts)| (name.clone(), geom::compute_affine_invariants(pts)))
        .collect();

    // Step 3: compute partition topology.
    let partitions = topology::compute_partitions(
        &file,
        &tile_canonicals,
        &mut errors,
    );

    // Step 6: function & struct acyclicity.
    let function_order = acyclicity::check_acyclicity(&file, &mut errors);
    acyclicity::check_struct_acyclicity(&file, &mut errors);

    // Step 7: group ↔ perm mappings. Computed before type-checking so
    // alignment literals can be checked against each child tile's table.
    let tile_gp = group_perm::compute(&file, &tile_symmetries, &mut errors);

    // Step 5: type-check expressions, structs, schemes, and pattern rules.
    typecheck::check(&file, &partitions, &tile_gp, &mut errors);

    // Step 8: canonicalize (sort items, round coords, reformat).
    let canonical_file = canonicalize::canonicalize(file);

    if !errors.is_empty() {
        return Err(errors);
    }

    // Step 9 (v2): build struct/scheme metadata and GPU/UI stage analysis.
    let (structs, schemes, pattern_interface) = stages::analyze(&canonical_file);

    // Assemble NormalizedFile.
    let mut tiles = HashMap::new();
    for (name, sym) in tile_symmetries {
        let gp = tile_gp.get(&name).map(|v| v.iter().map(|e| GroupPermEntry {
            name: e.name.clone(),
            perm: e.perm.clone(),
        }).collect()).unwrap_or_default();
        let invariants = tile_invariants.get(&name).cloned().unwrap_or_default();
        tiles.insert(name, NormalizedTile { symmetry: sym, invariants, group_perm: gp });
    }

    Ok(NormalizedFile {
        file: canonical_file,
        tiles,
        partitions,
        function_order,
        structs,
        schemes,
        pattern_interface,
    })
}

// ── Helpers ───────────────────────────────────────────────────────────────────

fn check_duplicates(file: &File, errors: &mut Vec<NormalizeError>) {
    let mut seen_tiles: HashMap<String, Span> = HashMap::new();
    let mut seen_parts: HashMap<(String, String), Span> = HashMap::new();
    let mut seen_structs: HashMap<String, Span> = HashMap::new();
    let mut seen_schemes: HashMap<String, Span> = HashMap::new();
    let mut seen_fns: HashMap<String, Span> = HashMap::new();
    let mut seen_patterns: u32 = 0;

    for item in &file.items {
        match &item.node {
            Item::Tile(t) => {
                let name = t.name.0.node.clone();
                let span = t.name.0.span;
                if seen_tiles.insert(name.clone(), span).is_some() {
                    errors.push(NormalizeError::DuplicateTile { name, span });
                }
            }
            Item::Partition(p) => {
                let key = (p.tile.0.node.clone(), p.name.0.node.clone());
                let span = p.name.0.span;
                if seen_parts.insert(key.clone(), span).is_some() {
                    errors.push(NormalizeError::DuplicatePartition {
                        tile: key.0,
                        name: key.1,
                        span,
                    });
                }
                // §5.2: duplicate edge/interior/child names within a partition
                check_partition_duplicates(p, errors);
            }
            Item::Struct(s) => {
                let name = s.name.0.node.clone();
                let span = s.name.0.span;
                if seen_structs.insert(name.clone(), span).is_some() {
                    errors.push(NormalizeError::DuplicateStruct { name: name.clone(), span });
                }
                let mut seen_fields: HashMap<String, Span> = HashMap::new();
                for f in &s.fields {
                    let fname = f.node.name.0.node.clone();
                    let fspan = f.node.name.0.span;
                    if seen_fields.insert(fname.clone(), fspan).is_some() {
                        errors.push(NormalizeError::DuplicateField {
                            owner: name.clone(),
                            name: fname,
                            span: fspan,
                        });
                    }
                }
                check_method_duplicates(&name, &s.methods, errors);
            }
            Item::Scheme(s) => {
                let name = s.name.0.node.clone();
                let span = s.name.0.span;
                if seen_schemes.insert(name.clone(), span).is_some() {
                    errors.push(NormalizeError::DuplicateScheme { name: name.clone(), span });
                }
                let mut seen_members: HashMap<String, Span> = HashMap::new();
                if let Some(params) = &s.params {
                    for pm in &params.node.params {
                        let pname = pm.node.name.0.node.clone();
                        let pspan = pm.node.name.0.span;
                        if seen_members.insert(pname.clone(), pspan).is_some() {
                            errors.push(NormalizeError::DuplicateField {
                                owner: name.clone(),
                                name: pname,
                                span: pspan,
                            });
                        }
                    }
                }
                if let Some(state) = &s.state {
                    for sv in &state.node.vars {
                        let vname = sv.node.name.0.node.clone();
                        let vspan = sv.node.name.0.span;
                        if seen_members.insert(vname.clone(), vspan).is_some() {
                            errors.push(NormalizeError::DuplicateField {
                                owner: name.clone(),
                                name: vname,
                                span: vspan,
                            });
                        }
                    }
                }
                check_method_duplicates(&name, &s.methods, errors);
            }
            Item::Function(f) => {
                let name = f.name.0.node.clone();
                let span = f.name.0.span;
                if seen_fns.insert(name.clone(), span).is_some() {
                    errors.push(NormalizeError::DuplicateFunction { name, span });
                }
                // §5.2: duplicate parameter names within a function
                let mut seen_params: HashMap<String, Span> = HashMap::new();
                for param in &f.params {
                    let pname = param.node.name.0.node.clone();
                    let pspan = param.node.name.0.span;
                    if seen_params.insert(pname.clone(), pspan).is_some() {
                        errors.push(NormalizeError::DuplicateParameter {
                            func: f.name.0.node.clone(),
                            name: pname,
                            span: pspan,
                        });
                    }
                }
            }
            Item::Pattern(pat) => {
                seen_patterns += 1;
                if seen_patterns > 1 {
                    // DuplicatePattern is not a separate error variant yet.
                }
                // §5.2: duplicate state/param/use alias names in pattern scope
                let mut seen_vars: HashMap<String, Span> = HashMap::new();
                if let Some(params) = &pat.params {
                    for pm in &params.node.params {
                        let pname = pm.node.name.0.node.clone();
                        let pspan = pm.node.name.0.span;
                        if seen_vars.insert(pname.clone(), pspan).is_some() {
                            errors.push(NormalizeError::DuplicateState { name: pname, span: pspan });
                        }
                    }
                }
                for u in &pat.uses {
                    let aname = u.node.alias.0.node.clone();
                    let aspan = u.node.alias.0.span;
                    if seen_vars.insert(aname.clone(), aspan).is_some() {
                        errors.push(NormalizeError::DuplicateState { name: aname, span: aspan });
                    }
                }
                for sv in &pat.state.node.vars {
                    let vname = sv.node.name.0.node.clone();
                    let vspan = sv.node.name.0.span;
                    if seen_vars.insert(vname.clone(), vspan).is_some() {
                        errors.push(NormalizeError::DuplicateState { name: vname, span: vspan });
                    }
                }
            }
        }
    }

    // §3.1 / §5.2: every declared tile must have at least one partition
    // whose head names that tile. Class-headed partitions
    // (`tile.class.partition`) do not satisfy this requirement on their
    // own — they apply by affine class, not by name.
    let mut tiles_with_partition: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    for item in &file.items {
        if let Item::Partition(p) = &item.node {
            if !p.tile_is_class {
                tiles_with_partition.insert(p.tile.0.node.clone());
            }
        }
    }
    for (name, span) in &seen_tiles {
        if !tiles_with_partition.contains(name) {
            errors.push(NormalizeError::TileWithoutPartition {
                name: name.clone(),
                span: *span,
            });
        }
    }
}

/// Surface spec-deviation features (parsed but not implemented) as
/// `Unsupported` errors instead of silently no-oping. Tracked in
/// `spec_deviations.md`.
fn check_unsupported(file: &File, errors: &mut Vec<NormalizeError>) {
    use crate::ast::RuleBody;
    fn walk_rule(body: &crate::ast::Spanned<RuleBody>, errors: &mut Vec<NormalizeError>) {
        match &body.node {
            RuleBody::If { then_branch, else_branch, .. } => {
                walk_rule(then_branch, errors);
                walk_rule(else_branch, errors);
            }
            RuleBody::Substitute(sub) => {
                for inj in &sub.node.child_injections {
                    if inj.node.tile_override.is_some() {
                        errors.push(NormalizeError::Unsupported {
                            feature: "child tile override (§7.3.4)",
                            span: inj.span,
                        });
                    }
                }
            }
        }
    }
    for item in &file.items {
        match &item.node {
            Item::Partition(p) => {
                if p.tile_is_class {
                    errors.push(NormalizeError::Unsupported {
                        feature: "class-headed partition (§3.4)",
                        span: p.tile.0.span,
                    });
                }
                // §4.6 child tile-type override is parsed but not yet
                // enforced; existing patterns (e.g. gold_spiral) declare
                // overrides that happen to agree with topology inference,
                // so silently accept rather than erroring. See
                // spec_deviations.md.
            }
            Item::Pattern(pat) => {
                for rule in &pat.rules {
                    if rule.node.tile_is_class {
                        errors.push(NormalizeError::Unsupported {
                            feature: "class-level rule (§7.3.1)",
                            span: rule.node.tile.0.span,
                        });
                    }
                    walk_rule(&rule.node.body, errors);
                }
            }
            _ => {}
        }
    }
}

fn check_method_duplicates(
    owner: &str,
    methods: &[crate::ast::Spanned<crate::ast::MethodDecl>],
    errors: &mut Vec<NormalizeError>,
) {
    let mut seen_methods: HashMap<String, Span> = HashMap::new();
    for m in methods {
        let mname = m.node.name.0.node.clone();
        let mspan = m.node.name.0.span;
        if seen_methods.insert(mname.clone(), mspan).is_some() {
            errors.push(NormalizeError::DuplicateMethod {
                owner: owner.to_string(),
                name: mname.clone(),
                span: mspan,
            });
        }
        let mut seen_params: HashMap<String, Span> = HashMap::new();
        for param in &m.node.params {
            let pname = param.node.name.0.node.clone();
            let pspan = param.node.name.0.span;
            if seen_params.insert(pname.clone(), pspan).is_some() {
                errors.push(NormalizeError::DuplicateParameter {
                    func: format!("{owner}.{mname}"),
                    name: pname,
                    span: pspan,
                });
            }
        }
    }
}

fn check_partition_duplicates(part: &crate::ast::PartitionDecl, errors: &mut Vec<NormalizeError>) {
    let key = (part.tile.0.node.clone(), part.name.0.node.clone());
    let mut seen: HashMap<String, Span> = HashMap::new();

    // Edge and interior vertex names share a namespace.
    for pv in &part.vertices {
        let vname = pv.node.name.0.node.clone();
        let vspan = pv.node.name.0.span;
        if seen.insert(vname.clone(), vspan).is_some() {
            errors.push(NormalizeError::DuplicateVertex {
                partition: key.clone(),
                name: vname,
                span: vspan,
            });
        }
    }

    // Child name bindings also live in the partition scope.
    let mut seen_child_names: HashMap<String, Span> = HashMap::new();
    for cn in &part.child_names {
        if let Some(ref nm) = cn.node.name {
            let cname = nm.0.node.clone();
            let cspan = nm.0.span;
            if seen_child_names.insert(cname.clone(), cspan).is_some() {
                errors.push(NormalizeError::DuplicateVertex {
                    partition: key.clone(),
                    name: cname,
                    span: cspan,
                });
            }
        }
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    #[test]
    fn test_normalize_empty_file() {
        let (file, _) = parse("");
        assert!(normalize(file).is_ok());
    }

    #[test]
    fn test_tile_without_partition_error() {
        // §3.1: a tile with no partition is rejected.
        let src = "tile quad { sides 4 canonical (0,0) (1,0) (1,1) (0,1) symmetry d4 }";
        let (file, _) = parse(src);
        let Err(errs) = normalize(file) else { panic!("tile without partition must error") };
        assert!(errs.iter().any(|e| matches!(e, NormalizeError::TileWithoutPartition { name, .. } if name == "quad")));
    }

    #[test]
    fn test_duplicate_tile_error() {
        let src = "tile a { sides 3 canonical (0,0) (1,0) (0.5,1) }\ntile a { sides 3 canonical (0,0) (1,0) (0.5,1) }";
        let (file, _) = parse(src);
        let Err(errs) = normalize(file) else { panic!("duplicate tile must error") };
        assert!(errs.iter().any(|e| matches!(e, NormalizeError::DuplicateTile { .. })));
    }
}
