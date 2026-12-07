/// Type-checking + nullability inference (step 5).
///
/// Every expression has a `Type` (Float | Bool | GroupElem | Perm) and a
/// `Nullable` flag (does it evaluate to `none` for some inputs?).
///
/// Rules:
///  - Literals are non-nullable with their concrete type.
///  - State variables are always nullable (they are `Option<T>`).
///  - Arithmetic/group ops propagate nullability from their arguments.
///  - `x ? default` yields the type of x with non-nullable result if `default`
///    is non-nullable.
///  - Color components must be Float and non-nullable (hard error).
///  - `slot_order` / `alignment` expressions must be `Perm` or `GroupElem`.
///  - State updates and child injections must match the variable's type.
///
/// This pass does NOT attempt to be a full Hindley-Milner inference; it
/// propagates concrete types bottom-up and reports mismatches.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use crate::ast::*;
use super::{GroupPermEntry, NormalizeError, NormalizedPartition};

#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    Float,
    Bool,
    GroupElem(SymmetryGroup),
    Perm(u32), // Perm(n) — a permutation of n items
    TileRef,   // §10.1 — a tile-type identifier
    /// `list(T)` — §10.5. Element type is `None` for the empty literal whose
    /// element type couldn't be determined (recovery only; an error is emitted
    /// at the literal site).
    List(Option<Box<Type>>),
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Type::Float => write!(f, "float"),
            Type::Bool => write!(f, "bool"),
            Type::GroupElem(g) => write!(f, "group_elem({g:?})"),
            Type::Perm(n) => write!(f, "perm({n})"),
            Type::TileRef => write!(f, "tile_ref"),
            Type::List(Some(t)) => write!(f, "list({t})"),
            Type::List(Option::None) => write!(f, "list(?)"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Nullable { Yes, No }

impl Nullable {
    fn or(self, other: Nullable) -> Nullable {
        if self == Nullable::Yes || other == Nullable::Yes { Nullable::Yes } else { Nullable::No }
    }
}

type Env = HashMap<String, (Type, Nullable)>;

/// Argument signature of one function instantiation: the (type, nullability)
/// of each argument at the call site.
type ArgSig = Vec<(Type, Nullable)>;

/// File-wide context shared by every `infer_expr` call.
///
/// Functions have no declared types, so they are treated as generic: each
/// call site types the callee's body with its parameters bound to the
/// argument types (§6 — the body sees only its parameters), and the result
/// becomes the call's type. Results are memoized per (function, ArgSig).
pub struct Ctx<'a> {
    tile_names: HashSet<String>,
    /// Per-tile group-element → vertex-permutation tables (from `group_perm`).
    group_perm: &'a HashMap<String, Vec<GroupPermEntry>>,
    functions: HashMap<&'a str, &'a FunctionDecl>,
    /// Memoized return types; linear scan since `Type` isn't `Hash`.
    fn_cache: RefCell<HashMap<&'a str, Vec<(ArgSig, (Type, Nullable))>>>,
    /// Functions whose body is currently being typed — guards against
    /// recursion, which the acyclicity pass reports separately.
    in_progress: RefCell<HashSet<&'a str>>,
    /// Errors already reported from inside function bodies, so a body
    /// instantiated with several ArgSigs doesn't report the same error twice.
    reported_body_errors: RefCell<HashSet<String>>,
}

pub fn check(
    file: &File,
    partitions: &HashMap<(String, String), NormalizedPartition>,
    group_perm: &HashMap<String, Vec<GroupPermEntry>>,
    errors: &mut Vec<NormalizeError>,
) {
    // Collect tile names for §10.2 tile-ref literal resolution (§5.4 step 3).
    let tile_names: HashSet<String> = file.items.iter()
        .filter_map(|item| match &item.node {
            Item::Tile(t) => Some(t.name.0.node.clone()),
            _ => None,
        })
        .collect();

    // First declaration wins; duplicates are reported elsewhere.
    let mut functions: HashMap<&str, &FunctionDecl> = HashMap::new();
    for item in &file.items {
        if let Item::Function(f) = &item.node {
            functions.entry(f.name.0.node.as_str()).or_insert(f);
        }
    }

    let ctx = Ctx {
        tile_names,
        group_perm,
        functions,
        fn_cache: RefCell::new(HashMap::new()),
        in_progress: RefCell::new(HashSet::new()),
        reported_body_errors: RefCell::new(HashSet::new()),
    };

    for item in &file.items {
        if let Item::Pattern(pat) = &item.node {
            check_pattern(pat, partitions, &ctx, errors);
        }
    }
}

/// Type a call to user function `name` with the given argument signature.
/// Reports unknown-function and arity errors at `call_span`.
fn infer_call<'a>(
    name: &str,
    call_span: Span,
    sig: ArgSig,
    ctx: &Ctx<'a>,
    errors: &mut Vec<NormalizeError>,
) -> (Type, Nullable) {
    const RECOVERY: (Type, Nullable) = (Type::Float, Nullable::Yes);

    let Some(&decl) = ctx.functions.get(name) else {
        errors.push(NormalizeError::UnknownFunction { name: name.to_string(), span: call_span });
        return RECOVERY;
    };
    if decl.params.len() != sig.len() {
        errors.push(NormalizeError::WrongArgCount {
            func: name.to_string(),
            expected: decl.params.len(),
            found: sig.len(),
            span: call_span,
        });
        return RECOVERY;
    }
    let key: &'a str = decl.name.0.node.as_str();

    if let Some(entries) = ctx.fn_cache.borrow().get(key) {
        if let Some((_, result)) = entries.iter().find(|(s, _)| *s == sig) {
            return result.clone();
        }
    }
    // Recursive call: acyclicity reports the cycle; don't loop forever.
    if !ctx.in_progress.borrow_mut().insert(key) {
        return RECOVERY;
    }

    let body_env: Env = decl.params.iter()
        .map(|p| p.0.node.clone())
        .zip(sig.iter().cloned())
        .collect();
    let mut body_errors = Vec::new();
    let result = infer_expr(&decl.body.node, &body_env, ctx, &mut body_errors);

    ctx.in_progress.borrow_mut().remove(key);
    {
        let mut reported = ctx.reported_body_errors.borrow_mut();
        for e in body_errors {
            if reported.insert(format!("{e:?}")) {
                errors.push(e);
            }
        }
    }
    ctx.fn_cache.borrow_mut().entry(key).or_default().push((sig, result.clone()));
    result
}

fn check_pattern(
    pat: &PatternDecl,
    partitions: &HashMap<(String, String), NormalizedPartition>,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) {
    // Build environment from state block.
    // Variables default to (Float, Nullable::Yes); initial exprs refine the type.
    let mut env: Env = HashMap::new();
    for sv in &pat.state.node.vars {
        let name = sv.node.name.0.node.clone();
        let (ty, nullable) = match &sv.node.initial {
            None => (Type::Float, Nullable::Yes),
            Some(init) => {
                let (ty, n) = infer_expr(&init.node, &env, ctx, errors);
                (ty, n)
            }
        };
        env.insert(name, (ty, nullable));
    }

    // Check color expression — all 4 components must be (Float, No).
    for (comp, expr) in [
        ("r", &pat.color.node.r),
        ("g", &pat.color.node.g),
        ("b", &pat.color.node.b),
        ("a", &pat.color.node.a),
    ] {
        let (ty, nullable) = infer_expr(&expr.node, &env, ctx, errors);
        if ty != Type::Float {
            errors.push(NormalizeError::TypeMismatch {
                expected: "float".into(),
                found: ty.to_string(),
                span: expr.span,
            });
        }
        if nullable == Nullable::Yes {
            errors.push(NormalizeError::NullableColor { component: comp, span: expr.span });
        }
    }

    // Check rules.
    for rule in &pat.rules {
        let tile_name = rule.node.tile.0.node.clone();
        if !ctx.tile_names.contains(&tile_name) {
            errors.push(NormalizeError::UnknownTile {
                name: tile_name.clone(),
                span: rule.node.tile.0.span,
            });
        }
        check_rule_body(&rule.node.body, &env, partitions, ctx, &tile_name, errors);
    }
}

fn check_rule_body(
    body: &Spanned<RuleBody>,
    env: &Env,
    partitions: &HashMap<(String, String), NormalizedPartition>,
    ctx: &Ctx,
    tile_name: &str,
    errors: &mut Vec<NormalizeError>,
) {
    match &body.node {
        RuleBody::If { condition, then_branch, else_branch } => {
            let (ty, _) = infer_expr(&condition.node, env, ctx, errors);
            if ty != Type::Bool {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "bool".into(),
                    found: ty.to_string(),
                    span: condition.span,
                });
            }
            check_rule_body(then_branch, env, partitions, ctx, tile_name, errors);
            check_rule_body(else_branch, env, partitions, ctx, tile_name, errors);
        }
        RuleBody::Substitute(sub) => {
            check_substitution(&sub.node, env, partitions, ctx, errors);
        }
    }
}

fn check_substitution(
    sub: &Substitution,
    env: &Env,
    partitions: &HashMap<(String, String), NormalizedPartition>,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) {
    // Validate the substitution targets a real tile and partition.
    let sub_tile = &sub.tile.0.node;
    let sub_part = &sub.partition.0.node;
    if !ctx.tile_names.contains(sub_tile) {
        errors.push(NormalizeError::UnknownTile {
            name: sub_tile.clone(),
            span: sub.tile.0.span,
        });
    } else if !partitions.contains_key(&(sub_tile.clone(), sub_part.clone())) {
        errors.push(NormalizeError::UnknownPartition {
            tile: sub_tile.clone(),
            name: sub_part.clone(),
            span: sub.partition.0.span,
        });
    }

    // Apply tile-level updates sequentially (each update visible to subsequent ones).
    let mut env = env.clone();

    for upd in &sub.updates {
        let var_name = &upd.node.var.0.node;
        let (ty, nullable) = infer_expr(&upd.node.value.node, &env, ctx, errors);
        if let Some((expected_ty, _)) = env.get(var_name.as_str()) {
            if *expected_ty != ty {
                errors.push(NormalizeError::TypeMismatch {
                    expected: expected_ty.to_string(),
                    found: ty.to_string(),
                    span: upd.node.value.span,
                });
            }
        }
        env.insert(var_name.clone(), (ty, nullable));
    }

    // Build child context env: add child.index and child.canonical_orientation.
    let mut child_env = env.clone();
    child_env.insert("_child_index".into(), (Type::Float, Nullable::No));
    // canonical_orientation type is inferred as GroupElem — we use Float as a
    // stand-in since we don't know the tile type's symmetry group here.
    child_env.insert("_child_orientation".into(), (Type::Float, Nullable::No));

    // Check child injections.
    for inj in &sub.child_injections {
        for upd in &inj.node.updates {
            let var_name = &upd.node.var.0.node;
            let (ty, _) = infer_expr(&upd.node.value.node, &child_env, ctx, errors);
            if let Some((expected_ty, _)) = env.get(var_name.as_str()) {
                if *expected_ty != ty {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: expected_ty.to_string(),
                        found: ty.to_string(),
                        span: upd.node.value.span,
                    });
                }
            }
        }
        // Alignment expression, if present, must be Perm or GroupElem.
        if let Some(align) = &inj.node.alignment {
            let (ty, _) = infer_expr(&align.node, &child_env, ctx, errors);
            if !matches!(ty, Type::Perm(_) | Type::GroupElem(_)) {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "perm or group_elem".into(),
                    found: ty.to_string(),
                    span: align.span,
                });
            }
            check_alignment_elements(sub, &inj.node.child.node, align, partitions, ctx, errors);
        }
        // tile_override expression, if present, must be TileRef.
        if let Some(tile_ov) = &inj.node.tile_override {
            let (ty, _) = infer_expr(&tile_ov.node, &child_env, ctx, errors);
            if ty != Type::TileRef {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "tile_ref".into(),
                    found: ty.to_string(),
                    span: tile_ov.span,
                });
            }
        }
    }

    // Check slot_order expressions — must be Perm or GroupElem.
    for so in &sub.slot_orders {
        let (ty, _) = infer_expr(&so.node.value.node, &env, ctx, errors);
        if !matches!(ty, Type::Perm(_) | Type::GroupElem(_)) {
            errors.push(NormalizeError::InvalidSlotOrder {
                span: so.node.value.span,
                reason: format!("expected perm or group_elem, found {ty}"),
            });
        }
    }
}

/// Infer the type and nullability of an expression, reporting errors for
/// obvious type mismatches.  Returns (Type::Float, Nullable::Yes) as the
/// "error recovery" type so downstream checks can continue.
pub fn infer_expr(
    expr: &Expr,
    env: &Env,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) -> (Type, Nullable) {
    use Expr::*;
    match expr {
        // Literals
        Float(_)   => (Type::Float, Nullable::No),
        Bool(_)    => (Type::Bool,  Nullable::No),
        None       => (Type::Float, Nullable::Yes), // `none` is polymorphic; use Float as default
        GroupElem { group, element } => {
            let g = check_group_literal(group, element, errors)
                .unwrap_or(SymmetryGroup::Trivial); // recovery
            (Type::GroupElem(g), Nullable::No)
        }
        PermLiteral(elems) => (Type::Perm(elems.len() as u32), Nullable::No),

        // Variable access — resolves per §5.4: params/state first, then tile names.
        Var(vref) => {
            let name = &vref.0.node;
            match env.get(name.as_str()) {
                Some((ty, n)) => (ty.clone(), *n),
                Option::None => {
                    // §5.4 step 3: bare tile name → tile_ref (non-nullable)
                    if ctx.tile_names.contains(name.as_str()) {
                        (Type::TileRef, Nullable::No)
                    } else {
                        (Type::Float, Nullable::Yes) // unknown — acyclicity pass will catch
                    }
                }
            }
        }

        // Built-in geometric inputs — Float, non-nullable
        PosX | PosY | Scale | Orientation | Shear | Stretch | Depth | Random => {
            (Type::Float, Nullable::No)
        }
        ChildIndex => (Type::Float, Nullable::No),
        // canonical_orientation is a group element — we use Float as a stand-in
        ChildCanonicalOrientation => (Type::Float, Nullable::No),

        // Arithmetic — Float in, Float out; propagate nullability
        Neg(e)  => { let (_, n) = infer_expr(&e.node, env, ctx, errors); (Type::Float, n) }
        Add(a,b)|Sub(a,b)|Mul(a,b)|Div(a,b) => {
            let (ta, na) = infer_expr(&a.node, env, ctx, errors);
            let (tb, nb) = infer_expr(&b.node, env, ctx, errors);
            expect_float_or_group(a.span, &ta, errors);
            expect_float_or_group(b.span, &tb, errors);
            (ta, na.or(nb))
        }

        // Math functions — Float → Float
        Sin(e)|Cos(e)|Exp(e)|Sqrt(e)|Abs(e)|Log(e) => {
            let (ty, n) = infer_expr(&e.node, env, ctx, errors);
            if ty != Type::Float { errors.push(NormalizeError::TypeMismatch {
                expected: "float".into(), found: ty.to_string(), span: e.span });
            }
            (Type::Float, n)
        }

        Lerp(a, b, t) => {
            let (_, na) = infer_expr(&a.node, env, ctx, errors);
            let (_, nb) = infer_expr(&b.node, env, ctx, errors);
            let (_, nt) = infer_expr(&t.node, env, ctx, errors);
            (Type::Float, na.or(nb).or(nt))
        }
        Clamp(x, lo, hi) => {
            let (_, nx) = infer_expr(&x.node, env, ctx, errors);
            let (_, nl) = infer_expr(&lo.node, env, ctx, errors);
            let (_, nh) = infer_expr(&hi.node, env, ctx, errors);
            (Type::Float, nx.or(nl).or(nh))
        }

        // Null coalescing: `x ? default`
        NullCoalesce(x, default) => {
            let (tx, _) = infer_expr(&x.node, env, ctx, errors);
            let (_, nd) = infer_expr(&default.node, env, ctx, errors);
            (tx, nd)
        }

        // Comparisons → Bool
        Lt(a,b)|Gt(a,b)|Le(a,b)|Ge(a,b) => {
            let (_, na) = infer_expr(&a.node, env, ctx, errors);
            let (_, nb) = infer_expr(&b.node, env, ctx, errors);
            (Type::Bool, na.or(nb))
        }
        Eq(a,b)|Ne(a,b) => {
            let (_, na) = infer_expr(&a.node, env, ctx, errors);
            let (_, nb) = infer_expr(&b.node, env, ctx, errors);
            (Type::Bool, na.or(nb))
        }

        // Logic → Bool
        And(a,b)|Or(a,b) => {
            let (_, na) = infer_expr(&a.node, env, ctx, errors);
            let (_, nb) = infer_expr(&b.node, env, ctx, errors);
            (Type::Bool, na.or(nb))
        }
        Not(e) => { let (_, n) = infer_expr(&e.node, env, ctx, errors); (Type::Bool, n) }

        // Conditional — branches must agree on type
        If { condition, then_expr, else_expr } => {
            let (_, nc) = infer_expr(&condition.node, env, ctx, errors);
            let (tt, nt) = infer_expr(&then_expr.node, env, ctx, errors);
            let (_, ne) = infer_expr(&else_expr.node, env, ctx, errors);
            (tt, nc.or(nt).or(ne))
        }

        // Group / perm operations
        Compose(a, b) => {
            let (ta, na) = infer_expr(&a.node, env, ctx, errors);
            let (_, nb) = infer_expr(&b.node, env, ctx, errors);
            (ta, na.or(nb))
        }
        Inverse(e) => {
            let (ty, n) = infer_expr(&e.node, env, ctx, errors);
            (ty, n)
        }

        // User-defined function call — type the callee's body against the
        // argument types (see `Ctx`).
        Call { func, args } => {
            let sig: ArgSig = args.iter()
                .map(|arg| infer_expr(&arg.node, env, ctx, errors))
                .collect();
            infer_call(&func.0.node, func.0.span, sig, ctx, errors)
        }

        // List literal — homogeneous element type required.
        ListLiteral(elems) => {
            if elems.is_empty() {
                errors.push(NormalizeError::AmbiguousEmptyList {
                    span: Span { start: 0, end: 0 },
                });
                return (Type::List(Option::None), Nullable::No);
            }
            let (first_ty, mut nullable) = infer_expr(&elems[0].node, env, ctx, errors);
            for e in elems.iter().skip(1) {
                let (ty, n) = infer_expr(&e.node, env, ctx, errors);
                if ty != first_ty {
                    errors.push(NormalizeError::ListElementTypeMismatch {
                        expected: first_ty.to_string(),
                        found: ty.to_string(),
                        span: e.span,
                    });
                }
                nullable = nullable.or(n);
            }
            // The list itself is non-nullable; individual elements may be `none`
            // but that's captured per-element at evaluation.
            let _ = nullable;
            (Type::List(Some(Box::new(first_ty))), Nullable::No)
        }
        // Indexing: `x[i]` — x must be list, i must be float; result is element
        // type with nullability Yes (out-of-range yields `none`).
        Index(x, i) => {
            let (tx, nx) = infer_expr(&x.node, env, ctx, errors);
            let (ti, _) = infer_expr(&i.node, env, ctx, errors);
            if ti != Type::Float {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "float".into(),
                    found: ti.to_string(),
                    span: i.span,
                });
            }
            let elem = match tx {
                Type::List(Some(inner)) => *inner,
                Type::List(Option::None) => Type::Float, // recovery; AmbiguousEmptyList already reported
                other => {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: "list".into(),
                        found: other.to_string(),
                        span: x.span,
                    });
                    Type::Float
                }
            };
            let _ = nx;
            (elem, Nullable::Yes)
        }
        // `len(x)` — x must be list, result is float.
        Len(x) => {
            let (tx, nx) = infer_expr(&x.node, env, ctx, errors);
            if !matches!(tx, Type::List(_)) {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "list".into(),
                    found: tx.to_string(),
                    span: x.span,
                });
            }
            (Type::Float, nx)
        }
        // `concat(a, b)` — both must be lists with compatible element type.
        Concat(a, b) => {
            let (ta, na) = infer_expr(&a.node, env, ctx, errors);
            let (tb, nb) = infer_expr(&b.node, env, ctx, errors);
            let result = match (&ta, &tb) {
                (Type::List(Some(ea)), Type::List(Some(eb))) => {
                    if ea != eb {
                        errors.push(NormalizeError::TypeMismatch {
                            expected: ta.to_string(),
                            found: tb.to_string(),
                            span: b.span,
                        });
                    }
                    ta.clone()
                }
                (Type::List(Some(_)), Type::List(Option::None)) => ta.clone(),
                (Type::List(Option::None), Type::List(Some(_))) => tb.clone(),
                (Type::List(Option::None), Type::List(Option::None)) => Type::List(Option::None),
                (Type::List(_), other) | (other, Type::List(_)) => {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: "list".into(),
                        found: other.to_string(),
                        span: b.span,
                    });
                    ta.clone()
                }
                _ => {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: "list".into(),
                        found: ta.to_string(),
                        span: a.span,
                    });
                    Type::List(Option::None)
                }
            };
            (result, na.or(nb))
        }
        // `append(x, e)` — x must be list(T), e must be T.
        Append(x, elem) => {
            let (tx, nx) = infer_expr(&x.node, env, ctx, errors);
            let (te, ne) = infer_expr(&elem.node, env, ctx, errors);
            let result = match &tx {
                Type::List(Some(inner)) => {
                    if **inner != te {
                        errors.push(NormalizeError::TypeMismatch {
                            expected: inner.to_string(),
                            found: te.to_string(),
                            span: elem.span,
                        });
                    }
                    tx.clone()
                }
                Type::List(Option::None) => Type::List(Some(Box::new(te))),
                other => {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: "list".into(),
                        found: other.to_string(),
                        span: x.span,
                    });
                    Type::List(Some(Box::new(te)))
                }
            };
            (result, nx.or(ne))
        }

    }
}

fn expect_float_or_group(span: Span, ty: &Type, errors: &mut Vec<NormalizeError>) {
    match ty {
        Type::Float | Type::GroupElem(_) | Type::Perm(_) => {}
        Type::Bool | Type::TileRef | Type::List(_) => errors.push(NormalizeError::TypeMismatch {
            expected: "float or group_elem".into(),
            found: ty.to_string(),
            span,
        }),
    }
}

/// Parse a group name per §9.1: `trivial`, `cN` or `dN` with N ≥ 1.
fn parse_group_name(s: &str) -> Option<SymmetryGroup> {
    if s == "trivial" { return Some(SymmetryGroup::Trivial); }
    let order = |rest: &str| rest.parse::<u32>().ok().filter(|&n| n >= 1);
    if let Some(n) = s.strip_prefix('d').and_then(order) {
        return Some(SymmetryGroup::Dihedral(n));
    }
    if let Some(n) = s.strip_prefix('c').and_then(order) {
        return Some(SymmetryGroup::Cyclic(n));
    }
    None
}

/// Member names of a group per §9.1 (same naming as `group_perm`).
fn group_members(g: &SymmetryGroup) -> Vec<String> {
    let mut names = vec!["identity".to_string()];
    let k = match g {
        SymmetryGroup::Trivial => 1,
        SymmetryGroup::Cyclic(k) | SymmetryGroup::Dihedral(k) => *k,
    };
    names.extend((1..k).map(|i| format!("r{}", i * 360 / k)));
    if let SymmetryGroup::Dihedral(k) = g {
        names.extend((0..*k).map(|j| format!("fv{j}")));
    }
    names
}

/// Validate a `group.element` literal against §9.1, reporting
/// `InvalidGroupElement` if the group name or member name is unknown.
/// Returns the group if the literal is valid.
fn check_group_literal(
    group: &Spanned<String>,
    element: &Spanned<String>,
    errors: &mut Vec<NormalizeError>,
) -> Option<SymmetryGroup> {
    let literal = format!("{}.{}", group.node, element.node);
    let Some(g) = parse_group_name(&group.node) else {
        errors.push(NormalizeError::InvalidGroupElement {
            literal,
            reason: format!("unknown group `{}` (expected `trivial`, `cN` or `dN`)", group.node),
            span: group.span,
        });
        return None;
    };
    let members = group_members(&g);
    if !members.contains(&element.node) {
        errors.push(NormalizeError::InvalidGroupElement {
            literal,
            reason: format!("`{}` has no element `{}` (members: {})",
                group.node, element.node, members.join(", ")),
            span: element.span,
        });
        return None;
    }
    Some(g)
}

/// Group-element literals an alignment expression can evaluate to: the
/// expression itself, or either branch of an `if` / `?`. Literals reached
/// through function calls or `compose`/`inverse` are not followed.
fn alignment_literals<'e>(expr: &'e Spanned<Expr>, out: &mut Vec<&'e Spanned<Expr>>) {
    match &expr.node {
        Expr::GroupElem { .. } => out.push(expr),
        Expr::If { then_expr, else_expr, .. } => {
            alignment_literals(then_expr, out);
            alignment_literals(else_expr, out);
        }
        Expr::NullCoalesce(x, default) => {
            alignment_literals(x, out);
            alignment_literals(default, out);
        }
        _ => {}
    }
}

/// Report alignment literals that the evaluator would silently ignore
/// because the child's tile has no such symmetry (its `group_perm` table,
/// which is what the evaluator looks the element name up in, lacks it).
fn check_alignment_elements(
    sub: &Substitution,
    child_ref: &ChildRef,
    align: &Spanned<Expr>,
    partitions: &HashMap<(String, String), NormalizedPartition>,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) {
    let key = (sub.tile.0.node.clone(), sub.partition.0.node.clone());
    let Some(part) = partitions.get(&key) else { return };
    let Some(child) = part.children.iter().find(|c| match child_ref {
        ChildRef::Index(i) => c.index == *i,
        ChildRef::Name(n) => c.name.as_deref() == Some(n.0.node.as_str()),
    }) else { return };
    let Some(table) = ctx.group_perm.get(&child.tile_type) else { return };

    let mut literals = Vec::new();
    alignment_literals(align, &mut literals);
    for lit in literals {
        let Expr::GroupElem { group, element } = &lit.node else { continue };
        // Malformed literals were already reported by `infer_expr`.
        if parse_group_name(&group.node)
            .map_or(true, |g| !group_members(&g).contains(&element.node))
        {
            continue;
        }
        if !table.iter().any(|e| e.name == element.node) {
            errors.push(NormalizeError::AlignmentNotASymmetry {
                literal: format!("{}.{}", group.node, element.node),
                tile: child.tile_type.clone(),
                available: table.iter().map(|e| e.name.clone()).collect(),
                span: lit.span,
            });
        }
    }
}
