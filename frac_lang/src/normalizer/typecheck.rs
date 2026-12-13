/// Type-checking + nullability inference (step 5).
///
/// Supports both v1 `.frac` files (untyped state, `color (r, g, b, a)`) and
/// v2 constructs (`vec2`/`vec3`/`vec4`/`color`, `struct`, `scheme`, `params`,
/// `use`, `on_split`, `shade`, `let`, statements, and child-subset selectors).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use crate::ast::*;
use super::{GroupPermEntry, NormalizeError, NormalizedPartition};

#[derive(Clone, Debug, PartialEq)]
pub enum Type {
    Float,
    Bool,
    Vec2,
    Vec3,
    Vec4,
    Color,
    GroupElem(SymmetryGroup),
    Perm(u32), // Perm(n) — a permutation of n items
    TileRef,   // §10.1 — a tile-type identifier
    /// `list(T)` — §10.5. Element type is `None` for the empty literal whose
    /// element type couldn't be determined (recovery only; an error is emitted
    /// at the literal site).
    List(Option<Box<Type>>),
    /// User-defined value `struct`.
    Struct(String),
    /// Instantiated `scheme` abstraction.
    Scheme(String),
}

impl Type {
    pub fn is_numeric_or_vec(&self) -> bool {
        matches!(self, Type::Float | Type::Vec2 | Type::Vec3 | Type::Vec4 | Type::Color)
    }

    pub fn is_color_like(&self) -> bool {
        matches!(self, Type::Color | Type::Vec4)
    }
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Type::Float => write!(f, "float"),
            Type::Bool => write!(f, "bool"),
            Type::Vec2 => write!(f, "vec2"),
            Type::Vec3 => write!(f, "vec3"),
            Type::Vec4 => write!(f, "vec4"),
            Type::Color => write!(f, "color"),
            Type::GroupElem(g) => write!(f, "group_elem({g:?})"),
            Type::Perm(n) => write!(f, "perm({n})"),
            Type::TileRef => write!(f, "tile_ref"),
            Type::List(Some(t)) => write!(f, "list({t})"),
            Type::List(Option::None) => write!(f, "list(?)"),
            Type::Struct(s) => write!(f, "{s}"),
            Type::Scheme(s) => write!(f, "{s}"),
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
type ArgSig = Vec<(Type, Nullable)>;

#[derive(Clone, Debug)]
struct StructInfo<'a> {
    fields: HashMap<String, (Type, Nullable)>,
    methods: HashMap<String, &'a MethodDecl>,
}

#[derive(Clone, Debug)]
struct SchemeInfo<'a> {
    decl: &'a SchemeDecl,
    params: HashMap<String, (Type, Nullable)>,
    state: HashMap<String, (Type, Nullable)>,
    methods: HashMap<String, &'a MethodDecl>,
}

#[derive(Clone, Copy, Debug)]
enum SelfOwner<'a> {
    Struct(&'a str),
    Scheme(&'a str),
}

pub struct Ctx<'a> {
    tile_names: HashSet<String>,
    group_perm: &'a HashMap<String, Vec<GroupPermEntry>>,
    functions: HashMap<&'a str, &'a FunctionDecl>,
    structs: HashMap<&'a str, StructInfo<'a>>,
    schemes: HashMap<&'a str, SchemeInfo<'a>>,
    fn_cache: RefCell<HashMap<String, Vec<(ArgSig, (Type, Nullable))>>>,
    in_progress: RefCell<HashSet<String>>,
    reported_body_errors: RefCell<HashSet<String>>,
}

pub fn check(
    file: &File,
    partitions: &HashMap<(String, String), NormalizedPartition>,
    group_perm: &HashMap<String, Vec<GroupPermEntry>>,
    errors: &mut Vec<NormalizeError>,
) {
    let tile_names: HashSet<String> = file.items.iter()
        .filter_map(|item| match &item.node {
            Item::Tile(t) => Some(t.name.0.node.clone()),
            _ => None,
        })
        .collect();

    let mut functions: HashMap<&str, &FunctionDecl> = HashMap::new();
    let mut struct_decls: HashMap<&str, &StructDecl> = HashMap::new();
    let mut scheme_decls: HashMap<&str, &SchemeDecl> = HashMap::new();

    for item in &file.items {
        match &item.node {
            Item::Function(f) => { functions.entry(f.name.0.node.as_str()).or_insert(f); }
            Item::Struct(s)   => { struct_decls.entry(s.name.0.node.as_str()).or_insert(s); }
            Item::Scheme(s)   => { scheme_decls.entry(s.name.0.node.as_str()).or_insert(s); }
            _ => {}
        }
    }

    let known_structs: HashSet<&str> = struct_decls.keys().copied().collect();

    // Pre-populate struct & scheme member signatures (first pass, using type
    // annotations or literal-based inference for untyped defaults).
    let mut structs: HashMap<&str, StructInfo> = HashMap::new();
    for (&name, &decl) in &struct_decls {
        let mut fields = HashMap::new();
        for f in &decl.fields {
            let fname = f.node.name.0.node.clone();
            let (ty, null) = if let Some(te) = &f.node.ty {
                resolve_type_expr(&te.node, te.span, &known_structs, errors)
            } else {
                (Type::Float, Nullable::No)
            };
            fields.insert(fname, (ty, null));
        }
        let mut methods = HashMap::new();
        for m in &decl.methods {
            methods.entry(m.node.name.0.node.clone()).or_insert(&m.node);
        }
        structs.insert(name, StructInfo { fields, methods });
    }

    let mut schemes: HashMap<&str, SchemeInfo> = HashMap::new();
    for (&name, &decl) in &scheme_decls {
        let mut params = HashMap::new();
        if let Some(pb) = &decl.params {
            for pm in &pb.node.params {
                let pname = pm.node.name.0.node.clone();
                let (ty, _) = if let Some(te) = &pm.node.ty {
                    resolve_type_expr(&te.node, te.span, &known_structs, errors)
                } else {
                    (Type::Float, Nullable::No)
                };
                params.insert(pname, (ty, Nullable::No));
            }
        }
        let mut state = HashMap::new();
        if let Some(sb) = &decl.state {
            for sv in &sb.node.vars {
                let vname = sv.node.name.0.node.clone();
                let (ty, null) = if let Some(te) = &sv.node.ty {
                    let (t, n) = resolve_type_expr(&te.node, te.span, &known_structs, errors);
                    let null = if n == Nullable::Yes {
                        Nullable::Yes
                    } else if sv.node.initial.is_none() && !matches!(t, Type::Struct(_)) {
                        Nullable::Yes
                    } else {
                        Nullable::No
                    };
                    (t, null)
                } else if sv.node.initial.is_some() {
                    (Type::Float, Nullable::No)
                } else {
                    (Type::Float, Nullable::Yes)
                };
                state.insert(vname, (ty, null));
            }
        }
        let mut methods = HashMap::new();
        for m in &decl.methods {
            methods.entry(m.node.name.0.node.clone()).or_insert(&m.node);
        }
        schemes.insert(name, SchemeInfo { decl, params, state, methods });
    }

    let mut ctx = Ctx {
        tile_names,
        group_perm,
        functions,
        structs,
        schemes,
        fn_cache: RefCell::new(HashMap::new()),
        in_progress: RefCell::new(HashSet::new()),
        reported_body_errors: RefCell::new(HashSet::new()),
    };

    // Refine untyped struct field defaults & scheme param/state defaults using full expr inference.
    let empty_env = Env::new();
    for (&name, &decl) in &struct_decls {
        let mut refined = HashMap::new();
        for f in &decl.fields {
            let fname = f.node.name.0.node.clone();
            if f.node.ty.is_none() {
                if let Some(def) = &f.node.default {
                    let inferred = infer_expr(&def.node, &empty_env, &ctx, errors);
                    refined.insert(fname, inferred);
                }
            }
        }
        if let Some(si) = ctx.structs.get_mut(name) {
            for (k, v) in refined { si.fields.insert(k, v); }
        }
    }

    for (&name, &decl) in &scheme_decls {
        let mut refined_params = HashMap::new();
        if let Some(pb) = &decl.params {
            for pm in &pb.node.params {
                if pm.node.ty.is_none() {
                    if let Some(def) = &pm.node.default {
                        let (ty, _) = infer_expr(&def.node, &empty_env, &ctx, errors);
                        refined_params.insert(pm.node.name.0.node.clone(), (ty, Nullable::No));
                    }
                }
            }
        }
        if let Some(si) = ctx.schemes.get_mut(name) {
            for (k, v) in refined_params { si.params.insert(k, v); }
        }
        let mut s_env: Env = ctx.schemes[name].params.clone();
        let mut refined_state = HashMap::new();
        if let Some(sb) = &decl.state {
            for sv in &sb.node.vars {
                let vname = sv.node.name.0.node.clone();
                if sv.node.ty.is_none() {
                    if let Some(init) = &sv.node.initial {
                        let inferred = infer_expr(&init.node, &s_env, &ctx, errors);
                        s_env.insert(vname.clone(), inferred.clone());
                        refined_state.insert(vname, inferred);
                    }
                } else if let Some(entry) = ctx.schemes[name].state.get(&vname).cloned() {
                    s_env.insert(vname, entry);
                }
            }
        }
        if let Some(si) = ctx.schemes.get_mut(name) {
            for (k, v) in refined_state { si.state.insert(k, v); }
        }
    }

    // Validate struct bodies & methods.
    for item in &file.items {
        if let Item::Struct(s) = &item.node {
            check_struct(s, &ctx, errors);
        }
    }

    // Validate scheme bodies, on_split, methods, and shade.
    for item in &file.items {
        if let Item::Scheme(s) = &item.node {
            check_scheme(s, &ctx, errors);
        }
    }

    // Validate pattern(s).
    for item in &file.items {
        if let Item::Pattern(pat) = &item.node {
            check_pattern(pat, partitions, &ctx, errors);
        }
    }
}

pub fn resolve_type_expr(
    te: &TypeExpr,
    span: Span,
    known_structs: &HashSet<&str>,
    errors: &mut Vec<NormalizeError>,
) -> (Type, Nullable) {
    let null = if te.nullable { Nullable::Yes } else { Nullable::No };
    let ty = match &te.kind {
        TypeExprKind::Float { .. } => Type::Float,
        TypeExprKind::Bool => Type::Bool,
        TypeExprKind::Vec2 => Type::Vec2,
        TypeExprKind::Vec3 => Type::Vec3,
        TypeExprKind::Vec4 => Type::Vec4,
        TypeExprKind::Color => Type::Color,
        TypeExprKind::Perm => Type::Perm(0),
        TypeExprKind::GroupElem(g) => Type::GroupElem(g.clone().unwrap_or(SymmetryGroup::Trivial)),
        TypeExprKind::TileRef => Type::TileRef,
        TypeExprKind::List(inner) => {
            let (it, _) = resolve_type_expr(inner, span, known_structs, errors);
            Type::List(Some(Box::new(it)))
        }
        TypeExprKind::Named(name) => {
            if known_structs.contains(name.as_str()) {
                Type::Struct(name.clone())
            } else {
                errors.push(NormalizeError::UnknownType { name: name.clone(), span });
                Type::Float
            }
        }
    };
    (ty, null)
}

fn known_struct_set<'a>(ctx: &'a Ctx<'a>) -> HashSet<&'a str> {
    ctx.structs.keys().copied().collect()
}

fn check_struct(s: &StructDecl, ctx: &Ctx, errors: &mut Vec<NormalizeError>) {
    let sname = s.name.0.node.as_str();
    let empty_env = Env::new();
    let ks = known_struct_set(ctx);

    for f in &s.fields {
        if let (Some(te), Some(def)) = (&f.node.ty, &f.node.default) {
            let (expected, _) = resolve_type_expr(&te.node, te.span, &ks, errors);
            let (found, _) = infer_expr(&def.node, &empty_env, ctx, errors);
            if !types_compatible(&expected, &found) {
                errors.push(NormalizeError::TypeMismatch {
                    expected: expected.to_string(),
                    found: found.to_string(),
                    span: def.span,
                });
            }
        }
    }

    let base_env = ctx.structs[sname].fields.clone();
    let immutable = HashSet::new();
    for m in &s.methods {
        check_method(&m.node, &base_env, &immutable, SelfOwner::Struct(sname), ctx, errors);
    }
}

fn check_scheme(s: &SchemeDecl, ctx: &Ctx, errors: &mut Vec<NormalizeError>) {
    let sname = s.name.0.node.as_str();
    let info = &ctx.schemes[sname];
    let ks = known_struct_set(ctx);
    let empty_env = Env::new();

    // Check param defaults.
    if let Some(pb) = &s.params {
        for pm in &pb.node.params {
            if let (Some(te), Some(def)) = (&pm.node.ty, &pm.node.default) {
                let (expected, _) = resolve_type_expr(&te.node, te.span, &ks, errors);
                let (found, _) = infer_expr(&def.node, &empty_env, ctx, errors);
                if !types_compatible(&expected, &found) {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: expected.to_string(),
                        found: found.to_string(),
                        span: def.span,
                    });
                }
            }
        }
    }

    // Build scheme member env (params + state) and track immutable params.
    let mut env: Env = info.params.clone();
    let immutable: HashSet<String> = info.params.keys().cloned().collect();

    if let Some(sb) = &s.state {
        for sv in &sb.node.vars {
            let vname = sv.node.name.0.node.clone();
            if let (Some(te), Some(init)) = (&sv.node.ty, &sv.node.initial) {
                let (expected, _) = resolve_type_expr(&te.node, te.span, &ks, errors);
                let (found, _) = infer_expr(&init.node, &env, ctx, errors);
                if !types_compatible(&expected, &found) {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: expected.to_string(),
                        found: found.to_string(),
                        span: init.span,
                    });
                }
            } else if let Some(init) = &sv.node.initial {
                infer_expr(&init.node, &env, ctx, errors);
            }
            if let Some(entry) = info.state.get(&vname).cloned() {
                env.insert(vname, entry);
            }
        }
    }

    if let Some(on_split) = &s.on_split {
        let mut split_env = env.clone();
        check_stmts(&on_split.node, &mut split_env, &immutable, Some(SelfOwner::Scheme(sname)), ctx, errors);
    }

    for m in &s.methods {
        check_method(&m.node, &env, &immutable, SelfOwner::Scheme(sname), ctx, errors);
    }

    if let Some(shade_expr) = &s.shade {
        let (ty, nullable) = infer_expr(&shade_expr.node, &env, ctx, errors);
        if !ty.is_color_like() {
            errors.push(NormalizeError::TypeMismatch {
                expected: "color or vec4".into(),
                found: ty.to_string(),
                span: shade_expr.span,
            });
        }
        if nullable == Nullable::Yes {
            errors.push(NormalizeError::NullableColor { component: "shade", span: shade_expr.span });
        }
    }
}

fn check_method(
    m: &MethodDecl,
    member_env: &Env,
    immutable_members: &HashSet<String>,
    owner: SelfOwner,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) {
    let ks = known_struct_set(ctx);
    let mut env = member_env.clone();
    let mut immutable = immutable_members.clone();

    for pm in &m.params {
        let pname = pm.node.name.0.node.clone();
        let (ty, null) = match (&pm.node.ty, &pm.node.default) {
            (Some(te), Some(def)) => {
                let (expected, n) = resolve_type_expr(&te.node, te.span, &ks, errors);
                let (found, _) = infer_expr(&def.node, &Env::new(), ctx, errors);
                if !types_compatible(&expected, &found) {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: expected.to_string(),
                        found: found.to_string(),
                        span: def.span,
                    });
                }
                (expected, n)
            }
            (Some(te), None) => resolve_type_expr(&te.node, te.span, &ks, errors),
            (None, Some(def)) => infer_expr(&def.node, &Env::new(), ctx, errors),
            (None, None) => (Type::Float, Nullable::No),
        };
        env.insert(pname.clone(), (ty, null));
        immutable.insert(pname);
    }

    match &m.body {
        MethodBody::Expr(expr) => {
            let (ty, _) = infer_expr(&expr.node, &env, ctx, errors);
            if let Some(ret) = &m.return_ty {
                let (expected, _) = resolve_type_expr(&ret.node, ret.span, &ks, errors);
                if !types_compatible(&expected, &ty) {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: expected.to_string(),
                        found: ty.to_string(),
                        span: expr.span,
                    });
                }
            }
        }
        MethodBody::Stmts(stmts) => {
            check_stmts(stmts, &mut env, &immutable, Some(owner), ctx, errors);
        }
    }
}

fn types_compatible(expected: &Type, found: &Type) -> bool {
    if expected == found { return true; }
    match (expected, found) {
        (Type::Perm(0), Type::Perm(_)) | (Type::Perm(_), Type::Perm(0)) => true,
        (Type::GroupElem(SymmetryGroup::Trivial), Type::GroupElem(_)) => true,
        (Type::Color, Type::Vec4) | (Type::Vec4, Type::Color) => true,
        (Type::List(Some(a)), Type::List(Some(b))) => types_compatible(a, b),
        (Type::List(_), Type::List(None)) | (Type::List(None), Type::List(_)) => true,
        _ => false,
    }
}

/// Bind positional & named call arguments against a parameter list.
fn check_and_bind_args(
    callee: &str,
    call_span: Span,
    param_decls: &[Spanned<FieldDecl>],
    args: &[Spanned<CallArg>],
    env: &Env,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) -> ArgSig {
    let ks = known_struct_set(ctx);
    let mut bound: Vec<Option<(Type, Nullable)>> = vec![None; param_decls.len()];
    let mut pos_idx = 0usize;

    for arg in args {
        let (arg_ty, arg_null) = infer_expr(&arg.node.value.node, env, ctx, errors);
        let slot = if let Some(ref arg_name) = arg.node.name {
            match param_decls.iter().position(|p| p.node.name.0.node == arg_name.0.node) {
                Some(idx) => idx,
                None => {
                    errors.push(NormalizeError::UnknownParam {
                        owner: callee.to_string(),
                        name: arg_name.0.node.clone(),
                        span: arg_name.0.span,
                    });
                    continue;
                }
            }
        } else {
            while pos_idx < bound.len() && bound[pos_idx].is_some() {
                pos_idx += 1;
            }
            if pos_idx >= param_decls.len() {
                errors.push(NormalizeError::WrongArgCount {
                    func: callee.to_string(),
                    expected: param_decls.len(),
                    found: args.len(),
                    span: call_span,
                });
                continue;
            }
            let idx = pos_idx;
            pos_idx += 1;
            idx
        };

        if let Some(te) = &param_decls[slot].node.ty {
            let (expected, _) = resolve_type_expr(&te.node, te.span, &ks, errors);
            if !types_compatible(&expected, &arg_ty) {
                errors.push(NormalizeError::TypeMismatch {
                    expected: expected.to_string(),
                    found: arg_ty.to_string(),
                    span: arg.node.value.span,
                });
            }
        }
        bound[slot] = Some((arg_ty, arg_null));
    }

    let mut sig = Vec::with_capacity(param_decls.len());
    for (i, p) in param_decls.iter().enumerate() {
        if let Some(entry) = bound[i].clone() {
            sig.push(entry);
        } else if let Some(def) = &p.node.default {
            sig.push(infer_expr(&def.node, &Env::new(), ctx, errors));
        } else {
            errors.push(NormalizeError::MissingRequiredArg {
                func: callee.to_string(),
                param: p.node.name.0.node.clone(),
                span: call_span,
            });
            sig.push((Type::Float, Nullable::Yes));
        }
    }
    sig
}

fn infer_call(
    name: &str,
    call_span: Span,
    args: &[Spanned<CallArg>],
    env: &Env,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) -> (Type, Nullable) {
    const RECOVERY: (Type, Nullable) = (Type::Float, Nullable::Yes);

    let Some(&decl) = ctx.functions.get(name) else {
        // Evaluate args so inner errors still surface.
        for a in args { infer_expr(&a.node.value.node, env, ctx, errors); }
        errors.push(NormalizeError::UnknownFunction { name: name.to_string(), span: call_span });
        return RECOVERY;
    };

    // Fast path for untyped positional-only legacy calls to preserve exact WrongArgCount diagnostic.
    let has_defaults = decl.params.iter().any(|p| p.node.default.is_some());
    let has_named = args.iter().any(|a| a.node.name.is_some());
    if !has_defaults && !has_named && decl.params.len() != args.len() {
        for a in args { infer_expr(&a.node.value.node, env, ctx, errors); }
        errors.push(NormalizeError::WrongArgCount {
            func: name.to_string(),
            expected: decl.params.len(),
            found: args.len(),
            span: call_span,
        });
        return RECOVERY;
    }

    let sig = check_and_bind_args(name, call_span, &decl.params, args, env, ctx, errors);
    let key = format!("fn:{name}");

    if let Some(entries) = ctx.fn_cache.borrow().get(&key) {
        if let Some((_, result)) = entries.iter().find(|(s, _)| *s == sig) {
            return result.clone();
        }
    }
    if !ctx.in_progress.borrow_mut().insert(key.clone()) {
        return RECOVERY;
    }

    let body_env: Env = decl.params.iter()
        .map(|p| p.node.name.0.node.clone())
        .zip(sig.iter().cloned())
        .collect();
    let mut body_errors = Vec::new();
    let result = infer_expr(&decl.body.node, &body_env, ctx, &mut body_errors);

    ctx.in_progress.borrow_mut().remove(&key);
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
    let ks = known_struct_set(ctx);
    let mut env: Env = HashMap::new();
    let mut immutable: HashSet<String> = HashSet::new();

    // 1. Pattern-level params (immutable uniforms).
    if let Some(pb) = &pat.params {
        for pm in &pb.node.params {
            let pname = pm.node.name.0.node.clone();
            let ty = match (&pm.node.ty, &pm.node.default) {
                (Some(te), Some(def)) => {
                    let (expected, _) = resolve_type_expr(&te.node, te.span, &ks, errors);
                    let (found, _) = infer_expr(&def.node, &env, ctx, errors);
                    if !types_compatible(&expected, &found) {
                        errors.push(NormalizeError::TypeMismatch {
                            expected: expected.to_string(),
                            found: found.to_string(),
                            span: def.span,
                        });
                    }
                    expected
                }
                (Some(te), None) => resolve_type_expr(&te.node, te.span, &ks, errors).0,
                (None, Some(def)) => infer_expr(&def.node, &env, ctx, errors).0,
                (None, None) => Type::Float,
            };
            env.insert(pname.clone(), (ty, Nullable::No));
            immutable.insert(pname);
        }
    }

    // 2. `use Scheme as alias { overrides... }`
    for u in &pat.uses {
        let sname = &u.node.scheme.0.node;
        let alias = u.node.alias.0.node.clone();
        if let Some(sinfo) = ctx.schemes.get(sname.as_str()) {
            for ov in &u.node.param_overrides {
                let pname = &ov.node.var.0.node;
                let (val_ty, _) = infer_expr(&ov.node.value.node, &env, ctx, errors);
                match sinfo.params.get(pname) {
                    Some((expected, _)) => {
                        if !types_compatible(expected, &val_ty) {
                            errors.push(NormalizeError::TypeMismatch {
                                expected: expected.to_string(),
                                found: val_ty.to_string(),
                                span: ov.node.value.span,
                            });
                        }
                    }
                    None => {
                        errors.push(NormalizeError::UnknownParam {
                            owner: sname.clone(),
                            name: pname.clone(),
                            span: ov.node.var.0.span,
                        });
                    }
                }
            }
            env.insert(alias, (Type::Scheme(sname.clone()), Nullable::No));
        } else {
            errors.push(NormalizeError::UnknownScheme {
                name: sname.clone(),
                span: u.node.scheme.0.span,
            });
        }
    }

    // 3. Pattern-level state variables.
    for sv in &pat.state.node.vars {
        let name = sv.node.name.0.node.clone();
        let (ty, nullable) = match (&sv.node.ty, &sv.node.initial) {
            (Some(te), Some(init)) => {
                let (expected, n) = resolve_type_expr(&te.node, te.span, &ks, errors);
                let (found, fn_null) = infer_expr(&init.node, &env, ctx, errors);
                if !types_compatible(&expected, &found) {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: expected.to_string(),
                        found: found.to_string(),
                        span: init.span,
                    });
                }
                (expected, n.or(fn_null))
            }
            (Some(te), None) => {
                let (expected, n) = resolve_type_expr(&te.node, te.span, &ks, errors);
                let null = if n == Nullable::Yes {
                    Nullable::Yes
                } else if matches!(expected, Type::Struct(_)) {
                    Nullable::No
                } else {
                    Nullable::Yes
                };
                (expected, null)
            }
            (None, Some(init)) => infer_expr(&init.node, &env, ctx, errors),
            (None, None) => (Type::Float, Nullable::Yes),
        };
        env.insert(name, (ty, nullable));
    }

    // 4. Shade / legacy color check.
    match &pat.shade.node {
        ShadeSpec::LegacyColor(ce) => {
            for (comp, expr) in [
                ("r", &ce.node.r),
                ("g", &ce.node.g),
                ("b", &ce.node.b),
                ("a", &ce.node.a),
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
        }
        ShadeSpec::Scheme(alias) => {
            let aname = &alias.0.node;
            match env.get(aname.as_str()) {
                Some((Type::Scheme(sname), _)) => {
                    if let Some(sinfo) = ctx.schemes.get(sname.as_str()) {
                        if sinfo.decl.shade.is_none() {
                            errors.push(NormalizeError::MissingShade {
                                scheme: sname.clone(),
                                span: alias.0.span,
                            });
                        }
                    }
                }
                _ => {
                    errors.push(NormalizeError::UnknownVariable {
                        name: aname.clone(),
                        span: alias.0.span,
                    });
                }
            }
        }
        ShadeSpec::Expr(expr) => {
            let (ty, nullable) = infer_expr(&expr.node, &env, ctx, errors);
            if !ty.is_color_like() {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "color or vec4".into(),
                    found: ty.to_string(),
                    span: expr.span,
                });
            }
            if nullable == Nullable::Yes {
                errors.push(NormalizeError::NullableColor { component: "shade", span: expr.span });
            }
        }
    }

    // 5. Rules.
    for rule in &pat.rules {
        let tile_name = rule.node.tile.0.node.clone();
        if !ctx.tile_names.contains(&tile_name) {
            errors.push(NormalizeError::UnknownTile {
                name: tile_name.clone(),
                span: rule.node.tile.0.span,
            });
        }
        check_rule_body(&rule.node.body, &env, &immutable, partitions, ctx, &tile_name, errors);
    }
}

fn check_rule_body(
    body: &Spanned<RuleBody>,
    env: &Env,
    immutable: &HashSet<String>,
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
            check_rule_body(then_branch, env, immutable, partitions, ctx, tile_name, errors);
            check_rule_body(else_branch, env, immutable, partitions, ctx, tile_name, errors);
        }
        RuleBody::Substitute(sub) => {
            check_substitution(&sub.node, env, immutable, partitions, ctx, errors);
        }
    }
}

fn check_substitution(
    sub: &Substitution,
    env: &Env,
    immutable: &HashSet<String>,
    partitions: &HashMap<(String, String), NormalizedPartition>,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) {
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

    // Tile-level statements.
    let mut env = env.clone();
    check_stmts(&sub.stmts, &mut env, immutable, None, ctx, errors);

    // Child context env.
    let mut child_base_env = env.clone();
    child_base_env.insert("_child_index".into(), (Type::Float, Nullable::No));
    child_base_env.insert("_child_orientation".into(), (Type::Float, Nullable::No));

    for inj in &sub.child_injections {
        let mut child_env = child_base_env.clone();
        check_stmts(&inj.node.stmts, &mut child_env, immutable, None, ctx, errors);

        if let Some(align) = &inj.node.alignment {
            let (ty, _) = infer_expr(&align.node, &child_env, ctx, errors);
            if !matches!(ty, Type::Perm(_) | Type::GroupElem(_)) {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "perm or group_elem".into(),
                    found: ty.to_string(),
                    span: align.span,
                });
            }
            check_alignment_elements(sub, &inj.node.selector.node, align, partitions, ctx, errors);
        }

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

fn check_stmts(
    stmts: &[Spanned<Stmt>],
    env: &mut Env,
    immutable: &HashSet<String>,
    self_owner: Option<SelfOwner>,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) {
    let mut local_immutable = immutable.clone();
    for stmt in stmts {
        match &stmt.node {
            Stmt::Let(lb) => {
                let (ty, null) = infer_expr(&lb.value.node, env, ctx, errors);
                env.insert(lb.name.0.node.clone(), (ty, null));
                local_immutable.insert(lb.name.0.node.clone());
            }
            Stmt::Assign { target, value } => {
                let (val_ty, val_null) = infer_expr(&value.node, env, ctx, errors);
                let base_name = &target.node.base.0.node;
                if local_immutable.contains(base_name) {
                    errors.push(NormalizeError::ImmutableParam {
                        name: base_name.clone(),
                        span: target.span,
                    });
                    continue;
                }
                if target.node.fields.is_empty() {
                    if let Some((expected_ty, _)) = env.get(base_name.as_str()).cloned() {
                        if !types_compatible(&expected_ty, &val_ty) {
                            errors.push(NormalizeError::TypeMismatch {
                                expected: expected_ty.to_string(),
                                found: val_ty.to_string(),
                                span: value.span,
                            });
                        } else {
                            env.insert(base_name.clone(), (expected_ty, val_null));
                        }
                    }
                    // Undeclared bare variable assignment is permitted (e.g. `deferred_in = true` in gold_spiral.frac).
                } else if let Some(expected_ty) = resolve_lvalue_type(&target.node, env, ctx, errors) {
                    if !types_compatible(&expected_ty, &val_ty) {
                        errors.push(NormalizeError::TypeMismatch {
                            expected: expected_ty.to_string(),
                            found: val_ty.to_string(),
                            span: value.span,
                        });
                    }
                }
            }
            Stmt::Call { receiver, method, args } => {
                let mname = &method.0.node;
                match receiver {
                    None => {
                        match self_owner {
                            Some(SelfOwner::Struct(sname)) => {
                                check_mut_method_call(sname, true, mname, method.0.span, stmt.span, args, env, ctx, errors);
                            }
                            Some(SelfOwner::Scheme(sname)) => {
                                check_mut_method_call(sname, false, mname, method.0.span, stmt.span, args, env, ctx, errors);
                            }
                            None => {
                                for a in args { infer_expr(&a.node.value.node, env, ctx, errors); }
                                errors.push(NormalizeError::UnknownFunction {
                                    name: mname.clone(),
                                    span: method.0.span,
                                });
                            }
                        }
                    }
                    Some(lv) => {
                        if local_immutable.contains(&lv.node.base.0.node) {
                            errors.push(NormalizeError::ImmutableParam {
                                name: lv.node.base.0.node.clone(),
                                span: lv.span,
                            });
                        }
                        if let Some(recv_ty) = resolve_lvalue_type(&lv.node, env, ctx, errors) {
                            match recv_ty {
                                Type::Struct(sname) => {
                                    check_mut_method_call(&sname, true, mname, method.0.span, stmt.span, args, env, ctx, errors);
                                }
                                Type::Scheme(sname) => {
                                    check_mut_method_call(&sname, false, mname, method.0.span, stmt.span, args, env, ctx, errors);
                                }
                                other => {
                                    for a in args { infer_expr(&a.node.value.node, env, ctx, errors); }
                                    errors.push(NormalizeError::UnknownMethod {
                                        ty: other.to_string(),
                                        method: mname.clone(),
                                        span: method.0.span,
                                    });
                                }
                            }
                        } else {
                            for a in args { infer_expr(&a.node.value.node, env, ctx, errors); }
                        }
                    }
                }
            }
            Stmt::If { condition, then_stmts, else_stmts } => {
                let (cty, _) = infer_expr(&condition.node, env, ctx, errors);
                if !matches!(cty, Type::Bool | Type::Float) {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: "bool".into(),
                        found: cty.to_string(),
                        span: condition.span,
                    });
                }
                let mut then_env = env.clone();
                check_stmts(then_stmts, &mut then_env, &local_immutable, self_owner, ctx, errors);
                let mut else_env = env.clone();
                check_stmts(else_stmts, &mut else_env, &local_immutable, self_owner, ctx, errors);
            }
        }
    }
}

fn check_mut_method_call(
    type_name: &str,
    is_struct: bool,
    method_name: &str,
    method_span: Span,
    call_span: Span,
    args: &[Spanned<CallArg>],
    env: &Env,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) {
    let mdecl = if is_struct {
        ctx.structs.get(type_name).and_then(|s| s.methods.get(method_name)).copied()
    } else {
        ctx.schemes.get(type_name).and_then(|s| s.methods.get(method_name)).copied()
    };
    let Some(m) = mdecl else {
        for a in args { infer_expr(&a.node.value.node, env, ctx, errors); }
        errors.push(NormalizeError::UnknownMethod {
            ty: type_name.to_string(),
            method: method_name.to_string(),
            span: method_span,
        });
        return;
    };
    if !m.is_mut {
        errors.push(NormalizeError::MutabilityMismatch {
            ty: type_name.to_string(),
            method: method_name.to_string(),
            expected_mut: true,
            span: method_span,
        });
    }
    let callee = format!("{type_name}.{method_name}");
    check_and_bind_args(&callee, call_span, &m.params, args, env, ctx, errors);
}

fn resolve_lvalue_type(
    lv: &LValue,
    env: &Env,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) -> Option<Type> {
    let base = &lv.base.0.node;
    let Some((mut cur_ty, _)) = env.get(base.as_str()).cloned() else {
        errors.push(NormalizeError::UnknownVariable {
            name: base.clone(),
            span: lv.base.0.span,
        });
        return None;
    };

    for field in &lv.fields {
        let fname = field.node.as_str();
        match cur_ty {
            Type::Vec2 if matches!(fname, "x" | "y" | "lo" | "hi") => cur_ty = Type::Float,
            Type::Vec3 if matches!(fname, "x" | "y" | "z" | "r" | "g" | "b") => cur_ty = Type::Float,
            Type::Vec4 | Type::Color if matches!(fname, "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a") => cur_ty = Type::Float,
            Type::Struct(ref sname) => {
                if let Some(sinfo) = ctx.structs.get(sname.as_str()) {
                    if let Some((fty, _)) = sinfo.fields.get(fname) {
                        cur_ty = fty.clone();
                    } else {
                        errors.push(NormalizeError::UnknownField {
                            ty: sname.clone(),
                            field: fname.to_string(),
                            span: field.span,
                        });
                        return None;
                    }
                } else {
                    return None;
                }
            }
            Type::Scheme(ref sname) => {
                if let Some(sinfo) = ctx.schemes.get(sname.as_str()) {
                    if sinfo.params.contains_key(fname) {
                        errors.push(NormalizeError::ImmutableParam {
                            name: format!("{base}.{fname}"),
                            span: field.span,
                        });
                        return None;
                    } else if let Some((fty, _)) = sinfo.state.get(fname) {
                        cur_ty = fty.clone();
                    } else {
                        errors.push(NormalizeError::UnknownField {
                            ty: sname.clone(),
                            field: fname.to_string(),
                            span: field.span,
                        });
                        return None;
                    }
                } else {
                    return None;
                }
            }
            other => {
                errors.push(NormalizeError::UnknownField {
                    ty: other.to_string(),
                    field: fname.to_string(),
                    span: field.span,
                });
                return None;
            }
        }
    }
    Some(cur_ty)
}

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
        None       => (Type::Float, Nullable::Yes),
        GroupElem { group, element } => {
            let g = check_group_literal(group, element, errors)
                .unwrap_or(SymmetryGroup::Trivial);
            (Type::GroupElem(g), Nullable::No)
        }
        PermLiteral(elems) => (Type::Perm(elems.len() as u32), Nullable::No),

        // Vector & color constructors
        Vec2(x, y) => {
            let nx = expect_scalar(x, env, ctx, errors);
            let ny = expect_scalar(y, env, ctx, errors);
            (Type::Vec2, nx.or(ny))
        }
        Vec3(x, y, z) => {
            let nx = expect_scalar(x, env, ctx, errors);
            let ny = expect_scalar(y, env, ctx, errors);
            let nz = expect_scalar(z, env, ctx, errors);
            (Type::Vec3, nx.or(ny).or(nz))
        }
        Vec4(x, y, z, w) => {
            let nx = expect_scalar(x, env, ctx, errors);
            let ny = expect_scalar(y, env, ctx, errors);
            let nz = expect_scalar(z, env, ctx, errors);
            let nw = expect_scalar(w, env, ctx, errors);
            (Type::Vec4, nx.or(ny).or(nz).or(nw))
        }
        Rgb(r, g, b) => {
            let nr = expect_scalar(r, env, ctx, errors);
            let ng = expect_scalar(g, env, ctx, errors);
            let nb = expect_scalar(b, env, ctx, errors);
            (Type::Color, nr.or(ng).or(nb))
        }
        Rgba(args) => {
            if args.len() == 2 {
                let (tc, nc) = infer_expr(&args[0].node, env, ctx, errors);
                if !matches!(tc, Type::Color | Type::Vec3 | Type::Vec4) {
                    errors.push(NormalizeError::TypeMismatch {
                        expected: "color or vec3".into(),
                        found: tc.to_string(),
                        span: args[0].span,
                    });
                }
                let na = expect_scalar(&args[1], env, ctx, errors);
                (Type::Color, nc.or(na))
            } else {
                let mut null = Nullable::No;
                for a in args { null = null.or(expect_scalar(a, env, ctx, errors)); }
                (Type::Color, null)
            }
        }

        StructInit { ty, fields } => {
            let sname = &ty.0.node;
            let Some(sinfo) = ctx.structs.get(sname.as_str()) else {
                for f in fields { infer_expr(&f.node.1.node, env, ctx, errors); }
                errors.push(NormalizeError::UnknownType { name: sname.clone(), span: ty.0.span });
                return (Type::Float, Nullable::Yes);
            };
            for f in fields {
                let fname = &f.node.0.0.node;
                let (fty, _) = infer_expr(&f.node.1.node, env, ctx, errors);
                match sinfo.fields.get(fname) {
                    Some((expected, _)) => {
                        if !types_compatible(expected, &fty) {
                            errors.push(NormalizeError::TypeMismatch {
                                expected: expected.to_string(),
                                found: fty.to_string(),
                                span: f.node.1.span,
                            });
                        }
                    }
                    Option::None => {
                        errors.push(NormalizeError::UnknownField {
                            ty: sname.clone(),
                            field: fname.clone(),
                            span: f.node.0.0.span,
                        });
                    }
                }
            }
            (Type::Struct(sname.clone()), Nullable::No)
        }

        FieldAccess(base, field) => {
            // If base is a bare unknown identifier (e.g. `x4.r90`), treat as a
            // malformed group-element literal per §9.1.
            if let Expr::Var(vref) = &base.node {
                if !env.contains_key(vref.0.node.as_str()) && !ctx.tile_names.contains(vref.0.node.as_str()) {
                    let g = check_group_literal(&vref.0, field, errors)
                        .unwrap_or(SymmetryGroup::Trivial);
                    return (Type::GroupElem(g), Nullable::No);
                }
            }
            let (bty, bnull) = infer_expr(&base.node, env, ctx, errors);
            let fname = field.node.as_str();
            match bty {
                Type::Vec2 if matches!(fname, "x" | "y" | "lo" | "hi") => (Type::Float, bnull),
                Type::Vec3 if matches!(fname, "x" | "y" | "z" | "r" | "g" | "b") => (Type::Float, bnull),
                Type::Vec4 | Type::Color if matches!(fname, "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a") => (Type::Float, bnull),
                Type::Struct(ref sname) => {
                    if let Some(sinfo) = ctx.structs.get(sname.as_str()) {
                        if let Some((fty, fnull)) = sinfo.fields.get(fname) {
                            return (fty.clone(), bnull.or(*fnull));
                        }
                    }
                    errors.push(NormalizeError::UnknownField {
                        ty: sname.clone(),
                        field: fname.to_string(),
                        span: field.span,
                    });
                    (Type::Float, Nullable::Yes)
                }
                Type::Scheme(ref sname) => {
                    if let Some(sinfo) = ctx.schemes.get(sname.as_str()) {
                        if let Some((fty, fnull)) = sinfo.state.get(fname).or_else(|| sinfo.params.get(fname)) {
                            return (fty.clone(), bnull.or(*fnull));
                        }
                    }
                    errors.push(NormalizeError::UnknownField {
                        ty: sname.clone(),
                        field: fname.to_string(),
                        span: field.span,
                    });
                    (Type::Float, Nullable::Yes)
                }
                other => {
                    errors.push(NormalizeError::UnknownField {
                        ty: other.to_string(),
                        field: fname.to_string(),
                        span: field.span,
                    });
                    (Type::Float, Nullable::Yes)
                }
            }
        }

        MethodCall { receiver, method, args } => {
            let (rty, rnull) = infer_expr(&receiver.node, env, ctx, errors);
            let mname = &method.0.node;
            let (tname, mdecl, member_env) = match &rty {
                Type::Struct(s) => {
                    let info = ctx.structs.get(s.as_str());
                    let m = info.and_then(|i| i.methods.get(mname).copied());
                    let menv = info.map(|i| i.fields.clone()).unwrap_or_default();
                    (s.as_str(), m, menv)
                }
                Type::Scheme(s) => {
                    let info = ctx.schemes.get(s.as_str());
                    let m = info.and_then(|i| i.methods.get(mname).copied());
                    let mut menv = info.map(|i| i.params.clone()).unwrap_or_default();
                    if let Some(i) = info { menv.extend(i.state.clone()); }
                    (s.as_str(), m, menv)
                }
                other => {
                    for a in args { infer_expr(&a.node.value.node, env, ctx, errors); }
                    errors.push(NormalizeError::UnknownMethod {
                        ty: other.to_string(),
                        method: mname.clone(),
                        span: method.0.span,
                    });
                    return (Type::Float, Nullable::Yes);
                }
            };
            let Some(m) = mdecl else {
                for a in args { infer_expr(&a.node.value.node, env, ctx, errors); }
                errors.push(NormalizeError::UnknownMethod {
                    ty: tname.to_string(),
                    method: mname.clone(),
                    span: method.0.span,
                });
                return (Type::Float, Nullable::Yes);
            };
            if m.is_mut {
                errors.push(NormalizeError::MutabilityMismatch {
                    ty: tname.to_string(),
                    method: mname.clone(),
                    expected_mut: false,
                    span: method.0.span,
                });
            }
            let callee = format!("{tname}.{mname}");
            let sig = check_and_bind_args(&callee, method.0.span, &m.params, args, env, ctx, errors);
            if let Some(ret) = &m.return_ty {
                let ks = known_struct_set(ctx);
                let (rt, rn) = resolve_type_expr(&ret.node, ret.span, &ks, errors);
                return (rt, rnull.or(rn));
            }
            if let MethodBody::Expr(ref body_expr) = m.body {
                let mut body_env = member_env;
                for (p, ty) in m.params.iter().zip(sig.into_iter()) {
                    body_env.insert(p.node.name.0.node.clone(), ty);
                }
                let (rt, rn) = infer_expr(&body_expr.node, &body_env, ctx, errors);
                (rt, rnull.or(rn))
            } else {
                (Type::Float, Nullable::Yes)
            }
        }

        Block { lets, expr } => {
            let mut local_env = env.clone();
            for lb in lets {
                let inferred = infer_expr(&lb.node.value.node, &local_env, ctx, errors);
                local_env.insert(lb.node.name.0.node.clone(), inferred);
            }
            infer_expr(&expr.node, &local_env, ctx, errors)
        }

        // Variable access — resolves per §5.4: params/state first, then tile names.
        Var(vref) => {
            let name = &vref.0.node;
            match env.get(name.as_str()) {
                Some((ty, n)) => (ty.clone(), *n),
                Option::None => {
                    if ctx.tile_names.contains(name.as_str()) {
                        (Type::TileRef, Nullable::No)
                    } else {
                        (Type::Float, Nullable::Yes)
                    }
                }
            }
        }

        // Built-in geometric inputs
        Local => (Type::Vec2, Nullable::No),
        PosX | PosY | Scale | Orientation | Shear | Stretch | Depth | Random => {
            (Type::Float, Nullable::No)
        }
        ChildIndex => (Type::Float, Nullable::No),
        ChildCanonicalOrientation => (Type::Float, Nullable::No),

        // Arithmetic — float or componentwise vector (with scalar broadcast)
        Neg(e) => {
            let (ty, n) = infer_expr(&e.node, env, ctx, errors);
            if !ty.is_numeric_or_vec() {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "float or vec".into(),
                    found: ty.to_string(),
                    span: e.span,
                });
            }
            (ty, n)
        }
        Add(a,b)|Sub(a,b)|Mul(a,b)|Div(a,b) => {
            let (ta, na) = infer_expr(&a.node, env, ctx, errors);
            let (tb, nb) = infer_expr(&b.node, env, ctx, errors);
            let res_ty = match (&ta, &tb) {
                (Type::Float, Type::Float) => Type::Float,
                (v, Type::Float) | (Type::Float, v) if v.is_numeric_or_vec() => v.clone(),
                (va, vb) if va.is_numeric_or_vec() && va == vb => va.clone(),
                _ => {
                    expect_float_or_group(a.span, &ta, errors);
                    expect_float_or_group(b.span, &tb, errors);
                    ta
                }
            };
            (res_ty, na.or(nb))
        }

        // Math functions
        Sin(e)|Cos(e)|Exp(e)|Sqrt(e)|Abs(e)|Log(e) => {
            let (ty, n) = infer_expr(&e.node, env, ctx, errors);
            if !ty.is_numeric_or_vec() {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "float or vec".into(),
                    found: ty.to_string(),
                    span: e.span,
                });
            }
            (ty, n)
        }

        Length(v) => {
            let (ty, n) = infer_expr(&v.node, env, ctx, errors);
            if !ty.is_numeric_or_vec() {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "vec".into(),
                    found: ty.to_string(),
                    span: v.span,
                });
            }
            (Type::Float, n)
        }
        Dot(a, b) => {
            let (ta, na) = infer_expr(&a.node, env, ctx, errors);
            let (tb, nb) = infer_expr(&b.node, env, ctx, errors);
            if !ta.is_numeric_or_vec() || ta != tb {
                errors.push(NormalizeError::TypeMismatch {
                    expected: ta.to_string(),
                    found: tb.to_string(),
                    span: b.span,
                });
            }
            (Type::Float, na.or(nb))
        }
        Min(a, b) | Max(a, b) => {
            let (ta, na) = infer_expr(&a.node, env, ctx, errors);
            let (tb, nb) = infer_expr(&b.node, env, ctx, errors);
            let res = if ta == tb { ta } else if tb == Type::Float { ta } else { tb };
            (res, na.or(nb))
        }

        Lerp(a, b, t) => {
            let (ta, na) = infer_expr(&a.node, env, ctx, errors);
            let (tb, nb) = infer_expr(&b.node, env, ctx, errors);
            let (tt, nt) = infer_expr(&t.node, env, ctx, errors);
            if ta.is_numeric_or_vec() && tb.is_numeric_or_vec() && !types_compatible(&ta, &tb) {
                errors.push(NormalizeError::TypeMismatch {
                    expected: ta.to_string(),
                    found: tb.to_string(),
                    span: b.span,
                });
            }
            if tt != Type::Float && !types_compatible(&ta, &tt) {
                errors.push(NormalizeError::TypeMismatch {
                    expected: "float".into(),
                    found: tt.to_string(),
                    span: t.span,
                });
            }
            (ta, na.or(nb).or(nt))
        }
        Clamp(x, lo, hi) => {
            let (tx, nx) = infer_expr(&x.node, env, ctx, errors);
            let (_, nl) = infer_expr(&lo.node, env, ctx, errors);
            let (_, nh) = infer_expr(&hi.node, env, ctx, errors);
            (tx, nx.or(nl).or(nh))
        }
        Smoothstep(e0, e1, x) => {
            let n0 = expect_scalar(e0, env, ctx, errors);
            let n1 = expect_scalar(e1, env, ctx, errors);
            let nx = expect_scalar(x, env, ctx, errors);
            (Type::Float, n0.or(n1).or(nx))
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

        // Conditional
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

        // User-defined function call
        Call { func, args } => {
            infer_call(&func.0.node, func.0.span, args, env, ctx, errors)
        }

        // List literal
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
            let _ = nullable;
            (Type::List(Some(Box::new(first_ty))), Nullable::No)
        }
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
                Type::List(Option::None) => Type::Float,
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

fn expect_scalar(e: &Spanned<Expr>, env: &Env, ctx: &Ctx, errors: &mut Vec<NormalizeError>) -> Nullable {
    let (ty, n) = infer_expr(&e.node, env, ctx, errors);
    if ty != Type::Float {
        errors.push(NormalizeError::TypeMismatch {
            expected: "float".into(),
            found: ty.to_string(),
            span: e.span,
        });
    }
    n
}

fn expect_float_or_group(span: Span, ty: &Type, errors: &mut Vec<NormalizeError>) {
    match ty {
        Type::Float | Type::GroupElem(_) | Type::Perm(_) => {}
        _ => errors.push(NormalizeError::TypeMismatch {
            expected: "float or group_elem".into(),
            found: ty.to_string(),
            span,
        }),
    }
}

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

fn child_matches_ref(child: &super::ChildInfo, cref: &ChildRef) -> bool {
    match cref {
        ChildRef::Index(i) => child.index == *i,
        ChildRef::Name(n) => child.name.as_deref() == Some(n.0.node.as_str()),
    }
}

pub(crate) fn child_matches_selector(child: &super::ChildInfo, sel: &ChildSelector) -> bool {
    match sel {
        ChildSelector::All => true,
        ChildSelector::List(refs) => refs.iter().any(|r| child_matches_ref(child, &r.node)),
        ChildSelector::Except(refs) => !refs.iter().any(|r| child_matches_ref(child, &r.node)),
    }
}

fn check_alignment_elements(
    sub: &Substitution,
    selector: &ChildSelector,
    align: &Spanned<Expr>,
    partitions: &HashMap<(String, String), NormalizedPartition>,
    ctx: &Ctx,
    errors: &mut Vec<NormalizeError>,
) {
    let key = (sub.tile.0.node.clone(), sub.partition.0.node.clone());
    let Some(part) = partitions.get(&key) else { return };

    let mut literals = Vec::new();
    alignment_literals(align, &mut literals);

    let mut checked_tiles: HashSet<&str> = HashSet::new();
    for child in &part.children {
        if !child_matches_selector(child, selector) { continue; }
        if !checked_tiles.insert(child.tile_type.as_str()) { continue; }
        let Some(table) = ctx.group_perm.get(&child.tile_type) else { continue };
        for lit in &literals {
            let Expr::GroupElem { group, element } = &lit.node else { continue };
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
}
