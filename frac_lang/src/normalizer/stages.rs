/// Stage analysis and UI/GPU schema extraction (v2).
///
/// Produces metadata on `NormalizedFile` describing:
/// - `NormalizedStruct` / `NormalizedScheme` signatures (for LSP hover, UI
///   parameter panels, and child-action inspectors).
/// - `PatternInterface`:
///   - Every uniform parameter (explicit `params` + immutable v1 `state` vars)
///     classified into `GpuOnly`, `AttributeOnly`, or `Structural`.
///   - `uses_local`: whether `shade` reads tile-local `(u, v)` coordinates.
///   - `leaf_channels`: the minimal set of state variables read by `shade`
///     (excluding GPU-only uniforms and structural-only routing state).

use std::collections::{HashMap, HashSet};
use crate::ast::*;
use super::typecheck::Type;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamStage {
    /// Only read inside `shade` (or pure functions called by `shade`).
    /// Updating this param only updates a GPU uniform buffer (<1 ms).
    GpuOnly,
    /// Read in rules/actions, but never influences branching (`if`),
    /// `slot_order`, `alignment`, or `tile` override.
    /// Updating this param can reuse cached tile transforms.
    AttributeOnly,
    /// Influences tree structure / transforms; requires tree re-expansion.
    Structural,
}

#[derive(Clone, Debug)]
pub struct NormalizedField {
    pub name: String,
    pub ty: Type,
    pub range: Option<(f64, f64)>,
    pub has_default: bool,
}

#[derive(Clone, Debug)]
pub struct NormalizedMethod {
    pub name: String,
    pub is_mut: bool,
    pub params: Vec<NormalizedField>,
}

#[derive(Clone, Debug)]
pub struct NormalizedParam {
    /// Qualified name for UI / uniform binding (e.g. `"decay"` or `"pal.u0_v0"`).
    pub name: String,
    pub ty: Type,
    pub range: Option<(f64, f64)>,
    pub stage: ParamStage,
    /// True if inferred from an unmutated v1 `state` variable rather than an
    /// explicit `params` block.
    pub inferred_from_state: bool,
}

#[derive(Clone, Debug)]
pub struct NormalizedStruct {
    pub name: String,
    pub fields: Vec<NormalizedField>,
    pub methods: Vec<NormalizedMethod>,
}

#[derive(Clone, Debug)]
pub struct NormalizedScheme {
    pub name: String,
    pub params: Vec<NormalizedField>,
    pub state: Vec<NormalizedField>,
    pub has_on_split: bool,
    pub methods: Vec<NormalizedMethod>,
    pub has_shade: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafChannel {
    /// Variable path read by `shade` (e.g. `"r"` or `"pal.u"`).
    pub path: String,
}

#[derive(Clone, Debug)]
pub struct PatternInterface {
    pub params: Vec<NormalizedParam>,
    pub uses_local: bool,
    pub leaf_channels: Vec<LeafChannel>,
}

pub fn analyze(
    file: &File,
) -> (
    HashMap<String, NormalizedStruct>,
    HashMap<String, NormalizedScheme>,
    Option<PatternInterface>,
) {
    let mut struct_decls: HashMap<&str, &StructDecl> = HashMap::new();
    let mut scheme_decls: HashMap<&str, &SchemeDecl> = HashMap::new();
    let mut fn_decls: HashMap<&str, &FunctionDecl> = HashMap::new();
    let mut pattern: Option<&PatternDecl> = None;

    for item in &file.items {
        match &item.node {
            Item::Struct(s)   => { struct_decls.insert(s.name.0.node.as_str(), s); }
            Item::Scheme(s)   => { scheme_decls.insert(s.name.0.node.as_str(), s); }
            Item::Function(f) => { fn_decls.insert(f.name.0.node.as_str(), f); }
            Item::Pattern(p)  => { pattern = Some(p); }
            _ => {}
        }
    }

    let structs: HashMap<String, NormalizedStruct> = struct_decls.values().map(|s| {
        let fields = s.fields.iter().map(|f| field_meta(&f.node)).collect();
        let methods = s.methods.iter().map(|m| method_meta(&m.node)).collect();
        (s.name.0.node.clone(), NormalizedStruct {
            name: s.name.0.node.clone(),
            fields,
            methods,
        })
    }).collect();

    let schemes: HashMap<String, NormalizedScheme> = scheme_decls.values().map(|s| {
        let params = s.params.as_ref()
            .map(|pb| pb.node.params.iter().map(|p| field_meta(&p.node)).collect())
            .unwrap_or_default();
        let state = s.state.as_ref()
            .map(|sb| sb.node.vars.iter().map(|sv| state_var_meta(&sv.node)).collect())
            .unwrap_or_default();
        let methods = s.methods.iter().map(|m| method_meta(&m.node)).collect();
        (s.name.0.node.clone(), NormalizedScheme {
            name: s.name.0.node.clone(),
            params,
            state,
            has_on_split: s.on_split.is_some(),
            methods,
            has_shade: s.shade.is_some(),
        })
    }).collect();

    let pattern_interface = pattern.map(|pat| {
        analyze_pattern(pat, &scheme_decls, &struct_decls, &fn_decls)
    });

    (structs, schemes, pattern_interface)
}

fn type_of_annotation(te: &TypeExpr) -> (Type, Option<(f64, f64)>) {
    match &te.kind {
        TypeExprKind::Float { range } => (Type::Float, *range),
        TypeExprKind::Bool => (Type::Bool, None),
        TypeExprKind::Vec2 => (Type::Vec2, None),
        TypeExprKind::Vec3 => (Type::Vec3, None),
        TypeExprKind::Vec4 => (Type::Vec4, None),
        TypeExprKind::Color => (Type::Color, None),
        TypeExprKind::Perm => (Type::Perm(0), None),
        TypeExprKind::GroupElem(g) => (Type::GroupElem(g.clone().unwrap_or(SymmetryGroup::Trivial)), None),
        TypeExprKind::TileRef => (Type::TileRef, None),
        TypeExprKind::List(inner) => (Type::List(Some(Box::new(type_of_annotation(inner).0))), None),
        TypeExprKind::Named(n) => (Type::Struct(n.clone()), None),
    }
}

fn quick_expr_type(expr: &Expr) -> Type {
    match expr {
        Expr::Bool(_) => Type::Bool,
        Expr::Vec2(_, _) | Expr::Local => Type::Vec2,
        Expr::Vec3(_, _, _) => Type::Vec3,
        Expr::Vec4(_, _, _, _) => Type::Vec4,
        Expr::Rgb(_, _, _) | Expr::Rgba(_) => Type::Color,
        Expr::PermLiteral(v) => Type::Perm(v.len() as u32),
        Expr::ListLiteral(_) => Type::List(Some(Box::new(Type::Float))),
        Expr::StructInit { ty, .. } => Type::Struct(ty.0.node.clone()),
        _ => Type::Float,
    }
}

fn field_meta(f: &FieldDecl) -> NormalizedField {
    let (ty, range) = if let Some(te) = &f.ty {
        type_of_annotation(&te.node)
    } else if let Some(def) = &f.default {
        (quick_expr_type(&def.node), None)
    } else {
        (Type::Float, None)
    };
    NormalizedField {
        name: f.name.0.node.clone(),
        ty,
        range,
        has_default: f.default.is_some(),
    }
}

fn state_var_meta(sv: &StateVar) -> NormalizedField {
    let (ty, range) = if let Some(te) = &sv.ty {
        type_of_annotation(&te.node)
    } else if let Some(init) = &sv.initial {
        (quick_expr_type(&init.node), None)
    } else {
        (Type::Float, None)
    };
    let has_default = sv.initial.is_some() || matches!(ty, Type::Struct(_));
    NormalizedField {
        name: sv.name.0.node.clone(),
        ty,
        range,
        has_default,
    }
}

fn method_meta(m: &MethodDecl) -> NormalizedMethod {
    NormalizedMethod {
        name: m.name.0.node.clone(),
        is_mut: m.is_mut,
        params: m.params.iter().map(|p| field_meta(&p.node)).collect(),
    }
}

fn analyze_pattern(
    pat: &PatternDecl,
    schemes: &HashMap<&str, &SchemeDecl>,
    structs: &HashMap<&str, &StructDecl>,
    fns: &HashMap<&str, &FunctionDecl>,
) -> PatternInterface {
    // Track reads in:
    //  - shade (GPU leaf/pixel stage)
    //  - rule non-structural statements (attribute stage)
    //  - rule structural expressions (if conditions, slot_order, alignment, tile_override)
    //  - mutated variables
    let mut shade_reads: HashSet<String> = HashSet::new();
    let mut attr_reads: HashSet<String> = HashSet::new();
    let mut struct_reads: HashSet<String> = HashSet::new();
    let mut mutated: HashSet<String> = HashSet::new();
    let mut uses_local = false;

    // Map scheme alias → scheme name
    let alias_to_scheme: HashMap<&str, &str> = pat.uses.iter()
        .map(|u| (u.node.alias.0.node.as_str(), u.node.scheme.0.node.as_str()))
        .collect();

    // Analyze shade
    let mut visited_fns = HashSet::new();
    match &pat.shade.node {
        ShadeSpec::LegacyColor(ce) => {
            for e in [&ce.node.r, &ce.node.g, &ce.node.b, &ce.node.a] {
                walk_expr(e, None, &alias_to_scheme, schemes, structs, fns, &mut shade_reads, &mut uses_local, &mut visited_fns);
            }
        }
        ShadeSpec::Scheme(alias) => {
            let aname = alias.0.node.as_str();
            if let Some(&sname) = alias_to_scheme.get(aname) {
                if let Some(sdecl) = schemes.get(sname) {
                    if let Some(se) = &sdecl.shade {
                        walk_expr(se, Some(aname), &alias_to_scheme, schemes, structs, fns, &mut shade_reads, &mut uses_local, &mut visited_fns);
                    }
                }
            }
        }
        ShadeSpec::Expr(e) => {
            walk_expr(e, None, &alias_to_scheme, schemes, structs, fns, &mut shade_reads, &mut uses_local, &mut visited_fns);
        }
    }

    // Analyze scheme `on_split` hooks (count as attribute reads + mutations).
    for u in &pat.uses {
        let aname = u.node.alias.0.node.as_str();
        let sname = u.node.scheme.0.node.as_str();
        if let Some(sdecl) = schemes.get(sname) {
            if let Some(on_split) = &sdecl.on_split {
                walk_stmts(&on_split.node, Some(aname), &alias_to_scheme, schemes, structs, fns, &mut attr_reads, &mut mutated);
            }
        }
    }

    // Analyze outer pattern warp args (structural — triggers tree re-evaluation on tweak).
    if let Some(w) = &pat.warp {
        let mut dummy_local = false;
        let mut visited = HashSet::new();
        for a in &w.node.args {
            walk_expr(&a.node.value, None, &alias_to_scheme, schemes, structs, fns, &mut struct_reads, &mut dummy_local, &mut visited);
        }
    }

    // Analyze rules
    for rule in &pat.rules {
        walk_rule_body(&rule.node.body, &alias_to_scheme, schemes, structs, fns, &mut attr_reads, &mut struct_reads, &mut mutated);
    }

    // Classify explicit params & unmutated v1 state vars.
    let mut params = Vec::new();
    let mut explicit_param_names: HashSet<String> = HashSet::new();

    if let Some(pb) = &pat.params {
        for pm in &pb.node.params {
            let m = field_meta(&pm.node);
            let stage = classify_param(&m.name, &attr_reads, &struct_reads);
            explicit_param_names.insert(m.name.clone());
            params.push(NormalizedParam {
                name: m.name,
                ty: m.ty,
                range: m.range,
                stage,
                inferred_from_state: false,
            });
        }
    }

    for u in &pat.uses {
        let alias = &u.node.alias.0.node;
        if let Some(sdecl) = schemes.get(u.node.scheme.0.node.as_str()) {
            if let Some(pb) = &sdecl.params {
                for pm in &pb.node.params {
                    let m = field_meta(&pm.node);
                    let qname = format!("{alias}.{}", m.name);
                    let stage = classify_param(&qname, &attr_reads, &struct_reads);
                    explicit_param_names.insert(qname.clone());
                    params.push(NormalizedParam {
                        name: qname,
                        ty: m.ty,
                        range: m.range,
                        stage,
                        inferred_from_state: false,
                    });
                }
            }
        }
    }

    // Infer read-only v1 `state` vars as GPU-only or Attribute-only params.
    let mut inferred_uniforms: HashSet<String> = HashSet::new();
    for sv in &pat.state.node.vars {
        let name = &sv.node.name.0.node;
        if !mutated.contains(name) && sv.node.initial.is_some() {
            let m = state_var_meta(&sv.node);
            let stage = classify_param(name, &attr_reads, &struct_reads);
            if stage == ParamStage::GpuOnly {
                inferred_uniforms.insert(name.clone());
            }
            params.push(NormalizedParam {
                name: m.name,
                ty: m.ty,
                range: m.range,
                stage,
                inferred_from_state: true,
            });
        }
    }

    // Leaf channels: every state variable read by `shade` that is NOT an explicit
    // or inferred GPU-only uniform.
    let mut leaf_paths: Vec<String> = shade_reads.into_iter()
        .filter(|p| !explicit_param_names.contains(p) && !inferred_uniforms.contains(p))
        .collect();
    leaf_paths.sort();
    let leaf_channels = leaf_paths.into_iter().map(|path| LeafChannel { path }).collect();

    PatternInterface { params, uses_local, leaf_channels }
}

fn classify_param(name: &str, attr_reads: &HashSet<String>, struct_reads: &HashSet<String>) -> ParamStage {
    if struct_reads.contains(name) {
        ParamStage::Structural
    } else if attr_reads.contains(name) {
        ParamStage::AttributeOnly
    } else {
        ParamStage::GpuOnly
    }
}

fn qualify(prefix: Option<&str>, name: &str) -> String {
    match prefix {
        Some(p) => format!("{p}.{name}"),
        None => name.to_string(),
    }
}

fn walk_rule_body(
    body: &Spanned<RuleBody>,
    alias_to_scheme: &HashMap<&str, &str>,
    schemes: &HashMap<&str, &SchemeDecl>,
    structs: &HashMap<&str, &StructDecl>,
    fns: &HashMap<&str, &FunctionDecl>,
    attr_reads: &mut HashSet<String>,
    struct_reads: &mut HashSet<String>,
    mutated: &mut HashSet<String>,
) {
    let mut dummy_local = false;
    let mut visited = HashSet::new();
    match &body.node {
        RuleBody::If { condition, then_branch, else_branch } => {
            walk_expr(condition, None, alias_to_scheme, schemes, structs, fns, struct_reads, &mut dummy_local, &mut visited);
            walk_rule_body(then_branch, alias_to_scheme, schemes, structs, fns, attr_reads, struct_reads, mutated);
            walk_rule_body(else_branch, alias_to_scheme, schemes, structs, fns, attr_reads, struct_reads, mutated);
        }
        RuleBody::Substitute(sub) => {
            walk_stmts(&sub.node.stmts, None, alias_to_scheme, schemes, structs, fns, attr_reads, mutated);
            for so in &sub.node.slot_orders {
                walk_expr(&so.node.value, None, alias_to_scheme, schemes, structs, fns, struct_reads, &mut dummy_local, &mut visited);
            }
            for ci in &sub.node.child_injections {
                walk_stmts(&ci.node.stmts, None, alias_to_scheme, schemes, structs, fns, attr_reads, mutated);
                if let Some(al) = &ci.node.alignment {
                    walk_expr(al, None, alias_to_scheme, schemes, structs, fns, struct_reads, &mut dummy_local, &mut visited);
                }
                if let Some(to) = &ci.node.tile_override {
                    walk_expr(to, None, alias_to_scheme, schemes, structs, fns, struct_reads, &mut dummy_local, &mut visited);
                }
                if let Some(w) = &ci.node.warp {
                    for a in &w.node.args {
                        walk_expr(&a.node.value, None, alias_to_scheme, schemes, structs, fns, struct_reads, &mut dummy_local, &mut visited);
                    }
                }
            }
        }
    }
}

fn walk_stmts(
    stmts: &[Spanned<Stmt>],
    prefix: Option<&str>,
    alias_to_scheme: &HashMap<&str, &str>,
    schemes: &HashMap<&str, &SchemeDecl>,
    structs: &HashMap<&str, &StructDecl>,
    fns: &HashMap<&str, &FunctionDecl>,
    reads: &mut HashSet<String>,
    mutated: &mut HashSet<String>,
) {
    let mut dummy_local = false;
    let mut visited = HashSet::new();
    for st in stmts {
        match &st.node {
            Stmt::Let(lb) => {
                walk_expr(&lb.value, prefix, alias_to_scheme, schemes, structs, fns, reads, &mut dummy_local, &mut visited);
            }
            Stmt::Assign { target, value } => {
                walk_expr(value, prefix, alias_to_scheme, schemes, structs, fns, reads, &mut dummy_local, &mut visited);
                let base = &target.node.base.0.node;
                if alias_to_scheme.contains_key(base.as_str()) && !target.node.fields.is_empty() {
                    mutated.insert(format!("{base}.{}", target.node.fields[0].node));
                } else {
                    mutated.insert(qualify(prefix, base));
                }
            }
            Stmt::Call { receiver, method, args } => {
                for a in args {
                    walk_expr(&a.node.value, prefix, alias_to_scheme, schemes, structs, fns, reads, &mut dummy_local, &mut visited);
                }
                if let Some(lv) = receiver {
                    let base = &lv.node.base.0.node;
                    if let Some(&sname) = alias_to_scheme.get(base.as_str()) {
                        if lv.node.fields.is_empty() {
                            // Direct scheme `mut fn` call — walk its body under this alias prefix!
                            if let Some(sdecl) = schemes.get(sname) {
                                if let Some(m) = sdecl.methods.iter().find(|m| m.node.name.0.node == method.0.node) {
                                    if let MethodBody::Stmts(ref body_stmts) = m.node.body {
                                        walk_stmts(body_stmts, Some(base.as_str()), alias_to_scheme, schemes, structs, fns, reads, mutated);
                                    }
                                }
                            }
                        } else {
                            // Field struct `mut fn` call, e.g. `pal.u.step_in(...)`.
                            mutated.insert(format!("{base}.{}", lv.node.fields[0].node));
                        }
                    } else {
                        mutated.insert(qualify(prefix, base));
                    }
                }
            }
            Stmt::If { condition, then_stmts, else_stmts } => {
                walk_expr(condition, prefix, alias_to_scheme, schemes, structs, fns, reads, &mut dummy_local, &mut visited);
                walk_stmts(then_stmts, prefix, alias_to_scheme, schemes, structs, fns, reads, mutated);
                walk_stmts(else_stmts, prefix, alias_to_scheme, schemes, structs, fns, reads, mutated);
            }
        }
    }
}

fn walk_expr(
    expr: &Spanned<Expr>,
    prefix: Option<&str>,
    alias_to_scheme: &HashMap<&str, &str>,
    schemes: &HashMap<&str, &SchemeDecl>,
    structs: &HashMap<&str, &StructDecl>,
    fns: &HashMap<&str, &FunctionDecl>,
    reads: &mut HashSet<String>,
    uses_local: &mut bool,
    visited_fns: &mut HashSet<String>,
) {
    match &expr.node {
        Expr::Local => { *uses_local = true; }
        Expr::Var(v) => {
            reads.insert(qualify(prefix, &v.0.node));
        }
        Expr::FieldAccess(base, field) => {
            if let Expr::Var(v) = &base.node {
                if alias_to_scheme.contains_key(v.0.node.as_str()) {
                    reads.insert(format!("{}.{}", v.0.node, field.node));
                    return;
                }
            }
            walk_expr(base, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
        }
        Expr::MethodCall { receiver, method, args } => {
            for a in args {
                walk_expr(&a.node.value, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            }
            if let Expr::Var(v) = &receiver.node {
                if let Some(&sname) = alias_to_scheme.get(v.0.node.as_str()) {
                    let key = format!("scheme:{sname}.{}", method.0.node);
                    if visited_fns.insert(key) {
                        if let Some(sdecl) = schemes.get(sname) {
                            if let Some(m) = sdecl.methods.iter().find(|m| m.node.name.0.node == method.0.node) {
                                if let MethodBody::Expr(ref body_e) = m.node.body {
                                    walk_expr(body_e, Some(v.0.node.as_str()), alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
                                }
                            }
                        }
                    }
                    return;
                }
            }
            walk_expr(receiver, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
        }
        Expr::Call { func, args } => {
            for a in args {
                walk_expr(&a.node.value, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            }
            let fname = &func.0.node;
            if visited_fns.insert(format!("fn:{fname}")) {
                if let Some(fdecl) = fns.get(fname.as_str()) {
                    let mut dummy_reads = HashSet::new();
                    walk_expr(&fdecl.body, None, alias_to_scheme, schemes, structs, fns, &mut dummy_reads, uses_local, visited_fns);
                }
            }
        }
        Expr::Block { lets, expr } => {
            let mut bound: HashSet<String> = HashSet::new();
            for lb in lets {
                let mut tmp = HashSet::new();
                walk_expr(&lb.node.value, prefix, alias_to_scheme, schemes, structs, fns, &mut tmp, uses_local, visited_fns);
                for r in tmp {
                    if !bound.contains(&r) { reads.insert(r); }
                }
                bound.insert(qualify(prefix, &lb.node.name.0.node));
            }
            let mut tmp = HashSet::new();
            walk_expr(expr, prefix, alias_to_scheme, schemes, structs, fns, &mut tmp, uses_local, visited_fns);
            for r in tmp {
                if !bound.contains(&r) { reads.insert(r); }
            }
        }
        Expr::StructInit { fields, .. } => {
            for f in fields {
                walk_expr(&f.node.1, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            }
        }
        Expr::ListLiteral(elems) | Expr::Rgba(elems) => {
            for e in elems {
                walk_expr(e, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            }
        }
        Expr::Neg(e) | Expr::Not(e) | Expr::Sin(e) | Expr::Cos(e) | Expr::Exp(e)
        | Expr::Sqrt(e) | Expr::Abs(e) | Expr::Log(e) | Expr::Inverse(e)
        | Expr::Len(e) | Expr::Length(e) => {
            walk_expr(e, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
        }
        Expr::Add(a,b) | Expr::Sub(a,b) | Expr::Mul(a,b) | Expr::Div(a,b)
        | Expr::Lt(a,b) | Expr::Gt(a,b) | Expr::Le(a,b) | Expr::Ge(a,b)
        | Expr::Eq(a,b) | Expr::Ne(a,b) | Expr::And(a,b) | Expr::Or(a,b)
        | Expr::Compose(a,b) | Expr::NullCoalesce(a,b) | Expr::Index(a,b)
        | Expr::Concat(a,b) | Expr::Append(a,b) | Expr::Vec2(a,b)
        | Expr::Dot(a,b) | Expr::Min(a,b) | Expr::Max(a,b) => {
            walk_expr(a, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            walk_expr(b, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
        }
        Expr::Lerp(a,b,c) | Expr::Clamp(a,b,c) | Expr::Smoothstep(a,b,c)
        | Expr::Vec3(a,b,c) | Expr::Rgb(a,b,c) => {
            walk_expr(a, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            walk_expr(b, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            walk_expr(c, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
        }
        Expr::Vec4(a,b,c,d) => {
            walk_expr(a, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            walk_expr(b, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            walk_expr(c, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            walk_expr(d, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
        }
        Expr::If { condition, then_expr, else_expr } => {
            walk_expr(condition, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            walk_expr(then_expr, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
            walk_expr(else_expr, prefix, alias_to_scheme, schemes, structs, fns, reads, uses_local, visited_fns);
        }
        _ => {}
    }
}
