/// Tile expansion: recursively expand a tile hierarchy and collect leaf tiles.

use std::collections::HashMap;
use crate::ast::*;
use super::{DeclTables, EvalConfig, RenderTile, Value};
use super::expr::{self, EvalContext};
use crate::normalizer::{NormalizedFile, NormalizedPartition};
use crate::normalizer::geom::{self, Point2};
use crate::normalizer::typecheck::child_matches_selector;

fn make_root_ctx<'a>(
    st: &'a HashMap<String, Option<Value>>,
    tables: &'a DeclTables,
) -> EvalContext<'a> {
    EvalContext {
        state: st,
        pos: [0.0, 0.0],
        local: [0.5, 0.5],
        scale: 1.0,
        orientation: 0.0,
        shear: 0.0,
        stretch: 1.0,
        depth: 0,
        random: 0.0,
        child_index: None,
        child_orientation: None,
        tables,
    }
}

/// Build initial root state from pattern `params`, `use`d schemes, and `state`.
pub fn init_pattern_state(
    pattern: &PatternDecl,
    tables: &DeclTables,
) -> HashMap<String, Option<Value>> {
    let mut state: HashMap<String, Option<Value>> = HashMap::new();

    // 1. Pattern-level params
    if let Some(pb) = &pattern.params {
        for pm in &pb.node.params {
            let val = pm.node.default.as_ref().and_then(|d| {
                let ctx = make_root_ctx(&state, tables);
                expr::eval(&d.node, &ctx)
            });
            state.insert(pm.node.name.0.node.clone(), val);
        }
    }

    // 2. `use Scheme as alias { overrides... }`
    for u in &pattern.uses {
        let sname = &u.node.scheme.0.node;
        let alias = u.node.alias.0.node.clone();
        if let Some(sdecl) = tables.schemes.get(sname) {
            let mut s_params: HashMap<String, Option<Value>> = HashMap::new();
            if let Some(pb) = &sdecl.params {
                let empty = HashMap::new();
                let ctx = make_root_ctx(&empty, tables);
                for pm in &pb.node.params {
                    let val = pm.node.default.as_ref().and_then(|d| expr::eval(&d.node, &ctx));
                    s_params.insert(pm.node.name.0.node.clone(), val);
                }
            }
            // Apply overrides (evaluated against pattern params so far).
            {
                let ctx = make_root_ctx(&state, tables);
                for ov in &u.node.param_overrides {
                    let val = expr::eval(&ov.node.value.node, &ctx);
                    s_params.insert(ov.node.var.0.node.clone(), val);
                }
            }
            // Initialize scheme state (sees scheme params + earlier scheme state).
            let mut s_state: HashMap<String, Option<Value>> = HashMap::new();
            let mut combined = s_params.clone();
            if let Some(sb) = &sdecl.state {
                for sv in &sb.node.vars {
                    let ctx = make_root_ctx(&combined, tables);
                    let val = if let Some(init) = &sv.node.initial {
                        expr::eval(&init.node, &ctx)
                    } else if let Some(te) = &sv.node.ty {
                        expr::default_for_type(&te.node, &ctx)
                    } else {
                        None
                    };
                    s_state.insert(sv.node.name.0.node.clone(), val.clone());
                    combined.insert(sv.node.name.0.node.clone(), val);
                }
            }
            state.insert(alias, Some(Value::Scheme {
                ty: sname.clone(),
                params: s_params,
                state: s_state,
            }));
        }
    }

    // 3. Pattern-level state
    for sv in &pattern.state.node.vars {
        let ctx = make_root_ctx(&state, tables);
        let val = if let Some(init) = &sv.node.initial {
            expr::eval(&init.node, &ctx)
        } else if let Some(te) = &sv.node.ty {
            expr::default_for_type(&te.node, &ctx)
        } else {
            None
        };
        state.insert(sv.node.name.0.node.clone(), val);
    }

    state
}

/// Expand a single tile instance and collect all leaf `RenderTile`s into `out`.
pub fn expand(
    tile_type: &str,
    transform: &[f64; 6],          // maps canonical → world space
    state: HashMap<String, Option<Value>>,
    depth: u32,
    nf: &NormalizedFile,
    cfg: &EvalConfig,
    tables: &DeclTables,
    out: &mut Vec<RenderTile>,
) {
    let _tile_data = match nf.tiles.get(tile_type) {
        Some(t) => t,
        None => return,
    };
    let canonical: Vec<Point2> = get_canonical(nf, tile_type);
    let polygon: Vec<Point2> = canonical.iter()
        .map(|&p| geom::apply_transform(transform, p))
        .collect();

    let local = geom::interior_point(&canonical);
    let (pos, scale, orientation, shear, stretch) = decompose_transform(transform, local);
    let random = tile_random(transform, depth);

    let ctx = EvalContext {
        state: &state,
        pos,
        local,
        scale,
        orientation,
        shear,
        stretch,
        depth,
        random,
        child_index: None,
        child_orientation: None,
        tables,
    };

    let pattern = match nf.file.items.iter().find_map(|i| {
        if let Item::Pattern(p) = &i.node { Some(p) } else { None }
    }) {
        Some(p) => p,
        None => return,
    };

    let should_stop = depth >= cfg.max_depth
        || cfg.min_size.map_or(false, |ms| scale < ms);
    if should_stop {
        if let Some(color) = eval_shade(pattern, &ctx) {
            out.push(RenderTile { polygon, color, depth });
        }
        return;
    }

    let rule = pattern.rules.iter().find(|r| r.node.tile.0.node == tile_type);
    let rule = match rule {
        Some(r) => r,
        None => {
            if let Some(color) = eval_shade(pattern, &ctx) {
                out.push(RenderTile { polygon, color, depth });
            }
            return;
        }
    };

    let sub = match find_substitution(&rule.node.body, &ctx) {
        Some(s) => s,
        None => {
            if let Some(color) = eval_shade(pattern, &ctx) {
                out.push(RenderTile { polygon, color, depth });
            }
            return;
        }
    };

    // 1. Run `on_split` hooks for all `use`d schemes (in declaration order).
    let mut updated_state = state.clone();
    for u in &pattern.uses {
        let alias = &u.node.alias.0.node;
        let sname = &u.node.scheme.0.node;
        if let Some(sdecl) = tables.schemes.get(sname) {
            if let Some(on_split) = &sdecl.on_split {
                if let Some(Some(mut sval)) = updated_state.remove(alias) {
                    exec_method_on_value(&mut sval, &on_split.node, &HashMap::new(), &ctx);
                    updated_state.insert(alias.clone(), Some(sval));
                }
            }
        }
    }

    // 2. Execute tile-level statements sequentially.
    exec_stmts(&sub.stmts, &mut updated_state, None, &ctx);

    let updated_ctx = ctx.with_state(&updated_state);

    // 3. Look up the partition.
    let part_key = (sub.tile.0.node.clone(), sub.partition.0.node.clone());
    let part = match nf.partitions.get(&part_key) {
        Some(p) => p,
        None => return,
    };

    // Resolve slot_order permutation (if any): slot_perm[slot_idx] = canonical_child_idx.
    let slot_perm = resolve_slot_order(sub, part, &updated_ctx, nf);

    // 4. Expand each geometric slot with its assigned canonical child.
    for (slot_idx, slot) in part.children.iter().enumerate() {
        let canonical_child_idx = slot_perm
            .get(slot_idx)
            .copied()
            .map(|i| i as usize)
            .filter(|&i| i < part.children.len())
            .unwrap_or(slot_idx);
        let child = &part.children[canonical_child_idx];

        let slot_local_xform = if child.tile_type == slot.tile_type {
            slot.similarity_transform
        } else {
            let child_canonical = get_canonical(nf, &child.tile_type);
            geom::fit_affine_to_polygon(&child_canonical, &slot.polygon)
                .map(|(t, _)| t)
                .unwrap_or(slot.similarity_transform)
        };
        let child_transform = geom::compose_transforms(transform, &slot_local_xform);
        let mut child_state = updated_state.clone();
        let child_orientation_val = Some(Value::Float(0.0));
        let mut effective_child_transform = child_transform;

        // Run ALL matching child-subset blocks in source order!
        for inj in &sub.child_injections {
            if !child_matches_selector(child, &inj.node.selector.node) {
                continue;
            }
            let base_child_ctx = EvalContext {
                state: &child_state,
                child_index: Some(slot_idx as u32),
                child_orientation: child_orientation_val.clone(),
                ..updated_ctx
            };
            // Evaluate statements sequentially on `child_state`!
            let mut next_state = child_state.clone();
            exec_stmts(&inj.node.stmts, &mut next_state, None, &base_child_ctx);
            child_state = next_state;

            if let Some(align_expr) = &inj.node.alignment {
                let align_ctx = EvalContext {
                    state: &child_state,
                    child_index: Some(slot_idx as u32),
                    child_orientation: child_orientation_val.clone(),
                    ..updated_ctx
                };
                if let Some(Value::GroupElem { group: _, element }) = expr::eval(&align_expr.node, &align_ctx) {
                    let child_canonical = get_canonical(nf, &child.tile_type);
                    if let Some(rot) = alignment_transform(&child.tile_type, &element, &child_canonical, nf) {
                        effective_child_transform = geom::compose_transforms(&child_transform, &rot);
                    }
                }
            }
        }

        expand(
            &child.tile_type,
            &effective_child_transform,
            child_state,
            depth + 1,
            nf,
            cfg,
            tables,
            out,
        );
    }
}

// ── Statement execution ───────────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum ExecSelf<'a> {
    Struct(&'a str),
    Scheme(&'a str),
}

fn exec_stmts(
    stmts: &[Spanned<Stmt>],
    state: &mut HashMap<String, Option<Value>>,
    self_owner: Option<ExecSelf>,
    base_ctx: &EvalContext,
) {
    let mut let_keys: Vec<String> = Vec::new();
    let mut shadowed: Vec<(String, Option<Option<Value>>)> = Vec::new();

    for stmt in stmts {
        match &stmt.node {
            Stmt::Let(lb) => {
                let ctx = base_ctx.with_state(state);
                let val = expr::eval(&lb.value.node, &ctx);
                let name = lb.name.0.node.clone();
                let prev = state.insert(name.clone(), val);
                shadowed.push((name.clone(), prev));
                let_keys.push(name);
            }
            Stmt::Assign { target, value } => {
                let ctx = base_ctx.with_state(state);
                let val = expr::eval(&value.node, &ctx);
                assign_lvalue(state, &target.node, val);
            }
            Stmt::Call { receiver, method, args } => {
                let mname = &method.0.node;
                match receiver {
                    None => {
                        if let Some(owner) = self_owner {
                            let (mdecl, member_keys) = match owner {
                                ExecSelf::Struct(sname) => {
                                    let sdecl = base_ctx.tables.structs.get(sname);
                                    let m = sdecl.and_then(|s| s.methods.iter().find(|m| m.node.name.0.node == *mname));
                                    let keys: Vec<String> = sdecl.map(|s| s.fields.iter().map(|f| f.node.name.0.node.clone()).collect()).unwrap_or_default();
                                    (m, keys)
                                }
                                ExecSelf::Scheme(sname) => {
                                    let sdecl = base_ctx.tables.schemes.get(sname);
                                    let m = sdecl.and_then(|s| s.methods.iter().find(|m| m.node.name.0.node == *mname));
                                    let keys: Vec<String> = sdecl.and_then(|s| s.state.as_ref()).map(|sb| sb.node.vars.iter().map(|v| v.node.name.0.node.clone()).collect()).unwrap_or_default();
                                    (m, keys)
                                }
                            };
                            if let Some(m) = mdecl {
                                if let MethodBody::Stmts(ref body_stmts) = m.node.body {
                                    let ctx = base_ctx.with_state(state);
                                    let bound = expr::bind_args(&m.node.params, args, &ctx);
                                    let mut inner_state = state.clone();
                                    inner_state.extend(bound);
                                    exec_stmts(body_stmts, &mut inner_state, Some(owner), base_ctx);
                                    for k in member_keys {
                                        if let Some(v) = inner_state.remove(&k) {
                                            state.insert(k, v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Some(lv) => {
                        let ctx = base_ctx.with_state(state);
                        let recv_opt = read_lvalue(state, &lv.node);
                        if let Some(mut recv_val) = recv_opt {
                            let (mdecl, bound) = match &recv_val {
                                Value::Struct { ty, .. } => {
                                    let m = base_ctx.tables.structs.get(ty)
                                        .and_then(|s| s.methods.iter().find(|m| m.node.name.0.node == *mname));
                                    let b = m.map(|m| expr::bind_args(&m.node.params, args, &ctx)).unwrap_or_default();
                                    (m, b)
                                }
                                Value::Scheme { ty, .. } => {
                                    let m = base_ctx.tables.schemes.get(ty)
                                        .and_then(|s| s.methods.iter().find(|m| m.node.name.0.node == *mname));
                                    let b = m.map(|m| expr::bind_args(&m.node.params, args, &ctx)).unwrap_or_default();
                                    (m, b)
                                }
                                _ => (None, HashMap::new()),
                            };
                            if let Some(m) = mdecl {
                                if let MethodBody::Stmts(ref body_stmts) = m.node.body {
                                    exec_method_on_value(&mut recv_val, body_stmts, &bound, base_ctx);
                                    assign_lvalue(state, &lv.node, Some(recv_val));
                                }
                            }
                        }
                    }
                }
            }
            Stmt::If { condition, then_stmts, else_stmts } => {
                let ctx = base_ctx.with_state(state);
                let cond = expr::eval_bool_public(&condition.node, &ctx).unwrap_or(false);
                if cond {
                    exec_stmts(then_stmts, state, self_owner, base_ctx);
                } else {
                    exec_stmts(else_stmts, state, self_owner, base_ctx);
                }
            }
        }
    }

    // Restore any variables shadowed by `let` bindings so locals don't leak into tile state.
    for (name, prev) in shadowed.into_iter().rev() {
        match prev {
            Some(old) => { state.insert(name, old); }
            None      => { state.remove(&name); }
        }
    }
    let _ = let_keys;
}

fn exec_method_on_value(
    recv: &mut Value,
    body_stmts: &[Spanned<Stmt>],
    bound_args: &HashMap<String, Option<Value>>,
    base_ctx: &EvalContext,
) {
    match recv {
        Value::Struct { ty, fields } => {
            let mut env = fields.clone();
            env.extend(bound_args.clone());
            exec_stmts(body_stmts, &mut env, Some(ExecSelf::Struct(ty.as_str())), base_ctx);
            for (k, v) in fields.iter_mut() {
                if let Some(new_v) = env.get(k) {
                    *v = new_v.clone();
                }
            }
        }
        Value::Scheme { ty, params, state } => {
            let mut env = params.clone();
            env.extend(state.clone());
            env.extend(bound_args.clone());
            exec_stmts(body_stmts, &mut env, Some(ExecSelf::Scheme(ty.as_str())), base_ctx);
            for (k, v) in state.iter_mut() {
                if let Some(new_v) = env.get(k) {
                    *v = new_v.clone();
                }
            }
        }
        _ => {}
    }
}

fn read_lvalue(state: &HashMap<String, Option<Value>>, lv: &LValue) -> Option<Value> {
    let mut cur = state.get(&lv.base.0.node)?.clone()?;
    for field in &lv.fields {
        let f = field.node.as_str();
        cur = match cur {
            Value::Struct { fields, .. } => fields.get(f)?.clone()?,
            Value::Scheme { state, params, .. } => {
                state.get(f).or_else(|| params.get(f))?.clone()?
            }
            _ => return None,
        };
    }
    Some(cur)
}

fn assign_lvalue(state: &mut HashMap<String, Option<Value>>, lv: &LValue, val: Option<Value>) {
    if lv.fields.is_empty() {
        state.insert(lv.base.0.node.clone(), val);
        return;
    }
    let field_names: Vec<&str> = lv.fields.iter().map(|f| f.node.as_str()).collect();
    if let Some(Some(root_val)) = state.get_mut(&lv.base.0.node) {
        assign_nested(root_val, &field_names, val);
    }
}

fn assign_nested(cur: &mut Value, path: &[&str], val: Option<Value>) {
    if path.is_empty() { return; }
    let head = path[0];
    let rest = &path[1..];
    if rest.is_empty() {
        match cur {
            Value::Struct { fields, .. } => { fields.insert(head.to_string(), val); }
            Value::Scheme { state, .. } => { state.insert(head.to_string(), val); }
            Value::Vec2(v) => if let Some(Value::Float(f)) = val {
                match head { "x" | "lo" => v[0] = f, "y" | "hi" => v[1] = f, _ => {} }
            },
            Value::Vec3(v) => if let Some(Value::Float(f)) = val {
                match head { "x" | "r" => v[0] = f, "y" | "g" => v[1] = f, "z" | "b" => v[2] = f, _ => {} }
            },
            Value::Vec4(v) | Value::Color(v) => if let Some(Value::Float(f)) = val {
                match head {
                    "x" | "r" => v[0] = f, "y" | "g" => v[1] = f,
                    "z" | "b" => v[2] = f, "w" | "a" => v[3] = f, _ => {}
                }
            },
            _ => {}
        }
    } else {
        match cur {
            Value::Struct { fields, .. } => {
                if let Some(Some(next)) = fields.get_mut(head) {
                    assign_nested(next, rest, val);
                }
            }
            Value::Scheme { state, .. } => {
                if let Some(Some(next)) = state.get_mut(head) {
                    assign_nested(next, rest, val);
                }
            }
            _ => {}
        }
    }
}

// ── Decision tree traversal ───────────────────────────────────────────────────

fn find_substitution<'a>(
    body: &'a Spanned<RuleBody>,
    ctx: &EvalContext,
) -> Option<&'a Substitution> {
    match &body.node {
        RuleBody::Substitute(sub) => Some(&sub.node),
        RuleBody::If { condition, then_branch, else_branch } => {
            let cond = expr::eval(&condition.node, ctx)?;
            match cond {
                Value::Bool(true)  => find_substitution(then_branch, ctx),
                Value::Bool(false) => find_substitution(else_branch, ctx),
                Value::Float(f) if f != 0.0 => find_substitution(then_branch, ctx),
                _ => find_substitution(else_branch, ctx),
            }
        }
    }
}

// ── Shade / Color evaluation ──────────────────────────────────────────────────

fn eval_shade(pattern: &PatternDecl, ctx: &EvalContext) -> Option<[f64; 4]> {
    match &pattern.shade.node {
        ShadeSpec::LegacyColor(ce) => {
            let r = expr::eval_as_float(&ce.node.r.node, ctx)?;
            let g = expr::eval_as_float(&ce.node.g.node, ctx)?;
            let b = expr::eval_as_float(&ce.node.b.node, ctx)?;
            let a = expr::eval_as_float(&ce.node.a.node, ctx)?;
            Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), a.clamp(0.0, 1.0)])
        }
        ShadeSpec::Scheme(alias) => {
            let Some(Some(Value::Scheme { ty, params, state })) = ctx.state.get(&alias.0.node) else {
                return None;
            };
            let sdecl = ctx.tables.schemes.get(ty)?;
            let shade_expr = sdecl.shade.as_ref()?;
            let mut combined = params.clone();
            combined.extend(state.clone());
            let sctx = ctx.with_state(&combined);
            extract_rgba(expr::eval(&shade_expr.node, &sctx)?)
        }
        ShadeSpec::Expr(e) => {
            extract_rgba(expr::eval(&e.node, ctx)?)
        }
    }
}

fn extract_rgba(v: Value) -> Option<[f64; 4]> {
    match v {
        Value::Color([r, g, b, a]) | Value::Vec4([r, g, b, a]) => {
            Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), a.clamp(0.0, 1.0)])
        }
        Value::Vec3([r, g, b]) => {
            Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0), 1.0])
        }
        _ => None,
    }
}

// ── Slot permutation ──────────────────────────────────────────────────────────

fn same_affine_class(nf: &NormalizedFile, a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (Some(ta), Some(tb)) = (nf.tiles.get(a), nf.tiles.get(b)) else {
        return false;
    };
    let ca = get_canonical(nf, a);
    let cb = get_canonical(nf, b);
    if ca.len() != cb.len() || ta.invariants.len() != tb.invariants.len() {
        return false;
    }
    ta.invariants
        .iter()
        .zip(&tb.invariants)
        .all(|(x, y)| (x - y).abs() < 1e-5)
}

fn resolve_slot_order(
    sub: &Substitution,
    part: &NormalizedPartition,
    ctx: &EvalContext,
    nf: &NormalizedFile,
) -> Vec<u32> {
    let n = part.children.len();
    let mut perm: Vec<u32> = (0..n as u32).collect();
    let mut claimed_tiles: Vec<String> = Vec::new();

    for so in &sub.slot_orders {
        let targets: Vec<usize> = match &so.node.target {
            TileClassRef::All => (0..n).collect(),
            TileClassRef::Tile(tref) => {
                let tname = &tref.0.node;
                if !claimed_tiles.iter().any(|c| c == tname) {
                    claimed_tiles.push(tname.clone());
                }
                (0..n)
                    .filter(|&s| part.children[perm[s] as usize].tile_type == *tname)
                    .collect()
            }
            TileClassRef::Class(cref) => {
                let cname = &cref.0.node;
                (0..n)
                    .filter(|&s| {
                        let ttype = &part.children[perm[s] as usize].tile_type;
                        same_affine_class(nf, ttype, cname)
                            && !claimed_tiles.iter().any(|c| c == ttype)
                    })
                    .collect()
            }
        };

        if targets.is_empty() {
            continue;
        }

        let Some(v) = expr::eval(&so.node.value.node, ctx) else {
            continue;
        };

        let local_perm: Option<Vec<usize>> = match v {
            Value::Perm(p) if p.len() == targets.len() => {
                let p_us: Vec<usize> = p.into_iter().map(|x| x as usize).collect();
                if p_us.iter().all(|&x| x < targets.len()) {
                    Some(p_us)
                } else {
                    None
                }
            }
            Value::GroupElem { group: _, ref element } => {
                let sample_tile = &part.children[perm[targets[0]] as usize].tile_type;
                nf.tiles
                    .get(sample_tile)
                    .and_then(|td| td.group_perm.iter().find(|e| &e.name == element))
                    .filter(|e| e.perm.len() == targets.len() && e.perm.iter().all(|&x| x < targets.len()))
                    .map(|e| e.perm.clone())
            }
            _ => None,
        };

        if let Some(lp) = local_perm {
            let snapshot: Vec<u32> = targets.iter().map(|&s| perm[s]).collect();
            for (k, &slot_s) in targets.iter().enumerate() {
                perm[slot_s] = snapshot[lp[k]];
            }
        }
    }

    perm
}

// ── Utilities ─────────────────────────────────────────────────────────────────

fn get_canonical(nf: &NormalizedFile, tile_type: &str) -> Vec<Point2> {
    for item in &nf.file.items {
        if let Item::Tile(t) = &item.node {
            if t.name.0.node == tile_type {
                return t.canonical.iter().map(|p| [p.node.x, p.node.y]).collect();
            }
        }
    }
    vec![]
}

fn decompose_transform(t: &[f64; 6], local_center: Point2) -> ([f64; 2], f64, f64, f64, f64) {
    let pos = geom::apply_transform(t, local_center);
    let col0_len = (t[0]*t[0] + t[3]*t[3]).sqrt();
    let col1_len = (t[1]*t[1] + t[4]*t[4]).sqrt();
    let scale = (col0_len * col1_len).sqrt();
    let orientation = t[3].atan2(t[0]).to_degrees();
    let shear = geom::shear_of(t);
    let stretch = if col0_len > 1e-15 { col1_len / col0_len } else { 1.0 };
    (pos, scale, orientation, shear, stretch)
}

fn alignment_transform(
    tile_type: &str,
    element: &str,
    canonical: &[Point2],
    nf: &NormalizedFile,
) -> Option<[f64; 6]> {
    let tile_data = nf.tiles.get(tile_type)?;
    let entry = tile_data.group_perm.iter().find(|e| e.name == element)?;
    let perm = &entry.perm;
    let n = canonical.len();
    if n < 3 || perm.len() != n { return None; }
    let src = [canonical[0], canonical[1], canonical[2]];
    let dst = [canonical[perm[0]], canonical[perm[1]], canonical[perm[2]]];
    geom::fit_affine_3(src, dst)
}

fn tile_random(t: &[f64; 6], depth: u32) -> f64 {
    let bits = (t[2].to_bits() ^ t[5].to_bits()).wrapping_mul(6364136223846793005)
        .wrapping_add((depth as u64).wrapping_mul(1442695040888963407));
    (bits >> 11) as f64 / (1u64 << 53) as f64
}
