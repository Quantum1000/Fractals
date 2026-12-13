/// Expression evaluator.
///
/// Evaluates an `Expr` AST node against an `EvalContext` and returns a
/// `Value`.  All values are `Option<_>` — `None` represents the `.frac`
/// `none` literal and propagates through arithmetic.

use std::collections::HashMap;
use crate::ast::*;
use super::{DeclTables, Value};

/// Everything the expression evaluator can read.
pub struct EvalContext<'a> {
    /// Current scope's variables (variable name → optional value).
    pub state: &'a HashMap<String, Option<Value>>,
    /// Current tile's centroid in world space.
    pub pos: [f64; 2],
    /// Current tile-local canonical coordinates (`local`).
    pub local: [f64; 2],
    /// Geometric parameters from the similarity transform.
    pub scale: f64,
    pub orientation: f64,  // degrees
    pub shear: f64,
    pub stretch: f64,
    /// Recursion depth (root = 0).
    pub depth: u32,
    /// Deterministic random value for this tile instance (0.0 … 1.0).
    pub random: f64,
    /// `child.index` — only valid inside child injection blocks.
    pub child_index: Option<u32>,
    /// `child.canonical_orientation` — only valid inside child injection blocks.
    pub child_orientation: Option<Value>,
    /// Declared functions, structs, and schemes.
    pub tables: &'a DeclTables,
}

impl<'a> EvalContext<'a> {
    pub fn with_state<'b>(&self, state: &'b HashMap<String, Option<Value>>) -> EvalContext<'b>
    where
        'a: 'b,
    {
        EvalContext {
            state,
            pos: self.pos,
            local: self.local,
            scale: self.scale,
            orientation: self.orientation,
            shear: self.shear,
            stretch: self.stretch,
            depth: self.depth,
            random: self.random,
            child_index: self.child_index,
            child_orientation: self.child_orientation.clone(),
            tables: self.tables,
        }
    }
}

/// Default-construct a struct value from its declared field defaults.
pub fn default_struct(sname: &str, ctx: &EvalContext) -> Option<Value> {
    let sdecl = ctx.tables.structs.get(sname)?;
    let empty = HashMap::new();
    let empty_ctx = ctx.with_state(&empty);
    let mut fields = HashMap::new();
    for f in &sdecl.fields {
        let val = if let Some(def) = &f.node.default {
            eval(&def.node, &empty_ctx)
        } else if let Some(te) = &f.node.ty {
            default_for_type(&te.node, &empty_ctx)
        } else {
            Option::None
        };
        fields.insert(f.node.name.0.node.clone(), val);
    }
    Some(Value::Struct { ty: sname.to_string(), fields })
}

pub fn default_for_type(te: &TypeExpr, ctx: &EvalContext) -> Option<Value> {
    match &te.kind {
        TypeExprKind::Named(name) => default_struct(name, ctx),
        _ => Option::None,
    }
}

/// Bind positional & named arguments to parameter declarations (using defaults
/// for omitted optional parameters).
pub fn bind_args(
    params: &[Spanned<FieldDecl>],
    args: &[Spanned<CallArg>],
    ctx: &EvalContext,
) -> HashMap<String, Option<Value>> {
    let mut bound: Vec<Option<Option<Value>>> = vec![None; params.len()];
    let mut pos_idx = 0usize;

    for arg in args {
        let val = eval(&arg.node.value.node, ctx);
        if let Some(ref name) = arg.node.name {
            if let Some(idx) = params.iter().position(|p| p.node.name.0.node == name.0.node) {
                bound[idx] = Some(val);
            }
        } else {
            while pos_idx < bound.len() && bound[pos_idx].is_some() {
                pos_idx += 1;
            }
            if pos_idx < bound.len() {
                bound[pos_idx] = Some(val);
                pos_idx += 1;
            }
        }
    }

    let empty = HashMap::new();
    let def_ctx = ctx.with_state(&empty);
    let mut out = HashMap::new();
    for (i, p) in params.iter().enumerate() {
        let val = match bound[i].take() {
            Some(v) => v,
            None => p.node.default.as_ref().and_then(|d| eval(&d.node, &def_ctx)),
        };
        out.insert(p.node.name.0.node.clone(), val);
    }
    out
}

pub fn eval(expr: &Expr, ctx: &EvalContext) -> Option<Value> {
    use Expr::*;
    match expr {
        // Literals
        Float(f)  => Some(Value::Float(*f)),
        Bool(b)   => Some(Value::Bool(*b)),
        None      => Option::None,
        GroupElem { group, element } => {
            Some(Value::GroupElem { group: group.node.clone(), element: element.node.clone() })
        }
        PermLiteral(elems) => {
            let perm: Vec<u32> = elems.iter().map(|e| e.node).collect();
            Some(Value::Perm(perm))
        }

        // Vector & color constructors
        Vec2(x, y) => Some(Value::Vec2([eval_float(&x.node, ctx)?, eval_float(&y.node, ctx)?])),
        Vec3(x, y, z) => Some(Value::Vec3([
            eval_float(&x.node, ctx)?,
            eval_float(&y.node, ctx)?,
            eval_float(&z.node, ctx)?,
        ])),
        Vec4(x, y, z, w) => Some(Value::Vec4([
            eval_float(&x.node, ctx)?,
            eval_float(&y.node, ctx)?,
            eval_float(&z.node, ctx)?,
            eval_float(&w.node, ctx)?,
        ])),
        Rgb(r, g, b) => Some(Value::Color([
            eval_float(&r.node, ctx)?,
            eval_float(&g.node, ctx)?,
            eval_float(&b.node, ctx)?,
            1.0,
        ])),
        Rgba(args) => {
            if args.len() == 2 {
                let a = eval_float(&args[1].node, ctx)?;
                match eval(&args[0].node, ctx)? {
                    Value::Color([r, g, b, _]) | Value::Vec4([r, g, b, _]) => {
                        Some(Value::Color([r, g, b, a]))
                    }
                    Value::Vec3([r, g, b]) => Some(Value::Color([r, g, b, a])),
                    _ => Option::None,
                }
            } else if args.len() == 4 {
                Some(Value::Color([
                    eval_float(&args[0].node, ctx)?,
                    eval_float(&args[1].node, ctx)?,
                    eval_float(&args[2].node, ctx)?,
                    eval_float(&args[3].node, ctx)?,
                ]))
            } else {
                Option::None
            }
        }

        // Struct literal
        StructInit { ty, fields } => {
            let mut base = match default_struct(&ty.0.node, ctx) {
                Some(Value::Struct { fields, .. }) => fields,
                _ => HashMap::new(),
            };
            for f in fields {
                let val = eval(&f.node.1.node, ctx);
                base.insert(f.node.0.0.node.clone(), val);
            }
            Some(Value::Struct { ty: ty.0.node.clone(), fields: base })
        }

        // Field access
        FieldAccess(base, field) => {
            let v = eval(&base.node, ctx)?;
            let f = field.node.as_str();
            match v {
                Value::Vec2([x, y]) => match f {
                    "x" | "lo" => Some(Value::Float(x)),
                    "y" | "hi" => Some(Value::Float(y)),
                    _ => Option::None,
                },
                Value::Vec3([x, y, z]) => match f {
                    "x" | "r" => Some(Value::Float(x)),
                    "y" | "g" => Some(Value::Float(y)),
                    "z" | "b" => Some(Value::Float(z)),
                    _ => Option::None,
                },
                Value::Vec4([x, y, z, w]) | Value::Color([x, y, z, w]) => match f {
                    "x" | "r" => Some(Value::Float(x)),
                    "y" | "g" => Some(Value::Float(y)),
                    "z" | "b" => Some(Value::Float(z)),
                    "w" | "a" => Some(Value::Float(w)),
                    _ => Option::None,
                },
                Value::Struct { fields, .. } => fields.get(f).cloned().flatten(),
                Value::Scheme { params, state, .. } => {
                    state.get(f).or_else(|| params.get(f)).cloned().flatten()
                }
                _ => Option::None,
            }
        }

        // Pure method call
        MethodCall { receiver, method, args } => {
            let recv_val = eval(&receiver.node, ctx)?;
            let mname = method.0.node.as_str();
            match recv_val {
                Value::Struct { ty, fields } => {
                    let sdecl = ctx.tables.structs.get(&ty)?;
                    let m = sdecl.methods.iter().find(|m| m.node.name.0.node == mname)?;
                    let MethodBody::Expr(ref body_expr) = m.node.body else { return Option::None; };
                    let mut call_state = fields;
                    call_state.extend(bind_args(&m.node.params, args, ctx));
                    let call_ctx = ctx.with_state(&call_state);
                    eval(&body_expr.node, &call_ctx)
                }
                Value::Scheme { ty, params, state } => {
                    let sdecl = ctx.tables.schemes.get(&ty)?;
                    let m = sdecl.methods.iter().find(|m| m.node.name.0.node == mname)?;
                    let MethodBody::Expr(ref body_expr) = m.node.body else { return Option::None; };
                    let mut call_state = params;
                    call_state.extend(state);
                    call_state.extend(bind_args(&m.node.params, args, ctx));
                    let call_ctx = ctx.with_state(&call_state);
                    eval(&body_expr.node, &call_ctx)
                }
                _ => Option::None,
            }
        }

        // Block with `let` bindings
        Block { lets, expr } => {
            let mut local_state = ctx.state.clone();
            for lb in lets {
                let lctx = ctx.with_state(&local_state);
                let val = eval(&lb.node.value.node, &lctx);
                local_state.insert(lb.node.name.0.node.clone(), val);
            }
            let lctx = ctx.with_state(&local_state);
            eval(&expr.node, &lctx)
        }

        // Variable access
        Var(vref) => {
            ctx.state.get(&vref.0.node).cloned().flatten()
        }

        // Geometric inputs
        PosX        => Some(Value::Float(ctx.pos[0])),
        PosY        => Some(Value::Float(ctx.pos[1])),
        Local       => Some(Value::Vec2(ctx.local)),
        Scale       => Some(Value::Float(ctx.scale)),
        Orientation => Some(Value::Float(ctx.orientation)),
        Shear       => Some(Value::Float(ctx.shear)),
        Stretch     => Some(Value::Float(ctx.stretch)),
        Depth       => Some(Value::Float(ctx.depth as f64)),
        Random      => Some(Value::Float(ctx.random)),
        ChildIndex  => ctx.child_index.map(|i| Value::Float(i as f64)),
        ChildCanonicalOrientation => ctx.child_orientation.clone(),

        // Arithmetic — float or componentwise vector (with scalar broadcast)
        Neg(e) => map_unary_numeric(eval(&e.node, ctx)?, |x| -x),
        Add(a, b) => map_binary_numeric(eval(&a.node, ctx)?, eval(&b.node, ctx)?, |x, y| x + y),
        Sub(a, b) => map_binary_numeric(eval(&a.node, ctx)?, eval(&b.node, ctx)?, |x, y| x - y),
        Mul(a, b) => map_binary_numeric(eval(&a.node, ctx)?, eval(&b.node, ctx)?, |x, y| x * y),
        Div(a, b) => map_binary_numeric(eval(&a.node, ctx)?, eval(&b.node, ctx)?, |x, y| {
            if y.abs() < 1e-15 { 0.0 } else { x / y }
        }),

        // Math functions
        Sin(e)  => map_unary_numeric(eval(&e.node, ctx)?, |x| x.to_radians().sin()),
        Cos(e)  => map_unary_numeric(eval(&e.node, ctx)?, |x| x.to_radians().cos()),
        Exp(e)  => map_unary_numeric(eval(&e.node, ctx)?, |x| x.exp()),
        Sqrt(e) => map_unary_numeric(eval(&e.node, ctx)?, |x| x.max(0.0).sqrt()),
        Abs(e)  => map_unary_numeric(eval(&e.node, ctx)?, |x| x.abs()),
        Log(e)  => map_unary_numeric(eval(&e.node, ctx)?, |x| x.max(f64::EPSILON).ln()),

        Length(e) => match eval(&e.node, ctx)? {
            Value::Float(x) => Some(Value::Float(x.abs())),
            Value::Vec2([x, y]) => Some(Value::Float((x*x + y*y).sqrt())),
            Value::Vec3([x, y, z]) => Some(Value::Float((x*x + y*y + z*z).sqrt())),
            Value::Vec4([x, y, z, w]) | Value::Color([x, y, z, w]) => {
                Some(Value::Float((x*x + y*y + z*z + w*w).sqrt()))
            }
            _ => Option::None,
        },
        Dot(a, b) => match (eval(&a.node, ctx)?, eval(&b.node, ctx)?) {
            (Value::Float(x), Value::Float(y)) => Some(Value::Float(x * y)),
            (Value::Vec2(u), Value::Vec2(v)) => Some(Value::Float(u[0]*v[0] + u[1]*v[1])),
            (Value::Vec3(u), Value::Vec3(v)) => Some(Value::Float(u[0]*v[0] + u[1]*v[1] + u[2]*v[2])),
            (Value::Vec4(u), Value::Vec4(v)) | (Value::Color(u), Value::Color(v)) => {
                Some(Value::Float(u[0]*v[0] + u[1]*v[1] + u[2]*v[2] + u[3]*v[3]))
            }
            _ => Option::None,
        },
        Min(a, b) => map_binary_numeric(eval(&a.node, ctx)?, eval(&b.node, ctx)?, f64::min),
        Max(a, b) => map_binary_numeric(eval(&a.node, ctx)?, eval(&b.node, ctx)?, f64::max),

        Lerp(a, b, t) => {
            let va = eval(&a.node, ctx)?;
            let vb = eval(&b.node, ctx)?;
            let vt = eval(&t.node, ctx)?;
            eval_lerp(va, vb, vt)
        }
        Clamp(x, lo, hi) => {
            let vx  = eval(&x.node, ctx)?;
            let vlo = eval(&lo.node, ctx)?;
            let vhi = eval(&hi.node, ctx)?;
            eval_clamp(vx, vlo, vhi)
        }
        Smoothstep(e0, e1, x) => {
            let v0 = eval_float(&e0.node, ctx)?;
            let v1 = eval_float(&e1.node, ctx)?;
            let vx = eval_float(&x.node, ctx)?;
            let denom = v1 - v0;
            let t = if denom.abs() < 1e-15 { 0.0 } else { ((vx - v0) / denom).clamp(0.0, 1.0) };
            Some(Value::Float(t * t * (3.0 - 2.0 * t)))
        }

        // Null coalescing
        NullCoalesce(x, default) => {
            eval(&x.node, ctx).or_else(|| eval(&default.node, ctx))
        }

        // Comparisons
        Lt(a,b) => cmp_float(a, b, ctx, |x,y| x < y),
        Gt(a,b) => cmp_float(a, b, ctx, |x,y| x > y),
        Le(a,b) => cmp_float(a, b, ctx, |x,y| x <= y),
        Ge(a,b) => cmp_float(a, b, ctx, |x,y| x >= y),
        Eq(a,b) => {
            let va = eval(&a.node, ctx)?;
            let vb = eval(&b.node, ctx)?;
            Some(Value::Bool(va == vb))
        }
        Ne(a,b) => {
            let va = eval(&a.node, ctx)?;
            let vb = eval(&b.node, ctx)?;
            Some(Value::Bool(va != vb))
        }

        // Logic
        And(a,b) => {
            let va = eval_bool(&a.node, ctx)?;
            if !va { return Some(Value::Bool(false)); }
            let vb = eval_bool(&b.node, ctx)?;
            Some(Value::Bool(vb))
        }
        Or(a,b) => {
            let va = eval_bool(&a.node, ctx)?;
            if va { return Some(Value::Bool(true)); }
            let vb = eval_bool(&b.node, ctx)?;
            Some(Value::Bool(vb))
        }
        Not(e) => Some(Value::Bool(!eval_bool(&e.node, ctx)?)),

        // Conditional
        If { condition, then_expr, else_expr } => {
            let cond = eval_bool(&condition.node, ctx)?;
            if cond { eval(&then_expr.node, ctx) } else { eval(&else_expr.node, ctx) }
        }

        // Group / perm operations
        Compose(a, b) => {
            let va = eval(&a.node, ctx)?;
            let vb = eval(&b.node, ctx)?;
            compose_values(va, vb)
        }
        Inverse(e) => {
            let v = eval(&e.node, ctx)?;
            inverse_value(v)
        }

        // User-defined function call
        Call { func, args } => {
            let fname = &func.0.node;
            let fdecl = ctx.tables.functions.get(fname.as_str())?;
            let call_state = bind_args(&fdecl.params, args, ctx);
            let call_ctx = EvalContext {
                state: &call_state,
                pos: ctx.pos,
                local: ctx.local,
                scale: ctx.scale,
                orientation: ctx.orientation,
                shear: ctx.shear,
                stretch: ctx.stretch,
                depth: ctx.depth,
                random: ctx.random,
                child_index: Option::None,
                child_orientation: Option::None,
                tables: ctx.tables,
            };
            eval(&fdecl.body.node, &call_ctx)
        }

        // Lists
        ListLiteral(elems) => {
            let items: Vec<Option<Value>> = elems.iter().map(|e| eval(&e.node, ctx)).collect();
            Some(Value::List(items))
        }
        Index(x, i) => {
            let lst = match eval(&x.node, ctx)? {
                Value::List(v) => v,
                _ => return Option::None,
            };
            let idx = eval_float(&i.node, ctx)?;
            if !idx.is_finite() || idx < 0.0 || idx.fract() != 0.0 {
                return Option::None;
            }
            lst.get(idx as usize).cloned().flatten()
        }
        Len(x) => match eval(&x.node, ctx)? {
            Value::List(v) => Some(Value::Float(v.len() as f64)),
            _ => Option::None,
        },
        Concat(a, b) => match (eval(&a.node, ctx)?, eval(&b.node, ctx)?) {
            (Value::List(mut la), Value::List(lb)) => { la.extend(lb); Some(Value::List(la)) }
            _ => Option::None,
        },
        Append(x, e) => {
            let v = eval(&x.node, ctx)?;
            let ev = eval(&e.node, ctx);
            match v {
                Value::List(mut l) => { l.push(ev); Some(Value::List(l)) }
                _ => Option::None,
            }
        }
    }
}

// ── Public helpers ────────────────────────────────────────────────────────────

pub fn eval_as_float(expr: &Expr, ctx: &EvalContext) -> Option<f64> {
    match eval(expr, ctx)? {
        Value::Float(f) => Some(f),
        Value::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

pub fn eval_bool_public(expr: &Expr, ctx: &EvalContext) -> Option<bool> {
    eval_bool(expr, ctx)
}

// ── Private helpers ───────────────────────────────────────────────────────────

fn eval_float(expr: &Expr, ctx: &EvalContext) -> Option<f64> {
    match eval(expr, ctx)? {
        Value::Float(f) => Some(f),
        _ => Option::None,
    }
}

fn eval_bool(expr: &Expr, ctx: &EvalContext) -> Option<bool> {
    match eval(expr, ctx)? {
        Value::Bool(b) => Some(b),
        Value::Float(f) => Some(f != 0.0),
        _ => Option::None,
    }
}

fn map_unary_numeric(v: Value, f: impl Fn(f64) -> f64) -> Option<Value> {
    match v {
        Value::Float(x) => Some(Value::Float(f(x))),
        Value::Vec2([a, b]) => Some(Value::Vec2([f(a), f(b)])),
        Value::Vec3([a, b, c]) => Some(Value::Vec3([f(a), f(b), f(c)])),
        Value::Vec4([a, b, c, d]) => Some(Value::Vec4([f(a), f(b), f(c), f(d)])),
        Value::Color([a, b, c, d]) => Some(Value::Color([f(a), f(b), f(c), f(d)])),
        _ => None,
    }
}

fn map_binary_numeric(a: Value, b: Value, f: impl Fn(f64, f64) -> f64) -> Option<Value> {
    match (a, b) {
        (Value::Float(x), Value::Float(y)) => Some(Value::Float(f(x, y))),
        (Value::Vec2(u), Value::Vec2(v)) => Some(Value::Vec2([f(u[0], v[0]), f(u[1], v[1])])),
        (Value::Vec2(u), Value::Float(s)) => Some(Value::Vec2([f(u[0], s), f(u[1], s)])),
        (Value::Float(s), Value::Vec2(u)) => Some(Value::Vec2([f(s, u[0]), f(s, u[1])])),
        (Value::Vec3(u), Value::Vec3(v)) => Some(Value::Vec3([f(u[0], v[0]), f(u[1], v[1]), f(u[2], v[2])])),
        (Value::Vec3(u), Value::Float(s)) => Some(Value::Vec3([f(u[0], s), f(u[1], s), f(u[2], s)])),
        (Value::Float(s), Value::Vec3(u)) => Some(Value::Vec3([f(s, u[0]), f(s, u[1]), f(s, u[2])])),
        (Value::Vec4(u), Value::Vec4(v)) => Some(Value::Vec4([f(u[0], v[0]), f(u[1], v[1]), f(u[2], v[2]), f(u[3], v[3])])),
        (Value::Vec4(u), Value::Float(s)) => Some(Value::Vec4([f(u[0], s), f(u[1], s), f(u[2], s), f(u[3], s)])),
        (Value::Float(s), Value::Vec4(u)) => Some(Value::Vec4([f(s, u[0]), f(s, u[1]), f(s, u[2]), f(s, u[3])])),
        (Value::Color(u), Value::Color(v)) => Some(Value::Color([f(u[0], v[0]), f(u[1], v[1]), f(u[2], v[2]), f(u[3], v[3])])),
        (Value::Color(u), Value::Float(s)) => Some(Value::Color([f(u[0], s), f(u[1], s), f(u[2], s), f(u[3], s)])),
        (Value::Float(s), Value::Color(u)) => Some(Value::Color([f(s, u[0]), f(s, u[1]), f(s, u[2]), f(s, u[3])])),
        _ => None,
    }
}

fn lerp1(a: f64, b: f64, t: f64) -> f64 { a + (b - a) * t }

fn eval_lerp(a: Value, b: Value, t: Value) -> Option<Value> {
    match (a, b, t) {
        (Value::Float(x), Value::Float(y), Value::Float(s)) => Some(Value::Float(lerp1(x, y, s))),
        (Value::Vec2(u), Value::Vec2(v), Value::Float(s)) => {
            Some(Value::Vec2([lerp1(u[0], v[0], s), lerp1(u[1], v[1], s)]))
        }
        (Value::Vec2(u), Value::Vec2(v), Value::Vec2(s)) => {
            Some(Value::Vec2([lerp1(u[0], v[0], s[0]), lerp1(u[1], v[1], s[1])]))
        }
        (Value::Vec3(u), Value::Vec3(v), Value::Float(s)) => {
            Some(Value::Vec3([lerp1(u[0], v[0], s), lerp1(u[1], v[1], s), lerp1(u[2], v[2], s)]))
        }
        (Value::Vec4(u), Value::Vec4(v), Value::Float(s)) => {
            Some(Value::Vec4([
                lerp1(u[0], v[0], s), lerp1(u[1], v[1], s),
                lerp1(u[2], v[2], s), lerp1(u[3], v[3], s),
            ]))
        }
        (Value::Color(u), Value::Color(v), Value::Float(s)) => {
            Some(Value::Color([
                lerp1(u[0], v[0], s), lerp1(u[1], v[1], s),
                lerp1(u[2], v[2], s), lerp1(u[3], v[3], s),
            ]))
        }
        _ => None,
    }
}

fn eval_clamp(x: Value, lo: Value, hi: Value) -> Option<Value> {
    match (x, lo, hi) {
        (Value::Float(v), Value::Float(l), Value::Float(h)) => Some(Value::Float(v.clamp(l, h))),
        (Value::Vec2(v), Value::Float(l), Value::Float(h)) => Some(Value::Vec2([v[0].clamp(l, h), v[1].clamp(l, h)])),
        (Value::Vec3(v), Value::Float(l), Value::Float(h)) => Some(Value::Vec3([v[0].clamp(l, h), v[1].clamp(l, h), v[2].clamp(l, h)])),
        (Value::Vec4(v), Value::Float(l), Value::Float(h)) => Some(Value::Vec4([v[0].clamp(l, h), v[1].clamp(l, h), v[2].clamp(l, h), v[3].clamp(l, h)])),
        (Value::Color(v), Value::Float(l), Value::Float(h)) => Some(Value::Color([v[0].clamp(l, h), v[1].clamp(l, h), v[2].clamp(l, h), v[3].clamp(l, h)])),
        _ => None,
    }
}

fn cmp_float(
    a: &Spanned<Expr>,
    b: &Spanned<Expr>,
    ctx: &EvalContext,
    f: impl Fn(f64, f64) -> bool,
) -> Option<Value> {
    let va = eval_float(&a.node, ctx)?;
    let vb = eval_float(&b.node, ctx)?;
    Some(Value::Bool(f(va, vb)))
}

fn compose_values(a: Value, b: Value) -> Option<Value> {
    match (a, b) {
        (Value::Perm(pa), Value::Perm(pb)) => {
            if pa.len() != pb.len() { return Option::None; }
            let c: Vec<u32> = pb.iter().map(|&j| pa[j as usize]).collect();
            Some(Value::Perm(c))
        }
        (Value::GroupElem { group: ga, element: ea }, Value::GroupElem { group: gb, element: eb }) => {
            if ga != gb { return Option::None; }
            Some(Value::GroupElem { group: ga, element: format!("compose({ea},{eb})") })
        }
        _ => Option::None,
    }
}

fn inverse_value(v: Value) -> Option<Value> {
    match v {
        Value::Perm(p) => {
            let n = p.len();
            let mut inv = vec![0u32; n];
            for (i, &j) in p.iter().enumerate() {
                inv[j as usize] = i as u32;
            }
            Some(Value::Perm(inv))
        }
        Value::GroupElem { group, element } => {
            Some(Value::GroupElem { group, element: format!("inverse({element})") })
        }
        _ => Option::None,
    }
}
