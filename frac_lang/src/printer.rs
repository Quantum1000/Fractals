use crate::ast::*;

// ---------------------------------------------------------------------------
// Indentation helper
// ---------------------------------------------------------------------------

struct Printer {
    buf: String,
    indent: usize,
}

impl Printer {
    fn new() -> Self {
        Self { buf: String::new(), indent: 0 }
    }

    fn indent(&mut self)   { self.indent += 1; }
    fn dedent(&mut self)   { self.indent = self.indent.saturating_sub(1); }

    fn line(&mut self, s: &str) {
        for _ in 0..self.indent {
            self.buf.push_str("    ");
        }
        self.buf.push_str(s);
        self.buf.push('\n');
    }

}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

pub fn print_file(file: &File) -> String {
    let mut p = Printer::new();
    let mut first = true;
    for item in &file.items {
        if !first { p.buf.push('\n'); }
        first = false;
        print_item(&mut p, &item.node);
    }
    p.buf
}

// ---------------------------------------------------------------------------
// Items
// ---------------------------------------------------------------------------

fn print_item(p: &mut Printer, item: &Item) {
    match item {
        Item::Tile(t)      => print_tile_decl(p, t),
        Item::Partition(d) => print_partition_decl(p, d),
        Item::Struct(s)    => print_struct_decl(p, s),
        Item::Scheme(s)    => print_scheme_decl(p, s),
        Item::Function(f)  => print_function_decl(p, f),
        Item::Pattern(pat) => print_pattern_decl(p, pat),
    }
}

// ---------------------------------------------------------------------------
// Tile
// ---------------------------------------------------------------------------

fn print_tile_decl(p: &mut Printer, t: &TileDecl) {
    p.line(&format!("tile {} {{", t.name.0.node));
    p.indent();
    if let Some(ref c) = t.circle {
        p.line(&format!(
            "circle ({}, {}) radius {}",
            fmt_f64(c.node.center.x),
            fmt_f64(c.node.center.y),
            fmt_f64(c.node.radius),
        ));
    } else {
        p.line(&format!("sides {}", t.sides.node));

        let pts: Vec<String> = t
            .canonical
            .iter()
            .enumerate()
            .map(|(i, pt)| {
                if let Some(Some(ref expr)) = t.canonical_exprs.get(i) {
                    fmt_geom_point(expr)
                } else {
                    fmt_point(&pt.node)
                }
            })
            .collect();
        p.line(&format!("canonical {}", pts.join(" ")));

        for ec in &t.edge_curves {
            let suffix = fmt_edge_curve(&ec.node.curve);
            if !suffix.is_empty() {
                p.line(&format!("edge {}{suffix}", ec.node.edge_index.node));
            }
        }
    }

    if let Some(w) = &t.warp {
        p.line(&fmt_warp_call(&w.node));
    }

    if let Some(sym) = &t.symmetry {
        if t.circle.is_none() || sym.node != SymmetryGroup::Dihedral(4) {
            p.line(&format!("symmetry {}", fmt_symmetry(&sym.node)));
        }
    }
    p.dedent();
    p.line("}");
}

fn fmt_edge_curve(curve: &EdgeCurve) -> String {
    match curve {
        EdgeCurve::Line => String::new(),
        EdgeCurve::Arc { bulge, bulge_expr } => {
            let b = match bulge_expr {
                Some(expr) => fmt_geom_scalar(expr),
                None => fmt_f64(*bulge),
            };
            format!(" arc {b}")
        }
        EdgeCurve::Bezier { c1, c2, c1_expr, c2_expr } => {
            let s1 = match c1_expr {
                Some(e) => fmt_geom_point(e),
                None => fmt_point(c1),
            };
            let s2 = match c2_expr {
                Some(e) => fmt_geom_point(e),
                None => fmt_point(c2),
            };
            format!(" bezier {s1} {s2}")
        }
    }
}

fn fmt_warp_call(w: &WarpCall) -> String {
    let args: Vec<String> = w.args.iter().map(|a| fmt_call_arg(&a.node)).collect();
    format!("warp {}({})", w.kind.node, args.join(", "))
}

fn fmt_point(pt: &Point) -> String {
    format!("({}, {})", fmt_f64(pt.x), fmt_f64(pt.y))
}

pub fn fmt_geom_point(gp: &GeomPoint) -> String {
    match gp {
        GeomPoint::Coords(ex, ey) => format!("({}, {})", fmt_geom_scalar(ex), fmt_geom_scalar(ey)),
        GeomPoint::Ref(r) => match r {
            GeomVertRef::Local(name) => name.clone(),
            GeomVertRef::Parent(v) => format!("parent.{v}"),
            GeomVertRef::Child { child, vertex } => format!("child.{child}.{vertex}"),
            GeomVertRef::Sibling { sibling, vertex } => format!("sibling.{sibling}.{vertex}"),
        },
        GeomPoint::Lerp { a, b, t } => format!(
            "lerp({}, {}, {})",
            fmt_geom_point(a),
            fmt_geom_point(b),
            fmt_geom_scalar(t)
        ),
        GeomPoint::Mid(a, b) => format!("mid({}, {})", fmt_geom_point(a), fmt_geom_point(b)),
        GeomPoint::Foot { p, a, b } => format!(
            "foot({}, {} -- {})",
            fmt_geom_point(p),
            fmt_geom_point(a),
            fmt_geom_point(b)
        ),
        GeomPoint::Intersect { a, b, c, d } => format!(
            "intersect({} -- {}, {} -- {})",
            fmt_geom_point(a),
            fmt_geom_point(b),
            fmt_geom_point(c),
            fmt_geom_point(d)
        ),
        GeomPoint::Parallel { p, a, b, e0, e1 } => format!(
            "parallel({}, {} -- {}, {} -- {})",
            fmt_geom_point(p),
            fmt_geom_point(a),
            fmt_geom_point(b),
            fmt_geom_point(e0),
            fmt_geom_point(e1)
        ),
        GeomPoint::Offset { p, a, b, d } => format!(
            "offset({}, {} -- {}, {})",
            fmt_geom_point(p),
            fmt_geom_point(a),
            fmt_geom_point(b),
            fmt_geom_scalar(d)
        ),
        GeomPoint::CircleHit { c1, r1, c2, r2, sign } => {
            let s = if *sign < 0 { "-" } else { "+" };
            format!(
                "circle_hit({}, {}, {}, {}, {s})",
                fmt_geom_point(c1),
                fmt_geom_scalar(r1),
                fmt_geom_point(c2),
                fmt_geom_scalar(r2)
            )
        }
        GeomPoint::CircleLine { c, r, a, b, sign } => {
            let s = if *sign < 0 { "-" } else { "+" };
            format!(
                "circle_line({}, {}, {} -- {}, {s})",
                fmt_geom_point(c),
                fmt_geom_scalar(r),
                fmt_geom_point(a),
                fmt_geom_point(b)
            )
        }
        GeomPoint::Rot { p, origin, angle } => format!(
            "rot({}, {}, {})",
            fmt_geom_point(p),
            fmt_geom_point(origin),
            fmt_geom_scalar(angle)
        ),
        GeomPoint::Add(a, b) => format!("{} + {}", fmt_geom_point(a), fmt_geom_point(b)),
        GeomPoint::Sub(a, b) => format!("{} - {}", fmt_geom_point(a), fmt_geom_point(b)),
    }
}

pub fn fmt_geom_scalar(gs: &GeomScalar) -> String {
    fn prec(gs: &GeomScalar) -> u8 {
        match gs {
            GeomScalar::BinOp { op: GeomBinOp::Add | GeomBinOp::Sub, .. } => 1,
            GeomScalar::BinOp { op: GeomBinOp::Mul | GeomBinOp::Div, .. } => 2,
            GeomScalar::Neg(_) => 3,
            _ => 4,
        }
    }
    match gs {
        GeomScalar::Number(v) => fmt_f64(*v),
        GeomScalar::Ident(s) => s.clone(),
        GeomScalar::Neg(inner) => {
            if prec(inner) < 3 {
                format!("-({})", fmt_geom_scalar(inner))
            } else {
                format!("-{}", fmt_geom_scalar(inner))
            }
        }
        GeomScalar::BinOp { op, lhs, rhs } => {
            let p = prec(gs);
            let ls = if prec(lhs) < p {
                format!("({})", fmt_geom_scalar(lhs))
            } else {
                fmt_geom_scalar(lhs)
            };
            let rs = if prec(rhs) < p
                || (prec(rhs) == p && matches!(op, GeomBinOp::Sub | GeomBinOp::Div))
            {
                format!("({})", fmt_geom_scalar(rhs))
            } else {
                fmt_geom_scalar(rhs)
            };
            let sym = match op {
                GeomBinOp::Add => "+",
                GeomBinOp::Sub => "-",
                GeomBinOp::Mul => "*",
                GeomBinOp::Div => "/",
            };
            format!("{ls} {sym} {rs}")
        }
        GeomScalar::Call { func, args } => {
            let s: Vec<String> = args.iter().map(fmt_geom_scalar).collect();
            format!("{func}({})", s.join(", "))
        }
        GeomScalar::Dist(a, b) => format!("dist({}, {})", fmt_geom_point(a), fmt_geom_point(b)),
        GeomScalar::Angle(a, b) => format!("angle({}, {})", fmt_geom_point(a), fmt_geom_point(b)),
        GeomScalar::CoordX(p) => format!("x({})", fmt_geom_point(p)),
        GeomScalar::CoordY(p) => format!("y({})", fmt_geom_point(p)),
    }
}

fn fmt_symmetry(g: &SymmetryGroup) -> String {
    match g {
        SymmetryGroup::Trivial    => "trivial".into(),
        SymmetryGroup::Cyclic(n)  => format!("c{n}"),
        SymmetryGroup::Dihedral(n)=> format!("d{n}"),
    }
}

// ---------------------------------------------------------------------------
// Partition
// ---------------------------------------------------------------------------

fn print_partition_decl(p: &mut Printer, d: &PartitionDecl) {
    p.line(&format!("partition {}.{} {{", d.tile.0.node, d.name.0.node));
    p.indent();

    for v in &d.vertices {
        let kind = match v.node.kind {
            VertexKind::Edge => "edge",
            VertexKind::Interior => "interior",
            VertexKind::Aux => "aux",
        };
        let rhs = match &v.node.expr {
            Some(expr) => fmt_geom_point(expr),
            None => fmt_point(&v.node.pos.node),
        };
        p.line(&format!("{} {} = {}", kind, v.node.name.0.node, rhs));
    }

    for g in &d.guides {
        p.line(&format!("guide {} -- {}{}", g.node.from.0.node, g.node.to.0.node, fmt_edge_curve(&g.node.curve)));
    }

    for c in &d.cuts {
        p.line(&format!("cut {} -- {}{}", c.node.from.0.node, c.node.to.0.node, fmt_edge_curve(&c.node.curve)));
    }

    for cn in &d.child_names {
        let name_part = cn.node.name.as_ref().map(|n| format!(" = {}", n.0.node)).unwrap_or_default();
        let tile_part = cn.node.tile_override.as_ref().map(|t| format!(" : {}", t.0.node)).unwrap_or_default();
        p.line(&format!("child {}{}{}", cn.node.index.node, name_part, tile_part));
    }

    for peel in &d.peels {
        let name_part = peel.node.name.as_ref().map(|n| format!(" as {}", n.0.node)).unwrap_or_default();
        let tile_part = peel.node.tile.as_ref().map(|t| format!(" : {}", t.0.node)).unwrap_or_default();
        p.line(&format!("peel {}{}{}", fmt_point(&peel.node.shift.node), name_part, tile_part));
    }

    p.dedent();
    p.line("}");
}

// ---------------------------------------------------------------------------
// Type annotations, Structs, Schemes (v2)
// ---------------------------------------------------------------------------

fn fmt_type_expr(ty: &TypeExpr) -> String {
    let base = match &ty.kind {
        TypeExprKind::Float { range: None } => "float".into(),
        TypeExprKind::Float { range: Some((lo, hi)) } => {
            format!("float({}..{})", fmt_f64(*lo), fmt_f64(*hi))
        }
        TypeExprKind::Bool => "bool".into(),
        TypeExprKind::Vec2 => "vec2".into(),
        TypeExprKind::Vec3 => "vec3".into(),
        TypeExprKind::Vec4 => "vec4".into(),
        TypeExprKind::Color => "color".into(),
        TypeExprKind::Perm => "perm".into(),
        TypeExprKind::GroupElem(None) => "group_elem".into(),
        TypeExprKind::GroupElem(Some(g)) => format!("group_elem({})", fmt_symmetry(g)),
        TypeExprKind::TileRef => "tile_ref".into(),
        TypeExprKind::List(inner) => format!("list({})", fmt_type_expr(inner)),
        TypeExprKind::Named(name) => name.clone(),
    };
    if ty.nullable { format!("{base}?") } else { base }
}

fn fmt_field_decl(f: &FieldDecl) -> String {
    let mut s = f.name.0.node.clone();
    if let Some(ty) = &f.ty {
        s.push_str(": ");
        s.push_str(&fmt_type_expr(&ty.node));
    }
    if let Some(def) = &f.default {
        s.push_str(" = ");
        s.push_str(&fmt_expr(&def.node));
    }
    s
}

fn print_params_block(p: &mut Printer, block: &ParamsBlock) {
    p.line("params {");
    p.indent();
    for param in &block.params {
        p.line(&fmt_field_decl(&param.node));
    }
    p.dedent();
    p.line("}");
}

fn print_method_decl(p: &mut Printer, m: &MethodDecl) {
    let kw = if m.is_mut { "mut fn" } else { "fn" };
    let params: Vec<String> = m.params.iter().map(|pm| fmt_field_decl(&pm.node)).collect();
    let ret = m.return_ty.as_ref()
        .map(|t| format!(" -> {}", fmt_type_expr(&t.node)))
        .unwrap_or_default();
    p.line(&format!("{kw} {}({}){ret} {{", m.name.0.node, params.join(", ")));
    p.indent();
    match &m.body {
        MethodBody::Expr(expr) => print_expr_block_body(p, &expr.node),
        MethodBody::Stmts(stmts) => {
            for s in stmts {
                print_stmt(p, &s.node);
            }
        }
    }
    p.dedent();
    p.line("}");
}

fn print_expr_block_body(p: &mut Printer, expr: &Expr) {
    if let Expr::Block { lets, expr: inner } = expr {
        for lb in lets {
            p.line(&format!("let {} = {}", lb.node.name.0.node, fmt_expr(&lb.node.value.node)));
        }
        p.line(&fmt_expr(&inner.node));
    } else {
        p.line(&fmt_expr(expr));
    }
}

fn print_struct_decl(p: &mut Printer, s: &StructDecl) {
    p.line(&format!("struct {} {{", s.name.0.node));
    p.indent();
    for f in &s.fields {
        p.line(&fmt_field_decl(&f.node));
    }
    for m in &s.methods {
        if !s.fields.is_empty() { p.buf.push('\n'); }
        print_method_decl(p, &m.node);
    }
    p.dedent();
    p.line("}");
}

fn print_scheme_decl(p: &mut Printer, s: &SchemeDecl) {
    p.line(&format!("scheme {} {{", s.name.0.node));
    p.indent();
    let mut first = true;
    if let Some(params) = &s.params {
        first = false;
        print_params_block(p, &params.node);
    }
    if let Some(state) = &s.state {
        if !first { p.buf.push('\n'); }
        first = false;
        print_state_block(p, &state.node);
    }
    if let Some(on_split) = &s.on_split {
        if !first { p.buf.push('\n'); }
        first = false;
        p.line("on_split {");
        p.indent();
        for st in &on_split.node {
            print_stmt(p, &st.node);
        }
        p.dedent();
        p.line("}");
    }
    for m in &s.methods {
        if !first { p.buf.push('\n'); }
        first = false;
        print_method_decl(p, &m.node);
    }
    if let Some(shade) = &s.shade {
        if !first { p.buf.push('\n'); }
        p.line("shade {");
        p.indent();
        print_expr_block_body(p, &shade.node);
        p.dedent();
        p.line("}");
    }
    p.dedent();
    p.line("}");
}

fn fmt_lvalue(lv: &LValue) -> String {
    if lv.fields.is_empty() {
        lv.base.0.node.clone()
    } else {
        let mut s = lv.base.0.node.clone();
        for f in &lv.fields {
            s.push('.');
            s.push_str(&f.node);
        }
        s
    }
}

fn fmt_call_arg(a: &CallArg) -> String {
    match &a.name {
        Some(n) => format!("{} = {}", n.0.node, fmt_expr(&a.value.node)),
        None    => fmt_expr(&a.value.node),
    }
}

fn print_stmt(p: &mut Printer, stmt: &Stmt) {
    match stmt {
        Stmt::Let(lb) => {
            p.line(&format!("let {} = {}", lb.name.0.node, fmt_expr(&lb.value.node)));
        }
        Stmt::Assign { target, value } => {
            p.line(&format!("{} = {}", fmt_lvalue(&target.node), fmt_expr(&value.node)));
        }
        Stmt::Call { receiver, method, args } => {
            let arg_strs: Vec<String> = args.iter().map(|a| fmt_call_arg(&a.node)).collect();
            match receiver {
                Some(r) => p.line(&format!("{}.{}({})", fmt_lvalue(&r.node), method.0.node, arg_strs.join(", "))),
                None    => p.line(&format!("{}({})", method.0.node, arg_strs.join(", "))),
            }
        }
        Stmt::If { condition, then_stmts, else_stmts } => {
            p.line(&format!("if {} {{", fmt_expr(&condition.node)));
            p.indent();
            for s in then_stmts { print_stmt(p, &s.node); }
            p.dedent();
            if else_stmts.is_empty() {
                p.line("}");
            } else {
                p.line("} else {");
                p.indent();
                for s in else_stmts { print_stmt(p, &s.node); }
                p.dedent();
                p.line("}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Function
// ---------------------------------------------------------------------------

fn print_function_decl(p: &mut Printer, f: &FunctionDecl) {
    let params: Vec<String> = f.params.iter().map(|v| fmt_field_decl(&v.node)).collect();
    let ret = f.return_ty.as_ref()
        .map(|t| format!(" -> {}", fmt_type_expr(&t.node)))
        .unwrap_or_default();
    p.line(&format!("fn {}({}){ret} {{", f.name.0.node, params.join(", ")));
    p.indent();
    print_expr_block_body(p, &f.body.node);
    p.dedent();
    p.line("}");
}

// ---------------------------------------------------------------------------
// Pattern
// ---------------------------------------------------------------------------

fn print_pattern_decl(p: &mut Printer, pat: &PatternDecl) {
    p.line("pattern {");
    p.indent();

    p.line(&format!("root {}", pat.root.0.node));

    if let Some(w) = &pat.warp {
        p.line(&fmt_warp_call(&w.node));
    }

    if let Some(params) = &pat.params {
        p.buf.push('\n');
        print_params_block(p, &params.node);
    }

    for u in &pat.uses {
        p.buf.push('\n');
        let alias_part = if u.node.alias.0.node != u.node.scheme.0.node {
            format!(" as {}", u.node.alias.0.node)
        } else {
            String::new()
        };
        if u.node.param_overrides.is_empty() {
            p.line(&format!("use {}{}", u.node.scheme.0.node, alias_part));
        } else {
            p.line(&format!("use {}{} {{", u.node.scheme.0.node, alias_part));
            p.indent();
            for ov in &u.node.param_overrides {
                p.line(&format!("{} = {}", ov.node.var.0.node, fmt_expr(&ov.node.value.node)));
            }
            p.dedent();
            p.line("}");
        }
    }

    if !pat.state.node.vars.is_empty() || pat.uses.is_empty() {
        p.buf.push('\n');
        print_state_block(p, &pat.state.node);
    }

    p.buf.push('\n');
    match &pat.shade.node {
        ShadeSpec::LegacyColor(ce) => {
            p.line(&format!("color ({}, {}, {}, {})",
                fmt_expr(&ce.node.r.node), fmt_expr(&ce.node.g.node),
                fmt_expr(&ce.node.b.node), fmt_expr(&ce.node.a.node)));
        }
        ShadeSpec::Scheme(alias) => {
            p.line(&format!("shade {}", alias.0.node));
        }
        ShadeSpec::Expr(expr) => {
            p.line("shade {");
            p.indent();
            print_expr_block_body(p, &expr.node);
            p.dedent();
            p.line("}");
        }
    }

    for rule in &pat.rules {
        p.buf.push('\n');
        print_rule_decl(p, &rule.node);
    }

    p.dedent();
    p.line("}");
}

fn print_state_block(p: &mut Printer, s: &StateBlock) {
    p.line("state {");
    p.indent();
    for var in &s.vars {
        let mut line = var.node.name.0.node.clone();
        if let Some(ty) = &var.node.ty {
            line.push_str(": ");
            line.push_str(&fmt_type_expr(&ty.node));
        }
        if let Some(init) = &var.node.initial {
            line.push_str(" = ");
            line.push_str(&fmt_expr(&init.node));
        }
        p.line(&line);
    }
    p.dedent();
    p.line("}");
}

// ---------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------

fn print_rule_decl(p: &mut Printer, rule: &RuleDecl) {
    // Shorthand: if body is a single substitution with no wrapping braces needed.
    if let RuleBody::Substitute(ref sub) = rule.body.node {
        print_substitution_line(p, &format!("rule {} ", rule.tile.0.node), &sub.node);
    } else {
        p.line(&format!("rule {} {{", rule.tile.0.node));
        p.indent();
        print_rule_body(p, &rule.body.node);
        p.dedent();
        p.line("}");
    }
}

fn print_rule_body(p: &mut Printer, body: &RuleBody) {
    match body {
        RuleBody::If { condition, then_branch, else_branch } => {
            p.line(&format!("if {} {{", fmt_expr(&condition.node)));
            p.indent();
            print_rule_body(p, &then_branch.node);
            p.dedent();
            p.line("} else {");
            p.indent();
            print_rule_body(p, &else_branch.node);
            p.dedent();
            p.line("}");
        }
        RuleBody::Substitute(sub) => {
            print_substitution_line(p, "", &sub.node);
        }
    }
}

// Prints `<prefix>-> tile.partition { ... }`, using the shorthand single-line
// form if the substitution body is empty, otherwise a full block.
fn print_substitution_line(p: &mut Printer, prefix: &str, sub: &Substitution) {
    let arrow = format!("{}-> {}.{}", prefix, sub.tile.0.node, sub.partition.0.node);

    let body_empty = sub.stmts.is_empty()
        && sub.child_injections.is_empty()
        && sub.slot_orders.is_empty();

    if body_empty {
        p.line(&format!("{} {{}}", arrow));
        return;
    }

    p.line(&format!("{} {{", arrow));
    p.indent();

    for so in &sub.slot_orders {
        print_slot_order(p, &so.node);
    }
    for st in &sub.stmts {
        print_stmt(p, &st.node);
    }
    for ci in &sub.child_injections {
        print_child_injection(p, &ci.node);
    }

    p.dedent();
    p.line("}");
}

fn print_slot_order(p: &mut Printer, so: &SlotOrder) {
    let target = match &so.target {
        TileClassRef::All        => String::new(),
        TileClassRef::Tile(t)    => format!(" {}", t.0.node),
        TileClassRef::Class(t)   => format!(" {}.class", t.0.node),
    };
    p.line(&format!("slot_order{} = {}", target, fmt_expr(&so.value.node)));
}

fn fmt_child_ref(c: &ChildRef) -> String {
    match c {
        ChildRef::Name(n)  => n.0.node.clone(),
        ChildRef::Index(i) => i.to_string(),
    }
}

fn fmt_child_selector(sel: &ChildSelector) -> String {
    match sel {
        ChildSelector::All => "*".into(),
        ChildSelector::List(refs) => {
            refs.iter().map(|r| fmt_child_ref(&r.node)).collect::<Vec<_>>().join(", ")
        }
        ChildSelector::Except(refs) => {
            let inner = refs.iter().map(|r| fmt_child_ref(&r.node)).collect::<Vec<_>>().join(", ");
            format!("!{inner}")
        }
    }
}

fn print_child_injection(p: &mut Printer, ci: &ChildInjection) {
    let sel = fmt_child_selector(&ci.selector.node);

    let body_empty = ci.stmts.is_empty()
        && ci.alignment.is_none()
        && ci.tile_override.is_none()
        && ci.warp.is_none();
    if body_empty {
        p.line(&format!("child {} {{}}", sel));
        return;
    }

    p.line(&format!("child {} {{", sel));
    p.indent();
    if let Some(al) = &ci.alignment {
        p.line(&format!("alignment = {}", fmt_expr(&al.node)));
    }
    if let Some(to) = &ci.tile_override {
        p.line(&format!("tile = {}", fmt_expr(&to.node)));
    }
    if let Some(w) = &ci.warp {
        p.line(&fmt_warp_call(&w.node));
    }
    for st in &ci.stmts {
        print_stmt(p, &st.node);
    }
    p.dedent();
    p.line("}");
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

pub fn fmt_expr(expr: &Expr) -> String {
    match expr {
        Expr::Float(f)            => fmt_f64(*f),
        Expr::Bool(b)             => b.to_string(),
        Expr::None                => "none".into(),
        Expr::GroupElem { group, element } => format!("{}.{}", group.node, element.node),
        Expr::PermLiteral(idxs)   => {
            let inner: Vec<String> = idxs.iter().map(|i| i.node.to_string()).collect();
            format!("perm [{}]", inner.join(", "))
        }
        Expr::ListLiteral(elems)  => {
            let inner: Vec<String> = elems.iter().map(|e| fmt_expr(&e.node)).collect();
            format!("[{}]", inner.join(", "))
        }
        Expr::Index(x, i) => format!("{}[{}]", fmt_postfix_operand(x), fmt_expr(&i.node)),
        Expr::Len(x)         => format!("len({})",    fmt_expr(&x.node)),
        Expr::Concat(a, b)   => format!("concat({}, {})", fmt_expr(&a.node), fmt_expr(&b.node)),
        Expr::Append(x, e)   => format!("append({}, {})", fmt_expr(&x.node), fmt_expr(&e.node)),

        Expr::Vec2(x, y) => format!("vec2({}, {})", fmt_expr(&x.node), fmt_expr(&y.node)),
        Expr::Vec3(x, y, z) => format!("vec3({}, {}, {})", fmt_expr(&x.node), fmt_expr(&y.node), fmt_expr(&z.node)),
        Expr::Vec4(x, y, z, w) => format!("vec4({}, {}, {}, {})", fmt_expr(&x.node), fmt_expr(&y.node), fmt_expr(&z.node), fmt_expr(&w.node)),
        Expr::Rgb(r, g, b) => format!("rgb({}, {}, {})", fmt_expr(&r.node), fmt_expr(&g.node), fmt_expr(&b.node)),
        Expr::Rgba(args) => {
            let inner: Vec<String> = args.iter().map(|a| fmt_expr(&a.node)).collect();
            format!("rgba({})", inner.join(", "))
        }
        Expr::StructInit { ty, fields } => {
            if fields.is_empty() {
                format!("{} {{}}", ty.0.node)
            } else {
                let inner: Vec<String> = fields.iter()
                    .map(|f| format!("{} = {}", f.node.0.0.node, fmt_expr(&f.node.1.node)))
                    .collect();
                format!("{} {{ {} }}", ty.0.node, inner.join(", "))
            }
        }
        Expr::FieldAccess(base, field) => format!("{}.{}", fmt_postfix_operand(base), field.node),
        Expr::MethodCall { receiver, method, args } => {
            let arg_strs: Vec<String> = args.iter().map(|a| fmt_call_arg(&a.node)).collect();
            format!("{}.{}({})", fmt_postfix_operand(receiver), method.0.node, arg_strs.join(", "))
        }
        Expr::Block { lets, expr } => {
            let mut parts: Vec<String> = lets.iter()
                .map(|lb| format!("let {} = {};", lb.node.name.0.node, fmt_expr(&lb.node.value.node)))
                .collect();
            parts.push(fmt_expr(&expr.node));
            format!("{{ {} }}", parts.join(" "))
        }

        Expr::Var(v)              => v.0.node.clone(),
        Expr::PosX                => "pos.x".into(),
        Expr::PosY                => "pos.y".into(),
        Expr::Local               => "local".into(),
        Expr::Scale               => "scale".into(),
        Expr::Orientation         => "orientation".into(),
        Expr::Shear               => "shear".into(),
        Expr::Stretch             => "stretch".into(),
        Expr::Depth               => "depth".into(),
        Expr::Random              => "random".into(),
        Expr::ChildCanonicalOrientation => "child.canonical_orientation".into(),
        Expr::ChildIndex          => "child.index".into(),

        Expr::Neg(e)              => format!("-{}", fmt_unary_operand(e)),
        Expr::Not(e)              => format!("!{}", fmt_unary_operand(e)),

        Expr::Add(l, r)           => fmt_binop(l, "+",  r, 6),
        Expr::Sub(l, r)           => fmt_binop(l, "-",  r, 6),
        Expr::Mul(l, r)           => fmt_binop(l, "*",  r, 7),
        Expr::Div(l, r)           => fmt_binop(l, "/",  r, 7),
        Expr::Lt(l, r)            => fmt_binop(l, "<",  r, 5),
        Expr::Gt(l, r)            => fmt_binop(l, ">",  r, 5),
        Expr::Le(l, r)            => fmt_binop(l, "<=", r, 5),
        Expr::Ge(l, r)            => fmt_binop(l, ">=", r, 5),
        Expr::Eq(l, r)            => fmt_binop(l, "==", r, 4),
        Expr::Ne(l, r)            => fmt_binop(l, "!=", r, 4),
        Expr::And(l, r)           => fmt_binop(l, "&&", r, 3),
        Expr::Or(l, r)            => fmt_binop(l, "||", r, 2),
        Expr::NullCoalesce(l, r)  => fmt_binop(l, "?",  r, 1),

        Expr::Sin(e)     => format!("sin({})",     fmt_expr(&e.node)),
        Expr::Cos(e)     => format!("cos({})",     fmt_expr(&e.node)),
        Expr::Exp(e)     => format!("exp({})",     fmt_expr(&e.node)),
        Expr::Sqrt(e)    => format!("sqrt({})",    fmt_expr(&e.node)),
        Expr::Abs(e)     => format!("abs({})",     fmt_expr(&e.node)),
        Expr::Log(e)     => format!("log({})",     fmt_expr(&e.node)),
        Expr::Inverse(e) => format!("inverse({})", fmt_expr(&e.node)),

        Expr::Lerp(a, b, t) => format!("lerp({}, {}, {})",
            fmt_expr(&a.node), fmt_expr(&b.node), fmt_expr(&t.node)),
        Expr::Clamp(x, lo, hi) => format!("clamp({}, {}, {})",
            fmt_expr(&x.node), fmt_expr(&lo.node), fmt_expr(&hi.node)),
        Expr::Length(v) => format!("length({})", fmt_expr(&v.node)),
        Expr::Dot(a, b) => format!("dot({}, {})", fmt_expr(&a.node), fmt_expr(&b.node)),
        Expr::Min(a, b) => format!("min({}, {})", fmt_expr(&a.node), fmt_expr(&b.node)),
        Expr::Max(a, b) => format!("max({}, {})", fmt_expr(&a.node), fmt_expr(&b.node)),
        Expr::Smoothstep(e0, e1, x) => format!("smoothstep({}, {}, {})",
            fmt_expr(&e0.node), fmt_expr(&e1.node), fmt_expr(&x.node)),
        Expr::Compose(a, b) => format!("compose({}, {})",
            fmt_expr(&a.node), fmt_expr(&b.node)),

        Expr::If { condition, then_expr, else_expr } => format!(
            "if {} {{ {} }} else {{ {} }}",
            fmt_expr(&condition.node),
            fmt_expr_block_inline(&then_expr.node),
            fmt_expr_block_inline(&else_expr.node),
        ),

        Expr::Call { func, args } => {
            let arg_strs: Vec<String> = args.iter().map(|a| fmt_call_arg(&a.node)).collect();
            format!("{}({})", func.0.node, arg_strs.join(", "))
        }
    }
}

fn fmt_expr_block_inline(expr: &Expr) -> String {
    if let Expr::Block { lets, expr: inner } = expr {
        let mut parts: Vec<String> = lets.iter()
            .map(|lb| format!("let {} = {};", lb.node.name.0.node, fmt_expr(&lb.node.value.node)))
            .collect();
        parts.push(fmt_expr(&inner.node));
        parts.join(" ")
    } else {
        fmt_expr(expr)
    }
}

/// Precedence of an expression node (matches parse_expr precedence levels).
fn precedence(expr: &Expr) -> u8 {
    match expr {
        Expr::NullCoalesce(..) => 1,
        Expr::Or(..)           => 2,
        Expr::And(..)          => 3,
        Expr::Eq(..) | Expr::Ne(..)                        => 4,
        Expr::Lt(..) | Expr::Gt(..) | Expr::Le(..) | Expr::Ge(..) => 5,
        Expr::Add(..) | Expr::Sub(..)                      => 6,
        Expr::Mul(..) | Expr::Div(..)                      => 7,
        Expr::Neg(..) | Expr::Not(..)                      => 8,
        _                                                   => 9,
    }
}

fn fmt_binop(lhs: &Spanned<Expr>, op: &str, rhs: &Spanned<Expr>, op_prec: u8) -> String {
    let l = if precedence(&lhs.node) < op_prec {
        format!("({})", fmt_expr(&lhs.node))
    } else {
        fmt_expr(&lhs.node)
    };
    // Right-hand side uses strict less-than so that equal-precedence chains
    // like `a - b - c` print as `a - b - c` (left-assoc), not `a - (b - c)`.
    let r = if precedence(&rhs.node) < op_prec {
        format!("({})", fmt_expr(&rhs.node))
    } else {
        fmt_expr(&rhs.node)
    };
    format!("{l} {op} {r}")
}

fn fmt_unary_operand(e: &Spanned<Expr>) -> String {
    if precedence(&e.node) < 8 {
        format!("({})", fmt_expr(&e.node))
    } else {
        fmt_expr(&e.node)
    }
}

/// Operand of a postfix `[i]` accessor — parenthesize anything that isn't a
/// primary expression so `(a + b)[0]` doesn't reprint as `a + b[0]`.
fn fmt_postfix_operand(e: &Spanned<Expr>) -> String {
    if precedence(&e.node) < 9 {
        format!("({})", fmt_expr(&e.node))
    } else {
        fmt_expr(&e.node)
    }
}

/// Print a float without unnecessary trailing zeros, but always with a decimal
/// point so it round-trips as a float (not an integer).
fn fmt_f64(f: f64) -> String {
    if f == f.floor() && f.abs() < 1e15 {
        format!("{:.1}", f)
    } else {
        // Use enough precision to round-trip exactly.
        format!("{}", f)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    /// Parse src, print it, parse again — the two ASTs should print identically.
    fn round_trip(src: &str) -> String {
        let (file, errors) = parse(src);
        assert!(errors.is_empty(), "parse errors: {errors:?}");
        let printed = print_file(&file);
        let (file2, errors2) = parse(&printed);
        assert!(errors2.is_empty(), "re-parse errors: {errors2:?}");
        let printed2 = print_file(&file2);
        assert_eq!(printed, printed2, "print not stable after two round-trips");
        printed
    }

    #[test]
    fn tile_round_trip() {
        round_trip("tile quad { sides 4 canonical (0, 0) (1, 0) (1, 1) (0, 1) symmetry d4 }");
    }

    #[test]
    fn partition_round_trip() {
        round_trip(r#"partition quad.split {
    edge m_top = (0.5, 0)
    interior center = (0.5, 0.5)
    cut m_top -- center
    child 0 = top_left
}"#);
    }

    #[test]
    fn function_round_trip() {
        round_trip("fn blend(val, target, factor) { lerp(val, target, factor) }");
    }

    #[test]
    fn pattern_round_trip() {
        round_trip(r#"pattern {
    root quad

    state {
        r = 0.0
        blend = 1.0
        target_r
    }

    color (r ? 0.0, r ? 0.0, r ? 0.0, 1.0)

    rule quad -> quad.split {
        blend = blend * 0.5
        child top_left {
            target_r = 1.0
        }
    }
}"#);
    }

    #[test]
    fn expr_precedence_round_trip() {
        // These should not gain extra parens on a second print.
        round_trip("fn f(a, b, c) { a + b * c }");
        round_trip("fn f(a, b, c) { (a + b) * c }");
        round_trip("fn f(a, b, c) { a ? b ? c }");
    }

    #[test]
    fn list_round_trip() {
        round_trip("fn f(x) { [1, 2, 3] }");
        round_trip("fn f(x) { x[0] }");
        round_trip("fn f(x, y) { concat(x, y) }");
        round_trip("fn f(x, e) { append(x, e) }");
        round_trip("fn f(x) { len(x) }");
        round_trip("fn f(x) { concat([1.0, 2.0], [3.0]) }");
    }

    #[test]
    fn if_else_rule_round_trip() {
        round_trip(r#"pattern {
    root quad

    state {
        d = 0.0
    }

    color (d, d, d, 1.0)

    rule quad {
        if depth < 3.0 {
            -> quad.split {
                d = depth
            }
        } else {
            -> quad.split {
                d = 1.0
            }
        }
    }
}"#);
    }

    #[test]
    fn slot_order_round_trip() {
        round_trip(r#"pattern {
    root quad

    state {
        p = d4.identity
    }

    color (0.0, 0.0, 0.0, 1.0)

    rule quad -> quad.split {
        slot_order quad.class = p
        p = compose(p, child.canonical_orientation)
    }
}"#);
    }
}
