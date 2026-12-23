//! Compact flat-slot IR and compiler pass (`NormalizedFile` → `CompiledProgram`).
//!
//! Flattens all scalar, vector, color, struct, and scheme state into a dense
//! `Vec<SlotVal>` frame, interns all uniforms (explicit `params` + inferred
//! read-only v1 `state`), inlines user `fn`s and struct/scheme methods,
//! pre-matches child-subset selectors, and pre-computes alignment transforms.

use std::collections::{HashMap, HashSet};
use crate::ast::*;
use crate::normalizer::{geom, NormalizedFile, ParamStage, Type};

pub type SlotId = usize;
pub type UniformId = usize;
pub type TileId = u16;
pub type PartitionId = u16;

/// Compact runtime value stored in flat stack/uniform slots.
#[derive(Clone, Debug, PartialEq)]
pub enum SlotVal {
    None,
    Float(f64),
    Bool(bool),
    Vec2([f64; 2]),
    Vec3([f64; 3]),
    Vec4([f64; 4]),
    Color([f64; 4]),
    Perm { len: u8, elems: [u8; 16] },
    /// Interned group element name (index into `CompiledProgram::group_elem_names`).
    GroupElem(u16),
    /// Legacy dynamic list fallback (heap-allocated only when v1 lists are used).
    List(Vec<SlotVal>),
}

impl SlotVal {
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            SlotVal::Float(f) => Some(f),
            SlotVal::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            SlotVal::Bool(b) => Some(b),
            SlotVal::Float(f) => Some(f != 0.0),
            _ => None,
        }
    }

    /// Number of `f32` lanes needed to pack this value into a GPU buffer.
    pub fn gpu_lanes(ty: &Type) -> Option<usize> {
        match ty {
            Type::Float | Type::Bool => Some(1),
            Type::Vec2 => Some(2),
            Type::Vec3 => Some(3),
            Type::Vec4 | Type::Color => Some(4),
            _ => None,
        }
    }
}

/// Metadata + default value for one pattern/scheme uniform.
#[derive(Clone, Debug)]
pub struct CompiledUniform {
    pub id: UniformId,
    pub name: String,
    pub ty: Type,
    pub range: Option<(f64, f64)>,
    pub stage: ParamStage,
    pub inferred_from_state: bool,
    pub default: SlotVal,
}

/// One flattened per-tile state slot.
#[derive(Clone, Debug)]
pub struct CompiledSlot {
    pub id: SlotId,
    pub path: String,
    pub ty: Type,
    pub initial: SlotVal,
}

#[derive(Clone, Debug)]
pub enum IrExpr {
    Const(SlotVal),
    Slot(SlotId),
    Uniform(UniformId),
    /// Block-local `let` variable (indexed into VM local stack).
    LocalVar(usize),
    /// Built-in geometric reads.
    PosX,
    PosY,
    LocalUv,
    Scale,
    Orientation,
    Shear,
    Stretch,
    Depth,
    Random,
    ChildIndex,
    ChildOrientation,

    // Constructors
    Vec2(Box<IrExpr>, Box<IrExpr>),
    Vec3(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Vec4(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Rgb(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Rgba2(Box<IrExpr>, Box<IrExpr>),
    Rgba4(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),

    /// Component index `0..=3` on `Vec2`/`Vec3`/`Vec4`/`Color`.
    Swizzle(Box<IrExpr>, u8),

    // Unary / binary / ternary ops
    Neg(Box<IrExpr>),
    Not(Box<IrExpr>),
    Add(Box<IrExpr>, Box<IrExpr>),
    Sub(Box<IrExpr>, Box<IrExpr>),
    Mul(Box<IrExpr>, Box<IrExpr>),
    Div(Box<IrExpr>, Box<IrExpr>),
    Lt(Box<IrExpr>, Box<IrExpr>),
    Gt(Box<IrExpr>, Box<IrExpr>),
    Le(Box<IrExpr>, Box<IrExpr>),
    Ge(Box<IrExpr>, Box<IrExpr>),
    Eq(Box<IrExpr>, Box<IrExpr>),
    Ne(Box<IrExpr>, Box<IrExpr>),
    And(Box<IrExpr>, Box<IrExpr>),
    Or(Box<IrExpr>, Box<IrExpr>),
    NullCoalesce(Box<IrExpr>, Box<IrExpr>),

    Sin(Box<IrExpr>),
    Cos(Box<IrExpr>),
    Exp(Box<IrExpr>),
    Sqrt(Box<IrExpr>),
    Abs(Box<IrExpr>),
    Log(Box<IrExpr>),
    Length(Box<IrExpr>),
    Dot(Box<IrExpr>, Box<IrExpr>),
    Min(Box<IrExpr>, Box<IrExpr>),
    Max(Box<IrExpr>, Box<IrExpr>),
    Lerp(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Clamp(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Smoothstep(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),

    If {
        cond: Box<IrExpr>,
        then_e: Box<IrExpr>,
        else_e: Box<IrExpr>,
    },
    /// Sequential `let` bindings followed by a result expression.
    Block {
        lets: Vec<(usize, IrExpr)>,
        expr: Box<IrExpr>,
    },

    // Group / perm / legacy list ops
    Compose(Box<IrExpr>, Box<IrExpr>),
    Inverse(Box<IrExpr>),
    ListLit(Vec<IrExpr>),
    ListIndex(Box<IrExpr>, Box<IrExpr>),
    ListLen(Box<IrExpr>),
    ListConcat(Box<IrExpr>, Box<IrExpr>),
    ListAppend(Box<IrExpr>, Box<IrExpr>),
}

#[derive(Clone, Debug)]
pub enum IrStmt {
    Let { local: usize, value: IrExpr },
    AssignSlot { slot: SlotId, value: IrExpr },
    AssignComponent { slot: SlotId, comp: u8, value: IrExpr },
    If { cond: IrExpr, then_s: Vec<IrStmt>, else_s: Vec<IrStmt> },
}

#[derive(Clone, Debug)]
pub enum IrRuleBody {
    If {
        cond: IrExpr,
        then_b: Box<IrRuleBody>,
        else_b: Box<IrRuleBody>,
    },
    Substitute(IrSub),
}

#[derive(Clone, Debug)]
pub enum IrSlotOrderTarget {
    All,
    Tile(TileId),
    /// All `TileId`s belonging to the targeted affine equivalence class.
    Class(Vec<TileId>),
}

#[derive(Clone, Debug)]
pub struct IrSlotOrder {
    pub target: IrSlotOrderTarget,
    pub value: IrExpr,
}

#[derive(Clone, Debug)]
pub struct IrSub {
    pub partition_id: PartitionId,
    /// `on_split` hooks + tile-level statements, already lowered & inlined.
    pub tile_stmts: Vec<IrStmt>,
    /// Pre-matched per-child statements & optional alignment (indexed by canonical child index).
    pub child_actions: Vec<IrChildActions>,
    pub slot_orders: Vec<IrSlotOrder>,
}

#[derive(Clone, Debug)]
pub struct IrWarpCall {
    pub kind: String,
    pub args: Vec<(Option<String>, IrExpr)>,
}

#[derive(Clone, Debug, Default)]
pub struct IrChildActions {
    pub stmts: Vec<IrStmt>,
    pub alignment: Option<IrExpr>,
    pub warp: Option<IrWarpCall>,
}

#[derive(Clone, Debug)]
pub struct CompiledChild {
    pub tile_id: TileId,
    pub polygon: Vec<[f64; 2]>,
    pub similarity_transform: [f64; 6],
    pub curve_warp: Option<crate::warp::WarpChain>,
    pub index: u32,
    pub name: Option<String>,
    pub is_peel: bool,
}

#[derive(Clone, Debug)]
pub struct CompiledPartition {
    pub name: String,
    pub children: Vec<CompiledChild>,
    pub peel_shifts: Vec<[f64; 2]>,
}

#[derive(Clone, Debug)]
pub struct CompiledTile {
    pub id: TileId,
    pub name: String,
    pub canonical: Vec<[f64; 2]>,
    pub canonical_centroid: [f64; 2],
    /// Conservative radius from centroid to farthest canonical vertex.
    pub canonical_radius: f64,
    /// Minimum thickness (width across edge normals) of the canonical polygon.
    pub canonical_min_width: f64,
    /// Area of the canonical polygon.
    pub canonical_area: f64,
    /// Ear-clipped triangulation of `canonical` for GPU instanced rendering.
    pub tri_vertices: Vec<[f32; 2]>,
    /// Adjacent polygon boundary vertices (oriented CCW) for seam-free sub-pixel dilation.
    pub tri_prev_vertices: Vec<[f32; 2]>,
    pub tri_next_vertices: Vec<[f32; 2]>,
    pub tri_indices: Vec<u32>,
    /// Pre-computed alignment affine matrices, indexed by interned `group_elem_id`.
    pub alignment_matrices: Vec<Option<[f64; 6]>>,
    /// Pre-computed group element permutations, indexed by interned `group_elem_id`.
    pub group_perms: Vec<Option<Vec<u8>>>,
    /// Optional curved boundary edges declared on this tile (`edge i arc/bezier`).
    pub edge_curves: Vec<crate::warp::CurveEdge>,
    /// Optional exact circular tile boundary `(center, radius)` from `circle ...`.
    pub circle: Option<([f64; 2], f64)>,
    /// Optional boundary-conforming warp derived from `edge_curves`.
    pub curve_warp: Option<crate::warp::WarpChain>,
    /// Optional intrinsic `warp <kind>(...)` declared on this tile.
    pub warp: Option<IrWarpCall>,
    /// Peel shift vectors `[dx, dy]` reachable from this tile's rule partitions
    /// (keeps infinite-space spirals/bipolar peels unculled when zooming into the limit point).
    pub peel_shifts: Vec<[f64; 2]>,
    /// Rule for this tile, if any.
    pub rule: Option<IrRuleBody>,
}

/// How the pattern's leaf shade expression is represented in IR.
#[derive(Clone, Debug)]
pub enum IrShade {
    LegacyRgba([IrExpr; 4]),
    ColorExpr(IrExpr),
}

// ── Compiler state ────────────────────────────────────────────────────────────

pub(crate) struct Compiler<'a> {
    nf: &'a NormalizedFile,
    structs: HashMap<String, &'a StructDecl>,
    schemes: HashMap<String, &'a SchemeDecl>,
    functions: HashMap<String, &'a FunctionDecl>,

    pub tile_ids: HashMap<String, TileId>,
    pub part_ids: HashMap<(String, String), PartitionId>,

    pub slots: Vec<CompiledSlot>,
    pub slot_by_path: HashMap<String, SlotId>,

    pub uniforms: Vec<CompiledUniform>,
    pub uniform_by_path: HashMap<String, UniformId>,

    /// Maps a struct/scheme variable prefix (e.g. `"pal"` or `"pal.spiral"`) to
    /// its struct/scheme type name so method calls and field accesses flatten cleanly.
    pub compound_types: HashMap<String, CompoundKind>,

    /// Interned group element names (e.g. `"identity"`, `"r90"`, `"r180"`).
    pub group_elem_names: Vec<String>,
    pub group_elem_ids: HashMap<String, u16>,

    /// Counter for allocating `LocalVar(usize)` indices across expressions/statements.
    pub next_local: usize,

    /// Track whether any rule/shade reads expensive geometric inputs.
    pub needs_pos: bool,
    pub needs_geom_decomp: bool,
    pub needs_random: bool,
}

#[derive(Clone, Debug)]
pub(crate) enum CompoundKind {
    Struct(String),
    Scheme(String),
}

/// Active local-variable / parameter bindings while lowering an expression or
/// inlined method body.
#[derive(Clone, Default)]
struct LowerEnv {
    /// Variable name → lowered IR (for inlined params & `let` locals).
    locals: HashMap<String, IrExpr>,
    /// When lowering inside a struct/scheme method, `self_prefix` is e.g. `"pal"` or `"pal.spiral"`.
    self_prefix: Option<String>,
    /// When lowering inside a struct/scheme method, tracks its type.
    self_kind: Option<CompoundKind>,
}

impl<'a> Compiler<'a> {
    pub fn new(nf: &'a NormalizedFile) -> Self {
        let mut structs = HashMap::new();
        let mut schemes = HashMap::new();
        let mut functions = HashMap::new();
        for item in &nf.file.items {
            match &item.node {
                Item::Struct(s) => { structs.insert(s.name.0.node.clone(), s); }
                Item::Scheme(s) => { schemes.insert(s.name.0.node.clone(), s); }
                Item::Function(f) => { functions.insert(f.name.0.node.clone(), f); }
                _ => {}
            }
        }
        Self {
            nf,
            structs,
            schemes,
            functions,
            tile_ids: HashMap::new(),
            part_ids: HashMap::new(),
            slots: Vec::new(),
            slot_by_path: HashMap::new(),
            uniforms: Vec::new(),
            uniform_by_path: HashMap::new(),
            compound_types: HashMap::new(),
            group_elem_names: Vec::new(),
            group_elem_ids: HashMap::new(),
            next_local: 0,
            needs_pos: false,
            needs_geom_decomp: false,
            needs_random: false,
        }
    }

    pub fn intern_group_elem(&mut self, name: &str) -> u16 {
        if let Some(&id) = self.group_elem_ids.get(name) {
            return id;
        }
        let id = self.group_elem_names.len() as u16;
        self.group_elem_names.push(name.to_string());
        self.group_elem_ids.insert(name.to_string(), id);
        id
    }

    fn alloc_local(&mut self) -> usize {
        let id = self.next_local;
        self.next_local += 1;
        id
    }

    fn alloc_slot(&mut self, path: String, ty: Type, initial: SlotVal) -> SlotId {
        if let Some(&id) = self.slot_by_path.get(&path) {
            return id;
        }
        let id = self.slots.len();
        self.slots.push(CompiledSlot { id, path: path.clone(), ty, initial });
        self.slot_by_path.insert(path, id);
        id
    }

    fn alloc_uniform(
        &mut self,
        name: String,
        ty: Type,
        range: Option<(f64, f64)>,
        stage: ParamStage,
        inferred_from_state: bool,
        default: SlotVal,
    ) -> UniformId {
        if let Some(&id) = self.uniform_by_path.get(&name) {
            return id;
        }
        let id = self.uniforms.len();
        self.uniforms.push(CompiledUniform {
            id,
            name: name.clone(),
            ty,
            range,
            stage,
            inferred_from_state,
            default,
        });
        self.uniform_by_path.insert(name, id);
        id
    }

    /// Flatten a struct instance at `prefix` into leaf scalar/vector slots.
    fn flatten_struct_slots(
        &mut self,
        prefix: &str,
        sname: &str,
        init_override: Option<&Expr>,
    ) {
        self.compound_types.insert(prefix.to_string(), CompoundKind::Struct(sname.to_string()));
        let Some(&sdecl) = self.structs.get(sname) else { return };
        let override_map: HashMap<&str, &Expr> = match init_override {
            Some(Expr::StructInit { fields, .. }) => {
                fields.iter().map(|f| (f.node.0.0.node.as_str(), &f.node.1.node)).collect()
            }
            _ => HashMap::new(),
        };

        for f in &sdecl.fields {
            let fname = &f.node.name.0.node;
            let fpath = format!("{prefix}.{fname}");
            let expr_opt = override_map.get(fname.as_str()).copied()
                .or_else(|| f.node.default.as_ref().map(|d| &d.node));

            if let Some(te) = &f.node.ty {
                if let TypeExprKind::Named(sub_struct) = &te.node.kind {
                    self.flatten_struct_slots(&fpath, sub_struct, expr_opt);
                    continue;
                }
            }
            let init_val = expr_opt
                .map(|e| self.eval_const_expr(e))
                .unwrap_or(SlotVal::None);
            let ty = infer_slot_type(f.node.ty.as_ref().map(|t| &t.node), &init_val);
            self.alloc_slot(fpath, ty, init_val);
        }
    }

    /// Populate uniforms and flattened state slots for a `PatternDecl`.
    pub fn setup_pattern_layout(&mut self, pat: &'a PatternDecl) {
        let iface = self.nf.pattern_interface.as_ref();
        let param_stage = |name: &str| -> ParamStage {
            iface
                .and_then(|i| i.params.iter().find(|p| p.name == name))
                .map(|p| p.stage)
                .unwrap_or(ParamStage::AttributeOnly)
        };
        let is_inferred_uniform = |name: &str| -> bool {
            iface
                .and_then(|i| i.params.iter().find(|p| p.name == name))
                .map(|p| p.inferred_from_state)
                .unwrap_or(false)
        };

        // 1. Pattern-level explicit `params`.
        if let Some(pb) = &pat.params {
            for pm in &pb.node.params {
                let name = pm.node.name.0.node.clone();
                let default = pm.node.default.as_ref()
                    .map(|d| self.eval_const_expr(&d.node))
                    .unwrap_or(SlotVal::None);
                let (ty, range) = type_and_range(pm.node.ty.as_ref().map(|t| &t.node), &default);
                let stage = param_stage(&name);
                self.alloc_uniform(name, ty, range, stage, false, default);
            }
        }

        // 2. `use Scheme as alias { overrides }`
        for u in &pat.uses {
            let sname = u.node.scheme.0.node.clone();
            let alias = u.node.alias.0.node.clone();
            self.compound_types.insert(alias.clone(), CompoundKind::Scheme(sname.clone()));
            let Some(&sdecl) = self.schemes.get(&sname) else { continue };

            let overrides: HashMap<&str, &Expr> = u.node.param_overrides.iter()
                .map(|ov| (ov.node.var.0.node.as_str(), &ov.node.value.node))
                .collect();

            if let Some(pb) = &sdecl.params {
                for pm in &pb.node.params {
                    let pname = &pm.node.name.0.node;
                    let qname = format!("{alias}.{pname}");
                    let val_expr = overrides.get(pname.as_str()).copied()
                        .or_else(|| pm.node.default.as_ref().map(|d| &d.node));
                    let default = val_expr
                        .map(|e| self.eval_const_expr(e))
                        .unwrap_or(SlotVal::None);
                    let (ty, range) = type_and_range(pm.node.ty.as_ref().map(|t| &t.node), &default);
                    let stage = param_stage(&qname);
                    self.alloc_uniform(qname, ty, range, stage, false, default);
                }
            }

            if let Some(sb) = &sdecl.state {
                for sv in &sb.node.vars {
                    let vname = &sv.node.name.0.node;
                    let qpath = format!("{alias}.{vname}");
                    if let Some(te) = &sv.node.ty {
                        if let TypeExprKind::Named(sub_struct) = &te.node.kind {
                            self.flatten_struct_slots(
                                &qpath,
                                sub_struct,
                                sv.node.initial.as_ref().map(|i| &i.node),
                            );
                            continue;
                        }
                    }
                    let init_val = sv.node.initial.as_ref()
                        .map(|i| self.eval_const_expr_in_prefix(&i.node, Some(&alias)))
                        .unwrap_or(SlotVal::None);
                    let ty = infer_slot_type(sv.node.ty.as_ref().map(|t| &t.node), &init_val);
                    self.alloc_slot(qpath, ty, init_val);
                }
            }
        }

        // 3. Pattern-level `state` (promote unmutated read-only v1 vars to Uniforms!).
        for sv in &pat.state.node.vars {
            let name = sv.node.name.0.node.clone();
            if let Some(te) = &sv.node.ty {
                if let TypeExprKind::Named(sub_struct) = &te.node.kind {
                    self.flatten_struct_slots(
                        &name,
                        sub_struct,
                        sv.node.initial.as_ref().map(|i| &i.node),
                    );
                    continue;
                }
            }
            let init_val = sv.node.initial.as_ref()
                .map(|i| self.eval_const_expr(&i.node))
                .unwrap_or(SlotVal::None);
            let ty = infer_slot_type(sv.node.ty.as_ref().map(|t| &t.node), &init_val);

            if is_inferred_uniform(&name) {
                let stage = param_stage(&name);
                let (_, range) = type_and_range(sv.node.ty.as_ref().map(|t| &t.node), &init_val);
                self.alloc_uniform(name, ty, range, stage, true, init_val);
            } else {
                self.alloc_slot(name, ty, init_val);
            }
        }
    }

    /// Evaluate a constant initializer expression during compilation.
    fn eval_const_expr(&mut self, expr: &Expr) -> SlotVal {
        self.eval_const_expr_in_prefix(expr, None)
    }

    fn eval_const_expr_in_prefix(&mut self, expr: &Expr, prefix: Option<&str>) -> SlotVal {
        let mut env = LowerEnv::default();
        if let Some(p) = prefix {
            env.self_prefix = Some(p.to_string());
        }
        let ir = self.lower_expr(expr, &env);
        let uniforms: Vec<SlotVal> = self.uniforms.iter().map(|u| u.default.clone()).collect();
        let slots: Vec<SlotVal> = self.slots.iter().map(|s| s.initial.clone()).collect();
        super::vm::eval_ir_const(&ir, &slots, &uniforms)
    }

    /// Lower a `RuleBody` into `IrRuleBody`.
    pub fn lower_rule_body(&mut self, body: &RuleBody, pat: &PatternDecl) -> IrRuleBody {
        let env = LowerEnv::default();
        match body {
            RuleBody::If { condition, then_branch, else_branch } => IrRuleBody::If {
                cond: self.lower_expr(&condition.node, &env),
                then_b: Box::new(self.lower_rule_body(&then_branch.node, pat)),
                else_b: Box::new(self.lower_rule_body(&else_branch.node, pat)),
            },
            RuleBody::Substitute(sub) => {
                IrRuleBody::Substitute(self.lower_substitution(&sub.node, pat))
            }
        }
    }

    fn lower_substitution(&mut self, sub: &Substitution, pat: &PatternDecl) -> IrSub {
        let key = (sub.tile.0.node.clone(), sub.partition.0.node.clone());
        let partition_id = self.part_ids.get(&key).copied().unwrap_or(0);
        let child_count = self.nf.partitions.get(&key).map(|p| p.children.len()).unwrap_or(0);

        let mut tile_stmts = Vec::new();
        // 1. Inline scheme `on_split` hooks in `use` declaration order.
        for u in &pat.uses {
            let alias = &u.node.alias.0.node;
            let sname = &u.node.scheme.0.node;
            if let Some(&sdecl) = self.schemes.get(sname) {
                if let Some(on_split) = &sdecl.on_split {
                    let env = LowerEnv {
                        locals: HashMap::new(),
                        self_prefix: Some(alias.clone()),
                        self_kind: Some(CompoundKind::Scheme(sname.clone())),
                    };
                    self.lower_stmts(&on_split.node, &env, &mut tile_stmts);
                }
            }
        }

        // 2. Tile-level statements.
        let base_env = LowerEnv::default();
        self.lower_stmts(&sub.stmts, &base_env, &mut tile_stmts);

        // 3. Pre-match child-subset blocks against each canonical child index!
        let mut child_actions = vec![IrChildActions::default(); child_count];
        if let Some(part) = self.nf.partitions.get(&key) {
            for (cidx, child_info) in part.children.iter().enumerate() {
                for inj in &sub.child_injections {
                    if !crate::normalizer::typecheck::child_matches_selector(
                        child_info,
                        &inj.node.selector.node,
                    ) {
                        continue;
                    }
                    self.lower_stmts(&inj.node.stmts, &base_env, &mut child_actions[cidx].stmts);
                    if let Some(al) = &inj.node.alignment {
                        child_actions[cidx].alignment = Some(self.lower_expr(&al.node, &base_env));
                    }
                    if let Some(w) = &inj.node.warp {
                        child_actions[cidx].warp = Some(self.lower_warp_call(&w.node));
                    }
                }
            }
        }

        let slot_orders = sub.slot_orders.iter()
            .map(|so| {
                let target = match &so.node.target {
                    TileClassRef::All => IrSlotOrderTarget::All,
                    TileClassRef::Tile(tref) => {
                        let tid = self.tile_ids.get(&tref.0.node).copied().unwrap_or(u16::MAX);
                        IrSlotOrderTarget::Tile(tid)
                    }
                    TileClassRef::Class(cref) => {
                        let members = self.affine_class_members(&cref.0.node);
                        IrSlotOrderTarget::Class(members)
                    }
                };
                IrSlotOrder {
                    target,
                    value: self.lower_expr(&so.node.value.node, &base_env),
                }
            })
            .collect();

        IrSub { partition_id, tile_stmts, child_actions, slot_orders }
    }

    pub(crate) fn lower_warp_call(&mut self, w: &WarpCall) -> IrWarpCall {
        let base_env = LowerEnv::default();
        let args = w
            .args
            .iter()
            .map(|a| {
                let name = a.node.name.as_ref().map(|n| n.0.node.clone());
                let val = self.lower_expr(&a.node.value.node, &base_env);
                (name, val)
            })
            .collect();
        IrWarpCall { kind: w.kind.node.clone(), args }
    }

    fn affine_class_members(&self, class_tile_name: &str) -> Vec<TileId> {
        let Some(ref_nt) = self.nf.tiles.get(class_tile_name) else {
            return Vec::new();
        };
        let ref_sides = self.tile_vertex_count(class_tile_name);
        let mut out = Vec::new();
        for (name, &tid) in &self.tile_ids {
            if name == class_tile_name {
                out.push(tid);
                continue;
            }
            if self.tile_vertex_count(name) != ref_sides {
                continue;
            }
            if let Some(nt) = self.nf.tiles.get(name) {
                if nt.invariants.len() == ref_nt.invariants.len()
                    && nt.invariants.iter().zip(&ref_nt.invariants).all(|(a, b)| (a - b).abs() < 1e-5)
                {
                    out.push(tid);
                }
            }
        }
        out.sort_unstable();
        out
    }

    fn tile_vertex_count(&self, tile_name: &str) -> usize {
        for item in &self.nf.file.items {
            if let Item::Tile(t) = &item.node {
                if t.name.0.node == tile_name {
                    return t.canonical.len();
                }
            }
        }
        0
    }

    pub fn lower_shade(&mut self, pat: &PatternDecl) -> IrShade {
        let base_env = LowerEnv::default();
        match &pat.shade.node {
            ShadeSpec::LegacyColor(ce) => IrShade::LegacyRgba([
                self.lower_expr(&ce.node.r.node, &base_env),
                self.lower_expr(&ce.node.g.node, &base_env),
                self.lower_expr(&ce.node.b.node, &base_env),
                self.lower_expr(&ce.node.a.node, &base_env),
            ]),
            ShadeSpec::Scheme(alias) => {
                let aname = &alias.0.node;
                if let Some(CompoundKind::Scheme(sname)) = self.compound_types.get(aname).cloned() {
                    if let Some(&sdecl) = self.schemes.get(&sname) {
                        if let Some(se) = &sdecl.shade {
                            let senv = LowerEnv {
                                locals: HashMap::new(),
                                self_prefix: Some(aname.clone()),
                                self_kind: Some(CompoundKind::Scheme(sname)),
                            };
                            return IrShade::ColorExpr(self.lower_expr(&se.node, &senv));
                        }
                    }
                }
                IrShade::ColorExpr(IrExpr::Const(SlotVal::Color([1.0, 0.0, 1.0, 1.0])))
            }
            ShadeSpec::Expr(e) => IrShade::ColorExpr(self.lower_expr(&e.node, &base_env)),
        }
    }

    fn lower_stmts(&mut self, stmts: &[Spanned<Stmt>], env: &LowerEnv, out: &mut Vec<IrStmt>) {
        let mut cur_env = env.clone();
        for st in stmts {
            match &st.node {
                Stmt::Let(lb) => {
                    let val = self.lower_expr(&lb.value.node, &cur_env);
                    let lid = self.alloc_local();
                    out.push(IrStmt::Let { local: lid, value: val });
                    cur_env.locals.insert(lb.name.0.node.clone(), IrExpr::LocalVar(lid));
                }
                Stmt::Assign { target, value } => {
                    let val_ir = self.lower_expr(&value.node, &cur_env);
                    let full_path = self.qualify_lvalue(&target.node, &cur_env);

                    // Check if assigning a vector component like `v.x = ...`.
                    if !self.slot_by_path.contains_key(&full_path) {
                        if let Some((parent, comp)) = split_vector_comp(&full_path) {
                            if let Some(&slot) = self.slot_by_path.get(parent) {
                                out.push(IrStmt::AssignComponent { slot, comp, value: val_ir });
                                continue;
                            }
                        }
                    }

                    // Support undeclared bare variables (e.g. `deferred_in` in v1 gold_spiral.frac)
                    // by allocating a dynamic slot on demand!
                    let slot = if let Some(&id) = self.slot_by_path.get(&full_path) {
                        id
                    } else {
                        self.alloc_slot(full_path, Type::Float, SlotVal::None)
                    };
                    out.push(IrStmt::AssignSlot { slot, value: val_ir });
                }
                Stmt::Call { receiver, method, args } => {
                    let (target_prefix, target_kind) = match receiver {
                        None => (cur_env.self_prefix.clone(), cur_env.self_kind.clone()),
                        Some(lv) => {
                            let path = self.qualify_lvalue(&lv.node, &cur_env);
                            let kind = self.compound_types.get(&path).cloned();
                            (Some(path), kind)
                        }
                    };
                    let mname = &method.0.node;
                    let mdecl = match &target_kind {
                        Some(CompoundKind::Struct(sname)) => {
                            self.structs.get(sname)
                                .and_then(|s| s.methods.iter().find(|m| m.node.name.0.node == *mname))
                        }
                        Some(CompoundKind::Scheme(sname)) => {
                            self.schemes.get(sname)
                                .and_then(|s| s.methods.iter().find(|m| m.node.name.0.node == *mname))
                        }
                        None => None,
                    };
                    if let Some(m) = mdecl {
                        if let MethodBody::Stmts(ref body_stmts) = m.node.body {
                            // Bind arguments to fresh locals so each arg evaluates once!
                            let mut call_env = LowerEnv {
                                locals: HashMap::new(),
                                self_prefix: target_prefix,
                                self_kind: target_kind,
                            };
                            self.bind_call_args_to_locals(&m.node.params, args, &cur_env, &mut call_env, out);
                            self.lower_stmts(body_stmts, &call_env, out);
                        }
                    }
                }
                Stmt::If { condition, then_stmts, else_stmts } => {
                    let cond = self.lower_expr(&condition.node, &cur_env);
                    let mut ts = Vec::new();
                    let mut es = Vec::new();
                    self.lower_stmts(then_stmts, &cur_env, &mut ts);
                    self.lower_stmts(else_stmts, &cur_env, &mut es);
                    out.push(IrStmt::If { cond, then_s: ts, else_s: es });
                }
            }
        }
    }

    fn bind_call_args_to_locals(
        &mut self,
        params: &[Spanned<FieldDecl>],
        args: &[Spanned<CallArg>],
        caller_env: &LowerEnv,
        callee_env: &mut LowerEnv,
        out_stmts: &mut Vec<IrStmt>,
    ) {
        let mut bound: Vec<Option<IrExpr>> = vec![None; params.len()];
        let mut pos_idx = 0usize;
        for arg in args {
            let val = self.lower_expr(&arg.node.value.node, caller_env);
            if let Some(ref name) = arg.node.name {
                if let Some(idx) = params.iter().position(|p| p.node.name.0.node == name.0.node) {
                    bound[idx] = Some(val);
                }
            } else {
                while pos_idx < bound.len() && bound[pos_idx].is_some() { pos_idx += 1; }
                if pos_idx < bound.len() {
                    bound[pos_idx] = Some(val);
                    pos_idx += 1;
                }
            }
        }
        let empty = LowerEnv::default();
        for (i, p) in params.iter().enumerate() {
            let ir = bound[i].take().unwrap_or_else(|| {
                p.node.default.as_ref()
                    .map(|d| self.lower_expr(&d.node, &empty))
                    .unwrap_or(IrExpr::Const(SlotVal::None))
            });
            let lid = self.alloc_local();
            out_stmts.push(IrStmt::Let { local: lid, value: ir });
            callee_env.locals.insert(p.node.name.0.node.clone(), IrExpr::LocalVar(lid));
        }
    }

    fn bind_call_args_as_lets(
        &mut self,
        params: &[Spanned<FieldDecl>],
        args: &[Spanned<CallArg>],
        caller_env: &LowerEnv,
        callee_env: &mut LowerEnv,
    ) -> Vec<(usize, IrExpr)> {
        let mut bound: Vec<Option<IrExpr>> = vec![None; params.len()];
        let mut pos_idx = 0usize;
        for arg in args {
            let val = self.lower_expr(&arg.node.value.node, caller_env);
            if let Some(ref name) = arg.node.name {
                if let Some(idx) = params.iter().position(|p| p.node.name.0.node == name.0.node) {
                    bound[idx] = Some(val);
                }
            } else {
                while pos_idx < bound.len() && bound[pos_idx].is_some() { pos_idx += 1; }
                if pos_idx < bound.len() {
                    bound[pos_idx] = Some(val);
                    pos_idx += 1;
                }
            }
        }
        let empty = LowerEnv::default();
        let mut lets = Vec::new();
        for (i, p) in params.iter().enumerate() {
            let ir = bound[i].take().unwrap_or_else(|| {
                p.node.default.as_ref()
                    .map(|d| self.lower_expr(&d.node, &empty))
                    .unwrap_or(IrExpr::Const(SlotVal::None))
            });
            let lid = self.alloc_local();
            lets.push((lid, ir));
            callee_env.locals.insert(p.node.name.0.node.clone(), IrExpr::LocalVar(lid));
        }
        lets
    }

    fn qualify_lvalue(&self, lv: &LValue, env: &LowerEnv) -> String {
        let mut path = lv.base.0.node.clone();
        for f in &lv.fields {
            path.push('.');
            path.push_str(&f.node);
        }
        if let Some(ref prefix) = env.self_prefix {
            let prefixed = format!("{prefix}.{path}");
            if self.slot_by_path.contains_key(&prefixed)
                || self.uniform_by_path.contains_key(&prefixed)
                || self.compound_types.contains_key(&prefixed)
                || split_vector_comp(&prefixed).map_or(false, |(p, _)| self.slot_by_path.contains_key(p))
            {
                return prefixed;
            }
        }
        path
    }

    /// Try to extract a dot-separated path from an expression (e.g. `pal.u.lo`).
    fn extract_path(&self, expr: &Expr, env: &LowerEnv) -> Option<String> {
        match expr {
            Expr::Var(v) => {
                if env.locals.contains_key(&v.0.node) {
                    return None;
                }
                let name = &v.0.node;
                if let Some(ref prefix) = env.self_prefix {
                    let prefixed = format!("{prefix}.{name}");
                    if self.slot_by_path.contains_key(&prefixed)
                        || self.uniform_by_path.contains_key(&prefixed)
                        || self.compound_types.contains_key(&prefixed)
                    {
                        return Some(prefixed);
                    }
                }
                Some(name.clone())
            }
            Expr::FieldAccess(base, field) => {
                let bpath = self.extract_path(&base.node, env)?;
                Some(format!("{bpath}.{}", field.node))
            }
            _ => None,
        }
    }

    fn lower_expr(&mut self, expr: &Expr, env: &LowerEnv) -> IrExpr {
        use Expr::*;
        match expr {
            Float(f) => IrExpr::Const(SlotVal::Float(*f)),
            Bool(b) => IrExpr::Const(SlotVal::Bool(*b)),
            None => IrExpr::Const(SlotVal::None),
            GroupElem { element, .. } => {
                let id = self.intern_group_elem(&element.node);
                IrExpr::Const(SlotVal::GroupElem(id))
            }
            PermLiteral(elems) => {
                let mut arr = [0u8; 16];
                let len = elems.len().min(16);
                for (i, e) in elems.iter().take(len).enumerate() {
                    arr[i] = e.node as u8;
                }
                IrExpr::Const(SlotVal::Perm { len: len as u8, elems: arr })
            }

            Vec2(a, b) => IrExpr::Vec2(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Vec3(a, b, c) => IrExpr::Vec3(
                Box::new(self.lower_expr(&a.node, env)),
                Box::new(self.lower_expr(&b.node, env)),
                Box::new(self.lower_expr(&c.node, env)),
            ),
            Vec4(a, b, c, d) => IrExpr::Vec4(
                Box::new(self.lower_expr(&a.node, env)),
                Box::new(self.lower_expr(&b.node, env)),
                Box::new(self.lower_expr(&c.node, env)),
                Box::new(self.lower_expr(&d.node, env)),
            ),
            Rgb(r, g, b) => IrExpr::Rgb(
                Box::new(self.lower_expr(&r.node, env)),
                Box::new(self.lower_expr(&g.node, env)),
                Box::new(self.lower_expr(&b.node, env)),
            ),
            Rgba(args) => {
                if args.len() == 2 {
                    IrExpr::Rgba2(
                        Box::new(self.lower_expr(&args[0].node, env)),
                        Box::new(self.lower_expr(&args[1].node, env)),
                    )
                } else if args.len() == 4 {
                    IrExpr::Rgba4(
                        Box::new(self.lower_expr(&args[0].node, env)),
                        Box::new(self.lower_expr(&args[1].node, env)),
                        Box::new(self.lower_expr(&args[2].node, env)),
                        Box::new(self.lower_expr(&args[3].node, env)),
                    )
                } else {
                    IrExpr::Const(SlotVal::None)
                }
            }

            Var(v) => {
                let name = &v.0.node;
                if let Some(loc) = env.locals.get(name) {
                    return loc.clone();
                }
                if let Some(ref prefix) = env.self_prefix {
                    let prefixed = format!("{prefix}.{name}");
                    if let Some(&uid) = self.uniform_by_path.get(&prefixed) {
                        return IrExpr::Uniform(uid);
                    }
                    if let Some(&sid) = self.slot_by_path.get(&prefixed) {
                        return IrExpr::Slot(sid);
                    }
                }
                if let Some(&uid) = self.uniform_by_path.get(name) {
                    return IrExpr::Uniform(uid);
                }
                if let Some(&sid) = self.slot_by_path.get(name) {
                    return IrExpr::Slot(sid);
                }
                // Dynamically allocated undeclared variable (e.g. `deferred_in` in v1 gold_spiral).
                let sid = self.alloc_slot(name.clone(), Type::Float, SlotVal::None);
                IrExpr::Slot(sid)
            }

            FieldAccess(base, field) => {
                // First check if the full dotted path resolves to a flattened slot or uniform!
                if let Some(full) = self.extract_path(expr, env) {
                    if let Some(&uid) = self.uniform_by_path.get(&full) {
                        return IrExpr::Uniform(uid);
                    }
                    if let Some(&sid) = self.slot_by_path.get(&full) {
                        return IrExpr::Slot(sid);
                    }
                }
                // Otherwise, it's a vector/color component swizzle (.x/.y/.z/.w/.r/.g/.b/.a/.lo/.hi).
                let b_ir = self.lower_expr(&base.node, env);
                let comp = match field.node.as_str() {
                    "x" | "r" | "lo" => 0,
                    "y" | "g" | "hi" => 1,
                    "z" | "b" => 2,
                    "w" | "a" => 3,
                    _ => 0,
                };
                IrExpr::Swizzle(Box::new(b_ir), comp)
            }

            MethodCall { receiver, method, args } => {
                let mname = &method.0.node;
                if let Some(recv_path) = self.extract_path(&receiver.node, env) {
                    if let Some(kind) = self.compound_types.get(&recv_path).cloned() {
                        let mdecl = match &kind {
                            CompoundKind::Struct(sname) => {
                                self.structs.get(sname)
                                    .and_then(|s| s.methods.iter().find(|m| m.node.name.0.node == *mname))
                            }
                            CompoundKind::Scheme(sname) => {
                                self.schemes.get(sname)
                                    .and_then(|s| s.methods.iter().find(|m| m.node.name.0.node == *mname))
                            }
                        };
                        if let Some(m) = mdecl {
                            if let MethodBody::Expr(ref body_expr) = m.node.body {
                                let mut call_env = LowerEnv {
                                    locals: HashMap::new(),
                                    self_prefix: Some(recv_path),
                                    self_kind: Some(kind),
                                };
                                let lets = self.bind_call_args_as_lets(&m.node.params, args, env, &mut call_env);
                                let body_ir = self.lower_expr(&body_expr.node, &call_env);
                                return if lets.is_empty() {
                                    body_ir
                                } else {
                                    IrExpr::Block { lets, expr: Box::new(body_ir) }
                                };
                            }
                        }
                    }
                }
                IrExpr::Const(SlotVal::None)
            }

            Call { func, args } => {
                let fname = &func.0.node;
                if let Some(&fdecl) = self.functions.get(fname) {
                    let mut call_env = LowerEnv::default();
                    let lets = self.bind_call_args_as_lets(&fdecl.params, args, env, &mut call_env);
                    let body_ir = self.lower_expr(&fdecl.body.node, &call_env);
                    return if lets.is_empty() {
                        body_ir
                    } else {
                        IrExpr::Block { lets, expr: Box::new(body_ir) }
                    };
                }
                IrExpr::Const(SlotVal::None)
            }

            Block { lets, expr } => {
                let mut cur_env = env.clone();
                let mut ir_lets = Vec::with_capacity(lets.len());
                for lb in lets {
                    let val = self.lower_expr(&lb.node.value.node, &cur_env);
                    let lid = self.alloc_local();
                    ir_lets.push((lid, val));
                    cur_env.locals.insert(lb.node.name.0.node.clone(), IrExpr::LocalVar(lid));
                }
                let inner = self.lower_expr(&expr.node, &cur_env);
                IrExpr::Block { lets: ir_lets, expr: Box::new(inner) }
            }

            StructInit { .. } => IrExpr::Const(SlotVal::None),

            PosX => { self.needs_pos = true; IrExpr::PosX }
            PosY => { self.needs_pos = true; IrExpr::PosY }
            Local => IrExpr::LocalUv,
            Scale => IrExpr::Scale,
            Orientation => { self.needs_geom_decomp = true; IrExpr::Orientation }
            Shear => { self.needs_geom_decomp = true; IrExpr::Shear }
            Stretch => { self.needs_geom_decomp = true; IrExpr::Stretch }
            Depth => IrExpr::Depth,
            Random => { self.needs_random = true; IrExpr::Random }
            ChildIndex => IrExpr::ChildIndex,
            ChildCanonicalOrientation => IrExpr::ChildOrientation,

            Neg(e) => IrExpr::Neg(Box::new(self.lower_expr(&e.node, env))),
            Not(e) => IrExpr::Not(Box::new(self.lower_expr(&e.node, env))),
            Add(a, b) => IrExpr::Add(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Sub(a, b) => IrExpr::Sub(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Mul(a, b) => IrExpr::Mul(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Div(a, b) => IrExpr::Div(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Lt(a, b) => IrExpr::Lt(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Gt(a, b) => IrExpr::Gt(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Le(a, b) => IrExpr::Le(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Ge(a, b) => IrExpr::Ge(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Eq(a, b) => IrExpr::Eq(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Ne(a, b) => IrExpr::Ne(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            And(a, b) => IrExpr::And(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Or(a, b) => IrExpr::Or(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            NullCoalesce(a, b) => IrExpr::NullCoalesce(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),

            Sin(e) => IrExpr::Sin(Box::new(self.lower_expr(&e.node, env))),
            Cos(e) => IrExpr::Cos(Box::new(self.lower_expr(&e.node, env))),
            Exp(e) => IrExpr::Exp(Box::new(self.lower_expr(&e.node, env))),
            Sqrt(e) => IrExpr::Sqrt(Box::new(self.lower_expr(&e.node, env))),
            Abs(e) => IrExpr::Abs(Box::new(self.lower_expr(&e.node, env))),
            Log(e) => IrExpr::Log(Box::new(self.lower_expr(&e.node, env))),
            Length(e) => IrExpr::Length(Box::new(self.lower_expr(&e.node, env))),
            Dot(a, b) => IrExpr::Dot(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Min(a, b) => IrExpr::Min(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Max(a, b) => IrExpr::Max(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Lerp(a, b, t) => IrExpr::Lerp(
                Box::new(self.lower_expr(&a.node, env)),
                Box::new(self.lower_expr(&b.node, env)),
                Box::new(self.lower_expr(&t.node, env)),
            ),
            Clamp(x, lo, hi) => IrExpr::Clamp(
                Box::new(self.lower_expr(&x.node, env)),
                Box::new(self.lower_expr(&lo.node, env)),
                Box::new(self.lower_expr(&hi.node, env)),
            ),
            Smoothstep(e0, e1, x) => IrExpr::Smoothstep(
                Box::new(self.lower_expr(&e0.node, env)),
                Box::new(self.lower_expr(&e1.node, env)),
                Box::new(self.lower_expr(&x.node, env)),
            ),
            If { condition, then_expr, else_expr } => IrExpr::If {
                cond: Box::new(self.lower_expr(&condition.node, env)),
                then_e: Box::new(self.lower_expr(&then_expr.node, env)),
                else_e: Box::new(self.lower_expr(&else_expr.node, env)),
            },
            Compose(a, b) => IrExpr::Compose(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Inverse(e) => IrExpr::Inverse(Box::new(self.lower_expr(&e.node, env))),
            ListLiteral(es) => IrExpr::ListLit(es.iter().map(|e| self.lower_expr(&e.node, env)).collect()),
            Index(x, i) => IrExpr::ListIndex(Box::new(self.lower_expr(&x.node, env)), Box::new(self.lower_expr(&i.node, env))),
            Len(x) => IrExpr::ListLen(Box::new(self.lower_expr(&x.node, env))),
            Concat(a, b) => IrExpr::ListConcat(Box::new(self.lower_expr(&a.node, env)), Box::new(self.lower_expr(&b.node, env))),
            Append(x, e) => IrExpr::ListAppend(Box::new(self.lower_expr(&x.node, env)), Box::new(self.lower_expr(&e.node, env))),
        }
    }
}

fn split_vector_comp(path: &str) -> Option<(&str, u8)> {
    let (parent, comp) = path.rsplit_once('.')?;
    let idx = match comp {
        "x" | "r" | "lo" => 0,
        "y" | "g" | "hi" => 1,
        "z" | "b" => 2,
        "w" | "a" => 3,
        _ => return None,
    };
    Some((parent, idx))
}

fn infer_slot_type(te: Option<&TypeExpr>, init: &SlotVal) -> Type {
    if let Some(te) = te {
        return type_of_te(te);
    }
    match init {
        SlotVal::Bool(_) => Type::Bool,
        SlotVal::Vec2(_) => Type::Vec2,
        SlotVal::Vec3(_) => Type::Vec3,
        SlotVal::Vec4(_) => Type::Vec4,
        SlotVal::Color(_) => Type::Color,
        SlotVal::Perm { len, .. } => Type::Perm(*len as u32),
        SlotVal::GroupElem(_) => Type::GroupElem(SymmetryGroup::Trivial),
        SlotVal::List(_) => Type::List(Some(Box::new(Type::Float))),
        _ => Type::Float,
    }
}

fn type_and_range(te: Option<&TypeExpr>, init: &SlotVal) -> (Type, Option<(f64, f64)>) {
    let range = te.and_then(|t| match t.kind {
        TypeExprKind::Float { range } => range,
        _ => None,
    });
    (infer_slot_type(te, init), range)
}

fn type_of_te(te: &TypeExpr) -> Type {
    match &te.kind {
        TypeExprKind::Float { .. } => Type::Float,
        TypeExprKind::Bool => Type::Bool,
        TypeExprKind::Vec2 => Type::Vec2,
        TypeExprKind::Vec3 => Type::Vec3,
        TypeExprKind::Vec4 => Type::Vec4,
        TypeExprKind::Color => Type::Color,
        TypeExprKind::Perm => Type::Perm(0),
        TypeExprKind::GroupElem(g) => Type::GroupElem(g.clone().unwrap_or(SymmetryGroup::Trivial)),
        TypeExprKind::TileRef => Type::TileRef,
        TypeExprKind::List(inner) => Type::List(Some(Box::new(type_of_te(inner)))),
        TypeExprKind::Named(n) => Type::Struct(n.clone()),
    }
}

/// Precompute group permutation table entry for a tile + group element name.
pub(crate) fn lookup_group_perm(
    tile_type: &str,
    elem_name: &str,
    nf: &NormalizedFile,
) -> Option<Vec<u8>> {
    let tile_data = nf.tiles.get(tile_type)?;
    let entry = tile_data.group_perm.iter().find(|e| e.name == elem_name)?;
    Some(entry.perm.iter().map(|&i| i as u8).collect())
}

/// Precompute alignment matrix for a tile + group element name.
pub(crate) fn compute_alignment_matrix(
    tile_type: &str,
    elem_name: &str,
    canonical: &[[f64; 2]],
    nf: &NormalizedFile,
) -> Option<[f64; 6]> {
    let tile_data = nf.tiles.get(tile_type)?;
    let entry = tile_data.group_perm.iter().find(|e| e.name == elem_name)?;
    let perm = &entry.perm;
    if canonical.len() < 3 || perm.len() != canonical.len() {
        return None;
    }
    let src = [canonical[0], canonical[1], canonical[2]];
    let dst = [canonical[perm[0]], canonical[perm[1]], canonical[perm[2]]];
    geom::fit_affine_3(src, dst)
}

/// Collect all `SlotId`s and `UniformId`s referenced inside an `IrExpr`.
pub(crate) fn collect_ir_refs(
    expr: &IrExpr,
    slots: &mut HashSet<SlotId>,
    uniforms: &mut HashSet<UniformId>,
    uses_local: &mut bool,
) {
    use IrExpr::*;
    match expr {
        Slot(id) => { slots.insert(*id); }
        Uniform(id) => { uniforms.insert(*id); }
        LocalUv => { *uses_local = true; }
        Neg(e) | Not(e) | Sin(e) | Cos(e) | Exp(e) | Sqrt(e) | Abs(e) | Log(e)
        | Length(e) | Swizzle(e, _) | Inverse(e) | ListLen(e) => {
            collect_ir_refs(e, slots, uniforms, uses_local);
        }
        Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b)
        | Lt(a, b) | Gt(a, b) | Le(a, b) | Ge(a, b)
        | Eq(a, b) | Ne(a, b) | And(a, b) | Or(a, b)
        | NullCoalesce(a, b) | Vec2(a, b) | Rgba2(a, b) | Dot(a, b)
        | Min(a, b) | Max(a, b) | Compose(a, b)
        | ListIndex(a, b) | ListConcat(a, b) | ListAppend(a, b) => {
            collect_ir_refs(a, slots, uniforms, uses_local);
            collect_ir_refs(b, slots, uniforms, uses_local);
        }
        Vec3(a, b, c) | Rgb(a, b, c) | Lerp(a, b, c) | Clamp(a, b, c) | Smoothstep(a, b, c) => {
            collect_ir_refs(a, slots, uniforms, uses_local);
            collect_ir_refs(b, slots, uniforms, uses_local);
            collect_ir_refs(c, slots, uniforms, uses_local);
        }
        Vec4(a, b, c, d) | Rgba4(a, b, c, d) => {
            collect_ir_refs(a, slots, uniforms, uses_local);
            collect_ir_refs(b, slots, uniforms, uses_local);
            collect_ir_refs(c, slots, uniforms, uses_local);
            collect_ir_refs(d, slots, uniforms, uses_local);
        }
        If { cond, then_e, else_e } => {
            collect_ir_refs(cond, slots, uniforms, uses_local);
            collect_ir_refs(then_e, slots, uniforms, uses_local);
            collect_ir_refs(else_e, slots, uniforms, uses_local);
        }
        Block { lets, expr } => {
            for (_, v) in lets {
                collect_ir_refs(v, slots, uniforms, uses_local);
            }
            collect_ir_refs(expr, slots, uniforms, uses_local);
        }
        ListLit(es) => {
            for e in es { collect_ir_refs(e, slots, uniforms, uses_local); }
        }
        Const(_) | LocalVar(_) | PosX | PosY | Scale | Orientation | Shear | Stretch
        | Depth | Random | ChildIndex | ChildOrientation => {}
    }
}
