//! Visual Rule, Alignment & Scheme-Action Editor.
//!
//! Lets authors click or multi-select child polygons on a partition diagram,
//! apply discrete symmetry alignments with live orientation arrows, add
//! `mut fn` actions discovered from `scheme`/`struct` definitions, and scrub
//! literal float arguments in real time.

use std::collections::BTreeSet;

use eframe::egui::{self, Color32, CornerRadius, Stroke, Vec2};
use frac_lang::api::{parse, preview_partition, File, NormalizedField, NormalizedFile, PartitionPreview, Type};
use frac_lang::ast::{
    CallArg, ChildInjection, ChildNameRef, ChildRef, ChildSelector, Expr, FuncRef, Item, LValue,
    PartitionRef, PatternDecl, RuleBody, RuleDecl, SchemeUse, ShadeSpec, Span, Spanned, Stmt,
    Substitution, SymmetryGroup, TileRef, TypeRef, VarRef,
};
use frac_lang::normalizer::geom;

use super::geom_editor::{
    collect_partitions, collect_tiles, draw_grid, draw_orientation_glyph, draw_polygon,
    face_fill_color, find_partition, point_in_poly_2d, CanvasView, GeomSubMode,
};
use super::{DocSyncOutcome, StudioMainView, StudioState, StudioTab};

const DUMMY_SPAN: Span = Span { start: 0, end: 0 };

pub struct RuleEditorState {
    pub selected_rule_tile: String,
    /// Path of `if/else` choices (`true = then`, `false = else`) when a rule is conditional.
    pub branch_path: Vec<bool>,
    /// Selected canonical child indices (`BTreeSet` for deterministic subset ordering).
    pub selected_children: BTreeSet<u32>,
    /// Captured face index (or None for empty space) when right-clicking the rule diagram.
    pub context_face: Option<Option<u32>>,
    /// Quick raw statement input draft.
    pub raw_stmt_draft: String,
    pub raw_stmt_error: Option<String>,
}

impl Default for RuleEditorState {
    fn default() -> Self {
        Self {
            selected_rule_tile: String::new(),
            branch_path: Vec::new(),
            selected_children: BTreeSet::new(),
            context_face: None,
            raw_stmt_draft: String::new(),
            raw_stmt_error: None,
        }
    }
}

impl RuleEditorState {
    pub fn reset_selection(&mut self) {
        self.selected_rule_tile.clear();
        self.branch_path.clear();
        self.selected_children.clear();
        self.context_face = None;
        self.raw_stmt_draft.clear();
        self.raw_stmt_error = None;
    }
}

/// One built-in color/shading scheme that can be imported into any pattern from the Rules tab.
pub struct SchemePreset {
    pub scheme_name: &'static str,
    pub default_alias: &'static str,
    pub label: &'static str,
    pub summary: &'static str,
    pub source: &'static str,
}

/// Built-in reusable schemes for the Rules tab `+ Import Scheme` menu.
pub const SCHEME_PRESETS: &[SchemePreset] = &[
    SchemePreset {
        scheme_name: "BilinearPalette",
        default_alias: "pal",
        label: "BilinearPalette",
        summary: "4-color 2D bilinear gradient with Interval axes (gold_spiral2.frac)",
        source: r#"struct Interval {
    lo: float = 0.0
    hi: float = 1.0

    mut fn step_in(t: float(0..1) = 0.5) {
        hi = lerp(lo, hi, t)
    }

    mut fn step_out(t: float(0..1) = 0.5) {
        lo = lerp(lo, hi, t)
    }

    fn mid() -> float {
        (lo + hi) * 0.5
    }
}

scheme BilinearPalette {
    params {
        out_spiral: color = rgb(0.7, 0.5, 0.0)
        in_spiral:  color = rgb(1.0, 1.0, 1.0)
        out_edge:   color = rgb(0.0, 0.2, 0.8)
        in_edge:    color = rgb(0.0, 0.0, 0.2)
    }

    state {
        spiral: Interval
        in:     Interval
        cross:  Interval
    }

    shade {
        let s = spiral.mid()
        let t = in.mid()
        let c = cross.mid()
        rgba(lerp(lerp(out_spiral, in_spiral, s), lerp(out_edge, in_edge, c), t), 1.0)
    }
}
"#,
    },
    SchemePreset {
        scheme_name: "DecayingBlend",
        default_alias: "blend",
        label: "DecayingBlend (wa.frac)",
        summary: "Exponentially decaying color mix with mix / mix_damp / mix_hold (wa.frac)",
        source: r#"scheme DecayingBlend {
    params {
        decay: float(0..1) = 0.6
    }

    state {
        c:      color = rgb(0.0, 0.0, 0.0)
        target: float = 1.0
        factor: float = 1.0
    }

    mut fn mix(tint: color) {
        c = lerp(c, tint, target)
        target = factor * decay
        factor = factor * decay
    }

    mut fn mix_damp(tint: color, rate: float(0..1) = 0.5) {
        c = lerp(c, tint, target)
        target = lerp(target, factor * decay, rate)
        factor = factor * decay
    }

    mut fn mix_hold(tint: color) {
        c = lerp(c, tint, target)
        factor = factor * decay
    }

    shade {
        rgba(c, 1.0)
    }
}
"#,
    },
    SchemePreset {
        scheme_name: "ClassicAlphaBlend",
        default_alias: "paint",
        label: "ClassicAlphaBlend (bricks2.frac)",
        summary: "Alpha-weighted classic blend with on_split decay and paint(tint, opacity)",
        source: r#"scheme ClassicAlphaBlend {
    params {
        decay: float(0..1) = 0.5
    }

    state {
        c:     color = rgb(0.0, 0.0, 0.0)
        a:     float = 0.0
        blend: float = 1.0
        bf:    float = 0.0
    }

    on_split {
        bf = 1.0 - (1.0 - blend) * a
        blend = blend * decay
    }

    mut fn paint(tint: color, opacity: float(0..1) = 1.0) {
        c = lerp(c, tint, bf)
        a = 1.0 - (1.0 - opacity) * bf
    }

    shade {
        rgba(c, 1.0)
    }
}
"#,
    },
    SchemePreset {
        scheme_name: "Gradient",
        default_alias: "grad",
        label: "Gradient (2-Color)",
        summary: "Simple 2-color 1D Interval gradient",
        source: r#"struct Interval {
    lo: float = 0.0
    hi: float = 1.0

    mut fn step_in(t: float(0..1) = 0.5) {
        hi = lerp(lo, hi, t)
    }

    mut fn step_out(t: float(0..1) = 0.5) {
        lo = lerp(lo, hi, t)
    }

    fn mid() -> float {
        (lo + hi) * 0.5
    }
}

scheme Gradient {
    params {
        c0: color = rgb(0.08, 0.14, 0.30)
        c1: color = rgb(0.95, 0.72, 0.25)
    }

    state {
        u: Interval
    }

    shade {
        rgba(lerp(c0, c1, u.mid()), 1.0)
    }
}
"#,
    },
];

/// Import `preset` (its helper structs + scheme declaration) into `file`, add
/// `use <Scheme> as <alias>` to the `pattern` block (deduplicated), and optionally
/// set `shade <alias>`.
pub fn import_scheme_preset(file: &mut File, preset: &SchemePreset, set_as_shade: bool) -> bool {
    let (snippet, errs) = parse(preset.source);
    if !errs.is_empty() {
        return false;
    }

    let mut changed = false;

    // 1. Insert any missing `struct` or `scheme` items right before `pattern { ... }`
    for item in snippet.items {
        let already_exists = match &item.node {
            Item::Struct(st) => file
                .items
                .iter()
                .any(|i| matches!(&i.node, Item::Struct(ex) if ex.name.0.node == st.name.0.node)),
            Item::Scheme(sc) => file
                .items
                .iter()
                .any(|i| matches!(&i.node, Item::Scheme(ex) if ex.name.0.node == sc.name.0.node)),
            _ => true,
        };
        if !already_exists {
            let insert_pos = file
                .items
                .iter()
                .position(|i| matches!(i.node, Item::Pattern(_)))
                .unwrap_or(file.items.len());
            file.items.insert(insert_pos, item);
            changed = true;
        }
    }

    // 2. Wire `use <Scheme> as <alias>` and optionally `shade <alias>` inside `pattern`
    if let Some(pat) = find_pattern_mut(file) {
        let existing_alias = pat
            .uses
            .iter()
            .find(|u| u.node.scheme.0.node == preset.scheme_name)
            .map(|u| u.node.alias.0.node.clone());

        let alias = if let Some(al) = existing_alias {
            al
        } else {
            let mut cand = preset.default_alias.to_string();
            if pat.uses.iter().any(|u| u.node.alias.0.node == cand) {
                for n in 2..100 {
                    let try_nm = format!("{}{n}", preset.default_alias);
                    if !pat.uses.iter().any(|u| u.node.alias.0.node == try_nm) {
                        cand = try_nm;
                        break;
                    }
                }
            }
            pat.uses.push(Spanned::new(
                SchemeUse {
                    scheme: TypeRef(Spanned::new(preset.scheme_name.to_string(), DUMMY_SPAN)),
                    alias: VarRef(Spanned::new(cand.clone(), DUMMY_SPAN)),
                    param_overrides: Vec::new(),
                },
                DUMMY_SPAN,
            ));
            changed = true;
            cand
        };

        if set_as_shade {
            let already_shading = matches!(
                &pat.shade.node,
                ShadeSpec::Scheme(vr) if vr.0.node == alias
            );
            if !already_shading {
                pat.shade = Spanned::new(
                    ShadeSpec::Scheme(VarRef(Spanned::new(alias, DUMMY_SPAN))),
                    DUMMY_SPAN,
                );
                changed = true;
            }
        }
    }

    changed
}

/// Default argument value synthesized for a discovered `mut fn` action.
#[derive(Clone, Debug)]
enum ActionArgDefault {
    Float(f64),
    Color([f64; 3]),
}

/// Inline edit triggered from `ui_stmt_row` (either a float scrub or an inline RGB color picker).
enum StmtArgEdit {
    Float(f64),
    Color([f64; 3]),
}

/// Discovered `mut fn` action on pattern state (e.g. `pal.spiral.step_in(0.5)` or `blend.mix(rgb(...))`).
#[derive(Clone, Debug)]
struct DiscoveredAction {
    /// Receiver path segments, e.g. `["pal", "spiral"]`.
    receiver_path: Vec<String>,
    method_name: String,
    /// Default float/color args (or empty if 0 args).
    default_args: Vec<(String, ActionArgDefault)>,
}

impl DiscoveredAction {
    fn display_label(&self) -> String {
        let recv = self.receiver_path.join(".");
        let args: Vec<String> = self
            .default_args
            .iter()
            .map(|(nm, v)| match v {
                ActionArgDefault::Float(f) => format!("{f}"),
                ActionArgDefault::Color(_) => format!("{nm}: rgb"),
            })
            .collect();
        if recv.is_empty() {
            format!("{}({})", self.method_name, args.join(", "))
        } else {
            format!("{recv}.{}({})", self.method_name, args.join(", "))
        }
    }

    fn to_stmt(&self) -> Spanned<Stmt> {
        let receiver = if self.receiver_path.is_empty() {
            None
        } else {
            Some(Spanned::new(
                LValue {
                    base: VarRef(Spanned::new(self.receiver_path[0].clone(), DUMMY_SPAN)),
                    fields: self.receiver_path[1..]
                        .iter()
                        .map(|f| Spanned::new(f.clone(), DUMMY_SPAN))
                        .collect(),
                },
                DUMMY_SPAN,
            ))
        };
        let args = self
            .default_args
            .iter()
            .map(|(_, v)| {
                let expr = match *v {
                    ActionArgDefault::Float(f) => Expr::Float(f),
                    ActionArgDefault::Color([r, g, b]) => Expr::Rgb(
                        Box::new(Spanned::new(Expr::Float(r), DUMMY_SPAN)),
                        Box::new(Spanned::new(Expr::Float(g), DUMMY_SPAN)),
                        Box::new(Spanned::new(Expr::Float(b), DUMMY_SPAN)),
                    ),
                };
                Spanned::new(
                    CallArg {
                        name: None,
                        value: Spanned::new(expr, DUMMY_SPAN),
                    },
                    DUMMY_SPAN,
                )
            })
            .collect();
        Spanned::new(
            Stmt::Call {
                receiver,
                method: FuncRef(Spanned::new(self.method_name.clone(), DUMMY_SPAN)),
                args,
            },
            DUMMY_SPAN,
        )
    }
}

/// Compute effective alignment literal `(group, element)` for each face index in `sel_tile.sel_part`.
pub fn collect_child_alignments(
    file: &File,
    rule_tile: &str,
    part_name: &str,
    branch_path: &[bool],
    child_names: &[Option<String>],
) -> Vec<Option<(String, String)>> {
    let mut out = vec![None; child_names.len()];
    let Some(pattern) = find_pattern(file) else { return out };
    let Some(rule_decl) = pattern.rules.iter().find(|r| r.node.tile.0.node == rule_tile) else {
        return out;
    };
    let (_, sub) = resolve_substitution(&rule_decl.node.body.node, branch_path);
    if sub.tile.0.node != rule_tile || sub.partition.0.node != part_name {
        return out;
    }
    for inj in &sub.child_injections {
        if let Some(ref align_expr) = inj.node.alignment {
            if let Expr::GroupElem { group, element } = &align_expr.node {
                let gstr = group.node.clone();
                let estr = element.node.clone();
                for (ci, cname) in child_names.iter().enumerate() {
                    if selector_matches(&inj.node.selector.node, ci as u32, cname.as_deref(), child_names) {
                        out[ci] = Some((gstr.clone(), estr.clone()));
                    }
                }
            }
        }
    }
    out
}

/// Right-click context menu entries for a Blueprint face (Alignment + Quick Actions).
#[allow(clippy::too_many_arguments)]
pub fn ui_blueprint_face_rule_menu(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    file: &File,
    rule_tile: &str,
    part_name: &str,
    face_idx: u32,
    matched_tile: Option<&str>,
    preview: &PartitionPreview,
) -> Option<DocSyncOutcome> {
    let mut outcome = None;
    let Some(pattern) = find_pattern(file) else { return None };
    let Some(rule_decl) = pattern.rules.iter().find(|r| r.node.tile.0.node == rule_tile) else {
        return None;
    };
    let (resolved_path, sub) = resolve_substitution(&rule_decl.node.body.node, &studio.rules.branch_path);
    if sub.tile.0.node != rule_tile || sub.partition.0.node != part_name {
        return None;
    }

    let child_names: Vec<Option<String>> = preview.faces.iter().map(|f| f.name.clone()).collect();
    let targets: Vec<u32> = if studio.rules.selected_children.contains(&face_idx) {
        studio.rules.selected_children.iter().copied().collect()
    } else {
        vec![face_idx]
    };

    if let Some(tname) = matched_tile {
        if let Some((sym, elems)) = studio
            .normalized
            .as_ref()
            .and_then(|nf| nf.tiles.get(tname))
            .filter(|nt| !nt.group_perm.is_empty())
            .map(|nt| {
                (
                    nt.symmetry.clone(),
                    nt.group_perm.iter().map(|e| e.name.clone()).collect::<Vec<_>>(),
                )
            })
        {
            let aligns = collect_child_alignments(file, rule_tile, part_name, &resolved_path, &child_names);
            let cur_elem = aligns
                .get(face_idx as usize)
                .and_then(|a| a.as_ref())
                .map(|(_, e)| e.as_str())
                .unwrap_or("id");
            ui.menu_button(format!("Alignment ({})", fmt_sym(&sym)), |ui| {
                for ename in &elems {
                    if ui.selectable_label(cur_elem == ename.as_str(), ename).clicked() {
                        let rt = rule_tile.to_string();
                        let bp = resolved_path.clone();
                        let sv = targets.clone();
                        let cnames = child_names.clone();
                        let en = ename.clone();
                        let sym_c = sym.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                                set_alignment_for_children(s, &sv, &cnames, sym_c, &en);
                                return true;
                            }
                            false
                        });
                        ui.close_menu();
                    }
                }
            });
        }
    }

    let actions = studio
        .normalized
        .as_ref()
        .map(|nf| discover_mut_actions(pattern, nf))
        .unwrap_or_default();
    if !actions.is_empty() {
        ui.menu_button("+ Add Rule Action", |ui| {
            for act in &actions {
                if ui.button(act.display_label()).clicked() {
                    let rt = rule_tile.to_string();
                    let bp = resolved_path.clone();
                    let sv = targets.clone();
                    let cnames = child_names.clone();
                    let stmt = act.to_stmt();
                    outcome = studio.mutate_ast(true, |f| {
                        if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                            append_stmt_for_children(s, &sv, &cnames, stmt);
                            return true;
                        }
                        false
                    });
                    ui.close_menu();
                }
            }
        });
    }

    outcome
}

/// Schemes bar (`Schemes: [★ pal (BilinearPalette)] [+ Import Scheme]`).
pub fn ui_schemes_strip(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    pattern: &PatternDecl,
) -> Option<DocSyncOutcome> {
    let mut outcome: Option<DocSyncOutcome> = None;
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new("Schemes:").small());
        let active_shade_alias = match &pattern.shade.node {
            ShadeSpec::Scheme(vr) => Some(vr.0.node.as_str()),
            _ => None,
        };
        let mut set_shade_alias: Option<String> = None;
        let mut remove_use_idx: Option<usize> = None;
        for (ui_idx, u) in pattern.uses.iter().enumerate() {
            let alias = u.node.alias.0.node.as_str();
            let sname = u.node.scheme.0.node.as_str();
            let is_active = active_shade_alias == Some(alias);
            let lbl = if is_active {
                format!("★ {alias} ({sname})")
            } else {
                format!("{alias} ({sname})")
            };
            let resp = ui
                .selectable_label(is_active, egui::RichText::new(lbl).small().monospace())
                .on_hover_text(if is_active {
                    "Currently active as pattern `shade` (right-click to remove)"
                } else {
                    "Click to set as active `shade` scheme (right-click to remove)"
                });
            if resp.clicked() && !is_active {
                set_shade_alias = Some(alias.to_string());
            }
            resp.context_menu(|ui| {
                if !is_active && ui.button(format!("Use `{alias}` as Active Shade")).clicked() {
                    set_shade_alias = Some(alias.to_string());
                    ui.close_menu();
                }
                if ui
                    .button(
                        egui::RichText::new(format!("Remove `use {sname} as {alias}`"))
                            .color(Color32::from_rgb(245, 120, 110)),
                    )
                    .clicked()
                {
                    remove_use_idx = Some(ui_idx);
                    ui.close_menu();
                }
            });
        }

        ui.menu_button("+ Import Scheme", |ui| {
            ui.set_min_width(240.0);
            for preset in SCHEME_PRESETS {
                let already = pattern
                    .uses
                    .iter()
                    .any(|u| u.node.scheme.0.node == preset.scheme_name);
                let title = if already {
                    format!("{} (in use)", preset.label)
                } else {
                    preset.label.to_string()
                };
                let r = ui
                    .button(egui::RichText::new(title).strong())
                    .on_hover_text(preset.summary);
                ui.label(egui::RichText::new(preset.summary).small().weak());
                ui.add_space(3.0);
                if r.clicked() {
                    outcome = studio.mutate_ast(true, |f| import_scheme_preset(f, preset, true));
                    ui.close_menu();
                }
            }
        });

        if let Some(alias) = set_shade_alias {
            outcome = studio.mutate_ast(true, |f| {
                if let Some(pat) = find_pattern_mut(f) {
                    pat.shade = Spanned::new(
                        ShadeSpec::Scheme(VarRef(Spanned::new(alias.clone(), DUMMY_SPAN))),
                        DUMMY_SPAN,
                    );
                    return true;
                }
                false
            });
        }
        if let Some(idx) = remove_use_idx {
            outcome = studio.mutate_ast(true, |f| {
                if let Some(pat) = find_pattern_mut(f) {
                    if idx < pat.uses.len() {
                        let removed_alias = pat.uses.remove(idx).node.alias.0.node;
                        if matches!(&pat.shade.node, ShadeSpec::Scheme(vr) if vr.0.node == removed_alias) {
                            if let Some(next_use) = pat.uses.first() {
                                pat.shade = Spanned::new(
                                    ShadeSpec::Scheme(next_use.node.alias.clone()),
                                    DUMMY_SPAN,
                                );
                            } else {
                                pat.shade = Spanned::new(
                                    ShadeSpec::Expr(Spanned::new(
                                        Expr::Rgba(vec![
                                            Spanned::new(Expr::Float(0.45), DUMMY_SPAN),
                                            Spanned::new(Expr::Float(0.72), DUMMY_SPAN),
                                            Spanned::new(Expr::Float(0.95), DUMMY_SPAN),
                                            Spanned::new(Expr::Float(1.0), DUMMY_SPAN),
                                        ]),
                                        DUMMY_SPAN,
                                    )),
                                    DUMMY_SPAN,
                                );
                            }
                        }
                        return true;
                    }
                }
                false
            });
        }
    });
    outcome
}

/// Unified Rule & Shading Inspector embedded directly in the Design sidebar,
/// synchronized to the Blueprint Canvas's focused `(sel_tile, sel_part)` and
/// selected child face(s).
#[allow(clippy::too_many_arguments)]
pub fn ui_rule_inspector_for_partition(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    file: &File,
    part_list: &[(String, String)],
    sel_tile: &str,
    sel_part: &str,
    preview: &PartitionPreview,
) -> Option<DocSyncOutcome> {
    let Some(pattern) = find_pattern(file) else {
        return None;
    };

    if studio.rules.selected_rule_tile != sel_tile {
        studio.rules.selected_rule_tile = sel_tile.to_string();
        studio.rules.branch_path.clear();
        studio.rules.selected_children.clear();
    }

    let mut outcome: Option<DocSyncOutcome> = None;

    // 1. Schemes strip + "+ Import Scheme"
    if let Some(o) = ui_schemes_strip(ui, studio, pattern) {
        outcome = Some(o);
    }

    ui.add_space(4.0);

    let Some(rule_decl) = pattern.rules.iter().find(|r| r.node.tile.0.node == sel_tile) else {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(
                    Color32::from_rgb(255, 200, 95),
                    egui::RichText::new(format!("Leaf tile `{sel_tile}` (no rule — won't subdivide in render)")).small().strong(),
                );
                let tc = sel_tile.to_string();
                let pc = sel_part.to_string();
                if ui.small_button(format!("+ Add rule {tc} -> {tc}.{pc}")).clicked() {
                    outcome = studio.mutate_ast(true, |f| {
                        super::geom_editor::ensure_rule_for_tile(f, &tc, &pc)
                    });
                }
            });
        });
        return outcome;
    };

    let (resolved_path, sub) = resolve_substitution(&rule_decl.node.body.node, &studio.rules.branch_path);
    studio.rules.branch_path = resolved_path.clone();

    // Header row for the active rule (with partition target switcher + Make Leaf action)
    let rule_part_name = sub.partition.0.node.clone();
    ui.horizontal_wrapped(|ui| {
        ui.label(egui::RichText::new(format!("Rule `{sel_tile}` ->")).strong());
        let matching_parts: Vec<&String> = part_list
            .iter()
            .filter(|(t, _)| t == sel_tile)
            .map(|(_, p)| p)
            .collect();
        if matching_parts.len() > 1 {
            egui::ComboBox::from_id_salt("unified_rule_part_selector")
                .width(120.0)
                .selected_text(format!("{sel_tile}.{rule_part_name}"))
                .show_ui(ui, |ui| {
                    for pn in matching_parts {
                        if ui.selectable_label(*pn == rule_part_name, format!("{sel_tile}.{pn}")).clicked() {
                            let rt = sel_tile.to_string();
                            let bp = resolved_path.clone();
                            let new_pn = pn.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                                    s.partition.0.node = new_pn;
                                    return true;
                                }
                                false
                            });
                            studio.geom.focus_partition(sel_tile.to_string(), pn.clone(), false);
                            studio.rules.selected_children.clear();
                        }
                    }
                });
        } else {
            ui.monospace(format!("{sel_tile}.{rule_part_name}"));
        }

        if pattern.rules.len() > 1 {
            if ui
                .small_button("Make Leaf")
                .on_hover_text(format!("Remove `rule {sel_tile}` so `{sel_tile}` stops subdividing (terminal tile)"))
                .clicked()
            {
                let rt = sel_tile.to_string();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(pat) = find_pattern_mut(f) {
                        let before = pat.rules.len();
                        pat.rules.retain(|r| r.node.tile.0.node != rt);
                        return pat.rules.len() != before;
                    }
                    false
                });
                studio.rules.selected_children.clear();
            }
        }
    });

    if rule_part_name != sel_part {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                Color32::from_rgb(245, 195, 95),
                egui::RichText::new(format!("Rule targets `{sel_tile}.{rule_part_name}`, viewing `{sel_tile}.{sel_part}`.")).small(),
            );
            if ui.small_button(format!("Use `{sel_part}`")).clicked() {
                let rt = sel_tile.to_string();
                let bp = resolved_path.clone();
                let new_pn = sel_part.to_string();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                        s.partition.0.node = new_pn;
                        return true;
                    }
                    false
                });
            }
        });
    }

    if !resolved_path.is_empty() {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Branch:").small());
            for (depth, &took_then) in resolved_path.iter().enumerate() {
                let lbl = if took_then { "then" } else { "else" };
                if ui.small_button(format!("#{depth}: {lbl} [flip]")).clicked() {
                    studio.rules.branch_path[depth] = !took_then;
                    studio.rules.branch_path.truncate(depth + 1);
                    studio.rules.selected_children.clear();
                }
            }
        });
    }

    // Child selection bar (synced with Blueprint Canvas click / Shift+click)
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Faces (Shift+click multi):").small().weak());
        if ui.small_button("All").clicked() {
            studio.rules.selected_children = preview.faces.iter().map(|f| f.index).collect();
        }
        if ui.small_button("Clear").clicked() {
            studio.rules.selected_children.clear();
        }
    });

    let child_names: Vec<Option<String>> = preview.faces.iter().map(|f| f.name.clone()).collect();
    let child_alignments =
        collect_child_alignments(file, sel_tile, &rule_part_name, &resolved_path, &child_names);
    let actions = studio
        .normalized
        .as_ref()
        .map(|nf| discover_mut_actions(pattern, nf))
        .unwrap_or_default();

    if let Some(o) = ui_rule_body_controls(
        ui,
        studio,
        sel_tile,
        &resolved_path,
        sub,
        preview,
        &child_names,
        &child_alignments,
        &actions,
    ) {
        outcome = Some(o);
    }

    outcome
}

pub fn ui_rules_tab(ui: &mut egui::Ui, studio: &mut StudioState) -> Option<DocSyncOutcome> {
    let Some(file_snapshot) = studio.parsed_file.clone() else {
        ui.colored_label(Color32::LIGHT_RED, "Fix parse errors in Code tab to use visual rule editor.");
        return None;
    };
    let Some(pattern) = find_pattern(&file_snapshot) else {
        ui.label("No `pattern { ... }` block found in this file.");
        return None;
    };

    let tile_list = collect_tiles(&file_snapshot);
    let part_list = collect_partitions(&file_snapshot);
    let rule_tiles: Vec<String> = pattern.rules.iter().map(|r| r.node.tile.0.node.clone()).collect();

    if studio.rules.selected_rule_tile.is_empty()
        || !rule_tiles.iter().any(|t| t == &studio.rules.selected_rule_tile)
    {
        if let Some(first) = rule_tiles.first() {
            studio.rules.selected_rule_tile = first.clone();
            studio.rules.branch_path.clear();
            studio.rules.selected_children.clear();
        }
    }

    let mut outcome: Option<DocSyncOutcome> = None;

    // Rule selector + "+ Add Rule" (with right-click context menu on rule selector)
    ui.horizontal(|ui| {
        ui.label("Rule:");
        let rule_combo = egui::ComboBox::from_id_salt("rule_tile_selector")
            .width(145.0)
            .selected_text(if studio.rules.selected_rule_tile.is_empty() {
                "(none)"
            } else {
                &studio.rules.selected_rule_tile
            })
            .show_ui(ui, |ui| {
                for t in &rule_tiles {
                    if ui.selectable_label(studio.rules.selected_rule_tile == *t, t).clicked() {
                        studio.rules.selected_rule_tile = t.clone();
                        studio.rules.branch_path.clear();
                        studio.rules.selected_children.clear();
                    }
                }
            });

        if !studio.rules.selected_rule_tile.is_empty() {
            let cur_rt = studio.rules.selected_rule_tile.clone();
            rule_combo.response.on_hover_text("Right-click for rule actions").context_menu(|ui| {
                ui.label(egui::RichText::new(format!("Rule `{cur_rt}`")).strong().small());
                ui.separator();
                if ui.button(format!("Edit Tile Shape `{cur_rt}`")).clicked() {
                    studio.geom.selected_tile = cur_rt.clone();
                    studio.geom.sub_mode = GeomSubMode::TileShape;
                    studio.geom.edit_tile_shape = true;
                    studio.main_view = StudioMainView::Blueprint;
                    studio.tab = StudioTab::Design;
                    ui.close_menu();
                }
                if rule_tiles.len() > 1 {
                    ui.separator();
                    if ui
                        .button(egui::RichText::new(format!("Delete Rule `{cur_rt}`")).color(Color32::from_rgb(245, 120, 110)))
                        .clicked()
                    {
                        let rt = cur_rt.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(pat) = find_pattern_mut(f) {
                                let before = pat.rules.len();
                                pat.rules.retain(|r| r.node.tile.0.node != rt);
                                return pat.rules.len() != before;
                            }
                            false
                        });
                        studio.rules.selected_rule_tile.clear();
                        studio.rules.selected_children.clear();
                        ui.close_menu();
                    }
                }
            });
        }

        let missing_rules: Vec<&String> = tile_list
            .iter()
            .map(|(n, _)| n)
            .filter(|n| !rule_tiles.contains(n))
            .collect();
        if !missing_rules.is_empty() {
            ui.menu_button("+ Rule", |ui| {
                for tname in missing_rules {
                    let first_part = part_list
                        .iter()
                        .find(|(t, _)| t == tname)
                        .map(|(_, p)| p.clone());
                    if let Some(pname) = first_part {
                        if ui.button(format!("rule {tname} -> {tname}.{pname}")).clicked() {
                            let tc = tname.clone();
                            let pc = pname.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(pat) = find_pattern_mut(f) {
                                    pat.rules.push(Spanned::new(
                                        RuleDecl {
                                            tile: TileRef(Spanned::new(tc.clone(), DUMMY_SPAN)),
                                            tile_is_class: false,
                                            body: Spanned::new(
                                                RuleBody::Substitute(Spanned::new(
                                                    Substitution {
                                                        tile: TileRef(Spanned::new(tc.clone(), DUMMY_SPAN)),
                                                        partition: PartitionRef(Spanned::new(pc, DUMMY_SPAN)),
                                                        stmts: Vec::new(),
                                                        child_injections: Vec::new(),
                                                        slot_orders: Vec::new(),
                                                    },
                                                    DUMMY_SPAN,
                                                )),
                                                DUMMY_SPAN,
                                            ),
                                        },
                                        DUMMY_SPAN,
                                    ));
                                    return true;
                                }
                                false
                            });
                            studio.rules.selected_rule_tile = tname.clone();
                            ui.close_menu();
                        }
                    }
                }
            });
        }
    });

    // ── Schemes Strip & One-Click "+ Import Scheme" Menu ─────────────────────
    if let Some(o) = ui_schemes_strip(ui, studio, pattern) {
        outcome = Some(o);
    }

    let rule_tile = studio.rules.selected_rule_tile.clone();
    let Some(rule_decl) = pattern.rules.iter().find(|r| r.node.tile.0.node == rule_tile) else {
        ui.label("No rule selected.");
        return outcome;
    };

    // Navigate if/else branches if present
    let (resolved_path, sub) = resolve_substitution(&rule_decl.node.body.node, &studio.rules.branch_path);
    studio.rules.branch_path = resolved_path.clone();

    if !resolved_path.is_empty() {
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Branch:").small());
            for (depth, &took_then) in resolved_path.iter().enumerate() {
                let lbl = if took_then { "then" } else { "else" };
                if ui.small_button(format!("#{depth}: {lbl} [flip]")).clicked() {
                    studio.rules.branch_path[depth] = !took_then;
                    studio.rules.branch_path.truncate(depth + 1);
                    studio.rules.selected_children.clear();
                }
            }
        });
    }

    // Target partition switcher
    let part_tile = sub.tile.0.node.clone();
    let part_name = sub.partition.0.node.clone();
    let matching_parts: Vec<&String> = part_list
        .iter()
        .filter(|(t, _)| t == &part_tile)
        .map(|(_, p)| p)
        .collect();
    ui.horizontal(|ui| {
        ui.label("Partition:");
        let part_combo = egui::ComboBox::from_id_salt("rule_part_selector")
            .width(175.0)
            .selected_text(format!("{part_tile}.{part_name}"))
            .show_ui(ui, |ui| {
                for pn in matching_parts {
                    if ui.selectable_label(*pn == part_name, format!("{part_tile}.{pn}")).clicked() {
                        let rt = rule_tile.clone();
                        let bp = resolved_path.clone();
                        let new_pn = pn.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                                s.partition.0.node = new_pn;
                                return true;
                            }
                            false
                        });
                        studio.rules.selected_children.clear();
                    }
                }
            });
        part_combo.response.on_hover_text("Right-click to edit partition geometry").context_menu(|ui| {
            if ui.button(format!("Edit `{part_tile}.{part_name}` in Geometry Tab")).clicked() {
                studio.geom.focus_partition(part_tile.clone(), part_name.clone(), true);
                studio.geom.edit_tile_shape = false;
                studio.main_view = StudioMainView::Blueprint;
                studio.tab = StudioTab::Design;
                ui.close_menu();
            }
        });
    });

    let Some(part_decl) = find_partition(&file_snapshot, &part_tile, &part_name) else {
        ui.colored_label(Color32::LIGHT_RED, format!("Partition {part_tile}.{part_name} not found."));
        return outcome;
    };
    let Some((_, parent_poly)) = tile_list.iter().find(|(n, _)| n == &part_tile) else {
        return outcome;
    };

    let preview = preview_partition(part_decl, parent_poly, &tile_list);
    let child_names: Vec<Option<String>> = preview.faces.iter().map(|f| f.name.clone()).collect();

    // Precompute effective alignment literal for each child index (last matching child block wins).
    let mut child_alignments: Vec<Option<(String, String)>> = vec![None; preview.faces.len()];
    for inj in &sub.child_injections {
        if let Some(ref align_expr) = inj.node.alignment {
            if let Expr::GroupElem { group, element } = &align_expr.node {
                let gstr = group.node.clone();
                let estr = element.node.clone();
                for (ci, cname) in child_names.iter().enumerate() {
                    if selector_matches(&inj.node.selector.node, ci as u32, cname.as_deref(), &child_names) {
                        child_alignments[ci] = Some((gstr.clone(), estr.clone()));
                    }
                }
            }
        }
    }

    // Selection bar
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new("Click face (Shift+click multi):").small().weak());
        if ui.small_button("All").clicked() {
            studio.rules.selected_children = preview.faces.iter().map(|f| f.index).collect();
        }
        if ui.small_button("Clear").clicked() {
            studio.rules.selected_children.clear();
        }
    });

    // Interactive Partition Rule Diagram
    let canvas_h = 230.0f32.min(ui.available_width().max(190.0));
    let (resp, painter) = ui.allocate_painter(
        Vec2::new(ui.available_width(), canvas_h),
        egui::Sense::click(),
    );
    let rect = resp.rect;
    painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(18, 20, 26));
    painter.rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0, Color32::from_gray(55)), egui::StrokeKind::Inside);

    let view = CanvasView::fit_polygon(rect, parent_poly, 0.12);
    draw_grid(&painter, &view, 0.25);

    for face in &preview.faces {
        let selected = studio.rules.selected_children.contains(&face.index);
        let fill = face_fill_color(face.index, selected, face.matched_tile.is_none());
        let stroke = if selected {
            Stroke::new(2.5, Color32::from_rgb(120, 235, 255))
        } else {
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(210, 220, 240, 110))
        };
        draw_polygon(&painter, &face.polygon, &view, fill, stroke);

        // Effective orientation arrow (incorporating active alignment!)
        if let (Some(mut xf), Some(tname)) = (face.similarity_transform, face.matched_tile.as_deref()) {
            let align_entry = child_alignments.get(face.index as usize).and_then(|a| a.as_ref());
            let mut glyph_col = Color32::from_rgba_unmultiplied(235, 240, 255, 195);
            if let Some((_, elem_name)) = align_entry {
                if let (Some(nf), Some((_, child_canon))) =
                    (&studio.normalized, tile_list.iter().find(|(n, _)| n == tname))
                {
                    if let Some(rot) = compute_alignment_xf(nf, tname, elem_name, child_canon) {
                        xf = geom::compose_transforms(&xf, &rot);
                        glyph_col = Color32::from_rgb(255, 215, 85);
                    }
                }
            }
            if let Some((_, child_canon)) = tile_list.iter().find(|(n, _)| n == tname) {
                draw_orientation_glyph(&painter, &view, &xf, child_canon, glyph_col);
            }
        }

        let center = view.to_screen(geom::interior_point(&face.polygon));
        let align_tag = child_alignments
            .get(face.index as usize)
            .and_then(|a| a.as_ref())
            .map(|(_, e)| format!("\n[{e}]"))
            .unwrap_or_default();
        let label = match &face.name {
            Some(nm) => format!("{nm}{align_tag}"),
            None => format!("#{}{align_tag}", face.index),
        };
        painter.text(
            center,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::monospace(10.5),
            Color32::WHITE,
        );
    }

    let actions = studio
        .normalized
        .as_ref()
        .map(|nf| discover_mut_actions(pattern, nf))
        .unwrap_or_default();

    if resp.clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let wp = view.to_world(pos);
            let shift = ui.input(|i| i.modifiers.shift);
            if let Some(face) = preview.faces.iter().find(|f| point_in_poly_2d(wp, &f.polygon)) {
                if shift {
                    if !studio.rules.selected_children.remove(&face.index) {
                        studio.rules.selected_children.insert(face.index);
                    }
                } else {
                    studio.rules.selected_children.clear();
                    studio.rules.selected_children.insert(face.index);
                }
            } else if !shift {
                studio.rules.selected_children.clear();
            }
        }
    }

    // Right-click context menu on the Rule Partition Diagram
    if resp.secondary_clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let wp = view.to_world(pos);
            let hit = preview.faces.iter().find(|f| point_in_poly_2d(wp, &f.polygon)).map(|f| f.index);
            if let Some(ci) = hit {
                if !studio.rules.selected_children.contains(&ci) {
                    studio.rules.selected_children.clear();
                    studio.rules.selected_children.insert(ci);
                }
            }
            studio.rules.context_face = Some(hit);
        }
    }

    let ctx_face = studio.rules.context_face;
    resp.context_menu(|ui| {
        if let Some(Some(ci)) = ctx_face {
            let lbl = child_label(ci, &child_names);
            ui.label(egui::RichText::new(format!("Child `{lbl}`")).strong().small());
            ui.separator();

            let targets: Vec<u32> = if studio.rules.selected_children.contains(&ci) {
                studio.rules.selected_children.iter().copied().collect()
            } else {
                vec![ci]
            };

            let face_tile = preview
                .faces
                .iter()
                .find(|f| f.index == ci)
                .and_then(|f| f.matched_tile.clone());
            if let Some(tname) = face_tile {
                if let Some((sym, elems)) = studio
                    .normalized
                    .as_ref()
                    .and_then(|nf| nf.tiles.get(&tname))
                    .filter(|nt| !nt.group_perm.is_empty())
                    .map(|nt| (nt.symmetry.clone(), nt.group_perm.iter().map(|e| e.name.clone()).collect::<Vec<_>>()))
                {
                    let cur_elem = child_alignments
                        .get(ci as usize)
                        .and_then(|a| a.as_ref())
                        .map(|(_, e)| e.as_str())
                        .unwrap_or("id");
                    ui.menu_button(format!("Alignment ({})", fmt_sym(&sym)), |ui| {
                        for ename in &elems {
                            if ui.selectable_label(cur_elem == ename.as_str(), ename).clicked() {
                                let rt = rule_tile.clone();
                                let bp = resolved_path.clone();
                                let sv = targets.clone();
                                let cnames = child_names.clone();
                                let en = ename.clone();
                                let sym_c = sym.clone();
                                outcome = studio.mutate_ast(true, |f| {
                                    if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                                        set_alignment_for_children(s, &sv, &cnames, sym_c, &en);
                                        return true;
                                    }
                                    false
                                });
                                ui.close_menu();
                            }
                        }
                    });
                }
            }

            if !actions.is_empty() {
                ui.menu_button("+ Add Action", |ui| {
                    for act in &actions {
                        if ui.button(act.display_label()).clicked() {
                            let rt = rule_tile.clone();
                            let bp = resolved_path.clone();
                            let sv = targets.clone();
                            let cnames = child_names.clone();
                            let stmt = act.to_stmt();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                                    append_stmt_for_children(s, &sv, &cnames, stmt);
                                    return true;
                                }
                                false
                            });
                            ui.close_menu();
                        }
                    }
                });
            }

            ui.separator();
            if ui.button("Select All Children").clicked() {
                studio.rules.selected_children = preview.faces.iter().map(|f| f.index).collect();
                ui.close_menu();
            }
            if ui.button(format!("Edit `{part_tile}.{part_name}` in Geometry Tab")).clicked() {
                studio.geom.focus_partition(part_tile.clone(), part_name.clone(), true);
                studio.geom.edit_tile_shape = false;
                studio.main_view = StudioMainView::Blueprint;
                studio.tab = StudioTab::Design;
                ui.close_menu();
            }
        } else {
            ui.label(egui::RichText::new(format!("Rule `{rule_tile}`")).strong().small());
            ui.separator();
            if ui.button("Select All Children").clicked() {
                studio.rules.selected_children = preview.faces.iter().map(|f| f.index).collect();
                ui.close_menu();
            }
            if ui.button("Clear Selection").clicked() {
                studio.rules.selected_children.clear();
                ui.close_menu();
            }
            if !actions.is_empty() {
                ui.menu_button("+ Add Tile-Level Action", |ui| {
                    for act in &actions {
                        if ui.button(act.display_label()).clicked() {
                            let rt = rule_tile.clone();
                            let bp = resolved_path.clone();
                            let stmt = act.to_stmt();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                                    s.stmts.push(stmt);
                                    return true;
                                }
                                false
                            });
                            ui.close_menu();
                        }
                    }
                });
            }
            ui.separator();
            if ui.button(format!("Edit `{part_tile}.{part_name}` in Geometry Tab")).clicked() {
                studio.geom.focus_partition(part_tile.clone(), part_name.clone(), true);
                studio.geom.edit_tile_shape = false;
                studio.main_view = StudioMainView::Blueprint;
                studio.tab = StudioTab::Design;
                ui.close_menu();
            }
        }
    });

    ui.add_space(4.0);

    if let Some(o) = ui_rule_body_controls(
        ui,
        studio,
        &rule_tile,
        &resolved_path,
        sub,
        &preview,
        &child_names,
        &child_alignments,
        &actions,
    ) {
        outcome = Some(o);
    }

    outcome
}

#[allow(clippy::too_many_arguments)]
fn ui_rule_body_controls(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    rule_tile: &str,
    resolved_path: &[bool],
    sub: &Substitution,
    preview: &PartitionPreview,
    child_names: &[Option<String>],
    child_alignments: &[Option<(String, String)>],
    actions: &[DiscoveredAction],
) -> Option<DocSyncOutcome> {
    let mut outcome: Option<DocSyncOutcome> = None;

    // ── Alignment Picker for Selected Child(ren) ──────────────────────────────
    let selected_vec: Vec<u32> = studio.rules.selected_children.iter().copied().collect();
    if !selected_vec.is_empty() {
        let sel_desc: Vec<String> = selected_vec
            .iter()
            .map(|&idx| child_label(idx, &child_names))
            .collect();
        ui.label(egui::RichText::new(format!("Selected: {}", sel_desc.join(", "))).strong());

        // Find symmetry group of the first selected child's tile type
        let first_tile_type = preview
            .faces
            .iter()
            .find(|f| f.index == selected_vec[0])
            .and_then(|f| f.matched_tile.clone());

        let align_info = first_tile_type.and_then(|tname| {
            let nf = studio.normalized.as_ref()?;
            let nt = nf.tiles.get(&tname)?;
            let all_same_tile = selected_vec.iter().all(|&ci| {
                preview
                    .faces
                    .iter()
                    .find(|f| f.index == ci)
                    .and_then(|f| f.matched_tile.as_deref())
                    == Some(tname.as_str())
            });
            if all_same_tile && !nt.group_perm.is_empty() {
                let elems: Vec<String> = nt.group_perm.iter().map(|e| e.name.clone()).collect();
                Some((tname, nt.symmetry.clone(), elems))
            } else {
                None
            }
        });

        if let Some((tname, group_sym, elems)) = align_info {
            let cur_elem = child_alignments
                .get(selected_vec[0] as usize)
                .and_then(|a| a.as_ref())
                .map(|(_, e)| e.as_str())
                .unwrap_or("id");

            let mut clicked_elem: Option<String> = None;
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!("Alignment ({} on `{tname}`):", fmt_sym(&group_sym)))
                        .small()
                        .strong(),
                );
                ui.horizontal_wrapped(|ui| {
                    for ename in &elems {
                        let is_active = cur_elem == ename.as_str();
                        if ui.selectable_label(is_active, ename).clicked() {
                            clicked_elem = Some(ename.clone());
                        }
                    }
                });
            });

            if let Some(ename) = clicked_elem {
                let rt = rule_tile.to_string();
                let bp = resolved_path.to_vec();
                let sv = selected_vec.clone();
                let cnames = child_names.to_vec();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                        set_alignment_for_children(s, &sv, &cnames, group_sym, &ename);
                        return true;
                    }
                    false
                });
            }
        }
    } else {
        ui.label(egui::RichText::new("No child selected (showing all rule blocks & tile-level actions)").small().weak());
    }

    // ── Discovered Scheme / Struct `mut fn` Action Palette ────────────────────
    if !actions.is_empty() {
        let mut clicked_action: Option<DiscoveredAction> = None;
        ui.add_space(4.0);
        egui::CollapsingHeader::new("Quick Actions (+ add to selected)")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for act in actions {
                        if ui.small_button(format!("+ {}", act.display_label())).clicked() {
                            clicked_action = Some(act.clone());
                        }
                    }
                });
            });
        if let Some(act) = clicked_action {
            let rt = rule_tile.to_string();
            let bp = resolved_path.to_vec();
            let sv = selected_vec.clone();
            let cnames = child_names.to_vec();
            let stmt = act.to_stmt();
            outcome = studio.mutate_ast(true, |f| {
                if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                    if sv.is_empty() {
                        s.stmts.push(stmt);
                    } else {
                        append_stmt_for_children(s, &sv, &cnames, stmt);
                    }
                    return true;
                }
                false
            });
        }
    }

    // ── Existing Child Injection Blocks with Live Inline Float Scrubbers ──────
    ui.add_space(4.0);
    ui.label(egui::RichText::new("Active Statements:").strong());

    let mut edit_arg: Option<(Option<usize>, usize, usize, StmtArgEdit, bool)> = None; // (inj_idx_or_tile, stmt_idx, arg_idx, val, push_undo)
    let mut del_stmt: Option<(Option<usize>, usize)> = None;
    let mut del_inj: Option<usize> = None;

    // Tile-level statements (if any)
    if !sub.stmts.is_empty() && selected_vec.is_empty() {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.label(egui::RichText::new("Tile-level (before split)").small().weak());
            for (si, st) in sub.stmts.iter().enumerate() {
                ui_stmt_row(ui, None, si, &st.node, &mut edit_arg, &mut del_stmt);
            }
        });
    }

    for (ii, inj) in sub.child_injections.iter().enumerate() {
        let relevant = selected_vec.is_empty()
            || selected_vec.iter().any(|&ci| {
                selector_matches(
                    &inj.node.selector.node,
                    ci,
                    child_names.get(ci as usize).and_then(|o| o.as_deref()),
                    &child_names,
                )
            });
        if !relevant {
            continue;
        }
        egui::Frame::group(ui.style()).show(ui, |ui| {
            let hdr_resp = ui.horizontal(|ui| {
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(format!("child {}", fmt_selector(&inj.node.selector.node)))
                            .monospace()
                            .strong(),
                    )
                    .sense(egui::Sense::click()),
                )
                .context_menu(|ui| {
                    if ui
                        .button(egui::RichText::new("Delete Child Block").color(Color32::from_rgb(245, 120, 110)))
                        .clicked()
                    {
                        del_inj = Some(ii);
                        ui.close_menu();
                    }
                });
                if let Some(ref al) = inj.node.alignment {
                    if let Expr::GroupElem { group, element } = &al.node {
                        ui.colored_label(
                            Color32::from_rgb(255, 215, 85),
                            egui::RichText::new(format!("align={}.{}", group.node, element.node))
                                .small()
                                .monospace(),
                        );
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("×").on_hover_text("Delete child block").clicked() {
                        del_inj = Some(ii);
                    }
                });
            });
            let _ = hdr_resp;
            for (si, st) in inj.node.stmts.iter().enumerate() {
                ui_stmt_row(ui, Some(ii), si, &st.node, &mut edit_arg, &mut del_stmt);
            }
        });
    }

    // Apply inline float scrub / RGB color picker edits
    if let Some((inj_opt, stmt_idx, arg_idx, val, push_undo)) = edit_arg {
        let rt = rule_tile.to_string();
        let bp = resolved_path.to_vec();
        outcome = studio.mutate_ast(push_undo, |f| {
            if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                let stmts = match inj_opt {
                    None => &mut s.stmts,
                    Some(ii) => match s.child_injections.get_mut(ii) {
                        Some(inj) => &mut inj.node.stmts,
                        None => return false,
                    },
                };
                if let Some(st) = stmts.get_mut(stmt_idx) {
                    if let Stmt::Call { args, .. } = &mut st.node {
                        if let Some(arg) = args.get_mut(arg_idx) {
                            match val {
                                StmtArgEdit::Float(v) => {
                                    arg.node.value.node = Expr::Float((v * 1000.0).round() / 1000.0);
                                }
                                StmtArgEdit::Color([r, g, b]) => {
                                    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
                                    arg.node.value.node = Expr::Rgb(
                                        Box::new(Spanned::new(Expr::Float(r3(r)), DUMMY_SPAN)),
                                        Box::new(Spanned::new(Expr::Float(r3(g)), DUMMY_SPAN)),
                                        Box::new(Spanned::new(Expr::Float(r3(b)), DUMMY_SPAN)),
                                    );
                                }
                            }
                            return true;
                        }
                    }
                }
            }
            false
        });
    }

    if let Some((inj_opt, stmt_idx)) = del_stmt {
        let rt = rule_tile.to_string();
        let bp = resolved_path.to_vec();
        outcome = studio.mutate_ast(true, |f| {
            if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                match inj_opt {
                    None => {
                        if stmt_idx < s.stmts.len() {
                            s.stmts.remove(stmt_idx);
                            return true;
                        }
                    }
                    Some(ii) => {
                        if let Some(inj) = s.child_injections.get_mut(ii) {
                            if stmt_idx < inj.node.stmts.len() {
                                inj.node.stmts.remove(stmt_idx);
                                if inj.node.stmts.is_empty()
                                    && inj.node.alignment.is_none()
                                    && inj.node.tile_override.is_none()
                                {
                                    s.child_injections.remove(ii);
                                }
                                return true;
                            }
                        }
                    }
                }
            }
            false
        });
    }

    if let Some(ii) = del_inj {
        let rt = rule_tile.to_string();
        let bp = resolved_path.to_vec();
        outcome = studio.mutate_ast(true, |f| {
            if let Some(s) = find_substitution_mut(f, &rt, &bp) {
                if ii < s.child_injections.len() {
                    s.child_injections.remove(ii);
                    return true;
                }
            }
            false
        });
    }

    outcome
}

fn ui_stmt_row(
    ui: &mut egui::Ui,
    inj_idx: Option<usize>,
    stmt_idx: usize,
    stmt: &Stmt,
    edit_arg: &mut Option<(Option<usize>, usize, usize, StmtArgEdit, bool)>,
    del_stmt: &mut Option<(Option<usize>, usize)>,
) {
    let row_resp = ui.horizontal_wrapped(|ui| {
        match stmt {
            Stmt::Call { receiver, method, args } => {
                let prefix = match receiver {
                    Some(lv) => format!("{}.{}(", fmt_lvalue(&lv.node), method.0.node),
                    None => format!("{}(", method.0.node),
                };
                ui.add(egui::Label::new(egui::RichText::new(prefix).monospace()).sense(egui::Sense::click()))
                    .context_menu(|ui| {
                        if ui
                            .button(egui::RichText::new("Delete Statement").color(Color32::from_rgb(245, 120, 110)))
                            .clicked()
                        {
                            *del_stmt = Some((inj_idx, stmt_idx));
                            ui.close_menu();
                        }
                    });
                for (ai, arg) in args.iter().enumerate() {
                    if ai > 0 {
                        ui.monospace(",");
                    }
                    if let Some(ref nm) = arg.node.name {
                        ui.monospace(format!("{} =", nm.0.node));
                    }
                    match &arg.node.value.node {
                        Expr::Float(v0) => {
                            let mut v = *v0;
                            let r = ui.add(egui::DragValue::new(&mut v).speed(0.01).fixed_decimals(3));
                            if r.changed() {
                                *edit_arg = Some((
                                    inj_idx,
                                    stmt_idx,
                                    ai,
                                    StmtArgEdit::Float(v),
                                    r.drag_started() || !r.dragged(),
                                ));
                            }
                        }
                        Expr::Rgb(er, eg, eb) => {
                            if let (Expr::Float(r0), Expr::Float(g0), Expr::Float(b0)) =
                                (&er.node, &eg.node, &eb.node)
                            {
                                let mut rgb = [*r0 as f32, *g0 as f32, *b0 as f32];
                                if ui.color_edit_button_rgb(&mut rgb).changed() {
                                    *edit_arg = Some((
                                        inj_idx,
                                        stmt_idx,
                                        ai,
                                        StmtArgEdit::Color([rgb[0] as f64, rgb[1] as f64, rgb[2] as f64]),
                                        true,
                                    ));
                                }
                            } else {
                                ui.monospace("rgb(…)");
                            }
                        }
                        _ => {
                            ui.monospace("…");
                        }
                    }
                }
                ui.monospace(")");
            }
            Stmt::Assign { target, .. } => {
                ui.add(egui::Label::new(egui::RichText::new(format!("{} = …", fmt_lvalue(&target.node))).monospace()).sense(egui::Sense::click()))
                    .context_menu(|ui| {
                        if ui.button(egui::RichText::new("Delete Statement").color(Color32::from_rgb(245, 120, 110))).clicked() {
                            *del_stmt = Some((inj_idx, stmt_idx));
                            ui.close_menu();
                        }
                    });
            }
            Stmt::Let(lb) => {
                ui.add(egui::Label::new(egui::RichText::new(format!("let {} = …", lb.name.0.node)).monospace()).sense(egui::Sense::click()))
                    .context_menu(|ui| {
                        if ui.button(egui::RichText::new("Delete Statement").color(Color32::from_rgb(245, 120, 110))).clicked() {
                            *del_stmt = Some((inj_idx, stmt_idx));
                            ui.close_menu();
                        }
                    });
            }
            Stmt::If { .. } => {
                ui.add(egui::Label::new(egui::RichText::new("if … { … }").monospace()).sense(egui::Sense::click()))
                    .context_menu(|ui| {
                        if ui.button(egui::RichText::new("Delete Statement").color(Color32::from_rgb(245, 120, 110))).clicked() {
                            *del_stmt = Some((inj_idx, stmt_idx));
                            ui.close_menu();
                        }
                    });
            }
        }
        if ui.small_button("×").on_hover_text("Delete statement").clicked() {
            *del_stmt = Some((inj_idx, stmt_idx));
        }
    });
    let _ = row_resp;
}

// ── AST Helpers ───────────────────────────────────────────────────────────────

fn find_pattern(file: &File) -> Option<&PatternDecl> {
    file.items.iter().find_map(|i| match &i.node {
        Item::Pattern(p) => Some(p),
        _ => None,
    })
}

fn find_pattern_mut(file: &mut File) -> Option<&mut PatternDecl> {
    file.items.iter_mut().find_map(|i| match &mut i.node {
        Item::Pattern(p) => Some(p),
        _ => None,
    })
}

fn resolve_substitution<'a>(body: &'a RuleBody, path: &[bool]) -> (Vec<bool>, &'a Substitution) {
    let mut cur = body;
    let mut out_path = Vec::new();
    let mut i = 0;
    loop {
        match cur {
            RuleBody::Substitute(s) => return (out_path, &s.node),
            RuleBody::If { then_branch, else_branch, .. } => {
                let take_then = path.get(i).copied().unwrap_or(true);
                out_path.push(take_then);
                cur = if take_then { &then_branch.node } else { &else_branch.node };
                i += 1;
            }
        }
    }
}

fn find_substitution_mut<'a>(
    file: &'a mut File,
    rule_tile: &str,
    path: &[bool],
) -> Option<&'a mut Substitution> {
    let pat = find_pattern_mut(file)?;
    let rule = pat.rules.iter_mut().find(|r| r.node.tile.0.node == rule_tile)?;
    let mut cur = &mut rule.node.body.node;
    let mut i = 0;
    loop {
        match cur {
            RuleBody::Substitute(s) => return Some(&mut s.node),
            RuleBody::If { then_branch, else_branch, .. } => {
                let take_then = path.get(i).copied().unwrap_or(true);
                cur = if take_then { &mut then_branch.node } else { &mut else_branch.node };
                i += 1;
            }
        }
    }
}

fn make_selector(selected: &[u32], child_names: &[Option<String>]) -> ChildSelector {
    let refs = selected
        .iter()
        .map(|&idx| {
            let cref = match child_names.get(idx as usize).and_then(|o| o.as_ref()) {
                Some(nm) => ChildRef::Name(ChildNameRef(Spanned::new(nm.clone(), DUMMY_SPAN))),
                None => ChildRef::Index(idx),
            };
            Spanned::new(cref, DUMMY_SPAN)
        })
        .collect();
    ChildSelector::List(refs)
}

fn selector_exact_set(sel: &ChildSelector, child_names: &[Option<String>]) -> BTreeSet<u32> {
    let mut set = BTreeSet::new();
    for (ci, cname) in child_names.iter().enumerate() {
        if selector_matches(sel, ci as u32, cname.as_deref(), child_names) {
            set.insert(ci as u32);
        }
    }
    set
}

fn selector_matches(
    sel: &ChildSelector,
    idx: u32,
    cname: Option<&str>,
    all_names: &[Option<String>],
) -> bool {
    let ref_matches = |r: &ChildRef| -> bool {
        match r {
            ChildRef::Index(i) => *i == idx,
            ChildRef::Name(nm) => cname == Some(nm.0.node.as_str()),
        }
    };
    let _ = all_names;
    match sel {
        ChildSelector::All => true,
        ChildSelector::List(list) => list.iter().any(|r| ref_matches(&r.node)),
        ChildSelector::Except(list) => !list.iter().any(|r| ref_matches(&r.node)),
    }
}

fn set_alignment_for_children(
    sub: &mut Substitution,
    selected: &[u32],
    child_names: &[Option<String>],
    group: SymmetryGroup,
    elem: &str,
) {
    let target_set: BTreeSet<u32> = selected.iter().copied().collect();
    let new_align = if elem == "id" {
        None
    } else {
        Some(Spanned::new(
            Expr::GroupElem {
                group: Spanned::new(fmt_sym(&group), DUMMY_SPAN),
                element: Spanned::new(elem.to_string(), DUMMY_SPAN),
            },
            DUMMY_SPAN,
        ))
    };

    // If an exact-match child block already exists, update its alignment in place.
    if let Some(inj) = sub
        .child_injections
        .iter_mut()
        .rev()
        .find(|inj| selector_exact_set(&inj.node.selector.node, child_names) == target_set)
    {
        inj.node.alignment = new_align;
        // If clearing to `id` on an empty block, prune it.
        if inj.node.alignment.is_none() && inj.node.stmts.is_empty() && inj.node.tile_override.is_none() {
            sub.child_injections.retain(|x| {
                !(selector_exact_set(&x.node.selector.node, child_names) == target_set
                    && x.node.alignment.is_none()
                    && x.node.stmts.is_empty()
                    && x.node.tile_override.is_none())
            });
        }
        return;
    }

    // Also clear any broader block's alignment if we're setting back to `id` on all its children,
    // otherwise append a dedicated block (which overrides earlier ones).
    if let Some(al) = new_align {
        sub.child_injections.push(Spanned::new(
            ChildInjection {
                selector: Spanned::new(make_selector(selected, child_names), DUMMY_SPAN),
                stmts: Vec::new(),
                alignment: Some(al),
                tile_override: None,
                warp: None,
            },
            DUMMY_SPAN,
        ));
    } else {
        // Explicit `id` override when an earlier subset block had set an alignment.
        for inj in &mut sub.child_injections {
            let s = selector_exact_set(&inj.node.selector.node, child_names);
            if s.is_subset(&target_set) {
                inj.node.alignment = None;
            }
        }
    }
}

fn append_stmt_for_children(
    sub: &mut Substitution,
    selected: &[u32],
    child_names: &[Option<String>],
    stmt: Spanned<Stmt>,
) {
    let target_set: BTreeSet<u32> = selected.iter().copied().collect();
    if let Some(inj) = sub
        .child_injections
        .iter_mut()
        .rev()
        .find(|inj| selector_exact_set(&inj.node.selector.node, child_names) == target_set)
    {
        inj.node.stmts.push(stmt);
    } else {
        sub.child_injections.push(Spanned::new(
            ChildInjection {
                selector: Spanned::new(make_selector(selected, child_names), DUMMY_SPAN),
                stmts: vec![stmt],
                alignment: None,
                tile_override: None,
                warp: None,
            },
            DUMMY_SPAN,
        ));
    }
}

fn discover_mut_actions(pattern: &PatternDecl, nf: &NormalizedFile) -> Vec<DiscoveredAction> {
    let mut out = Vec::new();

    // 1. Walk `use <Scheme> as <alias>`
    for u in &pattern.uses {
        let alias = u.node.alias.0.node.clone();
        let sname = &u.node.scheme.0.node;
        if let Some(ns) = nf.schemes.get(sname) {
            for m in &ns.methods {
                if m.is_mut {
                    if let Some(args) = default_action_args(&m.params) {
                        out.push(DiscoveredAction {
                            receiver_path: vec![alias.clone()],
                            method_name: m.name.clone(),
                            default_args: args,
                        });
                    }
                }
            }
            for f in &ns.state {
                if let Type::Struct(st_name) = &f.ty {
                    collect_struct_mut_actions(&[alias.clone(), f.name.clone()], st_name, nf, &mut out);
                }
            }
        }
    }

    // 2. Walk top-level `state` struct fields
    if let Some(pi) = &nf.pattern_interface {
        for sv in &pattern.state.node.vars {
            let vname = sv.node.name.0.node.clone();
            if let Some(ty) = &sv.node.ty {
                if let frac_lang::ast::TypeExprKind::Named(st_name) = &ty.node.kind {
                    collect_struct_mut_actions(&[vname], st_name, nf, &mut out);
                }
            }
        }
        let _ = pi;
    }

    out
}

fn collect_struct_mut_actions(
    path: &[String],
    struct_name: &str,
    nf: &NormalizedFile,
    out: &mut Vec<DiscoveredAction>,
) {
    let Some(st) = nf.structs.get(struct_name) else { return };
    for m in &st.methods {
        if m.is_mut {
            if let Some(args) = default_action_args(&m.params) {
                out.push(DiscoveredAction {
                    receiver_path: path.to_vec(),
                    method_name: m.name.clone(),
                    default_args: args,
                });
            }
        }
    }
}

fn default_action_args(params: &[NormalizedField]) -> Option<Vec<(String, ActionArgDefault)>> {
    let mut out = Vec::new();
    for p in params {
        if p.ty == Type::Float {
            let default_v = match p.range {
                Some((lo, hi)) => (lo + hi) * 0.5,
                None => 0.5,
            };
            out.push((p.name.clone(), ActionArgDefault::Float(default_v)));
        } else if p.ty == Type::Color {
            out.push((p.name.clone(), ActionArgDefault::Color([0.85, 0.55, 0.2])));
        } else if !p.has_default {
            return None;
        }
    }
    Some(out)
}

fn compute_alignment_xf(
    nf: &NormalizedFile,
    tile_name: &str,
    elem_name: &str,
    canonical: &[[f64; 2]],
) -> Option<[f64; 6]> {
    let nt = nf.tiles.get(tile_name)?;
    let entry = nt.group_perm.iter().find(|e| e.name == elem_name)?;
    if entry.perm.len() != canonical.len() {
        return None;
    }
    let permuted: Vec<[f64; 2]> = entry.perm.iter().map(|&idx| canonical[idx]).collect();
    let (xf, _) = geom::fit_affine_to_polygon(canonical, &permuted)?;
    Some(xf)
}

fn child_label(idx: u32, names: &[Option<String>]) -> String {
    match names.get(idx as usize).and_then(|o| o.as_deref()) {
        Some(nm) => format!("{nm} (#{idx})"),
        None => format!("#{idx}"),
    }
}

fn fmt_sym(g: &SymmetryGroup) -> String {
    match g {
        SymmetryGroup::Trivial => "trivial".into(),
        SymmetryGroup::Cyclic(n) => format!("c{n}"),
        SymmetryGroup::Dihedral(n) => format!("d{n}"),
    }
}

fn fmt_selector(sel: &ChildSelector) -> String {
    match sel {
        ChildSelector::All => "*".into(),
        ChildSelector::List(l) => l.iter().map(|r| fmt_cref(&r.node)).collect::<Vec<_>>().join(", "),
        ChildSelector::Except(l) => {
            format!("!{}", l.iter().map(|r| fmt_cref(&r.node)).collect::<Vec<_>>().join(", "))
        }
    }
}

fn fmt_cref(r: &ChildRef) -> String {
    match r {
        ChildRef::Name(n) => n.0.node.clone(),
        ChildRef::Index(i) => i.to_string(),
    }
}

fn fmt_lvalue(lv: &LValue) -> String {
    let mut s = lv.base.0.node.clone();
    for f in &lv.fields {
        s.push('.');
        s.push_str(&f.node);
    }
    s
}
