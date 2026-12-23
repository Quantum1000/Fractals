//! Visual Warp & Infinite-Space Peel authoring UI for the Blueprint Studio.
//!
//! Lets users add, switch, tune, promote-to-param, and remove:
//! - Outer `pattern` warps (`perimeter_spiral`, `log_polar`, `circle_square`, `bipolar`, `polar`)
//! - Strictly watertight boundary-fixing interior warps on any selected child (`swirl`, `pinch`, `wave`)
//! - Self-similar infinite-space `peel (dx, dy)` remainders on partitions (including one-click
//!   "Enable Infinite Spiral Peel (Zero Hole)" wrapping!).

use eframe::egui::{self, Color32};
use frac_lang::api::{File, PartitionPreview};
use frac_lang::ast::{
    CallArg, ChildInjection, ChildName, ChildNameRef, ChildRef, ChildSelector, Expr, FieldDecl,
    Item, ParamsBlock, PartitionDecl, PartitionRef, PatternDecl, PeelDecl, Point, RuleBody,
    RuleDecl, Span, Spanned, Substitution, TileDecl, TileRef, TypeExpr, TypeExprKind, VarRef,
    WarpCall,
};

use super::geom_editor::{find_partition_mut, round4, BlueprintSelection};
use super::{DocSyncOutcome, StudioState};

const DUMMY_SPAN: Span = Span { start: 0, end: 0 };

/// Parameter descriptor for a built-in warp preset in the visual editor.
struct WarpParamSpec {
    name: &'static str,
    label: &'static str,
    default: f64,
    min: f64,
    max: f64,
    speed: f64,
}

const ROOT_WARP_KINDS: &[(&str, &str)] = &[
    ("", "None (Flat)"),
    ("log_polar", "Log-Polar Spiral (Conformal, Clipped to Tile)"),
    ("perimeter_spiral", "Perimeter Spiral (Keeps Tile Shape)"),
    ("concentric", "Concentric (Perimeter-Parallel on Any Tile)"),
    ("bipolar", "Bipolar Double-Spiral"),
    ("polar", "Polar Wedge / Annulus"),
];

const INTERIOR_WARP_KINDS: &[(&str, &str)] = &[
    ("", "None"),
    ("swirl", "Swirl (Watertight Vortex)"),
    ("pinch", "Pinch / Bulge (Watertight Lens)"),
    ("wave", "Wave / Ripple (Watertight)"),
];

fn root_warp_params(kind: &str) -> &'static [WarpParamSpec] {
    match kind {
        "log_polar" | "spiral" | "log_polar_square" | "conformal_square_spiral" => &[
            WarpParamSpec { name: "turns", label: "Turns / ring", default: 0.5, min: -3.0, max: 3.0, speed: 0.02 },
            WarpParamSpec { name: "growth", label: "Growth", default: 1.4, min: 0.15, max: 4.5, speed: 0.02 },
            WarpParamSpec { name: "angle_offset", label: "Rotation (rad)", default: 0.0, min: -6.28, max: 6.28, speed: 0.03 },
        ],
        "perimeter_spiral" | "tile_spiral" | "square_spiral" => &[
            WarpParamSpec { name: "turns", label: "Turns / ring", default: 0.5, min: -3.0, max: 3.0, speed: 0.02 },
            WarpParamSpec { name: "growth", label: "Growth", default: 1.2, min: 0.15, max: 4.0, speed: 0.02 },
            WarpParamSpec { name: "roundness", label: "Core roundness", default: 0.5, min: 0.0, max: 1.0, speed: 0.01 },
        ],
        "concentric" | "radial_perimeter" | "circle_square" => &[
            WarpParamSpec { name: "roundness", label: "Core roundness", default: 0.0, min: 0.0, max: 1.0, speed: 0.01 },
            WarpParamSpec { name: "twist", label: "Twist (rad)", default: 0.0, min: -6.28, max: 6.28, speed: 0.03 },
        ],
        "bipolar" => &[
            WarpParamSpec { name: "focus", label: "Focus", default: 1.0, min: 0.25, max: 3.0, speed: 0.02 },
            WarpParamSpec { name: "scale_u", label: "U scale", default: 2.2, min: 0.5, max: 5.0, speed: 0.02 },
            WarpParamSpec { name: "scale_v", label: "V scale", default: 3.14159, min: 0.5, max: 6.28, speed: 0.02 },
            WarpParamSpec { name: "twist", label: "Twist (rad)", default: 0.0, min: -3.14, max: 3.14, speed: 0.02 },
        ],
        "polar" => &[
            WarpParamSpec { name: "r0", label: "Inner r0", default: 0.15, min: 0.0, max: 2.0, speed: 0.01 },
            WarpParamSpec { name: "r1", label: "Outer r1", default: 1.0, min: 0.1, max: 3.0, speed: 0.02 },
            WarpParamSpec { name: "a0", label: "Start angle", default: 0.0, min: -6.28, max: 6.28, speed: 0.03 },
            WarpParamSpec { name: "a1", label: "End angle", default: 6.28318, min: -6.28, max: 6.28318, speed: 0.03 },
        ],
        _ => &[],
    }
}

fn interior_warp_params(kind: &str) -> &'static [WarpParamSpec] {
    match kind {
        "swirl" => &[
            WarpParamSpec { name: "strength", label: "Strength", default: 1.6, min: -6.0, max: 6.0, speed: 0.03 },
            WarpParamSpec { name: "falloff", label: "Falloff", default: 0.55, min: 0.12, max: 1.5, speed: 0.01 },
        ],
        "pinch" | "bulge" | "lens" => &[
            WarpParamSpec { name: "strength", label: "Strength (+bulge / -pinch)", default: 0.8, min: -2.5, max: 2.5, speed: 0.02 },
        ],
        "wave" | "ripple" => &[
            WarpParamSpec { name: "strength", label: "Strength", default: 1.0, min: -4.0, max: 4.0, speed: 0.02 },
            WarpParamSpec { name: "freq", label: "Frequency", default: 1.5, min: 0.5, max: 6.0, speed: 0.05 },
            WarpParamSpec { name: "phase", label: "Phase", default: 0.0, min: -6.28, max: 6.28, speed: 0.03 },
        ],
        _ => &[],
    }
}

fn canonical_kind_key(kind: &str) -> &'static str {
    match kind {
        "log_polar" | "spiral" | "log_polar_square" | "conformal_square_spiral" => "log_polar",
        "perimeter_spiral" | "tile_spiral" | "square_spiral" => "perimeter_spiral",
        "concentric" | "radial_perimeter" | "circle_square" => "concentric",
        "bipolar" => "bipolar",
        "polar" => "polar",
        "swirl" => "swirl",
        "pinch" | "bulge" | "lens" => "pinch",
        "wave" | "ripple" => "wave",
        _ => "",
    }
}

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

fn make_float_expr(v: f64) -> Spanned<Expr> {
    if v < 0.0 {
        Spanned::new(
            Expr::Neg(Box::new(Spanned::new(Expr::Float(round4(-v)), DUMMY_SPAN))),
            DUMMY_SPAN,
        )
    } else {
        Spanned::new(Expr::Float(round4(v)), DUMMY_SPAN)
    }
}

fn expr_as_f64(expr: &Expr) -> Option<f64> {
    match expr {
        Expr::Float(f) => Some(*f),
        Expr::Neg(operand) => expr_as_f64(&operand.node).map(|v| -v),
        _ => None,
    }
}

fn expr_as_var(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Var(v) => Some(v.0.node.as_str()),
        _ => None,
    }
}

fn build_default_warp_call(kind: &str, specs: &[WarpParamSpec]) -> WarpCall {
    let args = specs
        .iter()
        .map(|sp| {
            Spanned::new(
                CallArg {
                    name: Some(VarRef(Spanned::new(sp.name.to_string(), DUMMY_SPAN))),
                    value: make_float_expr(sp.default),
                },
                DUMMY_SPAN,
            )
        })
        .collect();
    WarpCall {
        kind: Spanned::new(kind.to_string(), DUMMY_SPAN),
        args,
    }
}

fn set_warp_arg(w: &mut WarpCall, arg_name: &str, new_expr: Spanned<Expr>) {
    if let Some(existing) = w
        .args
        .iter_mut()
        .find(|a| a.node.name.as_ref().map(|n| n.0.node.as_str()) == Some(arg_name))
    {
        existing.node.value = new_expr;
    } else {
        w.args.push(Spanned::new(
            CallArg {
                name: Some(VarRef(Spanned::new(arg_name.to_string(), DUMMY_SPAN))),
                value: new_expr,
            },
            DUMMY_SPAN,
        ));
    }
}

fn lookup_warp_arg<'a>(w: &'a WarpCall, name: &str, pos: usize) -> Option<&'a Expr> {
    if let Some(a) = w
        .args
        .iter()
        .find(|a| a.node.name.as_ref().map(|n| n.0.node.as_str()) == Some(name))
    {
        return Some(&a.node.value.node);
    }
    let mut idx = 0usize;
    for a in &w.args {
        if a.node.name.is_none() {
            if idx == pos {
                return Some(&a.node.value.node);
            }
            idx += 1;
        }
    }
    None
}

/// Visual Warp & Infinite Peel Inspector section shown in the Blueprint Studio sidebar.
#[allow(clippy::too_many_arguments)]
pub fn ui_warps_and_peels_inspector(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    file: &File,
    tile_list: &[(String, Vec<[f64; 2]>)],
    sel_tile: &str,
    sel_part: &str,
    preview: &PartitionPreview,
) -> Option<DocSyncOutcome> {
    let mut outcome: Option<DocSyncOutcome> = None;

    // 1. Pattern Outer / Root Warp
    if let Some(pattern) = find_pattern(file) {
        let cur_warp = pattern.warp.as_ref().map(|w| &w.node);
        let cur_key = cur_warp.map(|w| canonical_kind_key(&w.kind.node)).unwrap_or("");
        let cur_label = ROOT_WARP_KINDS
            .iter()
            .find(|(k, _)| *k == cur_key)
            .map(|(_, l)| *l)
            .unwrap_or_else(|| cur_warp.map(|w| w.kind.node.as_str()).unwrap_or("None (Flat)"));

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Root Warp:").strong().small());
            egui::ComboBox::from_id_salt("studio_root_warp_kind")
                .width(195.0)
                .selected_text(cur_label)
                .show_ui(ui, |ui| {
                    for &(k, lbl) in ROOT_WARP_KINDS {
                        if ui.selectable_label(cur_key == k, lbl).clicked() {
                            let new_warp = if k.is_empty() {
                                None
                            } else {
                                Some(Spanned::new(
                                    build_default_warp_call(k, root_warp_params(k)),
                                    DUMMY_SPAN,
                                ))
                            };
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(pat) = find_pattern_mut(f) {
                                    pat.warp = new_warp.clone();
                                    return true;
                                }
                                false
                            });
                            studio.geom.camera.pending_fit = Some(super::geom_editor::FitRequest::Focus);
                        }
                    }
                });
        });

        ui.horizontal(|ui| {
            ui.menu_button("⊕ Place Warp Cell into Tile...", |ui| {
                let target_poly: Vec<[f64; 2]> = tile_list
                    .iter()
                    .find(|(n, _)| n == sel_tile)
                    .map(|(_, p)| p.clone())
                    .unwrap_or_else(|| vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]);
                let c = frac_lang::normalizer::geom::interior_point(&target_poly);
                let r_max = target_poly
                    .iter()
                    .map(|&p| frac_lang::normalizer::geom::dist(p, c))
                    .fold(0.5_f64, f64::max);
                // Default to 0.80 * r_max so the user immediately sees live clipping intersections & arc cuts!
                let default_r = (r_max * 0.80).max(0.15);

                for &(kind, label, default_peel) in &[
                    ("log_polar", "Log-Polar Spiral Cell", true),
                    ("concentric", "Concentric (Perimeter-Parallel) Cell", false),
                    ("perimeter_spiral", "Perimeter Spiral Cell", true),
                    ("polar", "Polar Wedge / Annulus Cell", false),
                    ("bipolar", "Bipolar Double-Spiral Cell", false),
                ] {
                    if ui.button(label).clicked() {
                        studio.geom.warp_cell_placement = Some(super::geom_editor::WarpCellPlacementState {
                            warp_kind: kind.to_string(),
                            center: c,
                            radius: default_r,
                            angle_offset: 0.0,
                            turns: 0.5,
                            growth: 1.4,
                            enable_peel: default_peel,
                            dragging_handle: 0,
                        });
                        studio.geom.show_warped = false;
                        studio.geom.camera.pending_fit = Some(super::geom_editor::FitRequest::Focus);
                        ui.close_menu();
                    }
                }
            })
            .response
            .on_hover_text(
                "Place a warp cell into the focused tile: carves curved cuts where it crosses the interior and defines a new warped tile",
            );
            if studio.geom.warp_cell_placement.is_some() {
                if ui.small_button("Cancel").clicked() {
                    studio.geom.warp_cell_placement = None;
                }
            }
        });

        if let Some(rw) = cur_warp {
            let specs = root_warp_params(&rw.kind.node);
            for (pos, sp) in specs.iter().enumerate() {
                let val_expr = lookup_warp_arg(rw, sp.name, pos);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(format!("  {}:", sp.label)).small());
                    if let Some(var_name) = val_expr.and_then(expr_as_var) {
                        ui.monospace(egui::RichText::new(format!("= param `{var_name}`")).small().color(Color32::from_rgb(130, 220, 255)));
                        if ui.small_button("Unlink").on_hover_text("Replace param reference with a direct numeric slider").clicked() {
                            let aname = sp.name.to_string();
                            let def = sp.default;
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(pat) = find_pattern_mut(f) {
                                    if let Some(ref mut w) = pat.warp {
                                        set_warp_arg(&mut w.node, &aname, make_float_expr(def));
                                        return true;
                                    }
                                }
                                false
                            });
                        }
                    } else {
                        let mut v = val_expr.and_then(expr_as_f64).unwrap_or(sp.default);
                        let resp = ui.add(
                            egui::DragValue::new(&mut v)
                                .speed(sp.speed)
                                .range(sp.min..=sp.max)
                                .fixed_decimals(3),
                        );
                        if resp.changed() {
                            let aname = sp.name.to_string();
                            outcome = studio.mutate_ast(false, |f| {
                                if let Some(pat) = find_pattern_mut(f) {
                                    if let Some(ref mut w) = pat.warp {
                                        set_warp_arg(&mut w.node, &aname, make_float_expr(v));
                                        return true;
                                    }
                                }
                                false
                            });
                        }
                        if ui
                            .small_button("Param")
                            .on_hover_text(format!("Promote `{}` to a live pattern param slider", sp.name))
                            .clicked()
                        {
                            let aname = sp.name.to_string();
                            let (lo, hi) = (sp.min, sp.max);
                            outcome = studio.mutate_ast(true, |f| {
                                promote_root_warp_arg_to_param(f, &aname, v, lo, hi)
                            });
                        }
                    }
                });
            }

            // One-click Zero-Hole Infinite Spiral Peel wrapper when root doesn't peel yet!
            let is_spiral = matches!(
                rw.kind.node.as_str(),
                "log_polar"
                    | "spiral"
                    | "log_polar_square"
                    | "conformal_square_spiral"
                    | "perimeter_spiral"
                    | "tile_spiral"
                    | "square_spiral"
            );
            let root_name = pattern.root.0.node.clone();
            let root_has_peel = file.items.iter().any(|item| {
                matches!(&item.node, Item::Partition(p) if p.tile.0.node == root_name && !p.peels.is_empty())
            });
            if is_spiral && !root_has_peel {
                ui.add_space(2.0);
                if ui
                    .button("Make Infinite Spiral (Eliminate Center Hole)")
                    .on_hover_text(
                        "Wraps the root tile in a self-similar infinite `strip.peel` partition (`peel (1.0, 0.0) as core : strip`) going off the right side when unwarped and filling to (0, 0) with zero hole when warped",
                    )
                    .clicked()
                {
                    let mut wrapped = false;
                    outcome = studio.mutate_ast(true, |f| {
                        wrapped = wrap_root_in_infinite_spiral_peel(f);
                        wrapped
                    });
                    if wrapped {
                        studio.geom.camera.pending_fit = Some(super::geom_editor::FitRequest::Focus);
                    }
                }
            }
        }
    }

    // 2. Selected Child Watertight Interior Warp (strictly boundary-fixing: zero gaps!)
    let sel_child_idx = match studio.geom.selection {
        BlueprintSelection::Face(ci) => Some(ci),
        _ => studio.rules.selected_children.iter().next().copied(),
    };
    if let Some(ci) = sel_child_idx {
        if let Some(face) = preview.faces.iter().find(|f| f.index == ci && !f.is_peel) {
            ui.add_space(4.0);
            ui.separator();
            let face_lbl = face
                .name
                .as_deref()
                .map(|n| format!("Child #{ci} ({n})"))
                .unwrap_or_else(|| format!("Child #{ci}"));
            let cur_child_warp = find_child_warp_in_file(
                file,
                sel_tile,
                &studio.rules.branch_path,
                ci,
                face.name.as_deref(),
            );
            let cur_key = cur_child_warp
                .as_ref()
                .map(|w| canonical_kind_key(&w.kind.node))
                .unwrap_or("");
            let cur_label = INTERIOR_WARP_KINDS
                .iter()
                .find(|(k, _)| *k == cur_key)
                .map(|(_, l)| *l)
                .unwrap_or_else(|| cur_child_warp.as_ref().map(|w| w.kind.node.as_str()).unwrap_or("None"));

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(format!("{face_lbl} Warp:")).strong().small());
                egui::ComboBox::from_id_salt("studio_child_warp_kind")
                    .width(175.0)
                    .selected_text(cur_label)
                    .show_ui(ui, |ui| {
                        for &(k, lbl) in INTERIOR_WARP_KINDS {
                            if ui.selectable_label(cur_key == k, lbl).clicked() {
                                let rt = sel_tile.to_string();
                                let bp = studio.rules.branch_path.clone();
                                let cname = face.name.clone();
                                let new_w = if k.is_empty() {
                                    None
                                } else {
                                    Some(Spanned::new(
                                        build_default_warp_call(k, interior_warp_params(k)),
                                        DUMMY_SPAN,
                                    ))
                                };
                                outcome = studio.mutate_ast(true, |f| {
                                    set_child_warp_in_file(f, &rt, &bp, ci, cname.as_deref(), new_w.clone())
                                });
                            }
                        }
                    });
            });
            if let Some(cw) = cur_child_warp {
                ui.label(
                    egui::RichText::new("Boundary-fixing: preserves all parent edges with zero gaps.")
                        .small()
                        .weak(),
                );
                let specs = interior_warp_params(&cw.kind.node);
                for (pos, sp) in specs.iter().enumerate() {
                    let val_expr = lookup_warp_arg(&cw, sp.name, pos);
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("  {}:", sp.label)).small());
                        if let Some(var_name) = val_expr.and_then(expr_as_var) {
                            ui.monospace(egui::RichText::new(format!("= param `{var_name}`")).small().color(Color32::from_rgb(130, 220, 255)));
                        } else {
                            let mut v = val_expr.and_then(expr_as_f64).unwrap_or(sp.default);
                            let resp = ui.add(
                                egui::DragValue::new(&mut v)
                                    .speed(sp.speed)
                                    .range(sp.min..=sp.max)
                                    .fixed_decimals(3),
                            );
                            if resp.changed() {
                                let rt = sel_tile.to_string();
                                let bp = studio.rules.branch_path.clone();
                                let cname = face.name.clone();
                                let aname = sp.name.to_string();
                                outcome = studio.mutate_ast(false, |f| {
                                    update_child_warp_arg_in_file(
                                        f,
                                        &rt,
                                        &bp,
                                        ci,
                                        cname.as_deref(),
                                        &aname,
                                        make_float_expr(v),
                                    )
                                });
                            }
                        }
                    });
                }
            }
        }
    }

    // 3. Infinite-Space Peel Remainders on Active Partition
    if let Some(part_decl) = file.items.iter().find_map(|i| match &i.node {
        Item::Partition(p) if p.tile.0.node == sel_tile && p.name.0.node == sel_part => Some(p),
        _ => None,
    }) {
        ui.add_space(4.0);
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.label(egui::RichText::new(format!("Infinite Peels ({}):", part_decl.peels.len())).strong().small());
            if ui
                .small_button("+ Inward (+1, 0)")
                .on_hover_text("Append `peel (1.0, 0.0) as core` (goes right when unwarped, recurses inward into spiral center when warped)")
                .clicked()
            {
                let tc = sel_tile.to_string();
                let pc = sel_part.to_string();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(p) = find_partition_mut(f, &tc, &pc) {
                        p.peels.push(Spanned::new(
                            PeelDecl {
                                shift: Spanned::new(Point { x: 1.0, y: 0.0 }, DUMMY_SPAN),
                                name: Some(ChildNameRef(Spanned::new("core".into(), DUMMY_SPAN))),
                                tile: Some(TileRef(Spanned::new(tc.clone(), DUMMY_SPAN))),
                            },
                            DUMMY_SPAN,
                        ));
                        return true;
                    }
                    false
                });
            }
            if ui
                .small_button("+ Left (-1, 0)")
                .on_hover_text("Append `peel (-1.0, 0.0) as left` for two-ended bipolar or outward expansion")
                .clicked()
            {
                let tc = sel_tile.to_string();
                let pc = sel_part.to_string();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(p) = find_partition_mut(f, &tc, &pc) {
                        p.peels.push(Spanned::new(
                            PeelDecl {
                                shift: Spanned::new(Point { x: -1.0, y: 0.0 }, DUMMY_SPAN),
                                name: Some(ChildNameRef(Spanned::new("left".into(), DUMMY_SPAN))),
                                tile: Some(TileRef(Spanned::new(tc.clone(), DUMMY_SPAN))),
                            },
                            DUMMY_SPAN,
                        ));
                        return true;
                    }
                    false
                });
            }
        });

        let mut edit_peel: Option<(usize, f64, f64, String)> = None;
        let mut del_peel: Option<usize> = None;
        for (pi, peel) in part_decl.peels.iter().enumerate() {
            let mut dx = peel.node.shift.node.x;
            let mut dy = peel.node.shift.node.y;
            let cur_target = peel
                .node
                .tile
                .as_ref()
                .map(|t| t.0.node.clone())
                .unwrap_or_else(|| sel_tile.to_string());
            let pname = peel
                .node
                .name
                .as_ref()
                .map(|n| n.0.node.as_str())
                .unwrap_or("peel");
            ui.horizontal(|ui| {
                ui.monospace(egui::RichText::new(pname).small());
                let c1 = ui.add(egui::DragValue::new(&mut dx).speed(0.05).prefix("dx:")).changed();
                let c2 = ui.add(egui::DragValue::new(&mut dy).speed(0.05).prefix("dy:")).changed();
                let mut next_t = cur_target.clone();
                egui::ComboBox::from_id_salt(format!("peel_tile_{pi}"))
                    .width(72.0)
                    .selected_text(&next_t)
                    .show_ui(ui, |ui| {
                        for (tname, _) in tile_list {
                            if ui.selectable_label(next_t == *tname, tname).clicked() {
                                next_t = tname.clone();
                            }
                        }
                    });
                if c1 || c2 || next_t != cur_target {
                    edit_peel = Some((pi, dx, dy, next_t));
                }
                if ui.small_button("x").clicked() {
                    del_peel = Some(pi);
                }
            });
        }
        if let Some((pi, dx, dy, target)) = edit_peel {
            let tc = sel_tile.to_string();
            let pc = sel_part.to_string();
            outcome = studio.mutate_ast(false, |f| {
                if let Some(p) = find_partition_mut(f, &tc, &pc) {
                    if let Some(peel) = p.peels.get_mut(pi) {
                        peel.node.shift.node.x = round4(dx);
                        peel.node.shift.node.y = round4(dy);
                        peel.node.tile = Some(TileRef(Spanned::new(target, DUMMY_SPAN)));
                        return true;
                    }
                }
                false
            });
        }
        if let Some(pi) = del_peel {
            let tc = sel_tile.to_string();
            let pc = sel_part.to_string();
            outcome = studio.mutate_ast(true, |f| {
                if let Some(p) = find_partition_mut(f, &tc, &pc) {
                    if pi < p.peels.len() {
                        p.peels.remove(pi);
                        return true;
                    }
                }
                false
            });
        }
    }

    outcome
}

fn promote_root_warp_arg_to_param(file: &mut File, arg_name: &str, value: f64, lo: f64, hi: f64) -> bool {
    let Some(pat) = find_pattern_mut(file) else { return false };
    let params = pat.params.get_or_insert_with(|| {
        Spanned::new(ParamsBlock { params: Vec::new() }, DUMMY_SPAN)
    });
    let mut param_name = arg_name.to_string();
    let mut suffix = 2u32;
    while params.node.params.iter().any(|p| p.node.name.0.node == param_name) {
        param_name = format!("{arg_name}_{suffix}");
        suffix += 1;
    }
    params.node.params.push(Spanned::new(
        FieldDecl {
            name: VarRef(Spanned::new(param_name.clone(), DUMMY_SPAN)),
            ty: Some(Spanned::new(
                TypeExpr {
                    kind: TypeExprKind::Float { range: Some((lo, hi)) },
                    nullable: false,
                },
                DUMMY_SPAN,
            )),
            default: Some(make_float_expr(value)),
        },
        DUMMY_SPAN,
    ));
    if let Some(ref mut w) = pat.warp {
        set_warp_arg(
            &mut w.node,
            arg_name,
            Spanned::new(Expr::Var(VarRef(Spanned::new(param_name, DUMMY_SPAN))), DUMMY_SPAN),
        );
        true
    } else {
        false
    }
}

/// Wrap the current root tile `old_root` in an infinite inward `strip.peel` tile/partition/rule
/// (`child 0 = band : old_root`, `peel (-1.0, 0.0) as core : strip`) so spirals have ZERO center hole!
fn wrap_root_in_infinite_spiral_peel(file: &mut File) -> bool {
    let Some(old_root) = find_pattern(file).map(|p| p.root.0.node.clone()) else {
        return false;
    };
    let Some(old_canonical) = file.items.iter().find_map(|i| match &i.node {
        Item::Tile(t) if t.name.0.node == old_root => Some((t.sides.node, t.canonical.clone())),
        _ => None,
    }) else {
        return false;
    };

    // Choose unique wrapper tile name (`strip`, `strip2`, ...)
    let mut strip_name = "strip".to_string();
    let mut n = 2u32;
    while file
        .items
        .iter()
        .any(|i| matches!(&i.node, Item::Tile(t) if t.name.0.node == strip_name))
    {
        strip_name = format!("strip{n}");
        n += 1;
    }

    let strip_tile = Spanned::new(
        Item::Tile(TileDecl {
            name: TileRef(Spanned::new(strip_name.clone(), DUMMY_SPAN)),
            sides: Spanned::new(old_canonical.0, DUMMY_SPAN),
            canonical: old_canonical.1,
            canonical_exprs: Vec::new(),
            edge_curves: Vec::new(),
            circle: None,
            warp: None,
            symmetry: None,
        }),
        DUMMY_SPAN,
    );

    let strip_part = Spanned::new(
        Item::Partition(PartitionDecl {
            tile: TileRef(Spanned::new(strip_name.clone(), DUMMY_SPAN)),
            tile_is_class: false,
            name: PartitionRef(Spanned::new("peel".into(), DUMMY_SPAN)),
            vertices: Vec::new(),
            guides: Vec::new(),
            cuts: Vec::new(),
            child_names: vec![Spanned::new(
                ChildName {
                    index: Spanned::new(0, DUMMY_SPAN),
                    name: Some(ChildNameRef(Spanned::new("band".into(), DUMMY_SPAN))),
                    tile_override: Some(TileRef(Spanned::new(old_root.clone(), DUMMY_SPAN))),
                },
                DUMMY_SPAN,
            )],
            peels: vec![Spanned::new(
                PeelDecl {
                    shift: Spanned::new(Point { x: 1.0, y: 0.0 }, DUMMY_SPAN),
                    name: Some(ChildNameRef(Spanned::new("core".into(), DUMMY_SPAN))),
                    tile: Some(TileRef(Spanned::new(strip_name.clone(), DUMMY_SPAN))),
                },
                DUMMY_SPAN,
            )],
        }),
        DUMMY_SPAN,
    );

    // Insert tile & partition before `pattern`
    let insert_pos = file
        .items
        .iter()
        .position(|i| matches!(i.node, Item::Pattern(_)))
        .unwrap_or(file.items.len());
    file.items.insert(insert_pos, strip_part);
    file.items.insert(insert_pos, strip_tile);

    if let Some(pat) = find_pattern_mut(file) {
        pat.root.0.node = strip_name.clone();
        let rule = Spanned::new(
            RuleDecl {
                tile: TileRef(Spanned::new(strip_name.clone(), DUMMY_SPAN)),
                tile_is_class: false,
                body: Spanned::new(
                    RuleBody::Substitute(Spanned::new(
                        Substitution {
                            tile: TileRef(Spanned::new(strip_name, DUMMY_SPAN)),
                            partition: PartitionRef(Spanned::new("peel".into(), DUMMY_SPAN)),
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
        );
        pat.rules.insert(0, rule);
        return true;
    }
    false
}

fn resolve_sub<'a>(body: &'a RuleBody, branch_path: &[bool]) -> Option<&'a Substitution> {
    let mut cur = body;
    for &take_then in branch_path {
        match cur {
            RuleBody::If { then_branch, else_branch, .. } => {
                cur = if take_then { &then_branch.node } else { &else_branch.node };
            }
            RuleBody::Substitute(s) => return Some(&s.node),
        }
    }
    loop {
        match cur {
            RuleBody::Substitute(s) => return Some(&s.node),
            RuleBody::If { then_branch, .. } => cur = &then_branch.node,
        }
    }
}

fn resolve_sub_mut<'a>(body: &'a mut RuleBody, branch_path: &[bool]) -> Option<&'a mut Substitution> {
    let mut cur = body;
    for &take_then in branch_path {
        match cur {
            RuleBody::If { then_branch, else_branch, .. } => {
                cur = if take_then { &mut then_branch.node } else { &mut else_branch.node };
            }
            RuleBody::Substitute(s) => return Some(&mut s.node),
        }
    }
    loop {
        match cur {
            RuleBody::Substitute(s) => return Some(&mut s.node),
            RuleBody::If { then_branch, .. } => cur = &mut then_branch.node,
        }
    }
}

fn selector_matches_child(sel: &ChildSelector, ci: u32, cname: Option<&str>) -> bool {
    match sel {
        ChildSelector::All => true,
        ChildSelector::List(refs) => refs.iter().any(|r| match &r.node {
            ChildRef::Index(i) => *i == ci,
            ChildRef::Name(n) => cname == Some(n.0.node.as_str()),
        }),
        ChildSelector::Except(refs) => !refs.iter().any(|r| match &r.node {
            ChildRef::Index(i) => *i == ci,
            ChildRef::Name(n) => cname == Some(n.0.node.as_str()),
        }),
    }
}

fn find_child_warp_in_file(
    file: &File,
    rule_tile: &str,
    branch_path: &[bool],
    ci: u32,
    cname: Option<&str>,
) -> Option<WarpCall> {
    let pat = find_pattern(file)?;
    let rule = pat.rules.iter().find(|r| r.node.tile.0.node == rule_tile)?;
    let sub = resolve_sub(&rule.node.body.node, branch_path)?;
    // Last matching injection wins
    let mut found = None;
    for inj in &sub.child_injections {
        if selector_matches_child(&inj.node.selector.node, ci, cname) {
            if let Some(ref w) = inj.node.warp {
                found = Some(w.node.clone());
            }
        }
    }
    found
}

fn ensure_single_child_injection<'a>(
    sub: &'a mut Substitution,
    ci: u32,
    cname: Option<&str>,
) -> &'a mut ChildInjection {
    if let Some(pos) = sub.child_injections.iter().position(|inj| {
        matches!(&inj.node.selector.node, ChildSelector::List(refs) if refs.len() == 1 && selector_matches_child(&inj.node.selector.node, ci, cname))
    }) {
        return &mut sub.child_injections[pos].node;
    }
    let cref = match cname {
        Some(nm) => ChildRef::Name(ChildNameRef(Spanned::new(nm.to_string(), DUMMY_SPAN))),
        None => ChildRef::Index(ci),
    };
    sub.child_injections.push(Spanned::new(
        ChildInjection {
            selector: Spanned::new(ChildSelector::List(vec![Spanned::new(cref, DUMMY_SPAN)]), DUMMY_SPAN),
            stmts: Vec::new(),
            alignment: None,
            tile_override: None,
            warp: None,
        },
        DUMMY_SPAN,
    ));
    &mut sub.child_injections.last_mut().unwrap().node
}

fn set_child_warp_in_file(
    file: &mut File,
    rule_tile: &str,
    branch_path: &[bool],
    ci: u32,
    cname: Option<&str>,
    new_warp: Option<Spanned<WarpCall>>,
) -> bool {
    let Some(pat) = find_pattern_mut(file) else { return false };
    let Some(rule) = pat.rules.iter_mut().find(|r| r.node.tile.0.node == rule_tile) else {
        return false;
    };
    let Some(sub) = resolve_sub_mut(&mut rule.node.body.node, branch_path) else {
        return false;
    };
    if new_warp.is_none() {
        let mut changed = false;
        for inj in &mut sub.child_injections {
            if selector_matches_child(&inj.node.selector.node, ci, cname) && inj.node.warp.is_some() {
                inj.node.warp = None;
                changed = true;
            }
        }
        return changed;
    }
    let inj = ensure_single_child_injection(sub, ci, cname);
    inj.warp = new_warp;
    true
}

fn update_child_warp_arg_in_file(
    file: &mut File,
    rule_tile: &str,
    branch_path: &[bool],
    ci: u32,
    cname: Option<&str>,
    arg_name: &str,
    val: Spanned<Expr>,
) -> bool {
    let Some(pat) = find_pattern_mut(file) else { return false };
    let Some(rule) = pat.rules.iter_mut().find(|r| r.node.tile.0.node == rule_tile) else {
        return false;
    };
    let Some(sub) = resolve_sub_mut(&mut rule.node.body.node, branch_path) else {
        return false;
    };
    for inj in sub.child_injections.iter_mut().rev() {
        if selector_matches_child(&inj.node.selector.node, ci, cname) {
            if let Some(ref mut w) = inj.node.warp {
                set_warp_arg(&mut w.node, arg_name, val);
                return true;
            }
        }
    }
    false
}

/// Reference to a vertex created or reused during `WarpCellClipPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipPtRef {
    /// Existing canonical corner `v{idx}` of the parent tile.
    Corner(usize),
    /// Index into `WarpCellClipPlan::boundary_hits`.
    BoundaryHit(usize),
    /// Index into `WarpCellClipPlan::interior_pts`.
    Interior(usize),
}

/// Planned clipping geometry when placing a circular warp cell `(center, radius)` inside a tile `T`:
/// exact intersection points on `∂T` + curved `arc` cuts strictly inside `T` (never duplicating `∂T`).
#[derive(Clone, Debug)]
pub struct WarpCellClipPlan {
    /// `(edge_idx, edge_t, pos, existing_corner_idx)` for intersections with `∂T`.
    pub boundary_hits: Vec<(usize, f64, [f64; 2], Option<usize>)>,
    /// Interior points inside `T` (arc split points or 4 circle points for strictly-interior disks).
    pub interior_pts: Vec<[f64; 2]>,
    /// Planned cuts `(from, to, bulge)` lying strictly inside `T`.
    pub cuts: Vec<(ClipPtRef, ClipPtRef, f64)>,
    /// `true` when the entire circular cell sits strictly inside `T` (4 quarter-circle arcs + 2 bridge cuts).
    pub strictly_interior: bool,
    /// `true` when the cell completely encloses every vertex of `T` (no cuts required).
    pub encloses_tile: bool,
}

impl WarpCellClipPlan {
    pub fn resolve_pt(&self, r: ClipPtRef, parent_poly: &[[f64; 2]]) -> [f64; 2] {
        match r {
            ClipPtRef::Corner(i) => parent_poly[i],
            ClipPtRef::BoundaryHit(i) => self.boundary_hits[i].2,
            ClipPtRef::Interior(i) => self.interior_pts[i],
        }
    }
}

fn min_dist_to_poly_edges(pt: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    let mut best_sq = f64::INFINITY;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let abx = b[0] - a[0];
        let aby = b[1] - a[1];
        let lsq = abx * abx + aby * aby;
        let t = if lsq > 1e-18 {
            (((pt[0] - a[0]) * abx + (pt[1] - a[1]) * aby) / lsq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dx = pt[0] - (a[0] + t * abx);
        let dy = pt[1] - (a[1] + t * aby);
        best_sq = best_sq.min(dx * dx + dy * dy);
    }
    best_sq.sqrt()
}

/// Ray intersection from `origin` along unit `dir` (`t > 0`) with polygon `poly`.
/// Returns `(edge_idx, edge_t, hit_pos, existing_corner_if_close)`.
fn ray_hit_poly_edge(
    origin: [f64; 2],
    dir: [f64; 2],
    poly: &[[f64; 2]],
) -> Option<(usize, f64, [f64; 2], Option<usize>)> {
    let n = poly.len();
    let mut best: Option<(f64, usize, f64, [f64; 2], Option<usize>)> = None;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let abx = b[0] - a[0];
        let aby = b[1] - a[1];
        let denom = dir[0] * aby - dir[1] * abx;
        if denom.abs() < 1e-12 {
            continue;
        }
        let qx = a[0] - origin[0];
        let qy = a[1] - origin[1];
        let t_ray = (qx * aby - qy * abx) / denom;
        let s_edge = (qx * dir[1] - qy * dir[0]) / denom;
        if t_ray > 1e-6 && s_edge >= -1e-5 && s_edge <= 1.0 + 1e-5 {
            let s = s_edge.clamp(0.0, 1.0);
            let corner = if s <= 1e-3 {
                Some(i)
            } else if s >= 1.0 - 1e-3 {
                Some((i + 1) % n)
            } else {
                None
            };
            let pos = if let Some(ci) = corner {
                poly[ci]
            } else {
                [a[0] + s * abx, a[1] + s * aby]
            };
            if best.as_ref().map_or(true, |b| t_ray < b.0) {
                best = Some((t_ray, i, s, pos, corner));
            }
        }
    }
    best.map(|(_, ei, s, pos, c)| (ei, s, pos, c))
}

/// Compute exact clipping intersections and interior curved `arc` cuts for placing a circular
/// warp cell `(center, radius)` into polygon `parent_poly`.
pub fn compute_warp_cell_clip_preview(
    parent_poly: &[[f64; 2]],
    center: [f64; 2],
    radius: f64,
    angle_offset: f64,
) -> WarpCellClipPlan {
    use frac_lang::normalizer::geom;
    let n = parent_poly.len();
    let r = radius.abs().max(1e-3);
    if n < 3 {
        return WarpCellClipPlan {
            boundary_hits: Vec::new(),
            interior_pts: Vec::new(),
            cuts: Vec::new(),
            strictly_interior: false,
            encloses_tile: true,
        };
    }

    // 1. Completely encloses tile?
    if parent_poly.iter().all(|&v| geom::dist(v, center) <= r + 1e-4) {
        return WarpCellClipPlan {
            boundary_hits: Vec::new(),
            interior_pts: Vec::new(),
            cuts: Vec::new(),
            strictly_interior: false,
            encloses_tile: true,
        };
    }

    // 2. Intersect circle (center, r) with every edge of parent_poly
    let mut raw_hits: Vec<(usize, f64, [f64; 2], Option<usize>, f64)> = Vec::new();
    for i in 0..n {
        let a = parent_poly[i];
        let b = parent_poly[(i + 1) % n];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let fx = a[0] - center[0];
        let fy = a[1] - center[1];
        let qa = dx * dx + dy * dy;
        if qa < 1e-16 {
            continue;
        }
        let qb = 2.0 * (fx * dx + fy * dy);
        let qc = fx * fx + fy * fy - r * r;
        let disc = qb * qb - 4.0 * qa * qc;
        if disc <= 1e-11 {
            continue;
        }
        let sq = disc.sqrt();
        for t_raw in [(-qb - sq) / (2.0 * qa), (-qb + sq) / (2.0 * qa)] {
            if t_raw >= -1e-4 && t_raw <= 1.0 + 1e-4 {
                let t = t_raw.clamp(0.0, 1.0);
                let corner = if t <= 1e-3 {
                    Some(i)
                } else if t >= 1.0 - 1e-3 {
                    Some((i + 1) % n)
                } else {
                    None
                };
                let pos = if let Some(ci) = corner {
                    parent_poly[ci]
                } else {
                    [a[0] + t * dx, a[1] + t * dy]
                };
                let ang = (pos[1] - center[1]).atan2(pos[0] - center[0]);
                // Deduplicate hits within 1e-3 (preferring existing corners)
                if let Some(existing) = raw_hits.iter_mut().find(|h| geom::dist(h.2, pos) < 1e-3) {
                    if existing.3.is_none() && corner.is_some() {
                        *existing = (i, t, pos, corner, ang);
                    }
                } else {
                    raw_hits.push((i, t, pos, corner, ang));
                }
            }
        }
    }

    // Sort hits CCW by polar angle around `center`
    raw_hits.sort_by(|a, b| a.4.partial_cmp(&b.4).unwrap_or(std::cmp::Ordering::Equal));

    // Case A: Circle crosses ∂T at >= 2 distinct points -> extract exact interior arc cuts!
    if raw_hits.len() >= 2 {
        let mut boundary_hits = Vec::new();
        let mut hit_refs = Vec::with_capacity(raw_hits.len());
        let mut hit_angs = Vec::with_capacity(raw_hits.len());
        for (ei, t, pos, corner, ang) in raw_hits {
            let rref = if let Some(ci) = corner {
                ClipPtRef::Corner(ci)
            } else {
                let idx = boundary_hits.len();
                boundary_hits.push((ei, t, pos, None));
                ClipPtRef::BoundaryHit(idx)
            };
            hit_refs.push(rref);
            hit_angs.push(ang);
        }

        let mut interior_pts = Vec::new();
        let mut cuts = Vec::new();
        let m = hit_refs.len();
        for k in 0..m {
            let k_next = (k + 1) % m;
            let a0 = hit_angs[k];
            let dtheta = (hit_angs[k_next] - a0).rem_euclid(std::f64::consts::TAU);
            if dtheta < 1e-3 || dtheta > std::f64::consts::TAU - 1e-3 {
                continue;
            }
            let mid_ang = a0 + 0.5 * dtheta;
            let mid_pt = [center[0] + r * mid_ang.cos(), center[1] + r * mid_ang.sin()];
            if super::geom_editor::point_in_poly_2d(mid_pt, parent_poly)
                && min_dist_to_poly_edges(mid_pt, parent_poly) > 1e-4
            {
                // Subdivide any long arc (> 135 deg) so every emitted arc stays cleanly <= 135 deg
                let pieces = if dtheta > 2.35 {
                    (dtheta / 1.57).ceil() as usize
                } else {
                    1
                };
                let sub_dtheta = dtheta / pieces as f64;
                let bulge = (sub_dtheta / 4.0).tan();
                let mut prev_ref = hit_refs[k];
                for p in 1..pieces {
                    let ang = a0 + sub_dtheta * p as f64;
                    let pt = [center[0] + r * ang.cos(), center[1] + r * ang.sin()];
                    let i_idx = interior_pts.len();
                    interior_pts.push(pt);
                    cuts.push((prev_ref, ClipPtRef::Interior(i_idx), bulge));
                    prev_ref = ClipPtRef::Interior(i_idx);
                }
                cuts.push((prev_ref, hit_refs[k_next], bulge));
            }
        }

        if !cuts.is_empty() {
            return WarpCellClipPlan {
                boundary_hits,
                interior_pts,
                cuts,
                strictly_interior: false,
                encloses_tile: false,
            };
        }
    }

    // Case B: Strictly interior disk (center + all 4 cardinal points inside T)
    let q_bulge = 2.0_f64.sqrt() - 1.0;
    let cardinals: Vec<[f64; 2]> = (0..4)
        .map(|k| {
            let ang = angle_offset + (k as f64) * std::f64::consts::FRAC_PI_2;
            [center[0] + r * ang.cos(), center[1] + r * ang.sin()]
        })
        .collect();
    if super::geom_editor::point_in_poly_2d(center, parent_poly)
        && cardinals
            .iter()
            .all(|&p| super::geom_editor::point_in_poly_2d(p, parent_poly) && min_dist_to_poly_edges(p, parent_poly) > 1e-4)
    {
        let mut boundary_hits = Vec::new();
        let mut cuts = vec![
            (ClipPtRef::Interior(0), ClipPtRef::Interior(1), q_bulge),
            (ClipPtRef::Interior(1), ClipPtRef::Interior(2), q_bulge),
            (ClipPtRef::Interior(2), ClipPtRef::Interior(3), q_bulge),
            (ClipPtRef::Interior(3), ClipPtRef::Interior(0), q_bulge),
        ];
        // Add 2 radial bridge cuts from opposite cardinal points P0 and P2 out to ∂T so planar
        // DCEL face extraction cleanly yields 1 circular cell + 2 simply-connected spandrels!
        for k in [0usize, 2usize] {
            let ang = angle_offset + (k as f64) * std::f64::consts::FRAC_PI_2;
            let dir = [ang.cos(), ang.sin()];
            if let Some((ei, s, pos, corner)) = ray_hit_poly_edge(cardinals[k], dir, parent_poly) {
                let b_ref = if let Some(ci) = corner {
                    ClipPtRef::Corner(ci)
                } else {
                    let idx = boundary_hits.len();
                    boundary_hits.push((ei, s, pos, None));
                    ClipPtRef::BoundaryHit(idx)
                };
                cuts.push((ClipPtRef::Interior(k), b_ref, 0.0));
            }
        }
        return WarpCellClipPlan {
            boundary_hits,
            interior_pts: cardinals,
            cuts,
            strictly_interior: true,
            encloses_tile: false,
        };
    }

    WarpCellClipPlan {
        boundary_hits: Vec::new(),
        interior_pts: Vec::new(),
        cuts: Vec::new(),
        strictly_interior: false,
        encloses_tile: false,
    }
}

/// Convert `CurveEdge`s of a previewed face into `TileEdgeCurve` declarations for a new `TileDecl`.
fn curve_edges_to_tile_decls(edges: &[frac_lang::api::CurveEdge]) -> Vec<Spanned<frac_lang::ast::TileEdgeCurve>> {
    let mut out = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        match *e {
            frac_lang::api::CurveEdge::Line { .. } => {}
            frac_lang::api::CurveEdge::Arc { bulge, .. } if bulge.abs() > 1e-6 => {
                out.push(Spanned::new(
                    frac_lang::ast::TileEdgeCurve {
                        edge_index: Spanned::new(i as u32, DUMMY_SPAN),
                        curve: frac_lang::ast::EdgeCurve::Arc {
                            bulge: round4(bulge),
                            bulge_expr: None,
                        },
                    },
                    DUMMY_SPAN,
                ));
            }
            frac_lang::api::CurveEdge::Bezier { c1, c2, .. } => {
                out.push(Spanned::new(
                    frac_lang::ast::TileEdgeCurve {
                        edge_index: Spanned::new(i as u32, DUMMY_SPAN),
                        curve: frac_lang::ast::EdgeCurve::Bezier {
                            c1: Point { x: round4(c1[0]), y: round4(c1[1]) },
                            c2: Point { x: round4(c2[0]), y: round4(c2[1]) },
                            c1_expr: None,
                            c2_expr: None,
                        },
                    },
                    DUMMY_SPAN,
                ));
            }
            _ => {}
        }
    }
    out
}

/// Carve a placed warp cell into `sel_tile.sel_part`, automatically inserting boundary intersection
/// vertices + interior curved `arc` cuts, defining a new warped tile matching the exact clipped cell
/// geometry, deduplicating/binding any negative-space spandrel faces, and adding starter partitions/rules!
///
/// Returns `Some(new_warped_tile_name)` on success.
pub fn commit_warp_cell_placement_to_file(
    file: &mut File,
    sel_tile: &str,
    sel_part: &str,
    p: &super::geom_editor::WarpCellPlacementState,
) -> Option<String> {
    use frac_lang::api::preview_partition;
    use frac_lang::ast::{
        Cut, EdgeCurve, GeomPoint, GeomVertRef, PartitionVertex, TileCircle, VertexKind, VertexRef,
    };
    use frac_lang::normalizer::geom;

    let tile_list = super::geom_editor::collect_tiles(file);
    let (_, parent_poly) = tile_list.iter().find(|(n, _)| n == sel_tile)?.clone();
    let plan = compute_warp_cell_clip_preview(&parent_poly, p.center, p.radius, p.angle_offset);

    // 1. Insert planned vertices & curved cuts into `sel_tile.sel_part`
    if !plan.cuts.is_empty() {
        let part = find_partition_mut(file, sel_tile, sel_part)?;
        let n_sides = parent_poly.len();

        let mut bhit_names: Vec<String> = Vec::with_capacity(plan.boundary_hits.len());
        for &(ei, t, pos, _) in &plan.boundary_hits {
            let vname = super::geom_editor::next_vertex_name(part, "wc");
            let t_clamped = round4(t.clamp(0.005, 0.995));
            let expr = Some(GeomPoint::Lerp {
                a: Box::new(GeomPoint::Ref(GeomVertRef::Local(format!("v{ei}")))),
                b: Box::new(GeomPoint::Ref(GeomVertRef::Local(format!("v{}", (ei + 1) % n_sides)))),
                t: Box::new(frac_lang::ast::GeomScalar::Number(t_clamped)),
            });
            part.vertices.push(Spanned::new(
                PartitionVertex {
                    kind: VertexKind::Edge,
                    name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                    pos: Spanned::new(Point { x: round4(pos[0]), y: round4(pos[1]) }, DUMMY_SPAN),
                    expr,
                },
                DUMMY_SPAN,
            ));
            bhit_names.push(vname);
        }

        let mut int_names: Vec<String> = Vec::with_capacity(plan.interior_pts.len());
        for &pos in &plan.interior_pts {
            let vname = super::geom_editor::next_vertex_name(part, "wi");
            part.vertices.push(Spanned::new(
                PartitionVertex {
                    kind: VertexKind::Interior,
                    name: VertexRef(Spanned::new(vname.clone(), DUMMY_SPAN)),
                    pos: Spanned::new(Point { x: round4(pos[0]), y: round4(pos[1]) }, DUMMY_SPAN),
                    expr: None,
                },
                DUMMY_SPAN,
            ));
            int_names.push(vname);
        }

        let name_of = |r: ClipPtRef| -> String {
            match r {
                ClipPtRef::Corner(i) => format!("v{i}"),
                ClipPtRef::BoundaryHit(i) => bhit_names[i].clone(),
                ClipPtRef::Interior(i) => int_names[i].clone(),
            }
        };

        for &(ra, rb, bulge) in &plan.cuts {
            let curve = if bulge.abs() > 1e-6 {
                EdgeCurve::Arc { bulge: round4(bulge), bulge_expr: None }
            } else {
                EdgeCurve::Line
            };
            part.cuts.push(Spanned::new(
                Cut {
                    from: VertexRef(Spanned::new(name_of(ra), DUMMY_SPAN)),
                    to: VertexRef(Spanned::new(name_of(rb), DUMMY_SPAN)),
                    curve,
                },
                DUMMY_SPAN,
            ));
        }
    }

    // 2. Preview updated partition to discover all newly carved faces (cell + spandrels!)
    let tile_list_now = super::geom_editor::collect_tiles(file);
    let part_snapshot = super::geom_editor::find_partition(file, sel_tile, sel_part)?.clone();
    let preview = preview_partition(&part_snapshot, &parent_poly, &tile_list_now);
    if preview.faces.is_empty() {
        return None;
    }

    // Locate the carved warp-cell face (contains `p.center`, else closest face interior within radius)
    let cell_face_idx = preview
        .faces
        .iter()
        .filter(|f| !f.is_peel)
        .find(|f| super::geom_editor::point_in_poly_2d(p.center, &f.polygon))
        .or_else(|| {
            preview
                .faces
                .iter()
                .filter(|f| !f.is_peel)
                .min_by(|a, b| {
                    let da = geom::dist(geom::interior_point(&a.polygon), p.center);
                    let db = geom::dist(geom::interior_point(&b.polygon), p.center);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
        })?
        .index;

    let cell_face = preview.faces.iter().find(|f| f.index == cell_face_idx)?.clone();

    // 3. Build the warp call attached directly to the new cell tile
    let effective_kind = if p.warp_kind == "log_polar" && !plan.strictly_interior {
        // On a partial/clipped sub-tile, `perimeter_spiral` with high core roundness conforms
        // watertightly to the exact clipped straight+arc edges with conformal spiral rings inside!
        "perimeter_spiral"
    } else {
        p.warp_kind.as_str()
    };
    let mut w_args: Vec<Spanned<CallArg>> = Vec::new();
    let push_arg = |args: &mut Vec<Spanned<CallArg>>, name: &str, val: f64| {
        args.push(Spanned::new(
            CallArg {
                name: Some(VarRef(Spanned::new(name.to_string(), DUMMY_SPAN))),
                value: make_float_expr(val),
            },
            DUMMY_SPAN,
        ));
    };
    match effective_kind {
        "log_polar" => {
            push_arg(&mut w_args, "turns", p.turns);
            push_arg(&mut w_args, "growth", p.growth.abs().max(0.15));
            push_arg(&mut w_args, "angle_offset", p.angle_offset);
        }
        "perimeter_spiral" => {
            push_arg(&mut w_args, "turns", p.turns);
            push_arg(&mut w_args, "growth", p.growth.abs().max(0.15));
            push_arg(
                &mut w_args,
                "roundness",
                if p.warp_kind == "log_polar" { 0.85 } else { 0.5 },
            );
            push_arg(&mut w_args, "angle_offset", p.angle_offset);
        }
        "concentric" => {
            push_arg(&mut w_args, "roundness", 0.0);
            push_arg(&mut w_args, "twist", p.angle_offset);
            push_arg(&mut w_args, "cx", p.center[0]);
            push_arg(&mut w_args, "cy", p.center[1]);
        }
        "polar" => {
            push_arg(&mut w_args, "r0", (p.radius * 0.15).max(0.02));
            push_arg(&mut w_args, "r1", p.radius.max(0.05));
            push_arg(&mut w_args, "a0", p.angle_offset);
            push_arg(&mut w_args, "a1", p.angle_offset + std::f64::consts::TAU);
            push_arg(&mut w_args, "cx", p.center[0]);
            push_arg(&mut w_args, "cy", p.center[1]);
        }
        "bipolar" => {
            push_arg(&mut w_args, "focus", (p.radius * 0.7).max(0.1));
            push_arg(&mut w_args, "scale_u", p.growth.abs().clamp(0.8, 4.0));
            push_arg(&mut w_args, "scale_v", 2.65);
            push_arg(&mut w_args, "twist", p.angle_offset.clamp(-1.2, 1.2));
            push_arg(&mut w_args, "cx", p.center[0]);
            push_arg(&mut w_args, "cy", p.center[1]);
        }
        _ => {}
    }
    let warp_call = Spanned::new(
        WarpCall {
            kind: Spanned::new(effective_kind.to_string(), DUMMY_SPAN),
            args: w_args,
        },
        DUMMY_SPAN,
    );

    // 4. Create the new warped tile matching the exact clipped cell face!
    let base_name = format!("{}_cell", p.warp_kind);
    let new_tile_name = super::geom_editor::next_unique_tile_name(&tile_list_now, &base_name);
    let cell_circle = if plan.strictly_interior {
        Some(Spanned::new(
            TileCircle {
                center: Point { x: round4(p.center[0]), y: round4(p.center[1]) },
                radius: round4(p.radius),
            },
            DUMMY_SPAN,
        ))
    } else {
        None
    };
    let cell_edge_curves = curve_edges_to_tile_decls(&cell_face.edge_curves);
    let cell_tile_decl = Spanned::new(
        Item::Tile(TileDecl {
            name: TileRef(Spanned::new(new_tile_name.clone(), DUMMY_SPAN)),
            sides: Spanned::new(cell_face.polygon.len() as u32, DUMMY_SPAN),
            canonical: cell_face
                .polygon
                .iter()
                .map(|&[x, y]| Spanned::new(Point { x: round4(x), y: round4(y) }, DUMMY_SPAN))
                .collect(),
            canonical_exprs: Vec::new(),
            edge_curves: cell_edge_curves,
            circle: cell_circle,
            warp: Some(warp_call),
            symmetry: None,
        }),
        DUMMY_SPAN,
    );

    let t_ins = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Tile(_)))
        .map(|i| i + 1)
        .unwrap_or(0);
    file.items.insert(t_ins, cell_tile_decl);

    // 5. Ensure a unit quad helper tile exists for the warped cell's internal `(u, v)` chart!
    let existing_tiles_after = super::geom_editor::collect_tiles(file);
    let unit_quad_name = existing_tiles_after
        .iter()
        .find(|(_, pts)| {
            pts.len() == 4
                && geom::fit_affine_to_polygon(pts, &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]).is_some()
        })
        .map(|(n, _)| n.clone())
        .unwrap_or_else(|| {
            let qname = super::geom_editor::next_unique_tile_name(&existing_tiles_after, "chart_sq");
            let ins = file
                .items
                .iter()
                .rposition(|i| matches!(i.node, Item::Tile(_)))
                .map(|i| i + 1)
                .unwrap_or(0);
            file.items.insert(
                ins,
                Spanned::new(
                    Item::Tile(TileDecl {
                        name: TileRef(Spanned::new(qname.clone(), DUMMY_SPAN)),
                        sides: Spanned::new(4, DUMMY_SPAN),
                        canonical: vec![
                            Spanned::new(Point { x: 0.0, y: 0.0 }, DUMMY_SPAN),
                            Spanned::new(Point { x: 1.0, y: 0.0 }, DUMMY_SPAN),
                            Spanned::new(Point { x: 1.0, y: 1.0 }, DUMMY_SPAN),
                            Spanned::new(Point { x: 0.0, y: 1.0 }, DUMMY_SPAN),
                        ],
                        canonical_exprs: Vec::new(),
                        edge_curves: Vec::new(),
                        circle: None,
                        warp: None,
                        symmetry: None,
                    }),
                    DUMMY_SPAN,
                ),
            );
            qname
        });

    // 6. Create starter partition for `new_tile_name` (`peel` if enabled, else single chart cell)
    let new_part_name = if p.enable_peel { "peel".to_string() } else { "chart".to_string() };
    let new_part_decl = Spanned::new(
        Item::Partition(PartitionDecl {
            tile: TileRef(Spanned::new(new_tile_name.clone(), DUMMY_SPAN)),
            tile_is_class: false,
            name: PartitionRef(Spanned::new(new_part_name.clone(), DUMMY_SPAN)),
            vertices: Vec::new(),
            guides: Vec::new(),
            cuts: Vec::new(),
            child_names: vec![Spanned::new(
                ChildName {
                    index: Spanned::new(0, DUMMY_SPAN),
                    name: Some(ChildNameRef(Spanned::new(
                        if p.enable_peel { "band".into() } else { "cell".into() },
                        DUMMY_SPAN,
                    ))),
                    tile_override: Some(TileRef(Spanned::new(unit_quad_name.clone(), DUMMY_SPAN))),
                },
                DUMMY_SPAN,
            )],
            peels: if p.enable_peel {
                vec![Spanned::new(
                    PeelDecl {
                        shift: Spanned::new(Point { x: 1.0, y: 0.0 }, DUMMY_SPAN),
                        name: Some(ChildNameRef(Spanned::new("core".into(), DUMMY_SPAN))),
                        tile: Some(TileRef(Spanned::new(new_tile_name.clone(), DUMMY_SPAN))),
                    },
                    DUMMY_SPAN,
                )]
            } else {
                Vec::new()
            },
        }),
        DUMMY_SPAN,
    );
    let p_ins = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Partition(_)))
        .map(|i| i + 1)
        .unwrap_or(file.items.len());
    file.items.insert(p_ins, new_part_decl);

    // 7. Auto-create deduplicated negative-space spandrel tile(s) for any remaining unmatched faces
    //    so the carved partition immediately normalizes & compiles with ZERO `NoTileMatch` errors!
    let mut created_spandrels: Vec<(String, Vec<[f64; 2]>)> = Vec::new();
    let mut face_bindings: Vec<(u32, Option<String>, String)> = Vec::new();
    face_bindings.push((cell_face_idx, Some(new_tile_name.clone()), new_tile_name.clone()));

    for face in &preview.faces {
        if face.is_peel || face.index == cell_face_idx {
            continue;
        }
        if let Some(ref existing_match) = face.matched_tile {
            face_bindings.push((face.index, face.name.clone(), existing_match.clone()));
            continue;
        }
        // Reuse an already-created congruent spandrel tile (e.g. all 4 identical corners share 1 tile!)
        let reused = created_spandrels
            .iter()
            .find(|(_, pts)| {
                pts.len() == face.polygon.len()
                    && geom::fit_affine_to_polygon(pts, &face.polygon).is_some()
            })
            .map(|(n, _)| n.clone());
        let spandrel_name = if let Some(rn) = reused {
            rn
        } else {
            let cur_tiles = super::geom_editor::collect_tiles(file);
            let sname = super::geom_editor::next_unique_tile_name(
                &cur_tiles,
                &format!("{new_tile_name}_rem"),
            );
            let s_curves = curve_edges_to_tile_decls(&face.edge_curves);
            let ins = file
                .items
                .iter()
                .rposition(|i| matches!(i.node, Item::Tile(_)))
                .map(|i| i + 1)
                .unwrap_or(0);
            file.items.insert(
                ins,
                Spanned::new(
                    Item::Tile(TileDecl {
                        name: TileRef(Spanned::new(sname.clone(), DUMMY_SPAN)),
                        sides: Spanned::new(face.polygon.len() as u32, DUMMY_SPAN),
                        canonical: face
                            .polygon
                            .iter()
                            .map(|&[x, y]| Spanned::new(Point { x: round4(x), y: round4(y) }, DUMMY_SPAN))
                            .collect(),
                        canonical_exprs: Vec::new(),
                        edge_curves: s_curves,
                        circle: None,
                        warp: None,
                        symmetry: None,
                    }),
                    DUMMY_SPAN,
                ),
            );
            // Every tile must have at least one partition so normalization & Studio editing work out of the box
            let sp_ins = file
                .items
                .iter()
                .rposition(|i| matches!(i.node, Item::Partition(_)))
                .map(|i| i + 1)
                .unwrap_or(file.items.len());
            file.items.insert(
                sp_ins,
                Spanned::new(
                    Item::Partition(PartitionDecl {
                        tile: TileRef(Spanned::new(sname.clone(), DUMMY_SPAN)),
                        tile_is_class: false,
                        name: PartitionRef(Spanned::new("base".into(), DUMMY_SPAN)),
                        vertices: Vec::new(),
                        guides: Vec::new(),
                        cuts: Vec::new(),
                        child_names: Vec::new(),
                        peels: Vec::new(),
                    }),
                    DUMMY_SPAN,
                ),
            );
            created_spandrels.push((sname.clone(), face.polygon.clone()));
            sname
        };
        face_bindings.push((face.index, None, spandrel_name));
    }

    // 8. Write all child bindings cleanly into `sel_tile.sel_part`
    if let Some(part) = find_partition_mut(file, sel_tile, sel_part) {
        part.child_names.clear();
        for (idx, cname, tname) in face_bindings {
            part.child_names.push(Spanned::new(
                ChildName {
                    index: Spanned::new(idx, DUMMY_SPAN),
                    name: cname.map(|n| ChildNameRef(Spanned::new(n, DUMMY_SPAN))),
                    tile_override: Some(TileRef(Spanned::new(tname, DUMMY_SPAN))),
                },
                DUMMY_SPAN,
            ));
        }
    }

    // 9. Wire starter rule for `new_tile_name` (and ensure `sel_tile` has a rule pointing to `sel_part`)
    if let Some(pat) = find_pattern_mut(file) {
        if !pat.rules.iter().any(|r| r.node.tile.0.node == new_tile_name) {
            pat.rules.push(Spanned::new(
                RuleDecl {
                    tile: TileRef(Spanned::new(new_tile_name.clone(), DUMMY_SPAN)),
                    tile_is_class: false,
                    body: Spanned::new(
                        RuleBody::Substitute(Spanned::new(
                            Substitution {
                                tile: TileRef(Spanned::new(new_tile_name.clone(), DUMMY_SPAN)),
                                partition: PartitionRef(Spanned::new(new_part_name, DUMMY_SPAN)),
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
        }
        if !pat.rules.iter().any(|r| r.node.tile.0.node == sel_tile) {
            pat.rules.push(Spanned::new(
                RuleDecl {
                    tile: TileRef(Spanned::new(sel_tile.to_string(), DUMMY_SPAN)),
                    tile_is_class: false,
                    body: Spanned::new(
                        RuleBody::Substitute(Spanned::new(
                            Substitution {
                                tile: TileRef(Spanned::new(sel_tile.to_string(), DUMMY_SPAN)),
                                partition: PartitionRef(Spanned::new(sel_part.to_string(), DUMMY_SPAN)),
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
        }
    }

    Some(new_tile_name)
}

/// Commit an interactive `WarpCellPlacementState` into the currently focused tile's partition:
/// carves clipping cuts where the cell doesn't overlap `∂T` and defines a new warped tile!
pub fn apply_warp_cell_placement(
    studio: &mut StudioState,
    p: &super::geom_editor::WarpCellPlacementState,
) -> Option<DocSyncOutcome> {
    let (sel_tile, sel_part) = studio.geom.selected_partition.clone();
    let p_clone = p.clone();
    let outcome = studio.mutate_ast(true, |f| {
        commit_warp_cell_placement_to_file(f, &sel_tile, &sel_part, &p_clone).is_some()
    });
    studio.geom.show_warped = true;
    studio.geom.camera.pending_fit = Some(super::geom_editor::FitRequest::Focus);
    outcome
}
