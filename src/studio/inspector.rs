//! Click-to-Inspect Fractal Debugger (overlay + ancestry & state panel)
//! and Live `.frac` Code Editor tab.

use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use frac_lang::api::{CompiledProgram, PickedTile, SlotVal};

use super::geom_editor::GeomSubMode;
use super::{offset_to_line_col, DocSyncOutcome, StudioMainView, StudioState, StudioTab};

pub struct InspectorState {
    /// When enabled, left-clicking the live fractal viewport inspects that tile.
    /// (Shift+Click on the viewport always inspects even when this is off.)
    pub inspect_mode: bool,
    pub show_ancestry_overlay: bool,
    pub picked: Option<PickedTile>,
    /// Index into `picked.ancestry` currently highlighted & inspected.
    pub selected_depth: Option<usize>,
}

impl Default for InspectorState {
    fn default() -> Self {
        Self {
            inspect_mode: false,
            show_ancestry_overlay: true,
            picked: None,
            selected_depth: None,
        }
    }
}

/// Draw the picked leaf + ancestor chain polygons directly over the live GPU fractal viewport.
pub fn draw_inspector_overlay(
    painter: &egui::Painter,
    rect: Rect,
    world_center: [f64; 2],
    ppw: f64,
    inspector: &InspectorState,
) {
    let Some(picked) = &inspector.picked else { return };

    let to_screen = |w: [f64; 2]| -> Pos2 {
        Pos2::new(
            (rect.center().x as f64 + (w[0] - world_center[0]) * ppw) as f32,
            (rect.center().y as f64 + (w[1] - world_center[1]) * ppw) as f32,
        )
    };

    let leaf_idx = picked.ancestry.len().saturating_sub(1);
    let sel_idx = inspector.selected_depth.unwrap_or(leaf_idx).min(leaf_idx);

    if inspector.show_ancestry_overlay {
        for (i, step) in picked.ancestry.iter().enumerate() {
            if step.world_polygon.len() < 3 {
                continue;
            }
            let pts: Vec<Pos2> = step.world_polygon.iter().map(|&p| to_screen(p)).collect();
            let stroke = if i == sel_idx && i == leaf_idx {
                Stroke::new(2.2, Color32::from_rgb(80, 240, 255))
            } else if i == sel_idx {
                Stroke::new(2.2, Color32::from_rgb(255, 200, 75))
            } else if i == leaf_idx {
                Stroke::new(1.8, Color32::from_rgb(80, 240, 255))
            } else {
                let frac = (i as f32 + 1.0) / (picked.ancestry.len() as f32 + 1.0);
                let alpha = (35.0 + frac * 75.0) as u8;
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, alpha))
            };
            for j in 0..pts.len() {
                painter.line_segment([pts[j], pts[(j + 1) % pts.len()]], stroke);
            }
        }
    } else if let Some(step) = picked.ancestry.get(sel_idx) {
        let pts: Vec<Pos2> = step.world_polygon.iter().map(|&p| to_screen(p)).collect();
        for j in 0..pts.len() {
            painter.line_segment(
                [pts[j], pts[(j + 1) % pts.len()]],
                Stroke::new(2.2, Color32::from_rgb(80, 240, 255)),
            );
        }
    }

    // Small crosshair at the exact picked world point
    let sp = to_screen(picked.world_pt);
    if rect.contains(sp) {
        let c = Color32::from_rgb(80, 240, 255);
        painter.line_segment([sp - Vec2::new(6.0, 0.0), sp + Vec2::new(6.0, 0.0)], Stroke::new(1.4, c));
        painter.line_segment([sp - Vec2::new(0.0, 6.0), sp + Vec2::new(0.0, 6.0)], Stroke::new(1.4, c));
    }
}

/// Render the Click-to-Inspect Debugger tab.
pub fn ui_inspector_tab(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    prog: Option<&CompiledProgram>,
) {
    ui.horizontal(|ui| {
        ui.checkbox(&mut studio.inspector.inspect_mode, "Click-to-Inspect");
        ui.checkbox(&mut studio.inspector.show_ancestry_overlay, "Ancestry Overlay");
        if studio.inspector.picked.is_some() && ui.small_button("Clear").clicked() {
            studio.inspector.picked = None;
            studio.inspector.selected_depth = None;
        }
    });
    ui.label(
        egui::RichText::new("Tip: Shift+Click anywhere on the fractal to inspect a tile anytime.")
            .small()
            .weak(),
    );
    ui.separator();

    let Some(picked) = studio.inspector.picked.clone() else {
        ui.vertical_centered(|ui| {
            ui.add_space(24.0);
            ui.label("Click any tile in the fractal viewport to inspect its ancestry, transforms, and state.");
        });
        return;
    };

    let leaf_idx = picked.ancestry.len().saturating_sub(1);
    let sel_idx = studio.inspector.selected_depth.unwrap_or(leaf_idx).min(leaf_idx);

    // Leaf RGBA + hit summary
    egui::Frame::group(ui.style()).show(ui, |ui| {
        let r = (picked.rgba[0].clamp(0.0, 1.0) * 255.0).round() as u8;
        let g = (picked.rgba[1].clamp(0.0, 1.0) * 255.0).round() as u8;
        let b = (picked.rgba[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        let a = (picked.rgba[3].clamp(0.0, 1.0) * 255.0).round() as u8;

        ui.horizontal(|ui| {
            let (swatch_rect, _) = ui.allocate_exact_size(Vec2::new(22.0, 22.0), egui::Sense::hover());
            ui.painter().rect_filled(swatch_rect, 4.0, Color32::from_rgba_unmultiplied(r, g, b, a));
            ui.painter().rect_stroke(swatch_rect, 4.0, Stroke::new(1.0, Color32::from_gray(140)), egui::StrokeKind::Inside);
            ui.vertical(|ui| {
                ui.monospace(format!(
                    "RGBA ({:.3}, {:.3}, {:.3}, {:.3})",
                    picked.rgba[0], picked.rgba[1], picked.rgba[2], picked.rgba[3]
                ));
                ui.monospace(
                    egui::RichText::new(format!(
                        "world=({:.4}, {:.4})  local=({:.3}, {:.3})",
                        picked.world_pt[0], picked.world_pt[1], picked.local_uv[0], picked.local_uv[1]
                    ))
                    .small(),
                );
            });
        });
    });

    ui.add_space(4.0);
    ui.label(egui::RichText::new(format!("Ancestry ({} levels):", picked.ancestry.len())).strong());

    egui::ScrollArea::vertical()
        .id_salt("inspector_ancestry_scroll")
        .max_height(210.0)
        .show(ui, |ui| {
            for (i, step) in picked.ancestry.iter().enumerate() {
                let is_sel = i == sel_idx;
                let indent = "  ".repeat(i.min(8));
                let child_part = match (step.child_index, &step.child_name) {
                    (Some(ci), Some(nm)) => format!("child {ci} ({nm}) -> "),
                    (Some(ci), None) => format!("child {ci} -> "),
                    (None, _) => "root -> ".into(),
                };
                let align_part = step
                    .alignment
                    .as_deref()
                    .map(|a| format!(" [{a}]"))
                    .unwrap_or_default();
                let line = format!("{indent}d{}: {child_part}{}{align_part}", step.depth, step.tile_name);
                let row_resp = ui.selectable_label(is_sel, egui::RichText::new(line).monospace().small());
                if row_resp.clicked() {
                    studio.inspector.selected_depth = Some(i);
                }
                row_resp.context_menu(|ui| {
                    ui.label(egui::RichText::new(format!("Depth {} — `{}`", step.depth, step.tile_name)).strong().small());
                    ui.separator();
                    if ui.button(format!("Edit Tile Shape `{}`", step.tile_name)).clicked() {
                        studio.geom.selected_tile = step.tile_name.clone();
                        studio.geom.sub_mode = GeomSubMode::TileShape;
                        studio.geom.edit_tile_shape = true;
                        studio.main_view = StudioMainView::Blueprint;
                        studio.tab = StudioTab::Design;
                        ui.close_menu();
                    }
                    if let Some(ref fp) = step.from_partition {
                        if let Some((pt, pp)) = fp.split_once('.') {
                            if ui.button(format!("Edit Partition & Rule `{fp}`")).clicked() {
                                studio.geom.focus_partition(pt.to_string(), pp.to_string(), true);
                                studio.geom.edit_tile_shape = false;
                                studio.rules.selected_rule_tile = pt.to_string();
                                studio.main_view = StudioMainView::Blueprint;
                                studio.tab = StudioTab::Design;
                                ui.close_menu();
                            }
                        }
                    }
                    if ui.button(format!("Edit Rule for `{}`", step.tile_name)).clicked() {
                        studio.rules.selected_rule_tile = step.tile_name.clone();
                        if let Some(ref f) = studio.parsed_file {
                            if let Some(pp) = super::context_tree::default_partition_for_tile(f, &step.tile_name) {
                                studio.geom.focus_partition(step.tile_name.clone(), pp, true);
                            }
                        }
                        studio.geom.edit_tile_shape = false;
                        studio.main_view = StudioMainView::Blueprint;
                        studio.tab = StudioTab::Design;
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Clear Inspection").clicked() {
                        studio.inspector.picked = None;
                        studio.inspector.selected_depth = None;
                        ui.close_menu();
                    }
                });
            }
        });

    if let Some(step) = picked.ancestry.get(sel_idx) {
        ui.add_space(4.0);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.label(
                egui::RichText::new(format!("Depth {} — `{}`", step.depth, step.tile_name)).strong(),
            );
            if let Some(ref fp) = step.from_partition {
                ui.monospace(egui::RichText::new(format!("from: {fp}")).small());
            }
            ui.monospace(
                egui::RichText::new(format!(
                    "thickness={:.5}  area_scale={:.5}",
                    step.min_thickness, step.area_scale
                ))
                .small(),
            );

            ui.separator();
            ui.label(egui::RichText::new("State Slots:").small().strong());
            if let Some(prog) = prog {
                if prog.slots.is_empty() {
                    ui.label(egui::RichText::new("(no per-tile state)").small().weak());
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt("inspector_slots_scroll")
                        .max_height(180.0)
                        .show(ui, |ui| {
                            egui::Grid::new("inspector_slots_grid")
                                .num_columns(2)
                                .striped(true)
                                .spacing([10.0, 2.0])
                                .show(ui, |ui| {
                                    for slot in &prog.slots {
                                        let val = step.slots.get(slot.id);
                                        ui.monospace(egui::RichText::new(&slot.path).small());
                                        if let Some(v) = val {
                                            ui_slot_val(ui, v, &prog.group_elem_names);
                                        } else {
                                            ui.monospace(egui::RichText::new("none").small().weak());
                                        }
                                        ui.end_row();
                                    }
                                });
                        });
                }
            }
        });
    }
}

fn ui_slot_val(ui: &mut egui::Ui, val: &SlotVal, group_elems: &[String]) {
    match val {
        SlotVal::None => {
            ui.monospace(egui::RichText::new("none").small().weak());
        }
        SlotVal::Float(f) => {
            ui.monospace(egui::RichText::new(format!("{f:.5}")).small());
        }
        SlotVal::Bool(b) => {
            ui.monospace(egui::RichText::new(b.to_string()).small());
        }
        SlotVal::Vec2(v) => {
            ui.monospace(egui::RichText::new(format!("({:.4}, {:.4})", v[0], v[1])).small());
        }
        SlotVal::Vec3(v) => {
            ui.monospace(egui::RichText::new(format!("({:.3}, {:.3}, {:.3})", v[0], v[1], v[2])).small());
        }
        SlotVal::Vec4(v) => {
            ui.monospace(
                egui::RichText::new(format!("({:.3}, {:.3}, {:.3}, {:.3})", v[0], v[1], v[2], v[3])).small(),
            );
        }
        SlotVal::Color(c) => {
            ui.horizontal(|ui| {
                let (r, _) = ui.allocate_exact_size(Vec2::new(11.0, 11.0), egui::Sense::hover());
                let col = Color32::from_rgba_unmultiplied(
                    (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                    (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                    (c[2].clamp(0.0, 1.0) * 255.0) as u8,
                    (c[3].clamp(0.0, 1.0) * 255.0) as u8,
                );
                ui.painter().rect_filled(r, 2.0, col);
                ui.monospace(
                    egui::RichText::new(format!("({:.2}, {:.2}, {:.2}, {:.2})", c[0], c[1], c[2], c[3])).small(),
                );
            });
        }
        SlotVal::GroupElem(id) => {
            let name = group_elems.get(*id as usize).map(|s| s.as_str()).unwrap_or("?");
            ui.monospace(egui::RichText::new(name).small());
        }
        SlotVal::Perm { len, elems } => {
            let s: Vec<String> = elems[..(*len as usize)].iter().map(|e| e.to_string()).collect();
            ui.monospace(egui::RichText::new(format!("[{}]", s.join(","))).small());
        }
        SlotVal::List(items) => {
            ui.monospace(egui::RichText::new(format!("list[{}]", items.len())).small());
        }
    }
}

/// Requested save action from the Code tab toolbar.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CodeSaveAction {
    None,
    Save,
    SaveAs,
}

/// Render the Live `.frac` Code Editor tab.
/// Returns `(Option<DocSyncOutcome>, CodeSaveAction)`.
pub fn ui_code_tab(ui: &mut egui::Ui, studio: &mut StudioState) -> (Option<DocSyncOutcome>, CodeSaveAction) {
    let mut outcome: Option<DocSyncOutcome> = None;
    let mut save_action = CodeSaveAction::None;

    ui.horizontal(|ui| {
        if ui.small_button("Format").clicked() {
            outcome = studio.format_source();
        }
        if ui.add_enabled(studio.can_undo(), egui::Button::new("Undo").small()).clicked() {
            outcome = studio.undo();
        }
        if ui.add_enabled(studio.can_redo(), egui::Button::new("Redo").small()).clicked() {
            outcome = studio.redo();
        }
        let save_lbl = if studio.dirty { "Save*" } else { "Save" };
        if ui.small_button(save_lbl).on_hover_text("Save (Ctrl+S)").clicked() {
            save_action = CodeSaveAction::Save;
        }
        if ui.small_button("Save As...").on_hover_text("Save to a new .frac file (Ctrl+Shift+S)").clicked() {
            save_action = CodeSaveAction::SaveAs;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let err_count = studio.parse_errors.len() + studio.norm_errors.len();
            if err_count == 0 {
                ui.colored_label(Color32::from_rgb(100, 210, 130), egui::RichText::new("OK").small().monospace());
            } else {
                ui.colored_label(
                    Color32::LIGHT_RED,
                    egui::RichText::new(format!("{err_count} err")).small().monospace(),
                );
            }
        });
    });

    ui.separator();

    let diag_h = if studio.parse_errors.is_empty() && studio.norm_errors.is_empty() {
        0.0
    } else {
        115.0
    };
    let editor_h = (ui.available_height() - diag_h - 8.0).max(160.0);

    let mut draft = studio.source.clone();
    egui::ScrollArea::vertical()
        .id_salt("code_editor_scroll")
        .max_height(editor_h)
        .show(ui, |ui| {
            let resp = ui.add(
                egui::TextEdit::multiline(&mut draft)
                    .code_editor()
                    .desired_width(f32::INFINITY)
                    .desired_rows(26),
            );
            if resp.changed() {
                outcome = Some(studio.apply_source_edit(draft, true));
            }
        });

    if !studio.parse_errors.is_empty() || !studio.norm_errors.is_empty() {
        ui.separator();
        egui::ScrollArea::vertical()
            .id_salt("code_diag_scroll")
            .max_height(100.0)
            .show(ui, |ui| {
                for pe in &studio.parse_errors {
                    let (line, col) = offset_to_line_col(&studio.source, pe.span.start);
                    ui.colored_label(
                        Color32::LIGHT_RED,
                        egui::RichText::new(format!("L{line}:{col} parse: {}", pe.message)).small().monospace(),
                    );
                }
                for ne in &studio.norm_errors {
                    ui.colored_label(
                        Color32::from_rgb(245, 165, 95),
                        egui::RichText::new(ne.to_string()).small().monospace(),
                    );
                }
            });
    }

    (outcome, save_action)
}
