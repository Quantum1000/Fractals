//! Full-window Unified Partition & Tile Shape Blueprint Canvas (Milestone 1).
//!
//! Renders the focused partition together with multi-level local context
//! (`up_depth` parent/sibling partitions and `down_depth` child/grandchild
//! partitions), supports persistent pan & zoom, unified in-place Tile Shape
//! editing (with vertex pinning & basis framing), selectable cuts, and
//! keyboard navigation up/down the partition tree.

use std::collections::HashMap;

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, Vec2};
use frac_lang::api::{
    compute_blueprint_warp_context, eval_root_warp_op, evaluate_shaded_preview,
    evaluate_shaded_preview_warped, preview_partition, tessellate_warped_polygon,
    trace_child_path_slots, triangulate_polygon, CompiledProgram, CurveEdge, File, SlotVal,
    WarpChain,
};
use frac_lang::ast::{Cut, PartitionVertex, Point, Spanned, VertexKind, VertexRef};
use frac_lang::normalizer::geom;

use super::constructions::{
    add_edge_point_expr, add_guide_line, commit_tile_stamp, compute_regular_ngon_from_edge,
    compute_stamp_polygon, construct_angle_bisector, construct_circle_circle,
    construct_circle_line, construct_cut_intersection, construct_foot_line,
    construct_line_intersection, construct_midpoint, construct_parallel_line,
    construct_rotated_point, convert_cut_to_guide, convert_guide_to_cut, divide_boundary_edge,
    preview_angle_bisector_hit, preview_circle_circle_hits, preview_circle_line_hits,
    preview_line_intersection, preview_parallel_hit, preview_rotated_point, smart_ratio_scalar,
    ConstructOutput,
};
use super::context_tree::{
    build_local_context, default_partition_for_tile, effective_child_transform, invert_affine,
    ContextNode, FocusFrame,
};
use super::geom_editor::{
    add_tile_with_default_partition, align_tile_edge_to_unit_x, apply_tile_corner_move,
    capture_edge_vertex_params, collect_partitions, collect_tiles, compute_perpendicular_cut_drag,
    create_tile_from_face, default_name_for_sides, dist_to_boundary_px, draw_grid,
    draw_orientation_glyph_styled, draw_polygon, duplicate_partition, ensure_rule_for_tile,
    face_fill_color,
    finalize_draft_tile_polygon, find_boundary_edge_idx, find_nearest_guide,
    find_nearest_named_vertex, find_nearest_vertex, find_partition, find_partition_mut,
    find_tile_mut, has_rule_for_tile, insert_tile_vertex_after, insert_tile_vertex_on_nearest_edge,
    next_unique_tile_name, next_vertex_name, normalize_tile_to_unit_box, point_in_poly_2d,
    project_onto_boundary, rename_partition_vertex, rotate_tile_v0, round4, run_delete_partition,
    sanitize_ident, snap_edge_vertex_to_ratio, snap_point, split_cut_into_n, split_cut_midpoint,
    update_child_binding, BlueprintSelection, CanvasView, CutDragState, FitRequest, NavTransition,
    PartitionContextTarget, PartitionTool, SketchPtRef, SketchTool, SnapMode, TileCornerDragState,
    TILE_PRESETS,
};
use super::{DocSyncOutcome, StudioMainView, StudioState, StudioTab};

const DUMMY_SPAN: frac_lang::ast::Span = frac_lang::ast::Span { start: 0, end: 0 };

/// Dedicated egui focus ID for the Blueprint Canvas so `Tab`, `Arrow` keys, and `Escape`
/// are locked to Blueprint navigation instead of cycling UI widget focus boxes.
pub fn blueprint_focus_id() -> egui::Id {
    egui::Id::new("blueprint_canvas_focus")
}

/// Render the full-window Unified Blueprint Canvas inside the main `CentralPanel`.
pub fn ui_blueprint_canvas(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    program: Option<&CompiledProgram>,
    uniform_values: &[SlotVal],
) -> Option<DocSyncOutcome> {
    let Some(file_snapshot) = studio.parsed_file.clone() else {
        ui.centered_and_justified(|ui| {
            ui.colored_label(
                Color32::LIGHT_RED,
                "Fix parse errors in the Code tab to use the Blueprint Studio.",
            );
        });
        return None;
    };

    let tile_list = collect_tiles(&file_snapshot);
    let part_list = collect_partitions(&file_snapshot);
    studio.geom.ensure_valid_selections(&file_snapshot, &tile_list, &part_list);

    let sel_key = studio.geom.selected_partition.clone();
    if studio.geom.sketch_new_tile_mode || find_partition(&file_snapshot, &sel_key.0, &sel_key.1).is_none() {
        return ui_blank_tile_sketch_canvas(ui, studio, &tile_list);
    }
    let Some(part_decl) = find_partition(&file_snapshot, &sel_key.0, &sel_key.1) else {
        return None;
    };
    let Some((_, parent_poly)) = tile_list.iter().find(|(n, _)| n == &sel_key.0) else {
        ui.centered_and_justified(|ui| {
            ui.colored_label(Color32::LIGHT_RED, format!("Parent tile '{}' not found.", sel_key.0));
        });
        return None;
    };

    let mut outcome: Option<DocSyncOutcome> = None;

    // Build multi-partition local context (up + down)
    let local_ctx = build_local_context(
        &file_snapshot,
        studio.normalized.as_ref(),
        &tile_list,
        &sel_key.0,
        &sel_key.1,
        &studio.geom.focus_stack,
        studio.geom.parent_choice_idx,
        studio.geom.up_depth,
        studio.geom.down_depth,
        studio.geom.canonical_frame,
    );
    let preview = preview_partition(part_decl, parent_poly, &tile_list);

    // Compute exact composed WarpChain for the focused tile/partition and its children.
    let bp_warp_ctx = program.map(|prog| {
        let stack_ids: Vec<u32> = studio.geom.focus_stack.iter().map(|f| f.child_idx).collect();
        compute_blueprint_warp_context(prog, uniform_values, &sel_key.0, &sel_key.1, &stack_ids)
    });
    let has_any_warp = bp_warp_ctx.as_ref().map_or(false, |c| c.has_any_warp)
        || !part_decl.peels.is_empty()
        || part_decl.cuts.iter().any(|c| c.node.curve != frac_lang::ast::EdgeCurve::Line);
    let warped_active = has_any_warp && studio.geom.show_warped && !studio.geom.canonical_frame;
    if warped_active != studio.geom.last_warped_active {
        studio.geom.last_warped_active = warped_active;
        studio.geom.camera.pending_fit = Some(FitRequest::Focus);
    }
    let active_focus_warp: WarpChain = if warped_active {
        bp_warp_ctx
            .as_ref()
            .map(|c| c.focus_warp.clone())
            .unwrap_or_else(|| WarpChain::Affine(local_ctx.focus_to_world))
    } else {
        WarpChain::Affine(local_ctx.focus_to_world)
    };
    let parent_canon_bounds = {
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for &[x, y] in parent_poly {
            b[0] = b[0].min(x);
            b[1] = b[1].min(y);
            b[2] = b[2].max(x);
            b[3] = b[3].max(y);
        }
        if b[0].is_finite() { b } else { [0.0, 0.0, 1.0, 1.0] }
    };

    let tile_map: HashMap<&str, &[[f64; 2]]> = tile_list
        .iter()
        .map(|(n, p)| (n.as_str(), p.as_slice()))
        .collect();

    // Keep Blueprint Canvas focus-locked when no other widget (like a TextEdit) owns focus,
    // so egui's built-in widget Tab/Arrow focus navigation never steals Blueprint keybinds!
    let bp_focus_id = blueprint_focus_id();
    ui.memory_mut(|m| {
        if m.focused().is_none() && !m.any_popup_open() {
            m.request_focus(bp_focus_id);
        }
        if m.focused() == Some(bp_focus_id) {
            m.set_focus_lock_filter(
                bp_focus_id,
                egui::EventFilter {
                    tab: true,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: true,
                },
            );
        }
    });

    let now_time = ui.input(|i| i.time);

    // ── Handle Blueprint Keyboard Navigation (when not typing in a TextEdit) ──
    let bp_has_focus = ui.memory(|m| m.focused() == Some(bp_focus_id));
    if !ui.ctx().wants_keyboard_input() || bp_has_focus {
        let kb = ui.input_mut(|i| {
            let shift = i.modifiers.shift;
            let cmd = i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt;
            let tab = if !cmd {
                i.consume_key(egui::Modifiers::SHIFT, egui::Key::Tab)
                    || i.consume_key(egui::Modifiers::NONE, egui::Key::Tab)
            } else {
                false
            };
            (
                shift,
                cmd,
                tab,
                i.key_pressed(egui::Key::Enter) || i.key_pressed(egui::Key::ArrowDown),
                i.key_pressed(egui::Key::Backspace) || i.key_pressed(egui::Key::ArrowUp),
                i.key_pressed(egui::Key::Comma),
                i.key_pressed(egui::Key::Period),
                i.key_pressed(egui::Key::OpenBracket),
                i.key_pressed(egui::Key::CloseBracket),
                i.key_pressed(egui::Key::T),
                i.key_pressed(egui::Key::C),
                i.key_pressed(egui::Key::G),
                i.key_pressed(egui::Key::P),
                i.key_pressed(egui::Key::F),
                i.key_pressed(egui::Key::Delete),
                i.key_pressed(egui::Key::Escape),
                i.key_pressed(egui::Key::R),
                i.key_pressed(egui::Key::M),
                i.key_pressed(egui::Key::V),
                digit_key_pressed(i),
            )
        });
        let (
            shift,
            cmd,
            tab,
            go_down,
            go_up,
            comma,
            period,
            open_br,
            close_br,
            key_t,
            key_c,
            key_g,
            key_p,
            key_f,
            key_del,
            key_esc,
            key_r,
            key_m,
            key_v,
            digit,
        ) = kb;

        if !cmd {
            // 1..9 select child face directly
            if let Some(d) = digit {
                if let Some(face) = preview.faces.get(d) {
                    studio.geom.set_selection(BlueprintSelection::Face(face.index));
                    studio.geom.child_name_draft = face.name.clone().unwrap_or_default();
                    studio.rules.selected_children.clear();
                    studio.rules.selected_children.insert(face.index);
                }
            }
            // Tab / Shift+Tab cycle child faces
            if tab && !preview.faces.is_empty() {
                let n = preview.faces.len();
                let next_pos = match studio.geom.selection {
                    BlueprintSelection::Face(cur) => {
                        let cur_pos = preview.faces.iter().position(|f| f.index == cur).unwrap_or(0);
                        if shift { (cur_pos + n - 1) % n } else { (cur_pos + 1) % n }
                    }
                    _ => 0,
                };
                let face = &preview.faces[next_pos];
                studio.geom.set_selection(BlueprintSelection::Face(face.index));
                studio.geom.child_name_draft = face.name.clone().unwrap_or_default();
                studio.rules.selected_children.clear();
                studio.rules.selected_children.insert(face.index);
            }
            // Enter / Down: step DOWN into selected child face
            if go_down {
                let target_idx = match studio.geom.selection {
                    BlueprintSelection::Face(ci) => Some(ci),
                    _ => preview.faces.first().map(|f| f.index),
                };
                if let Some(ci) = target_idx {
                    if let Some(face) = preview.faces.iter().find(|f| f.index == ci) {
                        step_down_into_face(studio, &file_snapshot, &tile_map, &sel_key, face, now_time);
                    }
                }
            }
            // Backspace / Up: step UP to parent partition
            if go_up {
                step_up_to_parent(studio, &local_ctx, now_time);
            }
            // , / . switch partitions on current tile (Shift: cycle upward parent occurrence)
            if comma || period {
                if shift {
                    if !local_ctx.parent_occurrences.is_empty() {
                        let n = local_ctx.parent_occurrences.len();
                        if comma {
                            studio.geom.parent_choice_idx = (studio.geom.parent_choice_idx + n - 1) % n;
                        } else {
                            studio.geom.parent_choice_idx = (studio.geom.parent_choice_idx + 1) % n;
                        }
                    }
                } else {
                    let tile_parts: Vec<&String> = part_list
                        .iter()
                        .filter(|(t, _)| t == &sel_key.0)
                        .map(|(_, p)| p)
                        .collect();
                    if tile_parts.len() > 1 {
                        let cur = tile_parts.iter().position(|p| **p == sel_key.1).unwrap_or(0);
                        let nxt = if comma {
                            (cur + tile_parts.len() - 1) % tile_parts.len()
                        } else {
                            (cur + 1) % tile_parts.len()
                        };
                        studio.geom.focus_partition(sel_key.0.clone(), tile_parts[nxt].clone(), false);
                    }
                }
            }
            // [ / ] adjust down_depth (Shift: adjust up_depth)
            if open_br {
                if shift {
                    studio.geom.up_depth = studio.geom.up_depth.saturating_sub(1);
                } else {
                    studio.geom.down_depth = studio.geom.down_depth.saturating_sub(1);
                }
            }
            if close_br {
                if shift {
                    studio.geom.up_depth = (studio.geom.up_depth + 1).min(2);
                } else {
                    studio.geom.down_depth = (studio.geom.down_depth + 1).min(3);
                }
            }
            // T: toggle Edit Tile Shape mode
            if key_t {
                studio.geom.edit_tile_shape = !studio.geom.edit_tile_shape;
            }
            // C: toggle In-Place (World) vs Canonical coordinate frame
            if key_c {
                studio.geom.canonical_frame = !studio.geom.canonical_frame;
                studio.geom.nav_transition = None;
                studio.geom.camera.pending_fit = Some(FitRequest::Focus);
            }
            // V: toggle Color Preview Mode in Blueprint Canvas
            if key_v {
                studio.geom.show_colors = !studio.geom.show_colors;
            }
            // G: toggle construction line output between Cut and Guide
            if key_g {
                studio.geom.construct_output = match studio.geom.construct_output {
                    ConstructOutput::Cut => ConstructOutput::Guide,
                    ConstructOutput::Guide | ConstructOutput::PointOnly => ConstructOutput::Cut,
                };
            }
            // P: pin / unpin selected canonical vertex
            if key_p {
                if let BlueprintSelection::CanonicalVertex(vi) = studio.geom.selection {
                    studio.geom.toggle_pin_tile_vertex(&sel_key.0, vi);
                }
            }
            // F / Shift+F: fit camera
            if key_f {
                studio.geom.camera.pending_fit = Some(if shift {
                    FitRequest::FullContext
                } else {
                    FitRequest::Focus
                });
            }
            // R / M: cycle stamp edge / mirror flip while using StampTile
            if studio.geom.tool == PartitionTool::StampTile {
                if key_r {
                    studio.geom.stamp_edge_idx = studio.geom.stamp_edge_idx.wrapping_add(1);
                }
                if key_m {
                    studio.geom.stamp_flipped = !studio.geom.stamp_flipped;
                }
            }
            // Escape: cancel in-progress construction/cut/stamp or clear selection
            if key_esc {
                let had_progress = studio.geom.cut_start_vertex.is_some()
                    || !studio.geom.picked_verts.is_empty()
                    || studio.geom.picked_line.is_some()
                    || studio.geom.parallel_through_vert.is_some()
                    || studio.geom.stamp_start_pt.is_some();
                if had_progress {
                    studio.geom.clear_tool_progress();
                } else {
                    studio.geom.set_selection(BlueprintSelection::None);
                    studio.geom.multi_cuts.clear();
                    studio.geom.multi_verts.clear();
                }
            }
            // Delete: delete selected cut, guide, partition vertex, or canonical vertex
            if key_del {
                match studio.geom.selection.clone() {
                    BlueprintSelection::Cut(cut_idx) => {
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                if cut_idx < p.cuts.len() {
                                    p.cuts.remove(cut_idx);
                                    return true;
                                }
                            }
                            false
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                    }
                    BlueprintSelection::Guide(guide_idx) => {
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                if guide_idx < p.guides.len() {
                                    p.guides.remove(guide_idx);
                                    return true;
                                }
                            }
                            false
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                    }
                    BlueprintSelection::PartVertex(vname) => {
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                p.vertices.retain(|v| v.node.name.0.node != vname);
                                p.cuts.retain(|c| c.node.from.0.node != vname && c.node.to.0.node != vname);
                                p.guides.retain(|g| g.node.from.0.node != vname && g.node.to.0.node != vname);
                                return true;
                            }
                            false
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                    }
                    BlueprintSelection::CanonicalVertex(vi) if studio.geom.edit_tile_shape => {
                        let tn = sel_key.0.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(td) = find_tile_mut(f, &tn) {
                                if td.canonical.len() > 3 && vi < td.canonical.len() {
                                    td.canonical.remove(vi);
                                    td.sides.node = td.canonical.len() as u32;
                                    return true;
                                }
                            }
                            false
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                    }
                    _ => {}
                }
            }
        }
    }

    // ── Top Blueprint Toolbar & Breadcrumb Navigation ─────────────────────────
    egui::Frame::new()
        .fill(Color32::from_rgb(24, 27, 34))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            // Row 1: Breadcrumbs + Depth Pill + Parent Switcher + Context Depth + Fractal Swap
            ui.horizontal_wrapped(|ui| {
                let depth = studio.geom.focus_stack.len();
                let depth_bg = if depth == 0 {
                    Color32::from_rgb(40, 48, 62)
                } else {
                    Color32::from_rgb(32, 78, 108)
                };
                egui::Frame::new()
                    .fill(depth_bg)
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(6, 1))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(format!("Depth {depth}"))
                                .small()
                                .strong()
                                .monospace()
                                .color(Color32::from_rgb(220, 240, 255)),
                        );
                    });

                if !studio.geom.focus_stack.is_empty() {
                    if ui.small_button("Up").on_hover_text("Step up to parent (Backspace / Up)").clicked() {
                        step_up_to_parent(studio, &local_ctx, now_time);
                    }
                    let stack_snap = studio.geom.focus_stack.clone();
                    for (si, frame) in stack_snap.iter().enumerate() {
                        let lbl = match &frame.child_name {
                            Some(nm) => format!("{}.{} › {nm}", frame.parent_tile, frame.parent_part),
                            None => format!("{}.{} › #{}", frame.parent_tile, frame.parent_part, frame.child_idx),
                        };
                        if ui.small_button(lbl).clicked() {
                            let old_center = studio.geom.camera.center;
                            let old_scale = studio.geom.camera.scale;
                            studio.geom.focus_stack.truncate(si);
                            studio.geom.focus_partition(
                                frame.parent_tile.clone(),
                                frame.parent_part.clone(),
                                false,
                            );
                            studio.geom.set_selection(BlueprintSelection::Face(frame.child_idx));
                            if !studio.geom.canonical_frame {
                                studio.geom.nav_transition = Some(NavTransition {
                                    label: format!(
                                        "Jumped up to {}.{}  [Depth {si}]",
                                        frame.parent_tile, frame.parent_part
                                    ),
                                    stepped_down: false,
                                    start_time: now_time,
                                    from_center: old_center,
                                    from_scale: old_scale,
                                    to_center: None,
                                    to_scale: None,
                                });
                            }
                        }
                        ui.label(egui::RichText::new("›").weak());
                    }
                } else if !local_ctx.parent_occurrences.is_empty() {
                    if ui.small_button("Up").on_hover_text("Ascend into surrounding parent partition (Backspace / Up)").clicked() {
                        step_up_to_parent(studio, &local_ctx, now_time);
                    }
                    let active_occ = &local_ctx.parent_occurrences[local_ctx.active_parent_idx];
                    if local_ctx.parent_occurrences.len() > 1 {
                        egui::ComboBox::from_id_salt("bp_parent_occ")
                            .width(155.0)
                            .selected_text(format!(
                                "Parent {}/{}: {}",
                                local_ctx.active_parent_idx + 1,
                                local_ctx.parent_occurrences.len(),
                                active_occ.display_label()
                            ))
                            .show_ui(ui, |ui| {
                                for (oi, occ) in local_ctx.parent_occurrences.iter().enumerate() {
                                    if ui.selectable_label(oi == local_ctx.active_parent_idx, occ.display_label()).clicked() {
                                        studio.geom.parent_choice_idx = oi;
                                    }
                                }
                            });
                    } else {
                        ui.label(egui::RichText::new(format!("in {}", active_occ.display_label())).small().weak());
                    }
                    ui.label(egui::RichText::new("›").weak());
                }

                ui.label(
                    egui::RichText::new(format!("{}.{}", sel_key.0, sel_key.1))
                        .strong()
                        .monospace()
                        .color(Color32::from_rgb(130, 225, 255)),
                );

                // Warn with a one-click fix if the focused tile (or any subdivided tile) has no `rule`
                // in `pattern`, since tiles without a rule act as leaves in the full fractal render.
                if let Some(pat) = file_snapshot.items.iter().find_map(|i| match &i.node {
                    frac_lang::ast::Item::Pattern(p) => Some(p),
                    _ => None,
                }) {
                    let has_rule = |t: &str| pat.rules.iter().any(|r| r.node.tile.0.node == t);
                    if !has_rule(&sel_key.0) {
                        ui.separator();
                        let t_add = sel_key.0.clone();
                        let p_add = sel_key.1.clone();
                        if ui
                            .small_button(
                                egui::RichText::new(format!("No rule · + Add {t_add} -> {p_add}"))
                                    .color(Color32::from_rgb(255, 200, 95)),
                            )
                            .on_hover_text(
                                "This tile has no `rule` in `pattern { ... }`, so it will not subdivide in the rendered fractal. Click to add `rule <tile> -> <tile>.<partition> {}`.",
                            )
                            .clicked()
                        {
                            outcome = studio.mutate_ast(true, |f| ensure_rule_for_tile(f, &t_add, &p_add));
                        }
                    } else {
                        let unruled_subdivided: Vec<(String, String)> = file_snapshot
                            .items
                            .iter()
                            .filter_map(|i| match &i.node {
                                frac_lang::ast::Item::Partition(p)
                                    if !p.cuts.is_empty() && !has_rule(&p.tile.0.node) =>
                                {
                                    Some((p.tile.0.node.clone(), p.name.0.node.clone()))
                                }
                                _ => None,
                            })
                            .collect();
                        if !unruled_subdivided.is_empty() {
                            let mut dedup: Vec<(String, String)> = Vec::new();
                            for (t, p) in unruled_subdivided {
                                if !dedup.iter().any(|(et, _)| et == &t) {
                                    dedup.push((t, p));
                                }
                            }
                            let names = dedup
                                .iter()
                                .map(|(t, _)| t.as_str())
                                .collect::<Vec<_>>()
                                .join(", ");
                            ui.separator();
                            if ui
                                .small_button(
                                    egui::RichText::new(format!("No rule for {names} · + Add"))
                                        .color(Color32::from_rgb(255, 200, 95)),
                                )
                                .on_hover_text(
                                    "These tiles have partition cuts but no `rule` in `pattern { ... }`, so their subdivisions will not appear in the full fractal render. Click to add rules for all of them.",
                                )
                                .clicked()
                            {
                                outcome = studio.mutate_ast(true, |f| {
                                    let mut any = false;
                                    for (t, p) in &dedup {
                                        any |= ensure_rule_for_tile(f, t, p);
                                    }
                                    any
                                });
                            }
                        }
                    }
                }

                ui.separator();
                ui.label(egui::RichText::new("Context:").small().weak());
                if ui.small_button("-").on_hover_text("Decrease parent context depth (Shift+[)").clicked() {
                    studio.geom.up_depth = studio.geom.up_depth.saturating_sub(1);
                }
                ui.monospace(egui::RichText::new(format!("↑{}", studio.geom.up_depth)).small());
                if ui.small_button("+").on_hover_text("Increase parent context depth (Shift+])").clicked() {
                    studio.geom.up_depth = (studio.geom.up_depth + 1).min(2);
                }

                if ui.small_button("-").on_hover_text("Decrease child context depth ([)").clicked() {
                    studio.geom.down_depth = studio.geom.down_depth.saturating_sub(1);
                }
                ui.monospace(egui::RichText::new(format!("↓{}", studio.geom.down_depth)).small());
                if ui.small_button("+").on_hover_text("Increase child context depth (])").clicked() {
                    studio.geom.down_depth = (studio.geom.down_depth + 1).min(3);
                }

                ui.separator();
                if ui.small_button("Fit (F)").on_hover_text("Fit focused tile (F)").clicked() {
                    studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                }
                if ui.small_button("Fit Context").on_hover_text("Fit entire local context (Shift+F)").clicked() {
                    studio.geom.camera.pending_fit = Some(FitRequest::FullContext);
                }
                if ui
                    .small_button("Fractal Fullscreen")
                    .on_hover_text("Switch main window to live GPU Fractal Render")
                    .clicked()
                {
                    studio.main_view = StudioMainView::Fractal;
                }
            });

            // Row 2: Primary Edit Tools + Edit Tile Shape Mode + Frame + Snap
            ui.horizontal_wrapped(|ui| {
                for (tool, label, hint) in [
                    (PartitionTool::Select, "Select", "Select vertices/cuts/guides/faces; drag vertices or slide cuts/guides perpendicular; double-click child to step in"),
                    (PartitionTool::AddEdgePt, "+ Edge", "Click a boundary edge to add a symbolic `lerp(v_i, v_{i+1}, t)` edge vertex"),
                    (PartitionTool::AddInteriorPt, "+ Interior", "Click inside to add an interior vertex (snaps to context vertices too)"),
                    (PartitionTool::AddAuxPt, "+ Aux", "Click anywhere to place an auxiliary construction point (purple) that doesn't disturb face topology"),
                    (PartitionTool::DrawCut, "Cut", "Click two vertices to connect them with a face-splitting cut"),
                    (PartitionTool::DrawGuide, "Guide", "Click two vertices (or click empty space to drop an aux point) to draw a dashed non-splitting construction line"),
                    (PartitionTool::StampTile, "Stamp", "Place a scaled/rotated copy of any tile by clicking 2 anchor points (R: cycle edge, M: mirror)"),
                    (PartitionTool::Erase, "Erase", "Click a cut, guide line, or named vertex to delete it"),
                ] {
                    let r = ui.selectable_value(&mut studio.geom.tool, tool, label).on_hover_text(hint);
                    if r.clicked() {
                        studio.geom.clear_tool_progress();
                        if tool == PartitionTool::StampTile && studio.geom.stamp_tile.is_empty() {
                            studio.geom.stamp_tile = sel_key.0.clone();
                        }
                    }
                }

                ui.separator();
                let shape_btn = ui
                    .toggle_value(&mut studio.geom.edit_tile_shape, "Edit Tile Shape (T)")
                    .on_hover_text("Unlock canonical corners v0..vN in place while keeping cuts & local context live");
                if shape_btn.changed() && studio.geom.edit_tile_shape {
                    studio.geom.tool = PartitionTool::Select;
                    studio.geom.clear_tool_progress();
                }

                ui.separator();
                ui.toggle_value(&mut studio.geom.show_colors, "Colors (V)")
                    .on_hover_text(
                        "Preview actual shaded fractal colors inside the Blueprint up to the current depth, with high-contrast outlined partition overlays",
                    );

                if has_any_warp {
                    ui.separator();
                    let w_resp = ui
                        .toggle_value(&mut studio.geom.show_warped, "Warped")
                        .on_hover_text(
                            "Render the Blueprint in actual warped space (matching the live fractal) instead of flat canonical coordinates",
                        );
                    if w_resp.changed() {
                        studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                    }
                    if studio.geom.show_warped && !studio.geom.canonical_frame {
                        ui.toggle_value(&mut studio.geom.show_warp_grid, "Warp Grid")
                            .on_hover_text(
                                "Overlay the implicit (u, v) coordinate grid created by the active outer and child interior warps",
                            );
                    }
                }

                ui.separator();
                let prev_frame = studio.geom.canonical_frame;
                ui.selectable_value(&mut studio.geom.canonical_frame, false, "In-Place")
                    .on_hover_text("Keep parent & sibling shapes unwarped in world space when stepping into children (C)");
                ui.selectable_value(&mut studio.geom.canonical_frame, true, "Canonical")
                    .on_hover_text("Snap the focused child to its own canonical coordinate grid (C)");
                if studio.geom.canonical_frame != prev_frame {
                    studio.geom.nav_transition = None;
                    studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                }

                ui.separator();
                ui.label(egui::RichText::new("Snap:").small());
                egui::ComboBox::from_id_salt("bp_snap_combo")
                    .width(64.0)
                    .selected_text(studio.geom.snap.label())
                    .show_ui(ui, |ui| {
                        for m in [SnapMode::Smart, SnapMode::Grid025, SnapMode::Grid010, SnapMode::Grid005, SnapMode::Off] {
                            ui.selectable_value(&mut studio.geom.snap, m, m.label());
                        }
                    });
            });

            // Row 3: Ruler & Compass Construction Palette + Output Mode + Active Tool Options
            ui.horizontal_wrapped(|ui| {
                ui.label(egui::RichText::new("Construct:").small().weak());
                for (tool, label, hint) in [
                    (PartitionTool::Midpoint, "Midpoint", "Click any edge/cut/guide (or 2 vertices) to place exact `mid(a, b)`"),
                    (PartitionTool::Foot, "Perp", "Drop a 90° perpendicular (`foot(p, a -- b)`): click a vertex, then any edge, cut, or guide"),
                    (PartitionTool::Intersect, "Intersect", "Click any 2 lines (edges, cuts, or guides) to place exact `intersect(a -- b, c -- d)`"),
                    (PartitionTool::Parallel, "Parallel", "Click a reference line, then a vertex to pass through, then a target line (`parallel(...)`)"),
                    (PartitionTool::Bisector, "Bisector", "Click 3 vertices A -> Apex B -> C to construct the exact angle bisector of ABC"),
                    (PartitionTool::Compass, "Compass", "Click center -> radius pt, then click a line (Circle×Line) OR 2nd center -> radius pt -> branch (Circle×Circle)"),
                    (PartitionTool::RotatePt, "Rotate", "Click a pivot vertex, then a point to rotate by the chosen angle (`rot(p, o, deg(...))`)"),
                ] {
                    let r = ui.selectable_value(&mut studio.geom.tool, tool, label).on_hover_text(hint);
                    if r.clicked() {
                        studio.geom.clear_tool_progress();
                    }
                }

                ui.separator();
                ui.label(egui::RichText::new("Emit:").small().weak());
                for (mode, lbl, tip) in [
                    (ConstructOutput::Cut, "Cut", "Constructions emit a face-splitting `cut` line (G toggles Cut/Guide)"),
                    (ConstructOutput::Guide, "Guide", "Constructions emit a dashed non-splitting `guide` line + `aux` point (G toggles Cut/Guide)"),
                    (ConstructOutput::PointOnly, "Pt", "Constructions emit only the symbolic point without adding a line"),
                ] {
                    ui.selectable_value(&mut studio.geom.construct_output, mode, lbl)
                        .on_hover_text(tip);
                }

                // Contextual inline options for Stamp / Rotate / active multi-step hints
                if studio.geom.tool == PartitionTool::StampTile {
                    if studio.geom.stamp_tile.is_empty()
                        || !tile_list.iter().any(|(n, _)| n == &studio.geom.stamp_tile)
                    {
                        studio.geom.stamp_tile = sel_key.0.clone();
                    }
                    ui.separator();
                    egui::ComboBox::from_id_salt("bp_stamp_tile")
                        .width(92.0)
                        .selected_text(&studio.geom.stamp_tile)
                        .show_ui(ui, |ui| {
                            for (tname, _) in &tile_list {
                                if ui.selectable_label(studio.geom.stamp_tile == *tname, tname).clicked() {
                                    studio.geom.stamp_tile = tname.clone();
                                    studio.geom.stamp_edge_idx = 0;
                                }
                            }
                        });
                    if ui
                        .small_button(format!("Edge {} (R)", studio.geom.stamp_edge_idx))
                        .on_hover_text("Cycle which edge of the stamped tile snaps to your 2 points (R)")
                        .clicked()
                    {
                        studio.geom.stamp_edge_idx = studio.geom.stamp_edge_idx.wrapping_add(1);
                    }
                    ui.toggle_value(&mut studio.geom.stamp_flipped, "Mirror (M)")
                        .on_hover_text("Flip stamped tile across the anchor edge (M)");
                } else if studio.geom.tool == PartitionTool::RotatePt {
                    ui.separator();
                    ui.label(egui::RichText::new("Angle:").small());
                    ui.add(
                        egui::DragValue::new(&mut studio.geom.rotate_angle_deg)
                            .speed(1.0)
                            .range(-360.0..=360.0)
                            .suffix("°"),
                    );
                    for deg in [30.0, 45.0, 60.0, 72.0, 90.0, 108.0, 120.0] {
                        let active = (studio.geom.rotate_angle_deg - deg).abs() < 0.01;
                        if ui.selectable_label(active, format!("{deg:.0}°")).clicked() {
                            studio.geom.rotate_angle_deg = deg;
                        }
                    }
                    if ui.small_button("±").on_hover_text("Flip rotation direction (CW / CCW)").clicked() {
                        studio.geom.rotate_angle_deg = -studio.geom.rotate_angle_deg;
                    }
                } else if let Some(hint) = active_construction_step_hint(&studio.geom) {
                    ui.separator();
                    ui.label(egui::RichText::new(hint).small().color(Color32::from_rgb(130, 230, 255)));
                    if ui.small_button("Reset").on_hover_text("Cancel current construction step (Esc)").clicked() {
                        studio.geom.clear_tool_progress();
                    }
                }
            });
        });

    // Interactive Fundamental-Cell Placement HUD banner (when placing a warp cell inside a tile!)
    let mut apply_placement_now: Option<super::geom_editor::WarpCellPlacementState> = None;
    let mut cancel_placement_now = false;
    if let Some(ref mut place) = studio.geom.warp_cell_placement {
        let preview_plan = super::warp_ui::compute_warp_cell_clip_preview(
            parent_poly,
            place.center,
            place.radius,
            place.angle_offset,
        );
        let plan_summary = if preview_plan.encloses_tile {
            "Encloses whole tile (0 cuts, wraps tile)".to_string()
        } else if preview_plan.strictly_interior {
            format!(
                "Interior disk ({} cuts: 4 arcs + 2 bridges -> new circular tile + spandrels)",
                preview_plan.cuts.len()
            )
        } else {
            format!(
                "Will carve {} curved cut(s) ({} ∂T hits) -> new warped tile + spandrels",
                preview_plan.cuts.len(),
                preview_plan.boundary_hits.len()
            )
        };
        let commit_label = if preview_plan.encloses_tile {
            "✓ Wrap Tile with Warp"
        } else {
            "✓ Carve & Create Warped Tile"
        };
        egui::Frame::NONE
            .fill(Color32::from_rgb(24, 34, 48))
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        egui::RichText::new(format!("⊕ Place Warp Cell ({})", place.warp_kind))
                            .strong()
                            .color(Color32::from_rgb(105, 235, 255)),
                    );
                    ui.label(
                        egui::RichText::new(plan_summary)
                            .small()
                            .color(Color32::from_rgb(255, 220, 115)),
                    );
                    ui.separator();
                    if place.warp_kind == "concentric" {
                        ui.label(egui::RichText::new("Twist:").small());
                        ui.add(egui::DragValue::new(&mut place.turns).speed(0.05).range(-4.0..=4.0));
                    } else {
                        ui.label(egui::RichText::new("Turns:").small());
                        ui.add(egui::DragValue::new(&mut place.turns).speed(0.05).range(-3.0..=3.0));
                        if place.warp_kind != "polar" {
                            ui.label(egui::RichText::new("Growth:").small());
                            ui.add(egui::DragValue::new(&mut place.growth).speed(0.05).range(0.2..=4.0));
                            ui.checkbox(&mut place.enable_peel, "Infinite Peel (∞)");
                        }
                    }
                    if ui
                        .button(egui::RichText::new(commit_label).strong().color(Color32::from_rgb(120, 255, 165)))
                        .clicked()
                    {
                        apply_placement_now = Some(place.clone());
                    }
                    if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        cancel_placement_now = true;
                    }
                });
            });
    }
    if let Some(p) = apply_placement_now {
        studio.geom.warp_cell_placement = None;
        if let Some(out) = super::warp_ui::apply_warp_cell_placement(studio, &p) {
            return Some(out);
        }
    } else if cancel_placement_now {
        studio.geom.warp_cell_placement = None;
    }

    // ── Interactive Full-Size Blueprint Canvas ────────────────────────────────
    let avail = ui.available_size();
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(avail.x.max(200.0), avail.y.max(200.0)),
        egui::Sense::hover(),
    );
    // Use `bp_focus_id` as the real widget ID so egui registers it in `used_ids`
    // and honors `set_focus_lock_filter` without clearing focus in `end_pass`.
    let resp = ui.interact(rect, bp_focus_id, egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    if resp.clicked() || resp.drag_started() || resp.secondary_clicked() {
        ui.memory_mut(|m| {
            m.request_focus(bp_focus_id);
            m.set_focus_lock_filter(
                bp_focus_id,
                egui::EventFilter {
                    tab: true,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: true,
                },
            );
        });
    }
    painter.rect_filled(rect, 0.0, Color32::from_rgb(15, 17, 23));

    // Apply pending camera fit (or smoothly glide during a step-down / step-up transition!)
    let compute_fit = |req: FitRequest| -> ([f64; 2], f64) {
        let warped_focus_bounds = if warped_active {
            let mut b = active_focus_warp.conservative_bounds(parent_poly);
            for peel in &part_decl.peels {
                let dx = peel.node.shift.node.x;
                let dy = peel.node.shift.node.y;
                for &k in &[1.0, 2.0, 4.0] {
                    let shifted: Vec<[f64; 2]> = parent_poly
                        .iter()
                        .map(|&[x, y]| [x + k * dx, y + k * dy])
                        .collect();
                    let sb = active_focus_warp.conservative_bounds(&shifted);
                    b[0] = b[0].min(sb[0]);
                    b[1] = b[1].min(sb[1]);
                    b[2] = b[2].max(sb[2]);
                    b[3] = b[3].max(sb[3]);
                }
            }
            b
        } else {
            local_ctx.focus_bounds
        };
        let (bounds, pad) = match req {
            FitRequest::Focus => (warped_focus_bounds, 0.22),
            FitRequest::FullContext => (
                if warped_active { warped_focus_bounds } else { local_ctx.full_bounds },
                0.12,
            ),
        };
        let w = (bounds[2] - bounds[0]).max(1e-5);
        let h = (bounds[3] - bounds[1]).max(1e-5);
        let avail_w = (rect.width() as f64 * (1.0 - 2.0 * pad)).max(20.0);
        let avail_h = (rect.height() as f64 * (1.0 - 2.0 * pad)).max(20.0);
        let c = [(bounds[0] + bounds[2]) * 0.5, (bounds[1] + bounds[3]) * 0.5];
        let s = (avail_w / w).min(avail_h / h).clamp(20.0, 1e7);
        (c, s)
    };

    if !studio.geom.camera.initialized || studio.geom.camera.pending_fit.is_some() {
        let req = studio.geom.camera.pending_fit.take().unwrap_or(FitRequest::Focus);
        let (target_c, target_s) = compute_fit(req);
        if let Some(ref mut tr) = studio.geom.nav_transition {
            if tr.to_center.is_none() {
                tr.to_center = Some(target_c);
                tr.to_scale = Some(target_s);
                studio.geom.camera.center = tr.from_center;
                studio.geom.camera.scale = tr.from_scale;
                studio.geom.camera.initialized = true;
            } else {
                studio.geom.camera.center = target_c;
                studio.geom.camera.scale = target_s;
                studio.geom.camera.initialized = true;
            }
        } else {
            studio.geom.camera.center = target_c;
            studio.geom.camera.scale = target_s;
            studio.geom.camera.initialized = true;
        }
    }

    // Advance smooth zoom/pan transition animation (`0.26s` cubic ease-out, log-scale zoom)
    const CAM_GLIDE_SECS: f64 = 0.26;
    const TOAST_SECS: f64 = 1.25;
    if let Some(ref mut tr) = studio.geom.nav_transition {
        let elapsed = (now_time - tr.start_time).max(0.0);
        if let (Some(tc), Some(ts)) = (tr.to_center, tr.to_scale) {
            if elapsed < CAM_GLIDE_SECS {
                let u = (elapsed / CAM_GLIDE_SECS).clamp(0.0, 1.0);
                let ease = 1.0 - (1.0 - u).powi(3);
                studio.geom.camera.center = [
                    tr.from_center[0] + (tc[0] - tr.from_center[0]) * ease,
                    tr.from_center[1] + (tc[1] - tr.from_center[1]) * ease,
                ];
                let log_s = tr.from_scale.max(1.0).ln()
                    + (ts.max(1.0).ln() - tr.from_scale.max(1.0).ln()) * ease;
                studio.geom.camera.scale = log_s.exp().clamp(15.0, 2e7);
            } else {
                studio.geom.camera.center = tc;
                studio.geom.camera.scale = ts;
                tr.to_center = None;
                tr.to_scale = None;
            }
        }
        if elapsed < TOAST_SECS {
            ui.ctx().request_repaint();
        } else {
            studio.geom.nav_transition = None;
        }
    }

    // Zoom around cursor with scroll wheel (cancels any active camera glide)
    let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
    if scroll_y != 0.0 {
        if let Some(ref mut tr) = studio.geom.nav_transition {
            tr.to_center = None;
            tr.to_scale = None;
        }
        if let Some(mouse) = resp.hover_pos() {
            let old_view = CanvasView {
                rect,
                world_center: studio.geom.camera.center,
                scale: studio.geom.camera.scale,
            };
            let world_before = old_view.to_world(mouse);
            let factor = (1.0 + scroll_y as f64 * 0.0025).clamp(0.5, 2.0);
            studio.geom.camera.scale = (studio.geom.camera.scale * factor).clamp(15.0, 2e7);
            let dx = (mouse.x - rect.center().x) as f64;
            let dy = (mouse.y - rect.center().y) as f64;
            studio.geom.camera.center = [
                world_before[0] - dx / studio.geom.camera.scale,
                world_before[1] - dy / studio.geom.camera.scale,
            ];
        }
    }

    // Pan with middle drag OR Space + primary drag (cancels any active camera glide)
    let space_held = ui.input(|i| i.key_down(egui::Key::Space));
    let is_panning = resp.dragged_by(egui::PointerButton::Middle)
        || (space_held && resp.dragged_by(egui::PointerButton::Primary));
    if is_panning {
        if let Some(ref mut tr) = studio.geom.nav_transition {
            tr.to_center = None;
            tr.to_scale = None;
        }
        let delta = resp.drag_delta();
        studio.geom.camera.center[0] -= delta.x as f64 / studio.geom.camera.scale;
        studio.geom.camera.center[1] -= delta.y as f64 / studio.geom.camera.scale;
    }

    let view = CanvasView {
        rect,
        world_center: studio.geom.camera.center,
        scale: studio.geom.camera.scale,
    };

    // Adaptive coordinate grid (scales cleanly even at deep in-place recursion)
    let grid_step = nice_grid_step(48.0 / view.scale);
    draw_grid(&painter, &view, grid_step);

    // Mapping between focused partition's canonical coordinates and blueprint world space.
    // When `warped_active`, maps directly through `active_focus_warp` (with Newton-Raphson inverse);
    // otherwise uses `local_ctx.focus_to_world` (In-Place affine or Canonical IDENTITY).
    let focus_to_world = local_ctx.focus_to_world;
    let world_to_focus = invert_affine(&focus_to_world).unwrap_or(geom::IDENTITY_TRANSFORM);
    let canon_to_world = |cp: [f64; 2]| active_focus_warp.eval(cp);
    let world_to_canon = |wp: [f64; 2]| -> [f64; 2] {
        if warped_active && !active_focus_warp.is_pure_affine() {
            active_focus_warp
                .invert(wp, parent_canon_bounds, None)
                .unwrap_or_else(|| geom::apply_transform(&world_to_focus, wp))
        } else {
            geom::apply_transform(&world_to_focus, wp)
        }
    };
    let canon_to_screen = |cp: [f64; 2]| view.to_screen(canon_to_world(cp));
    let screen_to_canon = |sp: Pos2| world_to_canon(view.to_world(sp));

    // Collect context snap vertices from nearby non-focus nodes (ancestors, siblings, direct children)
    let context_snap_pts: Vec<[f64; 2]> = local_ctx
        .nodes
        .iter()
        .filter(|n| !n.is_focus && n.rel_depth <= 1)
        .flat_map(|n| n.world_verts.iter().map(|(_, p)| *p))
        .collect();

    // ── Layer 1: Ancestor & Sibling Context Nodes (rel_depth <= 0, !is_focus) ─
    let show_colors = studio.geom.show_colors;
    let focus_has_rule = has_rule_for_tile(&file_snapshot, &sel_key.0);

    // Precompute exact CPU-shaded preview polygons when Color Preview Mode is active.
    let (shaded_focus_polys, shaded_context_polys) = if show_colors {
        if let Some(prog) = program {
            let stack_child_indices: Vec<u32> = studio
                .geom
                .focus_stack
                .iter()
                .map(|f| f.child_idx)
                .collect();
            let (root_name, root_xf) = if let Some(first) = studio.geom.focus_stack.first() {
                let r_xf = local_ctx
                    .nodes
                    .iter()
                    .find(|n| n.is_ancestor && n.rel_depth == -(studio.geom.focus_stack.len() as i32))
                    .map(|n| n.to_world)
                    .unwrap_or(geom::IDENTITY_TRANSFORM);
                (first.parent_tile.as_str(), r_xf)
            } else {
                (sel_key.0.as_str(), focus_to_world)
            };
            let slot_chain = trace_child_path_slots(
                prog,
                uniform_values,
                root_name,
                root_xf,
                &stack_child_indices,
            );
            let focus_slots = slot_chain.last().map(|v| v.as_slice());
            let focus_depth = studio.geom.focus_stack.len() as u32;

            let mut ctx_polys = Vec::new();
            if studio.geom.up_depth > 0 {
                if warped_active {
                    if let Some(anc) = bp_warp_ctx
                        .as_ref()
                        .and_then(|wc| wc.ancestors.iter().find(|a| a.rel_depth == -1))
                    {
                        ctx_polys = evaluate_shaded_preview_warped(
                            prog,
                            uniform_values,
                            &anc.tile_name,
                            &anc.warp,
                            Some(&anc.slots),
                            anc.depth,
                            1,
                            Some(anc.focused_child_idx),
                            1024,
                        );
                    }
                } else if let Some(anc) = local_ctx.nodes.iter().find(|n| n.is_ancestor && n.rel_depth == -1) {
                    let anc_slots = if !studio.geom.focus_stack.is_empty() && slot_chain.len() >= 2 {
                        Some(slot_chain[slot_chain.len() - 2].as_slice())
                    } else {
                        None
                    };
                    let skip_ci = studio
                        .geom
                        .focus_stack
                        .last()
                        .map(|f| f.child_idx)
                        .or_else(|| {
                            local_ctx
                                .parent_occurrences
                                .get(local_ctx.active_parent_idx)
                                .map(|o| o.child_idx)
                        });
                    let anc_depth = focus_depth.saturating_sub(1);
                    ctx_polys = evaluate_shaded_preview(
                        prog,
                        uniform_values,
                        &anc.tile_name,
                        anc.to_world,
                        anc_slots,
                        anc_depth,
                        1,
                        skip_ci,
                        1024,
                    );
                }
            }

            let foc_polys = if warped_active {
                let slots_ref = bp_warp_ctx
                    .as_ref()
                    .map(|c| c.focus_slots.as_slice())
                    .or(focus_slots);
                evaluate_shaded_preview_warped(
                    prog,
                    uniform_values,
                    &sel_key.0,
                    &active_focus_warp,
                    slots_ref,
                    focus_depth,
                    (studio.geom.down_depth + 1) as u32,
                    None,
                    4096,
                )
            } else {
                evaluate_shaded_preview(
                    prog,
                    uniform_values,
                    &sel_key.0,
                    focus_to_world,
                    focus_slots,
                    focus_depth,
                    (studio.geom.down_depth + 1) as u32,
                    None,
                    4096,
                )
            };
            (foc_polys, ctx_polys)
        } else {
            (Vec::new(), Vec::new())
        }
    } else {
        (Vec::new(), Vec::new())
    };

    if show_colors {
        for sp in &shaded_context_polys {
            let fill = dim_rgba_for_context(sp.rgba, 0.45);
            draw_shaded_preview_poly(&painter, &view, sp, fill);
        }
    }
    if warped_active {
        if studio.geom.up_depth > 0 {
            if let Some(ref wc) = bp_warp_ctx {
                for anc in &wc.ancestors {
                    if (-anc.rel_depth) as usize > studio.geom.up_depth {
                        continue;
                    }
                    draw_warped_ancestor_context(&painter, &view, anc, show_colors);
                }
            }
        }
    } else {
        for node in &local_ctx.nodes {
            if node.is_focus || node.rel_depth > 0 {
                continue;
            }
            draw_context_node(&painter, &view, node, show_colors);
        }
    }

    // Build lookup of focused partition vertices (canonical for AST edits, world for display/hit-testing)
    let parent_poly_world: Vec<[f64; 2]> = parent_poly.iter().map(|&p| canon_to_world(p)).collect();
    let mut all_verts: Vec<(String, [f64; 2], Option<VertexKind>)> = Vec::new();
    for (i, &p) in parent_poly.iter().enumerate() {
        all_verts.push((format!("v{i}"), p, None));
    }
    for pv in &part_decl.vertices {
        all_verts.push((
            pv.node.name.0.node.clone(),
            [pv.node.pos.node.x, pv.node.pos.node.y],
            Some(pv.node.kind),
        ));
    }
    let all_verts_world: Vec<(String, [f64; 2], Option<VertexKind>)> = all_verts
        .iter()
        .map(|(n, p, k)| (n.clone(), canon_to_world(*p), *k))
        .collect();

    let child_names: Vec<Option<String>> = preview.faces.iter().map(|f| f.name.clone()).collect();
    let child_alignments = super::rule_editor::collect_child_alignments(
        &file_snapshot,
        &sel_key.0,
        &sel_key.1,
        &studio.rules.branch_path,
        &child_names,
    );

    // Compute unwarped periodic wrapping range & universal pulled-back boundary curve W^{-1}(∂T)
    // whenever viewing a Type-2 chart warp in unwarped (u, v) mode!
    let unwarped_root_op = if !warped_active {
        program.and_then(|prog| eval_root_warp_op(prog, uniform_values))
    } else {
        None
    };
    let periodic_v_active = unwarped_root_op.as_ref().map_or(false, |op| op.is_periodic_v());
    let wrap_v_range: (i32, i32) = if periodic_v_active {
        let top_c = geom::apply_transform(&world_to_focus, view.to_world(Pos2::new(rect.center().x, rect.top())));
        let bot_c = geom::apply_transform(&world_to_focus, view.to_world(Pos2::new(rect.center().x, rect.bottom())));
        let v_lo = top_c[1].min(bot_c[1]);
        let v_hi = top_c[1].max(bot_c[1]);
        let k_min = (v_lo.floor() as i32 - 1).clamp(-12, 0);
        let k_max = (v_hi.ceil() as i32 + 1).clamp(0, 12);
        (k_min, k_max)
    } else {
        (0, 0)
    };
    let unwarped_clip_curve: Option<(Vec<[f64; 2]>, bool)> = if let (Some(prog), Some(ref root_op)) =
        (program, &unwarped_root_op)
    {
        prog.root_clip_shape(uniform_values)
            .and_then(|clip| root_op.boundary_uv_curve_continuous(&clip, 240))
            .map(|(curve, _)| (curve, root_op.is_periodic_v()))
    } else {
        None
    };

    // ── Layer 1.8: Infinite Periodic Wrapped Copies (v + k) in Unwarped Mode ──
    if periodic_v_active && (wrap_v_range.0 < 0 || wrap_v_range.1 > 0) {
        draw_unwarped_periodic_wrap_copies(
            &painter,
            &view,
            &focus_to_world,
            parent_poly,
            part_decl,
            &preview.faces,
            &all_verts,
            wrap_v_range,
            show_colors,
        );
    }

    // ── Layer 2: Focused Child Faces (or Shaded Color Preview) ───────────────
    if show_colors && !shaded_focus_polys.is_empty() {
        for sp in &shaded_focus_polys {
            let fill = rgba_f32_to_color32(sp.rgba);
            draw_shaded_preview_poly(&painter, &view, sp, fill);
            if sp.stopped_no_rule {
                let pts: Vec<Pos2> = sp.polygon.iter().map(|&p| view.to_screen(p)).collect();
                let lum = 0.299 * sp.rgba[0] + 0.587 * sp.rgba[1] + 0.114 * sp.rgba[2];
                let hatch_col = if lum > 0.5 {
                    Color32::from_rgba_unmultiplied(15, 18, 24, 95)
                } else {
                    Color32::from_rgba_unmultiplied(255, 225, 145, 95)
                };
                draw_leaf_hatch(&painter, &pts, hatch_col, 11.0);
            }
        }
    }

    let mut selected_face_polys: Vec<Vec<Pos2>> = Vec::new();
    let finite_face_count = preview.faces.iter().filter(|f| !f.is_peel).count();
    for face in &preview.faces {
        if face.is_peel {
            let selected = studio.geom.selection == BlueprintSelection::Face(face.index)
                || studio.rules.selected_children.contains(&face.index);
            let peel_idx = (face.index as usize).saturating_sub(finite_face_count);
            let shift = part_decl
                .peels
                .get(peel_idx)
                .map(|p| [p.node.shift.node.x, p.node.shift.node.y])
                .unwrap_or([1.0, 0.0]);
            if warped_active {
                // In warped mode, the infinite peel remainder is the ENTIRE inner ~square/disk core
                // bounded by the single seam edge (`u = 1` for rightward peel, `u = 0` for leftward peel)!
                let seam_ring = sample_peel_core_ring_warped(parent_poly, shift, &active_focus_warp, 48);
                let limit_pt = active_focus_warp.eval([
                    geom::interior_point(parent_poly)[0] + 14.0 * shift[0],
                    geom::interior_point(parent_poly)[1] + 14.0 * shift[1],
                ]);
                let pts: Vec<Pos2> = seam_ring.iter().map(|&p| view.to_screen(p)).collect();
                if pts.len() >= 3 {
                    let fill = if selected {
                        Color32::from_rgba_unmultiplied(105, 225, 255, 52)
                    } else {
                        Color32::from_rgba_unmultiplied(150, 120, 255, 34)
                    };
                    if !show_colors {
                        draw_fan_mesh(&painter, view.to_screen(limit_pt), &pts, fill);
                    }
                    let stroke_col = if selected {
                        Color32::from_rgb(115, 245, 255)
                    } else {
                        Color32::from_rgba_unmultiplied(185, 160, 255, 210)
                    };
                    for i in 0..pts.len() {
                        draw_contrasting_segment(
                            &painter,
                            pts[i],
                            pts[(i + 1) % pts.len()],
                            if selected { 2.2 } else { 1.5 },
                            stroke_col,
                            !selected,
                            show_colors,
                        );
                    }
                    if selected {
                        selected_face_polys.push(pts);
                    }
                }
            } else {
                // In unwarped mode, draw the infinite peel extending endlessly off the screen edge!
                let pts_first = draw_unwarped_infinite_peel(
                    &painter,
                    &view,
                    &focus_to_world,
                    parent_poly,
                    shift,
                    selected,
                    show_colors,
                );
                if selected && pts_first.len() >= 3 {
                    selected_face_polys.push(pts_first);
                }
            }
            continue;
        }

        let selected = studio.geom.selection == BlueprintSelection::Face(face.index)
            || studio.rules.selected_children.contains(&face.index);
        let child_is_leaf = face
            .matched_tile
            .as_deref()
            .map_or(false, |t| !has_rule_for_tile(&file_snapshot, t));

        // Look up this face's exact child_warp (includes curved CoonsQuad/CurvedTri + parent warp)
        let child_warp_for_face = bp_warp_ctx
            .as_ref()
            .and_then(|wc| wc.child_warps.iter().find(|(ci, _, _, _, _)| *ci == face.index))
            .map(|(_, w, c, _, _)| (w, c));

        let world_face_poly = if warped_active || !face.edge_curves.is_empty() {
            sample_face_boundary_warped(face, &active_focus_warp, 16)
        } else {
            face.polygon.iter().map(|&p| canon_to_world(p)).collect()
        };
        let pts: Vec<Pos2> = world_face_poly.iter().map(|&p| view.to_screen(p)).collect();

        if show_colors && !shaded_focus_polys.is_empty() {
            if !selected {
                for i in 0..pts.len() {
                    draw_contrasting_segment(
                        &painter,
                        pts[i],
                        pts[(i + 1) % pts.len()],
                        1.0,
                        Color32::from_rgba_unmultiplied(235, 240, 250, 155),
                        child_is_leaf,
                        true,
                    );
                }
            }
        } else {
            let fill = if child_is_leaf && !selected {
                Color32::from_rgba_unmultiplied(120, 108, 82, 55)
            } else {
                face_fill_color(face.index, selected, face.matched_tile.is_none())
            };
            let stroke = if selected {
                Stroke::NONE
            } else if child_is_leaf {
                Stroke::new(1.1, Color32::from_rgba_unmultiplied(245, 195, 95, 115))
            } else {
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(220, 228, 245, 75))
            };
            if warped_active {
                // Always fill warped faces via 2D parametric mesh (eliminates annulus ear-clipping wedges!)
                if let Some((cw, ccanon)) = child_warp_for_face {
                    draw_warped_parametric_fill(&painter, &view, ccanon, cw, 18, fill);
                } else {
                    draw_warped_parametric_fill(&painter, &view, &face.polygon, &active_focus_warp, 18, fill);
                }
                if stroke.width > 0.0 && stroke.color.a() > 0 && pts.len() >= 3 {
                    painter.add(egui::Shape::closed_line(pts.clone(), stroke));
                }
            } else {
                draw_filled_poly(&painter, &pts, &world_face_poly, fill, stroke);
            }
            if child_is_leaf && !warped_active {
                draw_leaf_hatch(
                    &painter,
                    &pts,
                    Color32::from_rgba_unmultiplied(245, 195, 95, 70),
                    11.0,
                );
            }
        }
        if selected {
            // For a full-ring peel band in warped mode, glow along the outer boundary rather than a self-touching seam!
            if warped_active && !part_decl.peels.is_empty() && finite_face_count == 1 {
                let outer_ring = sample_peel_outer_ring_warped(
                    parent_poly,
                    [part_decl.peels[0].node.shift.node.x, part_decl.peels[0].node.shift.node.y],
                    &active_focus_warp,
                    48,
                );
                selected_face_polys.push(outer_ring.iter().map(|&p| view.to_screen(p)).collect());
            } else {
                selected_face_polys.push(pts);
            }
        }

        if !warped_active {
            if let (Some(base_xf), Some(tname)) = (face.similarity_transform, face.matched_tile.as_deref()) {
                let eff_xf = effective_child_transform(
                    &file_snapshot,
                    studio.normalized.as_ref(),
                    &sel_key.0,
                    &sel_key.1,
                    face.index,
                    face.name.as_deref(),
                    tname,
                    base_xf,
                    &tile_map,
                );
                let world_child_xf = geom::compose_transforms(&focus_to_world, &eff_xf);
                let has_align = child_alignments
                    .get(face.index as usize)
                    .and_then(|a| a.as_ref())
                    .is_some();
                if let Some((_, child_canon)) = tile_list.iter().find(|(n, _)| n == tname) {
                    let arrow_col = if has_align {
                        Color32::from_rgb(255, 220, 90)
                    } else if show_colors {
                        Color32::from_rgba_unmultiplied(255, 255, 255, 230)
                    } else {
                        Color32::from_rgba_unmultiplied(255, 255, 255, 145)
                    };
                    draw_orientation_glyph_styled(
                        &painter,
                        &view,
                        &world_child_xf,
                        child_canon,
                        arrow_col,
                        show_colors.then_some(Color32::from_rgba_unmultiplied(8, 10, 14, 215)),
                    );
                }
            }
        }
    }

    // ── Layer 2.5: Implicit Warp Coordinate Grid, Per-Child Interior Warp Grids & Unwarped Clip Curves ─
    if !warped_active {
        // Show universal pulled-back boundary curve W^{-1}(∂T) for ANY containing shape
        // (square, triangle, pentagon, circle, curved tile) repeated smoothly across all periodic wraps!
        if let Some((ref curve, is_per_v)) = unwarped_clip_curve {
            let range = if is_per_v { wrap_v_range } else { (0, 0) };
            draw_unwarped_universal_clip_curve(
                &painter,
                &view,
                &focus_to_world,
                curve,
                range,
                show_colors,
            );
        }
    }
    if warped_active && studio.geom.show_warp_grid {
        draw_warped_coordinate_grid(&painter, &view, parent_poly, &active_focus_warp, 8, show_colors);
        if let Some(ref wctx) = bp_warp_ctx {
            for (ci, child_warp, child_canon, has_interior, is_peel) in &wctx.child_warps {
                if *has_interior && !is_peel {
                    let is_sel = studio.geom.selection == BlueprintSelection::Face(*ci)
                        || studio.rules.selected_children.contains(ci);
                    draw_child_warp_subgrid(&painter, &view, child_canon, child_warp, 7, is_sel, show_colors);
                }
            }
        }
        // Subtle nested peel rings strictly inside the central core (only seam rings, no crossing spokes!)
        for peel in &part_decl.peels {
            let shift = [peel.node.shift.node.x, peel.node.shift.node.y];
            for step in 2..=5 {
                let k = step as f64;
                let alpha = (95u8).saturating_sub((step as u8) * 16);
                let col = Color32::from_rgba_unmultiplied(175, 145, 255, alpha);
                let u_seam = if shift[0] >= 0.0 { k } else { 1.0 - k };
                let mut prev = view.to_screen(active_focus_warp.eval([u_seam, 0.0]));
                for s in 1..=36 {
                    let cur = view.to_screen(active_focus_warp.eval([u_seam, s as f64 / 36.0]));
                    painter.line_segment([prev, cur], Stroke::new(1.0, col));
                    prev = cur;
                }
            }
        }
    }

    // Draw outward perimeter glow + crisp border for selected faces after all sibling fills
    // so the glow radiates evenly across shared and outer edges in both Colors and Blueprint modes.
    for pts in &selected_face_polys {
        draw_perimeter_gradient_highlight(
            &painter,
            pts,
            11.2,
            Color32::from_rgb(105, 240, 255),
        );
        for i in 0..pts.len() {
            draw_contrasting_segment(
                &painter,
                pts[i],
                pts[(i + 1) % pts.len()],
                2.4,
                Color32::from_rgb(115, 245, 255),
                false,
                show_colors,
            );
        }
    }

    // ── Layer 3: Descendant Context Nodes (rel_depth > 0) ─────────────────────
    if !warped_active {
        for node in &local_ctx.nodes {
            if node.rel_depth <= 0 {
                continue;
            }
            let node_has_rule = has_rule_for_tile(&file_snapshot, &node.tile_name);
            if show_colors && !node_has_rule && node.rel_depth > 1 {
                continue;
            }
            draw_descendant_node(&painter, &view, node, node_has_rule, show_colors);
        }
    }

    // Draw focused face labels on top of descendant cuts so they stay legible
    for face in &preview.faces {
        let center = if face.is_peel && warped_active {
            let peel_idx = (face.index as usize).saturating_sub(finite_face_count);
            let shift = part_decl
                .peels
                .get(peel_idx)
                .map(|p| [p.node.shift.node.x, p.node.shift.node.y])
                .unwrap_or([1.0, 0.0]);
            let c0 = geom::interior_point(parent_poly);
            view.to_screen(active_focus_warp.eval([c0[0] + 14.0 * shift[0], c0[1] + 14.0 * shift[1]]))
        } else {
            canon_to_screen(geom::interior_point(&face.polygon))
        };
        let align_tag = child_alignments
            .get(face.index as usize)
            .and_then(|a| a.as_ref())
            .map(|(_, e)| format!(" [{e}]"))
            .unwrap_or_default();
        let warp_tag = bp_warp_ctx
            .as_ref()
            .and_then(|wc| wc.child_warps.iter().find(|(ci, _, _, _, _)| *ci == face.index))
            .map(|(_, _, _, has_int, is_peel)| {
                if *is_peel {
                    " [peel ∞]"
                } else if *has_int {
                    " [warped]"
                } else {
                    ""
                }
            })
            .unwrap_or(if face.is_peel { " [peel ∞]" } else { "" });
        let child_is_leaf = face
            .matched_tile
            .as_deref()
            .map_or(false, |t| !has_rule_for_tile(&file_snapshot, t));
        let leaf_tag = if child_is_leaf { " · leaf" } else { "" };
        let label = match (&face.name, &face.matched_tile) {
            (Some(nm), Some(t)) => format!("{}: {nm}{align_tag}{warp_tag}\n({t}{leaf_tag})", face.index),
            (Some(nm), None) => format!("{}: {nm}{warp_tag}\n(?)", face.index),
            (None, Some(t)) => format!("{}{align_tag}{warp_tag}\n({t}{leaf_tag})", face.index),
            (None, None) => format!("{}{warp_tag}\n(unmatched)", face.index),
        };
        let text_col = if child_is_leaf {
            Color32::from_rgb(255, 215, 125)
        } else {
            Color32::from_rgba_unmultiplied(245, 248, 255, 240)
        };
        draw_contrasting_label(
            &painter,
            center,
            egui::Align2::CENTER_CENTER,
            &label,
            egui::FontId::monospace(11.0),
            text_col,
            show_colors,
        );
    }

    // ── Layer 4: Focused Parent Tile Boundary (with curved edges if declared) ─
    let parent_pts: Vec<Pos2> = parent_poly_world.iter().map(|&p| view.to_screen(p)).collect();
    let parent_tile_curves: Vec<(usize, frac_lang::ast::EdgeCurve)> = file_snapshot
        .items
        .iter()
        .find_map(|item| match &item.node {
            frac_lang::ast::Item::Tile(t) if t.name.0.node == sel_key.0 => Some(
                t.edge_curves
                    .iter()
                    .map(|ec| (ec.node.edge_index.node as usize, ec.node.curve.clone()))
                    .collect(),
            ),
            _ => None,
        })
        .unwrap_or_default();
    let boundary_col = if studio.geom.edit_tile_shape {
        Color32::from_rgb(255, 195, 85)
    } else if !focus_has_rule {
        Color32::from_rgb(255, 195, 95)
    } else if show_colors {
        Color32::from_rgb(230, 242, 255)
    } else {
        Color32::from_rgb(165, 195, 240)
    };
    for i in 0..parent_pts.len() {
        let j = (i + 1) % parent_pts.len();
        let edge_curve = parent_tile_curves
            .iter()
            .find(|(ei, _)| *ei == i)
            .map(|(_, c)| c)
            .unwrap_or(&frac_lang::ast::EdgeCurve::Line);
        if *edge_curve != frac_lang::ast::EdgeCurve::Line || !active_focus_warp.is_pure_affine() {
            draw_curved_edge_world(
                &painter,
                &view,
                &active_focus_warp,
                parent_poly[i],
                parent_poly[j],
                edge_curve,
                2.4,
                boundary_col,
                !focus_has_rule && !studio.geom.edit_tile_shape,
                show_colors,
            );
            continue;
        }
        draw_contrasting_segment(
            &painter,
            parent_pts[i],
            parent_pts[j],
            2.4,
            boundary_col,
            !focus_has_rule && !studio.geom.edit_tile_shape,
            show_colors,
        );
    }

    // ── Layer 5: Focused Construction Guides & Cut Segments ──────────────────
    let hover_pos = resp.hover_pos();
    let hovered_vertex = hover_pos.and_then(|hp| find_nearest_vertex(&all_verts_world, &view, hp, 12.0));
    let hovered_cut = if hovered_vertex.is_none() {
        hover_pos.and_then(|hp| find_nearest_cut_warped(part_decl, &all_verts, &active_focus_warp, &view, hp, 10.0))
    } else {
        None
    };
    let hovered_guide = if hovered_vertex.is_none() && hovered_cut.is_none() {
        hover_pos.and_then(|hp| find_nearest_guide(part_decl, &all_verts_world, &view, hp, 10.0))
    } else {
        None
    };

    // Layer 5a: Dashed Construction Guide Lines (non-splitting)
    for (gi, guide) in part_decl.guides.iter().enumerate() {
        let a = all_verts_world.iter().find(|(n, _, _)| n == &guide.node.from.0.node);
        let b = all_verts_world.iter().find(|(n, _, _)| n == &guide.node.to.0.node);
        if let (Some((_, pa, _)), Some((_, pb, _))) = (a, b) {
            let sa = view.to_screen(*pa);
            let sb = view.to_screen(*pb);
            let is_sel = studio.geom.selection == BlueprintSelection::Guide(gi);
            let is_dragging_this = studio
                .geom
                .dragging_cut
                .as_ref()
                .map_or(false, |d| d.is_guide && d.cut_idx == gi);
            let is_hover_this = hovered_guide == Some(gi);
            let (col, width) = if studio.geom.tool == PartitionTool::Erase {
                (
                    Color32::from_rgb(255, 130, 120),
                    if is_hover_this { 2.8 } else { 1.8 },
                )
            } else if is_sel || is_dragging_this {
                (Color32::from_rgb(125, 245, 255), 2.8)
            } else if is_hover_this && studio.geom.tool == PartitionTool::Select {
                (Color32::from_rgb(175, 230, 255), 2.4)
            } else {
                (Color32::from_rgba_unmultiplied(150, 200, 255, 210), 1.7)
            };
            draw_contrasting_segment(&painter, sa, sb, width, col, true, show_colors);
        }
    }

    // Layer 5b: Face-Splitting Cut Segments
    for (ci, cut) in part_decl.cuts.iter().enumerate() {
        let a = all_verts_world.iter().find(|(n, _, _)| n == &cut.node.from.0.node);
        let b = all_verts_world.iter().find(|(n, _, _)| n == &cut.node.to.0.node);
        if let (Some((_, pa, ka)), Some((_, pb, kb))) = (a, b) {
            let sa = view.to_screen(*pa);
            let sb = view.to_screen(*pb);
            let is_sel = studio.geom.selection == BlueprintSelection::Cut(ci)
                || studio.geom.multi_cuts.contains(&ci);
            let is_dragging_this = studio
                .geom
                .dragging_cut
                .as_ref()
                .map_or(false, |d| !d.is_guide && d.cut_idx == ci);
            let is_hover_this = hovered_cut == Some(ci);
            let movable = ka.is_some() && kb.is_some();

            let (col, width) = if studio.geom.tool == PartitionTool::Erase {
                (Color32::from_rgb(255, 125, 105), if is_hover_this { 3.6 } else { 2.4 })
            } else if is_sel || is_dragging_this {
                (Color32::from_rgb(95, 240, 255), 3.6)
            } else if is_hover_this && studio.geom.tool == PartitionTool::Select {
                (
                    if movable { Color32::from_rgb(150, 235, 255) } else { Color32::from_rgb(255, 220, 145) },
                    3.2,
                )
            } else {
                (Color32::from_rgb(255, 218, 110), 2.4)
            };
            let ca = all_verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node).map(|(_, p, _)| *p);
            let cb = all_verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node).map(|(_, p, _)| *p);
            if cut.node.curve != frac_lang::ast::EdgeCurve::Line || !active_focus_warp.is_pure_affine() {
                if let (Some(pca), Some(pcb)) = (ca, cb) {
                    draw_curved_edge_world(
                        &painter,
                        &view,
                        &active_focus_warp,
                        pca,
                        pcb,
                        &cut.node.curve,
                        width,
                        col,
                        false,
                        show_colors,
                    );
                } else {
                    draw_contrasting_segment(&painter, sa, sb, width, col, false, show_colors);
                }
            } else {
                draw_contrasting_segment(&painter, sa, sb, width, col, false, show_colors);
            }

            // Interactive on-canvas arc bulge diamond handle (drag perpendicular to bend cut into an arc!)
            let is_dragging_bulge = studio.geom.dragging_cut_bulge == Some(ci);
            if is_sel || is_dragging_bulge || (is_hover_this && studio.geom.tool == PartitionTool::Select) {
                if let (Some(pca), Some(pcb)) = (ca, cb) {
                    let ce = ast_curve_to_warp(pca, pcb, &cut.node.curve);
                    let mid_sp = view.to_screen(active_focus_warp.eval(ce.eval(0.5)));
                    let r = if is_dragging_bulge { 7.0 } else { 5.5 };
                    let diamond = vec![
                        mid_sp + Vec2::new(0.0, -r),
                        mid_sp + Vec2::new(r, 0.0),
                        mid_sp + Vec2::new(0.0, r),
                        mid_sp + Vec2::new(-r, 0.0),
                    ];
                    let fill = if is_dragging_bulge {
                        Color32::from_rgb(255, 120, 235)
                    } else {
                        Color32::from_rgb(240, 145, 255)
                    };
                    painter.add(egui::Shape::convex_polygon(
                        diamond,
                        fill,
                        Stroke::new(1.5, Color32::from_rgb(15, 18, 26)),
                    ));
                }
            }

            if movable
                && !is_dragging_bulge
                && (is_sel || is_dragging_this || (is_hover_this && studio.geom.tool == PartitionTool::Select))
            {
                let d = sb - sa;
                let len = d.length();
                if len > 18.0 {
                    let mid = (sa + sb.to_vec2()) * 0.5;
                    let perp = Vec2::new(-d.y / len, d.x / len);
                    let tick_col = Color32::from_rgba_unmultiplied(110, 240, 255, 230);
                    draw_contrasting_segment(
                        &painter,
                        mid - perp * 8.0,
                        mid + perp * 8.0,
                        1.8,
                        tick_col,
                        false,
                        show_colors,
                    );
                    if show_colors {
                        painter.circle_filled(mid, 4.8, Color32::from_rgba_unmultiplied(8, 10, 14, 220));
                    }
                    painter.circle_filled(mid, 3.3, tick_col);
                }
            }
        }
    }

    // ── Layer 6: Focused Vertices (Canonical + Edge + Interior + Aux) ─────────
    for (idx_all, (name, wp, kind)) in all_verts_world.iter().enumerate() {
        let sp = view.to_screen(*wp);
        let is_hover = hovered_vertex.as_deref() == Some(name.as_str());
        let is_picked = studio.geom.cut_start_vertex.as_deref() == Some(name.as_str())
            || studio.geom.parallel_through_vert.as_deref() == Some(name.as_str())
            || studio.geom.picked_verts.iter().any(|v| v == name);
        let is_canon = kind.is_none();
        let is_pinned = is_canon && studio.geom.is_tile_vertex_pinned(&sel_key.0, idx_all);
        let is_sel = match &studio.geom.selection {
            BlueprintSelection::CanonicalVertex(vi) => is_canon && *vi == idx_all,
            BlueprintSelection::PartVertex(vn) => !is_canon && vn == name,
            _ => false,
        } || studio.geom.multi_verts.contains(name);

        let base_col = match kind {
            None if studio.geom.edit_tile_shape && idx_all == 0 => Color32::from_rgb(255, 210, 85),
            None if studio.geom.edit_tile_shape => Color32::from_rgb(255, 165, 70),
            None => Color32::from_rgb(110, 170, 255),
            Some(VertexKind::Edge) => Color32::from_rgb(90, 225, 145),
            Some(VertexKind::Interior) => Color32::from_rgb(250, 185, 75),
            Some(VertexKind::Aux) => Color32::from_rgb(205, 130, 255),
        };
        let radius = if is_canon && studio.geom.edit_tile_shape {
            if is_hover || is_sel { 7.5 } else { 6.2 }
        } else if is_hover || is_picked || is_sel {
            6.8
        } else {
            5.0
        };
        if *kind == Some(VertexKind::Aux) {
            let d = radius + 1.0;
            if show_colors {
                let d_out = d + 2.2;
                let outer = vec![
                    Pos2::new(sp.x, sp.y - d_out),
                    Pos2::new(sp.x + d_out, sp.y),
                    Pos2::new(sp.x, sp.y + d_out),
                    Pos2::new(sp.x - d_out, sp.y),
                ];
                painter.add(egui::Shape::convex_polygon(
                    outer,
                    Color32::from_rgba_unmultiplied(8, 10, 14, 230),
                    Stroke::NONE,
                ));
            }
            let diamond = vec![
                Pos2::new(sp.x, sp.y - d),
                Pos2::new(sp.x + d, sp.y),
                Pos2::new(sp.x, sp.y + d),
                Pos2::new(sp.x - d, sp.y),
            ];
            painter.add(egui::Shape::convex_polygon(
                diamond,
                base_col,
                Stroke::new(1.4, Color32::WHITE),
            ));
        } else {
            if show_colors {
                // High-contrast 3-ring CAD vertex handle (dark outer halo + white ring + colored core)
                painter.circle_filled(sp, radius + 2.2, Color32::from_rgba_unmultiplied(8, 10, 14, 230));
                painter.circle_filled(sp, radius + 0.9, Color32::WHITE);
                painter.circle_filled(sp, (radius - 0.5).max(2.5), base_col);
            } else {
                painter.circle_filled(sp, radius, base_col);
            }
        }
        if is_picked || is_sel {
            if show_colors {
                painter.circle_stroke(sp, radius + 4.4, Stroke::new(3.2, Color32::from_rgba_unmultiplied(8, 10, 14, 220)));
            }
            painter.circle_stroke(sp, radius + 3.5, Stroke::new(2.0, Color32::WHITE));
        } else if is_hover {
            if show_colors {
                painter.circle_stroke(sp, radius + 3.4, Stroke::new(2.8, Color32::from_rgba_unmultiplied(8, 10, 14, 210)));
            }
            painter.circle_stroke(sp, radius + 2.5, Stroke::new(1.5, Color32::WHITE));
        }
        if is_pinned {
            // Crisp amber diamond pin marker around pinned canonical corner
            let d = radius + 5.0;
            let diamond = vec![
                Pos2::new(sp.x, sp.y - d),
                Pos2::new(sp.x + d, sp.y),
                Pos2::new(sp.x, sp.y + d),
                Pos2::new(sp.x - d, sp.y),
            ];
            painter.add(egui::Shape::closed_line(
                diamond,
                Stroke::new(1.8, Color32::from_rgb(255, 95, 95)),
            ));
        }
        let lbl = if is_pinned { format!("{name} [pin]") } else { name.clone() };
        draw_contrasting_label(
            &painter,
            sp + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            &lbl,
            egui::FontId::monospace(10.5),
            Color32::from_gray(238),
            show_colors,
        );
    }

    // Helper closure to resolve a canonical vertex position by name
    let canon_pos_of = |vname: &str| -> Option<[f64; 2]> {
        all_verts.iter().find(|(n, _, _)| n == vname).map(|(_, p, _)| *p)
    };
    let preview_line_stroke = |emit: ConstructOutput| -> (Color32, bool) {
        match emit {
            ConstructOutput::Cut => (Color32::from_rgb(135, 255, 175), false),
            ConstructOutput::Guide => (Color32::from_rgb(145, 215, 255), true),
            ConstructOutput::PointOnly => (Color32::from_rgba_unmultiplied(180, 195, 220, 130), true),
        }
    };

    // ── Layer 7: Tool Hover Previews & Active Construction Guides ─────────────
    // Draw persistent picked lines/circles even if cursor momentarily leaves canvas
    if let Some((ref la, ref lb)) = studio.geom.picked_line {
        if let (Some(pa), Some(pb)) = (canon_pos_of(la), canon_pos_of(lb)) {
            painter.line_segment(
                [canon_to_screen(pa), canon_to_screen(pb)],
                Stroke::new(3.0, Color32::from_rgb(100, 235, 255)),
            );
        }
    }
    if studio.geom.tool == PartitionTool::Compass && studio.geom.picked_verts.len() >= 2 {
        if let (Some(c1), Some(r1p)) = (
            canon_pos_of(&studio.geom.picked_verts[0]),
            canon_pos_of(&studio.geom.picked_verts[1]),
        ) {
            let r1 = geom::dist(c1, r1p);
            draw_dashed_canon_circle(
                &painter,
                c1,
                r1,
                &canon_to_screen,
                Stroke::new(1.8, Color32::from_rgba_unmultiplied(135, 225, 255, 210)),
            );
            if studio.geom.picked_verts.len() >= 4 {
                if let (Some(c2), Some(r2p)) = (
                    canon_pos_of(&studio.geom.picked_verts[2]),
                    canon_pos_of(&studio.geom.picked_verts[3]),
                ) {
                    let r2 = geom::dist(c2, r2p);
                    draw_dashed_canon_circle(
                        &painter,
                        c2,
                        r2,
                        &canon_to_screen,
                        Stroke::new(1.8, Color32::from_rgba_unmultiplied(215, 155, 255, 215)),
                    );
                }
            }
        }
    }

    if let Some(hp) = hover_pos {
        match studio.geom.tool {
            PartitionTool::AddEdgePt => {
                let w_canon = screen_to_canon(hp);
                if let Some(snapped) = project_onto_boundary(w_canon, parent_poly, studio.geom.snap) {
                    let sp = canon_to_screen(snapped);
                    painter.circle_stroke(sp, 7.5, Stroke::new(2.0, Color32::from_rgb(90, 240, 150)));
                }
            }
            PartitionTool::AddInteriorPt => {
                let (w_canon, hit_ctx, hit_curve) = snap_canon_with_clip_curve(
                    hp,
                    &world_to_focus,
                    &focus_to_world,
                    &context_snap_pts,
                    unwarped_clip_curve.as_ref().map(|(c, pv)| (c.as_slice(), *pv)),
                    wrap_v_range,
                    &view,
                    studio.geom.snap,
                );
                let sp = canon_to_screen(w_canon);
                let col = if hit_curve {
                    Color32::from_rgb(255, 205, 70)
                } else if hit_ctx {
                    Color32::from_rgb(245, 115, 255)
                } else {
                    Color32::from_rgb(255, 200, 90)
                };
                painter.circle_stroke(sp, if hit_curve { 9.0 } else { 7.5 }, Stroke::new(2.2, col));
                if hit_curve {
                    draw_contrasting_label(
                        &painter,
                        sp + Vec2::new(10.0, -10.0),
                        egui::Align2::LEFT_BOTTOM,
                        "∂T curve",
                        egui::FontId::monospace(10.0),
                        col,
                        show_colors,
                    );
                }
            }
            PartitionTool::AddAuxPt => {
                let (w_canon, hit_ctx, hit_curve) = snap_canon_with_clip_curve(
                    hp,
                    &world_to_focus,
                    &focus_to_world,
                    &context_snap_pts,
                    unwarped_clip_curve.as_ref().map(|(c, pv)| (c.as_slice(), *pv)),
                    wrap_v_range,
                    &view,
                    studio.geom.snap,
                );
                let sp = canon_to_screen(w_canon);
                let col = if hit_curve {
                    Color32::from_rgb(255, 205, 70)
                } else if hit_ctx {
                    Color32::from_rgb(255, 145, 255)
                } else {
                    Color32::from_rgb(205, 130, 255)
                };
                let d = 7.5;
                painter.add(egui::Shape::closed_line(
                    vec![
                        Pos2::new(sp.x, sp.y - d),
                        Pos2::new(sp.x + d, sp.y),
                        Pos2::new(sp.x, sp.y + d),
                        Pos2::new(sp.x - d, sp.y),
                    ],
                    Stroke::new(2.0, col),
                ));
                if hit_curve {
                    draw_contrasting_label(
                        &painter,
                        sp + Vec2::new(10.0, -10.0),
                        egui::Align2::LEFT_BOTTOM,
                        "∂T curve",
                        egui::FontId::monospace(10.0),
                        col,
                        show_colors,
                    );
                }
            }
            PartitionTool::DrawCut => {
                if let Some(start_name) = &studio.geom.cut_start_vertex {
                    if let Some((_, pa, _)) = all_verts_world.iter().find(|(n, _, _)| n == start_name) {
                        let end_pos = hovered_vertex
                            .as_ref()
                            .and_then(|hn| all_verts_world.iter().find(|(n, _, _)| n == hn))
                            .map(|(_, pb, _)| view.to_screen(*pb))
                            .unwrap_or(hp);
                        painter.line_segment(
                            [view.to_screen(*pa), end_pos],
                            Stroke::new(2.2, Color32::from_rgba_unmultiplied(255, 235, 130, 210)),
                        );
                    }
                }
            }
            PartitionTool::DrawGuide => {
                if let Some(start_name) = &studio.geom.cut_start_vertex {
                    if let Some((_, pa, _)) = all_verts_world.iter().find(|(n, _, _)| n == start_name) {
                        let end_pos = hovered_vertex
                            .as_ref()
                            .and_then(|hn| all_verts_world.iter().find(|(n, _, _)| n == hn))
                            .map(|(_, pb, _)| view.to_screen(*pb))
                            .unwrap_or_else(|| {
                                let (wc, _) = snap_canon_with_context(
                                    hp,
                                    &world_to_focus,
                                    &context_snap_pts,
                                    &view,
                                    studio.geom.snap,
                                );
                                canon_to_screen(wc)
                            });
                        draw_dashed_segment(
                            &painter,
                            view.to_screen(*pa),
                            end_pos,
                            7.0,
                            5.0,
                            Stroke::new(2.0, Color32::from_rgb(140, 225, 255)),
                        );
                    }
                }
            }
            PartitionTool::Midpoint => {
                if let Some(start_name) = &studio.geom.cut_start_vertex {
                    if let Some(pa) = canon_pos_of(start_name) {
                        if let Some(pb) = hovered_vertex.as_deref().and_then(canon_pos_of) {
                            let m = geom::lerp(pa, pb, 0.5);
                            draw_dashed_segment(
                                &painter,
                                canon_to_screen(pa),
                                canon_to_screen(pb),
                                6.0,
                                4.0,
                                Stroke::new(1.8, Color32::from_rgb(130, 235, 255)),
                            );
                            painter.circle_filled(canon_to_screen(m), 5.5, Color32::from_rgb(135, 255, 175));
                        }
                    }
                } else if hovered_vertex.is_none() {
                    if let Some(((la, _), (lb, _))) =
                        find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, hp)
                    {
                        if let (Some(pa), Some(pb)) = (canon_pos_of(&la), canon_pos_of(&lb)) {
                            let m = geom::lerp(pa, pb, 0.5);
                            painter.line_segment(
                                [canon_to_screen(pa), canon_to_screen(pb)],
                                Stroke::new(2.8, Color32::from_rgba_unmultiplied(110, 230, 255, 180)),
                            );
                            painter.circle_filled(canon_to_screen(m), 5.5, Color32::from_rgb(135, 255, 175));
                        }
                    }
                }
            }
            PartitionTool::Foot => {
                if let Some(start_name) = &studio.geom.cut_start_vertex {
                    if let Some(pa_canon) = canon_pos_of(start_name) {
                        if let Some(((la_name, _), (lb_name, _))) =
                            find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, hp)
                        {
                            if let (Some(la_p), Some(lb_p)) = (canon_pos_of(&la_name), canon_pos_of(&lb_name)) {
                                let ab = geom::sub(lb_p, la_p);
                                let lsq = geom::dot(ab, ab);
                                if lsq > 1e-12 {
                                    let t = geom::dot(geom::sub(pa_canon, la_p), ab) / lsq;
                                    let foot_canon = geom::add(la_p, geom::scale(ab, t));
                                    let sa = canon_to_screen(pa_canon);
                                    let sf = canon_to_screen(foot_canon);
                                    let (lcol, dashed) = preview_line_stroke(studio.geom.construct_output);
                                    painter.line_segment(
                                        [canon_to_screen(la_p), canon_to_screen(lb_p)],
                                        Stroke::new(3.0, Color32::from_rgba_unmultiplied(110, 230, 255, 190)),
                                    );
                                    if dashed {
                                        draw_dashed_segment(&painter, sa, sf, 6.0, 4.0, Stroke::new(2.0, lcol));
                                    } else {
                                        painter.line_segment([sa, sf], Stroke::new(2.0, lcol));
                                    }
                                    painter.circle_filled(sf, 5.2, lcol);
                                }
                            }
                        }
                    }
                }
            }
            PartitionTool::Intersect => {
                if let Some(((lc, _), (ld, _))) =
                    find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, hp)
                {
                    if let (Some(pc), Some(pd)) = (canon_pos_of(&lc), canon_pos_of(&ld)) {
                        painter.line_segment(
                            [canon_to_screen(pc), canon_to_screen(pd)],
                            Stroke::new(2.8, Color32::from_rgba_unmultiplied(135, 235, 255, 200)),
                        );
                        if let Some((ref la, ref lb)) = studio.geom.picked_line {
                            if let (Some(pa), Some(pb)) = (canon_pos_of(la), canon_pos_of(lb)) {
                                if let Some(hit) = preview_line_intersection(pa, pb, pc, pd) {
                                    let sh = canon_to_screen(hit);
                                    draw_dashed_segment(
                                        &painter,
                                        canon_to_screen(pa),
                                        sh,
                                        5.0,
                                        4.0,
                                        Stroke::new(1.3, Color32::from_rgba_unmultiplied(140, 225, 255, 140)),
                                    );
                                    draw_dashed_segment(
                                        &painter,
                                        canon_to_screen(pc),
                                        sh,
                                        5.0,
                                        4.0,
                                        Stroke::new(1.3, Color32::from_rgba_unmultiplied(140, 225, 255, 140)),
                                    );
                                    painter.circle_filled(sh, 5.5, Color32::from_rgb(135, 255, 175));
                                    painter.circle_stroke(sh, 9.0, Stroke::new(1.6, Color32::WHITE));
                                }
                            }
                        }
                    }
                }
            }
            PartitionTool::Parallel => {
                if studio.geom.picked_line.is_none() {
                    if let Some(((la, _), (lb, _))) =
                        find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, hp)
                    {
                        if let (Some(pa), Some(pb)) = (canon_pos_of(&la), canon_pos_of(&lb)) {
                            painter.line_segment(
                                [canon_to_screen(pa), canon_to_screen(pb)],
                                Stroke::new(2.8, Color32::from_rgba_unmultiplied(110, 230, 255, 195)),
                            );
                        }
                    }
                } else if let (Some((ref ra, ref rb)), Some(ref through_v)) =
                    (&studio.geom.picked_line, &studio.geom.parallel_through_vert)
                {
                    if let (Some(pa), Some(pb), Some(pt)) =
                        (canon_pos_of(ra), canon_pos_of(rb), canon_pos_of(through_v))
                    {
                        if let Some(((e0, _), (e1, _))) =
                            find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, hp)
                        {
                            if let (Some(pe0), Some(pe1)) = (canon_pos_of(&e0), canon_pos_of(&e1)) {
                                painter.line_segment(
                                    [canon_to_screen(pe0), canon_to_screen(pe1)],
                                    Stroke::new(2.8, Color32::from_rgba_unmultiplied(150, 235, 255, 190)),
                                );
                                if let Some(hit) = preview_parallel_hit(pt, pa, pb, pe0, pe1) {
                                    let (lcol, dashed) = preview_line_stroke(studio.geom.construct_output);
                                    let s0 = canon_to_screen(pt);
                                    let s1 = canon_to_screen(hit);
                                    if dashed {
                                        draw_dashed_segment(&painter, s0, s1, 6.0, 4.0, Stroke::new(2.0, lcol));
                                    } else {
                                        painter.line_segment([s0, s1], Stroke::new(2.0, lcol));
                                    }
                                    painter.circle_filled(s1, 5.2, lcol);
                                }
                            }
                        }
                    }
                }
            }
            PartitionTool::Bisector => {
                let pv = &studio.geom.picked_verts;
                if pv.len() == 1 {
                    if let Some(pa) = canon_pos_of(&pv[0]) {
                        let end_s = hovered_vertex
                            .as_deref()
                            .and_then(canon_pos_of)
                            .map(&canon_to_screen)
                            .unwrap_or(hp);
                        draw_dashed_segment(
                            &painter,
                            canon_to_screen(pa),
                            end_s,
                            6.0,
                            4.0,
                            Stroke::new(1.8, Color32::from_rgb(150, 225, 255)),
                        );
                    }
                } else if pv.len() == 2 {
                    if let (Some(pa), Some(pb)) = (canon_pos_of(&pv[0]), canon_pos_of(&pv[1])) {
                        let sa = canon_to_screen(pa);
                        let sb = canon_to_screen(pb);
                        painter.line_segment([sa, sb], Stroke::new(2.2, Color32::from_rgb(130, 225, 255)));
                        if let Some(pc) = hovered_vertex.as_deref().and_then(canon_pos_of) {
                            let sc = canon_to_screen(pc);
                            painter.line_segment([sb, sc], Stroke::new(2.2, Color32::from_rgb(130, 225, 255)));
                            if let Some(hit) = preview_angle_bisector_hit(pa, pb, pc) {
                                let sh = canon_to_screen(hit);
                                let (lcol, dashed) = preview_line_stroke(studio.geom.construct_output);
                                if dashed {
                                    draw_dashed_segment(&painter, sb, sh, 6.0, 4.0, Stroke::new(2.2, lcol));
                                } else {
                                    painter.line_segment([sb, sh], Stroke::new(2.2, lcol));
                                }
                                painter.circle_filled(sh, 5.2, lcol);
                            }
                        } else {
                            draw_dashed_segment(
                                &painter,
                                sb,
                                hp,
                                6.0,
                                4.0,
                                Stroke::new(1.6, Color32::from_rgba_unmultiplied(150, 225, 255, 160)),
                            );
                        }
                    }
                }
            }
            PartitionTool::Compass => {
                let pv = &studio.geom.picked_verts;
                if pv.len() == 1 {
                    if let Some(c1) = canon_pos_of(&pv[0]) {
                        let r_pt = hovered_vertex
                            .as_deref()
                            .and_then(canon_pos_of)
                            .unwrap_or_else(|| screen_to_canon(hp));
                        let r = geom::dist(c1, r_pt);
                        if r > 1e-6 {
                            draw_dashed_canon_circle(
                                &painter,
                                c1,
                                r,
                                &canon_to_screen,
                                Stroke::new(1.6, Color32::from_rgba_unmultiplied(135, 225, 255, 195)),
                            );
                        }
                    }
                } else if pv.len() == 2 && hovered_vertex.is_none() {
                    // Preview Circle × Line intersections when hovering a segment
                    if let (Some(c1), Some(r1p)) = (canon_pos_of(&pv[0]), canon_pos_of(&pv[1])) {
                        let rad = geom::dist(c1, r1p);
                        if let Some(((la, _), (lb, _))) =
                            find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, hp)
                        {
                            if let (Some(pa), Some(pb)) = (canon_pos_of(&la), canon_pos_of(&lb)) {
                                painter.line_segment(
                                    [canon_to_screen(pa), canon_to_screen(pb)],
                                    Stroke::new(2.6, Color32::from_rgba_unmultiplied(130, 230, 255, 185)),
                                );
                                if let Some((neg_pt, pos_pt)) = preview_circle_line_hits(c1, rad, pa, pb) {
                                    let s_neg = canon_to_screen(neg_pt);
                                    let s_pos = canon_to_screen(pos_pt);
                                    let pick_pos = s_pos.distance(hp) <= s_neg.distance(hp);
                                    let chosen = if pick_pos { s_pos } else { s_neg };
                                    let other = if pick_pos { s_neg } else { s_pos };
                                    let (lcol, dashed) = preview_line_stroke(studio.geom.construct_output);
                                    if dashed {
                                        draw_dashed_segment(&painter, canon_to_screen(c1), chosen, 6.0, 4.0, Stroke::new(1.8, lcol));
                                    } else {
                                        painter.line_segment([canon_to_screen(c1), chosen], Stroke::new(1.8, lcol));
                                    }
                                    painter.circle_filled(other, 4.0, Color32::from_rgba_unmultiplied(180, 200, 230, 150));
                                    painter.circle_filled(chosen, 5.8, lcol);
                                    painter.circle_stroke(chosen, 9.0, Stroke::new(1.6, Color32::WHITE));
                                }
                            }
                        }
                    }
                } else if pv.len() == 3 {
                    if let (Some(c1), Some(r1p), Some(c2)) =
                        (canon_pos_of(&pv[0]), canon_pos_of(&pv[1]), canon_pos_of(&pv[2]))
                    {
                        let r2_pt = hovered_vertex
                            .as_deref()
                            .and_then(canon_pos_of)
                            .unwrap_or_else(|| screen_to_canon(hp));
                        let r1 = geom::dist(c1, r1p);
                        let r2 = geom::dist(c2, r2_pt);
                        if r2 > 1e-6 {
                            draw_dashed_canon_circle(
                                &painter,
                                c2,
                                r2,
                                &canon_to_screen,
                                Stroke::new(1.6, Color32::from_rgba_unmultiplied(215, 155, 255, 200)),
                            );
                            if let Some((neg_pt, pos_pt)) = preview_circle_circle_hits(c1, r1, c2, r2) {
                                painter.circle_filled(canon_to_screen(neg_pt), 4.8, Color32::from_rgb(135, 255, 175));
                                painter.circle_filled(canon_to_screen(pos_pt), 4.8, Color32::from_rgb(135, 255, 175));
                            }
                        }
                    }
                } else if pv.len() == 4 {
                    if let (Some(c1), Some(r1p), Some(c2), Some(r2p)) = (
                        canon_pos_of(&pv[0]),
                        canon_pos_of(&pv[1]),
                        canon_pos_of(&pv[2]),
                        canon_pos_of(&pv[3]),
                    ) {
                        let r1 = geom::dist(c1, r1p);
                        let r2 = geom::dist(c2, r2p);
                        if let Some((neg_pt, pos_pt)) = preview_circle_circle_hits(c1, r1, c2, r2) {
                            let s_neg = canon_to_screen(neg_pt);
                            let s_pos = canon_to_screen(pos_pt);
                            let pick_pos = s_pos.distance(hp) <= s_neg.distance(hp);
                            let chosen = if pick_pos { s_pos } else { s_neg };
                            let other = if pick_pos { s_neg } else { s_pos };
                            let (lcol, dashed) = preview_line_stroke(studio.geom.construct_output);
                            for c_pt in [c1, c2] {
                                if dashed {
                                    draw_dashed_segment(&painter, canon_to_screen(c_pt), chosen, 6.0, 4.0, Stroke::new(1.8, lcol));
                                } else {
                                    painter.line_segment([canon_to_screen(c_pt), chosen], Stroke::new(1.8, lcol));
                                }
                            }
                            painter.circle_filled(other, 4.2, Color32::from_rgba_unmultiplied(180, 200, 230, 160));
                            painter.circle_filled(chosen, 6.0, lcol);
                            painter.circle_stroke(chosen, 9.5, Stroke::new(1.8, Color32::WHITE));
                        }
                    }
                }
            }
            PartitionTool::RotatePt => {
                if let Some(origin_name) = &studio.geom.cut_start_vertex {
                    if let Some(po) = canon_pos_of(origin_name) {
                        let so = canon_to_screen(po);
                        painter.circle_stroke(so, 10.5, Stroke::new(1.8, Color32::from_rgb(255, 210, 105)));
                        if let Some(target_name) = hovered_vertex.as_deref() {
                            if target_name != origin_name {
                                if let Some(pt) = canon_pos_of(target_name) {
                                    let rot_pt = preview_rotated_point(po, pt, studio.geom.rotate_angle_deg);
                                    let sr = canon_to_screen(rot_pt);
                                    let (lcol, dashed) = preview_line_stroke(studio.geom.construct_output);
                                    // Draw arc sweep from target to rotated point
                                    let steps = 20;
                                    let mut prev = canon_to_screen(pt);
                                    for s in 1..=steps {
                                        let ang = studio.geom.rotate_angle_deg * (s as f64 / steps as f64);
                                        let cur = canon_to_screen(preview_rotated_point(po, pt, ang));
                                        if s % 2 == 1 {
                                            painter.line_segment(
                                                [prev, cur],
                                                Stroke::new(1.6, Color32::from_rgba_unmultiplied(255, 220, 115, 190)),
                                            );
                                        }
                                        prev = cur;
                                    }
                                    if dashed {
                                        draw_dashed_segment(&painter, so, sr, 6.0, 4.0, Stroke::new(2.0, lcol));
                                    } else {
                                        painter.line_segment([so, sr], Stroke::new(2.0, lcol));
                                    }
                                    painter.circle_filled(sr, 5.5, lcol);
                                    painter.circle_stroke(sr, 8.5, Stroke::new(1.5, Color32::WHITE));
                                }
                            }
                        }
                    }
                }
            }
            PartitionTool::StampTile => {
                let snap_pt = snap_stamp_anchor(
                    hp,
                    &all_verts,
                    &all_verts_world,
                    &context_snap_pts,
                    parent_poly,
                    &parent_poly_world,
                    &world_to_focus,
                    &view,
                    studio.geom.snap,
                );
                let sp = canon_to_screen(snap_pt);
                painter.circle_stroke(sp, 7.5, Stroke::new(2.0, Color32::from_rgb(130, 240, 255)));
                if let Some(p0) = studio.geom.stamp_start_pt {
                    let s0 = canon_to_screen(p0);
                    painter.circle_filled(s0, 5.5, Color32::from_rgb(130, 240, 255));
                    if let Some((_, stamp_canon)) = tile_list.iter().find(|(n, _)| n == &studio.geom.stamp_tile) {
                        if let Some(ghost) = compute_stamp_polygon(
                            stamp_canon,
                            studio.geom.stamp_edge_idx,
                            studio.geom.stamp_flipped,
                            p0,
                            snap_pt,
                        ) {
                            let gpts: Vec<Pos2> = ghost.iter().map(|&p| canon_to_screen(p)).collect();
                            painter.add(egui::Shape::convex_polygon(
                                gpts.clone(),
                                Color32::from_rgba_unmultiplied(100, 225, 255, 58),
                                Stroke::new(2.2, Color32::from_rgb(120, 235, 255)),
                            ));
                            // Highlight the anchor edge p0 -> snap_pt
                            painter.line_segment([s0, sp], Stroke::new(3.2, Color32::from_rgb(255, 220, 100)));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // ── Layer 7.5: Interactive Fundamental-Cell Placement Overlay & Handle Dragging ─
    let placement_consumed_pointer = if let Some(ref mut place) = studio.geom.warp_cell_placement {
        let c_scr = canon_to_screen(place.center);
        let rim_canon = [
            place.center[0] + place.radius * place.angle_offset.cos(),
            place.center[1] + place.radius * place.angle_offset.sin(),
        ];
        let rim_scr = canon_to_screen(rim_canon);

        // Compute live clipping geometry plan (exact intersections with ∂T + interior curved cuts!)
        let clip_plan = super::warp_ui::compute_warp_cell_clip_preview(
            parent_poly,
            place.center,
            place.radius,
            place.angle_offset,
        );

        // Draw faint dashed outer cell boundary (shows full cell extent, including portion clipped outside ∂T)
        let r_outer = place.radius.max(0.02);
        let r_inner = if place.warp_kind == "polar" || place.warp_kind == "concentric" {
            r_outer * 0.20
        } else {
            r_outer * (-place.growth.abs().max(0.15)).exp()
        };
        let outer_segs = 72usize;
        for i in 0..outer_segs {
            if i % 2 != 0 {
                continue;
            }
            let a0 = std::f64::consts::TAU * (i as f64 / outer_segs as f64);
            let a1 = std::f64::consts::TAU * ((i + 1) as f64 / outer_segs as f64);
            let p0 = canon_to_screen([place.center[0] + r_outer * a0.cos(), place.center[1] + r_outer * a0.sin()]);
            let p1 = canon_to_screen([place.center[0] + r_outer * a1.cos(), place.center[1] + r_outer * a1.sin()]);
            painter.line_segment(
                [p0, p1],
                Stroke::new(1.5, Color32::from_rgba_unmultiplied(255, 205, 80, 115)),
            );
        }
        // Inner ring & spiral/radial spokes clipped visually to inside `parent_poly`
        let inner_segs = 48usize;
        for i in 0..inner_segs {
            let a0 = std::f64::consts::TAU * (i as f64 / inner_segs as f64);
            let a1 = std::f64::consts::TAU * ((i + 1) as f64 / inner_segs as f64);
            let q0 = [place.center[0] + r_inner * a0.cos(), place.center[1] + r_inner * a0.sin()];
            let q1 = [place.center[0] + r_inner * a1.cos(), place.center[1] + r_inner * a1.sin()];
            let qm = [0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1])];
            if point_in_poly_2d(qm, parent_poly) {
                painter.line_segment(
                    [canon_to_screen(q0), canon_to_screen(q1)],
                    Stroke::new(1.3, Color32::from_rgba_unmultiplied(100, 230, 255, 165)),
                );
            }
        }
        for k in 0..8 {
            let v0 = k as f64 / 8.0;
            let mut prev_c: Option<[f64; 2]> = None;
            for s in 0..=16 {
                let u = s as f64 / 16.0;
                let r = if place.warp_kind == "polar" || place.warp_kind == "concentric" {
                    r_outer * (1.0 - u) + r_inner * u
                } else {
                    r_outer * (-place.growth.abs().max(0.15) * u).exp()
                };
                let ang = place.angle_offset + std::f64::consts::TAU * (v0 + place.turns * u);
                let qc = [place.center[0] + r * ang.cos(), place.center[1] + r * ang.sin()];
                if let Some(pc) = prev_c {
                    let qm = [0.5 * (pc[0] + qc[0]), 0.5 * (pc[1] + qc[1])];
                    if point_in_poly_2d(qm, parent_poly) {
                        painter.line_segment(
                            [canon_to_screen(pc), canon_to_screen(qc)],
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(140, 220, 255, 115)),
                        );
                    }
                }
                prev_c = Some(qc);
            }
        }

        // Draw planned carved clipping cuts in bold glowing gold!
        for &(from_ref, to_ref, bulge) in &clip_plan.cuts {
            let pa = clip_plan.resolve_pt(from_ref, parent_poly);
            let pb = clip_plan.resolve_pt(to_ref, parent_poly);
            let is_curved = bulge.abs() > 1e-6;
            let edge = if is_curved {
                frac_lang::warp::CurveEdge::Arc { a: pa, b: pb, bulge }
            } else {
                frac_lang::warp::CurveEdge::Line { a: pa, b: pb }
            };
            let steps = if is_curved { 24 } else { 2 };
            let pts: Vec<Pos2> = (0..=steps)
                .map(|s| canon_to_screen(edge.eval(s as f64 / steps as f64)))
                .collect();
            let aura_col = if is_curved {
                Color32::from_rgba_unmultiplied(255, 195, 55, 78)
            } else {
                Color32::from_rgba_unmultiplied(120, 235, 255, 65)
            };
            let core_col = if is_curved {
                Color32::from_rgb(255, 220, 75)
            } else {
                Color32::from_rgb(130, 240, 255)
            };
            painter.add(egui::Shape::line(pts.clone(), Stroke::new(6.5, aura_col)));
            painter.add(egui::Shape::line(pts, Stroke::new(2.8, core_col)));
        }

        // Draw crisp intersection dots on ∂T (green) and interior split points (cyan)
        for &(_, _, pos, _) in &clip_plan.boundary_hits {
            let sp = canon_to_screen(pos);
            painter.circle_filled(sp, 5.2, Color32::from_rgb(80, 255, 145));
            painter.circle_stroke(sp, 5.2, Stroke::new(1.5, Color32::from_rgb(12, 24, 18)));
        }
        for &pos in &clip_plan.interior_pts {
            let sp = canon_to_screen(pos);
            painter.circle_filled(sp, 4.5, Color32::from_rgb(100, 235, 255));
            painter.circle_stroke(sp, 4.5, Stroke::new(1.4, Color32::from_rgb(12, 22, 32)));
        }
        // Radius arm + Center & Rim draggable handles
        painter.line_segment([c_scr, rim_scr], Stroke::new(1.8, Color32::from_rgb(255, 215, 95)));
        painter.circle_filled(c_scr, 7.5, Color32::from_rgb(80, 230, 255));
        painter.circle_stroke(c_scr, 7.5, Stroke::new(2.0, Color32::from_rgb(15, 22, 32)));
        let rd = 8.0;
        painter.add(egui::Shape::convex_polygon(
            vec![
                Pos2::new(rim_scr.x, rim_scr.y - rd),
                Pos2::new(rim_scr.x + rd, rim_scr.y),
                Pos2::new(rim_scr.x, rim_scr.y + rd),
                Pos2::new(rim_scr.x - rd, rim_scr.y),
            ],
            Color32::from_rgb(255, 205, 70),
            Stroke::new(2.0, Color32::from_rgb(18, 22, 30)),
        ));
        draw_contrasting_label(
            &painter,
            c_scr + Vec2::new(10.0, -10.0),
            egui::Align2::LEFT_BOTTOM,
            &format!("origin ({:.2}, {:.2})", place.center[0], place.center[1]),
            egui::FontId::monospace(10.0),
            Color32::from_rgb(110, 238, 255),
            show_colors,
        );
        draw_contrasting_label(
            &painter,
            rim_scr + Vec2::new(10.0, -10.0),
            egui::Align2::LEFT_BOTTOM,
            &format!("r={:.2}, θ={:.0}°", place.radius, place.angle_offset.to_degrees()),
            egui::FontId::monospace(10.0),
            Color32::from_rgb(255, 215, 95),
            show_colors,
        );

        // Handle pointer drags on the two placement handles
        if !space_held {
            if resp.drag_started_by(egui::PointerButton::Primary) {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if pos.distance(c_scr) <= 15.0 {
                        place.dragging_handle = 1;
                    } else if pos.distance(rim_scr) <= 15.0 {
                        place.dragging_handle = 2;
                    }
                }
            } else if resp.dragged_by(egui::PointerButton::Primary) && place.dragging_handle != 0 {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let pt = screen_to_canon(pos);
                    if place.dragging_handle == 1 {
                        place.center = snap_point(pt, studio.geom.snap);
                    } else if place.dragging_handle == 2 {
                        let dx = pt[0] - place.center[0];
                        let dy = pt[1] - place.center[1];
                        place.radius = (dx * dx + dy * dy).sqrt().clamp(0.05, 4.0);
                        place.angle_offset = dy.atan2(dx);
                    }
                }
            } else if resp.drag_stopped() {
                place.dragging_handle = 0;
            }
        }
        true
    } else {
        false
    };

    // ── Pointer Interactions (primary button, skipping while Space-panning or placing warp cell) ───
    if !space_held && !placement_consumed_pointer {
        match studio.geom.tool {
            PartitionTool::Select => {
                if resp.drag_started_by(egui::PointerButton::Primary) {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        // 1. If in Edit Tile Shape mode, check canonical corners first
                        let mut started = false;
                        if studio.geom.edit_tile_shape {
                            let canon_hit = parent_pts
                                .iter()
                                .enumerate()
                                .min_by(|(_, a), (_, b)| a.distance(pos).total_cmp(&b.distance(pos)))
                                .filter(|(_, p)| p.distance(pos) <= 13.0)
                                .map(|(i, _)| i);
                            if let Some(vi) = canon_hit {
                                studio.geom.set_selection(BlueprintSelection::CanonicalVertex(vi));
                                if !studio.geom.is_tile_vertex_pinned(&sel_key.0, vi) {
                                    studio.push_undo_snapshot();
                                    let tracked = capture_edge_vertex_params(&file_snapshot, &sel_key.0, parent_poly);
                                    studio.geom.dragging_tile_corner = Some(TileCornerDragState {
                                        tile_name: sel_key.0.clone(),
                                        vertex_idx: vi,
                                        tracked_edge_verts: tracked,
                                    });
                                }
                                started = true;
                            }
                        }

                        // 2. Named partition vertex drag
                        if !started {
                            if let Some(vname) = find_nearest_named_vertex(&all_verts_world, &view, pos, 12.0) {
                                studio.push_undo_snapshot();
                                studio.geom.dragging_part_vertex = Some(vname.clone());
                                studio.geom.set_selection(BlueprintSelection::PartVertex(vname));
                                started = true;
                            }
                        }

                        // 2b. On-canvas cut arc-bulge diamond handle drag (bend any cut smoothly!)
                        if !started {
                            for (ci, cut) in part_decl.cuts.iter().enumerate() {
                                let is_sel_or_hover = studio.geom.selection == BlueprintSelection::Cut(ci)
                                    || studio.geom.multi_cuts.contains(&ci)
                                    || hovered_cut == Some(ci);
                                if !is_sel_or_hover {
                                    continue;
                                }
                                let ca = all_verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node).map(|(_, p, _)| *p);
                                let cb = all_verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node).map(|(_, p, _)| *p);
                                if let (Some(pca), Some(pcb)) = (ca, cb) {
                                    let ce = ast_curve_to_warp(pca, pcb, &cut.node.curve);
                                    let mid_sp = view.to_screen(active_focus_warp.eval(ce.eval(0.5)));
                                    if mid_sp.distance(pos) <= 11.0 {
                                        studio.push_undo_snapshot();
                                        studio.geom.set_selection(BlueprintSelection::Cut(ci));
                                        studio.geom.dragging_cut_bulge = Some(ci);
                                        started = true;
                                        break;
                                    }
                                }
                            }
                        }

                        // 3. Cut or Guide perpendicular drag
                        if !started {
                            if let Some(cut_idx) = find_nearest_cut_warped(part_decl, &all_verts, &active_focus_warp, &view, pos, 10.0) {
                                studio.geom.set_selection(BlueprintSelection::Cut(cut_idx));
                                if let Some(cut) = part_decl.cuts.get(cut_idx) {
                                    let a = all_verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node);
                                    let b = all_verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node);
                                    if let (Some((an, ap, ak)), Some((bn, bp, bk))) = (a, b) {
                                        if ak.is_some() && bk.is_some() {
                                            studio.push_undo_snapshot();
                                            let from_edge = if *ak == Some(VertexKind::Edge) {
                                                find_boundary_edge_idx(*ap, parent_poly)
                                            } else {
                                                None
                                            };
                                            let to_edge = if *bk == Some(VertexKind::Edge) {
                                                find_boundary_edge_idx(*bp, parent_poly)
                                            } else {
                                                None
                                            };
                                            studio.geom.dragging_cut = Some(CutDragState {
                                                cut_idx,
                                                is_guide: false,
                                                from_name: an.clone(),
                                                to_name: bn.clone(),
                                                from_kind: *ak,
                                                to_kind: *bk,
                                                from_start: *ap,
                                                to_start: *bp,
                                                from_edge,
                                                to_edge,
                                                drag_start_world: screen_to_canon(pos),
                                            });
                                        }
                                    }
                                }
                                started = true;
                            }
                        }
                        if !started {
                            if let Some(guide_idx) = find_nearest_guide(part_decl, &all_verts_world, &view, pos, 10.0) {
                                studio.geom.set_selection(BlueprintSelection::Guide(guide_idx));
                                if let Some(guide) = part_decl.guides.get(guide_idx) {
                                    let a = all_verts.iter().find(|(n, _, _)| n == &guide.node.from.0.node);
                                    let b = all_verts.iter().find(|(n, _, _)| n == &guide.node.to.0.node);
                                    if let (Some((an, ap, ak)), Some((bn, bp, bk))) = (a, b) {
                                        if ak.is_some() && bk.is_some() {
                                            studio.push_undo_snapshot();
                                            let from_edge = if *ak == Some(VertexKind::Edge) {
                                                find_boundary_edge_idx(*ap, parent_poly)
                                            } else {
                                                None
                                            };
                                            let to_edge = if *bk == Some(VertexKind::Edge) {
                                                find_boundary_edge_idx(*bp, parent_poly)
                                            } else {
                                                None
                                            };
                                            studio.geom.dragging_cut = Some(CutDragState {
                                                cut_idx: guide_idx,
                                                is_guide: true,
                                                from_name: an.clone(),
                                                to_name: bn.clone(),
                                                from_kind: *ak,
                                                to_kind: *bk,
                                                from_start: *ap,
                                                to_start: *bp,
                                                from_edge,
                                                to_edge,
                                                drag_start_world: screen_to_canon(pos),
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if resp.dragged_by(egui::PointerButton::Primary) {
                    if let (Some(ci), Some(pos)) = (studio.geom.dragging_cut_bulge, resp.interact_pointer_pos()) {
                        if let Some(cut) = part_decl.cuts.get(ci) {
                            let ca = all_verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node).map(|(_, p, _)| *p);
                            let cb = all_verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node).map(|(_, p, _)| *p);
                            if let (Some(pca), Some(pcb)) = (ca, cb) {
                                let cur_canon = screen_to_canon(pos);
                                let dx = pcb[0] - pca[0];
                                let dy = pcb[1] - pca[1];
                                let chord = (dx * dx + dy * dy).sqrt();
                                if chord > 1e-9 {
                                    // Right-hand unit normal to a -> b (positive bulge bows right)
                                    let rx = dy / chord;
                                    let ry = -dx / chord;
                                    let mid = [(pca[0] + pcb[0]) * 0.5, (pca[1] + pcb[1]) * 0.5];
                                    let signed_h = (cur_canon[0] - mid[0]) * rx + (cur_canon[1] - mid[1]) * ry;
                                    let raw_bulge = (2.0 * signed_h / chord).clamp(-1.5, 1.5);
                                    let chord_mid_sp = view.to_screen(active_focus_warp.eval(mid));
                                    let new_curve = if chord_mid_sp.distance(pos) < 6.0 || raw_bulge.abs() < 0.015 {
                                        frac_lang::ast::EdgeCurve::Line
                                    } else {
                                        frac_lang::ast::EdgeCurve::Arc {
                                            bulge: (raw_bulge * 100.0).round() / 100.0,
                                            bulge_expr: None,
                                        }
                                    };
                                    let key = sel_key.clone();
                                    outcome = studio.mutate_ast(false, |f| {
                                        if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                            if let Some(c) = p.cuts.get_mut(ci) {
                                                c.node.curve = new_curve.clone();
                                                return true;
                                            }
                                        }
                                        false
                                    });
                                }
                            }
                        }
                    } else if let (Some(tdrag), Some(pos)) = (studio.geom.dragging_tile_corner.clone(), resp.interact_pointer_pos()) {
                        let (w, _) =
                            snap_canon_with_context(pos, &world_to_focus, &context_snap_pts, &view, studio.geom.snap);
                        outcome = studio.mutate_ast(false, |f| {
                            apply_tile_corner_move(
                                f,
                                &tdrag.tile_name,
                                tdrag.vertex_idx,
                                w,
                                &tdrag.tracked_edge_verts,
                            )
                        });
                    } else if let (Some(vname), Some(pos)) = (studio.geom.dragging_part_vertex.clone(), resp.interact_pointer_pos()) {
                        let kind = all_verts.iter().find(|(n, _, _)| n == &vname).and_then(|(_, _, k)| *k);
                        let canon_pt = screen_to_canon(pos);
                        let new_pt = match kind {
                            Some(VertexKind::Edge) => project_onto_boundary(canon_pt, parent_poly, studio.geom.snap)
                                .unwrap_or_else(|| snap_point(canon_pt, studio.geom.snap)),
                            Some(VertexKind::Interior) | Some(VertexKind::Aux) => {
                                snap_canon_with_clip_curve(
                                    pos,
                                    &world_to_focus,
                                    &focus_to_world,
                                    &context_snap_pts,
                                    unwarped_clip_curve.as_ref().map(|(c, pv)| (c.as_slice(), *pv)),
                                    wrap_v_range,
                                    &view,
                                    studio.geom.snap,
                                )
                                .0
                            }
                            None => canon_pt,
                        };
                        let key = sel_key.clone();
                        let poly_snap = parent_poly.to_vec();
                        outcome = studio.mutate_ast(false, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                if let Some(pv) = p.vertices.iter_mut().find(|v| v.node.name.0.node == vname) {
                                    pv.node.pos.node.x = round4(new_pt[0]);
                                    pv.node.pos.node.y = round4(new_pt[1]);
                                    if pv.node.kind == VertexKind::Edge {
                                        if let Some(ei) = find_boundary_edge_idx(new_pt, &poly_snap) {
                                            let n = poly_snap.len();
                                            let a = poly_snap[ei];
                                            let b = poly_snap[(ei + 1) % n];
                                            let ab = geom::sub(b, a);
                                            let lsq = geom::dot(ab, ab);
                                            if lsq > 1e-12 {
                                                let t = (geom::dot(geom::sub(new_pt, a), ab) / lsq).clamp(0.01, 0.99);
                                                pv.node.expr = Some(frac_lang::ast::GeomPoint::Lerp {
                                                    a: Box::new(frac_lang::ast::GeomPoint::Ref(
                                                        frac_lang::ast::GeomVertRef::Local(format!("v{ei}")),
                                                    )),
                                                    b: Box::new(frac_lang::ast::GeomPoint::Ref(
                                                        frac_lang::ast::GeomVertRef::Local(format!("v{}", (ei + 1) % n)),
                                                    )),
                                                    t: Box::new(smart_ratio_scalar(t)),
                                                });
                                            }
                                        }
                                    } else {
                                        pv.node.expr = None;
                                    }
                                    return true;
                                }
                            }
                            false
                        });
                    } else if let (Some(cdrag), Some(pos)) = (studio.geom.dragging_cut.clone(), resp.interact_pointer_pos()) {
                        let cur_canon = screen_to_canon(pos);
                        let delta = [
                            cur_canon[0] - cdrag.drag_start_world[0],
                            cur_canon[1] - cdrag.drag_start_world[1],
                        ];
                        if let Some((new_from, new_to)) = compute_perpendicular_cut_drag(
                            parent_poly,
                            cdrag.from_kind,
                            cdrag.to_kind,
                            cdrag.from_start,
                            cdrag.to_start,
                            cdrag.from_edge,
                            cdrag.to_edge,
                            delta,
                            studio.geom.snap,
                        ) {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(false, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    let mut changed = false;
                                    for pv in &mut p.vertices {
                                        if pv.node.name.0.node == cdrag.from_name {
                                            pv.node.pos.node.x = round4(new_from[0]);
                                            pv.node.pos.node.y = round4(new_from[1]);
                                            pv.node.expr = None;
                                            changed = true;
                                        } else if pv.node.name.0.node == cdrag.to_name {
                                            pv.node.pos.node.x = round4(new_to[0]);
                                            pv.node.pos.node.y = round4(new_to[1]);
                                            pv.node.expr = None;
                                            changed = true;
                                        }
                                    }
                                    return changed;
                                }
                                false
                            });
                        }
                    }
                }

                if resp.drag_stopped() {
                    studio.geom.dragging_tile_corner = None;
                    studio.geom.dragging_part_vertex = None;
                    studio.geom.dragging_cut = None;
                    studio.geom.dragging_cut_bulge = None;
                }

                // Double-click a matched child face -> step DOWN into that child's partition!
                if resp.double_clicked() && !studio.geom.edit_tile_shape {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let wp_world = view.to_world(pos);
                        let wp_canon = screen_to_canon(pos);
                        let hit_face = hit_test_blueprint_face(
                            &preview.faces,
                            part_decl,
                            parent_poly,
                            finite_face_count,
                            &active_focus_warp,
                            warped_active,
                            wp_world,
                            wp_canon,
                        );
                        if let Some(face) = hit_face {
                            step_down_into_face(studio, &file_snapshot, &tile_map, &sel_key, face, now_time);
                        }
                    }
                } else if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let shift = ui.input(|i| i.modifiers.shift);
                        // Priority: Canonical corner (when editing tile shape) -> Named vertex -> Cut -> Face
                        let mut picked = false;
                        if studio.geom.edit_tile_shape {
                            if let Some(vi) = parent_pts
                                .iter()
                                .enumerate()
                                .min_by(|(_, a), (_, b)| a.distance(pos).total_cmp(&b.distance(pos)))
                                .filter(|(_, p)| p.distance(pos) <= 13.0)
                                .map(|(i, _)| i)
                            {
                                studio.geom.set_selection(BlueprintSelection::CanonicalVertex(vi));
                                picked = true;
                            }
                        }
                        if !picked {
                            if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 12.0) {
                                let kind = all_verts.iter().find(|(n, _, _)| n == &vname).and_then(|(_, _, k)| *k);
                                if shift {
                                    if !studio.geom.multi_verts.remove(&vname) {
                                        studio.geom.multi_verts.insert(vname.clone());
                                    }
                                } else {
                                    studio.geom.multi_verts.clear();
                                    studio.geom.multi_cuts.clear();
                                }
                                if kind.is_some() {
                                    studio.geom.set_selection(BlueprintSelection::PartVertex(vname));
                                } else if let Some(vi) = vname.strip_prefix('v').and_then(|s| s.parse::<usize>().ok()) {
                                    studio.geom.set_selection(BlueprintSelection::CanonicalVertex(vi));
                                }
                                studio.rules.selected_children.clear();
                                picked = true;
                            }
                        }
                        if !picked {
                            if let Some(cut_idx) = find_nearest_cut_warped(part_decl, &all_verts, &active_focus_warp, &view, pos, 10.0) {
                                if shift {
                                    if !studio.geom.multi_cuts.remove(&cut_idx) {
                                        studio.geom.multi_cuts.insert(cut_idx);
                                    }
                                } else {
                                    studio.geom.multi_cuts.clear();
                                    studio.geom.multi_verts.clear();
                                }
                                studio.geom.set_selection(BlueprintSelection::Cut(cut_idx));
                                studio.rules.selected_children.clear();
                                picked = true;
                            }
                        }
                        if !picked {
                            if let Some(guide_idx) = find_nearest_guide(part_decl, &all_verts_world, &view, pos, 10.0) {
                                studio.geom.multi_cuts.clear();
                                studio.geom.multi_verts.clear();
                                studio.geom.set_selection(BlueprintSelection::Guide(guide_idx));
                                studio.rules.selected_children.clear();
                                picked = true;
                            }
                        }
                        if !picked {
                            let wp_world = view.to_world(pos);
                            let wp_canon = screen_to_canon(pos);
                            let hit_face = hit_test_blueprint_face(
                                &preview.faces,
                                part_decl,
                                parent_poly,
                                finite_face_count,
                                &active_focus_warp,
                                warped_active,
                                wp_world,
                                wp_canon,
                            );
                            if let Some(face) = hit_face {
                                if studio.geom.selected_child != Some(face.index) {
                                    studio.geom.new_face_tile_name.clear();
                                }
                                studio.geom.multi_cuts.clear();
                                studio.geom.multi_verts.clear();
                                if shift {
                                    if !studio.rules.selected_children.remove(&face.index) {
                                        studio.rules.selected_children.insert(face.index);
                                        studio.geom.set_selection(BlueprintSelection::Face(face.index));
                                        studio.geom.child_name_draft = face.name.clone().unwrap_or_default();
                                    } else if let Some(&remaining) = studio.rules.selected_children.iter().next() {
                                        studio.geom.set_selection(BlueprintSelection::Face(remaining));
                                    } else {
                                        studio.geom.set_selection(BlueprintSelection::None);
                                    }
                                } else {
                                    studio.rules.selected_children.clear();
                                    studio.rules.selected_children.insert(face.index);
                                    studio.geom.set_selection(BlueprintSelection::Face(face.index));
                                    studio.geom.child_name_draft = face.name.clone().unwrap_or_default();
                                }
                            } else if !shift {
                                studio.geom.multi_cuts.clear();
                                studio.geom.multi_verts.clear();
                                studio.rules.selected_children.clear();
                                studio.geom.set_selection(BlueprintSelection::None);
                            }
                        }
                    }
                }
            }
            PartitionTool::AddEdgePt => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let w = screen_to_canon(pos);
                        if let Some(snapped) = project_onto_boundary(w, parent_poly, studio.geom.snap) {
                            let key = sel_key.clone();
                            let poly_snap = parent_poly.to_vec();
                            let expr = find_boundary_edge_idx(snapped, &poly_snap).and_then(|ei| {
                                let n = poly_snap.len();
                                let a = poly_snap[ei];
                                let b = poly_snap[(ei + 1) % n];
                                let ab = geom::sub(b, a);
                                let lsq = geom::dot(ab, ab);
                                if lsq < 1e-12 {
                                    return None;
                                }
                                let t = (geom::dot(geom::sub(snapped, a), ab) / lsq).clamp(0.01, 0.99);
                                Some(frac_lang::ast::GeomPoint::Lerp {
                                    a: Box::new(frac_lang::ast::GeomPoint::Ref(
                                        frac_lang::ast::GeomVertRef::Local(format!("v{ei}")),
                                    )),
                                    b: Box::new(frac_lang::ast::GeomPoint::Ref(
                                        frac_lang::ast::GeomVertRef::Local(format!("v{}", (ei + 1) % n)),
                                    )),
                                    t: Box::new(smart_ratio_scalar(t)),
                                })
                            });
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    let name = next_vertex_name(p, "e");
                                    p.vertices.push(Spanned::new(
                                        PartitionVertex {
                                            kind: VertexKind::Edge,
                                            name: VertexRef(Spanned::new(name, DUMMY_SPAN)),
                                            pos: Spanned::new(
                                                Point { x: round4(snapped[0]), y: round4(snapped[1]) },
                                                DUMMY_SPAN,
                                            ),
                                            expr,
                                        },
                                        DUMMY_SPAN,
                                    ));
                                    return true;
                                }
                                false
                            });
                        }
                    }
                }
            }
            PartitionTool::AddInteriorPt => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let (w, _, _) = snap_canon_with_clip_curve(
                            pos,
                            &world_to_focus,
                            &focus_to_world,
                            &context_snap_pts,
                            unwarped_clip_curve.as_ref().map(|(c, pv)| (c.as_slice(), *pv)),
                            wrap_v_range,
                            &view,
                            studio.geom.snap,
                        );
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                let name = next_vertex_name(p, "p");
                                p.vertices.push(Spanned::new(
                                    PartitionVertex {
                                        kind: VertexKind::Interior,
                                        name: VertexRef(Spanned::new(name, DUMMY_SPAN)),
                                        pos: Spanned::new(
                                            Point { x: round4(w[0]), y: round4(w[1]) },
                                            DUMMY_SPAN,
                                        ),
                                        expr: None,
                                    },
                                    DUMMY_SPAN,
                                ));
                                return true;
                            }
                            false
                        });
                    }
                }
            }
            PartitionTool::AddAuxPt => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let (w, _, _) = snap_canon_with_clip_curve(
                            pos,
                            &world_to_focus,
                            &focus_to_world,
                            &context_snap_pts,
                            unwarped_clip_curve.as_ref().map(|(c, pv)| (c.as_slice(), *pv)),
                            wrap_v_range,
                            &view,
                            studio.geom.snap,
                        );
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                let name = next_vertex_name(p, "a");
                                p.vertices.push(Spanned::new(
                                    PartitionVertex {
                                        kind: VertexKind::Aux,
                                        name: VertexRef(Spanned::new(name, DUMMY_SPAN)),
                                        pos: Spanned::new(
                                            Point { x: round4(w[0]), y: round4(w[1]) },
                                            DUMMY_SPAN,
                                        ),
                                        expr: None,
                                    },
                                    DUMMY_SPAN,
                                ));
                                return true;
                            }
                            false
                        });
                    }
                }
            }
            PartitionTool::DrawCut => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                            if let Some(start) = studio.geom.cut_start_vertex.take() {
                                if start != vname {
                                    let key = sel_key.clone();
                                    outcome = studio.mutate_ast(true, |f| {
                                        if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                            let dup = p.cuts.iter().any(|c| {
                                                let a = &c.node.from.0.node;
                                                let b = &c.node.to.0.node;
                                                (a == &start && b == &vname) || (a == &vname && b == &start)
                                            });
                                            if !dup {
                                                p.cuts.push(Spanned::new(
                                                    Cut {
                                                        from: VertexRef(Spanned::new(start, DUMMY_SPAN)),
                                                        to: VertexRef(Spanned::new(vname, DUMMY_SPAN)),
                                                        curve: frac_lang::ast::EdgeCurve::Line,
                                                    },
                                                    DUMMY_SPAN,
                                                ));
                                                return true;
                                            }
                                        }
                                        false
                                    });
                                }
                            } else {
                                studio.geom.cut_start_vertex = Some(vname);
                            }
                        } else {
                            studio.geom.cut_start_vertex = None;
                        }
                    }
                }
            }
            PartitionTool::DrawGuide => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let picked_v = find_nearest_vertex(&all_verts_world, &view, pos, 14.0);
                        if let Some(vname) = picked_v {
                            if let Some(start) = studio.geom.cut_start_vertex.take() {
                                if start != vname {
                                    let key = sel_key.clone();
                                    outcome = studio.mutate_ast(true, |f| {
                                        add_guide_line(f, &key.0, &key.1, &start, &vname)
                                    });
                                }
                            } else {
                                studio.geom.cut_start_vertex = Some(vname);
                            }
                        } else {
                            // Freehand construction line: drop an `aux` point on the fly!
                            let (w, _) =
                                snap_canon_with_context(pos, &world_to_focus, &context_snap_pts, &view, studio.geom.snap);
                            let key = sel_key.clone();
                            let existing_start = studio.geom.cut_start_vertex.take();
                            let mut created_name: Option<String> = None;
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    let nm = next_vertex_name(p, "a");
                                    p.vertices.push(Spanned::new(
                                        PartitionVertex {
                                            kind: VertexKind::Aux,
                                            name: VertexRef(Spanned::new(nm.clone(), DUMMY_SPAN)),
                                            pos: Spanned::new(
                                                Point { x: round4(w[0]), y: round4(w[1]) },
                                                DUMMY_SPAN,
                                            ),
                                            expr: None,
                                        },
                                        DUMMY_SPAN,
                                    ));
                                    created_name = Some(nm.clone());
                                    if let Some(ref st) = existing_start {
                                        add_guide_line(f, &key.0, &key.1, st, &nm);
                                    }
                                    return true;
                                }
                                false
                            });
                            if existing_start.is_none() {
                                studio.geom.cut_start_vertex = created_name;
                            }
                        }
                    }
                }
            }
            PartitionTool::Midpoint => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let prefer_aux = studio.geom.construct_output == ConstructOutput::Guide;
                        if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                            if let Some(start) = studio.geom.cut_start_vertex.take() {
                                if start != vname {
                                    let key = sel_key.clone();
                                    let poly = parent_poly.to_vec();
                                    outcome = studio.mutate_ast(true, |f| {
                                        construct_midpoint(f, &key.0, &key.1, &poly, &start, &vname, prefer_aux)
                                            .is_some()
                                    });
                                }
                            } else {
                                studio.geom.cut_start_vertex = Some(vname);
                            }
                        } else if studio.geom.cut_start_vertex.is_none() {
                            if let Some(((la, _), (lb, _))) =
                                find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, pos)
                            {
                                let key = sel_key.clone();
                                let poly = parent_poly.to_vec();
                                outcome = studio.mutate_ast(true, |f| {
                                    construct_midpoint(f, &key.0, &key.1, &poly, &la, &lb, prefer_aux).is_some()
                                });
                            }
                        } else {
                            studio.geom.cut_start_vertex = None;
                        }
                    }
                }
            }
            PartitionTool::Foot => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let emit = studio.geom.construct_output;
                        if let Some(start) = studio.geom.cut_start_vertex.clone() {
                            if let Some(((la, _), (lb, _))) =
                                find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, pos)
                            {
                                let key = sel_key.clone();
                                let poly = parent_poly.to_vec();
                                outcome = studio.mutate_ast(true, |f| {
                                    construct_foot_line(f, &key.0, &key.1, &poly, &start, &la, &lb, emit)
                                        .is_some()
                                });
                                studio.geom.cut_start_vertex = None;
                            } else if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                                studio.geom.cut_start_vertex = Some(vname);
                            } else {
                                studio.geom.cut_start_vertex = None;
                            }
                        } else if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                            studio.geom.cut_start_vertex = Some(vname);
                        }
                    }
                }
            }
            PartitionTool::Intersect => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(((la, _), (lb, _))) =
                            find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, pos)
                        {
                            if let Some((ra, rb)) = studio.geom.picked_line.take() {
                                let same = (ra == la && rb == lb) || (ra == lb && rb == la);
                                if !same {
                                    let key = sel_key.clone();
                                    let poly = parent_poly.to_vec();
                                    let prefer_aux = studio.geom.construct_output == ConstructOutput::Guide;
                                    outcome = studio.mutate_ast(true, |f| {
                                        construct_line_intersection(
                                            f, &key.0, &key.1, &poly, &ra, &rb, &la, &lb, prefer_aux,
                                        )
                                        .is_some()
                                    });
                                }
                            } else {
                                studio.geom.picked_line = Some((la, lb));
                            }
                        } else {
                            studio.geom.picked_line = None;
                        }
                    }
                }
            }
            PartitionTool::Parallel => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if studio.geom.picked_line.is_none() {
                            if let Some(((la, _), (lb, _))) =
                                find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, pos)
                            {
                                studio.geom.picked_line = Some((la, lb));
                            }
                        } else if studio.geom.parallel_through_vert.is_none() {
                            if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                                studio.geom.parallel_through_vert = Some(vname);
                            } else {
                                studio.geom.picked_line = None;
                            }
                        } else if let Some(((e0, _), (e1, _))) =
                            find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, pos)
                        {
                            if let (Some((ra, rb)), Some(through)) = (
                                studio.geom.picked_line.take(),
                                studio.geom.parallel_through_vert.take(),
                            ) {
                                let key = sel_key.clone();
                                let poly = parent_poly.to_vec();
                                let emit = studio.geom.construct_output;
                                outcome = studio.mutate_ast(true, |f| {
                                    construct_parallel_line(
                                        f, &key.0, &key.1, &poly, &through, &ra, &rb, &e0, &e1, emit,
                                    )
                                    .is_some()
                                });
                            }
                        } else {
                            studio.geom.clear_tool_progress();
                        }
                    }
                }
            }
            PartitionTool::Bisector => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                            if !studio.geom.picked_verts.contains(&vname) {
                                studio.geom.picked_verts.push(vname);
                            }
                            if studio.geom.picked_verts.len() == 3 {
                                let a = studio.geom.picked_verts[0].clone();
                                let apex = studio.geom.picked_verts[1].clone();
                                let c = studio.geom.picked_verts[2].clone();
                                studio.geom.picked_verts.clear();
                                let key = sel_key.clone();
                                let poly = parent_poly.to_vec();
                                let emit = studio.geom.construct_output;
                                outcome = studio.mutate_ast(true, |f| {
                                    construct_angle_bisector(f, &key.0, &key.1, &poly, &a, &apex, &c, emit)
                                        .is_some()
                                });
                            }
                        } else {
                            studio.geom.picked_verts.clear();
                        }
                    }
                }
            }
            PartitionTool::Compass => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let emit = studio.geom.construct_output;
                        match studio.geom.picked_verts.len() {
                            0 | 1 => {
                                if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                                    if studio.geom.picked_verts.last().map(|s| s.as_str()) != Some(vname.as_str()) {
                                        studio.geom.picked_verts.push(vname);
                                    }
                                } else {
                                    studio.geom.picked_verts.clear();
                                }
                            }
                            2 => {
                                // Either click a vertex C2 (Circle×Circle) OR click a line (Circle×Line)!
                                if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                                    studio.geom.picked_verts.push(vname);
                                } else if let Some(((la, _), (lb, _))) =
                                    find_hovered_line_segment(part_decl, &parent_poly_world, &all_verts_world, &view, pos)
                                {
                                    let c1_n = studio.geom.picked_verts[0].clone();
                                    let r1_n = studio.geom.picked_verts[1].clone();
                                    if let (Some(c1), Some(r1p), Some(pa), Some(pb)) = (
                                        canon_pos_of(&c1_n),
                                        canon_pos_of(&r1_n),
                                        canon_pos_of(&la),
                                        canon_pos_of(&lb),
                                    ) {
                                        let rad = geom::dist(c1, r1p);
                                        if let Some((neg_pt, pos_pt)) = preview_circle_line_hits(c1, rad, pa, pb) {
                                            let sign = if canon_to_screen(pos_pt).distance(pos)
                                                <= canon_to_screen(neg_pt).distance(pos)
                                            {
                                                1
                                            } else {
                                                -1
                                            };
                                            studio.geom.picked_verts.clear();
                                            let key = sel_key.clone();
                                            let poly = parent_poly.to_vec();
                                            outcome = studio.mutate_ast(true, |f| {
                                                construct_circle_line(
                                                    f, &key.0, &key.1, &poly, &c1_n, &r1_n, &la, &lb, sign, emit,
                                                )
                                                .is_some()
                                            });
                                        }
                                    }
                                } else {
                                    studio.geom.picked_verts.clear();
                                }
                            }
                            3 => {
                                if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                                    if studio.geom.picked_verts[2] != vname {
                                        studio.geom.picked_verts.push(vname);
                                    }
                                } else {
                                    studio.geom.picked_verts.clear();
                                }
                            }
                            _ => {
                                // 4 vertices picked: pick which Circle×Circle branch is closest to cursor
                                let c1_n = studio.geom.picked_verts[0].clone();
                                let r1_n = studio.geom.picked_verts[1].clone();
                                let c2_n = studio.geom.picked_verts[2].clone();
                                let r2_n = studio.geom.picked_verts[3].clone();
                                if let (Some(c1), Some(r1p), Some(c2), Some(r2p)) = (
                                    canon_pos_of(&c1_n),
                                    canon_pos_of(&r1_n),
                                    canon_pos_of(&c2_n),
                                    canon_pos_of(&r2_n),
                                ) {
                                    if let Some((neg_pt, pos_pt)) =
                                        preview_circle_circle_hits(c1, geom::dist(c1, r1p), c2, geom::dist(c2, r2p))
                                    {
                                        let sign = if canon_to_screen(pos_pt).distance(pos)
                                            <= canon_to_screen(neg_pt).distance(pos)
                                        {
                                            1
                                        } else {
                                            -1
                                        };
                                        studio.geom.picked_verts.clear();
                                        let key = sel_key.clone();
                                        let poly = parent_poly.to_vec();
                                        outcome = studio.mutate_ast(true, |f| {
                                            construct_circle_circle(
                                                f, &key.0, &key.1, &poly, &c1_n, &r1_n, &c2_n, &r2_n, sign, emit,
                                            )
                                            .is_some()
                                        });
                                    } else {
                                        studio.geom.picked_verts.clear();
                                    }
                                } else {
                                    studio.geom.picked_verts.clear();
                                }
                            }
                        }
                    }
                }
            }
            PartitionTool::RotatePt => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 14.0) {
                            if let Some(origin) = studio.geom.cut_start_vertex.take() {
                                if origin != vname {
                                    let key = sel_key.clone();
                                    let poly = parent_poly.to_vec();
                                    let deg = studio.geom.rotate_angle_deg;
                                    let emit = studio.geom.construct_output;
                                    outcome = studio.mutate_ast(true, |f| {
                                        construct_rotated_point(
                                            f, &key.0, &key.1, &poly, &origin, &vname, deg, emit,
                                        )
                                        .is_some()
                                    });
                                }
                            } else {
                                studio.geom.cut_start_vertex = Some(vname);
                            }
                        } else {
                            studio.geom.cut_start_vertex = None;
                        }
                    }
                }
            }
            PartitionTool::StampTile => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        let snap_pt = snap_stamp_anchor(
                            pos,
                            &all_verts,
                            &all_verts_world,
                            &context_snap_pts,
                            parent_poly,
                            &parent_poly_world,
                            &world_to_focus,
                            &view,
                            studio.geom.snap,
                        );
                        if let Some(p0) = studio.geom.stamp_start_pt.take() {
                            if geom::dist(p0, snap_pt) > 1e-4 {
                                let stamp_name = studio.geom.stamp_tile.clone();
                                if let Some((_, stamp_canon)) =
                                    tile_list.iter().find(|(n, _)| n == &stamp_name)
                                {
                                    if let Some(stamped_poly) = compute_stamp_polygon(
                                        stamp_canon,
                                        studio.geom.stamp_edge_idx,
                                        studio.geom.stamp_flipped,
                                        p0,
                                        snap_pt,
                                    ) {
                                        let key = sel_key.clone();
                                        let poly = parent_poly.to_vec();
                                        outcome = studio.mutate_ast(true, |f| {
                                            commit_tile_stamp(
                                                f,
                                                &key.0,
                                                &key.1,
                                                &poly,
                                                &stamp_name,
                                                &stamped_poly,
                                            )
                                        });
                                    }
                                }
                            }
                        } else {
                            studio.geom.stamp_start_pt = Some(snap_pt);
                        }
                    }
                }
            }
            PartitionTool::Erase => {
                if resp.clicked() {
                    if let Some(pos) = resp.interact_pointer_pos() {
                        if let Some(vname) = find_nearest_named_vertex(&all_verts_world, &view, pos, 12.0) {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    p.vertices.retain(|v| v.node.name.0.node != vname);
                                    p.cuts.retain(|c| c.node.from.0.node != vname && c.node.to.0.node != vname);
                                    p.guides.retain(|g| g.node.from.0.node != vname && g.node.to.0.node != vname);
                                    return true;
                                }
                                false
                            });
                        } else if let Some(cut_idx) = find_nearest_cut_warped(part_decl, &all_verts, &active_focus_warp, &view, pos, 10.0) {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    if cut_idx < p.cuts.len() {
                                        p.cuts.remove(cut_idx);
                                        return true;
                                    }
                                }
                                false
                            });
                        } else if let Some(guide_idx) =
                            find_nearest_guide(part_decl, &all_verts_world, &view, pos, 10.0)
                        {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    if guide_idx < p.guides.len() {
                                        p.guides.remove(guide_idx);
                                        return true;
                                    }
                                }
                                false
                            });
                        }
                    }
                }
            }
        }
    }

    // ── Right-Click Context Menu on Blueprint Canvas ──────────────────────────
    if resp.secondary_clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            studio.geom.rename_error = None;
            if let Some(vname) = find_nearest_vertex(&all_verts_world, &view, pos, 12.0) {
                let kind = all_verts.iter().find(|(n, _, _)| n == &vname).and_then(|(_, _, k)| *k);
                studio.geom.rename_vertex_draft = vname.clone();
                if kind.is_some() {
                    studio.geom.set_selection(BlueprintSelection::PartVertex(vname.clone()));
                } else if let Some(vi) = vname.strip_prefix('v').and_then(|s| s.parse::<usize>().ok()) {
                    studio.geom.set_selection(BlueprintSelection::CanonicalVertex(vi));
                }
                studio.geom.part_context_target = Some(PartitionContextTarget::Vertex { name: vname, kind });
            } else if let Some(cut_idx) = find_nearest_cut_warped(part_decl, &all_verts, &active_focus_warp, &view, pos, 10.0) {
                studio.geom.set_selection(BlueprintSelection::Cut(cut_idx));
                if let Some(cut) = part_decl.cuts.get(cut_idx) {
                    studio.geom.part_context_target = Some(PartitionContextTarget::Cut {
                        cut_idx,
                        from: cut.node.from.0.node.clone(),
                        to: cut.node.to.0.node.clone(),
                    });
                }
            } else if let Some(guide_idx) = find_nearest_guide(part_decl, &all_verts_world, &view, pos, 10.0) {
                studio.geom.set_selection(BlueprintSelection::Guide(guide_idx));
                if let Some(guide) = part_decl.guides.get(guide_idx) {
                    studio.geom.part_context_target = Some(PartitionContextTarget::Guide {
                        guide_idx,
                        from: guide.node.from.0.node.clone(),
                        to: guide.node.to.0.node.clone(),
                    });
                }
            } else {
                let wp_canon = screen_to_canon(pos);
                let near_edge = dist_to_boundary_px(pos, &parent_poly_world, &view) <= 14.0;
                let edge_idx = if near_edge {
                    project_onto_boundary(wp_canon, parent_poly, SnapMode::Off)
                        .and_then(|p| find_boundary_edge_idx(p, parent_poly))
                } else {
                    None
                };
                if !near_edge {
                    if let Some(face) = preview.faces.iter().find(|f| point_in_poly_2d(wp_canon, &f.polygon)) {
                        studio.geom.set_selection(BlueprintSelection::Face(face.index));
                        if !studio.rules.selected_children.contains(&face.index) {
                            studio.rules.selected_children.clear();
                            studio.rules.selected_children.insert(face.index);
                        }
                        studio.geom.child_name_draft = face.name.clone().unwrap_or_default();
                        studio.geom.part_context_target = Some(PartitionContextTarget::Face {
                            index: face.index,
                            polygon: face.polygon.clone(),
                            name: face.name.clone(),
                            matched_tile: face.matched_tile.clone(),
                        });
                    } else {
                        studio.geom.part_context_target = Some(PartitionContextTarget::Empty {
                            world_pos: wp_canon,
                            near_edge,
                            edge_idx,
                        });
                    }
                } else {
                    studio.geom.part_context_target = Some(PartitionContextTarget::Empty {
                        world_pos: wp_canon,
                        near_edge,
                        edge_idx,
                    });
                }
            }
        }
    }

    let ctx_target = studio.geom.part_context_target.clone();
    resp.context_menu(|ui| {
        if let Some(target) = ctx_target {
            match target {
                PartitionContextTarget::Vertex { name, kind } => {
                    let kind_lbl = match kind {
                        None => "canonical corner",
                        Some(VertexKind::Edge) => "edge vertex",
                        Some(VertexKind::Interior) => "interior vertex",
                        Some(VertexKind::Aux) => "aux construction point",
                    };
                    ui.label(egui::RichText::new(format!("Vertex `{name}` ({kind_lbl})")).strong().small());
                    ui.separator();

                    if ui.button(format!("Draw Cut from `{name}`")).clicked() {
                        studio.geom.clear_tool_progress();
                        studio.geom.tool = PartitionTool::DrawCut;
                        studio.geom.cut_start_vertex = Some(name.clone());
                        ui.close_menu();
                    }
                    if ui.button(format!("Draw Guide Line from `{name}`")).clicked() {
                        studio.geom.clear_tool_progress();
                        studio.geom.tool = PartitionTool::DrawGuide;
                        studio.geom.cut_start_vertex = Some(name.clone());
                        ui.close_menu();
                    }
                    if ui.button(format!("Drop Perp from `{name}`")).clicked() {
                        studio.geom.clear_tool_progress();
                        studio.geom.tool = PartitionTool::Foot;
                        studio.geom.cut_start_vertex = Some(name.clone());
                        ui.close_menu();
                    }

                    // Canonical vertex actions (Pin, Basis Align, Rotate v0, Insert/Delete)
                    if kind.is_none() {
                        if let Some(vi) = name.strip_prefix('v').and_then(|s| s.parse::<usize>().ok()) {
                            let pinned = studio.geom.is_tile_vertex_pinned(&sel_key.0, vi);
                            if ui.button(if pinned { "Unpin Corner (P)" } else { "Pin Corner (P)" }).clicked() {
                                studio.geom.toggle_pin_tile_vertex(&sel_key.0, vi);
                                ui.close_menu();
                            }
                            if vi > 0 && ui.button("Set as v0 (rotate vertex order)").clicked() {
                                let tn = sel_key.0.clone();
                                outcome = studio.mutate_ast(true, |f| rotate_tile_v0(f, &tn, vi));
                                ui.close_menu();
                            }
                            if ui
                                .button(format!(
                                    "Align Edge v{vi}-v{} -> X-axis [0..1]",
                                    (vi + 1) % parent_poly.len()
                                ))
                                .clicked()
                            {
                                let tn = sel_key.0.clone();
                                outcome = studio.mutate_ast(true, |f| align_tile_edge_to_unit_x(f, &tn, vi));
                                studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                                ui.close_menu();
                            }
                            if ui.button(format!("Insert Tile Corner After v{vi}")).clicked() {
                                let tn = sel_key.0.clone();
                                outcome = studio.mutate_ast(true, |f| insert_tile_vertex_after(f, &tn, vi));
                                ui.close_menu();
                            }
                            if parent_poly.len() > 3 {
                                ui.separator();
                                if ui
                                    .button(egui::RichText::new(format!("Delete Corner v{vi}")).color(Color32::from_rgb(245, 120, 110)))
                                    .clicked()
                                {
                                    let tn = sel_key.0.clone();
                                    outcome = studio.mutate_ast(true, |f| {
                                        if let Some(td) = find_tile_mut(f, &tn) {
                                            if td.canonical.len() > 3 && vi < td.canonical.len() {
                                                td.canonical.remove(vi);
                                                td.sides.node = td.canonical.len() as u32;
                                                return true;
                                            }
                                        }
                                        false
                                    });
                                    ui.close_menu();
                                }
                            }
                        }
                    } else {
                        // Named partition vertex actions
                        ui.horizontal(|ui| {
                            let r = ui.add(
                                egui::TextEdit::singleline(&mut studio.geom.rename_vertex_draft)
                                    .desired_width(85.0)
                                    .hint_text(&name),
                            );
                            if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                                || ui.small_button("Rename").clicked()
                            {
                                let req = studio.geom.rename_vertex_draft.clone();
                                let key = sel_key.clone();
                                let mut res: Option<Result<String, String>> = None;
                                let maybe_out = studio.mutate_ast(true, |f| {
                                    let r = rename_partition_vertex(f, &key.0, &key.1, &name, &req);
                                    let ok = r.is_ok();
                                    res = Some(r);
                                    ok
                                });
                                match res {
                                    Some(Ok(nn)) => {
                                        studio.geom.rename_error = None;
                                        studio.geom.set_selection(BlueprintSelection::PartVertex(nn));
                                        outcome = maybe_out;
                                        ui.close_menu();
                                    }
                                    Some(Err(e)) => studio.geom.rename_error = Some(e),
                                    None => {}
                                }
                            }
                        });
                        if let Some(ref err) = studio.geom.rename_error {
                            ui.colored_label(Color32::LIGHT_RED, egui::RichText::new(err).small());
                        }
                        if kind == Some(VertexKind::Edge) {
                            ui.menu_button("Snap Along Edge", |ui| {
                                const RATIOS: &[(&str, f64)] = &[
                                    ("1/4  (0.25)", 0.25),
                                    ("1/3  (0.3333)", 1.0 / 3.0),
                                    ("1 - 1/φ  (0.3820)", 0.3819660112501051),
                                    ("1/2  (0.50)", 0.5),
                                    ("1/φ  (0.6180)", 0.6180339887498949),
                                    ("2/3  (0.6667)", 2.0 / 3.0),
                                    ("3/4  (0.75)", 0.75),
                                ];
                                for &(lbl, ratio) in RATIOS {
                                    if ui.button(lbl).clicked() {
                                        let key = sel_key.clone();
                                        let poly = parent_poly.to_vec();
                                        let vn = name.clone();
                                        outcome = studio.mutate_ast(true, |f| {
                                            snap_edge_vertex_to_ratio(f, &key.0, &key.1, &vn, &poly, ratio)
                                        });
                                        ui.close_menu();
                                    }
                                }
                            });
                        }
                        ui.separator();
                        if ui
                            .button(egui::RichText::new("Delete Vertex").color(Color32::from_rgb(245, 120, 110)))
                            .clicked()
                        {
                            let key = sel_key.clone();
                            let vn = name.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    p.vertices.retain(|v| v.node.name.0.node != vn);
                                    p.cuts.retain(|c| c.node.from.0.node != vn && c.node.to.0.node != vn);
                                    p.guides.retain(|g| g.node.from.0.node != vn && g.node.to.0.node != vn);
                                    return true;
                                }
                                false
                            });
                            studio.geom.set_selection(BlueprintSelection::None);
                            ui.close_menu();
                        }
                    }
                }
                PartitionContextTarget::Cut { cut_idx, from, to } => {
                    ui.label(egui::RichText::new(format!("Cut #{cut_idx}: `{from} -- {to}`")).strong().small());
                    ui.separator();
                    if ui.button("Insert Midpoint Vertex (Split ×2)").clicked() {
                        let key = sel_key.clone();
                        let poly = parent_poly.to_vec();
                        outcome = studio.mutate_ast(true, |f| {
                            split_cut_midpoint(f, &key.0, &key.1, cut_idx, &poly)
                        });
                        ui.close_menu();
                    }
                    if ui.button("Split into 3 Equal Segments").clicked() {
                        let key = sel_key.clone();
                        let poly = parent_poly.to_vec();
                        outcome = studio.mutate_ast(true, |f| {
                            split_cut_into_n(f, &key.0, &key.1, cut_idx, &poly, 3)
                        });
                        ui.close_menu();
                    }
                    let other_sel_cut = studio
                        .geom
                        .multi_cuts
                        .iter()
                        .copied()
                        .find(|&c| c != cut_idx);
                    if let Some(other_ci) = other_sel_cut {
                        if ui.button(format!("+ Intersect with Cut #{other_ci}")).clicked() {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                construct_cut_intersection(f, &key.0, &key.1, cut_idx, other_ci).is_some()
                            });
                            ui.close_menu();
                        }
                    }
                    if ui.button("Convert to Guide Line (non-splitting)").clicked() {
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            convert_cut_to_guide(f, &key.0, &key.1, cut_idx)
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui
                        .button(egui::RichText::new("Delete Cut").color(Color32::from_rgb(245, 120, 110)))
                        .clicked()
                    {
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                if cut_idx < p.cuts.len() {
                                    p.cuts.remove(cut_idx);
                                    return true;
                                }
                            }
                            false
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                        ui.close_menu();
                    }
                }
                PartitionContextTarget::Guide { guide_idx, from, to } => {
                    ui.label(
                        egui::RichText::new(format!("Guide #{guide_idx}: `{from} -- {to}`"))
                            .strong()
                            .small()
                            .color(Color32::from_rgb(160, 215, 255)),
                    );
                    ui.separator();
                    if ui.button("Convert to Cut (split faces)").clicked() {
                        let key = sel_key.clone();
                        let poly = parent_poly.to_vec();
                        outcome = studio.mutate_ast(true, |f| {
                            convert_guide_to_cut(f, &key.0, &key.1, &poly, guide_idx)
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                        ui.close_menu();
                    }
                    if ui.button("+ Place Midpoint Vertex").clicked() {
                        let key = sel_key.clone();
                        let poly = parent_poly.to_vec();
                        outcome = studio.mutate_ast(true, |f| {
                            construct_midpoint(f, &key.0, &key.1, &poly, &from, &to, true).is_some()
                        });
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui
                        .button(egui::RichText::new("Delete Guide").color(Color32::from_rgb(245, 120, 110)))
                        .clicked()
                    {
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                if guide_idx < p.guides.len() {
                                    p.guides.remove(guide_idx);
                                    return true;
                                }
                            }
                            false
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                        ui.close_menu();
                    }
                }
                PartitionContextTarget::Face { index, polygon, name, matched_tile } => {
                    let hdr = match (&name, &matched_tile) {
                        (Some(nm), Some(t)) => format!("Child #{index} ({nm} : {t})"),
                        (Some(nm), None) => format!("Child #{index} ({nm} : unmatched)"),
                        (None, Some(t)) => format!("Child #{index} (: {t})"),
                        (None, None) => format!("Child #{index} (unmatched)"),
                    };
                    ui.label(egui::RichText::new(hdr).strong().small());
                    ui.separator();

                    if let Some(face) = preview.faces.iter().find(|f| f.index == index) {
                        if face.matched_tile.is_some() && ui.button("Step Into Child Partition (Enter)").clicked() {
                            step_down_into_face(studio, &file_snapshot, &tile_map, &sel_key, face, now_time);
                            ui.close_menu();
                        }
                    }

                    ui.horizontal(|ui| {
                        let r = ui.add(
                            egui::TextEdit::singleline(&mut studio.geom.child_name_draft)
                                .desired_width(85.0)
                                .hint_text("child name"),
                        );
                        if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || ui.small_button("Rename").clicked()
                        {
                            let cleaned = sanitize_ident(&studio.geom.child_name_draft);
                            let new_name = if cleaned.is_empty() { None } else { Some(cleaned) };
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                update_child_binding(f, &key.0, &key.1, index, Some(new_name), None)
                            });
                            ui.close_menu();
                        }
                    });

                    let same_arity: Vec<&String> = tile_list
                        .iter()
                        .filter(|(_, p)| p.len() == polygon.len())
                        .map(|(n, _)| n)
                        .collect();
                    ui.menu_button("Set Tile Type", |ui| {
                        if ui.button("(auto)").clicked() {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                update_child_binding(f, &key.0, &key.1, index, None, Some(None))
                            });
                            ui.close_menu();
                        }
                        for tname in same_arity {
                            if ui.selectable_label(matched_tile.as_deref() == Some(tname.as_str()), tname).clicked() {
                                let key = sel_key.clone();
                                let tn = tname.clone();
                                outcome = studio.mutate_ast(true, |f| {
                                    update_child_binding(f, &key.0, &key.1, index, None, Some(Some(tn)))
                                });
                                ui.close_menu();
                            }
                        }
                    });

                    if ui.button("+ Create New Tile Shape from Child").clicked() {
                        let key = sel_key.clone();
                        let poly_clone = polygon.clone();
                        let mut created = None;
                        outcome = studio.mutate_ast(true, |f| {
                            created = create_tile_from_face(f, &key.0, &key.1, index, &poly_clone, "");
                            created.is_some()
                        });
                        if let Some(tname) = created {
                            studio.geom.selected_tile = tname;
                        }
                        ui.close_menu();
                    }

                    if let Some(o) = super::rule_editor::ui_blueprint_face_rule_menu(
                        ui,
                        studio,
                        &file_snapshot,
                        &sel_key.0,
                        &sel_key.1,
                        index,
                        matched_tile.as_deref(),
                        &preview,
                    ) {
                        outcome = Some(o);
                    }

                    if let Some(ref tname) = matched_tile {
                        ui.separator();
                        if !has_rule_for_tile(&file_snapshot, tname) {
                            if let Some(dp) = default_partition_for_tile(&file_snapshot, tname) {
                                if ui
                                    .button(
                                        egui::RichText::new(format!("+ Add Rule `{tname} -> {tname}.{dp}`"))
                                            .color(Color32::from_rgb(255, 200, 95)),
                                    )
                                    .clicked()
                                {
                                    let tn = tname.clone();
                                    outcome = studio.mutate_ast(true, |f| ensure_rule_for_tile(f, &tn, &dp));
                                    ui.close_menu();
                                }
                            }
                        }
                        if let Some(dp) = default_partition_for_tile(&file_snapshot, tname) {
                            if ui.button(format!("Focus `{tname}.{dp}` & Rule")).clicked() {
                                studio.geom.focus_partition(tname.clone(), dp, true);
                                studio.rules.selected_rule_tile = tname.clone();
                                studio.rules.selected_children.clear();
                                ui.close_menu();
                            }
                        }
                    }
                }
                PartitionContextTarget::Empty { world_pos, near_edge, edge_idx } => {
                    ui.label(egui::RichText::new(format!("Blueprint `{}.{}`", sel_key.0, sel_key.1)).strong().small());
                    ui.separator();
                    if near_edge {
                        if let Some(ei) = edge_idx {
                            let ej = (ei + 1) % parent_poly.len();
                            ui.menu_button(format!("Divide Edge v{ei}–v{ej}"), |ui| {
                                if ui.button("Midpoint (1/2)").clicked() {
                                    let key = sel_key.clone();
                                    let poly = parent_poly.to_vec();
                                    outcome = studio.mutate_ast(true, |f| {
                                        divide_boundary_edge(f, &key.0, &key.1, &poly, ei, 2)
                                    });
                                    ui.close_menu();
                                }
                                if ui.button("÷ 3 Equal Segments").clicked() {
                                    let key = sel_key.clone();
                                    let poly = parent_poly.to_vec();
                                    outcome = studio.mutate_ast(true, |f| {
                                        divide_boundary_edge(f, &key.0, &key.1, &poly, ei, 3)
                                    });
                                    ui.close_menu();
                                }
                                if ui.button("÷ 4 Equal Segments").clicked() {
                                    let key = sel_key.clone();
                                    let poly = parent_poly.to_vec();
                                    outcome = studio.mutate_ast(true, |f| {
                                        divide_boundary_edge(f, &key.0, &key.1, &poly, ei, 4)
                                    });
                                    ui.close_menu();
                                }
                                if ui.button("Golden Ratio (1 / φ)").clicked() {
                                    let key = sel_key.clone();
                                    let poly = parent_poly.to_vec();
                                    outcome = studio.mutate_ast(true, |f| {
                                        add_edge_point_expr(
                                            f,
                                            &key.0,
                                            &key.1,
                                            &poly,
                                            ei,
                                            smart_ratio_scalar(0.6180339887498949),
                                        )
                                        .is_some()
                                    });
                                    ui.close_menu();
                                }
                            });
                        }
                        if ui.button("+ Add Edge Point Here").clicked() {
                            if let Some(snapped) = project_onto_boundary(world_pos, parent_poly, studio.geom.snap) {
                                let key = sel_key.clone();
                                outcome = studio.mutate_ast(true, |f| {
                                    if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                        let name = next_vertex_name(p, "e");
                                        p.vertices.push(Spanned::new(
                                            PartitionVertex {
                                                kind: VertexKind::Edge,
                                                name: VertexRef(Spanned::new(name, DUMMY_SPAN)),
                                                pos: Spanned::new(
                                                    Point { x: round4(snapped[0]), y: round4(snapped[1]) },
                                                    DUMMY_SPAN,
                                                ),
                                                expr: None,
                                            },
                                            DUMMY_SPAN,
                                        ));
                                        return true;
                                    }
                                    false
                                });
                            }
                            ui.close_menu();
                        }
                    }
                    if ui.button("+ Add Interior Point Here").clicked() {
                        let (w, _) = snap_canon_with_context(
                            canon_to_screen(world_pos),
                            &world_to_focus,
                            &context_snap_pts,
                            &view,
                            studio.geom.snap,
                        );
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                let name = next_vertex_name(p, "p");
                                p.vertices.push(Spanned::new(
                                    PartitionVertex {
                                        kind: VertexKind::Interior,
                                        name: VertexRef(Spanned::new(name, DUMMY_SPAN)),
                                        pos: Spanned::new(
                                            Point { x: round4(w[0]), y: round4(w[1]) },
                                            DUMMY_SPAN,
                                        ),
                                        expr: None,
                                    },
                                    DUMMY_SPAN,
                                ));
                                return true;
                            }
                            false
                        });
                        ui.close_menu();
                    }
                    if ui.button("+ Add Aux Construction Point Here").clicked() {
                        let (w, _) = snap_canon_with_context(
                            canon_to_screen(world_pos),
                            &world_to_focus,
                            &context_snap_pts,
                            &view,
                            studio.geom.snap,
                        );
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                let name = next_vertex_name(p, "a");
                                p.vertices.push(Spanned::new(
                                    PartitionVertex {
                                        kind: VertexKind::Aux,
                                        name: VertexRef(Spanned::new(name, DUMMY_SPAN)),
                                        pos: Spanned::new(
                                            Point { x: round4(w[0]), y: round4(w[1]) },
                                            DUMMY_SPAN,
                                        ),
                                        expr: None,
                                    },
                                    DUMMY_SPAN,
                                ));
                                return true;
                            }
                            false
                        });
                        ui.close_menu();
                    }
                    if studio.geom.edit_tile_shape {
                        if ui.button("+ Add Tile Corner Here").clicked() {
                            let snapped = snap_point(world_pos, studio.geom.snap);
                            let tn = sel_key.0.clone();
                            outcome = studio.mutate_ast(true, |f| insert_tile_vertex_on_nearest_edge(f, &tn, snapped));
                            ui.close_menu();
                        }
                    }
                    ui.separator();
                    let mode_lbl = if studio.geom.edit_tile_shape {
                        "Exit Tile Shape Mode (T)"
                    } else {
                        "Edit Tile Shape Mode (T)"
                    };
                    if ui.button(mode_lbl).clicked() {
                        studio.geom.edit_tile_shape = !studio.geom.edit_tile_shape;
                        ui.close_menu();
                    }
                    if ui.button("Align Tile v0-v1 -> X-axis").clicked() {
                        let tn = sel_key.0.clone();
                        outcome = studio.mutate_ast(true, |f| align_tile_edge_to_unit_x(f, &tn, 0));
                        studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                        ui.close_menu();
                    }
                    if ui.button("Normalize Tile to [0, 1]").clicked() {
                        let tn = sel_key.0.clone();
                        outcome = studio.mutate_ast(true, |f| normalize_tile_to_unit_box(f, &tn));
                        studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Fit Focus Tile (F)").clicked() {
                        studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                        ui.close_menu();
                    }
                    if ui.button("Fit Full Context (Shift+F)").clicked() {
                        studio.geom.camera.pending_fit = Some(FitRequest::FullContext);
                        ui.close_menu();
                    }
                    ui.separator();
                    if ui.button("Duplicate Partition").clicked() {
                        let ct = sel_key.0.clone();
                        let cp = sel_key.1.clone();
                        let mut created = None;
                        outcome = studio.mutate_ast(true, |f| {
                            created = duplicate_partition(f, &ct, &cp);
                            created.is_some()
                        });
                        if let Some(np) = created {
                            studio.geom.focus_partition(ct, np, false);
                        }
                        ui.close_menu();
                    }
                    if ui.button(egui::RichText::new("Delete Partition").color(Color32::from_rgb(245, 120, 110))).clicked() {
                        if let Some(o) = run_delete_partition(studio, &sel_key.0, &sel_key.1) {
                            outcome = Some(o);
                        }
                        ui.close_menu();
                    }
                }
            }
        }
    });

    // ── Layer 7.5: Animated Step-Down / Step-Up Pulse & Top-Center Toast ──────
    if let Some(ref tr) = studio.geom.nav_transition {
        let elapsed = (now_time - tr.start_time).max(0.0);
        // 1. Glowing boundary pulse around the newly focused polygon (0.45s)
        if elapsed < 0.45 && parent_pts.len() >= 3 {
            let fade = (1.0 - elapsed / 0.45) as f32;
            let base = if tr.stepped_down {
                Color32::from_rgba_unmultiplied(95, 235, 255, (235.0 * fade) as u8)
            } else {
                Color32::from_rgba_unmultiplied(255, 200, 90, (235.0 * fade) as u8)
            };
            let w = 2.5 + 5.5 * fade;
            for i in 0..parent_pts.len() {
                painter.line_segment(
                    [parent_pts[i], parent_pts[(i + 1) % parent_pts.len()]],
                    Stroke::new(w, base),
                );
            }
        }
        // 2. Top-center fading navigation toast (1.25s)
        if elapsed < 1.25 {
            let alpha = if elapsed < 0.75 {
                1.0_f32
            } else {
                ((1.25 - elapsed) / 0.5).clamp(0.0, 1.0) as f32
            };
            let accent = if tr.stepped_down {
                Color32::from_rgba_unmultiplied(110, 235, 255, (255.0 * alpha) as u8)
            } else {
                Color32::from_rgba_unmultiplied(255, 210, 105, (255.0 * alpha) as u8)
            };
            let galley = painter.layout_no_wrap(
                tr.label.clone(),
                egui::FontId::monospace(12.0),
                accent,
            );
            let pill_size = galley.size() + Vec2::new(20.0, 10.0);
            let pill_rect = Rect::from_center_size(
                Pos2::new(rect.center().x, rect.min.y + 22.0),
                pill_size,
            );
            painter.rect_filled(
                pill_rect,
                CornerRadius::same(6),
                Color32::from_rgba_unmultiplied(18, 24, 34, (225.0 * alpha) as u8),
            );
            painter.rect_stroke(
                pill_rect,
                CornerRadius::same(6),
                Stroke::new(1.2, accent.gamma_multiply(0.75)),
                egui::StrokeKind::Inside,
            );
            painter.galley(
                pill_rect.min + Vec2::new(10.0, 5.0),
                galley,
                Color32::WHITE,
            );
        }
    }

    // ── Layer 8: Bottom-Left Status HUD Pill ──────────────────────────────────
    let mode_tag = if studio.geom.edit_tile_shape {
        "TILE SHAPE MODE (T)"
    } else {
        match studio.geom.tool {
            PartitionTool::Select => "SELECT",
            PartitionTool::AddEdgePt => "+ EDGE PT",
            PartitionTool::AddInteriorPt => "+ INTERIOR PT",
            PartitionTool::AddAuxPt => "+ AUX PT",
            PartitionTool::DrawCut => "DRAW CUT",
            PartitionTool::DrawGuide => "DRAW GUIDE (non-splitting)",
            PartitionTool::Midpoint => "MIDPOINT (click line or 2 pts)",
            PartitionTool::Foot => "PERP (vertex -> line)",
            PartitionTool::Intersect => "INTERSECT (line 1 -> line 2)",
            PartitionTool::Parallel => "PARALLEL (ref line -> pt -> target line)",
            PartitionTool::Bisector => "BISECTOR (A -> apex B -> C)",
            PartitionTool::Compass => "COMPASS (C1 -> R1 -> line or C2 -> R2)",
            PartitionTool::RotatePt => "ROTATE (pivot -> pt)",
            PartitionTool::StampTile => "STAMP TILE (click 2 pts · R: edge · M: mirror)",
            PartitionTool::Erase => "ERASE",
        }
    };
    let frame_tag = if studio.geom.canonical_frame { "Canonical" } else { "In-Place" };
    let hud_text = format!(
        "{mode_tag}  ·  {}.{} [d{} · {frame_tag}]  ·  ↑{} ↓{}  ·  C: Frame · Tab/Enter/Bksp: Navigate · Scroll: Zoom",
        sel_key.0, sel_key.1, studio.geom.focus_stack.len(), studio.geom.up_depth, studio.geom.down_depth
    );
    let hud_pos = Pos2::new(rect.min.x + 10.0, rect.max.y - 10.0);
    let galley = painter.layout_no_wrap(hud_text, egui::FontId::monospace(10.5), Color32::from_gray(205));
    let bg = Rect::from_min_size(
        Pos2::new(hud_pos.x - 6.0, hud_pos.y - galley.size().y - 4.0),
        galley.size() + Vec2::new(12.0, 8.0),
    );
    painter.rect_filled(bg, CornerRadius::same(4), Color32::from_rgba_unmultiplied(18, 21, 28, 210));
    painter.galley(Pos2::new(hud_pos.x, hud_pos.y - galley.size().y), galley, Color32::WHITE);

    outcome
}

/// Interactive blank-grid Blueprint editor for sketching a new tile polygon
/// vertex-by-vertex with full Ruler & Compass construction tools
/// (shown automatically for Empty Patterns, or via `+ Tile → Sketch Polygon`).
fn ui_blank_tile_sketch_canvas(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    tile_list: &[(String, Vec<[f64; 2]>)],
) -> Option<DocSyncOutcome> {
    let mut outcome: Option<DocSyncOutcome> = None;
    let has_existing_tiles = !tile_list.is_empty();

    let bp_focus_id = blueprint_focus_id();
    ui.memory_mut(|m| {
        if m.focused().is_none() && !m.any_popup_open() {
            m.request_focus(bp_focus_id);
        }
        if m.focused() == Some(bp_focus_id) {
            m.set_focus_lock_filter(
                bp_focus_id,
                egui::EventFilter {
                    tab: true,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: true,
                },
            );
        }
    });

    // Helper closure to commit `draft_tile_verts` into a real tile + empty partition (+ pattern if empty).
    let commit_draft = |studio: &mut StudioState| -> Option<DocSyncOutcome> {
        match finalize_draft_tile_polygon(&studio.geom.draft_tile_verts) {
            Ok(pts) => {
                let base = if studio.geom.new_tile_name.trim().is_empty() {
                    default_name_for_sides(pts.len()).to_string()
                } else {
                    sanitize_ident(&studio.geom.new_tile_name)
                };
                let unique = next_unique_tile_name(tile_list, &base);
                let u_clone = unique.clone();
                let res = studio.mutate_ast(true, |f| {
                    add_tile_with_default_partition(f, &u_clone, &pts);
                    true
                });
                studio.geom.new_tile_name.clear();
                studio.geom.focus_partition(unique, "split".to_string(), true);
                res
            }
            Err(err) => {
                studio.geom.draft_tile_error = Some(err);
                None
            }
        }
    };

    // Keyboard shortcuts when canvas owns focus
    let bp_has_focus = ui.memory(|m| m.focused() == Some(bp_focus_id));
    if !ui.ctx().wants_keyboard_input() || bp_has_focus {
        let (cmd, key_enter, key_bs, key_esc, key_f, key_a, key_m) = ui.input(|i| {
            (
                i.modifiers.command || i.modifiers.ctrl || i.modifiers.alt,
                i.key_pressed(egui::Key::Enter),
                i.key_pressed(egui::Key::Backspace),
                i.key_pressed(egui::Key::Escape),
                i.key_pressed(egui::Key::F),
                i.key_pressed(egui::Key::A),
                i.key_pressed(egui::Key::M),
            )
        });
        if !cmd {
            if key_enter && studio.geom.draft_tile_verts.len() >= 3 {
                outcome = commit_draft(studio);
            }
            if key_bs && !studio.geom.draft_tile_verts.is_empty() {
                let last_idx = studio.geom.draft_tile_verts.len() - 1;
                delete_sketch_pt(&mut studio.geom, SketchPtRef::Corner(last_idx));
                studio.geom.draft_tile_error = None;
            }
            if key_esc {
                let had_progress = !studio.geom.sketch_picked_pts.is_empty()
                    || studio.geom.sketch_picked_line.is_some()
                    || studio.geom.sketch_parallel_pt.is_some()
                    || studio.geom.sketch_ngon_start.is_some();
                if had_progress {
                    studio.geom.clear_sketch_progress();
                } else if !studio.geom.draft_tile_verts.is_empty()
                    || !studio.geom.draft_aux_pts.is_empty()
                    || !studio.geom.draft_guides.is_empty()
                {
                    studio.geom.clear_sketch_draft();
                } else if has_existing_tiles {
                    studio.geom.sketch_new_tile_mode = false;
                }
            }
            if key_f {
                studio.geom.camera.initialized = false;
            }
            if key_a {
                studio.geom.sketch_emit_as_corner = !studio.geom.sketch_emit_as_corner;
            }
            if key_m && studio.geom.sketch_tool == SketchTool::RegularNgon {
                studio.geom.sketch_ngon_flipped = !studio.geom.sketch_ngon_flipped;
            }
        }
    }

    // ── Top Sketch Toolbar (2 compact rows: Primary + Construction Tools) ─────
    egui::Frame::new()
        .fill(Color32::from_rgb(24, 27, 34))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            // Row 1: Tile Name + Finish / Undo / Clear + Quick Preset + Snap
            ui.horizontal_wrapped(|ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgb(32, 78, 108))
                    .corner_radius(CornerRadius::same(4))
                    .inner_margin(egui::Margin::symmetric(6, 1))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new("Sketch Tile")
                                .small()
                                .strong()
                                .monospace()
                                .color(Color32::from_rgb(220, 240, 255)),
                        );
                    });

                ui.label(egui::RichText::new("Name:").small());
                ui.add(
                    egui::TextEdit::singleline(&mut studio.geom.new_tile_name)
                        .desired_width(84.0)
                        .hint_text("auto (pent)"),
                );

                let n_pts = studio.geom.draft_tile_verts.len();
                let finish_btn = ui
                    .add_enabled(
                        n_pts >= 3,
                        egui::Button::new(format!("Finish Tile ({n_pts} pts) (Enter)")).small(),
                    )
                    .on_hover_text("Close the polygon and create this tile (or click v0 / press Enter)");
                if finish_btn.clicked() {
                    outcome = commit_draft(studio);
                }

                if ui
                    .add_enabled(n_pts > 0, egui::Button::new("Undo Pt (Bksp)").small())
                    .on_hover_text("Remove the last placed tile corner")
                    .clicked()
                {
                    let last_idx = studio.geom.draft_tile_verts.len() - 1;
                    delete_sketch_pt(&mut studio.geom, SketchPtRef::Corner(last_idx));
                    studio.geom.draft_tile_error = None;
                }
                let has_any_draft = n_pts > 0
                    || !studio.geom.draft_aux_pts.is_empty()
                    || !studio.geom.draft_guides.is_empty();
                if ui
                    .add_enabled(has_any_draft, egui::Button::new("Clear").small())
                    .on_hover_text("Clear all draft corners, aux points, and guide lines")
                    .clicked()
                {
                    studio.geom.clear_sketch_draft();
                }
                if has_existing_tiles && ui.small_button("Cancel").clicked() {
                    studio.geom.sketch_new_tile_mode = false;
                    studio.geom.clear_sketch_draft();
                }

                ui.separator();
                ui.menu_button("Quick Preset", |ui| {
                    for &(label, pts) in TILE_PRESETS {
                        if ui.button(label).clicked() {
                            let base = if studio.geom.new_tile_name.trim().is_empty() {
                                label.to_lowercase().replace(' ', "_")
                            } else {
                                sanitize_ident(&studio.geom.new_tile_name)
                            };
                            let unique = next_unique_tile_name(tile_list, &base);
                            let u_clone = unique.clone();
                            let pts_vec: Vec<[f64; 2]> = pts.to_vec();
                            outcome = studio.mutate_ast(true, |f| {
                                add_tile_with_default_partition(f, &u_clone, &pts_vec);
                                true
                            });
                            studio.geom.sketch_new_tile_mode = false;
                            studio.geom.clear_sketch_draft();
                            studio.geom.new_tile_name.clear();
                            studio.geom.focus_partition(unique, "split".to_string(), true);
                            ui.close_menu();
                        }
                    }
                });
                if ui.small_button("Code Tab").clicked() {
                    studio.open = true;
                    studio.tab = StudioTab::Code;
                }
                if ui.small_button("Reset View (F)").clicked() {
                    studio.geom.camera.initialized = false;
                }
                ui.separator();
                ui.label(egui::RichText::new("Snap:").small());
                egui::ComboBox::from_id_salt("sketch_snap_combo")
                    .width(64.0)
                    .selected_text(studio.geom.snap.label())
                    .show_ui(ui, |ui| {
                        for m in [SnapMode::Smart, SnapMode::Grid025, SnapMode::Grid010, SnapMode::Grid005, SnapMode::Off] {
                            ui.selectable_value(&mut studio.geom.snap, m, m.label());
                        }
                    });
            });

            // Row 2: Sketch & Ruler-and-Compass Construction Tools
            ui.horizontal_wrapped(|ui| {
                for (tool, label, hint) in [
                    (SketchTool::PlaceVertex, "+ Corner", "Click grid or snap to any aux point to add polygon corners; drag any point to adjust"),
                    (SketchTool::AddAux, "+ Aux", "Place a purple auxiliary construction point without adding a polygon corner"),
                    (SketchTool::DrawGuide, "Guide", "Draw a dashed construction line between 2 points (or click empty space to drop an aux point)"),
                    (SketchTool::RegularNgon, "N-gon", "Click 2 points for the first edge of a regular N-gon (e.g. 5 = Pentagon; M flips side)"),
                    (SketchTool::Midpoint, "Midpoint", "Click any line or 2 points to place their exact midpoint"),
                    (SketchTool::Foot, "Perp", "Drop a 90° perpendicular from a point onto any edge or guide line"),
                    (SketchTool::Intersect, "Intersect", "Click any 2 lines (edges or guides) to place their exact intersection"),
                    (SketchTool::Parallel, "Parallel", "Click reference line -> through-point -> target line"),
                    (SketchTool::Bisector, "Bisector", "Click 3 points A -> Apex B -> C to bisect angle ABC"),
                    (SketchTool::Compass, "Compass", "Click center C1 -> radius pt R1, then a line (Circle×Line) or C2 -> R2 -> branch (Circle×Circle)"),
                    (SketchTool::RotatePt, "Rotate", "Click pivot -> target point to rotate by exact angle (e.g. 108° or 72° for pentagons!)"),
                    (SketchTool::Erase, "Erase", "Click any corner, aux point, or guide line to delete it"),
                ] {
                    let r = ui.selectable_value(&mut studio.geom.sketch_tool, tool, label).on_hover_text(hint);
                    if r.clicked() {
                        studio.geom.clear_sketch_progress();
                    }
                }

                ui.separator();
                ui.label(egui::RichText::new("Add as:").small().weak());
                ui.selectable_value(&mut studio.geom.sketch_emit_as_corner, true, "Corner")
                    .on_hover_text("Constructions append directly to the tile polygon corners v0..vN (A toggles)");
                ui.selectable_value(&mut studio.geom.sketch_emit_as_corner, false, "Aux")
                    .on_hover_text("Constructions create purple helper points + dashed guides (A toggles)");

                // Contextual controls for N-gon / Rotate / active step hint
                if studio.geom.sketch_tool == SketchTool::RegularNgon {
                    ui.separator();
                    ui.label(egui::RichText::new("Sides:").small());
                    ui.add(egui::DragValue::new(&mut studio.geom.sketch_ngon_sides).range(3..=16));
                    for n in [3usize, 4, 5, 6, 8] {
                        if ui.selectable_label(studio.geom.sketch_ngon_sides == n, format!("{n}")).clicked() {
                            studio.geom.sketch_ngon_sides = n;
                        }
                    }
                    ui.toggle_value(&mut studio.geom.sketch_ngon_flipped, "Flip (M)")
                        .on_hover_text("Flip which side of the first edge the N-gon builds onto (M)");
                } else if studio.geom.sketch_tool == SketchTool::RotatePt {
                    ui.separator();
                    ui.label(egui::RichText::new("Angle:").small());
                    ui.add(
                        egui::DragValue::new(&mut studio.geom.rotate_angle_deg)
                            .speed(1.0)
                            .range(-360.0..=360.0)
                            .suffix("°"),
                    );
                    for deg in [36.0, 45.0, 60.0, 72.0, 90.0, 108.0, 120.0] {
                        let active = (studio.geom.rotate_angle_deg - deg).abs() < 0.01;
                        if ui.selectable_label(active, format!("{deg:.0}°")).clicked() {
                            studio.geom.rotate_angle_deg = deg;
                        }
                    }
                    if ui.small_button("±").on_hover_text("Flip rotation sign (CW / CCW)").clicked() {
                        studio.geom.rotate_angle_deg = -studio.geom.rotate_angle_deg;
                    }
                } else if let Some(hint) = active_sketch_step_hint(&studio.geom) {
                    ui.separator();
                    ui.label(egui::RichText::new(hint).small().color(Color32::from_rgb(130, 230, 255)));
                }
            });
        });

    // ── Interactive Blank Grid Canvas ─────────────────────────────────────────
    let avail = ui.available_size();
    let (rect, _) = ui.allocate_exact_size(
        Vec2::new(avail.x.max(200.0), avail.y.max(200.0)),
        egui::Sense::hover(),
    );
    let resp = ui.interact(rect, bp_focus_id, egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    if resp.clicked() || resp.drag_started() || resp.secondary_clicked() {
        ui.memory_mut(|m| {
            m.request_focus(bp_focus_id);
            m.set_focus_lock_filter(
                bp_focus_id,
                egui::EventFilter {
                    tab: true,
                    horizontal_arrows: true,
                    vertical_arrows: true,
                    escape: true,
                },
            );
        });
    }
    painter.rect_filled(rect, 0.0, Color32::from_rgb(15, 17, 23));

    // Initialize clean default view framing [-0.3, 1.3] around [0.5, 0.5]
    if !studio.geom.camera.initialized {
        let min_dim = rect.width().min(rect.height()).max(120.0) as f64;
        studio.geom.camera.center = [0.5, 0.5];
        studio.geom.camera.scale = (min_dim * 0.56).clamp(80.0, 600.0);
        studio.geom.camera.initialized = true;
        studio.geom.camera.pending_fit = None;
    }

    // Zoom around cursor with scroll wheel
    let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
    if scroll_y != 0.0 {
        if let Some(mouse) = resp.hover_pos() {
            let old_view = CanvasView {
                rect,
                world_center: studio.geom.camera.center,
                scale: studio.geom.camera.scale,
            };
            let world_before = old_view.to_world(mouse);
            let factor = (1.0 + scroll_y as f64 * 0.0025).clamp(0.5, 2.0);
            studio.geom.camera.scale = (studio.geom.camera.scale * factor).clamp(15.0, 2e7);
            let dx = (mouse.x - rect.center().x) as f64;
            let dy = (mouse.y - rect.center().y) as f64;
            studio.geom.camera.center = [
                world_before[0] - dx / studio.geom.camera.scale,
                world_before[1] - dy / studio.geom.camera.scale,
            ];
        }
    }

    // Pan with middle drag OR Space + primary drag
    let space_held = ui.input(|i| i.key_down(egui::Key::Space));
    let is_panning = resp.dragged_by(egui::PointerButton::Middle)
        || (space_held && resp.dragged_by(egui::PointerButton::Primary));
    if is_panning {
        let delta = resp.drag_delta();
        studio.geom.camera.center[0] -= delta.x as f64 / studio.geom.camera.scale;
        studio.geom.camera.center[1] -= delta.y as f64 / studio.geom.camera.scale;
    }

    let view = CanvasView {
        rect,
        world_center: studio.geom.camera.center,
        scale: studio.geom.camera.scale,
    };

    // Adaptive coordinate grid + subtle unit reference labels
    let grid_step = nice_grid_step(48.0 / view.scale);
    draw_grid(&painter, &view, grid_step);
    for (pt, lbl) in [([0.0, 0.0], "(0, 0)"), ([1.0, 0.0], "(1, 0)"), ([0.0, 1.0], "(0, 1)")] {
        let sp = view.to_screen(pt);
        if rect.contains(sp) {
            painter.circle_filled(sp, 2.6, Color32::from_rgba_unmultiplied(145, 165, 200, 125));
            painter.text(
                sp + Vec2::new(5.0, 4.0),
                egui::Align2::LEFT_TOP,
                lbl,
                egui::FontId::monospace(9.5),
                Color32::from_rgba_unmultiplied(145, 165, 200, 120),
            );
        }
    }

    let hover_pos = resp.hover_pos();
    let draft_pts = studio.geom.draft_tile_verts.clone();
    let draft_aux = studio.geom.draft_aux_pts.clone();
    let draft_guides = studio.geom.draft_guides.clone();
    let draft_screen: Vec<Pos2> = draft_pts.iter().map(|&p| view.to_screen(p)).collect();

    let hovered_pt = hover_pos.and_then(|hp| find_nearest_sketch_pt(&studio.geom, &view, hp, 13.0));
    let hovered_guide_idx = if hovered_pt.is_none() {
        hover_pos.and_then(|hp| find_nearest_sketch_guide(&studio.geom, &view, hp, 10.0))
    } else {
        None
    };
    let hovering_close_v0 = studio.geom.sketch_tool == SketchTool::PlaceVertex
        && draft_pts.len() >= 3
        && hovered_pt == Some(SketchPtRef::Corner(0));

    // 1. Translucent polygon preview once >= 3 corners exist
    if draft_pts.len() >= 3 {
        let fill = if hovering_close_v0 {
            Color32::from_rgba_unmultiplied(90, 225, 175, 58)
        } else {
            Color32::from_rgba_unmultiplied(85, 165, 245, 36)
        };
        draw_polygon(&painter, &draft_pts, &view, fill, Stroke::NONE);
        draw_dashed_segment(
            &painter,
            *draft_screen.last().unwrap(),
            draft_screen[0],
            6.0,
            5.0,
            Stroke::new(
                if hovering_close_v0 { 2.4 } else { 1.4 },
                if hovering_close_v0 {
                    Color32::from_rgb(100, 245, 175)
                } else {
                    Color32::from_rgba_unmultiplied(140, 200, 255, 145)
                },
            ),
        );
    }

    // 2. Dashed Construction Guide Lines
    for (gi, &(ra, rb)) in draft_guides.iter().enumerate() {
        if let (Some(pa), Some(pb)) = (sketch_pt_pos(&studio.geom, ra), sketch_pt_pos(&studio.geom, rb)) {
            let is_erase_hover =
                studio.geom.sketch_tool == SketchTool::Erase && hovered_guide_idx == Some(gi);
            let col = if is_erase_hover {
                Color32::from_rgb(255, 125, 115)
            } else {
                Color32::from_rgba_unmultiplied(160, 205, 255, 195)
            };
            draw_dashed_segment(
                &painter,
                view.to_screen(pa),
                view.to_screen(pb),
                7.0,
                5.0,
                Stroke::new(if is_erase_hover { 2.8 } else { 1.7 }, col),
            );
        }
    }

    // 3. Placed Polygon Edges with live lengths
    for i in 0..draft_pts.len().saturating_sub(1) {
        let sa = draft_screen[i];
        let sb = draft_screen[i + 1];
        painter.line_segment([sa, sb], Stroke::new(2.4, Color32::from_rgb(130, 215, 255)));
        let mid = (sa + sb.to_vec2()) * 0.5;
        let len = geom::dist(draft_pts[i], draft_pts[i + 1]);
        if sa.distance(sb) > 32.0 {
            painter.text(
                mid + Vec2::new(0.0, -7.0),
                egui::Align2::CENTER_BOTTOM,
                format!("{len:.3}"),
                egui::FontId::monospace(9.5),
                Color32::from_rgba_unmultiplied(185, 220, 250, 195),
            );
        }
    }

    // 4. Persistent picked line & compass circles
    if let Some((la, lb)) = studio.geom.sketch_picked_line {
        if let (Some(pa), Some(pb)) = (sketch_pt_pos(&studio.geom, la), sketch_pt_pos(&studio.geom, lb)) {
            painter.line_segment(
                [view.to_screen(pa), view.to_screen(pb)],
                Stroke::new(3.0, Color32::from_rgb(100, 235, 255)),
            );
        }
    }
    let view_to_screen = |p: [f64; 2]| view.to_screen(p);
    if studio.geom.sketch_tool == SketchTool::Compass && studio.geom.sketch_picked_pts.len() >= 2 {
        if let (Some(c1), Some(r1p)) = (
            sketch_pt_pos(&studio.geom, studio.geom.sketch_picked_pts[0]),
            sketch_pt_pos(&studio.geom, studio.geom.sketch_picked_pts[1]),
        ) {
            draw_dashed_canon_circle(
                &painter,
                c1,
                geom::dist(c1, r1p),
                &view_to_screen,
                Stroke::new(1.8, Color32::from_rgba_unmultiplied(135, 225, 255, 210)),
            );
            if studio.geom.sketch_picked_pts.len() >= 4 {
                if let (Some(c2), Some(r2p)) = (
                    sketch_pt_pos(&studio.geom, studio.geom.sketch_picked_pts[2]),
                    sketch_pt_pos(&studio.geom, studio.geom.sketch_picked_pts[3]),
                ) {
                    draw_dashed_canon_circle(
                        &painter,
                        c2,
                        geom::dist(c2, r2p),
                        &view_to_screen,
                        Stroke::new(1.8, Color32::from_rgba_unmultiplied(215, 155, 255, 215)),
                    );
                }
            }
        }
    }

    // 5. Aux Construction Points (purple diamonds)
    for (ai, &wp) in draft_aux.iter().enumerate() {
        let sp = view.to_screen(wp);
        let r_ref = SketchPtRef::Aux(ai);
        let is_hover = hovered_pt == Some(r_ref);
        let is_picked = studio.geom.sketch_picked_pts.contains(&r_ref)
            || studio.geom.sketch_parallel_pt == Some(r_ref);
        let d = if is_hover || is_picked { 7.5 } else { 5.8 };
        let diamond = vec![
            Pos2::new(sp.x, sp.y - d),
            Pos2::new(sp.x + d, sp.y),
            Pos2::new(sp.x, sp.y + d),
            Pos2::new(sp.x - d, sp.y),
        ];
        painter.add(egui::Shape::convex_polygon(
            diamond,
            Color32::from_rgb(205, 130, 255),
            Stroke::new(1.3, Color32::from_rgb(245, 225, 255)),
        ));
        if is_picked {
            painter.circle_stroke(sp, d + 3.0, Stroke::new(2.0, Color32::WHITE));
        } else if is_hover {
            painter.circle_stroke(sp, d + 2.5, Stroke::new(1.5, Color32::WHITE));
        }
        painter.text(
            sp + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            format!("a{ai}"),
            egui::FontId::monospace(10.0),
            Color32::from_rgb(225, 190, 255),
        );
    }

    // 6. Placed Tile Corner Vertices (v0 golden, v1.. blue)
    for (i, (&wp, &sp)) in draft_pts.iter().zip(draft_screen.iter()).enumerate() {
        let r_ref = SketchPtRef::Corner(i);
        let is_hover = hovered_pt == Some(r_ref);
        let is_picked = studio.geom.sketch_picked_pts.contains(&r_ref)
            || studio.geom.sketch_parallel_pt == Some(r_ref);
        let col = if i == 0 {
            Color32::from_rgb(255, 210, 85)
        } else {
            Color32::from_rgb(115, 195, 255)
        };
        let r = if is_hover || is_picked { 7.4 } else { 5.8 };
        painter.circle_filled(sp, r, col);
        if is_picked || is_hover || i == 0 {
            painter.circle_stroke(sp, r + 2.5, Stroke::new(if is_picked { 2.0 } else { 1.6 }, Color32::WHITE));
        }
        painter.text(
            sp + Vec2::new(8.0, -8.0),
            egui::Align2::LEFT_BOTTOM,
            format!("v{i} ({:.2}, {:.2})", wp[0], wp[1]),
            egui::FontId::monospace(10.0),
            Color32::from_gray(235),
        );
    }

    // 7. Tool-specific Live Hover Previews
    let out_col = if studio.geom.sketch_emit_as_corner {
        Color32::from_rgb(135, 255, 175)
    } else {
        Color32::from_rgb(215, 145, 255)
    };
    if let Some(hp) = hover_pos {
        if studio.geom.draft_tile_dragging.is_none() && !is_panning {
            match studio.geom.sketch_tool {
                SketchTool::PlaceVertex => {
                    if hovering_close_v0 {
                        let s0 = draft_screen[0];
                        painter.circle_stroke(s0, 12.0, Stroke::new(2.4, Color32::from_rgb(100, 245, 175)));
                        painter.text(
                            s0 + Vec2::new(14.0, -10.0),
                            egui::Align2::LEFT_BOTTOM,
                            "Click v0 to close tile",
                            egui::FontId::monospace(10.5),
                            Color32::from_rgb(120, 250, 185),
                        );
                    } else {
                        let snapped = hovered_pt
                            .and_then(|r| sketch_pt_pos(&studio.geom, r))
                            .unwrap_or_else(|| snap_point(view.to_world(hp), studio.geom.snap));
                        let sp = view.to_screen(snapped);
                        if let Some(&last_s) = draft_screen.last() {
                            draw_dashed_segment(
                                &painter,
                                last_s,
                                sp,
                                7.0,
                                4.0,
                                Stroke::new(1.8, Color32::from_rgba_unmultiplied(145, 225, 255, 210)),
                            );
                        }
                        let ring_col = if hovered_pt.is_some() {
                            Color32::from_rgb(235, 140, 255)
                        } else {
                            Color32::from_rgb(120, 230, 255)
                        };
                        painter.circle_stroke(sp, 7.2, Stroke::new(2.0, ring_col));
                        painter.text(
                            sp + Vec2::new(10.0, 10.0),
                            egui::Align2::LEFT_TOP,
                            format!("({:.3}, {:.3})", snapped[0], snapped[1]),
                            egui::FontId::monospace(10.0),
                            Color32::from_rgba_unmultiplied(200, 220, 245, 210),
                        );
                    }
                }
                SketchTool::AddAux => {
                    let snapped = snap_point(view.to_world(hp), studio.geom.snap);
                    let sp = view.to_screen(snapped);
                    let d = 7.5;
                    painter.add(egui::Shape::closed_line(
                        vec![
                            Pos2::new(sp.x, sp.y - d),
                            Pos2::new(sp.x + d, sp.y),
                            Pos2::new(sp.x, sp.y + d),
                            Pos2::new(sp.x - d, sp.y),
                        ],
                        Stroke::new(2.0, Color32::from_rgb(215, 145, 255)),
                    ));
                }
                SketchTool::DrawGuide => {
                    if let Some(&start_ref) = studio.geom.sketch_picked_pts.first() {
                        if let Some(pa) = sketch_pt_pos(&studio.geom, start_ref) {
                            let end_w = hovered_pt
                                .and_then(|r| sketch_pt_pos(&studio.geom, r))
                                .unwrap_or_else(|| snap_point(view.to_world(hp), studio.geom.snap));
                            draw_dashed_segment(
                                &painter,
                                view.to_screen(pa),
                                view.to_screen(end_w),
                                7.0,
                                5.0,
                                Stroke::new(2.0, Color32::from_rgb(145, 225, 255)),
                            );
                        }
                    }
                }
                SketchTool::RegularNgon => {
                    let snap_w = hovered_pt
                        .and_then(|r| sketch_pt_pos(&studio.geom, r))
                        .unwrap_or_else(|| snap_point(view.to_world(hp), studio.geom.snap));
                    let sp = view.to_screen(snap_w);
                    painter.circle_stroke(sp, 7.5, Stroke::new(2.0, Color32::from_rgb(130, 240, 255)));
                    if let Some(p0) = studio.geom.sketch_ngon_start {
                        let s0 = view.to_screen(p0);
                        painter.circle_filled(s0, 5.5, Color32::from_rgb(255, 210, 85));
                        if let Some(poly) = compute_regular_ngon_from_edge(
                            p0,
                            snap_w,
                            studio.geom.sketch_ngon_sides,
                            studio.geom.sketch_ngon_flipped,
                        ) {
                            draw_polygon(
                                &painter,
                                &poly,
                                &view,
                                Color32::from_rgba_unmultiplied(100, 225, 255, 58),
                                Stroke::new(2.2, Color32::from_rgb(120, 235, 255)),
                            );
                            painter.line_segment([s0, sp], Stroke::new(3.0, Color32::from_rgb(255, 220, 100)));
                        }
                    }
                }
                SketchTool::Midpoint => {
                    if let Some(&start_ref) = studio.geom.sketch_picked_pts.first() {
                        if let (Some(pa), Some(pb)) = (
                            sketch_pt_pos(&studio.geom, start_ref),
                            hovered_pt.and_then(|r| sketch_pt_pos(&studio.geom, r)),
                        ) {
                            let m = geom::lerp(pa, pb, 0.5);
                            draw_dashed_segment(
                                &painter,
                                view.to_screen(pa),
                                view.to_screen(pb),
                                6.0,
                                4.0,
                                Stroke::new(1.8, Color32::from_rgb(130, 235, 255)),
                            );
                            painter.circle_filled(view.to_screen(m), 5.5, out_col);
                        }
                    } else if hovered_pt.is_none() {
                        if let Some((la, lb)) = find_hovered_sketch_line(&studio.geom, &view, hp) {
                            if let (Some(pa), Some(pb)) =
                                (sketch_pt_pos(&studio.geom, la), sketch_pt_pos(&studio.geom, lb))
                            {
                                painter.line_segment(
                                    [view.to_screen(pa), view.to_screen(pb)],
                                    Stroke::new(2.8, Color32::from_rgba_unmultiplied(110, 230, 255, 185)),
                                );
                                painter.circle_filled(view.to_screen(geom::lerp(pa, pb, 0.5)), 5.5, out_col);
                            }
                        }
                    }
                }
                SketchTool::Foot => {
                    if let Some(&start_ref) = studio.geom.sketch_picked_pts.first() {
                        if let Some(pa) = sketch_pt_pos(&studio.geom, start_ref) {
                            if let Some((la, lb)) = find_hovered_sketch_line(&studio.geom, &view, hp) {
                                if let (Some(pla), Some(plb)) =
                                    (sketch_pt_pos(&studio.geom, la), sketch_pt_pos(&studio.geom, lb))
                                {
                                    let ab = geom::sub(plb, pla);
                                    let lsq = geom::dot(ab, ab);
                                    if lsq > 1e-12 {
                                        let t = geom::dot(geom::sub(pa, pla), ab) / lsq;
                                        let foot = geom::add(pla, geom::scale(ab, t));
                                        painter.line_segment(
                                            [view.to_screen(pla), view.to_screen(plb)],
                                            Stroke::new(2.8, Color32::from_rgba_unmultiplied(110, 230, 255, 190)),
                                        );
                                        draw_dashed_segment(
                                            &painter,
                                            view.to_screen(pa),
                                            view.to_screen(foot),
                                            6.0,
                                            4.0,
                                            Stroke::new(2.0, out_col),
                                        );
                                        painter.circle_filled(view.to_screen(foot), 5.5, out_col);
                                    }
                                }
                            }
                        }
                    }
                }
                SketchTool::Intersect => {
                    if let Some((lc, ld)) = find_hovered_sketch_line(&studio.geom, &view, hp) {
                        if let (Some(pc), Some(pd)) =
                            (sketch_pt_pos(&studio.geom, lc), sketch_pt_pos(&studio.geom, ld))
                        {
                            painter.line_segment(
                                [view.to_screen(pc), view.to_screen(pd)],
                                Stroke::new(2.8, Color32::from_rgba_unmultiplied(135, 235, 255, 195)),
                            );
                            if let Some((la, lb)) = studio.geom.sketch_picked_line {
                                if let (Some(pa), Some(pb)) =
                                    (sketch_pt_pos(&studio.geom, la), sketch_pt_pos(&studio.geom, lb))
                                {
                                    if let Some(hit) = preview_line_intersection(pa, pb, pc, pd) {
                                        let sh = view.to_screen(hit);
                                        draw_dashed_segment(
                                            &painter,
                                            view.to_screen(pa),
                                            sh,
                                            5.0,
                                            4.0,
                                            Stroke::new(1.3, Color32::from_rgba_unmultiplied(140, 225, 255, 145)),
                                        );
                                        draw_dashed_segment(
                                            &painter,
                                            view.to_screen(pc),
                                            sh,
                                            5.0,
                                            4.0,
                                            Stroke::new(1.3, Color32::from_rgba_unmultiplied(140, 225, 255, 145)),
                                        );
                                        painter.circle_filled(sh, 5.5, out_col);
                                        painter.circle_stroke(sh, 9.0, Stroke::new(1.6, Color32::WHITE));
                                    }
                                }
                            }
                        }
                    }
                }
                SketchTool::Parallel => {
                    if studio.geom.sketch_picked_line.is_none() {
                        if let Some((la, lb)) = find_hovered_sketch_line(&studio.geom, &view, hp) {
                            if let (Some(pa), Some(pb)) =
                                (sketch_pt_pos(&studio.geom, la), sketch_pt_pos(&studio.geom, lb))
                            {
                                painter.line_segment(
                                    [view.to_screen(pa), view.to_screen(pb)],
                                    Stroke::new(2.8, Color32::from_rgba_unmultiplied(110, 230, 255, 195)),
                                );
                            }
                        }
                    } else if let (Some((ra, rb)), Some(through)) =
                        (studio.geom.sketch_picked_line, studio.geom.sketch_parallel_pt)
                    {
                        if let (Some(pa), Some(pb), Some(pt)) = (
                            sketch_pt_pos(&studio.geom, ra),
                            sketch_pt_pos(&studio.geom, rb),
                            sketch_pt_pos(&studio.geom, through),
                        ) {
                            if let Some((e0, e1)) = find_hovered_sketch_line(&studio.geom, &view, hp) {
                                if let (Some(pe0), Some(pe1)) =
                                    (sketch_pt_pos(&studio.geom, e0), sketch_pt_pos(&studio.geom, e1))
                                {
                                    painter.line_segment(
                                        [view.to_screen(pe0), view.to_screen(pe1)],
                                        Stroke::new(2.8, Color32::from_rgba_unmultiplied(150, 235, 255, 190)),
                                    );
                                    if let Some(hit) = preview_parallel_hit(pt, pa, pb, pe0, pe1) {
                                        draw_dashed_segment(
                                            &painter,
                                            view.to_screen(pt),
                                            view.to_screen(hit),
                                            6.0,
                                            4.0,
                                            Stroke::new(2.0, out_col),
                                        );
                                        painter.circle_filled(view.to_screen(hit), 5.5, out_col);
                                    }
                                }
                            }
                        }
                    }
                }
                SketchTool::Bisector => {
                    let pv = &studio.geom.sketch_picked_pts;
                    if pv.len() == 1 {
                        if let Some(pa) = sketch_pt_pos(&studio.geom, pv[0]) {
                            let end_s = hovered_pt
                                .and_then(|r| sketch_pt_pos(&studio.geom, r))
                                .map(&view_to_screen)
                                .unwrap_or(hp);
                            draw_dashed_segment(
                                &painter,
                                view.to_screen(pa),
                                end_s,
                                6.0,
                                4.0,
                                Stroke::new(1.8, Color32::from_rgb(150, 225, 255)),
                            );
                        }
                    } else if pv.len() == 2 {
                        if let (Some(pa), Some(pb)) =
                            (sketch_pt_pos(&studio.geom, pv[0]), sketch_pt_pos(&studio.geom, pv[1]))
                        {
                            let sa = view.to_screen(pa);
                            let sb = view.to_screen(pb);
                            painter.line_segment([sa, sb], Stroke::new(2.2, Color32::from_rgb(130, 225, 255)));
                            if let Some(pc) = hovered_pt.and_then(|r| sketch_pt_pos(&studio.geom, r)) {
                                painter.line_segment([sb, view.to_screen(pc)], Stroke::new(2.2, Color32::from_rgb(130, 225, 255)));
                                if let Some(hit) = preview_angle_bisector_hit(pa, pb, pc) {
                                    let sh = view.to_screen(hit);
                                    draw_dashed_segment(&painter, sb, sh, 6.0, 4.0, Stroke::new(2.0, out_col));
                                    painter.circle_filled(sh, 5.5, out_col);
                                }
                            }
                        }
                    }
                }
                SketchTool::Compass => {
                    let pv = &studio.geom.sketch_picked_pts;
                    if pv.len() == 1 {
                        if let Some(c1) = sketch_pt_pos(&studio.geom, pv[0]) {
                            let r_pt = hovered_pt
                                .and_then(|r| sketch_pt_pos(&studio.geom, r))
                                .unwrap_or_else(|| view.to_world(hp));
                            draw_dashed_canon_circle(
                                &painter,
                                c1,
                                geom::dist(c1, r_pt),
                                &view_to_screen,
                                Stroke::new(1.6, Color32::from_rgba_unmultiplied(135, 225, 255, 195)),
                            );
                        }
                    } else if pv.len() == 2 && hovered_pt.is_none() {
                        if let (Some(c1), Some(r1p)) =
                            (sketch_pt_pos(&studio.geom, pv[0]), sketch_pt_pos(&studio.geom, pv[1]))
                        {
                            let rad = geom::dist(c1, r1p);
                            if let Some((la, lb)) = find_hovered_sketch_line(&studio.geom, &view, hp) {
                                if let (Some(pa), Some(pb)) =
                                    (sketch_pt_pos(&studio.geom, la), sketch_pt_pos(&studio.geom, lb))
                                {
                                    painter.line_segment(
                                        [view.to_screen(pa), view.to_screen(pb)],
                                        Stroke::new(2.6, Color32::from_rgba_unmultiplied(130, 230, 255, 185)),
                                    );
                                    if let Some((neg_pt, pos_pt)) = preview_circle_line_hits(c1, rad, pa, pb) {
                                        let s_neg = view.to_screen(neg_pt);
                                        let s_pos = view.to_screen(pos_pt);
                                        let pick_pos = s_pos.distance(hp) <= s_neg.distance(hp);
                                        let chosen = if pick_pos { s_pos } else { s_neg };
                                        let other = if pick_pos { s_neg } else { s_pos };
                                        painter.circle_filled(other, 4.0, Color32::from_rgba_unmultiplied(180, 200, 230, 150));
                                        painter.circle_filled(chosen, 5.8, out_col);
                                        painter.circle_stroke(chosen, 9.0, Stroke::new(1.6, Color32::WHITE));
                                    }
                                }
                            }
                        }
                    } else if pv.len() == 3 {
                        if let (Some(c1), Some(r1p), Some(c2)) = (
                            sketch_pt_pos(&studio.geom, pv[0]),
                            sketch_pt_pos(&studio.geom, pv[1]),
                            sketch_pt_pos(&studio.geom, pv[2]),
                        ) {
                            let r2_pt = hovered_pt
                                .and_then(|r| sketch_pt_pos(&studio.geom, r))
                                .unwrap_or_else(|| view.to_world(hp));
                            let r1 = geom::dist(c1, r1p);
                            let r2 = geom::dist(c2, r2_pt);
                            draw_dashed_canon_circle(
                                &painter,
                                c2,
                                r2,
                                &view_to_screen,
                                Stroke::new(1.6, Color32::from_rgba_unmultiplied(215, 155, 255, 200)),
                            );
                            if let Some((neg_pt, pos_pt)) = preview_circle_circle_hits(c1, r1, c2, r2) {
                                painter.circle_filled(view.to_screen(neg_pt), 4.8, out_col);
                                painter.circle_filled(view.to_screen(pos_pt), 4.8, out_col);
                            }
                        }
                    } else if pv.len() == 4 {
                        if let (Some(c1), Some(r1p), Some(c2), Some(r2p)) = (
                            sketch_pt_pos(&studio.geom, pv[0]),
                            sketch_pt_pos(&studio.geom, pv[1]),
                            sketch_pt_pos(&studio.geom, pv[2]),
                            sketch_pt_pos(&studio.geom, pv[3]),
                        ) {
                            if let Some((neg_pt, pos_pt)) =
                                preview_circle_circle_hits(c1, geom::dist(c1, r1p), c2, geom::dist(c2, r2p))
                            {
                                let s_neg = view.to_screen(neg_pt);
                                let s_pos = view.to_screen(pos_pt);
                                let pick_pos = s_pos.distance(hp) <= s_neg.distance(hp);
                                let chosen = if pick_pos { s_pos } else { s_neg };
                                let other = if pick_pos { s_neg } else { s_pos };
                                painter.circle_filled(other, 4.2, Color32::from_rgba_unmultiplied(180, 200, 230, 160));
                                painter.circle_filled(chosen, 6.0, out_col);
                                painter.circle_stroke(chosen, 9.5, Stroke::new(1.8, Color32::WHITE));
                            }
                        }
                    }
                }
                SketchTool::RotatePt => {
                    if let Some(&origin_ref) = studio.geom.sketch_picked_pts.first() {
                        if let Some(po) = sketch_pt_pos(&studio.geom, origin_ref) {
                            let so = view.to_screen(po);
                            painter.circle_stroke(so, 10.5, Stroke::new(1.8, Color32::from_rgb(255, 210, 105)));
                            if let Some(target_ref) = hovered_pt {
                                if target_ref != origin_ref {
                                    if let Some(pt) = sketch_pt_pos(&studio.geom, target_ref) {
                                        let rot_pt =
                                            preview_rotated_point(po, pt, studio.geom.rotate_angle_deg);
                                        let sr = view.to_screen(rot_pt);
                                        let steps = 20;
                                        let mut prev = view.to_screen(pt);
                                        for s in 1..=steps {
                                            let ang =
                                                studio.geom.rotate_angle_deg * (s as f64 / steps as f64);
                                            let cur = view.to_screen(preview_rotated_point(po, pt, ang));
                                            if s % 2 == 1 {
                                                painter.line_segment(
                                                    [prev, cur],
                                                    Stroke::new(
                                                        1.6,
                                                        Color32::from_rgba_unmultiplied(255, 220, 115, 195),
                                                    ),
                                                );
                                            }
                                            prev = cur;
                                        }
                                        draw_dashed_segment(&painter, so, sr, 6.0, 4.0, Stroke::new(2.0, out_col));
                                        painter.circle_filled(sr, 5.8, out_col);
                                        painter.circle_stroke(sr, 8.8, Stroke::new(1.5, Color32::WHITE));
                                    }
                                }
                            }
                        }
                    }
                }
                SketchTool::Erase => {}
            }
        }
    }

    // Gentle center prompt when nothing has been placed yet
    if draft_pts.is_empty() && draft_aux.is_empty() {
        painter.text(
            rect.center() - Vec2::new(0.0, 24.0),
            egui::Align2::CENTER_CENTER,
            "Click the grid to place vertices — or use N-gon, Rotate, or Compass above",
            egui::FontId::proportional(15.0),
            Color32::from_rgba_unmultiplied(210, 225, 245, 190),
        );
        painter.text(
            rect.center() + Vec2::new(0.0, 2.0),
            egui::Align2::CENTER_CENTER,
            "Tip for a pentagon: use N-gon (Sides=5) OR place v0, v1 then Rotate by 108°",
            egui::FontId::monospace(11.0),
            Color32::from_rgba_unmultiplied(150, 185, 220, 175),
        );
    }

    // ── Pointer Interactions ──────────────────────────────────────────────────
    if !space_held {
        // Point dragging works in PlaceVertex / AddAux mode
        if matches!(studio.geom.sketch_tool, SketchTool::PlaceVertex | SketchTool::AddAux) {
            if resp.drag_started_by(egui::PointerButton::Primary) {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if let Some(pt_ref) = find_nearest_sketch_pt(&studio.geom, &view, pos, 13.0) {
                        studio.geom.draft_tile_dragging = Some(pt_ref);
                    }
                }
            }
            if resp.dragged_by(egui::PointerButton::Primary) {
                if let (Some(pt_ref), Some(pos)) = (studio.geom.draft_tile_dragging, resp.interact_pointer_pos()) {
                    let snapped = snap_point(view.to_world(pos), studio.geom.snap);
                    match pt_ref {
                        SketchPtRef::Corner(vi) if vi < studio.geom.draft_tile_verts.len() => {
                            studio.geom.draft_tile_verts[vi] = snapped;
                            studio.geom.draft_tile_error = None;
                        }
                        SketchPtRef::Aux(ai) if ai < studio.geom.draft_aux_pts.len() => {
                            studio.geom.draft_aux_pts[ai] = snapped;
                        }
                        _ => {}
                    }
                }
            }
            if resp.drag_stopped() {
                studio.geom.draft_tile_dragging = None;
            }
        }

        if resp.double_clicked()
            && studio.geom.sketch_tool == SketchTool::PlaceVertex
            && studio.geom.draft_tile_verts.len() >= 3
        {
            outcome = commit_draft(studio);
        } else if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                match studio.geom.sketch_tool {
                    SketchTool::PlaceVertex => {
                        let hit_v0 = studio.geom.draft_tile_verts.len() >= 3
                            && draft_screen.first().map_or(false, |s0| s0.distance(pos) <= 14.0);
                        if hit_v0 {
                            outcome = commit_draft(studio);
                        } else {
                            let snapped = find_nearest_sketch_pt(&studio.geom, &view, pos, 13.0)
                                .and_then(|r| sketch_pt_pos(&studio.geom, r))
                                .unwrap_or_else(|| snap_point(view.to_world(pos), studio.geom.snap));
                            let dup_last = studio
                                .geom
                                .draft_tile_verts
                                .last()
                                .map_or(false, |&prev| geom::dist(prev, snapped) < 1e-4);
                            if !dup_last {
                                studio.geom.draft_tile_verts.push(snapped);
                                studio.geom.draft_tile_error = None;
                            }
                        }
                    }
                    SketchTool::AddAux => {
                        let snapped = snap_point(view.to_world(pos), studio.geom.snap);
                        studio.geom.draft_aux_pts.push(snapped);
                    }
                    SketchTool::DrawGuide => {
                        let pt_ref = if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                            r
                        } else {
                            let snapped = snap_point(view.to_world(pos), studio.geom.snap);
                            let idx = studio.geom.draft_aux_pts.len();
                            studio.geom.draft_aux_pts.push(snapped);
                            SketchPtRef::Aux(idx)
                        };
                        if let Some(start_ref) = studio.geom.sketch_picked_pts.pop() {
                            add_sketch_guide(&mut studio.geom, start_ref, pt_ref);
                        } else {
                            studio.geom.sketch_picked_pts.push(pt_ref);
                        }
                    }
                    SketchTool::RegularNgon => {
                        let snap_w = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0)
                            .and_then(|r| sketch_pt_pos(&studio.geom, r))
                            .unwrap_or_else(|| snap_point(view.to_world(pos), studio.geom.snap));
                        if let Some(p0) = studio.geom.sketch_ngon_start.take() {
                            if let Some(poly) = compute_regular_ngon_from_edge(
                                p0,
                                snap_w,
                                studio.geom.sketch_ngon_sides,
                                studio.geom.sketch_ngon_flipped,
                            ) {
                                studio.geom.draft_tile_verts = poly;
                                studio.geom.draft_tile_error = None;
                                studio.geom.sketch_tool = SketchTool::PlaceVertex;
                            }
                        } else {
                            studio.geom.sketch_ngon_start = Some(snap_w);
                        }
                    }
                    SketchTool::Midpoint => {
                        if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                            if let Some(start_ref) = studio.geom.sketch_picked_pts.pop() {
                                if start_ref != r {
                                    if let (Some(pa), Some(pb)) =
                                        (sketch_pt_pos(&studio.geom, start_ref), sketch_pt_pos(&studio.geom, r))
                                    {
                                        add_sketch_constructed_pt(&mut studio.geom, geom::lerp(pa, pb, 0.5), None);
                                    }
                                }
                            } else {
                                studio.geom.sketch_picked_pts.push(r);
                            }
                        } else if studio.geom.sketch_picked_pts.is_empty() {
                            if let Some((la, lb)) = find_hovered_sketch_line(&studio.geom, &view, pos) {
                                if let (Some(pa), Some(pb)) =
                                    (sketch_pt_pos(&studio.geom, la), sketch_pt_pos(&studio.geom, lb))
                                {
                                    add_sketch_constructed_pt(&mut studio.geom, geom::lerp(pa, pb, 0.5), None);
                                }
                            }
                        } else {
                            studio.geom.sketch_picked_pts.clear();
                        }
                    }
                    SketchTool::Foot => {
                        if let Some(start_ref) = studio.geom.sketch_picked_pts.first().copied() {
                            if let Some((la, lb)) = find_hovered_sketch_line(&studio.geom, &view, pos) {
                                if let (Some(pa), Some(pla), Some(plb)) = (
                                    sketch_pt_pos(&studio.geom, start_ref),
                                    sketch_pt_pos(&studio.geom, la),
                                    sketch_pt_pos(&studio.geom, lb),
                                ) {
                                    let ab = geom::sub(plb, pla);
                                    let lsq = geom::dot(ab, ab);
                                    if lsq > 1e-12 {
                                        let t = geom::dot(geom::sub(pa, pla), ab) / lsq;
                                        let foot = geom::add(pla, geom::scale(ab, t));
                                        add_sketch_constructed_pt(&mut studio.geom, foot, Some(start_ref));
                                    }
                                }
                                studio.geom.sketch_picked_pts.clear();
                            } else if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                                studio.geom.sketch_picked_pts = vec![r];
                            } else {
                                studio.geom.sketch_picked_pts.clear();
                            }
                        } else if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                            studio.geom.sketch_picked_pts = vec![r];
                        }
                    }
                    SketchTool::Intersect => {
                        if let Some((lc, ld)) = find_hovered_sketch_line(&studio.geom, &view, pos) {
                            if let Some((la, lb)) = studio.geom.sketch_picked_line.take() {
                                let same = (la == lc && lb == ld) || (la == ld && lb == lc);
                                if !same {
                                    if let (Some(pa), Some(pb), Some(pc), Some(pd)) = (
                                        sketch_pt_pos(&studio.geom, la),
                                        sketch_pt_pos(&studio.geom, lb),
                                        sketch_pt_pos(&studio.geom, lc),
                                        sketch_pt_pos(&studio.geom, ld),
                                    ) {
                                        if let Some(hit) = preview_line_intersection(pa, pb, pc, pd) {
                                            add_sketch_constructed_pt(&mut studio.geom, hit, None);
                                        }
                                    }
                                }
                            } else {
                                studio.geom.sketch_picked_line = Some((lc, ld));
                            }
                        } else {
                            studio.geom.sketch_picked_line = None;
                        }
                    }
                    SketchTool::Parallel => {
                        if studio.geom.sketch_picked_line.is_none() {
                            if let Some(seg) = find_hovered_sketch_line(&studio.geom, &view, pos) {
                                studio.geom.sketch_picked_line = Some(seg);
                            }
                        } else if studio.geom.sketch_parallel_pt.is_none() {
                            if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                                studio.geom.sketch_parallel_pt = Some(r);
                            } else {
                                studio.geom.sketch_picked_line = None;
                            }
                        } else if let Some((e0, e1)) = find_hovered_sketch_line(&studio.geom, &view, pos) {
                            if let (Some((ra, rb)), Some(through)) = (
                                studio.geom.sketch_picked_line.take(),
                                studio.geom.sketch_parallel_pt.take(),
                            ) {
                                if let (Some(pa), Some(pb), Some(pt), Some(pe0), Some(pe1)) = (
                                    sketch_pt_pos(&studio.geom, ra),
                                    sketch_pt_pos(&studio.geom, rb),
                                    sketch_pt_pos(&studio.geom, through),
                                    sketch_pt_pos(&studio.geom, e0),
                                    sketch_pt_pos(&studio.geom, e1),
                                ) {
                                    if let Some(hit) = preview_parallel_hit(pt, pa, pb, pe0, pe1) {
                                        add_sketch_constructed_pt(&mut studio.geom, hit, Some(through));
                                    }
                                }
                            }
                        } else {
                            studio.geom.clear_sketch_progress();
                        }
                    }
                    SketchTool::Bisector => {
                        if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                            if !studio.geom.sketch_picked_pts.contains(&r) {
                                studio.geom.sketch_picked_pts.push(r);
                            }
                            if studio.geom.sketch_picked_pts.len() == 3 {
                                let a_r = studio.geom.sketch_picked_pts[0];
                                let b_r = studio.geom.sketch_picked_pts[1];
                                let c_r = studio.geom.sketch_picked_pts[2];
                                studio.geom.sketch_picked_pts.clear();
                                if let (Some(pa), Some(pb), Some(pc)) = (
                                    sketch_pt_pos(&studio.geom, a_r),
                                    sketch_pt_pos(&studio.geom, b_r),
                                    sketch_pt_pos(&studio.geom, c_r),
                                ) {
                                    if let Some(hit) = preview_angle_bisector_hit(pa, pb, pc) {
                                        add_sketch_constructed_pt(&mut studio.geom, hit, Some(b_r));
                                    }
                                }
                            }
                        } else {
                            studio.geom.sketch_picked_pts.clear();
                        }
                    }
                    SketchTool::Compass => {
                        match studio.geom.sketch_picked_pts.len() {
                            0 | 1 => {
                                if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                                    if studio.geom.sketch_picked_pts.last() != Some(&r) {
                                        studio.geom.sketch_picked_pts.push(r);
                                    }
                                } else {
                                    studio.geom.sketch_picked_pts.clear();
                                }
                            }
                            2 => {
                                if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                                    studio.geom.sketch_picked_pts.push(r);
                                } else if let Some((la, lb)) = find_hovered_sketch_line(&studio.geom, &view, pos) {
                                    let c1_r = studio.geom.sketch_picked_pts[0];
                                    let r1_r = studio.geom.sketch_picked_pts[1];
                                    if let (Some(c1), Some(r1p), Some(pa), Some(pb)) = (
                                        sketch_pt_pos(&studio.geom, c1_r),
                                        sketch_pt_pos(&studio.geom, r1_r),
                                        sketch_pt_pos(&studio.geom, la),
                                        sketch_pt_pos(&studio.geom, lb),
                                    ) {
                                        if let Some((neg_pt, pos_pt)) =
                                            preview_circle_line_hits(c1, geom::dist(c1, r1p), pa, pb)
                                        {
                                            let chosen = if view.to_screen(pos_pt).distance(pos)
                                                <= view.to_screen(neg_pt).distance(pos)
                                            {
                                                pos_pt
                                            } else {
                                                neg_pt
                                            };
                                            studio.geom.sketch_picked_pts.clear();
                                            add_sketch_constructed_pt(&mut studio.geom, chosen, Some(c1_r));
                                        }
                                    }
                                } else {
                                    studio.geom.sketch_picked_pts.clear();
                                }
                            }
                            3 => {
                                if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                                    if studio.geom.sketch_picked_pts[2] != r {
                                        studio.geom.sketch_picked_pts.push(r);
                                    }
                                } else {
                                    studio.geom.sketch_picked_pts.clear();
                                }
                            }
                            _ => {
                                let c1_r = studio.geom.sketch_picked_pts[0];
                                let r1_r = studio.geom.sketch_picked_pts[1];
                                let c2_r = studio.geom.sketch_picked_pts[2];
                                let r2_r = studio.geom.sketch_picked_pts[3];
                                if let (Some(c1), Some(r1p), Some(c2), Some(r2p)) = (
                                    sketch_pt_pos(&studio.geom, c1_r),
                                    sketch_pt_pos(&studio.geom, r1_r),
                                    sketch_pt_pos(&studio.geom, c2_r),
                                    sketch_pt_pos(&studio.geom, r2_r),
                                ) {
                                    if let Some((neg_pt, pos_pt)) =
                                        preview_circle_circle_hits(c1, geom::dist(c1, r1p), c2, geom::dist(c2, r2p))
                                    {
                                        let chosen = if view.to_screen(pos_pt).distance(pos)
                                            <= view.to_screen(neg_pt).distance(pos)
                                        {
                                            pos_pt
                                        } else {
                                            neg_pt
                                        };
                                        studio.geom.sketch_picked_pts.clear();
                                        let new_ref =
                                            add_sketch_constructed_pt(&mut studio.geom, chosen, Some(c1_r));
                                        if !studio.geom.sketch_emit_as_corner {
                                            add_sketch_guide(&mut studio.geom, c2_r, new_ref);
                                        }
                                    } else {
                                        studio.geom.sketch_picked_pts.clear();
                                    }
                                } else {
                                    studio.geom.sketch_picked_pts.clear();
                                }
                            }
                        }
                    }
                    SketchTool::RotatePt => {
                        if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 14.0) {
                            if let Some(origin_r) = studio.geom.sketch_picked_pts.pop() {
                                if origin_r != r {
                                    if let (Some(po), Some(pt)) =
                                        (sketch_pt_pos(&studio.geom, origin_r), sketch_pt_pos(&studio.geom, r))
                                    {
                                        let rot_pt =
                                            preview_rotated_point(po, pt, studio.geom.rotate_angle_deg);
                                        add_sketch_constructed_pt(&mut studio.geom, rot_pt, Some(origin_r));
                                    }
                                }
                            } else {
                                studio.geom.sketch_picked_pts.push(r);
                            }
                        } else {
                            studio.geom.sketch_picked_pts.clear();
                        }
                    }
                    SketchTool::Erase => {
                        if let Some(r) = find_nearest_sketch_pt(&studio.geom, &view, pos, 13.0) {
                            delete_sketch_pt(&mut studio.geom, r);
                        } else if let Some(gi) = find_nearest_sketch_guide(&studio.geom, &view, pos, 10.0) {
                            studio.geom.draft_guides.remove(gi);
                        }
                    }
                }
            }
        }
    }

    // Right-click menu on blank sketch canvas
    resp.context_menu(|ui| {
        ui.label(egui::RichText::new("Sketch Tile").strong().small());
        ui.separator();
        if ui
            .add_enabled(studio.geom.draft_tile_verts.len() >= 3, egui::Button::new("Finish Tile (Enter)"))
            .clicked()
        {
            outcome = commit_draft(studio);
            ui.close_menu();
        }
        if ui
            .add_enabled(!studio.geom.draft_tile_verts.is_empty(), egui::Button::new("Undo Last Corner (Bksp)"))
            .clicked()
        {
            let last_idx = studio.geom.draft_tile_verts.len() - 1;
            delete_sketch_pt(&mut studio.geom, SketchPtRef::Corner(last_idx));
            studio.geom.draft_tile_error = None;
            ui.close_menu();
        }
        if ui
            .add_enabled(
                !studio.geom.draft_aux_pts.is_empty() || !studio.geom.draft_guides.is_empty(),
                egui::Button::new("Clear Aux Points & Guides"),
            )
            .clicked()
        {
            studio.geom.draft_aux_pts.clear();
            studio.geom.draft_guides.clear();
            studio.geom.clear_sketch_progress();
            ui.close_menu();
        }
        if ui
            .add_enabled(
                !studio.geom.draft_tile_verts.is_empty() || !studio.geom.draft_aux_pts.is_empty(),
                egui::Button::new("Clear All (Esc)"),
            )
            .clicked()
        {
            studio.geom.clear_sketch_draft();
            ui.close_menu();
        }
        ui.separator();
        if ui.button("Reset View (F)").clicked() {
            studio.geom.camera.initialized = false;
            ui.close_menu();
        }
    });

    // Bottom-left status HUD / error banner
    let (hud_text, hud_col) = if let Some(ref err) = studio.geom.draft_tile_error {
        (format!("Error: {err}"), Color32::from_rgb(255, 130, 120))
    } else {
        let n = studio.geom.draft_tile_verts.len();
        let emit_tag = if studio.geom.sketch_emit_as_corner { "-> Corner" } else { "-> Aux" };
        let tool_tag = match studio.geom.sketch_tool {
            SketchTool::PlaceVertex => "+ CORNER",
            SketchTool::AddAux => "+ AUX PT",
            SketchTool::DrawGuide => "GUIDE LINE",
            SketchTool::RegularNgon => "N-GON (click 2 edge pts · M: flip)",
            SketchTool::Midpoint => "MIDPOINT",
            SketchTool::Foot => "PERP",
            SketchTool::Intersect => "INTERSECT",
            SketchTool::Parallel => "PARALLEL",
            SketchTool::Bisector => "BISECTOR",
            SketchTool::Compass => "COMPASS",
            SketchTool::RotatePt => "ROTATE",
            SketchTool::Erase => "ERASE",
        };
        (
            format!(
                "SKETCH TILE [{tool_tag} {emit_tag}] ({n} corners)  ·  Click v0 / Enter to close · A: Corner/Aux · Backspace: Undo"
            ),
            Color32::from_gray(205),
        )
    };
    let hud_pos = Pos2::new(rect.min.x + 10.0, rect.max.y - 10.0);
    let galley = painter.layout_no_wrap(hud_text, egui::FontId::monospace(10.5), hud_col);
    let bg = Rect::from_min_size(
        Pos2::new(hud_pos.x - 6.0, hud_pos.y - galley.size().y - 4.0),
        galley.size() + Vec2::new(12.0, 8.0),
    );
    painter.rect_filled(bg, CornerRadius::same(4), Color32::from_rgba_unmultiplied(18, 21, 28, 210));
    painter.galley(Pos2::new(hud_pos.x, hud_pos.y - galley.size().y), galley, Color32::WHITE);

    outcome
}

fn sketch_pt_pos(geom: &super::geom_editor::GeomEditorState, r: SketchPtRef) -> Option<[f64; 2]> {
    match r {
        SketchPtRef::Corner(i) => geom.draft_tile_verts.get(i).copied(),
        SketchPtRef::Aux(i) => geom.draft_aux_pts.get(i).copied(),
    }
}

fn find_nearest_sketch_pt(
    geom: &super::geom_editor::GeomEditorState,
    view: &CanvasView,
    screen_pos: Pos2,
    max_dist: f32,
) -> Option<SketchPtRef> {
    let mut best: Option<(SketchPtRef, f32)> = None;
    for (i, &p) in geom.draft_tile_verts.iter().enumerate() {
        let d = view.to_screen(p).distance(screen_pos);
        if d <= max_dist && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((SketchPtRef::Corner(i), d));
        }
    }
    for (i, &p) in geom.draft_aux_pts.iter().enumerate() {
        let d = view.to_screen(p).distance(screen_pos);
        if d <= max_dist && best.map_or(true, |(_, bd)| d < bd) {
            best = Some((SketchPtRef::Aux(i), d));
        }
    }
    best.map(|(r, _)| r)
}

fn seg_dist_screen(screen_pos: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let lsq = ab.length_sq();
    if lsq < 1e-6 {
        return screen_pos.distance(a);
    }
    let t = ((screen_pos - a).dot(ab) / lsq).clamp(0.0, 1.0);
    screen_pos.distance(a + ab * t)
}

fn find_nearest_sketch_guide(
    geom: &super::geom_editor::GeomEditorState,
    view: &CanvasView,
    screen_pos: Pos2,
    max_dist: f32,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (gi, &(ra, rb)) in geom.draft_guides.iter().enumerate() {
        if let (Some(pa), Some(pb)) = (sketch_pt_pos(geom, ra), sketch_pt_pos(geom, rb)) {
            let d = seg_dist_screen(screen_pos, view.to_screen(pa), view.to_screen(pb));
            if d <= max_dist && best.map_or(true, |(_, bd)| d < bd) {
                best = Some((gi, d));
            }
        }
    }
    best.map(|(i, _)| i)
}

fn find_hovered_sketch_line(
    geom: &super::geom_editor::GeomEditorState,
    view: &CanvasView,
    screen_pos: Pos2,
) -> Option<(SketchPtRef, SketchPtRef)> {
    let mut best: Option<((SketchPtRef, SketchPtRef), f32)> = None;
    // 1. Draft polygon edges
    let n = geom.draft_tile_verts.len();
    for i in 0..n.saturating_sub(1) {
        let d = seg_dist_screen(
            screen_pos,
            view.to_screen(geom.draft_tile_verts[i]),
            view.to_screen(geom.draft_tile_verts[i + 1]),
        );
        if d <= 12.0 && best.map_or(true, |(_, bd)| d < bd) {
            best = Some(((SketchPtRef::Corner(i), SketchPtRef::Corner(i + 1)), d));
        }
    }
    if n >= 3 {
        let d = seg_dist_screen(
            screen_pos,
            view.to_screen(geom.draft_tile_verts[n - 1]),
            view.to_screen(geom.draft_tile_verts[0]),
        );
        if d <= 12.0 && best.map_or(true, |(_, bd)| d < bd) {
            best = Some(((SketchPtRef::Corner(n - 1), SketchPtRef::Corner(0)), d));
        }
    }
    // 2. Draft guide lines
    for &(ra, rb) in &geom.draft_guides {
        if let (Some(pa), Some(pb)) = (sketch_pt_pos(geom, ra), sketch_pt_pos(geom, rb)) {
            let d = seg_dist_screen(screen_pos, view.to_screen(pa), view.to_screen(pb));
            if d <= 12.0 && best.map_or(true, |(_, bd)| d < bd) {
                best = Some(((ra, rb), d));
            }
        }
    }
    best.map(|(seg, _)| seg)
}

fn add_sketch_guide(geom: &mut super::geom_editor::GeomEditorState, a: SketchPtRef, b: SketchPtRef) {
    if a == b {
        return;
    }
    let dup = geom.draft_guides.iter().any(|&(x, y)| (x == a && y == b) || (x == b && y == a));
    if !dup {
        geom.draft_guides.push((a, b));
    }
}

fn add_sketch_constructed_pt(
    geom: &mut super::geom_editor::GeomEditorState,
    pt: [f64; 2],
    connect_from: Option<SketchPtRef>,
) -> SketchPtRef {
    geom.draft_tile_error = None;
    if geom.sketch_emit_as_corner {
        let idx = geom.draft_tile_verts.len();
        geom.draft_tile_verts.push(pt);
        SketchPtRef::Corner(idx)
    } else {
        let idx = geom.draft_aux_pts.len();
        geom.draft_aux_pts.push(pt);
        let new_ref = SketchPtRef::Aux(idx);
        if let Some(src) = connect_from {
            add_sketch_guide(geom, src, new_ref);
        }
        new_ref
    }
}

fn delete_sketch_pt(geom: &mut super::geom_editor::GeomEditorState, target: SketchPtRef) {
    let remap = |r: SketchPtRef| -> Option<SketchPtRef> {
        if r == target {
            return None;
        }
        match (target, r) {
            (SketchPtRef::Corner(del), SketchPtRef::Corner(i)) if i > del => {
                Some(SketchPtRef::Corner(i - 1))
            }
            (SketchPtRef::Aux(del), SketchPtRef::Aux(i)) if i > del => {
                Some(SketchPtRef::Aux(i - 1))
            }
            _ => Some(r),
        }
    };
    match target {
        SketchPtRef::Corner(i) if i < geom.draft_tile_verts.len() => {
            geom.draft_tile_verts.remove(i);
        }
        SketchPtRef::Aux(i) if i < geom.draft_aux_pts.len() => {
            geom.draft_aux_pts.remove(i);
        }
        _ => return,
    }
    geom.draft_guides = geom
        .draft_guides
        .iter()
        .filter_map(|&(a, b)| Some((remap(a)?, remap(b)?)))
        .collect();
    geom.clear_sketch_progress();
    geom.draft_tile_dragging = None;
}

fn active_sketch_step_hint(geom: &super::geom_editor::GeomEditorState) -> Option<String> {
    match geom.sketch_tool {
        SketchTool::DrawGuide => Some(if geom.sketch_picked_pts.is_empty() {
            "Guide: click 1st point or empty grid".into()
        } else {
            "Guide: click 2nd point or empty grid".into()
        }),
        SketchTool::Midpoint => Some(if geom.sketch_picked_pts.is_empty() {
            "Midpoint: click any edge/guide, or 2 points".into()
        } else {
            "Midpoint: click 2nd point".into()
        }),
        SketchTool::Foot => Some(if geom.sketch_picked_pts.is_empty() {
            "Perp: click source point (1/2)".into()
        } else {
            "Perp: click target edge or guide (2/2)".into()
        }),
        SketchTool::Intersect => Some(if geom.sketch_picked_line.is_none() {
            "Intersect: click 1st edge or guide (1/2)".into()
        } else {
            "Intersect: click 2nd edge or guide (2/2)".into()
        }),
        SketchTool::Parallel => {
            if geom.sketch_picked_line.is_none() {
                Some("Parallel: click reference line (1/3)".into())
            } else if geom.sketch_parallel_pt.is_none() {
                Some("Parallel: click through-point (2/3)".into())
            } else {
                Some("Parallel: click target line (3/3)".into())
            }
        }
        SketchTool::Bisector => match geom.sketch_picked_pts.len() {
            0 => Some("Bisector: click 1st ray point A (1/3)".into()),
            1 => Some("Bisector: click apex point B (2/3)".into()),
            _ => Some("Bisector: click 2nd ray point C (3/3)".into()),
        },
        SketchTool::Compass => match geom.sketch_picked_pts.len() {
            0 => Some("Compass: click Circle 1 center C1".into()),
            1 => Some("Compass: click Circle 1 radius point R1".into()),
            2 => Some("Click a line (Circle×Line) OR 2nd center C2 (Circle×Circle)".into()),
            3 => Some("Compass: click Circle 2 radius point R2".into()),
            _ => Some("Click near the + or - intersection dot".into()),
        },
        _ => None,
    }
}

pub(crate) fn step_down_into_face(
    studio: &mut StudioState,
    file: &File,
    tile_map: &HashMap<&str, &[[f64; 2]]>,
    sel_key: &(String, String),
    face: &frac_lang::api::PreviewFace,
    now_time: f64,
) {
    let Some(child_tile) = face.matched_tile.as_deref() else { return };
    let Some(child_part) = default_partition_for_tile(file, child_tile) else { return };
    let base_xf = face.similarity_transform.unwrap_or(geom::IDENTITY_TRANSFORM);
    let eff_xf = effective_child_transform(
        file,
        studio.normalized.as_ref(),
        &sel_key.0,
        &sel_key.1,
        face.index,
        face.name.as_deref(),
        child_tile,
        base_xf,
        tile_map,
    );

    // Compute smooth camera start state for the zoom-in glide:
    // - In In-Place Frame (default), world coordinates do NOT jump or warp at all, so glide straight from old_center/old_scale!
    // - In Canonical Frame, map old camera into the child's canonical frame so the glide stays visually continuous.
    let old_center = studio.geom.camera.center;
    let old_scale = studio.geom.camera.scale;
    let (from_center, from_scale) = if studio.geom.canonical_frame {
        let det_scale = (eff_xf[0] * eff_xf[4] - eff_xf[1] * eff_xf[3]).abs().sqrt().max(0.05);
        let fc = invert_affine(&eff_xf)
            .map(|inv| geom::apply_transform(&inv, old_center))
            .unwrap_or(old_center);
        (fc, (old_scale * det_scale).clamp(15.0, 2e7))
    } else {
        (old_center, old_scale)
    };

    studio.geom.focus_stack.push(FocusFrame {
        parent_tile: sel_key.0.clone(),
        parent_part: sel_key.1.clone(),
        child_idx: face.index,
        child_name: face.name.clone(),
        child_to_parent: eff_xf,
    });
    let new_depth = studio.geom.focus_stack.len();
    let child_desc = match &face.name {
        Some(nm) => format!("#{}: {nm}", face.index),
        None => format!("#{}", face.index),
    };
    let same_tag = if child_tile == sel_key.0 && child_part == sel_key.1 {
        " (recursive)"
    } else {
        ""
    };
    studio.geom.focus_partition(child_tile.to_string(), child_part.clone(), false);
    studio.geom.nav_transition = Some(NavTransition {
        label: format!("Entered {child_desc} -> {child_tile}.{child_part}{same_tag}  [Depth {new_depth}]"),
        stepped_down: true,
        start_time: now_time,
        from_center,
        from_scale,
        to_center: None,
        to_scale: None,
    });
}

fn step_up_to_parent(
    studio: &mut StudioState,
    local_ctx: &super::context_tree::LocalContext,
    now_time: f64,
) {
    let old_center = studio.geom.camera.center;
    let old_scale = studio.geom.camera.scale;
    if let Some(frame) = studio.geom.focus_stack.pop() {
        let (from_center, from_scale) = if studio.geom.canonical_frame {
            let det_scale = (frame.child_to_parent[0] * frame.child_to_parent[4]
                - frame.child_to_parent[1] * frame.child_to_parent[3])
                .abs()
                .sqrt()
                .max(0.05);
            let fc = geom::apply_transform(&frame.child_to_parent, old_center);
            (fc, (old_scale / det_scale).clamp(15.0, 2e7))
        } else {
            // In-Place Frame: parent stays in the exact same world coordinates — glide straight back out!
            (old_center, old_scale)
        };
        let new_depth = studio.geom.focus_stack.len();
        let pt = frame.parent_tile.clone();
        let pp = frame.parent_part.clone();
        studio.geom.focus_partition(frame.parent_tile, frame.parent_part, false);
        studio.geom.set_selection(BlueprintSelection::Face(frame.child_idx));
        studio.geom.nav_transition = Some(NavTransition {
            label: format!("Returned to {pt}.{pp}  [Depth {new_depth}]"),
            stepped_down: false,
            start_time: now_time,
            from_center,
            from_scale,
            to_center: None,
            to_scale: None,
        });
    } else if !local_ctx.parent_occurrences.is_empty() {
        let occ = &local_ctx.parent_occurrences[local_ctx.active_parent_idx];
        let det_scale = (occ.child_to_parent[0] * occ.child_to_parent[4]
            - occ.child_to_parent[1] * occ.child_to_parent[3])
            .abs()
            .sqrt()
            .max(0.05);
        let from_center = geom::apply_transform(&occ.child_to_parent, old_center);
        let from_scale = (old_scale / det_scale).clamp(15.0, 2e7);
        let pt = occ.parent_tile.clone();
        let pp = occ.parent_part.clone();
        let ci = occ.child_idx;
        studio.geom.focus_partition(pt.clone(), pp.clone(), true);
        studio.geom.set_selection(BlueprintSelection::Face(ci));
        studio.geom.nav_transition = Some(NavTransition {
            label: format!("Ascended to {pt}.{pp}  [Depth 0]"),
            stepped_down: false,
            start_time: now_time,
            from_center,
            from_scale,
            to_center: None,
            to_scale: None,
        });
    }
}

fn draw_context_node(
    painter: &egui::Painter,
    view: &CanvasView,
    node: &ContextNode,
    high_contrast: bool,
) {
    let pts: Vec<Pos2> = node.world_poly.iter().map(|&p| view.to_screen(p)).collect();
    if pts.len() < 3 {
        return;
    }
    let depth_abs = node.rel_depth.unsigned_abs().min(3) as f32;
    let alpha_scale = 1.0 / (1.0 + depth_abs * 0.55);

    if node.is_ancestor {
        let outline = Color32::from_rgba_unmultiplied(125, 155, 205, (110.0 * alpha_scale) as u8);
        for i in 0..pts.len() {
            draw_contrasting_segment(
                painter,
                pts[i],
                pts[(i + 1) % pts.len()],
                1.5,
                outline,
                false,
                high_contrast,
            );
        }
        let cut_col = Color32::from_rgba_unmultiplied(185, 165, 110, (75.0 * alpha_scale) as u8);
        for &(a, b) in &node.world_cuts {
            draw_contrasting_segment(
                painter,
                view.to_screen(a),
                view.to_screen(b),
                1.1,
                cut_col,
                false,
                high_contrast,
            );
        }
        let guide_col = Color32::from_rgba_unmultiplied(135, 185, 240, (55.0 * alpha_scale) as u8);
        for &(a, b) in &node.world_guides {
            draw_dashed_segment(painter, view.to_screen(a), view.to_screen(b), 5.0, 5.0, Stroke::new(0.9, guide_col));
        }
    } else {
        // Sibling tile surrounding the focus
        if !high_contrast {
            let fill = Color32::from_rgba_unmultiplied(70, 95, 135, (32.0 * alpha_scale) as u8);
            let stroke = Stroke::new(1.2, Color32::from_rgba_unmultiplied(130, 160, 205, (115.0 * alpha_scale) as u8));
            draw_filled_poly(painter, &pts, &node.world_poly, fill, stroke);
        } else {
            let outline = Color32::from_rgba_unmultiplied(165, 195, 235, (130.0 * alpha_scale) as u8);
            for i in 0..pts.len() {
                draw_contrasting_segment(
                    painter,
                    pts[i],
                    pts[(i + 1) % pts.len()],
                    1.2,
                    outline,
                    false,
                    true,
                );
            }
        }
        let cut_col = Color32::from_rgba_unmultiplied(210, 185, 115, (85.0 * alpha_scale) as u8);
        for &(a, b) in &node.world_cuts {
            draw_contrasting_segment(
                painter,
                view.to_screen(a),
                view.to_screen(b),
                1.1,
                cut_col,
                false,
                high_contrast,
            );
        }
        let guide_col = Color32::from_rgba_unmultiplied(135, 185, 240, (55.0 * alpha_scale) as u8);
        for &(a, b) in &node.world_guides {
            draw_dashed_segment(painter, view.to_screen(a), view.to_screen(b), 5.0, 5.0, Stroke::new(0.9, guide_col));
        }
        let center = view.to_screen(geom::interior_point(&node.world_poly));
        draw_contrasting_label(
            painter,
            center,
            egui::Align2::CENTER_CENTER,
            &node.label,
            egui::FontId::monospace(9.5),
            Color32::from_rgba_unmultiplied(190, 208, 235, (185.0 * alpha_scale) as u8),
            high_contrast,
        );
    }

    // Subtle snap dots for context vertices
    let vcol = Color32::from_rgba_unmultiplied(160, 180, 215, (90.0 * alpha_scale) as u8);
    for (_, wp) in &node.world_verts {
        painter.circle_filled(view.to_screen(*wp), 2.3, vcol);
    }
}

fn draw_descendant_node(
    painter: &egui::Painter,
    view: &CanvasView,
    node: &ContextNode,
    has_rule: bool,
    high_contrast: bool,
) {
    let d = node.rel_depth.max(1) as f32;
    let alpha = (135.0 / (d * 0.9 + 0.1)).clamp(30.0, 135.0) as u8;
    let width = (1.3 / d.sqrt()).max(0.75);
    if !has_rule {
        // Preview-only cuts for a tile without a `rule` in `pattern`: dashed faint amber
        let cut_col = Color32::from_rgba_unmultiplied(245, 190, 95, (alpha as f32 * 0.6) as u8);
        for &(a, b) in &node.world_cuts {
            draw_contrasting_segment(
                painter,
                view.to_screen(a),
                view.to_screen(b),
                width,
                cut_col,
                true,
                high_contrast,
            );
        }
        return;
    }
    let cut_col = if high_contrast {
        Color32::from_rgba_unmultiplied(230, 244, 255, (alpha.saturating_add(45)).min(210))
    } else {
        Color32::from_rgba_unmultiplied(190, 225, 255, alpha)
    };
    for &(a, b) in &node.world_cuts {
        draw_contrasting_segment(
            painter,
            view.to_screen(a),
            view.to_screen(b),
            width,
            cut_col,
            false,
            high_contrast && node.rel_depth <= 2,
        );
    }
    if node.rel_depth == 1 {
        let dot_col = Color32::from_rgba_unmultiplied(190, 225, 255, (alpha as f32 * 0.75) as u8);
        for (_, wp) in &node.world_verts {
            let sp = view.to_screen(*wp);
            if high_contrast {
                painter.circle_filled(sp, 3.2, Color32::from_rgba_unmultiplied(8, 10, 14, 180));
            }
            painter.circle_filled(sp, 2.0, dot_col);
        }
    }
}

fn rgba_f32_to_color32(rgba: [f32; 4]) -> Color32 {
    let to_u8 = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Color32::from_rgba_unmultiplied(to_u8(rgba[0]), to_u8(rgba[1]), to_u8(rgba[2]), to_u8(rgba[3]))
}

fn dim_rgba_for_context(rgba: [f32; 4], strength: f32) -> Color32 {
    let bg = [18.0_f32 / 255.0, 20.0 / 255.0, 27.0 / 255.0];
    let r = bg[0] + (rgba[0].clamp(0.0, 1.0) - bg[0]) * strength;
    let g = bg[1] + (rgba[1].clamp(0.0, 1.0) - bg[1]) * strength;
    let b = bg[2] + (rgba[2].clamp(0.0, 1.0) - bg[2]) * strength;
    rgba_f32_to_color32([r, g, b, 1.0])
}

fn find_nearest_cut_warped(
    part: &frac_lang::ast::PartitionDecl,
    canon_verts: &[(String, [f64; 2], Option<VertexKind>)],
    warp: &WarpChain,
    view: &CanvasView,
    screen_pos: Pos2,
    max_dist: f32,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (ci, cut) in part.cuts.iter().enumerate() {
        let a = canon_verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node).map(|(_, p, _)| *p);
        let b = canon_verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node).map(|(_, p, _)| *p);
        let (Some(pa), Some(pb)) = (a, b) else { continue };
        let ce = ast_curve_to_warp(pa, pb, &cut.node.curve);
        let segs = if ce.is_straight() && warp.is_pure_affine() { 1 } else { 16 };
        let pts = ce.sample_points(segs);
        let mut prev = view.to_screen(warp.eval(pts[0]));
        let mut d_min = f32::INFINITY;
        for &pt in pts.iter().skip(1) {
            let cur = view.to_screen(warp.eval(pt));
            d_min = d_min.min(seg_dist_screen(screen_pos, prev, cur));
            prev = cur;
        }
        if d_min <= max_dist && best.map_or(true, |(_, bd)| d_min < bd) {
            best = Some((ci, d_min));
        }
    }
    best.map(|(i, _)| i)
}

fn ast_curve_to_warp(
    canon_a: [f64; 2],
    canon_b: [f64; 2],
    curve: &frac_lang::ast::EdgeCurve,
) -> CurveEdge {
    match *curve {
        frac_lang::ast::EdgeCurve::Line => CurveEdge::Line { a: canon_a, b: canon_b },
        frac_lang::ast::EdgeCurve::Arc { bulge, .. } => {
            CurveEdge::Arc { a: canon_a, b: canon_b, bulge }
        }
        frac_lang::ast::EdgeCurve::Bezier { c1, c2, .. } => CurveEdge::Bezier {
            a: canon_a,
            c1: [c1.x, c1.y],
            c2: [c2.x, c2.y],
            b: canon_b,
        },
    }
}

/// Sample a preview face's boundary (honoring curved cut edges if present) through `warp`.
fn sample_face_boundary_warped(
    face: &frac_lang::api::PreviewFace,
    warp: &WarpChain,
    segs_per_edge: usize,
) -> Vec<[f64; 2]> {
    let segs = segs_per_edge.max(1);
    let mut out = Vec::new();
    if face.edge_curves.len() == face.polygon.len() && !face.edge_curves.is_empty() {
        for ce in &face.edge_curves {
            let n = if ce.is_straight() && warp.is_pure_affine() { 1 } else { segs };
            for k in 0..n {
                out.push(warp.eval(ce.eval(k as f64 / n as f64)));
            }
        }
    } else {
        let m = face.polygon.len();
        let n = if warp.is_pure_affine() { 1 } else { segs };
        for i in 0..m {
            let a = face.polygon[i];
            let b = face.polygon[(i + 1) % m];
            for k in 0..n {
                out.push(warp.eval(geom::lerp(a, b, k as f64 / n as f64)));
            }
        }
    }
    out
}

/// Draw the implicit `(u, v)` coordinate grid created by `warp` across `canon_poly`:
/// `u = const` lines in soft cyan, `v = const` lines in soft violet.
fn draw_warped_coordinate_grid(
    painter: &egui::Painter,
    view: &CanvasView,
    canon_poly: &[[f64; 2]],
    warp: &WarpChain,
    divisions: usize,
    high_contrast: bool,
) {
    let n = canon_poly.len();
    if n < 3 || divisions < 2 {
        return;
    }
    let alpha = if high_contrast { 105 } else { 78 };
    let u_col = Color32::from_rgba_unmultiplied(85, 220, 255, alpha);
    let v_col = Color32::from_rgba_unmultiplied(195, 135, 255, alpha);
    let samples = 36usize;

    if n == 4 {
        let p00 = canon_poly[0];
        let p10 = canon_poly[1];
        let p11 = canon_poly[2];
        let p01 = canon_poly[3];
        let eval_uv = |u: f64, v: f64| -> Pos2 {
            let u1 = 1.0 - u;
            let v1 = 1.0 - v;
            let local = [
                u1 * v1 * p00[0] + u * v1 * p10[0] + u * v * p11[0] + u1 * v * p01[0],
                u1 * v1 * p00[1] + u * v1 * p10[1] + u * v * p11[1] + u1 * v * p01[1],
            ];
            view.to_screen(warp.eval(local))
        };
        for k in 1..divisions {
            let t = k as f64 / divisions as f64;
            // Constant u = t (varying v: 0..1)
            let mut prev_u = eval_uv(t, 0.0);
            let mut prev_v = eval_uv(0.0, t);
            for s in 1..=samples {
                let q = s as f64 / samples as f64;
                let cur_u = eval_uv(t, q);
                let cur_v = eval_uv(q, t);
                painter.line_segment([prev_u, cur_u], Stroke::new(1.0, u_col));
                painter.line_segment([prev_v, cur_v], Stroke::new(1.0, v_col));
                prev_u = cur_u;
                prev_v = cur_v;
            }
        }
    } else if n == 3 {
        let (a, b, c) = (canon_poly[0], canon_poly[1], canon_poly[2]);
        for k in 1..divisions {
            let t = k as f64 / divisions as f64;
            let lines = [
                (geom::lerp(a, b, t), geom::lerp(a, c, t), u_col),
                (geom::lerp(b, a, t), geom::lerp(b, c, t), v_col),
                (geom::lerp(c, a, t), geom::lerp(c, b, t), u_col),
            ];
            for (p0, p1, col) in lines {
                let mut prev = view.to_screen(warp.eval(p0));
                for s in 1..=samples {
                    let cur = view.to_screen(warp.eval(geom::lerp(p0, p1, s as f64 / samples as f64)));
                    painter.line_segment([prev, cur], Stroke::new(1.0, col));
                    prev = cur;
                }
            }
        }
    } else {
        // Concentric rings + spokes from centroid for arbitrary N-gons
        let center = geom::interior_point(canon_poly);
        for k in 1..divisions {
            let frac = k as f64 / divisions as f64;
            for i in 0..n {
                let a = geom::lerp(center, canon_poly[i], frac);
                let b = geom::lerp(center, canon_poly[(i + 1) % n], frac);
                let mut prev = view.to_screen(warp.eval(a));
                for s in 1..=12 {
                    let cur = view.to_screen(warp.eval(geom::lerp(a, b, s as f64 / 12.0)));
                    painter.line_segment([prev, cur], Stroke::new(1.0, u_col));
                    prev = cur;
                }
            }
        }
        for i in 0..n {
            let p1 = canon_poly[i];
            let mut prev = view.to_screen(warp.eval(center));
            for s in 1..=16 {
                let cur = view.to_screen(warp.eval(geom::lerp(center, p1, s as f64 / 16.0)));
                painter.line_segment([prev, cur], Stroke::new(1.0, v_col));
                prev = cur;
            }
        }
    }
}

/// Draw a child face's own interior warp grid (e.g. `swirl`, `pinch`, `wave`) so the user sees
/// how the interior warp bends space while keeping the child boundary completely flush!
fn draw_child_warp_subgrid(
    painter: &egui::Painter,
    view: &CanvasView,
    child_canon: &[[f64; 2]],
    child_warp: &WarpChain,
    divisions: usize,
    selected: bool,
    high_contrast: bool,
) {
    let n = child_canon.len();
    if n < 3 || divisions < 2 {
        return;
    }
    let alpha = if selected { 175 } else if high_contrast { 130 } else { 105 };
    let stroke = Stroke::new(
        if selected { 1.3 } else { 1.0 },
        Color32::from_rgba_unmultiplied(255, 165, 90, alpha),
    );
    let samples = 24usize;
    if n == 4 {
        let (p00, p10, p11, p01) = (child_canon[0], child_canon[1], child_canon[2], child_canon[3]);
        let eval_uv = |u: f64, v: f64| -> Pos2 {
            let u1 = 1.0 - u;
            let v1 = 1.0 - v;
            let local = [
                u1 * v1 * p00[0] + u * v1 * p10[0] + u * v * p11[0] + u1 * v * p01[0],
                u1 * v1 * p00[1] + u * v1 * p10[1] + u * v * p11[1] + u1 * v * p01[1],
            ];
            view.to_screen(child_warp.eval(local))
        };
        for k in 1..divisions {
            let t = k as f64 / divisions as f64;
            let mut prev_u = eval_uv(t, 0.0);
            let mut prev_v = eval_uv(0.0, t);
            for s in 1..=samples {
                let q = s as f64 / samples as f64;
                let cur_u = eval_uv(t, q);
                let cur_v = eval_uv(q, t);
                painter.line_segment([prev_u, cur_u], stroke);
                painter.line_segment([prev_v, cur_v], stroke);
                prev_u = cur_u;
                prev_v = cur_v;
            }
        }
    } else {
        let center = geom::interior_point(child_canon);
        for k in 1..divisions {
            let frac = k as f64 / divisions as f64;
            for i in 0..n {
                let a = geom::lerp(center, child_canon[i], frac);
                let b = geom::lerp(center, child_canon[(i + 1) % n], frac);
                let mut prev = view.to_screen(child_warp.eval(a));
                for s in 1..=10 {
                    let cur = view.to_screen(child_warp.eval(geom::lerp(a, b, s as f64 / 10.0)));
                    painter.line_segment([prev, cur], stroke);
                    prev = cur;
                }
            }
        }
    }
    // Draw a subtle vortex center marker inside the warped child
    let c_screen = view.to_screen(child_warp.eval(geom::interior_point(child_canon)));
    painter.circle_stroke(
        c_screen,
        4.5,
        Stroke::new(1.3, Color32::from_rgba_unmultiplied(255, 185, 105, alpha)),
    );
}

/// Draw a canonical edge (`Line`, `Arc`, or `Bezier`) mapped through `warp`.
#[allow(clippy::too_many_arguments)]
fn draw_curved_edge_world(
    painter: &egui::Painter,
    view: &CanvasView,
    warp: &WarpChain,
    canon_a: [f64; 2],
    canon_b: [f64; 2],
    curve: &frac_lang::ast::EdgeCurve,
    width: f32,
    col: Color32,
    dashed: bool,
    high_contrast: bool,
) {
    let ce = ast_curve_to_warp(canon_a, canon_b, curve);
    let pts = ce.sample_points(28);
    for w in pts.windows(2) {
        let sa = view.to_screen(warp.eval(w[0]));
        let sb = view.to_screen(warp.eval(w[1]));
        draw_contrasting_segment(painter, sa, sb, width, col, dashed, high_contrast);
    }
}

fn draw_perimeter_gradient_highlight(
    painter: &egui::Painter,
    screen_pts: &[Pos2],
    glow_width_px: f32,
    accent: Color32,
) {
    let n = screen_pts.len();
    if n < 3 {
        return;
    }

    let mut area2 = 0.0_f32;
    for i in 0..n {
        let a = screen_pts[i];
        let b = screen_pts[(i + 1) % n];
        area2 += a.x * b.y - b.x * a.y;
    }
    if area2.abs() < 1e-3 {
        return;
    }
    let sign = if area2 > 0.0 { 1.0_f32 } else { -1.0_f32 };

    // Unit outward normal for each edge
    let mut normals = Vec::with_capacity(n);
    for i in 0..n {
        let e = screen_pts[(i + 1) % n] - screen_pts[i];
        let len = e.length();
        if len > 1e-4 {
            normals.push(Vec2::new(e.y * sign / len, -e.x * sign / len));
        } else {
            normals.push(Vec2::ZERO);
        }
    }

    // Compute mitered outward offsets for each vertex (miter-limited for sharp acute corners)
    let mut offsets = Vec::with_capacity(n);
    for i in 0..n {
        let prev = (i + n - 1) % n;
        let n_prev = normals[prev];
        let n_next = normals[i];
        let bis = n_prev + n_next;
        let bis_len = bis.length();
        let (dir, scale) = if bis_len > 1e-4 {
            let d = bis / bis_len;
            let cos_half = d.dot(n_next).max(0.38);
            (d, 1.0 / cos_half)
        } else {
            (n_next, 1.0)
        };
        offsets.push(dir * (glow_width_px * scale));
    }

    // 2-stop ease-out gradient: perimeter (0%) -> mid (35%) -> outer (100% transparent)
    let c_edge = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 175);
    let c_mid = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 56);
    let c_outer = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 0);

    let mut mesh = egui::Mesh::default();
    let base_mid = n as u32;
    let base_out = (2 * n) as u32;
    for i in 0..n {
        mesh.colored_vertex(screen_pts[i], c_edge);
    }
    for i in 0..n {
        mesh.colored_vertex(screen_pts[i] + offsets[i] * 0.35, c_mid);
    }
    for i in 0..n {
        mesh.colored_vertex(screen_pts[i] + offsets[i], c_outer);
    }

    for i in 0..n {
        let j = (i + 1) % n;
        let e0 = i as u32;
        let e1 = j as u32;
        let m0 = base_mid + e0;
        let m1 = base_mid + e1;
        let out0 = base_out + e0;
        let out1 = base_out + e1;
        // Edge -> Mid band
        mesh.add_triangle(e0, e1, m1);
        mesh.add_triangle(e0, m1, m0);
        // Mid -> Outer band
        mesh.add_triangle(m0, m1, out1);
        mesh.add_triangle(m0, out1, out0);
    }

    painter.add(egui::Shape::mesh(mesh));
}

/// Fill any convex or concave polygon accurately using a SINGLE `egui::Mesh`
/// (eliminates per-triangle AA feathering seams / spiderweb lines inside concave/curved fills!).
fn draw_filled_poly(
    painter: &egui::Painter,
    screen_pts: &[Pos2],
    world_poly: &[[f64; 2]],
    fill: Color32,
    stroke: Stroke,
) {
    if screen_pts.len() < 3 {
        return;
    }
    if fill.a() > 0 {
        if geom::is_convex(world_poly) {
            painter.add(egui::Shape::convex_polygon(screen_pts.to_vec(), fill, Stroke::NONE));
        } else {
            let (_, indices) = triangulate_polygon(world_poly);
            let mut mesh = egui::Mesh::default();
            mesh.vertices.reserve(screen_pts.len());
            for &p in screen_pts {
                mesh.colored_vertex(p, fill);
            }
            mesh.indices.reserve(indices.len());
            for tri in indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
                if (i0 as usize) < screen_pts.len()
                    && (i1 as usize) < screen_pts.len()
                    && (i2 as usize) < screen_pts.len()
                {
                    mesh.add_triangle(i0, i1, i2);
                }
            }
            if !mesh.indices.is_empty() {
                painter.add(egui::Shape::mesh(mesh));
            }
        }
    }
    if stroke.width > 0.0 && stroke.color.a() > 0 {
        painter.add(egui::Shape::closed_line(screen_pts.to_vec(), stroke));
    }
}

/// Draw a `ShadedPreviewPoly` cleanly using its 2D parametric triangulation mesh when warped
/// (avoiding any 1D annulus ear-clipping artifacts in Colors mode!).
fn draw_shaded_preview_poly(
    painter: &egui::Painter,
    view: &CanvasView,
    sp: &frac_lang::api::ShadedPreviewPoly,
    fill: Color32,
) {
    if let Some((ref verts, ref indices)) = sp.mesh_tris {
        if verts.len() >= 3 && indices.len() >= 3 {
            let mut mesh = egui::Mesh::default();
            mesh.vertices.reserve(verts.len());
            for &v in verts {
                mesh.colored_vertex(view.to_screen(v), fill);
            }
            mesh.indices.extend_from_slice(indices);
            painter.add(egui::Shape::mesh(mesh));
            return;
        }
    }
    let pts: Vec<Pos2> = sp.polygon.iter().map(|&p| view.to_screen(p)).collect();
    draw_filled_poly(painter, &pts, &sp.polygon, fill, Stroke::NONE);
}

/// Fill any warped tile using a 2D parametric grid mesh (`tessellate_warped_polygon`)
/// into a single `egui::Mesh` — handles annuli, spiral rings, curved Coons quads, and swirls
/// with exact topology and zero diagonal ear-clipping wedges!
fn draw_warped_parametric_fill(
    painter: &egui::Painter,
    view: &CanvasView,
    canonical: &[[f64; 2]],
    warp: &WarpChain,
    subdiv: u32,
    fill: Color32,
) {
    if canonical.len() < 3 || fill.a() == 0 {
        return;
    }
    let mut tv = Vec::new();
    let mut ti = Vec::new();
    tessellate_warped_polygon(canonical, warp, subdiv, &mut tv, &mut ti);
    if tv.len() < 3 || ti.len() < 3 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    mesh.vertices.reserve(tv.len());
    for v in &tv {
        mesh.colored_vertex(
            view.to_screen([v.world_pos[0] as f64, v.world_pos[1] as f64]),
            fill,
        );
    }
    mesh.indices = ti;
    painter.add(egui::Shape::mesh(mesh));
}

/// Fill a clean star-shaped fan from `center` to closed ring `ring_pts` as a single `egui::Mesh`.
fn draw_fan_mesh(painter: &egui::Painter, center: Pos2, ring_pts: &[Pos2], fill: Color32) {
    let n = ring_pts.len();
    if n < 3 || fill.a() == 0 {
        return;
    }
    let mut mesh = egui::Mesh::default();
    mesh.vertices.reserve(n + 1);
    mesh.colored_vertex(center, fill);
    for &p in ring_pts {
        mesh.colored_vertex(p, fill);
    }
    mesh.indices.reserve(n * 3);
    for i in 0..n {
        let a = 1 + i as u32;
        let b = 1 + ((i + 1) % n) as u32;
        mesh.add_triangle(0, a, b);
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// Sample the closed seam loop bounding the infinite peel core in warped space
/// (`u = 1` for rightward peel `dx >= 0`, `u = 0` for leftward peel `dx < 0`, varying `v` in `[0, 1]`).
fn sample_peel_core_ring_warped(
    parent_poly: &[[f64; 2]],
    shift: [f64; 2],
    warp: &WarpChain,
    segs: usize,
) -> Vec<[f64; 2]> {
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &[x, y] in parent_poly {
        min_u = min_u.min(x);
        max_u = max_u.max(x);
        min_v = min_v.min(y);
        max_v = max_v.max(y);
    }
    let u_seam = if shift[0] >= 0.0 { max_u } else { min_u };
    let n = segs.max(8);
    (0..n)
        .map(|k| {
            let v = min_v + (max_v - min_v) * (k as f64 / n as f64);
            warp.eval([u_seam, v])
        })
        .collect()
}

/// Sample the closed outer boundary loop of a peel band in warped space
/// (`u = 0` for rightward peel `dx >= 0`, `u = 1` for leftward peel `dx < 0`).
fn sample_peel_outer_ring_warped(
    parent_poly: &[[f64; 2]],
    shift: [f64; 2],
    warp: &WarpChain,
    segs: usize,
) -> Vec<[f64; 2]> {
    let mut min_u = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &[x, y] in parent_poly {
        min_u = min_u.min(x);
        max_u = max_u.max(x);
        min_v = min_v.min(y);
        max_v = max_v.max(y);
    }
    let u_outer = if shift[0] >= 0.0 { min_u } else { max_u };
    let n = segs.max(8);
    (0..n)
        .map(|k| {
            let v = min_v + (max_v - min_v) * (k as f64 / n as f64);
            warp.eval([u_outer, v])
        })
        .collect()
}

/// Render an infinite `peel (dx, dy)` child in UNWARPED mode as an endlessly tiling strip
/// extending all the way past the visible canvas edge (defaulting to the right side of the screen!).
/// Returns screen polygon of copy `k = 1` for selection glow.
fn draw_unwarped_infinite_peel(
    painter: &egui::Painter,
    view: &CanvasView,
    focus_to_world: &[f64; 6],
    parent_poly: &[[f64; 2]],
    shift: [f64; 2],
    selected: bool,
    show_colors: bool,
) -> Vec<Pos2> {
    let shift_len = (shift[0] * shift[0] + shift[1] * shift[1]).sqrt();
    if shift_len < 1e-6 {
        return Vec::new();
    }
    // Compute how many copies `k = 1..=k_max` reach past the edge of the visible canvas!
    let corners_world = [
        view.to_world(view.rect.left_top()),
        view.to_world(view.rect.right_top()),
        view.to_world(view.rect.right_bottom()),
        view.to_world(view.rect.left_bottom()),
    ];
    let inv_focus = invert_affine(focus_to_world).unwrap_or(geom::IDENTITY_TRANSFORM);
    let c0 = geom::interior_point(parent_poly);
    let dir = [shift[0] / shift_len, shift[1] / shift_len];
    let mut max_proj = shift_len * 2.0;
    for cw in corners_world {
        let cc = geom::apply_transform(&inv_focus, cw);
        let proj = (cc[0] - c0[0]) * dir[0] + (cc[1] - c0[1]) * dir[1];
        if proj.is_finite() {
            max_proj = max_proj.max(proj + shift_len);
        }
    }
    let k_max = ((max_proj / shift_len).ceil() as usize).clamp(3, 48);

    let mut first_pts = Vec::new();
    for k in 1..=k_max {
        let kf = k as f64;
        let shifted_world: Vec<[f64; 2]> = parent_poly
            .iter()
            .map(|&[x, y]| geom::apply_transform(focus_to_world, [x + kf * shift[0], y + kf * shift[1]]))
            .collect();
        let pts: Vec<Pos2> = shifted_world.iter().map(|&p| view.to_screen(p)).collect();
        if k == 1 {
            first_pts = pts.clone();
        }
        // Smooth gentle fade across copies (still visibly continuing off the edge of the screen!)
        let fade = 1.0 / (1.0 + 0.14 * (k - 1) as f32);
        let base_a = if selected { 48.0 } else { 28.0 };
        let fill = if selected {
            Color32::from_rgba_unmultiplied(105, 225, 255, (base_a * fade).max(10.0) as u8)
        } else {
            Color32::from_rgba_unmultiplied(150, 120, 255, (base_a * fade).max(8.0) as u8)
        };
        draw_filled_poly(painter, &pts, &shifted_world, fill, Stroke::NONE);
        let edge_a = ((if selected { 195.0 } else { 150.0 }) * fade).max(40.0) as u8;
        let edge_col = if selected {
            Color32::from_rgba_unmultiplied(115, 240, 255, edge_a)
        } else {
            Color32::from_rgba_unmultiplied(180, 155, 255, edge_a)
        };
        for i in 0..pts.len() {
            draw_contrasting_segment(
                painter,
                pts[i],
                pts[(i + 1) % pts.len()],
                if k == 1 && selected { 2.0 } else { 1.1 },
                edge_col,
                true,
                show_colors,
            );
        }
        // Subtle "→ ∞" continuation chevrons every couple tiles
        if k == 2 || k == 4 || k == k_max {
            let mc = view.to_screen(geom::apply_transform(
                focus_to_world,
                [c0[0] + kf * shift[0], c0[1] + kf * shift[1]],
            ));
            if view.rect.contains(mc) {
                let txt = if shift[0] >= 0.0 { "→ ∞" } else { "← ∞" };
                painter.text(
                    mc,
                    egui::Align2::CENTER_CENTER,
                    txt,
                    egui::FontId::monospace(11.0),
                    Color32::from_rgba_unmultiplied(195, 175, 255, ((150.0 * fade).max(55.0)) as u8),
                );
            }
        }
    }
    first_pts
}

/// Draw infinite periodic wrapped copies (`v + k`, `k != 0`) of ALL partition features
/// (faces, cuts, named vertices, and rightward infinite peels) across the visible viewport
/// when viewing a periodic-`v` coordinate chart in UNWARPED mode!
#[allow(clippy::too_many_arguments)]
fn draw_unwarped_periodic_wrap_copies(
    painter: &egui::Painter,
    view: &CanvasView,
    focus_to_world: &[f64; 6],
    parent_poly: &[[f64; 2]],
    part_decl: &frac_lang::ast::PartitionDecl,
    faces: &[frac_lang::api::PreviewFace],
    all_verts: &[(String, [f64; 2], Option<VertexKind>)],
    wrap_v_range: (i32, i32),
    high_contrast: bool,
) {
    let (k_min, k_max) = wrap_v_range;
    let to_scr = |p: [f64; 2], dv: f64| -> Pos2 {
        view.to_screen(geom::apply_transform(focus_to_world, [p[0], p[1] + dv]))
    };

    // Subtle horizontal periodic wrap seam guides at every integer v = k
    let x_left = view.rect.left();
    let x_right = view.rect.right();
    let seam_col = Color32::from_rgba_unmultiplied(120, 195, 255, 58);
    for k in k_min..=(k_max + 1) {
        let sy = to_scr([0.0, 0.0], k as f64).y;
        if sy >= view.rect.top() - 20.0 && sy <= view.rect.bottom() + 20.0 {
            draw_dashed_segment(
                painter,
                Pos2::new(x_left, sy),
                Pos2::new(x_right, sy),
                6.0,
                6.0,
                Stroke::new(1.0, seam_col),
            );
            if k == 0 || k == 1 {
                draw_contrasting_label(
                    painter,
                    Pos2::new(x_left + 8.0, sy - 3.0),
                    egui::Align2::LEFT_BOTTOM,
                    if k == 0 { "v = 0 (wrap seam ↕)" } else { "v = 1 ≡ 0 (wrap seam ↕)" },
                    egui::FontId::monospace(9.5),
                    Color32::from_rgba_unmultiplied(135, 205, 255, 175),
                    high_contrast,
                );
            }
        }
    }

    for k in k_min..=k_max {
        if k == 0 {
            continue;
        }
        let dv = k as f64;
        let dist = k.unsigned_abs() as f32;
        let fade = (1.0 / (1.0 + 0.25 * (dist - 1.0))).clamp(0.28, 0.72);

        // 1. Periodic copies of parent tile boundary & faces
        for face in faces {
            if face.is_peel {
                // Also repeat rightward infinite peel strips on every wrapped row!
                for peel in &part_decl.peels {
                    let shift = [peel.node.shift.node.x, peel.node.shift.node.y];
                    let shifted_parent: Vec<[f64; 2]> =
                        parent_poly.iter().map(|&[x, y]| [x, y + dv]).collect();
                    draw_unwarped_infinite_peel(
                        painter,
                        view,
                        focus_to_world,
                        &shifted_parent,
                        shift,
                        false,
                        high_contrast,
                    );
                }
                continue;
            }
            let world_poly: Vec<[f64; 2]> = if !face.edge_curves.is_empty() {
                let mut pts = Vec::new();
                for edge in &face.edge_curves {
                    let segs = if edge.is_straight() { 1 } else { 14 };
                    for s in 0..segs {
                        let p = edge.eval(s as f64 / segs as f64);
                        pts.push(geom::apply_transform(focus_to_world, [p[0], p[1] + dv]));
                    }
                }
                pts
            } else {
                face.polygon
                    .iter()
                    .map(|&p| geom::apply_transform(focus_to_world, [p[0], p[1] + dv]))
                    .collect()
            };
            let scr: Vec<Pos2> = world_poly.iter().map(|&p| view.to_screen(p)).collect();
            let base_fill = face_fill_color(face.index, false, face.matched_tile.is_none());
            let fill = Color32::from_rgba_unmultiplied(
                base_fill.r(),
                base_fill.g(),
                base_fill.b(),
                (base_fill.a() as f32 * fade * 0.72) as u8,
            );
            let stroke = Stroke::new(
                0.9,
                Color32::from_rgba_unmultiplied(185, 200, 230, (85.0 * fade) as u8),
            );
            draw_filled_poly(painter, &scr, &world_poly, fill, stroke);
        }

        // 2. Periodic copies of parent outline
        let p_scr: Vec<Pos2> = parent_poly.iter().map(|&p| to_scr(p, dv)).collect();
        if p_scr.len() >= 3 {
            painter.add(egui::Shape::closed_line(
                p_scr,
                Stroke::new(1.1, Color32::from_rgba_unmultiplied(150, 180, 225, (115.0 * fade) as u8)),
            ));
        }

        // 3. Periodic copies of partition cuts (curved & straight)
        let cut_col = Color32::from_rgba_unmultiplied(240, 210, 120, (135.0 * fade) as u8);
        for cut in &part_decl.cuts {
            let pa = all_verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node).map(|(_, p, _)| *p);
            let pb = all_verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node).map(|(_, p, _)| *p);
            if let (Some(a), Some(b)) = (pa, pb) {
                let ce = match cut.node.curve {
                    frac_lang::ast::EdgeCurve::Line => CurveEdge::Line { a, b },
                    frac_lang::ast::EdgeCurve::Arc { bulge, .. } => CurveEdge::Arc { a, b, bulge },
                    frac_lang::ast::EdgeCurve::Bezier { ref c1, ref c2, .. } => CurveEdge::Bezier {
                        a,
                        c1: [c1.x, c1.y],
                        c2: [c2.x, c2.y],
                        b,
                    },
                };
                let segs = if ce.is_straight() { 1 } else { 18 };
                let mut prev = to_scr(ce.eval(0.0), dv);
                for s in 1..=segs {
                    let cur = to_scr(ce.eval(s as f64 / segs as f64), dv);
                    painter.line_segment([prev, cur], Stroke::new(1.3, cut_col));
                    prev = cur;
                }
            }
        }

        // 4. Periodic copies of placed partition vertices
        for (_, pt, kind) in all_verts {
            if kind.is_none() {
                continue;
            }
            let sp = to_scr(*pt, dv);
            if view.rect.expand(12.0).contains(sp) {
                painter.circle_filled(
                    sp,
                    3.2,
                    Color32::from_rgba_unmultiplied(255, 200, 95, (145.0 * fade) as u8),
                );
            }
        }
    }
}

/// Draw the universal pulled-back containing boundary curve `W^{-1}(∂T)` in UNWARPED `(u, v)` space
/// for ANY tile shape (square, triangle, pentagon, circle, curved tile) and ANY chart warp,
/// seamlessly repeated across `wrap_v_range` when `v` wraps periodically!
fn draw_unwarped_universal_clip_curve(
    painter: &egui::Painter,
    view: &CanvasView,
    focus_to_world: &[f64; 6],
    curve: &[[f64; 2]],
    wrap_v_range: (i32, i32),
    high_contrast: bool,
) {
    if curve.len() < 2 {
        return;
    }
    let curve_col = Color32::from_rgb(255, 195, 80);
    let shade_col = Color32::from_rgba_unmultiplied(255, 110, 90, 28);
    let (k_min, k_max) = wrap_v_range;

    for k in k_min..=k_max {
        let dv = k as f64;
        let fade = if k == 0 {
            1.0_f32
        } else {
            (1.0 / (1.0 + 0.2 * (k.unsigned_abs() as f32 - 1.0))).clamp(0.35, 0.8)
        };
        let s_col = Color32::from_rgba_unmultiplied(
            shade_col.r(),
            shade_col.g(),
            shade_col.b(),
            (shade_col.a() as f32 * fade) as u8,
        );
        let c_col = Color32::from_rgba_unmultiplied(
            curve_col.r(),
            curve_col.g(),
            curve_col.b(),
            (255.0 * fade) as u8,
        );

        let mut mesh = egui::Mesh::default();
        for w in curve.windows(2) {
            let a_cur = view.to_screen(geom::apply_transform(focus_to_world, [w[0][0], w[0][1] + dv]));
            let b_cur = view.to_screen(geom::apply_transform(focus_to_world, [w[1][0], w[1][1] + dv]));
            let a_left = view.to_screen(geom::apply_transform(focus_to_world, [0.0, w[0][1] + dv]));
            let b_left = view.to_screen(geom::apply_transform(focus_to_world, [0.0, w[1][1] + dv]));
            let base = mesh.vertices.len() as u32;
            mesh.colored_vertex(a_left, s_col);
            mesh.colored_vertex(a_cur, s_col);
            mesh.colored_vertex(b_cur, s_col);
            mesh.colored_vertex(b_left, s_col);
            mesh.add_triangle(base, base + 1, base + 2);
            mesh.add_triangle(base, base + 2, base + 3);
        }
        if !mesh.indices.is_empty() {
            painter.add(egui::Shape::mesh(mesh));
        }
        for w in curve.windows(2) {
            let sa = view.to_screen(geom::apply_transform(focus_to_world, [w[0][0], w[0][1] + dv]));
            let sb = view.to_screen(geom::apply_transform(focus_to_world, [w[1][0], w[1][1] + dv]));
            draw_contrasting_segment(
                painter,
                sa,
                sb,
                if k == 0 { 2.2 } else { 1.6 },
                c_col,
                false,
                high_contrast,
            );
        }
    }

    if let Some(&pt) = curve.get(curve.len() / 2) {
        let sp = view.to_screen(geom::apply_transform(focus_to_world, pt));
        draw_contrasting_label(
            painter,
            sp + Vec2::new(10.0, -10.0),
            egui::Align2::LEFT_BOTTOM,
            "Containing boundary ∂T (snap vertices here · outside clipped ←)",
            egui::FontId::monospace(10.0),
            curve_col,
            high_contrast,
        );
    }
}

/// Snap a screen point into canonical coordinates, checking:
/// 1. Pulled-back containing boundary curve `W^{-1}(∂T)` (including periodic copies `v + k`) within 14 px,
/// 2. Nearby world-space context vertices within 10 px,
/// 3. Standard canonical grid snap.
/// Returns `(snapped_canon, hit_context, hit_clip_curve)`.
#[allow(clippy::too_many_arguments)]
fn snap_canon_with_clip_curve(
    screen_pos: Pos2,
    world_to_focus: &[f64; 6],
    focus_to_world: &[f64; 6],
    context_pts_world: &[[f64; 2]],
    clip_curve: Option<(&[[f64; 2]], bool)>,
    wrap_v_range: (i32, i32),
    view: &CanvasView,
    snap: SnapMode,
) -> ([f64; 2], bool, bool) {
    if let Some((curve, periodic_v)) = clip_curve {
        if curve.len() >= 2 {
            let (k_min, k_max) = if periodic_v { wrap_v_range } else { (0, 0) };
            let mut best_px = 14.0_f32;
            let mut best_canon: Option<[f64; 2]> = None;
            for k in k_min..=k_max {
                let dv = k as f64;
                for w in curve.windows(2) {
                    let a_c = [w[0][0], w[0][1] + dv];
                    let b_c = [w[1][0], w[1][1] + dv];
                    let sa = view.to_screen(geom::apply_transform(focus_to_world, a_c));
                    let sb = view.to_screen(geom::apply_transform(focus_to_world, b_c));
                    let ab = sb - sa;
                    let len_sq = ab.length_sq();
                    let t = if len_sq > 1e-6 {
                        ((screen_pos - sa).dot(ab) / len_sq).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let proj = sa + ab * t;
                    let d = proj.distance(screen_pos);
                    if d < best_px {
                        best_px = d;
                        best_canon = Some([
                            a_c[0] + (b_c[0] - a_c[0]) * t as f64,
                            a_c[1] + (b_c[1] - a_c[1]) * t as f64,
                        ]);
                    }
                }
            }
            if let Some(pt) = best_canon {
                return (pt, false, true);
            }
        }
    }
    let (pt, hit_ctx) = snap_canon_with_context(screen_pos, world_to_focus, context_pts_world, view, snap);
    (pt, hit_ctx, false)
}

/// Draw a warped ancestor & its surrounding warped siblings (`rel_depth = -1, -2, ...`) in Warped mode!
fn draw_warped_ancestor_context(
    painter: &egui::Painter,
    view: &CanvasView,
    anc: &frac_lang::api::WarpedAncestorContext,
    high_contrast: bool,
) {
    let dist = (-anc.rel_depth).max(1) as f32;
    let alpha_scale = 1.0 / (0.65 + 0.55 * dist);
    let edge_col = Color32::from_rgba_unmultiplied(150, 178, 225, (140.0 * alpha_scale) as u8);
    let sib_col = Color32::from_rgba_unmultiplied(175, 200, 238, (115.0 * alpha_scale) as u8);

    // Ancestor outer boundary
    let n = anc.canonical.len();
    for i in 0..n {
        let a = anc.canonical[i];
        let b = anc.canonical[(i + 1) % n];
        let mut prev = view.to_screen(anc.warp.eval(a));
        for s in 1..=20 {
            let cur = view.to_screen(anc.warp.eval(geom::lerp(a, b, s as f64 / 20.0)));
            draw_contrasting_segment(painter, prev, cur, 1.4, edge_col, false, high_contrast);
            prev = cur;
        }
    }

    // Surrounding warped siblings
    for (_, sib_warp, sib_canon, lbl, is_peel) in &anc.siblings {
        let sn = sib_canon.len();
        if sn < 3 {
            continue;
        }
        if *is_peel {
            // Draw clean central seam loop for a peel sibling
            let ring = sample_peel_core_ring_warped(&anc.canonical, [1.0, 0.0], &anc.warp, 36);
            let pts: Vec<Pos2> = ring.iter().map(|&p| view.to_screen(p)).collect();
            for i in 0..pts.len() {
                draw_contrasting_segment(
                    painter,
                    pts[i],
                    pts[(i + 1) % pts.len()],
                    1.1,
                    Color32::from_rgba_unmultiplied(180, 155, 255, (130.0 * alpha_scale) as u8),
                    true,
                    high_contrast,
                );
            }
            continue;
        }
        for i in 0..sn {
            let a = sib_canon[i];
            let b = sib_canon[(i + 1) % sn];
            let mut prev = view.to_screen(sib_warp.eval(a));
            for s in 1..=16 {
                let cur = view.to_screen(sib_warp.eval(geom::lerp(a, b, s as f64 / 16.0)));
                draw_contrasting_segment(painter, prev, cur, 1.1, sib_col, false, high_contrast);
                prev = cur;
            }
        }
        if anc.rel_depth == -1 {
            let sp = view.to_screen(sib_warp.eval(geom::interior_point(sib_canon)));
            draw_contrasting_label(
                painter,
                sp,
                egui::Align2::CENTER_CENTER,
                lbl,
                egui::FontId::monospace(9.5),
                Color32::from_rgba_unmultiplied(195, 212, 240, (170.0 * alpha_scale) as u8),
                high_contrast,
            );
        }
    }
}

/// Accurate click / double-click hit testing across both finite curved/warped faces
/// AND infinite `peel` children (checking the central ~square in warped mode, or any
/// repeated peel copy off to the right in unwarped mode!).
#[allow(clippy::too_many_arguments)]
fn hit_test_blueprint_face<'a>(
    faces: &'a [frac_lang::api::PreviewFace],
    part_decl: &frac_lang::ast::PartitionDecl,
    parent_poly: &[[f64; 2]],
    finite_face_count: usize,
    active_focus_warp: &WarpChain,
    warped_active: bool,
    wp_world: [f64; 2],
    wp_canon: [f64; 2],
) -> Option<&'a frac_lang::api::PreviewFace> {
    // Test peel core first in warped mode (since it sits strictly inside the annular band!)
    if warped_active {
        for f in faces.iter().filter(|f| f.is_peel) {
            let peel_idx = (f.index as usize).saturating_sub(finite_face_count);
            let shift = part_decl
                .peels
                .get(peel_idx)
                .map(|p| [p.node.shift.node.x, p.node.shift.node.y])
                .unwrap_or([1.0, 0.0]);
            let ring = sample_peel_core_ring_warped(parent_poly, shift, active_focus_warp, 40);
            if point_in_poly_2d(wp_world, &ring) {
                return Some(f);
            }
        }
    }
    for f in faces {
        if f.is_peel {
            let peel_idx = (f.index as usize).saturating_sub(finite_face_count);
            let shift = part_decl
                .peels
                .get(peel_idx)
                .map(|p| [p.node.shift.node.x, p.node.shift.node.y])
                .unwrap_or([1.0, 0.0]);
            for k in 1..=48 {
                let kf = k as f64;
                let shifted: Vec<[f64; 2]> = parent_poly
                    .iter()
                    .map(|&[x, y]| [x + kf * shift[0], y + kf * shift[1]])
                    .collect();
                if point_in_poly_2d(wp_canon, &shifted) {
                    return Some(f);
                }
            }
            continue;
        }
        if warped_active && !part_decl.peels.is_empty() && finite_face_count == 1 {
            // Annular band: inside outer ring and outside inner core (core was already tested above!)
            let shift = [part_decl.peels[0].node.shift.node.x, part_decl.peels[0].node.shift.node.y];
            let outer = sample_peel_outer_ring_warped(parent_poly, shift, active_focus_warp, 40);
            if point_in_poly_2d(wp_world, &outer) {
                return Some(f);
            }
        } else if warped_active || !f.edge_curves.is_empty() {
            let poly = sample_face_boundary_warped(f, active_focus_warp, 12);
            if point_in_poly_2d(wp_world, &poly) {
                return Some(f);
            }
        } else if point_in_poly_2d(wp_canon, &f.polygon) {
            return Some(f);
        }
    }
    None
}

/// Draw crisp diagonal hatching strictly clipped inside `screen_pts` (marks leaf / unruled tiles).
fn draw_leaf_hatch(painter: &egui::Painter, screen_pts: &[Pos2], color: Color32, spacing: f32) {
    let n = screen_pts.len();
    if n < 3 || spacing <= 1.0 {
        return;
    }
    let mut min_s = f32::INFINITY;
    let mut max_s = f32::NEG_INFINITY;
    for p in screen_pts {
        let s = p.x + p.y;
        min_s = min_s.min(s);
        max_s = max_s.max(s);
    }
    if !min_s.is_finite() || (max_s - min_s) < spacing * 0.5 {
        return;
    }
    let step = spacing.max((max_s - min_s) / 48.0);
    let mut c = (min_s / step).floor() * step + step * 0.5;
    let stroke = Stroke::new(1.0, color);
    let mut hits: Vec<(f32, Pos2)> = Vec::with_capacity(8);

    while c < max_s {
        hits.clear();
        for i in 0..n {
            let a = screen_pts[i];
            let b = screen_pts[(i + 1) % n];
            let sa = a.x + a.y - c;
            let sb = b.x + b.y - c;
            if (sa <= 0.0 && sb > 0.0) || (sb <= 0.0 && sa > 0.0) {
                let t = sa / (sa - sb);
                let p = Pos2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
                hits.push((p.x - p.y, p));
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        for pair in hits.chunks_exact(2) {
            painter.line_segment([pair[0].1, pair[1].1], stroke);
        }
        c += step;
    }
}

/// Draw a solid or dashed segment, adding a contrasting dark halo casing when `high_contrast` is enabled.
fn draw_contrasting_segment(
    painter: &egui::Painter,
    a: Pos2,
    b: Pos2,
    width: f32,
    fg_col: Color32,
    dashed: bool,
    high_contrast: bool,
) {
    if high_contrast {
        let halo_alpha = ((fg_col.a() as f32) * 0.9).clamp(60.0, 215.0) as u8;
        let halo = Stroke::new(width + 2.4, Color32::from_rgba_unmultiplied(8, 10, 14, halo_alpha));
        if dashed {
            draw_dashed_segment(painter, a, b, 7.0, 5.0, halo);
        } else {
            painter.line_segment([a, b], halo);
        }
    }
    let fg = Stroke::new(width, fg_col);
    if dashed {
        draw_dashed_segment(painter, a, b, 7.0, 5.0, fg);
    } else {
        painter.line_segment([a, b], fg);
    }
}

/// Draw a monospace label with a subtle dark pill backdrop when `high_contrast` is enabled.
fn draw_contrasting_label(
    painter: &egui::Painter,
    pos: Pos2,
    align: egui::Align2,
    text: &str,
    font: egui::FontId,
    fg_col: Color32,
    high_contrast: bool,
) {
    if !high_contrast {
        painter.text(pos, align, text, font, fg_col);
        return;
    }
    let galley = painter.layout_no_wrap(text.to_string(), font, fg_col);
    let rect = align.anchor_size(pos, galley.size());
    painter.rect_filled(
        rect.expand2(Vec2::new(3.0, 1.5)),
        CornerRadius::same(3),
        Color32::from_rgba_unmultiplied(10, 12, 18, 190),
    );
    painter.galley(rect.min, galley, fg_col);
}

/// Snap a screen point into focused canonical coordinates:
/// checks nearby world-space context vertices first (within 10 screen px), else snaps in canonical space.
fn snap_canon_with_context(
    screen_pos: Pos2,
    world_to_focus: &[f64; 6],
    context_pts_world: &[[f64; 2]],
    view: &CanvasView,
    snap: SnapMode,
) -> ([f64; 2], bool) {
    if snap != SnapMode::Off {
        if let Some(&best_world) = context_pts_world
            .iter()
            .min_by(|a, b| {
                view.to_screen(**a)
                    .distance(screen_pos)
                    .total_cmp(&view.to_screen(**b).distance(screen_pos))
            })
            .filter(|p| view.to_screen(**p).distance(screen_pos) <= 10.0)
        {
            return (geom::apply_transform(world_to_focus, best_world), true);
        }
    }
    let canon_pt = geom::apply_transform(world_to_focus, view.to_world(screen_pos));
    (snap_point(canon_pt, snap), false)
}

/// Choose a clean adaptive world-space grid spacing for any zoom level (including deep in-place recursion).
fn nice_grid_step(target: f64) -> f64 {
    if !target.is_finite() || target <= 0.0 {
        return 0.25;
    }
    let exp = target.log10().floor();
    let base = 10_f64.powf(exp);
    let f = target / base;
    let mult = if f <= 1.2 {
        1.0
    } else if f <= 2.6 {
        2.5
    } else if f <= 5.5 {
        5.0
    } else {
        10.0
    };
    (base * mult).max(1e-7)
}

fn digit_key_pressed(i: &egui::InputState) -> Option<usize> {
    const KEYS: [egui::Key; 9] = [
        egui::Key::Num1,
        egui::Key::Num2,
        egui::Key::Num3,
        egui::Key::Num4,
        egui::Key::Num5,
        egui::Key::Num6,
        egui::Key::Num7,
        egui::Key::Num8,
        egui::Key::Num9,
    ];
    for (idx, k) in KEYS.iter().enumerate() {
        if i.key_pressed(*k) {
            return Some(idx);
        }
    }
    None
}

/// Draw a crisp dashed line segment in screen space (used for construction guide lines & previews).
fn draw_dashed_segment(
    painter: &egui::Painter,
    a: Pos2,
    b: Pos2,
    dash_px: f32,
    gap_px: f32,
    stroke: Stroke,
) {
    let d = b - a;
    let total = d.length();
    if total < 1e-3 {
        return;
    }
    let dir = d / total;
    let step = (dash_px + gap_px).max(2.0);
    let mut dist = 0.0;
    while dist < total {
        let end = (dist + dash_px).min(total);
        painter.line_segment([a + dir * dist, a + dir * end], stroke);
        dist += step;
    }
}

/// Draw a dashed canonical circle (projected cleanly through `canon_to_screen` so even sheared
/// In-Place frames render the exact affine image ellipse).
fn draw_dashed_canon_circle<F: Fn([f64; 2]) -> Pos2>(
    painter: &egui::Painter,
    center: [f64; 2],
    radius: f64,
    canon_to_screen: &F,
    stroke: Stroke,
) {
    if !radius.is_finite() || radius <= 1e-9 {
        return;
    }
    const SEGS: usize = 72;
    let step = std::f64::consts::TAU / SEGS as f64;
    for i in (0..SEGS).step_by(2) {
        let a0 = i as f64 * step;
        let a1 = (i + 1) as f64 * step;
        let p0 = [center[0] + radius * a0.cos(), center[1] + radius * a0.sin()];
        let p1 = [center[0] + radius * a1.cos(), center[1] + radius * a1.sin()];
        painter.line_segment([canon_to_screen(p0), canon_to_screen(p1)], stroke);
    }
}

/// Return a short contextual step prompt for multi-step ruler-and-compass tools.
fn active_construction_step_hint(geom: &super::geom_editor::GeomEditorState) -> Option<String> {
    match geom.tool {
        PartitionTool::DrawGuide => Some(if let Some(ref s) = geom.cut_start_vertex {
            format!("Guide from `{s}` -> click 2nd vertex or empty point")
        } else {
            "Guide: click 1st vertex or empty point".into()
        }),
        PartitionTool::Midpoint => Some(if let Some(ref s) = geom.cut_start_vertex {
            format!("Midpoint from `{s}` -> click 2nd vertex")
        } else {
            "Midpoint: click any edge/cut/guide, or 2 vertices".into()
        }),
        PartitionTool::Foot => Some(if let Some(ref s) = geom.cut_start_vertex {
            format!("Perp from `{s}` -> click target edge, cut, or guide")
        } else {
            "Perp: click source vertex (1/2)".into()
        }),
        PartitionTool::Intersect => Some(if let Some((ref a, ref b)) = geom.picked_line {
            format!("Intersect `{a}--{b}` -> click 2nd line (2/2)")
        } else {
            "Intersect: click 1st edge, cut, or guide (1/2)".into()
        }),
        PartitionTool::Parallel => {
            if geom.picked_line.is_none() {
                Some("Parallel: click reference line (1/3)".into())
            } else if geom.parallel_through_vert.is_none() {
                let (a, b) = geom.picked_line.as_ref().unwrap();
                Some(format!("Parallel to `{a}--{b}` -> click vertex to pass through (2/3)"))
            } else {
                let v = geom.parallel_through_vert.as_ref().unwrap();
                Some(format!("Parallel through `{v}` -> click target edge/cut/guide (3/3)"))
            }
        }
        PartitionTool::Bisector => match geom.picked_verts.len() {
            0 => Some("Bisector: click 1st ray vertex A (1/3)".into()),
            1 => Some(format!("Bisector A=`{}` -> click apex vertex B (2/3)", geom.picked_verts[0])),
            _ => Some(format!(
                "Bisector `{}`-`{}` -> click 2nd ray vertex C (3/3)",
                geom.picked_verts[0], geom.picked_verts[1]
            )),
        },
        PartitionTool::Compass => match geom.picked_verts.len() {
            0 => Some("Compass: click Circle 1 center C1".into()),
            1 => Some(format!("Circle 1 center `{}` -> click radius vertex R1", geom.picked_verts[0])),
            2 => Some("Click a line (Circle×Line) OR click 2nd center vertex C2 (Circle×Circle)".into()),
            3 => Some(format!("Circle 2 center `{}` -> click radius vertex R2", geom.picked_verts[2])),
            _ => Some("Click near the + or - intersection dot to place point".into()),
        },
        _ => None,
    }
}

/// Find the closest cut, guide line, or parent boundary edge under `screen_pos` (within 12px).
fn find_hovered_line_segment(
    part: &frac_lang::ast::PartitionDecl,
    parent_poly: &[[f64; 2]],
    all_verts: &[(String, [f64; 2], Option<VertexKind>)],
    view: &CanvasView,
    screen_pos: Pos2,
) -> Option<((String, [f64; 2]), (String, [f64; 2]))> {
    let seg_dist = |a: Pos2, b: Pos2| -> f32 {
        let ab = b - a;
        let lsq = ab.length_sq();
        if lsq < 1e-6 {
            return screen_pos.distance(a);
        }
        let t = ((screen_pos - a).dot(ab) / lsq).clamp(0.0, 1.0);
        screen_pos.distance(a + ab * t)
    };

    let mut best: Option<(f32, ((String, [f64; 2]), (String, [f64; 2])))> = None;

    // 1. Check declared cuts & construction guide lines
    for cut in part.cuts.iter().chain(part.guides.iter()) {
        let a = all_verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node);
        let b = all_verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node);
        if let (Some((an, ap, _)), Some((bn, bp, _))) = (a, b) {
            let d = seg_dist(view.to_screen(*ap), view.to_screen(*bp));
            if d <= 12.0 && best.as_ref().map_or(true, |(bd, _)| d < *bd) {
                best = Some((d, ((an.clone(), *ap), (bn.clone(), *bp))));
            }
        }
    }

    // 2. Check parent boundary edges `v_i -- v_{i+1}`
    let n = parent_poly.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let ap = parent_poly[i];
        let bp = parent_poly[j];
        let d = seg_dist(view.to_screen(ap), view.to_screen(bp));
        if d <= 12.0 && best.as_ref().map_or(true, |(bd, _)| d < *bd) {
            best = Some((d, ((format!("v{i}"), ap), (format!("v{j}"), bp))));
        }
    }

    best.map(|(_, seg)| seg)
}

/// Snap a Tile Stamp anchor point and return it in **canonical** coordinates:
/// focused vertices first, then world-space context vertices, then boundary edge, then canonical grid.
#[allow(clippy::too_many_arguments)]
fn snap_stamp_anchor(
    screen_pos: Pos2,
    all_verts_canon: &[(String, [f64; 2], Option<VertexKind>)],
    all_verts_world: &[(String, [f64; 2], Option<VertexKind>)],
    context_pts_world: &[[f64; 2]],
    parent_poly_canon: &[[f64; 2]],
    parent_poly_world: &[[f64; 2]],
    world_to_focus: &[f64; 6],
    view: &CanvasView,
    snap: SnapMode,
) -> [f64; 2] {
    if let Some((idx, _)) = all_verts_world
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            view.to_screen(a.1)
                .distance(screen_pos)
                .total_cmp(&view.to_screen(b.1).distance(screen_pos))
        })
        .filter(|(_, (_, wp, _))| view.to_screen(*wp).distance(screen_pos) <= 12.0)
    {
        return all_verts_canon[idx].1;
    }
    if let Some(&cp) = context_pts_world
        .iter()
        .min_by(|a, b| {
            view.to_screen(**a)
                .distance(screen_pos)
                .total_cmp(&view.to_screen(**b).distance(screen_pos))
        })
        .filter(|p| view.to_screen(**p).distance(screen_pos) <= 11.0)
    {
        return geom::apply_transform(world_to_focus, cp);
    }
    let canon_pt = geom::apply_transform(world_to_focus, view.to_world(screen_pos));
    if dist_to_boundary_px(screen_pos, parent_poly_world, view) <= 12.0 {
        if let Some(ep) = project_onto_boundary(canon_pt, parent_poly_canon, snap) {
            return ep;
        }
    }
    snap_point(canon_pt, snap)
}
