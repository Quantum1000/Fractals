//! Interactive 2D Tile & Partition visual geometry editor.

use std::collections::{BTreeSet, HashMap};

use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, Vec2};
use frac_lang::api::{
    fmt_geom_point, parse_geom_point_str, parse_geom_scalar_str, preview_partition, File,
    NormalizedFile, PreviewFace,
};
use frac_lang::ast::{
    ChildName, ChildNameRef, Cut, EdgeCurve, Expr, GeomPoint, GeomVertRef, Item, PartitionDecl,
    PartitionRef, PartitionVertex, PatternDecl, Point, RuleBody, RuleDecl, ShadeSpec, Span,
    Spanned, StateBlock, Substitution, TileClassRef, TileDecl, TileRef, VertexKind, VertexRef,
};
use frac_lang::normalizer::geom;

use super::constructions::{convert_cut_to_guide, convert_guide_to_cut, ConstructOutput};
use super::context_tree::{default_partition_for_tile, FocusFrame};
use super::{DocSyncOutcome, StudioMainView, StudioState};

const DUMMY_SPAN: Span = Span { start: 0, end: 0 };

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GeomSubMode {
    Partition,
    TileShape,
    Rules,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PartitionTool {
    Select,
    AddEdgePt,
    AddInteriorPt,
    AddAuxPt,
    DrawCut,
    DrawGuide,
    Midpoint,
    Foot,
    Intersect,
    Parallel,
    Bisector,
    Compass,
    RotatePt,
    StampTile,
    Erase,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SketchTool {
    #[default]
    PlaceVertex,
    AddAux,
    DrawGuide,
    Midpoint,
    Foot,
    Intersect,
    Parallel,
    Bisector,
    Compass,
    RotatePt,
    RegularNgon,
    Erase,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SketchPtRef {
    Corner(usize),
    Aux(usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SnapMode {
    Smart,
    Grid025,
    Grid010,
    Grid005,
    Off,
}

impl SnapMode {
    pub fn label(self) -> &'static str {
        match self {
            SnapMode::Smart => "Smart",
            SnapMode::Grid025 => "0.25",
            SnapMode::Grid010 => "0.10",
            SnapMode::Grid005 => "0.05",
            SnapMode::Off => "Off",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CutDragState {
    pub cut_idx: usize,
    pub is_guide: bool,
    pub from_name: String,
    pub to_name: String,
    pub from_kind: Option<VertexKind>,
    pub to_kind: Option<VertexKind>,
    pub from_start: [f64; 2],
    pub to_start: [f64; 2],
    pub from_edge: Option<usize>,
    pub to_edge: Option<usize>,
    pub drag_start_world: [f64; 2],
}

#[derive(Clone, Debug)]
pub enum PartitionContextTarget {
    Vertex {
        name: String,
        kind: Option<VertexKind>,
    },
    Cut {
        cut_idx: usize,
        from: String,
        to: String,
    },
    Guide {
        guide_idx: usize,
        from: String,
        to: String,
    },
    Face {
        index: u32,
        polygon: Vec<[f64; 2]>,
        name: Option<String>,
        matched_tile: Option<String>,
    },
    Empty {
        world_pos: [f64; 2],
        near_edge: bool,
        edge_idx: Option<usize>,
    },
}

#[derive(Clone, Debug)]
pub enum TileContextTarget {
    Vertex { index: usize },
    Empty { world_pos: [f64; 2] },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FitRequest {
    Focus,
    FullContext,
}

#[derive(Clone, Copy, Debug)]
pub struct BlueprintCamera {
    pub center: [f64; 2],
    pub scale: f64,
    pub initialized: bool,
    pub pending_fit: Option<FitRequest>,
}

impl Default for BlueprintCamera {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            scale: 280.0,
            initialized: false,
            pending_fit: Some(FitRequest::Focus),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub enum BlueprintSelection {
    #[default]
    None,
    CanonicalVertex(usize),
    PartVertex(String),
    Cut(usize),
    Guide(usize),
    Face(u32),
}

#[derive(Clone, Debug)]
pub struct NavTransition {
    pub label: String,
    pub stepped_down: bool,
    pub start_time: f64,
    pub from_center: [f64; 2],
    pub from_scale: f64,
    pub to_center: Option<[f64; 2]>,
    pub to_scale: Option<f64>,
}

/// Interactive Fundamental-Cell Placement state inside the Blueprint Canvas.
/// Lets the user choose an intrinsic chart warp from a menu and drag its origin, radius/scale,
/// and orientation directly inside an existing tile boundary `∂T`.
#[derive(Clone, Debug)]
pub struct WarpCellPlacementState {
    pub warp_kind: String,
    pub center: [f64; 2],
    pub radius: f64,
    pub angle_offset: f64,
    pub turns: f64,
    pub growth: f64,
    pub enable_peel: bool,
    /// `0 = none, 1 = center handle, 2 = rim/angle handle`
    pub dragging_handle: u8,
}

#[derive(Clone, Debug)]
pub struct TileCornerDragState {
    pub tile_name: String,
    pub vertex_idx: usize,
    /// Captured `(part_name, vert_name, boundary_edge_idx, param_t)` for every `Edge` vertex
    /// on `tile_name`'s partitions so edge vertices ride cleanly along moved boundary edges.
    pub tracked_edge_verts: Vec<(String, String, usize, f64)>,
}

pub struct GeomEditorState {
    pub sub_mode: GeomSubMode,
    /// Unified Tile Shape editing toggle inside the Blueprint Canvas (`T`).
    pub edit_tile_shape: bool,
    pub tool: PartitionTool,
    pub snap: SnapMode,

    /// Currently edited tile name (stays synced with `selected_partition.0`).
    pub selected_tile: String,
    /// Currently edited partition `(tile_name, part_name)`.
    pub selected_partition: (String, String),

    /// Multi-partition local context depth and navigation stack.
    pub up_depth: usize,
    pub down_depth: usize,
    /// When `false` (default), stepping into a child keeps the parent/root world frame unwarped
    /// ("In-Place Frame") and zooms straight into the child. When `true`, snaps the focused child
    /// to its own canonical grid ("Canonical Frame").
    pub canonical_frame: bool,
    /// When `true`, renders actual shaded fractal colors inside the Blueprint Canvas up to the
    /// current blueprint depth, with high-contrast outlined partition overlays.
    pub show_colors: bool,
    /// When `true` (default), renders the Blueprint through active warps (`log_polar`, `perimeter_spiral`,
    /// `swirl`, curved cuts, etc.) so you see and edit the exact rendered shape!
    pub show_warped: bool,
    /// When `true` (default), overlays the implicit `(u, v)` coordinate grid created by active warps
    /// (both parent warp grid and per-child interior warp sub-grids).
    pub show_warp_grid: bool,
    /// Tracks whether warped rendering was active on the previous frame (auto-fits camera on toggle).
    pub last_warped_active: bool,
    pub focus_stack: Vec<FocusFrame>,
    pub parent_choice_idx: usize,
    pub camera: BlueprintCamera,
    pub nav_transition: Option<NavTransition>,

    /// Unified selection in the Blueprint Canvas (Vertex / Cut / Face) + Shift+Click multi-select.
    pub selection: BlueprintSelection,
    pub multi_cuts: BTreeSet<usize>,
    pub multi_verts: BTreeSet<String>,

    /// Pinned canonical vertices per tile (`tile_name -> {v_idx}`).
    pub pinned_tile_vertices: HashMap<String, BTreeSet<usize>>,

    /// Active drag state (partition vertex, cut perpendicular drag, cut bulge handle, or tile corner).
    pub dragging_part_vertex: Option<String>,
    pub dragging_cut: Option<CutDragState>,
    pub dragging_cut_bulge: Option<usize>,
    pub dragging_tile_vertex: Option<usize>,
    pub dragging_tile_corner: Option<TileCornerDragState>,
    /// Interactive Fundamental-Cell Placement mode overlay (if active).
    pub warp_cell_placement: Option<WarpCellPlacementState>,

    /// Captured hit target when right-clicking a canvas.
    pub part_context_target: Option<PartitionContextTarget>,
    pub tile_context_target: Option<TileContextTarget>,

    /// First endpoint picked while using `DrawCut`, `DrawGuide`, `Midpoint`, `Foot`, or `RotatePt`.
    pub cut_start_vertex: Option<String>,
    /// Multi-step construction state for `Bisector`, `Compass`, `Intersect`, and `Parallel`.
    pub picked_verts: Vec<String>,
    pub picked_line: Option<(String, String)>,
    pub parallel_through_vert: Option<String>,
    /// Output mode (`Cut` | `Guide` | `Pt Only`) for ruler-and-compass constructions.
    pub construct_output: ConstructOutput,
    /// Rotation angle in degrees for `PartitionTool::RotatePt`.
    pub rotate_angle_deg: f64,

    /// Tile Stamp / Packing tool state (Idea 1).
    pub stamp_tile: String,
    pub stamp_edge_idx: usize,
    pub stamp_flipped: bool,
    pub stamp_start_pt: Option<[f64; 2]>,

    /// Ruler & Compass / Symbolic Expression UI drafts.
    pub expr_draft: String,
    pub expr_draft_owner: String,
    pub expr_error: Option<String>,
    pub edge_split_idx: usize,
    pub edge_split_expr: String,
    pub edge_divide_n: u32,

    /// Selected child face index (kept synced with `BlueprintSelection::Face`).
    pub selected_child: Option<u32>,
    pub child_name_draft: String,
    pub split_cut_n: u32,

    /// Interactive blank-canvas tile sketching state (for empty patterns or `+ Tile → Sketch Polygon`).
    pub sketch_new_tile_mode: bool,
    pub sketch_tool: SketchTool,
    /// When `true`, construction tools in Sketch mode add new points as tile corners (`v_k`);
    /// when `false`, they add purple auxiliary construction points (`a_k`).
    pub sketch_emit_as_corner: bool,
    pub sketch_ngon_sides: usize,
    pub sketch_ngon_start: Option<[f64; 2]>,
    pub sketch_ngon_flipped: bool,
    pub draft_tile_verts: Vec<[f64; 2]>,
    pub draft_aux_pts: Vec<[f64; 2]>,
    pub draft_guides: Vec<(SketchPtRef, SketchPtRef)>,
    pub draft_tile_dragging: Option<SketchPtRef>,
    pub sketch_picked_pts: Vec<SketchPtRef>,
    pub sketch_picked_line: Option<(SketchPtRef, SketchPtRef)>,
    pub sketch_parallel_pt: Option<SketchPtRef>,
    pub draft_tile_error: Option<String>,

    /// New tile / partition creation, rename, and error inputs.
    pub new_tile_name: String,
    pub new_part_name: String,
    pub new_face_tile_name: String,
    pub rename_tile_draft: String,
    pub rename_part_draft: String,
    pub rename_vertex_draft: String,
    pub rename_error: Option<String>,
    pub action_error: Option<String>,
}

impl Default for GeomEditorState {
    fn default() -> Self {
        Self {
            sub_mode: GeomSubMode::Partition,
            edit_tile_shape: false,
            tool: PartitionTool::Select,
            snap: SnapMode::Smart,
            selected_tile: String::new(),
            selected_partition: (String::new(), String::new()),
            up_depth: 1,
            down_depth: 1,
            canonical_frame: false,
            show_colors: false,
            show_warped: true,
            show_warp_grid: true,
            last_warped_active: false,
            focus_stack: Vec::new(),
            parent_choice_idx: 0,
            camera: BlueprintCamera::default(),
            nav_transition: None,
            selection: BlueprintSelection::None,
            multi_cuts: BTreeSet::new(),
            multi_verts: BTreeSet::new(),
            pinned_tile_vertices: HashMap::new(),
            dragging_part_vertex: None,
            dragging_cut: None,
            dragging_cut_bulge: None,
            dragging_tile_vertex: None,
            dragging_tile_corner: None,
            warp_cell_placement: None,
            part_context_target: None,
            tile_context_target: None,
            cut_start_vertex: None,
            picked_verts: Vec::new(),
            picked_line: None,
            parallel_through_vert: None,
            construct_output: ConstructOutput::Cut,
            rotate_angle_deg: 60.0,
            stamp_tile: String::new(),
            stamp_edge_idx: 0,
            stamp_flipped: false,
            stamp_start_pt: None,
            expr_draft: String::new(),
            expr_draft_owner: String::new(),
            expr_error: None,
            edge_split_idx: 0,
            edge_split_expr: "1 / phi".into(),
            edge_divide_n: 3,
            selected_child: None,
            child_name_draft: String::new(),
            split_cut_n: 2,
            sketch_new_tile_mode: false,
            sketch_tool: SketchTool::PlaceVertex,
            sketch_emit_as_corner: true,
            sketch_ngon_sides: 5,
            sketch_ngon_start: None,
            sketch_ngon_flipped: false,
            draft_tile_verts: Vec::new(),
            draft_aux_pts: Vec::new(),
            draft_guides: Vec::new(),
            draft_tile_dragging: None,
            sketch_picked_pts: Vec::new(),
            sketch_picked_line: None,
            sketch_parallel_pt: None,
            draft_tile_error: None,
            new_tile_name: String::new(),
            new_part_name: String::new(),
            new_face_tile_name: String::new(),
            rename_tile_draft: String::new(),
            rename_part_draft: String::new(),
            rename_vertex_draft: String::new(),
            rename_error: None,
            action_error: None,
        }
    }
}

impl GeomEditorState {
    pub fn reset_selection(&mut self) {
        self.selected_tile.clear();
        self.selected_partition = (String::new(), String::new());
        self.edit_tile_shape = false;
        self.canonical_frame = false;
        self.focus_stack.clear();
        self.parent_choice_idx = 0;
        self.camera = BlueprintCamera::default();
        self.nav_transition = None;
        self.selection = BlueprintSelection::None;
        self.multi_cuts.clear();
        self.multi_verts.clear();
        self.pinned_tile_vertices.clear();
        self.dragging_part_vertex = None;
        self.dragging_cut = None;
        self.dragging_tile_vertex = None;
        self.dragging_tile_corner = None;
        self.part_context_target = None;
        self.tile_context_target = None;
        self.cut_start_vertex = None;
        self.picked_verts.clear();
        self.picked_line = None;
        self.parallel_through_vert = None;
        self.construct_output = ConstructOutput::Cut;
        self.rotate_angle_deg = 60.0;
        self.stamp_tile.clear();
        self.stamp_edge_idx = 0;
        self.stamp_flipped = false;
        self.stamp_start_pt = None;
        self.expr_draft.clear();
        self.expr_draft_owner.clear();
        self.expr_error = None;
        self.selected_child = None;
        self.child_name_draft.clear();
        self.new_face_tile_name.clear();
        self.sketch_new_tile_mode = false;
        self.clear_sketch_draft();
        self.rename_tile_draft.clear();
        self.rename_part_draft.clear();
        self.rename_vertex_draft.clear();
        self.rename_error = None;
        self.action_error = None;
    }

    pub fn is_tile_vertex_pinned(&self, tile: &str, idx: usize) -> bool {
        self.pinned_tile_vertices
            .get(tile)
            .map_or(false, |s| s.contains(&idx))
    }

    pub fn toggle_pin_tile_vertex(&mut self, tile: &str, idx: usize) {
        let entry = self.pinned_tile_vertices.entry(tile.to_string()).or_default();
        if !entry.remove(&idx) {
            entry.insert(idx);
        }
    }

    pub fn clear_tool_progress(&mut self) {
        self.cut_start_vertex = None;
        self.picked_verts.clear();
        self.picked_line = None;
        self.parallel_through_vert = None;
        self.stamp_start_pt = None;
    }

    pub fn clear_sketch_progress(&mut self) {
        self.sketch_picked_pts.clear();
        self.sketch_picked_line = None;
        self.sketch_parallel_pt = None;
        self.sketch_ngon_start = None;
    }

    pub fn clear_sketch_draft(&mut self) {
        self.draft_tile_verts.clear();
        self.draft_aux_pts.clear();
        self.draft_guides.clear();
        self.draft_tile_dragging = None;
        self.draft_tile_error = None;
        self.clear_sketch_progress();
    }

    pub fn set_selection(&mut self, sel: BlueprintSelection) {
        self.selected_child = match &sel {
            BlueprintSelection::Face(i) => Some(*i),
            _ => None,
        };
        self.selection = sel;
    }

    /// Focus a specific partition (clearing selection & fitting the Blueprint camera).
    pub fn focus_partition(&mut self, tile: String, part: String, clear_stack: bool) {
        self.selected_tile = tile.clone();
        self.selected_partition = (tile, part.clone());
        self.rename_part_draft = part;
        self.rename_error = None;
        self.action_error = None;
        self.sketch_new_tile_mode = false;
        self.clear_sketch_draft();
        self.clear_tool_progress();
        self.stamp_tile.clear();
        self.stamp_edge_idx = 0;
        self.stamp_flipped = false;
        self.expr_draft.clear();
        self.expr_draft_owner.clear();
        self.expr_error = None;
        self.selection = BlueprintSelection::None;
        self.selected_child = None;
        self.multi_cuts.clear();
        self.multi_verts.clear();
        if clear_stack {
            self.focus_stack.clear();
            self.parent_choice_idx = 0;
        }
        self.camera.pending_fit = Some(FitRequest::Focus);
    }

    /// Ensure `selected_tile` and `selected_partition` point to valid items in `file`.
    pub fn ensure_valid_selections(
        &mut self,
        file: &File,
        tile_list: &[(String, Vec<[f64; 2]>)],
        part_list: &[(String, String)],
    ) {
        if self.selected_partition.0.is_empty()
            || !part_list
                .iter()
                .any(|(t, p)| t == &self.selected_partition.0 && p == &self.selected_partition.1)
        {
            // Prefer the pattern's root tile's default partition on initial load.
            let root_tile = file.items.iter().find_map(|i| match &i.node {
                Item::Pattern(pat) => Some(pat.root.0.node.clone()),
                _ => None,
            });
            let preferred = root_tile.and_then(|rt| {
                default_partition_for_tile(file, &rt).map(|pp| (rt, pp))
            });
            if let Some((t, p)) = preferred.or_else(|| part_list.first().cloned()) {
                self.selected_tile = t.clone();
                self.selected_partition = (t, p);
                self.camera.pending_fit = Some(FitRequest::Focus);
            }
        }
        if self.selected_tile.is_empty()
            || !tile_list.iter().any(|(n, _)| n == &self.selected_tile)
        {
            if !self.selected_partition.0.is_empty()
                && tile_list.iter().any(|(n, _)| n == &self.selected_partition.0)
            {
                self.selected_tile = self.selected_partition.0.clone();
            } else if let Some((first, _)) = tile_list.first() {
                self.selected_tile = first.clone();
            }
        }
    }
}

/// Shared 2D coordinate transform for fitting a polygon cleanly into an `egui::Rect`.
#[derive(Clone, Copy)]
pub struct CanvasView {
    pub rect: Rect,
    pub world_center: [f64; 2],
    pub scale: f64,
}

impl CanvasView {
    pub fn fit_polygon(rect: Rect, poly: &[[f64; 2]], pad_frac: f64) -> Self {
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for &[x, y] in poly {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        if !min_x.is_finite() {
            min_x = 0.0;
            min_y = 0.0;
            max_x = 1.0;
            max_y = 1.0;
        }
        let w = (max_x - min_x).max(0.25);
        let h = (max_y - min_y).max(0.25);
        let avail_w = (rect.width() as f64 * (1.0 - 2.0 * pad_frac)).max(10.0);
        let avail_h = (rect.height() as f64 * (1.0 - 2.0 * pad_frac)).max(10.0);
        let scale = (avail_w / w).min(avail_h / h);
        Self {
            rect,
            world_center: [(min_x + max_x) * 0.5, (min_y + max_y) * 0.5],
            scale,
        }
    }

    pub fn to_screen(&self, p: [f64; 2]) -> Pos2 {
        let cx = self.rect.center().x as f64;
        let cy = self.rect.center().y as f64;
        Pos2::new(
            (cx + (p[0] - self.world_center[0]) * self.scale) as f32,
            (cy + (p[1] - self.world_center[1]) * self.scale) as f32,
        )
    }

    pub fn to_world(&self, pos: Pos2) -> [f64; 2] {
        let cx = self.rect.center().x as f64;
        let cy = self.rect.center().y as f64;
        [
            self.world_center[0] + (pos.x as f64 - cx) / self.scale,
            self.world_center[1] + (pos.y as f64 - cy) / self.scale,
        ]
    }
}

/// Distinct soft pastel fills for child faces.
pub fn face_fill_color(index: u32, selected: bool, unmatched: bool) -> Color32 {
    if unmatched {
        return if selected {
            Color32::from_rgba_unmultiplied(235, 70, 70, 120)
        } else {
            Color32::from_rgba_unmultiplied(210, 60, 60, 70)
        };
    }
    const PALETTE: &[(u8, u8, u8)] = &[
        (78, 154, 241),
        (98, 198, 134),
        (236, 178, 72),
        (188, 120, 232),
        (235, 114, 146),
        (82, 196, 198),
        (228, 144, 88),
        (146, 188, 86),
    ];
    let (r, g, b) = PALETTE[(index as usize) % PALETTE.len()];
    let a = if selected { 130 } else { 58 };
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// Draw a subtle world-space coordinate grid onto the canvas.
pub fn draw_grid(painter: &egui::Painter, view: &CanvasView, step: f64) {
    let tl = view.to_world(view.rect.min);
    let br = view.to_world(view.rect.max);
    let min_x = tl[0].min(br[0]);
    let max_x = tl[0].max(br[0]);
    let min_y = tl[1].min(br[1]);
    let max_y = tl[1].max(br[1]);

    let mut x = (min_x / step).floor() * step;
    while x <= max_x {
        let p0 = view.to_screen([x, min_y]);
        let p1 = view.to_screen([x, max_y]);
        let is_axis = x.abs() < 1e-6;
        let col = if is_axis {
            Color32::from_rgba_unmultiplied(120, 135, 165, 90)
        } else {
            Color32::from_rgba_unmultiplied(90, 96, 112, 38)
        };
        painter.line_segment([p0, p1], Stroke::new(1.0, col));
        x += step;
    }
    let mut y = (min_y / step).floor() * step;
    while y <= max_y {
        let p0 = view.to_screen([min_x, y]);
        let p1 = view.to_screen([max_x, y]);
        let is_axis = y.abs() < 1e-6;
        let col = if is_axis {
            Color32::from_rgba_unmultiplied(120, 135, 165, 90)
        } else {
            Color32::from_rgba_unmultiplied(90, 96, 112, 38)
        };
        painter.line_segment([p0, p1], Stroke::new(1.0, col));
        y += step;
    }
}

/// Draw a filled and stroked simple polygon (convex or concave) using
/// ear-clipping triangulation so concave notches are never over-filled.
pub fn draw_polygon(
    painter: &egui::Painter,
    world_poly: &[[f64; 2]],
    view: &CanvasView,
    fill: Color32,
    stroke: Stroke,
) {
    if world_poly.len() < 3 {
        return;
    }
    let screen_pts: Vec<Pos2> = world_poly.iter().map(|&p| view.to_screen(p)).collect();
    if fill != Color32::TRANSPARENT {
        let (_, indices) = frac_lang::api::triangulate_polygon(world_poly);
        if indices.len() >= 3 {
            let mut mesh = egui::Mesh::default();
            mesh.vertices.reserve(screen_pts.len());
            for &pos in &screen_pts {
                mesh.colored_vertex(pos, fill);
            }
            mesh.indices.extend_from_slice(&indices);
            painter.add(egui::Shape::mesh(mesh));
        }
    }
    if stroke.width > 0.0 && stroke.color != Color32::TRANSPARENT {
        painter.add(egui::Shape::closed_line(screen_pts, stroke));
    }
}

/// Draw an orientation glyph (dot at canonical v0 + arrow towards v1 + perpendicular tick towards v2)
/// inside a transformed child polygon so orientation & reflection are immediately legible.
pub fn draw_orientation_glyph(
    painter: &egui::Painter,
    view: &CanvasView,
    xform: &[f64; 6],
    child_canonical: &[[f64; 2]],
    color: Color32,
) {
    draw_orientation_glyph_styled(painter, view, xform, child_canonical, color, None);
}

pub fn draw_orientation_glyph_styled(
    painter: &egui::Painter,
    view: &CanvasView,
    xform: &[f64; 6],
    child_canonical: &[[f64; 2]],
    color: Color32,
    halo: Option<Color32>,
) {
    if child_canonical.len() < 3 {
        return;
    }
    let convex = geom::is_convex(child_canonical);
    let (p0, p1, p2) = if convex {
        let c = geom::centroid(child_canonical);
        // Pull vertices 32% towards centroid so the glyph stays comfortably inside the face.
        let inset = |p: [f64; 2]| -> Pos2 {
            let q = [p[0] * 0.68 + c[0] * 0.32, p[1] * 0.68 + c[1] * 0.32];
            view.to_screen(geom::apply_transform(xform, q))
        };
        (inset(child_canonical[0]), inset(child_canonical[1]), inset(child_canonical[2]))
    } else {
        // For concave tiles, place the orientation arrow + chirality tick inside
        // the largest inscribed circle so it never crosses a concave notch.
        let (center, radius) = geom::pole_of_inaccessibility(child_canonical);
        if radius <= 1e-9 {
            return;
        }
        let e01 = geom::sub(child_canonical[1], child_canonical[0]);
        let l01 = (e01[0] * e01[0] + e01[1] * e01[1]).sqrt();
        if l01 <= 1e-9 {
            return;
        }
        let u01 = [e01[0] / l01, e01[1] / l01];
        let e02 = geom::sub(child_canonical[2], child_canonical[0]);
        let proj = geom::dot(e02, u01);
        let orth = [e02[0] - proj * u01[0], e02[1] - proj * u01[1]];
        let lo = (orth[0] * orth[0] + orth[1] * orth[1]).sqrt();
        let u_perp = if lo > 1e-9 {
            [orth[0] / lo, orth[1] / lo]
        } else {
            [-u01[1], u01[0]]
        };
        let q0 = [center[0] - u01[0] * (radius * 0.45), center[1] - u01[1] * (radius * 0.45)];
        let q1 = [center[0] + u01[0] * (radius * 0.55), center[1] + u01[1] * (radius * 0.55)];
        let q2 = [q0[0] + u_perp[0] * (radius * 0.45), q0[1] + u_perp[1] * (radius * 0.45)];
        (
            view.to_screen(geom::apply_transform(xform, q0)),
            view.to_screen(geom::apply_transform(xform, q1)),
            view.to_screen(geom::apply_transform(xform, q2)),
        )
    };

    // Primary orientation arrow: v0 -> v1
    let dir = p1 - p0;
    let len = dir.length();
    if len < 6.0 {
        return;
    }
    let tip = if convex { p0 + dir * 0.62 } else { p1 };
    let u = dir / len;
    let perp = Vec2::new(-u.y, u.x);
    let head_len = (len * 0.16).clamp(4.0, 9.0);
    let h1 = tip - u * head_len + perp * (head_len * 0.55);
    let h2 = tip - u * head_len - perp * (head_len * 0.55);
    let d2 = p2 - p0;
    let l2 = d2.length();
    let tick_opt = (l2 > 4.0).then(|| p0 + (d2 / l2) * (head_len * 0.85));

    if let Some(hcol) = halo {
        painter.circle_filled(p0, 4.6, hcol);
        painter.line_segment([p0, tip], Stroke::new(4.2, hcol));
        painter.line_segment([tip, h1], Stroke::new(3.8, hcol));
        painter.line_segment([tip, h2], Stroke::new(3.8, hcol));
        if let Some(tick) = tick_opt {
            painter.line_segment([p0, tick], Stroke::new(3.2, hcol));
        }
    }

    painter.circle_filled(p0, 3.0, color);
    painter.line_segment([p0, tip], Stroke::new(1.8, color));
    painter.line_segment([tip, h1], Stroke::new(1.6, color));
    painter.line_segment([tip, h2], Stroke::new(1.6, color));

    // Small chirality tick from p0 towards v2 (shows reflection flips!)
    if let Some(tick) = tick_opt {
        painter.line_segment([p0, tick], Stroke::new(1.2, color.gamma_multiply(0.75)));
    }
}

/// Render the Geometry tab.
/// In `StudioMainView::Blueprint` mode, the main CentralPanel hosts the full
/// interactive Blueprint Canvas, so this tab renders the streamlined Geometry Inspector
/// (partition/tile switcher, unified Tile Shape pinning & basis framing, selection details,
/// and numeric vertex/cut lists).
pub fn ui_geom_tab(ui: &mut egui::Ui, studio: &mut StudioState) -> Option<DocSyncOutcome> {
    let Some(file_snapshot) = studio.parsed_file.clone() else {
        ui.colored_label(Color32::LIGHT_RED, "Fix parse errors in Code tab to use visual geometry editor.");
        return None;
    };

    let tile_list = collect_tiles(&file_snapshot);
    let part_list = collect_partitions(&file_snapshot);
    studio.geom.ensure_valid_selections(&file_snapshot, &tile_list, &part_list);

    if studio.main_view == StudioMainView::Blueprint {
        return ui_geom_sidebar(ui, studio, &file_snapshot, &tile_list, &part_list);
    }

    // Compact fallback when viewing Fractal fullscreen
    ui.horizontal(|ui| {
        if ui.button("Open Blueprint Canvas").clicked() {
            studio.main_view = StudioMainView::Blueprint;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            egui::ComboBox::from_id_salt("geom_snap_combo")
                .width(66.0)
                .selected_text(studio.geom.snap.label())
                .show_ui(ui, |ui| {
                    for m in [SnapMode::Smart, SnapMode::Grid025, SnapMode::Grid010, SnapMode::Grid005, SnapMode::Off] {
                        ui.selectable_value(&mut studio.geom.snap, m, m.label());
                    }
                });
            ui.label("Snap:");
        });
    });
    ui.horizontal(|ui| {
        ui.selectable_value(&mut studio.geom.sub_mode, GeomSubMode::Partition, "Partitions");
        ui.selectable_value(&mut studio.geom.sub_mode, GeomSubMode::TileShape, "Tile Shapes");
        ui.selectable_value(&mut studio.geom.sub_mode, GeomSubMode::Rules, "Rules");
    });
    ui.separator();

    match studio.geom.sub_mode {
        GeomSubMode::Partition => ui_partition_editor(ui, studio, &file_snapshot, &tile_list, &part_list),
        GeomSubMode::TileShape => ui_tile_editor(ui, studio, &file_snapshot, &tile_list),
        GeomSubMode::Rules => super::rule_editor::ui_rules_tab(ui, studio),
    }
}

/// Streamlined Geometry Inspector shown in the right Studio panel alongside the main Blueprint Canvas.
fn ui_geom_sidebar(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    file: &File,
    tile_list: &[(String, Vec<[f64; 2]>)],
    part_list: &[(String, String)],
) -> Option<DocSyncOutcome> {
    let mut outcome: Option<DocSyncOutcome> = None;

    // 1. Active Partition selector + Rename / Duplicate / Del / + New
    ui.horizontal(|ui| {
        ui.label("Partition:");
        let cur_label = if studio.geom.selected_partition.0.is_empty() {
            "(none)".to_string()
        } else {
            format!("{}.{}", studio.geom.selected_partition.0, studio.geom.selected_partition.1)
        };
        let combo = egui::ComboBox::from_id_salt("sidebar_part_selector")
            .width(125.0)
            .selected_text(cur_label)
            .show_ui(ui, |ui| {
                for (t, p) in part_list {
                    let is_sel = studio.geom.selected_partition.0 == *t
                        && studio.geom.selected_partition.1 == *p;
                    if ui.selectable_label(is_sel, format!("{t}.{p}")).clicked() {
                        studio.geom.focus_partition(t.clone(), p.clone(), true);
                    }
                }
            });

        if !studio.geom.selected_partition.0.is_empty() {
            let cur_tile = studio.geom.selected_partition.0.clone();
            let cur_part = studio.geom.selected_partition.1.clone();
            combo.response.on_hover_text("Right-click for Rename / Duplicate / Delete").context_menu(|ui| {
                ui.label(egui::RichText::new(format!("Partition `{cur_tile}.{cur_part}`")).strong().small());
                ui.separator();
                ui_partition_rename_inline(ui, studio, &cur_tile, &cur_part, &mut outcome);
                ui.separator();
                if ui.button("Duplicate Partition").clicked() {
                    let mut created = None;
                    outcome = studio.mutate_ast(true, |f| {
                        created = duplicate_partition(f, &cur_tile, &cur_part);
                        created.is_some()
                    });
                    if let Some(np) = created {
                        studio.geom.focus_partition(cur_tile.clone(), np, false);
                    }
                    ui.close_menu();
                }
                if ui.button(egui::RichText::new("Delete Partition").color(Color32::from_rgb(245, 120, 110))).clicked() {
                    if let Some(o) = run_delete_partition(studio, &cur_tile, &cur_part) {
                        outcome = Some(o);
                    }
                    ui.close_menu();
                }
            });

            ui.menu_button("Rename", |ui| {
                ui_partition_rename_inline(ui, studio, &cur_tile, &cur_part, &mut outcome);
            });
            if ui.small_button("Del").on_hover_text("Delete partition (Ctrl+Z undoable)").clicked() {
                if let Some(o) = run_delete_partition(studio, &cur_tile, &cur_part) {
                    outcome = Some(o);
                }
            }
        }

        ui.menu_button("+ New", |ui| {
            ui.horizontal(|ui| {
                ui.label("Name:");
                ui.add(egui::TextEdit::singleline(&mut studio.geom.new_part_name).desired_width(85.0).hint_text("split2"));
            });
            for (tname, _) in tile_list {
                if ui.button(format!("Create on `{tname}`")).clicked() {
                    let pname = if studio.geom.new_part_name.trim().is_empty() {
                        next_unique_partition_name(part_list, tname)
                    } else {
                        sanitize_ident(&studio.geom.new_part_name)
                    };
                    let tc = tname.clone();
                    let pc = pname.clone();
                    outcome = studio.mutate_ast(true, |f| {
                        f.items.push(Spanned::new(
                            Item::Partition(PartitionDecl {
                                tile: TileRef(Spanned::new(tc.clone(), DUMMY_SPAN)),
                                tile_is_class: false,
                                name: PartitionRef(Spanned::new(pc.clone(), DUMMY_SPAN)),
                                vertices: Vec::new(),
                                guides: Vec::new(),
                                cuts: Vec::new(),
                                child_names: Vec::new(),
                                peels: Vec::new(),
                            }),
                            DUMMY_SPAN,
                        ));
                        true
                    });
                    studio.geom.focus_partition(tname.clone(), pname, true);
                    studio.geom.new_part_name.clear();
                    ui.close_menu();
                }
            }
        });
    });

    // 2. Tile Shape bar (unified — no separate tab!)
    let active_tile = if !studio.geom.selected_partition.0.is_empty() {
        studio.geom.selected_partition.0.clone()
    } else {
        studio.geom.selected_tile.clone()
    };
    ui.horizontal(|ui| {
        ui.label("Tile:");
        let tile_combo = egui::ComboBox::from_id_salt("sidebar_tile_selector")
            .width(105.0)
            .selected_text(&active_tile)
            .show_ui(ui, |ui| {
                for (tname, _) in tile_list {
                    let lbl = if has_rule_for_tile(file, tname) {
                        tname.clone()
                    } else {
                        format!("{tname} (leaf)")
                    };
                    if ui.selectable_label(active_tile == *tname, lbl).clicked() {
                        if let Some(pp) = default_partition_for_tile(file, tname) {
                            studio.geom.focus_partition(tname.clone(), pp, true);
                        } else {
                            studio.geom.selected_tile = tname.clone();
                        }
                    }
                }
            });
        if !active_tile.is_empty() {
            let ct = active_tile.clone();
            tile_combo.response.on_hover_text("Right-click for Rename / Duplicate / Delete").context_menu(|ui| {
                ui.label(egui::RichText::new(format!("Tile `{ct}`")).strong().small());
                ui.separator();
                ui_tile_rename_inline(ui, studio, &ct, &mut outcome);
                ui.separator();
                if ui.button("Duplicate Tile").clicked() {
                    let mut created = None;
                    outcome = studio.mutate_ast(true, |f| {
                        created = duplicate_tile(f, &ct);
                        created.is_some()
                    });
                    if let Some(nt) = created {
                        studio.geom.focus_partition(nt, "split".to_string(), true);
                    }
                    ui.close_menu();
                }
                if ui.button(egui::RichText::new("Delete Tile").color(Color32::from_rgb(245, 120, 110))).clicked() {
                    if let Some(o) = run_delete_tile(studio, &ct) {
                        outcome = Some(o);
                    }
                    ui.close_menu();
                }
            });
        }
        ui.toggle_value(&mut studio.geom.edit_tile_shape, "Edit Shape (T)")
            .on_hover_text("Unlock canonical corners v0..vN right on the Blueprint Canvas while cuts stay live");
        ui.menu_button("+ Tile", |ui| {
            if ui
                .button("Sketch Polygon on Canvas...")
                .on_hover_text("Open a blank grid to click vertices and draw a custom tile polygon")
                .clicked()
            {
                studio.geom.sketch_new_tile_mode = true;
                studio.geom.clear_sketch_draft();
                studio.geom.camera.initialized = false;
                ui.close_menu();
            }
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Name:");
                ui.add(egui::TextEdit::singleline(&mut studio.geom.new_tile_name).desired_width(85.0).hint_text("hex"));
            });
            if ui.button("Circle (Disk)").clicked() {
                let base = if studio.geom.new_tile_name.trim().is_empty() {
                    "disk".to_string()
                } else {
                    sanitize_ident(&studio.geom.new_tile_name)
                };
                let unique = next_unique_tile_name(tile_list, &base);
                let u_clone = unique.clone();
                outcome = studio.mutate_ast(true, |f| {
                    add_circle_tile_with_default_partition(f, &u_clone, [0.5, 0.5], 0.5);
                    true
                });
                studio.geom.focus_partition(unique, "split".to_string(), true);
                studio.geom.new_tile_name.clear();
                ui.close_menu();
            }
            ui.separator();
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
                    studio.geom.focus_partition(unique, "split".to_string(), true);
                    studio.geom.new_tile_name.clear();
                    ui.close_menu();
                }
            }
        });
    });

    if let Some(ref err) = studio.geom.action_error {
        ui.colored_label(Color32::LIGHT_RED, egui::RichText::new(err).small());
    }

    let sel_key = studio.geom.selected_partition.clone();
    let Some(part_decl) = find_partition(file, &sel_key.0, &sel_key.1) else {
        ui.label("No partition selected.");
        return outcome;
    };
    let Some((_, parent_poly)) = tile_list.iter().find(|(n, _)| n == &sel_key.0) else {
        return outcome;
    };
    let preview = preview_partition(part_decl, parent_poly, tile_list);

    // Build vertex lookup for selection details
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

    // Status line + symmetry badge
    ui.horizontal_wrapped(|ui| {
        if let Some(err) = &preview.error {
            ui.colored_label(Color32::from_rgb(240, 185, 70), egui::RichText::new(err).small());
        } else {
            ui.colored_label(
                Color32::from_rgb(100, 210, 130),
                egui::RichText::new(format!("{} children matched", preview.faces.len())).small(),
            );
        }
        if let Some(nf) = &studio.normalized {
            if let Some(nt) = nf.tiles.get(&sel_key.0) {
                ui.label(
                    egui::RichText::new(format!("· {:?} ({})", nt.symmetry, nt.group_perm.len()))
                        .small()
                        .weak()
                        .monospace(),
                );
            }
        }
    });

    ui.separator();

    // 3. Tile Shape Mode panel (Pinning + Basis Framing + Canonical Coordinates)
    if studio.geom.edit_tile_shape {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(format!("Tile Shape: `{}`", sel_key.0)).strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("+ Vertex").clicked() {
                        let last = parent_poly.last().copied().unwrap_or([0.0, 0.0]);
                        let first = parent_poly.first().copied().unwrap_or([1.0, 0.0]);
                        let mid = [(last[0] + first[0]) * 0.5, (last[1] + first[1]) * 0.5];
                        let tname = sel_key.0.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(td) = find_tile_mut(f, &tname) {
                                td.canonical.push(Spanned::new(Point { x: round4(mid[0]), y: round4(mid[1]) }, DUMMY_SPAN));
                                td.sides.node = td.canonical.len() as u32;
                                return true;
                            }
                            false
                        });
                    }
                });
            });

            // Basis Framing tools (Idea 3)
            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("Align v0-v1 -> X")
                    .on_hover_text("Translate v0 to (0,0) and rotate/scale v1 to (1,0), transforming all partition cuts in lockstep")
                    .clicked()
                {
                    let tn = sel_key.0.clone();
                    outcome = studio.mutate_ast(true, |f| align_tile_edge_to_unit_x(f, &tn, 0));
                    studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                }
                if ui
                    .small_button("Normalize [0,1]")
                    .on_hover_text("Fit canonical polygon uniformly into [0,1]×[0,1], keeping all partitions intact")
                    .clicked()
                {
                    let tn = sel_key.0.clone();
                    outcome = studio.mutate_ast(true, |f| normalize_tile_to_unit_box(f, &tn));
                    studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                }
            });

            let mut edit_v: Option<(usize, f64, f64)> = None;
            let mut remove_v: Option<usize> = None;
            for (i, &[mut x, mut y]) in parent_poly.iter().enumerate() {
                let pinned = studio.geom.is_tile_vertex_pinned(&sel_key.0, i);
                let is_sel = studio.geom.selection == BlueprintSelection::CanonicalVertex(i);
                ui.horizontal(|ui| {
                    if ui.selectable_label(is_sel, egui::RichText::new(format!("v{i}")).monospace()).clicked() {
                        studio.geom.set_selection(BlueprintSelection::CanonicalVertex(i));
                    }
                    let pin_lbl = if pinned { "Pin" } else { "Free" };
                    if ui.small_button(pin_lbl).on_hover_text("Pin / unpin vertex (P)").clicked() {
                        studio.geom.toggle_pin_tile_vertex(&sel_key.0, i);
                    }
                    let cx = ui.add_enabled(!pinned, egui::DragValue::new(&mut x).speed(0.01).fixed_decimals(4)).changed();
                    let cy = ui.add_enabled(!pinned, egui::DragValue::new(&mut y).speed(0.01).fixed_decimals(4)).changed();
                    if cx || cy {
                        edit_v = Some((i, x, y));
                    }
                    if parent_poly.len() > 3 && ui.small_button("×").clicked() {
                        remove_v = Some(i);
                    }
                });
            }
            if let Some((i, x, y)) = edit_v {
                let tn = sel_key.0.clone();
                let tracked = capture_edge_vertex_params(file, &tn, parent_poly);
                outcome = studio.mutate_ast(true, |f| {
                    apply_tile_corner_move(f, &tn, i, [x, y], &tracked)
                });
            }
            if let Some(i) = remove_v {
                let tn = sel_key.0.clone();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(td) = find_tile_mut(f, &tn) {
                        if td.canonical.len() > 3 && i < td.canonical.len() {
                            td.canonical.remove(i);
                            td.sides.node = td.canonical.len() as u32;
                            return true;
                        }
                    }
                    false
                });
            }
        });
        ui.add_space(4.0);
    }

    // 4. Unified Selection Inspector (Cut / Vertex / Canonical Corner / Child Face)
    match studio.geom.selection.clone() {
        BlueprintSelection::Cut(cut_idx) => {
            if let Some(cut) = part_decl.cuts.get(cut_idx) {
                let from_name = cut.node.from.0.node.clone();
                let to_name = cut.node.to.0.node.clone();
                let pa = all_verts.iter().find(|(n, _, _)| n == &from_name).map(|(_, p, _)| *p);
                let pb = all_verts.iter().find(|(n, _, _)| n == &to_name).map(|(_, p, _)| *p);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("Cut #{cut_idx}: `{from_name} -- {to_name}`")).strong());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Del").on_hover_text("Delete cut (Delete)").clicked() {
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
                        });
                    });
                    if let (Some(a), Some(b)) = (pa, pb) {
                        let len = geom::dist(a, b);
                        let deg = (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees();
                        ui.monospace(egui::RichText::new(format!("len = {len:.4}   angle = {deg:.1}°")).small());
                    }
                    ui.horizontal(|ui| {
                        ui.label("Split into");
                        ui.add(egui::DragValue::new(&mut studio.geom.split_cut_n).range(2..=12));
                        if ui.small_button("Split").clicked() {
                            let key = sel_key.clone();
                            let poly = parent_poly.to_vec();
                            let n = studio.geom.split_cut_n;
                            outcome = studio.mutate_ast(true, |f| {
                                split_cut_into_n(f, &key.0, &key.1, cut_idx, &poly, n as usize)
                            });
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Nudge Perp:");
                        for &(lbl, step) in &[("-0.05", -0.05), ("-0.01", -0.01), ("+0.01", 0.01), ("+0.05", 0.05)] {
                            if ui.small_button(lbl).clicked() {
                                let key = sel_key.clone();
                                let poly = parent_poly.to_vec();
                                outcome = studio.mutate_ast(true, |f| {
                                    nudge_cut_perpendicular(f, &key.0, &key.1, cut_idx, &poly, step)
                                });
                            }
                        }
                    });
                    // Curved cut editor: Straight vs Circular Arc bulge (auto-generates watertight CoonsQuad/CurvedTri warps!)
                    let mut bulge = match cut.node.curve {
                        EdgeCurve::Arc { bulge, .. } => bulge,
                        _ => 0.0,
                    };
                    let is_arc = matches!(cut.node.curve, EdgeCurve::Arc { bulge, .. } if bulge.abs() > 1e-6);
                    ui.horizontal_wrapped(|ui| {
                        ui.label("Curve:");
                        if ui.selectable_label(!is_arc, "Straight").clicked() && is_arc {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    if let Some(c) = p.cuts.get_mut(cut_idx) {
                                        c.node.curve = EdgeCurve::Line;
                                        return true;
                                    }
                                }
                                false
                            });
                        }
                        if ui.selectable_label(is_arc, "Arc").clicked() && !is_arc {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    if let Some(c) = p.cuts.get_mut(cut_idx) {
                                        c.node.curve = EdgeCurve::Arc { bulge: 0.25, bulge_expr: None };
                                        return true;
                                    }
                                }
                                false
                            });
                        }
                        if ui
                            .add(
                                egui::DragValue::new(&mut bulge)
                                    .speed(0.01)
                                    .range(-1.5..=1.5)
                                    .fixed_decimals(3)
                                    .prefix("bulge "),
                            )
                            .changed()
                        {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    if let Some(c) = p.cuts.get_mut(cut_idx) {
                                        c.node.curve = if bulge.abs() < 1e-6 {
                                            EdgeCurve::Line
                                        } else {
                                            EdgeCurve::Arc { bulge, bulge_expr: None }
                                        };
                                        return true;
                                    }
                                }
                                false
                            });
                        }
                    });
                    if ui.small_button("Convert to Guide Line").clicked() {
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            convert_cut_to_guide(f, &key.0, &key.1, cut_idx)
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                    }
                });
            }
        }
        BlueprintSelection::Guide(guide_idx) => {
            if let Some(guide) = part_decl.guides.get(guide_idx) {
                let from_name = guide.node.from.0.node.clone();
                let to_name = guide.node.to.0.node.clone();
                let pa = all_verts.iter().find(|(n, _, _)| n == &from_name).map(|(_, p, _)| *p);
                let pb = all_verts.iter().find(|(n, _, _)| n == &to_name).map(|(_, p, _)| *p);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("Guide #{guide_idx}: `{from_name} -- {to_name}`"))
                                .strong()
                                .color(Color32::from_rgb(165, 215, 255)),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Del").on_hover_text("Delete guide line (Delete)").clicked() {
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
                        });
                    });
                    if let (Some(a), Some(b)) = (pa, pb) {
                        let len = geom::dist(a, b);
                        let deg = (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees();
                        ui.monospace(egui::RichText::new(format!("len = {len:.4}   angle = {deg:.1}°")).small());
                    }
                    if ui
                        .small_button("Convert to Cut")
                        .on_hover_text("Promote this construction line into a face-splitting cut")
                        .clicked()
                    {
                        let key = sel_key.clone();
                        let poly = parent_poly.to_vec();
                        outcome = studio.mutate_ast(true, |f| {
                            convert_guide_to_cut(f, &key.0, &key.1, &poly, guide_idx)
                        });
                        studio.geom.set_selection(BlueprintSelection::None);
                    }
                });
            }
        }
        BlueprintSelection::PartVertex(vname) => {
            if let Some((idx, pv)) = part_decl
                .vertices
                .iter()
                .enumerate()
                .find(|(_, v)| v.node.name.0.node == vname)
            {
                let mut x = pv.node.pos.node.x;
                let mut y = pv.node.pos.node.y;
                let vkind = pv.node.kind;
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let klbl = match vkind {
                            VertexKind::Edge => "Edge",
                            VertexKind::Interior => "Interior",
                            VertexKind::Aux => "Aux",
                        };
                        ui.label(egui::RichText::new(format!("{klbl} Vertex `{vname}`")).strong());
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button("Del").clicked() {
                                let key = sel_key.clone();
                                let vn = vname.clone();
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
                            }
                        });
                    });
                    ui.horizontal(|ui| {
                        ui.label("Pos:");
                        let cx = ui.add(egui::DragValue::new(&mut x).speed(0.01).fixed_decimals(4)).changed();
                        let cy = ui.add(egui::DragValue::new(&mut y).speed(0.01).fixed_decimals(4)).changed();
                        if cx || cy {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    if let Some(v) = p.vertices.get_mut(idx) {
                                        v.node.pos.node.x = round4(x);
                                        v.node.pos.node.y = round4(y);
                                        v.node.expr = None;
                                        return true;
                                    }
                                }
                                false
                            });
                        }
                    });

                    // Symbolic geometry expression editor (e.g. `lerp(v0, v1, 1 / phi)`, `foot(v2, v0 -- v1)`, `parent.a`)
                    let owner_key = format!("{}.{}.{vname}", sel_key.0, sel_key.1);
                    if studio.geom.expr_draft_owner != owner_key {
                        studio.geom.expr_draft_owner = owner_key;
                        studio.geom.expr_error = None;
                        studio.geom.expr_draft = match &pv.node.expr {
                            Some(e) => fmt_geom_point(e),
                            None => format!("({}, {})", round4(x), round4(y)),
                        };
                    }
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Expr:").small());
                        let r = ui.add(
                            egui::TextEdit::singleline(&mut studio.geom.expr_draft)
                                .font(egui::TextStyle::Monospace)
                                .desired_width(155.0)
                                .hint_text("lerp(v0, v1, 1 / phi)"),
                        );
                        if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || ui.small_button("Set").clicked()
                        {
                            match parse_geom_point_str(&studio.geom.expr_draft) {
                                Ok(gp) => {
                                    studio.geom.expr_error = None;
                                    let key = sel_key.clone();
                                    outcome = studio.mutate_ast(true, |f| {
                                        if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                            if let Some(v) = p.vertices.get_mut(idx) {
                                                v.node.expr = Some(gp);
                                                return true;
                                            }
                                        }
                                        false
                                    });
                                }
                                Err(e) => {
                                    studio.geom.expr_error = Some(e);
                                }
                            }
                        }
                    });
                    if let Some(ref err) = studio.geom.expr_error {
                        ui.colored_label(Color32::LIGHT_RED, egui::RichText::new(err).small());
                    }
                    if pv.node.expr.is_some() {
                        if ui.small_button("Bake to literal (x, y)").clicked() {
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                    if let Some(v) = p.vertices.get_mut(idx) {
                                        v.node.expr = None;
                                        return true;
                                    }
                                }
                                false
                            });
                            studio.geom.expr_draft_owner.clear();
                        }
                    }
                    if vkind == VertexKind::Edge {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(egui::RichText::new("Ratio:").small());
                            for &(lbl, r) in &[("1/4", 0.25), ("1/3", 1.0 / 3.0), ("1-1/φ", 0.38196601125), ("1/2", 0.5), ("1/φ", 0.61803398875), ("2/3", 2.0 / 3.0), ("3/4", 0.75)] {
                                if ui.small_button(lbl).clicked() {
                                    let key = sel_key.clone();
                                    let poly = parent_poly.to_vec();
                                    let vn = vname.clone();
                                    outcome = studio.mutate_ast(true, |f| {
                                        snap_edge_vertex_to_ratio(f, &key.0, &key.1, &vn, &poly, r)
                                    });
                                }
                            }
                        });
                    }
                });
            }
        }
        BlueprintSelection::CanonicalVertex(vi) => {
            if let Some(&[mut x, mut y]) = parent_poly.get(vi) {
                let pinned = studio.geom.is_tile_vertex_pinned(&sel_key.0, vi);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("Canonical Corner `v{vi}`")).strong());
                        if ui.small_button(if pinned { "Unpin (P)" } else { "Pin (P)" }).clicked() {
                            studio.geom.toggle_pin_tile_vertex(&sel_key.0, vi);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Pos:");
                        let cx = ui.add_enabled(!pinned, egui::DragValue::new(&mut x).speed(0.01).fixed_decimals(4)).changed();
                        let cy = ui.add_enabled(!pinned, egui::DragValue::new(&mut y).speed(0.01).fixed_decimals(4)).changed();
                        if cx || cy {
                            let tn = sel_key.0.clone();
                            let tracked = capture_edge_vertex_params(file, &tn, parent_poly);
                            outcome = studio.mutate_ast(true, |f| {
                                apply_tile_corner_move(f, &tn, vi, [x, y], &tracked)
                            });
                        }
                    });
                    ui.horizontal_wrapped(|ui| {
                        if vi > 0 && ui.small_button("Set as v0").clicked() {
                            let tn = sel_key.0.clone();
                            outcome = studio.mutate_ast(true, |f| rotate_tile_v0(f, &tn, vi));
                        }
                        if ui.small_button(format!("Align v{vi}-v{} -> X", (vi + 1) % parent_poly.len())).clicked() {
                            let tn = sel_key.0.clone();
                            outcome = studio.mutate_ast(true, |f| align_tile_edge_to_unit_x(f, &tn, vi));
                            studio.geom.camera.pending_fit = Some(FitRequest::Focus);
                        }
                    });
                });
            }
        }
        BlueprintSelection::Face(cidx) => {
            if let Some(face) = preview.faces.iter().find(|f| f.index == cidx) {
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new(format!("Child #{cidx}")).strong());
                        if let Some(ref mt) = face.matched_tile {
                            if default_partition_for_tile(file, mt).is_some() {
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if ui.small_button("Step Into").clicked() {
                                        let tile_map: HashMap<&str, &[[f64; 2]]> = tile_list
                                            .iter()
                                            .map(|(n, p)| (n.as_str(), p.as_slice()))
                                            .collect();
                                        let now = ui.input(|i| i.time);
                                        super::blueprint_canvas::step_down_into_face(
                                            studio, file, &tile_map, &sel_key, face, now,
                                        );
                                    }
                                });
                            }
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Name:");
                        let r = ui.add(
                            egui::TextEdit::singleline(&mut studio.geom.child_name_draft)
                                .desired_width(95.0)
                                .hint_text("optional"),
                        );
                        if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || ui.small_button("Apply").clicked()
                        {
                            let cleaned = sanitize_ident(&studio.geom.child_name_draft);
                            let new_name = if cleaned.is_empty() { None } else { Some(cleaned) };
                            let key = sel_key.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                update_child_binding(f, &key.0, &key.1, cidx, Some(new_name), None)
                            });
                        }
                    });

                    let cur_tile = face.matched_tile.clone().unwrap_or_else(|| "(unmatched)".into());
                    let same_arity: Vec<&String> = tile_list
                        .iter()
                        .filter(|(_, poly)| poly.len() == face.polygon.len())
                        .map(|(n, _)| n)
                        .collect();
                    ui.horizontal(|ui| {
                        ui.label("Tile type:");
                        egui::ComboBox::from_id_salt("sidebar_child_tile_override")
                            .selected_text(&cur_tile)
                            .show_ui(ui, |ui| {
                                if ui.selectable_label(false, "(auto)").clicked() {
                                    let key = sel_key.clone();
                                    outcome = studio.mutate_ast(true, |f| {
                                        update_child_binding(f, &key.0, &key.1, cidx, None, Some(None))
                                    });
                                }
                                for tname in same_arity {
                                    if ui.selectable_label(cur_tile == *tname, tname).clicked() {
                                        let key = sel_key.clone();
                                        let tn = tname.clone();
                                        outcome = studio.mutate_ast(true, |f| {
                                            update_child_binding(f, &key.0, &key.1, cidx, None, Some(Some(tn)))
                                        });
                                    }
                                }
                            });
                    });

                    let default_hint = next_unique_tile_name(tile_list, default_name_for_sides(face.polygon.len()));
                    if face.matched_tile.is_none() {
                        ui.colored_label(
                            Color32::from_rgb(245, 130, 115),
                            egui::RichText::new(format!("No existing tile matches this {}-gon.", face.polygon.len())).small(),
                        );
                    }
                    ui.horizontal(|ui| {
                        ui.label("New tile:");
                        let r = ui.add(
                            egui::TextEdit::singleline(&mut studio.geom.new_face_tile_name)
                                .desired_width(85.0)
                                .hint_text(&default_hint),
                        );
                        let lbl = if face.matched_tile.is_none() { "+ Create Tile" } else { "+ Split New Tile" };
                        if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || ui.small_button(lbl).clicked()
                        {
                            let req_name = studio.geom.new_face_tile_name.clone();
                            let key = sel_key.clone();
                            let poly_clone = face.polygon.clone();
                            let mut created = None;
                            outcome = studio.mutate_ast(true, |f| {
                                created = create_tile_from_face(f, &key.0, &key.1, cidx, &poly_clone, &req_name);
                                created.is_some()
                            });
                            if let Some(tname) = created {
                                studio.geom.selected_tile = tname;
                                studio.geom.new_face_tile_name.clear();
                            }
                        }
                    });
                });
            }
        }
        BlueprintSelection::None => {
            ui.label(
                egui::RichText::new("Click a vertex, cut, or child face on the Blueprint Canvas to inspect & edit.")
                    .small()
                    .weak(),
            );
        }
    }

    // 4b. Visual Warps & Infinite Peel Inspector (Root Warp, Watertight Child Interior Warps, Infinite Peels)
    ui.add_space(6.0);
    ui.separator();
    let has_warps_or_peels = file.items.iter().any(|i| match &i.node {
        Item::Pattern(p) => p.warp.is_some(),
        Item::Partition(p) => !p.peels.is_empty(),
        _ => false,
    });
    egui::CollapsingHeader::new(egui::RichText::new("Warps & Infinite Peel").strong())
        .default_open(has_warps_or_peels)
        .show(ui, |ui| {
            if let Some(o) = super::warp_ui::ui_warps_and_peels_inspector(
                ui,
                studio,
                file,
                tile_list,
                &sel_key.0,
                &sel_key.1,
                &preview,
            ) {
                outcome = Some(o);
            }
        });

    // 4c. Unified Rule, Alignment & Shading Inspector (synced with Blueprint focus & selected faces)
    ui.add_space(6.0);
    ui.separator();
    egui::CollapsingHeader::new(egui::RichText::new("Rules & Shading").strong())
        .default_open(true)
        .show(ui, |ui| {
            if let Some(o) = super::rule_editor::ui_rule_inspector_for_partition(
                ui,
                studio,
                file,
                part_list,
                &sel_key.0,
                &sel_key.1,
                &preview,
            ) {
                outcome = Some(o);
            }
        });

    // 5. Ruler & Compass Symbolic Constructions
    ui.add_space(4.0);
    egui::CollapsingHeader::new("Ruler & Compass Constructions")
        .default_open(false)
        .show(ui, |ui| {
            let n_edges = parent_poly.len();
            if n_edges >= 3 {
                let ei = studio.geom.edge_split_idx % n_edges;
                let edge_lbl = format!("v{ei} -- v{}", (ei + 1) % n_edges);
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Edge:").small());
                    egui::ComboBox::from_id_salt("rc_edge_select")
                        .width(80.0)
                        .selected_text(&edge_lbl)
                        .show_ui(ui, |ui| {
                            for k in 0..n_edges {
                                let lbl = format!("v{k} -- v{}", (k + 1) % n_edges);
                                ui.selectable_value(&mut studio.geom.edge_split_idx, k, lbl);
                            }
                        });
                    ui.add(
                        egui::TextEdit::singleline(&mut studio.geom.edge_split_expr)
                            .font(egui::TextStyle::Monospace)
                            .desired_width(82.0)
                            .hint_text("1 / phi"),
                    );
                    if ui
                        .small_button("+ Pt")
                        .on_hover_text("Add symbolic edge point `lerp(v_i, v_{i+1}, expr)`")
                        .clicked()
                    {
                        match parse_geom_scalar_str(&studio.geom.edge_split_expr) {
                            Ok(sc) => {
                                studio.geom.expr_error = None;
                                let key = sel_key.clone();
                                let poly = parent_poly.to_vec();
                                outcome = studio.mutate_ast(true, |f| {
                                    super::constructions::add_edge_point_expr(f, &key.0, &key.1, &poly, ei, sc)
                                        .is_some()
                                });
                            }
                            Err(e) => studio.geom.expr_error = Some(e),
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Divide edge into").small());
                    ui.add(egui::DragValue::new(&mut studio.geom.edge_divide_n).range(2..=12));
                    if ui.small_button("Divide").clicked() {
                        let key = sel_key.clone();
                        let poly = parent_poly.to_vec();
                        let n = studio.geom.edge_divide_n as usize;
                        outcome = studio.mutate_ast(true, |f| {
                            super::constructions::divide_boundary_edge(f, &key.0, &key.1, &poly, ei, n)
                        });
                    }
                });
            }

            // Intersect 2 cuts when 2 cuts are selected (primary + Shift+Click)
            let mut sel_cuts: Vec<usize> = studio.geom.multi_cuts.iter().copied().collect();
            if let BlueprintSelection::Cut(ci) = studio.geom.selection {
                if !sel_cuts.contains(&ci) {
                    sel_cuts.push(ci);
                }
            }
            if sel_cuts.len() >= 2 {
                let c1 = sel_cuts[0];
                let c2 = sel_cuts[1];
                if ui
                    .small_button(format!("+ Intersect Cuts #{c1} & #{c2}"))
                    .on_hover_text("Emits exact symbolic `interior x = intersect(a -- b, c -- d)`")
                    .clicked()
                {
                    let key = sel_key.clone();
                    outcome = studio.mutate_ast(true, |f| {
                        super::constructions::construct_cut_intersection(f, &key.0, &key.1, c1, c2)
                            .is_some()
                    });
                }
            } else {
                ui.label(
                    egui::RichText::new("Tip: Shift+Click 2 cuts to intersect, or use Perp / Stamp on the toolbar.")
                        .small()
                        .weak(),
                );
            }
        });

    // 6. Collapsible Vertices, Guides & Cuts list (click to select, right-click for actions)
    ui.add_space(4.0);
    egui::CollapsingHeader::new(format!(
        "Vertices ({}), Guides ({}) & Cuts ({})",
        part_decl.vertices.len(),
        part_decl.guides.len(),
        part_decl.cuts.len()
    ))
        .default_open(false)
        .show(ui, |ui| {
            let mut edit_vertex: Option<(usize, f64, f64)> = None;
            let mut del_vertex: Option<String> = None;
            for (idx, pv) in part_decl.vertices.iter().enumerate() {
                let mut x = pv.node.pos.node.x;
                let mut y = pv.node.pos.node.y;
                let vname = pv.node.name.0.node.clone();
                let tag = match pv.node.kind {
                    VertexKind::Edge => "E",
                    VertexKind::Interior => "I",
                    VertexKind::Aux => "A",
                };
                let is_sel = studio.geom.selection == BlueprintSelection::PartVertex(vname.clone());
                ui.horizontal(|ui| {
                    if ui.selectable_label(is_sel, egui::RichText::new(format!("[{tag}] {vname}")).monospace()).clicked() {
                        studio.geom.set_selection(BlueprintSelection::PartVertex(vname.clone()));
                    }
                    let cx = ui.add(egui::DragValue::new(&mut x).speed(0.01).fixed_decimals(3)).changed();
                    let cy = ui.add(egui::DragValue::new(&mut y).speed(0.01).fixed_decimals(3)).changed();
                    if cx || cy {
                        edit_vertex = Some((idx, x, y));
                    }
                    if ui.small_button("×").clicked() {
                        del_vertex = Some(vname);
                    }
                });
            }
            if let Some((idx, x, y)) = edit_vertex {
                let key = sel_key.clone();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                        if let Some(v) = p.vertices.get_mut(idx) {
                            v.node.pos.node.x = round4(x);
                            v.node.pos.node.y = round4(y);
                            return true;
                        }
                    }
                    false
                });
            }
            if let Some(vname) = del_vertex {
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
            }

            let mut del_guide: Option<usize> = None;
            let mut promote_guide: Option<usize> = None;
            for (i, g) in part_decl.guides.iter().enumerate() {
                let is_sel = studio.geom.selection == BlueprintSelection::Guide(i);
                ui.horizontal(|ui| {
                    let r = ui.selectable_label(
                        is_sel,
                        egui::RichText::new(format!("guide {} -- {}", g.node.from.0.node, g.node.to.0.node))
                            .monospace()
                            .color(Color32::from_rgb(160, 210, 255)),
                    );
                    if r.clicked() {
                        studio.geom.set_selection(BlueprintSelection::Guide(i));
                    }
                    if ui.small_button("-> Cut").on_hover_text("Promote guide line to face-splitting cut").clicked() {
                        promote_guide = Some(i);
                    }
                    if ui.small_button("×").clicked() {
                        del_guide = Some(i);
                    }
                });
            }
            if let Some(gi) = promote_guide {
                let key = sel_key.clone();
                let poly = parent_poly.to_vec();
                outcome = studio.mutate_ast(true, |f| convert_guide_to_cut(f, &key.0, &key.1, &poly, gi));
            }
            if let Some(gi) = del_guide {
                let key = sel_key.clone();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                        if gi < p.guides.len() {
                            p.guides.remove(gi);
                            return true;
                        }
                    }
                    false
                });
            }

            let mut del_cut: Option<usize> = None;
            let mut demote_cut: Option<usize> = None;
            let mut split_cut: Option<usize> = None;
            for (i, cut) in part_decl.cuts.iter().enumerate() {
                let is_sel = studio.geom.selection == BlueprintSelection::Cut(i);
                ui.horizontal(|ui| {
                    let r = ui.selectable_label(
                        is_sel,
                        egui::RichText::new(format!("cut {} -- {}", cut.node.from.0.node, cut.node.to.0.node)).monospace(),
                    );
                    if r.clicked() {
                        studio.geom.set_selection(BlueprintSelection::Cut(i));
                    }
                    r.context_menu(|ui| {
                        if ui.button("Insert Midpoint").clicked() {
                            split_cut = Some(i);
                            ui.close_menu();
                        }
                        if ui.button("Convert to Guide Line").clicked() {
                            demote_cut = Some(i);
                            ui.close_menu();
                        }
                        if ui.button(egui::RichText::new("Delete Cut").color(Color32::from_rgb(245, 120, 110))).clicked() {
                            del_cut = Some(i);
                            ui.close_menu();
                        }
                    });
                    if ui.small_button("×").clicked() {
                        del_cut = Some(i);
                    }
                });
            }
            if let Some(ci) = split_cut {
                let key = sel_key.clone();
                let poly = parent_poly.to_vec();
                outcome = studio.mutate_ast(true, |f| split_cut_midpoint(f, &key.0, &key.1, ci, &poly));
            }
            if let Some(ci) = demote_cut {
                let key = sel_key.clone();
                outcome = studio.mutate_ast(true, |f| convert_cut_to_guide(f, &key.0, &key.1, ci));
            }
            if let Some(ci) = del_cut {
                let key = sel_key.clone();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                        if ci < p.cuts.len() {
                            p.cuts.remove(ci);
                            return true;
                        }
                    }
                    false
                });
            }
        });

    // 6. Keybinds quick reference
    ui.add_space(4.0);
    egui::CollapsingHeader::new("Blueprint Keybinds")
        .default_open(false)
        .show(ui, |ui| {
            for (k, desc) in [
                ("Tab / 1–9", "Cycle child faces"),
                ("Enter / ↓", "Step down into selected child"),
                ("Backspace / ↑", "Step up to parent partition"),
                (", / .", "Switch partition (Shift: cycle parent)"),
                ("[ / ]", "Child context depth (Shift: parent depth)"),
                ("T", "Toggle Edit Tile Shape mode"),
                ("C", "Toggle In-Place vs Canonical coordinate frame"),
                ("G", "Toggle construction emit mode (Cut / Guide)"),
                ("P", "Pin / unpin selected tile corner"),
                ("F / Shift+F", "Fit focus tile / fit full context"),
                ("Delete", "Delete selected cut, guide, or vertex"),
            ] {
                ui.horizontal(|ui| {
                    ui.monospace(egui::RichText::new(k).small().strong());
                    ui.label(egui::RichText::new(desc).small().weak());
                });
            }
        });

    outcome
}

// ── Partition Canvas ──────────────────────────────────────────────────────────

fn ui_partition_editor(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    file: &File,
    tile_list: &[(String, Vec<[f64; 2]>)],
    part_list: &[(String, String)],
) -> Option<DocSyncOutcome> {
    let mut outcome: Option<DocSyncOutcome> = None;

    // Partition selector + Rename + Delete + "+ New" (with right-click context menu on selector)
    ui.horizontal(|ui| {
        let cur_label = if studio.geom.selected_partition.0.is_empty() {
            "(none)".to_string()
        } else {
            format!("{}.{}", studio.geom.selected_partition.0, studio.geom.selected_partition.1)
        };
        let combo_resp = egui::ComboBox::from_id_salt("part_selector")
            .width(135.0)
            .selected_text(cur_label)
            .show_ui(ui, |ui| {
                for (t, p) in part_list {
                    let label = format!("{t}.{p}");
                    if ui
                        .selectable_label(
                            studio.geom.selected_partition.0 == *t && studio.geom.selected_partition.1 == *p,
                            label,
                        )
                        .clicked()
                    {
                        studio.geom.selected_partition = (t.clone(), p.clone());
                        studio.geom.cut_start_vertex = None;
                        studio.geom.selected_child = None;
                        studio.geom.rename_part_draft = p.clone();
                        studio.geom.rename_error = None;
                        studio.geom.action_error = None;
                    }
                }
            });

        if !studio.geom.selected_partition.0.is_empty() {
            let cur_tile = studio.geom.selected_partition.0.clone();
            let cur_part = studio.geom.selected_partition.1.clone();

            combo_resp.response.on_hover_text("Right-click for Rename / Duplicate / Delete").context_menu(|ui| {
                ui.label(egui::RichText::new(format!("Partition `{cur_tile}.{cur_part}`")).strong().small());
                ui.separator();
                ui_partition_rename_inline(ui, studio, &cur_tile, &cur_part, &mut outcome);
                ui.separator();
                if ui.button("Duplicate Partition").clicked() {
                    let mut created: Option<String> = None;
                    outcome = studio.mutate_ast(true, |f| {
                        created = duplicate_partition(f, &cur_tile, &cur_part);
                        created.is_some()
                    });
                    if let Some(new_p) = created {
                        studio.geom.selected_partition = (cur_tile.clone(), new_p.clone());
                        studio.geom.rename_part_draft = new_p;
                        studio.geom.action_error = None;
                    }
                    ui.close_menu();
                }
                let count_for_tile = part_list.iter().filter(|(t, _)| t == &cur_tile).count();
                let del_label = if count_for_tile <= 1 {
                    "Delete Partition (last for tile)"
                } else {
                    "Delete Partition"
                };
                if ui.button(egui::RichText::new(del_label).color(Color32::from_rgb(245, 120, 110))).clicked() {
                    if let Some(o) = run_delete_partition(studio, &cur_tile, &cur_part) {
                        outcome = Some(o);
                    }
                    ui.close_menu();
                }
            });

            ui.menu_button("Rename", |ui| {
                ui_partition_rename_inline(ui, studio, &cur_tile, &cur_part, &mut outcome);
            });

            if ui
                .small_button("Del")
                .on_hover_text(format!("Delete partition `{cur_tile}.{cur_part}` (undoable with Ctrl+Z)"))
                .clicked()
            {
                if let Some(o) = run_delete_partition(studio, &cur_tile, &cur_part) {
                    outcome = Some(o);
                }
            }
        }

        ui.menu_button("+ New", |ui| {
            ui.label("New partition on tile:");
            ui.horizontal(|ui| {
                ui.label("Name:");
                ui.add(egui::TextEdit::singleline(&mut studio.geom.new_part_name).desired_width(90.0).hint_text("split2"));
            });
            for (tname, _) in tile_list {
                if ui.button(format!("Create on `{tname}`")).clicked() {
                    let pname = if studio.geom.new_part_name.trim().is_empty() {
                        next_unique_partition_name(part_list, tname)
                    } else {
                        sanitize_ident(&studio.geom.new_part_name)
                    };
                    let t_clone = tname.clone();
                    let p_clone = pname.clone();
                    outcome = studio.mutate_ast(true, |f| {
                        f.items.push(Spanned::new(
                            Item::Partition(PartitionDecl {
                                tile: TileRef(Spanned::new(t_clone.clone(), DUMMY_SPAN)),
                                tile_is_class: false,
                                name: PartitionRef(Spanned::new(p_clone.clone(), DUMMY_SPAN)),
                                vertices: Vec::new(),
                                guides: Vec::new(),
                                cuts: Vec::new(),
                                child_names: Vec::new(),
                                peels: Vec::new(),
                            }),
                            DUMMY_SPAN,
                        ));
                        true
                    });
                    studio.geom.selected_partition = (tname.clone(), pname);
                    studio.geom.new_part_name.clear();
                    studio.geom.action_error = None;
                    ui.close_menu();
                }
            }
        });
    });

    if let Some(ref err) = studio.geom.action_error {
        ui.colored_label(Color32::LIGHT_RED, egui::RichText::new(err).small());
    }

    // Tool palette
    ui.horizontal_wrapped(|ui| {
        for (tool, label, hint) in [
            (PartitionTool::Select, "Select", "Drag vertices, drag cuts perpendicularly, click a face, or right-click for menu"),
            (PartitionTool::AddEdgePt, "+ Edge Pt", "Click on any parent boundary edge to add an edge vertex"),
            (PartitionTool::AddInteriorPt, "+ Interior", "Click inside the tile to add an interior vertex"),
            (PartitionTool::DrawCut, "Draw Cut", "Click two vertices to connect them with a cut"),
            (PartitionTool::Erase, "Erase", "Click a cut or named vertex to delete it"),
        ] {
            let resp = ui.selectable_value(&mut studio.geom.tool, tool, label).on_hover_text(hint);
            if resp.clicked() {
                studio.geom.cut_start_vertex = None;
            }
        }
    });

    let sel_key = studio.geom.selected_partition.clone();
    let Some(part_decl) = find_partition(file, &sel_key.0, &sel_key.1) else {
        ui.label("No partition selected. Use '+ New' to create one.");
        return outcome;
    };
    let Some((_, parent_poly)) = tile_list.iter().find(|(n, _)| n == &sel_key.0) else {
        ui.colored_label(Color32::LIGHT_RED, format!("Parent tile '{}' not found.", sel_key.0));
        return outcome;
    };

    // Live topology preview (tolerates incomplete cuts / unmatched faces!)
    let preview = preview_partition(part_decl, parent_poly, tile_list);

    // Status pill (+ quick action when any face is unmatched)
    let first_unmatched = preview
        .faces
        .iter()
        .find(|f| f.matched_tile.is_none())
        .map(|f| (f.index, f.polygon.clone()));
    ui.horizontal_wrapped(|ui| {
        if let Some(err) = &preview.error {
            ui.colored_label(Color32::from_rgb(240, 185, 70), egui::RichText::new(err).small());
        } else {
            ui.colored_label(
                Color32::from_rgb(100, 210, 130),
                egui::RichText::new(format!("{} children matched", preview.faces.len())).small(),
            );
        }
        if let Some((u_idx, ref u_poly)) = first_unmatched {
            if studio.geom.selected_child != Some(u_idx) {
                if ui
                    .small_button(format!("+ Tile from Face #{u_idx}"))
                    .on_hover_text("Create a new tile shape matching this unmatched polygon")
                    .clicked()
                {
                    let key = sel_key.clone();
                    let poly_clone = u_poly.clone();
                    let mut created: Option<String> = None;
                    outcome = studio.mutate_ast(true, |f| {
                        created = create_tile_from_face(f, &key.0, &key.1, u_idx, &poly_clone, "");
                        created.is_some()
                    });
                    if let Some(tname) = created {
                        studio.geom.selected_child = Some(u_idx);
                        studio.geom.selected_tile = tname;
                    }
                }
            }
        }
    });

    // Interactive 2D Partition Canvas
    let canvas_h = 270.0f32.min(ui.available_width().max(200.0));
    let (resp, painter) = ui.allocate_painter(
        Vec2::new(ui.available_width(), canvas_h),
        egui::Sense::click_and_drag(),
    );
    let rect = resp.rect;
    painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(18, 20, 26));
    painter.rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0, Color32::from_gray(55)), egui::StrokeKind::Inside);

    let view = CanvasView::fit_polygon(rect, parent_poly, 0.14);
    draw_grid(&painter, &view, 0.25);

    // Build lookup of all vertices (canonical v0.. + named edge/interior).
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

    // 1. Draw detected child faces + labels + orientation glyphs
    for face in &preview.faces {
        let selected = studio.geom.selected_child == Some(face.index);
        let fill = face_fill_color(face.index, selected, face.matched_tile.is_none());
        let stroke = if selected {
            Stroke::new(2.0, Color32::from_rgb(120, 230, 255))
        } else {
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(220, 225, 240, 80))
        };
        draw_polygon(&painter, &face.polygon, &view, fill, stroke);

        if let (Some(xf), Some(tname)) = (face.similarity_transform, face.matched_tile.as_deref()) {
            if let Some((_, child_canon)) = tile_list.iter().find(|(n, _)| n == tname) {
                draw_orientation_glyph(&painter, &view, &xf, child_canon, Color32::from_rgba_unmultiplied(255, 255, 255, 175));
            }
        }

        let center = view.to_screen(geom::interior_point(&face.polygon));
        let label = match (&face.name, &face.matched_tile) {
            (Some(nm), Some(t)) => format!("{}: {nm}\n({t})", face.index),
            (Some(nm), None) => format!("{}: {nm}\n(?)", face.index),
            (None, Some(t)) => format!("{}\n({t})", face.index),
            (None, None) => format!("{}\n(unmatched)", face.index),
        };
        painter.text(
            center,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::monospace(10.5),
            Color32::from_rgb(235, 240, 250),
        );
    }

    // 2. Draw parent boundary outline
    let parent_pts: Vec<Pos2> = parent_poly.iter().map(|&p| view.to_screen(p)).collect();
    for i in 0..parent_pts.len() {
        painter.line_segment(
            [parent_pts[i], parent_pts[(i + 1) % parent_pts.len()]],
            Stroke::new(2.0, Color32::from_rgb(160, 185, 225)),
        );
    }

    // 3. Draw cut segments (with hover / active perpendicular-drag highlight)
    let hover_pos = resp.hover_pos();
    let hovered_vertex = hover_pos.and_then(|hp| find_nearest_vertex(&all_verts, &view, hp, 11.0));
    let hovered_cut = if hovered_vertex.is_none() {
        hover_pos.and_then(|hp| find_nearest_cut(part_decl, &all_verts, &view, hp, 9.0))
    } else {
        None
    };

    for (ci, cut) in part_decl.cuts.iter().enumerate() {
        let a = all_verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node);
        let b = all_verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node);
        if let (Some((_, pa, ka)), Some((_, pb, kb))) = (a, b) {
            let sa = view.to_screen(*pa);
            let sb = view.to_screen(*pb);
            let is_dragging_this = studio.geom.dragging_cut.as_ref().map_or(false, |d| d.cut_idx == ci);
            let is_hover_this = hovered_cut == Some(ci);
            let movable = ka.is_some() && kb.is_some();
            let (col, width) = if studio.geom.tool == PartitionTool::Erase {
                (
                    Color32::from_rgb(255, 130, 110),
                    if is_hover_this { 3.4 } else { 2.2 },
                )
            } else if is_dragging_this || (is_hover_this && studio.geom.tool == PartitionTool::Select) {
                (
                    if movable { Color32::from_rgb(120, 235, 255) } else { Color32::from_rgb(255, 210, 130) },
                    3.2,
                )
            } else {
                (Color32::from_rgb(255, 220, 115), 2.2)
            };
            painter.line_segment([sa, sb], Stroke::new(width, col));

            // Show subtle perpendicular slide-grip ticks at cut midpoint when hovering/dragging a movable cut.
            if movable
                && (is_dragging_this || (is_hover_this && studio.geom.tool == PartitionTool::Select))
            {
                let d = sb - sa;
                let len = d.length();
                if len > 16.0 {
                    let mid = (sa + sb.to_vec2()) * 0.5;
                    let perp = Vec2::new(-d.y / len, d.x / len);
                    let tick_col = Color32::from_rgba_unmultiplied(120, 235, 255, 220);
                    painter.line_segment([mid - perp * 7.0, mid + perp * 7.0], Stroke::new(1.6, tick_col));
                    painter.circle_filled(mid, 3.0, tick_col);
                }
            }
        }
    }

    // 4. Draw vertices (canonical = blue, edge = green, interior = amber)

    for (name, wp, kind) in &all_verts {
        let sp = view.to_screen(*wp);
        let is_hover = hovered_vertex.as_deref() == Some(name.as_str());
        let is_cut_start = studio.geom.cut_start_vertex.as_deref() == Some(name.as_str());
        let base_col = match kind {
            None => Color32::from_rgb(110, 170, 255),
            Some(VertexKind::Edge) => Color32::from_rgb(90, 220, 140),
            Some(VertexKind::Interior) => Color32::from_rgb(250, 185, 75),
            Some(VertexKind::Aux) => Color32::from_rgb(205, 130, 255),
        };
        let radius = if is_hover || is_cut_start { 6.5 } else { 4.8 };
        painter.circle_filled(sp, radius, base_col);
        if is_cut_start {
            painter.circle_stroke(sp, 9.5, Stroke::new(2.0, Color32::WHITE));
        } else if is_hover {
            painter.circle_stroke(sp, 8.0, Stroke::new(1.5, Color32::WHITE));
        }
        painter.text(
            sp + Vec2::new(7.0, -7.0),
            egui::Align2::LEFT_BOTTOM,
            name,
            egui::FontId::monospace(10.0),
            Color32::from_gray(225),
        );
    }

    // 5. Tool hover previews & pointer interactions
    if let Some(hp) = hover_pos {
        match studio.geom.tool {
            PartitionTool::AddEdgePt => {
                let w = view.to_world(hp);
                if let Some(snapped) = project_onto_boundary(w, parent_poly, studio.geom.snap) {
                    let sp = view.to_screen(snapped);
                    painter.circle_stroke(sp, 7.0, Stroke::new(2.0, Color32::from_rgb(90, 240, 150)));
                }
            }
            PartitionTool::AddInteriorPt => {
                let w = snap_point(view.to_world(hp), studio.geom.snap);
                let sp = view.to_screen(w);
                painter.circle_stroke(sp, 7.0, Stroke::new(2.0, Color32::from_rgb(255, 200, 90)));
            }
            PartitionTool::DrawCut => {
                if let Some(start_name) = &studio.geom.cut_start_vertex {
                    if let Some((_, pa, _)) = all_verts.iter().find(|(n, _, _)| n == start_name) {
                        let end_pos = hovered_vertex
                            .as_ref()
                            .and_then(|hn| all_verts.iter().find(|(n, _, _)| n == hn))
                            .map(|(_, pb, _)| view.to_screen(*pb))
                            .unwrap_or(hp);
                        painter.line_segment(
                            [view.to_screen(*pa), end_pos],
                            Stroke::new(2.0, Color32::from_rgba_unmultiplied(255, 235, 130, 200)),
                        );
                    }
                }
            }
            _ => {}
        }
    }

    // Pointer interaction logic (left-button only so right-click always opens context menu cleanly)
    match studio.geom.tool {
        PartitionTool::Select => {
            if resp.drag_started_by(egui::PointerButton::Primary) {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if let Some(vname) = find_nearest_named_vertex(&all_verts, &view, pos, 12.0) {
                        studio.push_undo_snapshot();
                        studio.geom.dragging_part_vertex = Some(vname);
                        studio.geom.dragging_cut = None;
                    } else if let Some(cut_idx) = find_nearest_cut(part_decl, &all_verts, &view, pos, 10.0) {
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
                                        drag_start_world: view.to_world(pos),
                                    });
                                }
                            }
                        }
                    }
                }
            }
            if resp.dragged_by(egui::PointerButton::Primary) {
                if let (Some(vname), Some(pos)) = (studio.geom.dragging_part_vertex.clone(), resp.interact_pointer_pos()) {
                    let kind = all_verts.iter().find(|(n, _, _)| n == &vname).and_then(|(_, _, k)| *k);
                    let world = view.to_world(pos);
                    let new_pt = match kind {
                        Some(VertexKind::Edge) => project_onto_boundary(world, parent_poly, studio.geom.snap)
                            .unwrap_or_else(|| snap_point(world, studio.geom.snap)),
                        Some(VertexKind::Interior) | Some(VertexKind::Aux) => snap_point(world, studio.geom.snap),
                        None => world,
                    };
                    let key = sel_key.clone();
                    outcome = studio.mutate_ast(false, |f| {
                        if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                            if let Some(pv) = p.vertices.iter_mut().find(|v| v.node.name.0.node == vname) {
                                pv.node.pos.node.x = round4(new_pt[0]);
                                pv.node.pos.node.y = round4(new_pt[1]);
                                return true;
                            }
                        }
                        false
                    });
                } else if let (Some(cdrag), Some(pos)) = (studio.geom.dragging_cut.clone(), resp.interact_pointer_pos()) {
                    let cur_world = view.to_world(pos);
                    let delta = [
                        cur_world[0] - cdrag.drag_start_world[0],
                        cur_world[1] - cdrag.drag_start_world[1],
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
                                        changed = true;
                                    } else if pv.node.name.0.node == cdrag.to_name {
                                        pv.node.pos.node.x = round4(new_to[0]);
                                        pv.node.pos.node.y = round4(new_to[1]);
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
                studio.geom.dragging_part_vertex = None;
                studio.geom.dragging_cut = None;
            }
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let wp = view.to_world(pos);
                    let hit = preview.faces.iter().find(|f| point_in_poly_2d(wp, &f.polygon));
                    if let Some(face) = hit {
                        if studio.geom.selected_child != Some(face.index) {
                            studio.geom.new_face_tile_name.clear();
                        }
                        studio.geom.selected_child = Some(face.index);
                        studio.geom.child_name_draft = face.name.clone().unwrap_or_default();
                    } else {
                        studio.geom.selected_child = None;
                    }
                }
            }
        }
        PartitionTool::AddEdgePt => {
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let w = view.to_world(pos);
                    if let Some(snapped) = project_onto_boundary(w, parent_poly, studio.geom.snap) {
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
                }
            }
        }
        PartitionTool::AddInteriorPt => {
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    let w = snap_point(view.to_world(pos), studio.geom.snap);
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
        PartitionTool::DrawCut => {
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if let Some(vname) = find_nearest_vertex(&all_verts, &view, pos, 14.0) {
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
                                                    curve: EdgeCurve::Line,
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
        PartitionTool::Erase => {
            if resp.clicked() {
                if let Some(pos) = resp.interact_pointer_pos() {
                    if let Some(vname) = find_nearest_named_vertex(&all_verts, &view, pos, 12.0) {
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                                p.vertices.retain(|v| v.node.name.0.node != vname);
                                p.cuts.retain(|c| c.node.from.0.node != vname && c.node.to.0.node != vname);
                                return true;
                            }
                            false
                        });
                    } else if let Some(cut_idx) = find_nearest_cut(part_decl, &all_verts, &view, pos, 10.0) {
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
                    }
                }
            }
        }
        _ => {}
    }

    // Capture hit target on right-click and show Partition Canvas context menu
    if resp.secondary_clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            studio.geom.rename_error = None;
            if let Some(vname) = find_nearest_vertex(&all_verts, &view, pos, 12.0) {
                let kind = all_verts.iter().find(|(n, _, _)| n == &vname).and_then(|(_, _, k)| *k);
                studio.geom.rename_vertex_draft = vname.clone();
                studio.geom.part_context_target = Some(PartitionContextTarget::Vertex { name: vname, kind });
            } else if let Some(cut_idx) = find_nearest_cut(part_decl, &all_verts, &view, pos, 10.0) {
                if let Some(cut) = part_decl.cuts.get(cut_idx) {
                    studio.geom.part_context_target = Some(PartitionContextTarget::Cut {
                        cut_idx,
                        from: cut.node.from.0.node.clone(),
                        to: cut.node.to.0.node.clone(),
                    });
                }
            } else {
                let wp = view.to_world(pos);
                let near_edge = dist_to_boundary_px(pos, parent_poly, &view) <= 14.0;
                if let Some(face) = preview.faces.iter().find(|f| point_in_poly_2d(wp, &f.polygon)) {
                    studio.geom.selected_child = Some(face.index);
                    studio.geom.child_name_draft = face.name.clone().unwrap_or_default();
                    studio.geom.part_context_target = Some(PartitionContextTarget::Face {
                        index: face.index,
                        polygon: face.polygon.clone(),
                        name: face.name.clone(),
                        matched_tile: face.matched_tile.clone(),
                    });
                } else {
                    studio.geom.part_context_target = Some(PartitionContextTarget::Empty {
                        world_pos: wp,
                        near_edge,
                        edge_idx: None,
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
                        studio.geom.tool = PartitionTool::DrawCut;
                        studio.geom.cut_start_vertex = Some(name.clone());
                        ui.close_menu();
                    }

                    if kind.is_some() {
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
                                    Some(Ok(_)) => {
                                        studio.geom.rename_error = None;
                                        outcome = maybe_out;
                                        ui.close_menu();
                                    }
                                    Some(Err(e)) => {
                                        studio.geom.rename_error = Some(e);
                                    }
                                    None => {}
                                }
                            }
                        });
                        if let Some(ref err) = studio.geom.rename_error {
                            ui.colored_label(Color32::LIGHT_RED, egui::RichText::new(err).small());
                        }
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

                    if kind.is_some() {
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
                                    return true;
                                }
                                false
                            });
                            ui.close_menu();
                        }
                    }
                }
                PartitionContextTarget::Cut { cut_idx, from, to } => {
                    ui.label(egui::RichText::new(format!("Cut `{from} -- {to}`")).strong().small());
                    ui.separator();
                    if ui.button("Insert Midpoint Vertex").clicked() {
                        let key = sel_key.clone();
                        let poly = parent_poly.to_vec();
                        outcome = studio.mutate_ast(true, |f| {
                            split_cut_midpoint(f, &key.0, &key.1, cut_idx, &poly)
                        });
                        ui.close_menu();
                    }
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
                        let mut created: Option<String> = None;
                        outcome = studio.mutate_ast(true, |f| {
                            created = create_tile_from_face(f, &key.0, &key.1, index, &poly_clone, "");
                            created.is_some()
                        });
                        if let Some(tname) = created {
                            studio.geom.selected_tile = tname;
                        }
                        ui.close_menu();
                    }

                    if let Some(ref tname) = matched_tile {
                        ui.separator();
                        if ui.button(format!("Edit Tile Shape `{tname}`")).clicked() {
                            studio.geom.selected_tile = tname.clone();
                            studio.geom.sub_mode = GeomSubMode::TileShape;
                            ui.close_menu();
                        }
                        if ui.button(format!("Edit Rule for `{tname}`")).clicked() {
                            studio.rules.selected_rule_tile = tname.clone();
                            studio.geom.sub_mode = GeomSubMode::Rules;
                            ui.close_menu();
                        }
                    }
                }
                PartitionContextTarget::Guide { .. } => {}
                PartitionContextTarget::Empty { world_pos, near_edge, .. } => {
                    ui.label(
                        egui::RichText::new(format!("Partition `{}.{}`", sel_key.0, sel_key.1))
                            .strong()
                            .small(),
                    );
                    ui.separator();
                    if near_edge {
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
                        let w = snap_point(world_pos, studio.geom.snap);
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
                    ui.separator();
                    ui.menu_button("Tool", |ui| {
                        for (t, lbl) in [
                            (PartitionTool::Select, "Select"),
                            (PartitionTool::AddEdgePt, "+ Edge Pt"),
                            (PartitionTool::AddInteriorPt, "+ Interior"),
                            (PartitionTool::DrawCut, "Draw Cut"),
                            (PartitionTool::Erase, "Erase"),
                        ] {
                            if ui.selectable_label(studio.geom.tool == t, lbl).clicked() {
                                studio.geom.tool = t;
                                studio.geom.cut_start_vertex = None;
                                ui.close_menu();
                            }
                        }
                    });
                    ui.menu_button("Snap", |ui| {
                        for m in [SnapMode::Smart, SnapMode::Grid025, SnapMode::Grid010, SnapMode::Grid005, SnapMode::Off] {
                            if ui.selectable_label(studio.geom.snap == m, m.label()).clicked() {
                                studio.geom.snap = m;
                                ui.close_menu();
                            }
                        }
                    });
                    ui.separator();
                    if ui.button("Duplicate Partition").clicked() {
                        let cur_tile = sel_key.0.clone();
                        let cur_part = sel_key.1.clone();
                        let mut created: Option<String> = None;
                        outcome = studio.mutate_ast(true, |f| {
                            created = duplicate_partition(f, &cur_tile, &cur_part);
                            created.is_some()
                        });
                        if let Some(new_p) = created {
                            studio.geom.selected_partition = (cur_tile, new_p);
                        }
                        ui.close_menu();
                    }
                    if ui
                        .button(egui::RichText::new("Delete Partition").color(Color32::from_rgb(245, 120, 110)))
                        .clicked()
                    {
                        let cur_tile = sel_key.0.clone();
                        let cur_part = sel_key.1.clone();
                        if let Some(o) = run_delete_partition(studio, &cur_tile, &cur_part) {
                            outcome = Some(o);
                        }
                        ui.close_menu();
                    }
                }
            }
        }
    });

    // Selected Child Face editor (name + tile override)
    if let Some(cidx) = studio.geom.selected_child {
        if let Some(face) = preview.faces.iter().find(|f| f.index == cidx) {
            ui.add_space(4.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(egui::RichText::new(format!("Child {cidx}")).strong());
                ui.horizontal(|ui| {
                    ui.label("Name:");
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut studio.geom.child_name_draft)
                            .desired_width(105.0)
                            .hint_text("optional"),
                    );
                    if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || ui.small_button("Apply").clicked()
                    {
                        let cleaned = sanitize_ident(&studio.geom.child_name_draft);
                        let new_name = if cleaned.is_empty() { None } else { Some(cleaned) };
                        let key = sel_key.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            update_child_binding(f, &key.0, &key.1, cidx, Some(new_name), None)
                        });
                    }
                });

                let cur_tile = face.matched_tile.clone().unwrap_or_else(|| "(unmatched)".into());
                let same_arity: Vec<&String> = tile_list
                    .iter()
                    .filter(|(_, poly)| poly.len() == face.polygon.len())
                    .map(|(n, _)| n)
                    .collect();
                ui.horizontal(|ui| {
                    ui.label("Tile type:");
                    egui::ComboBox::from_id_salt("child_tile_override")
                        .selected_text(&cur_tile)
                        .show_ui(ui, |ui| {
                            if ui.selectable_label(false, "(auto)").clicked() {
                                let key = sel_key.clone();
                                outcome = studio.mutate_ast(true, |f| {
                                    update_child_binding(f, &key.0, &key.1, cidx, None, Some(None))
                                });
                            }
                            for tname in same_arity {
                                if ui.selectable_label(cur_tile == *tname, tname).clicked() {
                                    let key = sel_key.clone();
                                    let tn = tname.clone();
                                    outcome = studio.mutate_ast(true, |f| {
                                        update_child_binding(f, &key.0, &key.1, cidx, None, Some(Some(tn)))
                                    });
                                }
                            }
                        });
                });

                ui.add_space(4.0);
                let default_hint = next_unique_tile_name(tile_list, default_name_for_sides(face.polygon.len()));
                if face.matched_tile.is_none() {
                    ui.colored_label(
                        Color32::from_rgb(245, 130, 115),
                        egui::RichText::new(format!(
                            "No existing tile matches this {}-gon.",
                            face.polygon.len()
                        ))
                        .small(),
                    );
                }
                ui.horizontal(|ui| {
                    ui.label("New tile:");
                    let r = ui.add(
                        egui::TextEdit::singleline(&mut studio.geom.new_face_tile_name)
                            .desired_width(95.0)
                            .hint_text(&default_hint),
                    );
                    let btn_label = if face.matched_tile.is_none() {
                        "+ Create Tile Shape"
                    } else {
                        "+ Split as New Tile"
                    };
                    let tip = if face.matched_tile.is_none() {
                        "Creates a normalized tile + default partition from this face"
                    } else {
                        "Create a distinct tile type whose canonical vertices match this child's exact shape (even though it affinely matches an existing tile)"
                    };
                    let trigger = (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || ui.button(btn_label).on_hover_text(tip).clicked();
                    if trigger {
                        let req_name = studio.geom.new_face_tile_name.clone();
                        let key = sel_key.clone();
                        let poly_clone = face.polygon.clone();
                        let mut created: Option<String> = None;
                        outcome = studio.mutate_ast(true, |f| {
                            created = create_tile_from_face(
                                f, &key.0, &key.1, cidx, &poly_clone, &req_name,
                            );
                            created.is_some()
                        });
                        if let Some(tname) = created {
                            studio.geom.selected_tile = tname;
                            studio.geom.new_face_tile_name.clear();
                        }
                    }
                });
            });
        }
    }

    // Collapsible numeric vertex & cut lists
    ui.add_space(4.0);
    egui::CollapsingHeader::new(format!("Vertices ({}) & Cuts ({})", part_decl.vertices.len(), part_decl.cuts.len()))
        .default_open(false)
        .show(ui, |ui| {
            let mut edit_vertex: Option<(usize, f64, f64)> = None;
            let mut del_vertex: Option<String> = None;
            let mut snap_vertex: Option<(String, f64)> = None;
            for (idx, pv) in part_decl.vertices.iter().enumerate() {
                let mut x = pv.node.pos.node.x;
                let mut y = pv.node.pos.node.y;
                let vname = pv.node.name.0.node.clone();
                let vkind = pv.node.kind;
                let tag = match vkind {
                    VertexKind::Edge => "E",
                    VertexKind::Interior => "I",
                    VertexKind::Aux => "A",
                };
                ui.horizontal(|ui| {
                    let lbl_resp = ui
                        .add(egui::Label::new(egui::RichText::new(format!("[{tag}] {vname}")).monospace()).sense(egui::Sense::click()));
                    lbl_resp.context_menu(|ui| {
                        ui.label(egui::RichText::new(format!("Vertex `{vname}`")).strong().small());
                        ui.separator();
                        if vkind == VertexKind::Edge {
                            for &(rlbl, r) in &[("Snap 1/3", 1.0 / 3.0), ("Snap 1/2", 0.5), ("Snap 1/φ", 0.6180339887498949), ("Snap 2/3", 2.0 / 3.0)] {
                                if ui.button(rlbl).clicked() {
                                    snap_vertex = Some((vname.clone(), r));
                                    ui.close_menu();
                                }
                            }
                            ui.separator();
                        }
                        if ui.button(egui::RichText::new("Delete Vertex").color(Color32::from_rgb(245, 120, 110))).clicked() {
                            del_vertex = Some(vname.clone());
                            ui.close_menu();
                        }
                    });
                    let cx = ui.add(egui::DragValue::new(&mut x).speed(0.01).fixed_decimals(3)).changed();
                    let cy = ui.add(egui::DragValue::new(&mut y).speed(0.01).fixed_decimals(3)).changed();
                    if cx || cy {
                        edit_vertex = Some((idx, x, y));
                    }
                    if ui.small_button("×").clicked() {
                        del_vertex = Some(vname);
                    }
                });
            }
            if let Some((vname, ratio)) = snap_vertex {
                let key = sel_key.clone();
                let poly = parent_poly.to_vec();
                outcome = studio.mutate_ast(true, |f| {
                    snap_edge_vertex_to_ratio(f, &key.0, &key.1, &vname, &poly, ratio)
                });
            }
            if let Some((idx, x, y)) = edit_vertex {
                let key = sel_key.clone();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                        if let Some(v) = p.vertices.get_mut(idx) {
                            v.node.pos.node.x = round4(x);
                            v.node.pos.node.y = round4(y);
                            return true;
                        }
                    }
                    false
                });
            }
            if let Some(vname) = del_vertex {
                let key = sel_key.clone();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                        p.vertices.retain(|v| v.node.name.0.node != vname);
                        p.cuts.retain(|c| c.node.from.0.node != vname && c.node.to.0.node != vname);
                        return true;
                    }
                    false
                });
            }

            let mut del_cut: Option<usize> = None;
            let mut split_cut: Option<usize> = None;
            for (i, cut) in part_decl.cuts.iter().enumerate() {
                ui.horizontal(|ui| {
                    let lbl_resp = ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!("cut {} -- {}", cut.node.from.0.node, cut.node.to.0.node)).monospace(),
                        )
                        .sense(egui::Sense::click()),
                    );
                    lbl_resp.context_menu(|ui| {
                        if ui.button("Insert Midpoint Vertex").clicked() {
                            split_cut = Some(i);
                            ui.close_menu();
                        }
                        if ui.button(egui::RichText::new("Delete Cut").color(Color32::from_rgb(245, 120, 110))).clicked() {
                            del_cut = Some(i);
                            ui.close_menu();
                        }
                    });
                    if ui.small_button("×").clicked() {
                        del_cut = Some(i);
                    }
                });
            }
            if let Some(ci) = split_cut {
                let key = sel_key.clone();
                let poly = parent_poly.to_vec();
                outcome = studio.mutate_ast(true, |f| split_cut_midpoint(f, &key.0, &key.1, ci, &poly));
            }
            if let Some(ci) = del_cut {
                let key = sel_key.clone();
                outcome = studio.mutate_ast(true, |f| {
                    if let Some(p) = find_partition_mut(f, &key.0, &key.1) {
                        if ci < p.cuts.len() {
                            p.cuts.remove(ci);
                            return true;
                        }
                    }
                    false
                });
            }
        });

    outcome
}

pub(crate) fn ui_partition_rename_inline(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    cur_tile: &str,
    cur_part: &str,
    outcome: &mut Option<DocSyncOutcome>,
) {
    if studio.geom.rename_part_draft.is_empty() {
        studio.geom.rename_part_draft = cur_part.to_string();
    }
    ui.label(format!("Rename `{cur_tile}.{cur_part}`:"));
    let mut do_apply = false;
    ui.horizontal(|ui| {
        let r = ui.add(
            egui::TextEdit::singleline(&mut studio.geom.rename_part_draft)
                .desired_width(110.0)
                .hint_text(cur_part),
        );
        if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
            || ui.button("Apply").clicked()
        {
            do_apply = true;
        }
    });
    if let Some(ref err) = studio.geom.rename_error {
        ui.colored_label(Color32::LIGHT_RED, egui::RichText::new(err).small());
    }
    if do_apply {
        let req = studio.geom.rename_part_draft.clone();
        let ct = cur_tile.to_string();
        let cp = cur_part.to_string();
        let mut result: Option<Result<String, String>> = None;
        let maybe_out = studio.mutate_ast(true, |f| {
            let r = rename_partition(f, &ct, &cp, &req);
            let ok = r.is_ok();
            result = Some(r);
            ok
        });
        match result {
            Some(Ok(new_name)) => {
                studio.geom.selected_partition = (ct, new_name.clone());
                studio.geom.rename_part_draft = new_name;
                studio.geom.rename_error = None;
                *outcome = maybe_out;
                ui.close_menu();
            }
            Some(Err(e)) => {
                studio.geom.rename_error = Some(e);
            }
            None => {}
        }
    }
}

// ── Tile Shape Canvas ─────────────────────────────────────────────────────────

fn ui_tile_editor(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    file: &File,
    tile_list: &[(String, Vec<[f64; 2]>)],
) -> Option<DocSyncOutcome> {
    let mut outcome: Option<DocSyncOutcome> = None;

    ui.horizontal(|ui| {
        let combo_resp = egui::ComboBox::from_id_salt("tile_selector")
            .width(120.0)
            .selected_text(&studio.geom.selected_tile)
            .show_ui(ui, |ui| {
                for (name, _) in tile_list {
                    if ui.selectable_label(studio.geom.selected_tile == *name, name).clicked() {
                        studio.geom.selected_tile = name.clone();
                        studio.geom.rename_tile_draft = name.clone();
                        studio.geom.rename_error = None;
                        studio.geom.action_error = None;
                    }
                }
            });

        if !studio.geom.selected_tile.is_empty() {
            let cur_tile = studio.geom.selected_tile.clone();

            combo_resp.response.on_hover_text("Right-click for Rename / Duplicate / Delete").context_menu(|ui| {
                ui.label(egui::RichText::new(format!("Tile `{cur_tile}`")).strong().small());
                ui.separator();
                ui_tile_rename_inline(ui, studio, &cur_tile, &mut outcome);
                ui.separator();
                if ui.button("Duplicate Tile").clicked() {
                    let mut created: Option<String> = None;
                    outcome = studio.mutate_ast(true, |f| {
                        created = duplicate_tile(f, &cur_tile);
                        created.is_some()
                    });
                    if let Some(new_t) = created {
                        studio.geom.selected_tile = new_t.clone();
                        studio.geom.rename_tile_draft = new_t;
                        studio.geom.action_error = None;
                    }
                    ui.close_menu();
                }
                if ui.button(egui::RichText::new("Delete Tile").color(Color32::from_rgb(245, 120, 110))).clicked() {
                    if let Some(o) = run_delete_tile(studio, &cur_tile) {
                        outcome = Some(o);
                    }
                    ui.close_menu();
                }
            });

            ui.menu_button("Rename", |ui| {
                ui_tile_rename_inline(ui, studio, &cur_tile, &mut outcome);
            });

            if ui
                .small_button("Del")
                .on_hover_text(format!("Delete tile `{cur_tile}` and its partitions/rules (undoable with Ctrl+Z)"))
                .clicked()
            {
                if let Some(o) = run_delete_tile(studio, &cur_tile) {
                    outcome = Some(o);
                }
            }
        }

        ui.menu_button("+ New", |ui| {
            ui.horizontal(|ui| {
                ui.label("Name:");
                ui.add(egui::TextEdit::singleline(&mut studio.geom.new_tile_name).desired_width(90.0).hint_text("hex"));
            });
            let presets: &[(&str, &[[f64; 2]])] = &[
                ("Square", &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
                ("Right Triangle", &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
                ("Equilateral Tri", &[[0.0, 0.0], [1.0, 0.0], [0.5, 0.866025]]),
                ("Golden Rect", &[[0.0, 0.0], [1.618034, 0.0], [1.618034, 1.0], [0.0, 1.0]]),
                (
                    "Regular Hexagon",
                    &[
                        [1.0, 0.0],
                        [0.5, 0.866025],
                        [-0.5, 0.866025],
                        [-1.0, 0.0],
                        [-0.5, -0.866025],
                        [0.5, -0.866025],
                    ],
                ),
            ];
            for &(label, pts) in presets {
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
                        f.items.insert(
                            0,
                            Spanned::new(
                                Item::Tile(TileDecl {
                                    name: TileRef(Spanned::new(u_clone, DUMMY_SPAN)),
                                    sides: Spanned::new(pts_vec.len() as u32, DUMMY_SPAN),
                                    canonical: pts_vec
                                        .into_iter()
                                        .map(|[x, y]| Spanned::new(Point { x, y }, DUMMY_SPAN))
                                        .collect(),
                                    canonical_exprs: Vec::new(),
                                    edge_curves: Vec::new(),
                                    circle: None,
                                    warp: None,
                                    symmetry: None,
                                }),
                                DUMMY_SPAN,
                            ),
                        );
                        true
                    });
                    studio.geom.selected_tile = unique;
                    studio.geom.new_tile_name.clear();
                    studio.geom.action_error = None;
                    ui.close_menu();
                }
            }
        });
    });

    if let Some(ref err) = studio.geom.action_error {
        ui.colored_label(Color32::LIGHT_RED, egui::RichText::new(err).small());
    }

    let tile_name = studio.geom.selected_tile.clone();
    let Some((_, poly)) = tile_list.iter().find(|(n, _)| n == &tile_name) else {
        ui.label("No tile selected.");
        return outcome;
    };

    // Symmetry badge from last valid NormalizedFile
    if let Some(nf) = &studio.normalized {
        if let Some(nt) = nf.tiles.get(&tile_name) {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(format!("Symmetry: {:?} ({} elems)", nt.symmetry, nt.group_perm.len())).small().monospace());
            });
        }
    }

    let canvas_h = 250.0f32.min(ui.available_width().max(200.0));
    let (resp, painter) = ui.allocate_painter(
        Vec2::new(ui.available_width(), canvas_h),
        egui::Sense::click_and_drag(),
    );
    let rect = resp.rect;
    painter.rect_filled(rect, CornerRadius::same(6), Color32::from_rgb(18, 20, 26));
    painter.rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0, Color32::from_gray(55)), egui::StrokeKind::Inside);

    let view = CanvasView::fit_polygon(rect, poly, 0.16);
    draw_grid(&painter, &view, 0.25);

    let spts: Vec<Pos2> = poly.iter().map(|&p| view.to_screen(p)).collect();
    draw_polygon(
        &painter,
        poly,
        &view,
        Color32::from_rgba_unmultiplied(80, 155, 240, 48),
        Stroke::new(2.0, Color32::from_rgb(130, 185, 255)),
    );

    for (i, &sp) in spts.iter().enumerate() {
        let col = if i == 0 {
            Color32::from_rgb(255, 210, 90)
        } else {
            Color32::from_rgb(110, 185, 255)
        };
        painter.circle_filled(sp, 5.5, col);
        painter.text(
            sp + Vec2::new(7.0, -7.0),
            egui::Align2::LEFT_BOTTOM,
            format!("v{i}"),
            egui::FontId::monospace(10.5),
            Color32::WHITE,
        );
    }

    // Drag canonical vertices (primary button only so right-click opens context menu cleanly)
    if resp.drag_started_by(egui::PointerButton::Primary) {
        if let Some(pos) = resp.interact_pointer_pos() {
            let hit = spts
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.distance(pos).total_cmp(&b.distance(pos)))
                .filter(|(_, p)| p.distance(pos) <= 13.0)
                .map(|(i, _)| i);
            if let Some(i) = hit {
                studio.push_undo_snapshot();
                studio.geom.dragging_tile_vertex = Some(i);
            }
        }
    }
    if resp.dragged_by(egui::PointerButton::Primary) {
        if let (Some(vi), Some(pos)) = (studio.geom.dragging_tile_vertex, resp.interact_pointer_pos()) {
            let w = snap_point(view.to_world(pos), studio.geom.snap);
            let tname = tile_name.clone();
            outcome = studio.mutate_ast(false, |f| {
                if let Some(td) = find_tile_mut(f, &tname) {
                    if let Some(pt) = td.canonical.get_mut(vi) {
                        pt.node.x = round4(w[0]);
                        pt.node.y = round4(w[1]);
                        return true;
                    }
                }
                false
            });
        }
    }
    if resp.drag_stopped() {
        studio.geom.dragging_tile_vertex = None;
    }

    // Tile Shape Canvas right-click context menu
    if resp.secondary_clicked() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let hit = spts
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.distance(pos).total_cmp(&b.distance(pos)))
                .filter(|(_, p)| p.distance(pos) <= 13.0)
                .map(|(i, _)| i);
            studio.geom.tile_context_target = match hit {
                Some(index) => Some(TileContextTarget::Vertex { index }),
                None => Some(TileContextTarget::Empty { world_pos: view.to_world(pos) }),
            };
        }
    }
    let tile_ctx_target = studio.geom.tile_context_target.clone();
    resp.context_menu(|ui| {
        if let Some(target) = tile_ctx_target {
            match target {
                TileContextTarget::Vertex { index } => {
                    ui.label(egui::RichText::new(format!("Canonical Vertex `v{index}`")).strong().small());
                    ui.separator();
                    if index > 0 && ui.button("Set as v0 (rotate vertex order)").clicked() {
                        let tn = tile_name.clone();
                        outcome = studio.mutate_ast(true, |f| rotate_tile_v0(f, &tn, index));
                        ui.close_menu();
                    }
                    if ui.button(format!("Insert Vertex After v{index}")).clicked() {
                        let tn = tile_name.clone();
                        outcome = studio.mutate_ast(true, |f| insert_tile_vertex_after(f, &tn, index));
                        ui.close_menu();
                    }
                    if poly.len() > 3 {
                        ui.separator();
                        if ui
                            .button(egui::RichText::new(format!("Delete v{index}")).color(Color32::from_rgb(245, 120, 110)))
                            .clicked()
                        {
                            let tn = tile_name.clone();
                            outcome = studio.mutate_ast(true, |f| {
                                if let Some(td) = find_tile_mut(f, &tn) {
                                    if td.canonical.len() > 3 && index < td.canonical.len() {
                                        td.canonical.remove(index);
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
                TileContextTarget::Empty { world_pos } => {
                    ui.label(egui::RichText::new(format!("Tile `{tile_name}`")).strong().small());
                    ui.separator();
                    if ui.button("+ Add Vertex Here (on nearest edge)").clicked() {
                        let snapped = snap_point(world_pos, studio.geom.snap);
                        let tn = tile_name.clone();
                        outcome = studio.mutate_ast(true, |f| {
                            insert_tile_vertex_on_nearest_edge(f, &tn, snapped)
                        });
                        ui.close_menu();
                    }
                    ui.menu_button("Snap", |ui| {
                        for m in [SnapMode::Smart, SnapMode::Grid025, SnapMode::Grid010, SnapMode::Grid005, SnapMode::Off] {
                            if ui.selectable_label(studio.geom.snap == m, m.label()).clicked() {
                                studio.geom.snap = m;
                                ui.close_menu();
                            }
                        }
                    });
                    ui.separator();
                    ui_tile_rename_inline(ui, studio, &tile_name, &mut outcome);
                    ui.separator();
                    if ui.button("Duplicate Tile").clicked() {
                        let tn = tile_name.clone();
                        let mut created: Option<String> = None;
                        outcome = studio.mutate_ast(true, |f| {
                            created = duplicate_tile(f, &tn);
                            created.is_some()
                        });
                        if let Some(new_t) = created {
                            studio.geom.selected_tile = new_t;
                        }
                        ui.close_menu();
                    }
                    if ui.button(egui::RichText::new("Delete Tile").color(Color32::from_rgb(245, 120, 110))).clicked() {
                        let tn = tile_name.clone();
                        if let Some(o) = run_delete_tile(studio, &tn) {
                            outcome = Some(o);
                        }
                        ui.close_menu();
                    }
                }
            }
        }
    });

    // Numeric coordinate list
    ui.add_space(4.0);
    let mut edit_v: Option<(usize, f64, f64)> = None;
    let mut remove_v: Option<usize> = None;
    let mut rotate_v0: Option<usize> = None;
    let mut insert_after: Option<usize> = None;
    for (i, &[mut x, mut y]) in poly.iter().enumerate() {
        ui.horizontal(|ui| {
            let lbl = ui.add(
                egui::Label::new(egui::RichText::new(format!("v{i}:")).monospace())
                    .sense(egui::Sense::click()),
            );
            lbl.context_menu(|ui| {
                ui.label(egui::RichText::new(format!("Vertex `v{i}`")).strong().small());
                ui.separator();
                if i > 0 && ui.button("Set as v0").clicked() {
                    rotate_v0 = Some(i);
                    ui.close_menu();
                }
                if ui.button(format!("Insert Vertex After v{i}")).clicked() {
                    insert_after = Some(i);
                    ui.close_menu();
                }
                if poly.len() > 3
                    && ui.button(egui::RichText::new("Delete Vertex").color(Color32::from_rgb(245, 120, 110))).clicked()
                {
                    remove_v = Some(i);
                    ui.close_menu();
                }
            });
            let cx = ui.add(egui::DragValue::new(&mut x).speed(0.01).fixed_decimals(4)).changed();
            let cy = ui.add(egui::DragValue::new(&mut y).speed(0.01).fixed_decimals(4)).changed();
            if cx || cy {
                edit_v = Some((i, x, y));
            }
            if poly.len() > 3 && ui.small_button("×").clicked() {
                remove_v = Some(i);
            }
        });
    }
    if ui.small_button("+ Add Vertex").clicked() {
        let last = poly.last().copied().unwrap_or([0.0, 0.0]);
        let first = poly.first().copied().unwrap_or([1.0, 0.0]);
        let mid = [(last[0] + first[0]) * 0.5, (last[1] + first[1]) * 0.5];
        let tname = tile_name.clone();
        outcome = studio.mutate_ast(true, |f| {
            if let Some(td) = find_tile_mut(f, &tname) {
                td.canonical.push(Spanned::new(Point { x: round4(mid[0]), y: round4(mid[1]) }, DUMMY_SPAN));
                td.sides.node = td.canonical.len() as u32;
                return true;
            }
            false
        });
    }

    if let Some(i) = rotate_v0 {
        let tname = tile_name.clone();
        outcome = studio.mutate_ast(true, |f| rotate_tile_v0(f, &tname, i));
    }
    if let Some(i) = insert_after {
        let tname = tile_name.clone();
        outcome = studio.mutate_ast(true, |f| insert_tile_vertex_after(f, &tname, i));
    }
    if let Some((i, x, y)) = edit_v {
        let tname = tile_name.clone();
        outcome = studio.mutate_ast(true, |f| {
            if let Some(td) = find_tile_mut(f, &tname) {
                if let Some(pt) = td.canonical.get_mut(i) {
                    pt.node.x = round4(x);
                    pt.node.y = round4(y);
                    return true;
                }
            }
            false
        });
    }
    if let Some(i) = remove_v {
        let tname = tile_name.clone();
        outcome = studio.mutate_ast(true, |f| {
            if let Some(td) = find_tile_mut(f, &tname) {
                if td.canonical.len() > 3 && i < td.canonical.len() {
                    td.canonical.remove(i);
                    td.sides.node = td.canonical.len() as u32;
                    return true;
                }
            }
            false
        });
    }

    let _ = file;
    outcome
}

pub(crate) fn run_delete_partition(
    studio: &mut StudioState,
    tile_name: &str,
    part_name: &str,
) -> Option<DocSyncOutcome> {
    let mut res: Option<Result<Option<(String, String)>, String>> = None;
    let maybe_out = studio.mutate_ast(true, |f| {
        let r = delete_partition(f, tile_name, part_name);
        let ok = r.is_ok();
        res = Some(r);
        ok
    });
    match res {
        Some(Ok(nxt)) => {
            studio.geom.selected_partition = nxt.unwrap_or_default();
            studio.geom.selected_child = None;
            studio.geom.cut_start_vertex = None;
            studio.geom.action_error = None;
            maybe_out
        }
        Some(Err(e)) => {
            studio.geom.action_error = Some(e);
            None
        }
        None => None,
    }
}

pub(crate) fn run_delete_tile(studio: &mut StudioState, tile_name: &str) -> Option<DocSyncOutcome> {
    let mut res: Option<Result<Option<String>, String>> = None;
    let maybe_out = studio.mutate_ast(true, |f| {
        let r = delete_tile(f, tile_name);
        let ok = r.is_ok();
        res = Some(r);
        ok
    });
    match res {
        Some(Ok(nxt)) => {
            studio.geom.selected_tile = nxt.unwrap_or_default();
            studio.geom.action_error = None;
            maybe_out
        }
        Some(Err(e)) => {
            studio.geom.action_error = Some(e);
            None
        }
        None => None,
    }
}

pub(crate) fn ui_tile_rename_inline(
    ui: &mut egui::Ui,
    studio: &mut StudioState,
    cur_tile: &str,
    outcome: &mut Option<DocSyncOutcome>,
) {
    if studio.geom.rename_tile_draft.is_empty() {
        studio.geom.rename_tile_draft = cur_tile.to_string();
    }
    ui.label(format!("Rename tile `{cur_tile}` (updates all refs):"));
    let mut do_apply = false;
    ui.horizontal(|ui| {
        let r = ui.add(
            egui::TextEdit::singleline(&mut studio.geom.rename_tile_draft)
                .desired_width(110.0)
                .hint_text(cur_tile),
        );
        if (r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
            || ui.button("Apply").clicked()
        {
            do_apply = true;
        }
    });
    if let Some(ref err) = studio.geom.rename_error {
        ui.colored_label(Color32::LIGHT_RED, egui::RichText::new(err).small());
    }
    if do_apply {
        let req = studio.geom.rename_tile_draft.clone();
        let ct = cur_tile.to_string();
        let mut result: Option<Result<String, String>> = None;
        let maybe_out = studio.mutate_ast(true, |f| {
            let r = rename_tile(f, &ct, &req);
            let ok = r.is_ok();
            result = Some(r);
            ok
        });
        match result {
            Some(Ok(new_name)) => {
                studio.geom.selected_tile = new_name.clone();
                if studio.geom.selected_partition.0 == ct {
                    studio.geom.selected_partition.0 = new_name.clone();
                }
                if studio.rules.selected_rule_tile == ct {
                    studio.rules.selected_rule_tile = new_name.clone();
                }
                studio.geom.rename_tile_draft = new_name;
                studio.geom.rename_error = None;
                *outcome = maybe_out;
                ui.close_menu();
            }
            Some(Err(e)) => {
                studio.geom.rename_error = Some(e);
            }
            None => {}
        }
    }
}

// ── AST & Geometry Helpers ────────────────────────────────────────────────────

pub fn collect_tiles(file: &File) -> Vec<(String, Vec<[f64; 2]>)> {
    file.items
        .iter()
        .filter_map(|i| match &i.node {
            Item::Tile(t) => Some((
                t.name.0.node.clone(),
                t.canonical.iter().map(|p| [p.node.x, p.node.y]).collect(),
            )),
            _ => None,
        })
        .collect()
}

pub fn collect_partitions(file: &File) -> Vec<(String, String)> {
    file.items
        .iter()
        .filter_map(|i| match &i.node {
            Item::Partition(p) => Some((p.tile.0.node.clone(), p.name.0.node.clone())),
            _ => None,
        })
        .collect()
}

pub fn find_partition<'a>(file: &'a File, tile: &str, name: &str) -> Option<&'a PartitionDecl> {
    file.items.iter().find_map(|i| match &i.node {
        Item::Partition(p) if p.tile.0.node == tile && p.name.0.node == name => Some(p),
        _ => None,
    })
}

pub(crate) fn find_partition_mut<'a>(file: &'a mut File, tile: &str, name: &str) -> Option<&'a mut PartitionDecl> {
    file.items.iter_mut().find_map(|i| match &mut i.node {
        Item::Partition(p) if p.tile.0.node == tile && p.name.0.node == name => Some(p),
        _ => None,
    })
}

pub(crate) fn find_tile_mut<'a>(file: &'a mut File, name: &str) -> Option<&'a mut TileDecl> {
    file.items.iter_mut().find_map(|i| match &mut i.node {
        Item::Tile(t) if t.name.0.node == name => Some(t),
        _ => None,
    })
}

pub(crate) fn update_child_binding(
    file: &mut File,
    tile: &str,
    part_name: &str,
    child_idx: u32,
    new_name: Option<Option<String>>,
    new_override: Option<Option<String>>,
) -> bool {
    let Some(p) = find_partition_mut(file, tile, part_name) else {
        return false;
    };
    if let Some(existing) = p.child_names.iter_mut().find(|c| c.node.index.node == child_idx) {
        if let Some(nm) = new_name {
            existing.node.name = nm.map(|s| ChildNameRef(Spanned::new(s, DUMMY_SPAN)));
        }
        if let Some(ov) = new_override {
            existing.node.tile_override = ov.map(|s| TileRef(Spanned::new(s, DUMMY_SPAN)));
        }
        if existing.node.name.is_none() && existing.node.tile_override.is_none() {
            p.child_names.retain(|c| c.node.index.node != child_idx);
        }
    } else {
        let name = new_name.flatten().map(|s| ChildNameRef(Spanned::new(s, DUMMY_SPAN)));
        let tile_override = new_override.flatten().map(|s| TileRef(Spanned::new(s, DUMMY_SPAN)));
        if name.is_some() || tile_override.is_some() {
            p.child_names.push(Spanned::new(
                ChildName {
                    index: Spanned::new(child_idx, DUMMY_SPAN),
                    name,
                    tile_override,
                },
                DUMMY_SPAN,
            ));
            p.child_names.sort_by_key(|c| c.node.index.node);
        }
    }
    true
}

pub(crate) fn default_name_for_sides(n: usize) -> &'static str {
    match n {
        3 => "tri",
        4 => "quad",
        5 => "pent",
        6 => "hex",
        7 => "hept",
        8 => "oct",
        _ => "poly",
    }
}

/// Normalize an arbitrary polygon face into a clean CCW canonical shape in `[0, 1] × [0, 1]`
/// (via uniform scale + translation, preserving exact shape & affine invariants).
fn normalize_face_polygon(face_poly: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut pts = face_poly.to_vec();
    if geom::signed_area(&pts) < 0.0 {
        pts.reverse();
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in &pts {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let span = (max_x - min_x).max(max_y - min_y).max(1e-9);
    let exact: Vec<[f64; 2]> = pts
        .iter()
        .map(|&[x, y]| [(x - min_x) / span, (y - min_y) / span])
        .collect();
    let rounded: Vec<[f64; 2]> = exact
        .iter()
        .map(|&[x, y]| [round9(x), round9(y)])
        .collect();
    if geom::fit_affine_to_polygon(&rounded, face_poly).is_some() {
        rounded
    } else {
        exact
    }
}

/// Create a new `tile` declaration (plus a default empty `partition <tile>.split {}`
/// so §3.1 `TileWithoutPartition` is satisfied immediately) from an unmatched face
/// polygon, and bind `: <tile>` on `child <child_idx>` in `part_tile.part_name`.
pub fn create_tile_from_face(
    file: &mut File,
    part_tile: &str,
    part_name: &str,
    child_idx: u32,
    face_poly: &[[f64; 2]],
    requested_name: &str,
) -> Option<String> {
    if face_poly.len() < 3 {
        return None;
    }
    let existing_tiles = collect_tiles(file);
    let base = {
        let cleaned = sanitize_ident(requested_name);
        if cleaned.is_empty() {
            default_name_for_sides(face_poly.len()).to_string()
        } else {
            cleaned
        }
    };
    let tile_name = next_unique_tile_name(&existing_tiles, &base);
    let canonical_pts = normalize_face_polygon(face_poly);

    let new_tile = Spanned::new(
        Item::Tile(TileDecl {
            name: TileRef(Spanned::new(tile_name.clone(), DUMMY_SPAN)),
            sides: Spanned::new(canonical_pts.len() as u32, DUMMY_SPAN),
            canonical: canonical_pts
                .into_iter()
                .map(|[x, y]| Spanned::new(Point { x, y }, DUMMY_SPAN))
                .collect(),
            canonical_exprs: Vec::new(),
            edge_curves: Vec::new(),
            circle: None,
            warp: None,
            symmetry: None,
        }),
        DUMMY_SPAN,
    );

    // Insert right after existing tile declarations.
    let tile_insert_pos = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Tile(_)))
        .map(|i| i + 1)
        .unwrap_or(0);
    file.items.insert(tile_insert_pos, new_tile);

    // Insert a default 0-cut partition so the new tile normalizes cleanly right away.
    let new_part = Spanned::new(
        Item::Partition(PartitionDecl {
            tile: TileRef(Spanned::new(tile_name.clone(), DUMMY_SPAN)),
            tile_is_class: false,
            name: PartitionRef(Spanned::new("split".to_string(), DUMMY_SPAN)),
            vertices: Vec::new(),
            guides: Vec::new(),
            cuts: Vec::new(),
            child_names: Vec::new(),
            peels: Vec::new(),
        }),
        DUMMY_SPAN,
    );
    let part_insert_pos = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Partition(_)))
        .map(|i| i + 1)
        .unwrap_or(tile_insert_pos + 1);
    file.items.insert(part_insert_pos, new_part);

    // Bind explicit `: <tile_name>` on this child slot (preserving any existing child name).
    update_child_binding(
        file,
        part_tile,
        part_name,
        child_idx,
        None,
        Some(Some(tile_name.clone())),
    );

    // Automatically wire `rule <tile_name> -> <tile_name>.split {}` so any cuts added
    // to this tile immediately render in the live fractal.
    ensure_rule_for_tile(file, &tile_name, "split");

    Some(tile_name)
}

/// Returns `true` if `pattern` defines a substitution rule for `tile_name`.
pub fn has_rule_for_tile(file: &File, tile_name: &str) -> bool {
    file.items.iter().any(|i| match &i.node {
        Item::Pattern(p) => p.rules.iter().any(|r| r.node.tile.0.node == tile_name),
        _ => false,
    })
}

/// Ensure `pattern` contains a substitution rule for `tile_name` targeting `tile_name.part_name`.
/// Returns `true` if a new rule was added.
pub fn ensure_rule_for_tile(file: &mut File, tile_name: &str, part_name: &str) -> bool {
    let Some(pat) = file.items.iter_mut().find_map(|i| match &mut i.node {
        Item::Pattern(p) => Some(p),
        _ => None,
    }) else {
        return false;
    };
    if pat.rules.iter().any(|r| r.node.tile.0.node == tile_name) {
        return false;
    }
    pat.rules.push(Spanned::new(
        RuleDecl {
            tile: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
            tile_is_class: false,
            body: Spanned::new(
                RuleBody::Substitute(Spanned::new(
                    Substitution {
                        tile: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
                        partition: PartitionRef(Spanned::new(part_name.to_string(), DUMMY_SPAN)),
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
    true
}

/// Starter polygon presets for adding a new tile shape (high-precision coordinates
/// so regular symmetry detection & affine matching stay exact to < 1e-9).
pub const TILE_PRESETS: &[(&str, &[[f64; 2]])] = &[
    ("Square", &[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    ("Right Triangle", &[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    ("Equilateral Tri", &[[0.0, 0.0], [1.0, 0.0], [0.5, 0.8660254038]]),
    ("Golden Rect", &[[0.0, 0.0], [1.6180339887, 0.0], [1.6180339887, 1.0], [0.0, 1.0]]),
    (
        "Regular Pentagon",
        &[
            [0.0, 0.0],
            [1.0, 0.0],
            [1.3090169944, 0.9510565163],
            [0.5, 1.5388417686],
            [-0.3090169944, 0.9510565163],
        ],
    ),
    (
        "Regular Hexagon",
        &[
            [1.0, 0.0],
            [0.5, 0.8660254038],
            [-0.5, 0.8660254038],
            [-1.0, 0.0],
            [-0.5, -0.8660254038],
            [0.5, -0.8660254038],
        ],
    ),
];

/// Add a new circular tile `tile <name> { circle (cx, cy) radius r }` with a starter partition.
pub fn add_circle_tile_with_default_partition(
    file: &mut File,
    tile_name: &str,
    center: [f64; 2],
    radius: f64,
) {
    let r = radius.abs().max(1e-3);
    let q_bulge = 2.0_f64.sqrt() - 1.0;
    let pts = [
        [center[0] + r, center[1]],
        [center[0], center[1] + r],
        [center[0] - r, center[1]],
        [center[0], center[1] - r],
    ];
    let t_ins = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Tile(_)))
        .map(|i| i + 1)
        .unwrap_or(0);
    file.items.insert(
        t_ins,
        Spanned::new(
            Item::Tile(TileDecl {
                name: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
                sides: Spanned::new(4, DUMMY_SPAN),
                canonical: pts
                    .iter()
                    .map(|&[x, y]| Spanned::new(Point { x, y }, DUMMY_SPAN))
                    .collect(),
                canonical_exprs: Vec::new(),
                edge_curves: (0..4u32)
                    .map(|i| {
                        Spanned::new(
                            frac_lang::ast::TileEdgeCurve {
                                edge_index: Spanned::new(i, DUMMY_SPAN),
                                curve: frac_lang::ast::EdgeCurve::Arc {
                                    bulge: q_bulge,
                                    bulge_expr: None,
                                },
                            },
                            DUMMY_SPAN,
                        )
                    })
                    .collect(),
                circle: Some(Spanned::new(
                    frac_lang::ast::TileCircle {
                        center: Point { x: center[0], y: center[1] },
                        radius: r,
                    },
                    DUMMY_SPAN,
                )),
                warp: None,
                symmetry: Some(Spanned::new(frac_lang::ast::SymmetryGroup::Dihedral(4), DUMMY_SPAN)),
            }),
            DUMMY_SPAN,
        ),
    );

    let p_ins = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Partition(_)))
        .map(|i| i + 1)
        .unwrap_or(t_ins + 1);
    file.items.insert(
        p_ins,
        Spanned::new(
            Item::Partition(PartitionDecl {
                tile: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
                tile_is_class: false,
                name: PartitionRef(Spanned::new("split".to_string(), DUMMY_SPAN)),
                vertices: Vec::new(),
                guides: Vec::new(),
                cuts: Vec::new(),
                child_names: Vec::new(),
                peels: Vec::new(),
            }),
            DUMMY_SPAN,
        ),
    );
}

/// Add a new tile and an empty `split` partition to `file`.
/// If `file` has no `pattern { ... }` block yet (e.g. a brand-new empty pattern),
/// also bootstraps a minimal compiling `pattern` block rooted at `tile_name`.
pub fn add_tile_with_default_partition(file: &mut File, tile_name: &str, pts: &[[f64; 2]]) {
    let t_ins = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Tile(_)))
        .map(|i| i + 1)
        .unwrap_or(0);
    file.items.insert(
        t_ins,
        Spanned::new(
            Item::Tile(TileDecl {
                name: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
                sides: Spanned::new(pts.len() as u32, DUMMY_SPAN),
                canonical: pts
                    .iter()
                    .map(|&[x, y]| Spanned::new(Point { x, y }, DUMMY_SPAN))
                    .collect(),
                canonical_exprs: Vec::new(),
                edge_curves: Vec::new(),
                circle: None,
                warp: None,
                symmetry: None,
            }),
            DUMMY_SPAN,
        ),
    );

    let p_ins = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Partition(_)))
        .map(|i| i + 1)
        .unwrap_or(t_ins + 1);
    file.items.insert(
        p_ins,
        Spanned::new(
            Item::Partition(PartitionDecl {
                tile: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
                tile_is_class: false,
                name: PartitionRef(Spanned::new("split".to_string(), DUMMY_SPAN)),
                vertices: Vec::new(),
                guides: Vec::new(),
                cuts: Vec::new(),
                child_names: Vec::new(),
                peels: Vec::new(),
            }),
            DUMMY_SPAN,
        ),
    );

    let has_pattern = file.items.iter().any(|i| matches!(i.node, Item::Pattern(_)));
    if !has_pattern {
        file.items.push(Spanned::new(
            Item::Pattern(PatternDecl {
                root: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
                warp: None,
                params: None,
                uses: Vec::new(),
                state: Spanned::new(StateBlock { vars: Vec::new() }, DUMMY_SPAN),
                shade: Spanned::new(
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
                ),
                rules: vec![Spanned::new(
                    RuleDecl {
                        tile: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
                        tile_is_class: false,
                        body: Spanned::new(
                            RuleBody::Substitute(Spanned::new(
                                Substitution {
                                    tile: TileRef(Spanned::new(tile_name.to_string(), DUMMY_SPAN)),
                                    partition: PartitionRef(Spanned::new("split".to_string(), DUMMY_SPAN)),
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
                )],
            }),
            DUMMY_SPAN,
        ));
    } else {
        ensure_rule_for_tile(file, tile_name, "split");
    }
}

/// Validate a sketched polygon, reject degenerate or self-intersecting loops,
/// round coordinates to 9 decimals (preserving exact N-gon / irrational symmetry),
/// and normalize winding to CCW (`signed_area > 0`).
pub fn finalize_draft_tile_polygon(verts: &[[f64; 2]]) -> Result<Vec<[f64; 2]>, String> {
    let n = verts.len();
    if n < 3 {
        return Err("Place at least 3 vertices to form a tile.".into());
    }
    let mut pts: Vec<[f64; 2]> = verts.iter().map(|&[x, y]| [round9(x), round9(y)]).collect();
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        if geom::dist(a, b) < 1e-4 {
            return Err("Two adjacent vertices are identical; move or undo one.".into());
        }
    }
    // Check non-adjacent edge pairs for self-intersection
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j == n - 1 {
                continue;
            }
            let c = pts[j];
            let d = pts[(j + 1) % n];
            if geom::segment_intersection(a, b, c, d).is_some() {
                return Err("Polygon edges self-intersect; adjust or undo vertices.".into());
            }
        }
    }
    if geom::area(&pts) < 1e-5 {
        return Err("Tile polygon has zero area (collinear vertices).".into());
    }
    if geom::signed_area(&pts) < 0.0 {
        pts.reverse();
    }
    Ok(pts)
}

pub(crate) fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

pub(crate) fn round9(v: f64) -> f64 {
    (v * 1_000_000_000.0).round() / 1_000_000_000.0
}

/// Rename a tile across the entire `.frac` AST (tile declaration, partitions,
/// child `: tile` overrides, `root`, rules, substitutions, and `slot_order`).
pub fn rename_tile(
    file: &mut File,
    old_name: &str,
    requested_new_name: &str,
) -> Result<String, String> {
    let new_name = sanitize_ident(requested_new_name);
    if new_name.is_empty() {
        return Err("Tile name cannot be empty".into());
    }
    if new_name == old_name {
        return Err("Name is unchanged".into());
    }
    let exists = file.items.iter().any(|i| {
        matches!(&i.node, Item::Tile(t) if t.name.0.node == new_name)
    });
    if exists {
        return Err(format!("Tile `{new_name}` already exists"));
    }

    fn rewrite_rule_body_tile(body: &mut RuleBody, old: &str, new: &str) {
        match body {
            RuleBody::If { then_branch, else_branch, .. } => {
                rewrite_rule_body_tile(&mut then_branch.node, old, new);
                rewrite_rule_body_tile(&mut else_branch.node, old, new);
            }
            RuleBody::Substitute(sub) => {
                if sub.node.tile.0.node == old {
                    sub.node.tile.0.node = new.to_string();
                }
                for so in &mut sub.node.slot_orders {
                    match &mut so.node.target {
                        TileClassRef::Tile(tr) | TileClassRef::Class(tr) if tr.0.node == old => {
                            tr.0.node = new.to_string();
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    let mut found = false;
    for item in &mut file.items {
        match &mut item.node {
            Item::Tile(t) => {
                if t.name.0.node == old_name {
                    t.name.0.node = new_name.clone();
                    found = true;
                }
            }
            Item::Partition(p) => {
                if p.tile.0.node == old_name {
                    p.tile.0.node = new_name.clone();
                }
                for cn in &mut p.child_names {
                    if let Some(ref mut tr) = cn.node.tile_override {
                        if tr.0.node == old_name {
                            tr.0.node = new_name.clone();
                        }
                    }
                }
            }
            Item::Pattern(pat) => {
                if pat.root.0.node == old_name {
                    pat.root.0.node = new_name.clone();
                }
                for rule in &mut pat.rules {
                    if rule.node.tile.0.node == old_name {
                        rule.node.tile.0.node = new_name.clone();
                    }
                    rewrite_rule_body_tile(&mut rule.node.body.node, old_name, &new_name);
                }
            }
            _ => {}
        }
    }

    if !found {
        return Err(format!("Tile `{old_name}` not found"));
    }
    Ok(new_name)
}

/// Rename a partition `tile_name.old_part` → `tile_name.new_part` across the
/// partition declaration and every `-> tile_name.old_part` rule substitution.
pub fn rename_partition(
    file: &mut File,
    tile_name: &str,
    old_part: &str,
    requested_new_part: &str,
) -> Result<String, String> {
    let new_part = sanitize_ident(requested_new_part);
    if new_part.is_empty() {
        return Err("Partition name cannot be empty".into());
    }
    if new_part == old_part {
        return Err("Name is unchanged".into());
    }
    let exists = file.items.iter().any(|i| {
        matches!(
            &i.node,
            Item::Partition(p) if p.tile.0.node == tile_name && p.name.0.node == new_part
        )
    });
    if exists {
        return Err(format!("Partition `{tile_name}.{new_part}` already exists"));
    }

    fn rewrite_rule_body_part(body: &mut RuleBody, tile: &str, old: &str, new: &str) {
        match body {
            RuleBody::If { then_branch, else_branch, .. } => {
                rewrite_rule_body_part(&mut then_branch.node, tile, old, new);
                rewrite_rule_body_part(&mut else_branch.node, tile, old, new);
            }
            RuleBody::Substitute(sub) => {
                if sub.node.tile.0.node == tile && sub.node.partition.0.node == old {
                    sub.node.partition.0.node = new.to_string();
                }
            }
        }
    }

    let mut found = false;
    for item in &mut file.items {
        match &mut item.node {
            Item::Partition(p) => {
                if p.tile.0.node == tile_name && p.name.0.node == old_part {
                    p.name.0.node = new_part.clone();
                    found = true;
                }
            }
            Item::Pattern(pat) => {
                for rule in &mut pat.rules {
                    rewrite_rule_body_part(&mut rule.node.body.node, tile_name, old_part, &new_part);
                }
            }
            _ => {}
        }
    }

    if !found {
        return Err(format!("Partition `{tile_name}.{old_part}` not found"));
    }
    Ok(new_part)
}

/// Delete a partition `tile_name.part_name` from the AST.
/// If another partition exists for `tile_name`, rewrites any `-> tile_name.part_name`
/// rule references to that remaining partition so the pattern keeps compiling cleanly.
/// Returns `Ok(next_selected_partition)`.
pub fn delete_partition(
    file: &mut File,
    tile_name: &str,
    part_name: &str,
) -> Result<Option<(String, String)>, String> {
    let idx = file.items.iter().position(|i| {
        matches!(
            &i.node,
            Item::Partition(p) if p.tile.0.node == tile_name && p.name.0.node == part_name
        )
    });
    let Some(idx) = idx else {
        return Err(format!("Partition `{tile_name}.{part_name}` not found"));
    };
    file.items.remove(idx);

    let remaining_parts = collect_partitions(file);
    let same_tile_fallback = remaining_parts
        .iter()
        .find(|(t, _)| t == tile_name)
        .map(|(_, p)| p.clone());

    if let Some(ref fallback) = same_tile_fallback {
        fn rewrite_deleted_part(body: &mut RuleBody, tile: &str, old: &str, new: &str) {
            match body {
                RuleBody::If { then_branch, else_branch, .. } => {
                    rewrite_deleted_part(&mut then_branch.node, tile, old, new);
                    rewrite_deleted_part(&mut else_branch.node, tile, old, new);
                }
                RuleBody::Substitute(sub) => {
                    if sub.node.tile.0.node == tile && sub.node.partition.0.node == old {
                        sub.node.partition.0.node = new.to_string();
                    }
                }
            }
        }
        for item in &mut file.items {
            if let Item::Pattern(pat) = &mut item.node {
                for rule in &mut pat.rules {
                    rewrite_deleted_part(&mut rule.node.body.node, tile_name, part_name, fallback);
                }
            }
        }
    }

    let next_sel = same_tile_fallback
        .map(|p| (tile_name.to_string(), p))
        .or_else(|| remaining_parts.into_iter().next());
    Ok(next_sel)
}

/// Duplicate a partition `tile_name.part_name` under a fresh unique name on the same tile.
pub fn duplicate_partition(
    file: &mut File,
    tile_name: &str,
    part_name: &str,
) -> Option<String> {
    let idx = file.items.iter().position(|i| {
        matches!(
            &i.node,
            Item::Partition(p) if p.tile.0.node == tile_name && p.name.0.node == part_name
        )
    })?;
    let existing = collect_partitions(file);
    let mut base = format!("{part_name}_copy");
    if existing.iter().any(|(t, p)| t == tile_name && p == &base) {
        for n in 2..1000 {
            let cand = format!("{part_name}_copy{n}");
            if !existing.iter().any(|(t, p)| t == tile_name && p == &cand) {
                base = cand;
                break;
            }
        }
    }
    let mut cloned = match &file.items[idx].node {
        Item::Partition(p) => p.clone(),
        _ => return None,
    };
    cloned.name = PartitionRef(Spanned::new(base.clone(), DUMMY_SPAN));
    file.items.insert(idx + 1, Spanned::new(Item::Partition(cloned), DUMMY_SPAN));
    Some(base)
}

/// Delete a non-root tile and clean up its partitions, rules, and `: tile` overrides.
pub fn delete_tile(file: &mut File, tile_name: &str) -> Result<Option<String>, String> {
    let tiles = collect_tiles(file);
    if !tiles.iter().any(|(n, _)| n == tile_name) {
        return Err(format!("Tile `{tile_name}` not found"));
    }
    if tiles.len() <= 1 {
        return Err("Cannot delete the only tile in the file.".into());
    }
    let is_root = file.items.iter().any(|i| {
        matches!(&i.node, Item::Pattern(pat) if pat.root.0.node == tile_name)
    });
    if is_root {
        return Err(format!("Cannot delete root tile `{tile_name}`; change `root` or rename it instead."));
    }

    file.items.retain(|i| match &i.node {
        Item::Tile(t) => t.name.0.node != tile_name,
        Item::Partition(p) => p.tile.0.node != tile_name,
        _ => true,
    });

    for item in &mut file.items {
        match &mut item.node {
            Item::Partition(p) => {
                for cn in &mut p.child_names {
                    if cn.node.tile_override.as_ref().map(|tr| tr.0.node.as_str()) == Some(tile_name) {
                        cn.node.tile_override = None;
                    }
                }
                p.child_names.retain(|cn| cn.node.name.is_some() || cn.node.tile_override.is_some());
            }
            Item::Pattern(pat) => {
                pat.rules.retain(|r| r.node.tile.0.node != tile_name);
            }
            _ => {}
        }
    }

    let next_tile = collect_tiles(file).into_iter().next().map(|(n, _)| n);
    Ok(next_tile)
}

/// Duplicate a tile shape under a unique name, adding a default empty partition so it normalizes cleanly.
pub fn duplicate_tile(file: &mut File, tile_name: &str) -> Option<String> {
    let idx = file.items.iter().position(|i| {
        matches!(&i.node, Item::Tile(t) if t.name.0.node == tile_name)
    })?;
    let existing = collect_tiles(file);
    let new_name = next_unique_tile_name(&existing, &format!("{tile_name}_copy"));
    let mut cloned = match &file.items[idx].node {
        Item::Tile(t) => t.clone(),
        _ => return None,
    };
    cloned.name = TileRef(Spanned::new(new_name.clone(), DUMMY_SPAN));
    file.items.insert(idx + 1, Spanned::new(Item::Tile(cloned), DUMMY_SPAN));

    let part_insert = file
        .items
        .iter()
        .rposition(|i| matches!(i.node, Item::Partition(_)))
        .map(|i| i + 1)
        .unwrap_or(idx + 2);
    file.items.insert(
        part_insert,
        Spanned::new(
            Item::Partition(PartitionDecl {
                tile: TileRef(Spanned::new(new_name.clone(), DUMMY_SPAN)),
                tile_is_class: false,
                name: PartitionRef(Spanned::new("split".to_string(), DUMMY_SPAN)),
                vertices: Vec::new(),
                guides: Vec::new(),
                cuts: Vec::new(),
                child_names: Vec::new(),
                peels: Vec::new(),
            }),
            DUMMY_SPAN,
        ),
    );
    Some(new_name)
}

/// Rename a named vertex in a partition and update every cut referencing it.
pub fn rename_partition_vertex(
    file: &mut File,
    tile_name: &str,
    part_name: &str,
    old_vname: &str,
    requested_new: &str,
) -> Result<String, String> {
    let new_vname = sanitize_ident(requested_new);
    if new_vname.is_empty() {
        return Err("Vertex name cannot be empty".into());
    }
    if new_vname == old_vname {
        return Err("Name is unchanged".into());
    }
    if new_vname.starts_with('v') && new_vname[1..].chars().all(|c| c.is_ascii_digit()) && new_vname.len() > 1 {
        return Err(format!("`{new_vname}` shadows a canonical corner name"));
    }
    let Some(p) = find_partition_mut(file, tile_name, part_name) else {
        return Err(format!("Partition `{tile_name}.{part_name}` not found"));
    };
    if p.vertices.iter().any(|v| v.node.name.0.node == new_vname) {
        return Err(format!("Vertex `{new_vname}` already exists"));
    }
    let Some(v) = p.vertices.iter_mut().find(|v| v.node.name.0.node == old_vname) else {
        return Err(format!("Vertex `{old_vname}` not found"));
    };
    v.node.name.0.node = new_vname.clone();
    for cut in &mut p.cuts {
        if cut.node.from.0.node == old_vname {
            cut.node.from.0.node = new_vname.clone();
        }
        if cut.node.to.0.node == old_vname {
            cut.node.to.0.node = new_vname.clone();
        }
    }
    for g in &mut p.guides {
        if g.node.from.0.node == old_vname {
            g.node.from.0.node = new_vname.clone();
        }
        if g.node.to.0.node == old_vname {
            g.node.to.0.node = new_vname.clone();
        }
    }
    Ok(new_vname)
}

/// Split cut `cut_idx` at its exact midpoint by inserting an interior vertex and replacing `A -- B`
/// with `A -- mid` and `mid -- B`.
pub fn split_cut_midpoint(
    file: &mut File,
    tile_name: &str,
    part_name: &str,
    cut_idx: usize,
    parent_poly: &[[f64; 2]],
) -> bool {
    let Some(p) = find_partition_mut(file, tile_name, part_name) else {
        return false;
    };
    let Some(cut) = p.cuts.get(cut_idx).cloned() else {
        return false;
    };
    let lookup = |name: &str| -> Option<[f64; 2]> {
        if let Some(rest) = name.strip_prefix('v') {
            if let Ok(i) = rest.parse::<usize>() {
                if let Some(&pt) = parent_poly.get(i) {
                    return Some(pt);
                }
            }
        }
        p.vertices
            .iter()
            .find(|v| v.node.name.0.node == name)
            .map(|v| [v.node.pos.node.x, v.node.pos.node.y])
    };
    let (Some(pa), Some(pb)) = (lookup(&cut.node.from.0.node), lookup(&cut.node.to.0.node)) else {
        return false;
    };
    let mid = [(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5];
    let mname = next_vertex_name(p, "m");
    p.vertices.push(Spanned::new(
        PartitionVertex {
            kind: VertexKind::Interior,
            name: VertexRef(Spanned::new(mname.clone(), DUMMY_SPAN)),
            pos: Spanned::new(Point { x: round4(mid[0]), y: round4(mid[1]) }, DUMMY_SPAN),
            expr: Some(frac_lang::ast::GeomPoint::Mid(
                Box::new(frac_lang::ast::GeomPoint::Ref(frac_lang::ast::GeomVertRef::Local(
                    cut.node.from.0.node.clone(),
                ))),
                Box::new(frac_lang::ast::GeomPoint::Ref(frac_lang::ast::GeomVertRef::Local(
                    cut.node.to.0.node.clone(),
                ))),
            )),
        },
        DUMMY_SPAN,
    ));
    let from = cut.node.from.0.node;
    let to = cut.node.to.0.node;
    p.cuts.remove(cut_idx);
    p.cuts.insert(
        cut_idx,
        Spanned::new(
            Cut {
                from: VertexRef(Spanned::new(from, DUMMY_SPAN)),
                to: VertexRef(Spanned::new(mname.clone(), DUMMY_SPAN)),
                curve: EdgeCurve::Line,
            },
            DUMMY_SPAN,
        ),
    );
    p.cuts.insert(
        cut_idx + 1,
        Spanned::new(
            Cut {
                from: VertexRef(Spanned::new(mname, DUMMY_SPAN)),
                to: VertexRef(Spanned::new(to, DUMMY_SPAN)),
                curve: EdgeCurve::Line,
            },
            DUMMY_SPAN,
        ),
    );
    true
}

/// Rotate a tile's canonical vertex list so `new_v0_idx` becomes `v0`.
pub fn rotate_tile_v0(file: &mut File, tile_name: &str, new_v0_idx: usize) -> bool {
    let Some(td) = find_tile_mut(file, tile_name) else {
        return false;
    };
    if new_v0_idx == 0 || new_v0_idx >= td.canonical.len() {
        return false;
    }
    td.canonical.rotate_left(new_v0_idx);
    true
}

/// Insert a new canonical vertex at the midpoint of edge `idx -> (idx+1)%n`.
pub fn insert_tile_vertex_after(file: &mut File, tile_name: &str, idx: usize) -> bool {
    let Some(td) = find_tile_mut(file, tile_name) else {
        return false;
    };
    let n = td.canonical.len();
    if idx >= n || n < 3 {
        return false;
    }
    let a = td.canonical[idx].node;
    let b = td.canonical[(idx + 1) % n].node;
    let mid = Point {
        x: round4((a.x + b.x) * 0.5),
        y: round4((a.y + b.y) * 0.5),
    };
    td.canonical.insert(idx + 1, Spanned::new(mid, DUMMY_SPAN));
    td.sides.node = td.canonical.len() as u32;
    true
}

/// Insert a new canonical vertex at `pt` into the nearest polygon edge of `tile_name`.
pub fn insert_tile_vertex_on_nearest_edge(file: &mut File, tile_name: &str, pt: [f64; 2]) -> bool {
    let Some(td) = find_tile_mut(file, tile_name) else {
        return false;
    };
    let poly: Vec<[f64; 2]> = td.canonical.iter().map(|p| [p.node.x, p.node.y]).collect();
    let Some(edge_i) = find_boundary_edge_idx(pt, &poly) else {
        return false;
    };
    td.canonical.insert(
        edge_i + 1,
        Spanned::new(Point { x: round4(pt[0]), y: round4(pt[1]) }, DUMMY_SPAN),
    );
    td.sides.node = td.canonical.len() as u32;
    true
}

/// Snap an `Edge` vertex to exact parameter `ratio ∈ (0, 1)` along its current parent boundary edge,
/// emitting an exact symbolic `lerp(v_i, v_{i+1}, <ratio_expr>)` so it stays glued if corners move!
pub fn snap_edge_vertex_to_ratio(
    file: &mut File,
    tile_name: &str,
    part_name: &str,
    vname: &str,
    parent_poly: &[[f64; 2]],
    ratio: f64,
) -> bool {
    let Some(p) = find_partition_mut(file, tile_name, part_name) else {
        return false;
    };
    let Some(v) = p.vertices.iter_mut().find(|v| v.node.name.0.node == vname) else {
        return false;
    };
    if v.node.kind != VertexKind::Edge {
        return false;
    }
    let cur = [v.node.pos.node.x, v.node.pos.node.y];
    let Some(ei) = find_boundary_edge_idx(cur, parent_poly) else {
        return false;
    };
    let n = parent_poly.len();
    let a = parent_poly[ei];
    let b = parent_poly[(ei + 1) % n];
    let q = geom::lerp(a, b, ratio.clamp(0.01, 0.99));
    v.node.pos.node.x = round6(q[0]);
    v.node.pos.node.y = round6(q[1]);
    v.node.expr = Some(GeomPoint::Lerp {
        a: Box::new(GeomPoint::Ref(GeomVertRef::Local(format!("v{ei}")))),
        b: Box::new(GeomPoint::Ref(GeomVertRef::Local(format!("v{}", (ei + 1) % n)))),
        t: Box::new(super::constructions::smart_ratio_scalar(ratio)),
    });
    true
}

/// Find the index `i` of the boundary edge `poly[i] -> poly[(i+1)%n]` closest to `pt`.
pub fn find_boundary_edge_idx(pt: [f64; 2], poly: &[[f64; 2]]) -> Option<usize> {
    let n = poly.len();
    if n < 2 {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
        if len_sq < 1e-12 {
            continue;
        }
        let t = (((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1]) / len_sq).clamp(0.0, 1.0);
        let q = [a[0] + t * ab[0], a[1] + t * ab[1]];
        let d = geom::dist(pt, q);
        if best.map_or(true, |(_, bd)| d < bd) {
            best = Some((i, d));
        }
    }
    best.map(|(i, _)| i)
}

pub(crate) fn dist_to_boundary_px(screen_pos: Pos2, poly: &[[f64; 2]], view: &CanvasView) -> f32 {
    let n = poly.len();
    if n < 2 {
        return f32::INFINITY;
    }
    let mut best = f32::INFINITY;
    for i in 0..n {
        let sa = view.to_screen(poly[i]);
        let sb = view.to_screen(poly[(i + 1) % n]);
        best = best.min(point_seg_dist_px(screen_pos, sa, sb));
    }
    best
}

/// Compute new `(from, to)` world positions when dragging a cut perpendicularly to its axis.
///
/// - Both endpoints must be movable (`Edge` or `Interior`, not canonical `vN` corners).
/// - `Interior` endpoints translate directly along the cut's unit normal `n * offset`.
/// - `Edge` endpoints slide along their parent boundary edge at the exact intersection with the
///   parallel shifted cut line, clamped to `t ∈ [0.02, 0.98]` so both endpoints stay strictly on
///   their edges and the cut stays strictly parallel to its initial axis.
pub fn compute_perpendicular_cut_drag(
    parent_poly: &[[f64; 2]],
    from_kind: Option<VertexKind>,
    to_kind: Option<VertexKind>,
    from_start: [f64; 2],
    to_start: [f64; 2],
    from_edge: Option<usize>,
    to_edge: Option<usize>,
    drag_delta: [f64; 2],
    snap: SnapMode,
) -> Option<([f64; 2], [f64; 2])> {
    let (Some(fk), Some(tk)) = (from_kind, to_kind) else {
        return None;
    };
    let axis = [to_start[0] - from_start[0], to_start[1] - from_start[1]];
    let len = (axis[0] * axis[0] + axis[1] * axis[1]).sqrt();
    if len < 1e-9 {
        return None;
    }
    let dir = [axis[0] / len, axis[1] / len];
    let normal = [-dir[1], dir[0]];
    let raw_offset = drag_delta[0] * normal[0] + drag_delta[1] * normal[1];

    struct EdgeSlide {
        a: [f64; 2],
        edge_vec: [f64; 2],
        t0: f64,
        denom: f64,
        off_min: f64,
        off_max: f64,
    }
    let make_edge_slide = |p0: [f64; 2], eidx: Option<usize>| -> Option<EdgeSlide> {
        let ei = eidx?;
        let n = parent_poly.len();
        if ei >= n || n < 2 {
            return None;
        }
        let a = parent_poly[ei];
        let b = parent_poly[(ei + 1) % n];
        let edge_vec = [b[0] - a[0], b[1] - a[1]];
        let denom = geom::cross(edge_vec, dir);
        if denom.abs() < 1e-9 {
            // Boundary edge is parallel to the cut; cannot keep parallel while sliding along it.
            return None;
        }
        let t0 = geom::cross([p0[0] - a[0], p0[1] - a[1]], dir) / denom;
        // t(offset) = t0 - offset / denom  =>  offset = (t0 - t) * denom
        let o1 = (t0 - 0.02) * denom;
        let o2 = (t0 - 0.98) * denom;
        Some(EdgeSlide {
            a,
            edge_vec,
            t0,
            denom,
            off_min: o1.min(o2),
            off_max: o1.max(o2),
        })
    };

    let from_slide = if fk == VertexKind::Edge {
        Some(make_edge_slide(from_start, from_edge)?)
    } else {
        None
    };
    let to_slide = if tk == VertexKind::Edge {
        Some(make_edge_slide(to_start, to_edge)?)
    } else {
        None
    };

    let mut min_off = f64::NEG_INFINITY;
    let mut max_off = f64::INFINITY;
    for s in [&from_slide, &to_slide].into_iter().flatten() {
        min_off = min_off.max(s.off_min);
        max_off = max_off.min(s.off_max);
    }
    if min_off > max_off {
        return None;
    }

    // Apply snapping cleanly in the primary coordinate (edge `t` if any endpoint is an Edge vertex,
    // otherwise normal offset for Interior-Interior cuts).
    let snapped_offset = if let Some(ref s) = from_slide {
        let t_raw = (s.t0 - raw_offset / s.denom).clamp(0.02, 0.98);
        let t_snapped = snap_edge_t(t_raw, snap);
        (s.t0 - t_snapped) * s.denom
    } else if let Some(ref s) = to_slide {
        let t_raw = (s.t0 - raw_offset / s.denom).clamp(0.02, 0.98);
        let t_snapped = snap_edge_t(t_raw, snap);
        (s.t0 - t_snapped) * s.denom
    } else {
        match snap {
            SnapMode::Off => raw_offset,
            SnapMode::Grid025 => (raw_offset * 4.0).round() / 4.0,
            SnapMode::Grid010 => (raw_offset * 10.0).round() / 10.0,
            SnapMode::Grid005 => (raw_offset * 20.0).round() / 20.0,
            SnapMode::Smart => {
                let s8 = (raw_offset * 8.0).round() / 8.0;
                if (raw_offset - s8).abs() < 0.03 {
                    s8
                } else {
                    (raw_offset * 20.0).round() / 20.0
                }
            }
        }
    };

    let offset = snapped_offset.clamp(min_off, max_off);

    let from_new = match from_slide {
        Some(ref s) => {
            let t = (s.t0 - offset / s.denom).clamp(0.02, 0.98);
            [s.a[0] + t * s.edge_vec[0], s.a[1] + t * s.edge_vec[1]]
        }
        None => [from_start[0] + normal[0] * offset, from_start[1] + normal[1] * offset],
    };
    let to_new = match to_slide {
        Some(ref s) => {
            let t = (s.t0 - offset / s.denom).clamp(0.02, 0.98);
            [s.a[0] + t * s.edge_vec[0], s.a[1] + t * s.edge_vec[1]]
        }
        None => [to_start[0] + normal[0] * offset, to_start[1] + normal[1] * offset],
    };

    if geom::dist(from_new, to_new) < 1e-4 {
        return None;
    }
    Some((from_new, to_new))
}

/// Split cut `cut_idx` into `n` equal segments (`n >= 2`), inserting `n - 1` interior vertices.
pub fn split_cut_into_n(
    file: &mut File,
    tile_name: &str,
    part_name: &str,
    cut_idx: usize,
    parent_poly: &[[f64; 2]],
    n: usize,
) -> bool {
    if n < 2 {
        return false;
    }
    let Some(p) = find_partition_mut(file, tile_name, part_name) else {
        return false;
    };
    let Some(cut) = p.cuts.get(cut_idx).cloned() else {
        return false;
    };
    let lookup = |name: &str| -> Option<[f64; 2]> {
        if let Some(rest) = name.strip_prefix('v') {
            if let Ok(i) = rest.parse::<usize>() {
                if let Some(&pt) = parent_poly.get(i) {
                    return Some(pt);
                }
            }
        }
        p.vertices
            .iter()
            .find(|v| v.node.name.0.node == name)
            .map(|v| [v.node.pos.node.x, v.node.pos.node.y])
    };
    let (Some(pa), Some(pb)) = (lookup(&cut.node.from.0.node), lookup(&cut.node.to.0.node)) else {
        return false;
    };
    let from_name = cut.node.from.0.node.clone();
    let to_name = cut.node.to.0.node.clone();
    let mut chain = vec![from_name.clone()];
    for k in 1..n {
        let t = k as f64 / n as f64;
        let pt = geom::lerp(pa, pb, t);
        let mname = next_vertex_name(p, "m");
        p.vertices.push(Spanned::new(
            PartitionVertex {
                kind: VertexKind::Interior,
                name: VertexRef(Spanned::new(mname.clone(), DUMMY_SPAN)),
                pos: Spanned::new(Point { x: round6(pt[0]), y: round6(pt[1]) }, DUMMY_SPAN),
                expr: Some(frac_lang::ast::GeomPoint::Lerp {
                    a: Box::new(frac_lang::ast::GeomPoint::Ref(frac_lang::ast::GeomVertRef::Local(
                        from_name.clone(),
                    ))),
                    b: Box::new(frac_lang::ast::GeomPoint::Ref(frac_lang::ast::GeomVertRef::Local(
                        to_name.clone(),
                    ))),
                    t: Box::new(frac_lang::ast::GeomScalar::BinOp {
                        op: frac_lang::ast::GeomBinOp::Div,
                        lhs: Box::new(frac_lang::ast::GeomScalar::Number(k as f64)),
                        rhs: Box::new(frac_lang::ast::GeomScalar::Number(n as f64)),
                    }),
                }),
            },
            DUMMY_SPAN,
        ));
        chain.push(mname);
    }
    chain.push(to_name);
    p.cuts.remove(cut_idx);
    for (idx, w) in chain.windows(2).enumerate() {
        p.cuts.insert(
            cut_idx + idx,
            Spanned::new(
                Cut {
                    from: VertexRef(Spanned::new(w[0].clone(), DUMMY_SPAN)),
                    to: VertexRef(Spanned::new(w[1].clone(), DUMMY_SPAN)),
                    curve: EdgeCurve::Line,
                },
                DUMMY_SPAN,
            ),
        );
    }
    true
}

/// Nudge cut `cut_idx` perpendicularly to its axis by signed world distance `offset`.
pub fn nudge_cut_perpendicular(
    file: &mut File,
    tile_name: &str,
    part_name: &str,
    cut_idx: usize,
    parent_poly: &[[f64; 2]],
    offset: f64,
) -> bool {
    let Some(p) = find_partition_mut(file, tile_name, part_name) else {
        return false;
    };
    let Some(cut) = p.cuts.get(cut_idx).cloned() else {
        return false;
    };
    let from_name = cut.node.from.0.node;
    let to_name = cut.node.to.0.node;
    let fv = p.vertices.iter().find(|v| v.node.name.0.node == from_name);
    let tv = p.vertices.iter().find(|v| v.node.name.0.node == to_name);
    let (Some(fv), Some(tv)) = (fv, tv) else {
        return false;
    };
    let fk = Some(fv.node.kind);
    let tk = Some(tv.node.kind);
    let fp = [fv.node.pos.node.x, fv.node.pos.node.y];
    let tp = [tv.node.pos.node.x, tv.node.pos.node.y];
    let fe = if fv.node.kind == VertexKind::Edge {
        find_boundary_edge_idx(fp, parent_poly)
    } else {
        None
    };
    let te = if tv.node.kind == VertexKind::Edge {
        find_boundary_edge_idx(tp, parent_poly)
    } else {
        None
    };
    let axis = [tp[0] - fp[0], tp[1] - fp[1]];
    let len = (axis[0] * axis[0] + axis[1] * axis[1]).sqrt();
    if len < 1e-9 {
        return false;
    }
    let normal = [-axis[1] / len, axis[0] / len];
    let delta = [normal[0] * offset, normal[1] * offset];
    let Some((nf, nt)) = compute_perpendicular_cut_drag(
        parent_poly,
        fk,
        tk,
        fp,
        tp,
        fe,
        te,
        delta,
        SnapMode::Off,
    ) else {
        return false;
    };
    for pv in &mut p.vertices {
        if pv.node.name.0.node == from_name {
            pv.node.pos.node.x = round6(nf[0]);
            pv.node.pos.node.y = round6(nf[1]);
        } else if pv.node.name.0.node == to_name {
            pv.node.pos.node.x = round6(nt[0]);
            pv.node.pos.node.y = round6(nt[1]);
        }
    }
    true
}

/// Capture `(part_name, vert_name, boundary_edge_idx, param_t)` for every `Edge` vertex
/// across all partitions of `tile_name`, so dragging a canonical corner keeps every edge
/// vertex glued cleanly along its moved boundary edge!
pub fn capture_edge_vertex_params(
    file: &File,
    tile_name: &str,
    parent_poly: &[[f64; 2]],
) -> Vec<(String, String, usize, f64)> {
    let mut out = Vec::new();
    let n = parent_poly.len();
    if n < 2 {
        return out;
    }
    for item in &file.items {
        let Item::Partition(p) = &item.node else { continue };
        if p.tile.0.node != tile_name {
            continue;
        }
        for pv in &p.vertices {
            if pv.node.kind != VertexKind::Edge {
                continue;
            }
            let pt = [pv.node.pos.node.x, pv.node.pos.node.y];
            if let Some(ei) = find_boundary_edge_idx(pt, parent_poly) {
                let a = parent_poly[ei];
                let b = parent_poly[(ei + 1) % n];
                let ab = [b[0] - a[0], b[1] - a[1]];
                let lsq = ab[0] * ab[0] + ab[1] * ab[1];
                if lsq > 1e-12 {
                    let t = (((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1]) / lsq).clamp(0.01, 0.99);
                    out.push((p.name.0.node.clone(), pv.node.name.0.node.clone(), ei, t));
                }
            }
        }
    }
    out
}

/// Move canonical vertex `vi` of `tile_name` to `new_pos`, and re-project every tracked
/// `Edge` vertex onto its updated boundary edge at its captured parameter `t`.
pub fn apply_tile_corner_move(
    file: &mut File,
    tile_name: &str,
    vi: usize,
    new_pos: [f64; 2],
    tracked_edge_verts: &[(String, String, usize, f64)],
) -> bool {
    let updated_poly: Vec<[f64; 2]> = {
        let Some(td) = find_tile_mut(file, tile_name) else {
            return false;
        };
        let Some(pt) = td.canonical.get_mut(vi) else {
            return false;
        };
        pt.node.x = round4(new_pos[0]);
        pt.node.y = round4(new_pos[1]);
        td.canonical.iter().map(|p| [p.node.x, p.node.y]).collect()
    };
    let n = updated_poly.len();
    if n >= 2 && !tracked_edge_verts.is_empty() {
        for item in &mut file.items {
            let Item::Partition(p) = &mut item.node else { continue };
            if p.tile.0.node != tile_name {
                continue;
            }
            for (pname, vname, ei, t) in tracked_edge_verts {
                if pname == &p.name.0.node && *ei < n {
                    if let Some(pv) = p.vertices.iter_mut().find(|v| v.node.name.0.node == *vname) {
                        let a = updated_poly[*ei];
                        let b = updated_poly[(ei + 1) % n];
                        let exact = geom::lerp(a, b, *t);
                        let rounded = [round6(exact[0]), round6(exact[1])];
                        let chosen = if geom::point_on_segment(rounded, a, b) { rounded } else { exact };
                        pv.node.pos.node.x = chosen[0];
                        pv.node.pos.node.y = chosen[1];
                    }
                }
            }
        }
    }
    true
}

/// Basis Framing (Idea 3): apply a rigid similarity transform to `tile_name` so that edge
/// `v_{edge_idx} -> v_{(edge_idx+1)%n}` maps exactly to `(0, 0) -> (1, 0)`, transforming all
/// partition vertices of `tile_name` in lockstep so every cut remains exact.
pub fn align_tile_edge_to_unit_x(file: &mut File, tile_name: &str, edge_idx: usize) -> bool {
    let poly: Vec<[f64; 2]> = {
        let Some(td) = find_tile_mut(file, tile_name) else {
            return false;
        };
        td.canonical.iter().map(|p| [p.node.x, p.node.y]).collect()
    };
    let n = poly.len();
    if n < 3 || edge_idx >= n {
        return false;
    }
    let a = poly[edge_idx];
    let b = poly[(edge_idx + 1) % n];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-9 {
        return false;
    }
    // Rotate by -theta and scale by 1/len about `a`:
    // x' = ( c*(x - ax) + s*(y - ay)) / len
    // y' = (-s*(x - ax) + c*(y - ay)) / len
    let c = dx / len;
    let s = dy / len;
    let xform = |p: [f64; 2]| -> [f64; 2] {
        let rx = p[0] - a[0];
        let ry = p[1] - a[1];
        [(c * rx + s * ry) / len, (-s * rx + c * ry) / len]
    };
    apply_similarity_to_tile_and_partitions(file, tile_name, xform)
}

/// Basis Framing (Idea 3): uniformly scale & translate `tile_name` into `[0, 1] × [0, 1]`,
/// transforming all partition vertices of `tile_name` in lockstep.
pub fn normalize_tile_to_unit_box(file: &mut File, tile_name: &str) -> bool {
    let poly: Vec<[f64; 2]> = {
        let Some(td) = find_tile_mut(file, tile_name) else {
            return false;
        };
        td.canonical.iter().map(|p| [p.node.x, p.node.y]).collect()
    };
    if poly.len() < 3 {
        return false;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &[x, y] in &poly {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    let span = (max_x - min_x).max(max_y - min_y);
    if span < 1e-9 {
        return false;
    }
    apply_similarity_to_tile_and_partitions(file, tile_name, |p| {
        [(p[0] - min_x) / span, (p[1] - min_y) / span]
    })
}

fn apply_similarity_to_tile_and_partitions(
    file: &mut File,
    tile_name: &str,
    xform: impl Fn([f64; 2]) -> [f64; 2],
) -> bool {
    let old_poly: Vec<[f64; 2]> = match file.items.iter().find_map(|i| match &i.node {
        Item::Tile(td) if td.name.0.node == tile_name => {
            Some(td.canonical.iter().map(|p| [p.node.x, p.node.y]).collect())
        }
        _ => None,
    }) {
        Some(p) => p,
        None => return false,
    };
    let tracked = capture_edge_vertex_params(file, tile_name, &old_poly);

    let mut new_poly = Vec::new();
    for item in &mut file.items {
        if let Item::Tile(td) = &mut item.node {
            if td.name.0.node == tile_name {
                for pt in &mut td.canonical {
                    let q = xform([pt.node.x, pt.node.y]);
                    pt.node.x = round6(q[0]);
                    pt.node.y = round6(q[1]);
                }
                new_poly = td.canonical.iter().map(|p| [p.node.x, p.node.y]).collect();
            }
        }
    }
    if new_poly.len() < 3 {
        return false;
    }
    let n = new_poly.len();
    for item in &mut file.items {
        if let Item::Partition(p) = &mut item.node {
            if p.tile.0.node == tile_name {
                for pv in &mut p.vertices {
                    if pv.node.kind == VertexKind::Edge {
                        if let Some((_, _, ei, t)) = tracked
                            .iter()
                            .find(|(pn, vn, _, _)| pn == &p.name.0.node && vn == &pv.node.name.0.node)
                        {
                            let a = new_poly[*ei % n];
                            let b = new_poly[(*ei + 1) % n];
                            let exact = geom::lerp(a, b, *t);
                            let rounded = [round6(exact[0]), round6(exact[1])];
                            let chosen = if geom::point_on_segment(rounded, a, b) { rounded } else { exact };
                            pv.node.pos.node.x = chosen[0];
                            pv.node.pos.node.y = chosen[1];
                            continue;
                        }
                    }
                    let q = xform([pv.node.pos.node.x, pv.node.pos.node.y]);
                    pv.node.pos.node.x = round6(q[0]);
                    pv.node.pos.node.y = round6(q[1]);
                }
            }
        }
    }
    true
}

pub(crate) fn snap_point(p: [f64; 2], snap: SnapMode) -> [f64; 2] {
    match snap {
        SnapMode::Off => p,
        SnapMode::Grid025 => [(p[0] * 4.0).round() / 4.0, (p[1] * 4.0).round() / 4.0],
        SnapMode::Grid010 => [(p[0] * 10.0).round() / 10.0, (p[1] * 10.0).round() / 10.0],
        SnapMode::Grid005 => [(p[0] * 20.0).round() / 20.0, (p[1] * 20.0).round() / 20.0],
        SnapMode::Smart => {
            // Snap to nearest 0.125 grid if close, else 0.05
            let s8 = [(p[0] * 8.0).round() / 8.0, (p[1] * 8.0).round() / 8.0];
            if geom::dist(p, s8) < 0.04 {
                s8
            } else {
                [(p[0] * 20.0).round() / 20.0, (p[1] * 20.0).round() / 20.0]
            }
        }
    }
}

/// Project `world_pt` onto the nearest boundary edge of `poly`, snapping parameter `t`
/// along the edge (and keeping strictly interior to `(0, 1)` so it never duplicates a corner).
pub(crate) fn project_onto_boundary(world_pt: [f64; 2], poly: &[[f64; 2]], snap: SnapMode) -> Option<[f64; 2]> {
    let n = poly.len();
    if n < 2 {
        return None;
    }
    let mut best: Option<(f64, [f64; 2])> = None;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let len_sq = ab[0] * ab[0] + ab[1] * ab[1];
        if len_sq < 1e-12 {
            continue;
        }
        let raw_t = (((world_pt[0] - a[0]) * ab[0] + (world_pt[1] - a[1]) * ab[1]) / len_sq).clamp(0.02, 0.98);
        let t = snap_edge_t(raw_t, snap);
        let q = [a[0] + t * ab[0], a[1] + t * ab[1]];
        let d = geom::dist(world_pt, q);
        if best.map_or(true, |(bd, _)| d < bd) {
            best = Some((d, q));
        }
    }
    best.map(|(_, q)| q)
}

fn snap_edge_t(t: f64, snap: SnapMode) -> f64 {
    match snap {
        SnapMode::Off => t,
        SnapMode::Grid025 => (t * 4.0).round().clamp(1.0, 3.0) / 4.0,
        SnapMode::Grid010 => (t * 10.0).round().clamp(1.0, 9.0) / 10.0,
        SnapMode::Grid005 => (t * 20.0).round().clamp(1.0, 19.0) / 20.0,
        SnapMode::Smart => {
            const SMART_T: &[f64] = &[
                0.25,
                1.0 / 3.0,
                0.38196601125, // 1 - 1/phi
                0.5,
                0.61803398875, // 1/phi
                2.0 / 3.0,
                0.75,
            ];
            for &cand in SMART_T {
                if (t - cand).abs() < 0.045 {
                    return cand;
                }
            }
            (t * 20.0).round().clamp(1.0, 19.0) / 20.0
        }
    }
}

pub(crate) fn find_nearest_vertex(
    verts: &[(String, [f64; 2], Option<VertexKind>)],
    view: &CanvasView,
    screen_pos: Pos2,
    max_dist: f32,
) -> Option<String> {
    verts
        .iter()
        .map(|(n, p, _)| (n, view.to_screen(*p).distance(screen_pos)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|(_, d)| *d <= max_dist)
        .map(|(n, _)| n.clone())
}

pub(crate) fn find_nearest_named_vertex(
    verts: &[(String, [f64; 2], Option<VertexKind>)],
    view: &CanvasView,
    screen_pos: Pos2,
    max_dist: f32,
) -> Option<String> {
    verts
        .iter()
        .filter(|(_, _, k)| k.is_some())
        .map(|(n, p, _)| (n, view.to_screen(*p).distance(screen_pos)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .filter(|(_, d)| *d <= max_dist)
        .map(|(n, _)| n.clone())
}

pub(crate) fn find_nearest_cut(
    part: &PartitionDecl,
    verts: &[(String, [f64; 2], Option<VertexKind>)],
    view: &CanvasView,
    screen_pos: Pos2,
    max_dist: f32,
) -> Option<usize> {
    find_nearest_segment_in(&part.cuts, verts, view, screen_pos, max_dist)
}

pub(crate) fn find_nearest_guide(
    part: &PartitionDecl,
    verts: &[(String, [f64; 2], Option<VertexKind>)],
    view: &CanvasView,
    screen_pos: Pos2,
    max_dist: f32,
) -> Option<usize> {
    find_nearest_segment_in(&part.guides, verts, view, screen_pos, max_dist)
}

fn find_nearest_segment_in(
    segs: &[Spanned<Cut>],
    verts: &[(String, [f64; 2], Option<VertexKind>)],
    view: &CanvasView,
    screen_pos: Pos2,
    max_dist: f32,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for (i, cut) in segs.iter().enumerate() {
        let a = verts.iter().find(|(n, _, _)| n == &cut.node.from.0.node);
        let b = verts.iter().find(|(n, _, _)| n == &cut.node.to.0.node);
        if let (Some((_, pa, _)), Some((_, pb, _))) = (a, b) {
            let sa = view.to_screen(*pa);
            let sb = view.to_screen(*pb);
            let d = point_seg_dist_px(screen_pos, sa, sb);
            if d <= max_dist && best.map_or(true, |(_, bd)| d < bd) {
                best = Some((i, d));
            }
        }
    }
    best.map(|(i, _)| i)
}

fn point_seg_dist_px(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-6 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

pub fn point_in_poly_2d(pt: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = poly[i];
        let b = poly[j];
        if ((a[1] > pt[1]) != (b[1] > pt[1]))
            && (pt[0] < a[0] + (pt[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]))
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

pub(crate) fn next_vertex_name(part: &PartitionDecl, prefix: &str) -> String {
    for i in 0..1000 {
        let cand = format!("{prefix}{i}");
        if !part.vertices.iter().any(|v| v.node.name.0.node == cand) {
            return cand;
        }
    }
    format!("{prefix}x")
}

pub(crate) fn next_unique_partition_name(existing: &[(String, String)], tile: &str) -> String {
    for i in 1..1000 {
        let cand = format!("split{i}");
        if !existing.iter().any(|(t, p)| t == tile && p == &cand) {
            return cand;
        }
    }
    "split_new".into()
}

pub(crate) fn next_unique_tile_name(existing: &[(String, Vec<[f64; 2]>)], base: &str) -> String {
    if !existing.iter().any(|(n, _)| n == base) {
        return base.to_string();
    }
    for i in 2..1000 {
        let cand = format!("{base}{i}");
        if !existing.iter().any(|(n, _)| n == &cand) {
            return cand;
        }
    }
    format!("{base}_new")
}

pub(crate) fn sanitize_ident(s: &str) -> String {
    let mut out = String::new();
    for ch in s.trim().chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if out.is_empty() && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        }
    }
    out
}

pub(crate) fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[allow(dead_code)]
fn _keep_imports(_: &NormalizedFile, _: &PreviewFace) {}
