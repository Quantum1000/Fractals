//! Visual Fractal Studio — interactive Tile/Partition geometry editor,
//! visual Rule/Alignment/Action editor, Click-to-Inspect fractal debugger,
//! and live bidirectional `.frac` code editor.

pub mod blueprint_canvas;
pub mod constructions;
pub mod context_tree;
pub mod geom_editor;
pub mod inspector;
pub mod rule_editor;
pub mod warp_ui;

use std::collections::HashMap;
use std::sync::Arc;

use frac_lang::api::{
    compile, normalize, parse, print_file, resolve_file_geometry_preview, CompiledProgram, File,
    NormalizeError, NormalizedFile, ParseError, PickedTile, SlotVal,
};

pub use geom_editor::GeomEditorState;
pub use inspector::InspectorState;
pub use rule_editor::RuleEditorState;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StudioTab {
    Design,
    Inspector,
    Code,
}

/// Which workspace occupies the main CentralPanel when Studio is open.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StudioMainView {
    /// Unified Partition/Tile Blueprint Canvas in main window; live GPU fractal in docked preview.
    Blueprint,
    /// Full-window live GPU fractal render; compact Studio inspector in side panel.
    Fractal,
}

/// Completely empty `.frac` pattern source for "+ New → Empty Pattern".
pub const EMPTY_PATTERN_SOURCE: &str = "";

/// Starter `.frac` templates for the "+ New" menu.
pub const STARTER_TEMPLATES: &[(&str, &str)] = &[
    (
        "Square Subdivision",
        r#"tile square {
    sides 4
    canonical (0, 0) (1, 0) (1, 1) (0, 1)
}

partition square.quads {
    edge bot = (0.5, 0)
    edge right = (1, 0.5)
    edge top = (0.5, 1)
    edge left = (0, 0.5)
    interior mid = (0.5, 0.5)

    cut bot -- mid
    cut right -- mid
    cut top -- mid
    cut left -- mid

    child 0 = bl : square
    child 1 = tl : square
    child 2 = br : square
    child 3 = tr : square
}

struct Interval {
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
        c0: color = rgb(0.08, 0.12, 0.25)
        c1: color = rgb(0.95, 0.72, 0.25)
    }
    state {
        u: Interval
    }
    shade {
        rgba(lerp(c0, c1, u.mid()), 1.0)
    }
}

pattern {
    root square
    use Gradient as pal
    shade pal

    rule square -> square.quads {
        child bl, tr { pal.u.step_in(0.55) }
        child tl, br { pal.u.step_out(0.45); alignment = d4.r90 }
    }
}
"#,
    ),
    (
        "Triangle Spiral",
        r#"tile tri {
    sides 3
    canonical (0, 0) (1, 0) (0, 1)
}

partition tri.split3 {
    edge a = (0.5, 0)
    edge b = (0, 0.5)
    edge c = (0.5, 0.5)

    cut a -- b
    cut b -- c
    cut c -- a

    child 0 = corner : tri
    child 1 = center : tri
    child 2 = top : tri
    child 3 = right : tri
}

struct Interval {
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

scheme Palette {
    params {
        dark: color = rgb(0.05, 0.10, 0.28)
        bright: color = rgb(1.0, 0.85, 0.40)
    }
    state {
        tone: Interval
    }
    shade {
        rgba(lerp(dark, bright, tone.mid()), 1.0)
    }
}

pattern {
    root tri
    use Palette as pal
    shade pal

    rule tri -> tri.split3 {
        child center { pal.tone.step_out(0.4); alignment = d3.r120 }
        child !center { pal.tone.step_in(0.6) }
    }
}
"#,
    ),
];

/// Outcome of re-parsing & compiling after a Studio edit.
pub struct DocSyncOutcome {
    pub new_program: Option<Arc<CompiledProgram>>,
    pub parse_errors: Vec<ParseError>,
    pub norm_errors: Vec<NormalizeError>,
}

const MAX_UNDO: usize = 64;

/// Full Visual Fractal Studio state synced bidirectionally with `.frac` source.
pub struct StudioState {
    pub open: bool,
    pub main_view: StudioMainView,
    pub tab: StudioTab,

    /// Current live `.frac` source text (single source of truth).
    pub source: String,
    /// Latest parsed AST (present whenever `source` parses, even if normalization fails mid-edit).
    pub parsed_file: Option<File>,
    /// Latest successfully normalized file (drives symmetry tables, scheme introspection, etc.).
    pub normalized: Option<NormalizedFile>,

    pub parse_errors: Vec<ParseError>,
    pub norm_errors: Vec<NormalizeError>,

    pub undo_stack: Vec<String>,
    pub redo_stack: Vec<String>,
    pub dirty: bool,

    /// Sub-editor states.
    pub geom: GeomEditorState,
    pub rules: RuleEditorState,
    pub inspector: InspectorState,
}

impl Default for StudioState {
    fn default() -> Self {
        Self {
            open: true,
            main_view: StudioMainView::Fractal,
            tab: StudioTab::Design,
            source: String::new(),
            parsed_file: None,
            normalized: None,
            parse_errors: Vec::new(),
            norm_errors: Vec::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            dirty: false,
            geom: GeomEditorState::default(),
            rules: RuleEditorState::default(),
            inspector: InspectorState::default(),
        }
    }
}

impl StudioState {
    /// Load a brand-new `.frac` source string, resetting undo history and editor selections.
    pub fn load_fresh(&mut self, source: String) -> DocSyncOutcome {
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.dirty = false;
        self.inspector.picked = None;
        self.inspector.selected_depth = None;
        self.geom.reset_selection();
        self.rules.reset_selection();
        self.source = source;
        self.reparse_and_compile()
    }

    /// Push the current source onto the undo stack (coalescing identical consecutive snapshots).
    pub fn push_undo_snapshot(&mut self) {
        if self.undo_stack.last().map(|s| s.as_str()) == Some(self.source.as_str()) {
            return;
        }
        self.undo_stack.push(self.source.clone());
        if self.undo_stack.len() > MAX_UNDO {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    /// Replace `source` from the code editor or an AST mutation and recompile.
    pub fn apply_source_edit(&mut self, new_source: String, push_undo: bool) -> DocSyncOutcome {
        if new_source == self.source {
            return DocSyncOutcome {
                new_program: None,
                parse_errors: self.parse_errors.clone(),
                norm_errors: self.norm_errors.clone(),
            };
        }
        if push_undo {
            self.push_undo_snapshot();
        }
        self.source = new_source;
        self.dirty = true;
        self.reparse_and_compile()
    }

    /// Apply an in-place AST mutation to `parsed_file`, pretty-print back to `.frac`, and recompile.
    pub fn mutate_ast(
        &mut self,
        push_undo: bool,
        mutator: impl FnOnce(&mut File) -> bool,
    ) -> Option<DocSyncOutcome> {
        let mut file = self.parsed_file.clone()?;
        if !mutator(&mut file) {
            return None;
        }
        let formatted = print_file(&file);
        Some(self.apply_source_edit(formatted, push_undo))
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn undo(&mut self) -> Option<DocSyncOutcome> {
        let prev = self.undo_stack.pop()?;
        self.redo_stack.push(self.source.clone());
        self.source = prev;
        self.dirty = true;
        Some(self.reparse_and_compile())
    }

    pub fn redo(&mut self) -> Option<DocSyncOutcome> {
        let next = self.redo_stack.pop()?;
        self.undo_stack.push(self.source.clone());
        self.source = next;
        self.dirty = true;
        Some(self.reparse_and_compile())
    }

    pub fn format_source(&mut self) -> Option<DocSyncOutcome> {
        let file = self.parsed_file.as_ref()?;
        let formatted = print_file(file);
        Some(self.apply_source_edit(formatted, true))
    }

    pub fn set_picked(&mut self, picked: Option<PickedTile>) {
        self.inspector.selected_depth = picked
            .as_ref()
            .and_then(|p| p.ancestry.len().checked_sub(1));
        self.inspector.picked = picked;
    }

    fn reparse_and_compile(&mut self) -> DocSyncOutcome {
        let (file, parse_errs) = parse(&self.source);
        if !parse_errs.is_empty() {
            self.parse_errors = parse_errs.clone();
            self.norm_errors.clear();
            // Keep previous `parsed_file` & `normalized` so visual editors stay usable.
            return DocSyncOutcome {
                new_program: None,
                parse_errors: parse_errs,
                norm_errors: Vec::new(),
            };
        }
        self.parse_errors.clear();
        self.parsed_file = Some(resolve_file_geometry_preview(&file));

        match normalize(file) {
            Err(errs) => {
                self.norm_errors = errs.clone();
                DocSyncOutcome {
                    new_program: None,
                    parse_errors: Vec::new(),
                    norm_errors: errs,
                }
            }
            Ok(nf) => {
                self.norm_errors.clear();
                let compiled = compile(&nf).map(Arc::new);
                self.normalized = Some(nf);
                DocSyncOutcome {
                    new_program: compiled,
                    parse_errors: Vec::new(),
                    norm_errors: Vec::new(),
                }
            }
        }
    }
}

/// Merge previously-edited uniform values into a newly compiled program's
/// default uniforms whenever `(name, type)` matches.
pub fn preserve_uniform_values(
    old_prog: Option<&CompiledProgram>,
    old_vals: &[SlotVal],
    new_prog: &CompiledProgram,
) -> Vec<SlotVal> {
    let mut vals = new_prog.default_uniforms();
    let Some(old) = old_prog else {
        return vals;
    };
    let old_map: HashMap<(&str, String), &SlotVal> = old
        .uniforms
        .iter()
        .filter_map(|u| old_vals.get(u.id).map(|v| ((u.name.as_str(), u.ty.to_string()), v)))
        .collect();
    for u in &new_prog.uniforms {
        if let Some(&prev) = old_map.get(&(u.name.as_str(), u.ty.to_string())) {
            vals[u.id] = prev.clone();
        }
    }
    vals
}

/// Helper: convert byte offset in `source` to 1-based `(line, col)`.
pub fn offset_to_line_col(source: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(source.len());
    let mut line = 1usize;
    let mut col = 1usize;
    for (idx, ch) in source.char_indices() {
        if idx >= clamped {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}
