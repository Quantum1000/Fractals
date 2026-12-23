pub mod ast;
pub mod lexer;
pub mod parser;
pub mod printer;
pub mod normalizer;
pub mod evaluator;
pub mod compiler;
pub mod warp;

/// Stable public surface for downstream consumers (GUI, LSP, tests, tools).
///
/// External code should prefer importing from `frac_lang::api::*` over the
/// underlying module paths. The submodules above remain `pub` for now because
/// the LSP's hover layer reaches into deeper AST / normalizer types that the
/// facade intentionally does not re-export.
pub mod api {
    pub use crate::ast::{
        File, GeomBinOp, GeomPoint, GeomScalar, GeomVertRef, ParseError, Span, Spanned,
    };
    pub use crate::parser::{parse, parse_geom_point_str, parse_geom_scalar_str};
    pub use crate::printer::{fmt_geom_point, fmt_geom_scalar, print_file};
    pub use crate::normalizer::{
        eval_standalone_scalar, normalize, preview_partition, resolve_file_geometry,
        resolve_file_geometry_preview, ChildInfo, GroupPermEntry, LeafChannel, NormalizeError,
        NormalizedField, NormalizedFile, NormalizedMethod, NormalizedParam, NormalizedPartition,
        NormalizedScheme, NormalizedStruct, NormalizedTile, ParamStage, PartitionPreview,
        PatternInterface, PreviewFace, Type,
    };
    pub use crate::evaluator::{evaluate, EvalConfig, RenderTree, Value};
    pub use crate::compiler::{
        compile, compute_blueprint_warp_context, eval_root_warp_op, evaluate_batches,
        evaluate_pixel_exact, evaluate_shaded_preview, evaluate_shaded_preview_warped,
        evaluate_task, evaluate_task_cancelable, evaluate_task_streaming,
        evaluate_task_with_counter, expand_seed_tasks, pick_tile_at,
        render_reference_option_a_rgba, trace_child_path_slots, triangulate_polygon,
        BlueprintWarpContext, CompiledProgram, CompiledUniform, EvalScratch, EvalTask,
        EvalViewport, FastEvalConfig, GpuShadePlan, IncrementalEvaluator, PickedStep, PickedTile,
        RenderBatches, ShadedPreviewPoly, SizeMetric, SlotVal, TileInstance, WarpedAncestorContext,
        WarpedVertex,
    };
    pub use crate::warp::{
        tessellate_warped_polygon, ClipShape, CurveEdge, DiffMetrics, WarpChain, WarpOp,
    };
}
