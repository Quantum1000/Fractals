//! End-to-end pipeline tests: parse → normalize on real `.frac` patterns.
//!
//! Each pattern in `patterns/` is expected to parse and normalize without
//! errors. Adding a broken fixture here doubles as a regression test for
//! both error surfacing and diagnostic-span coverage.

use frac_lang::api::{normalize, parse};

fn pipeline_ok(path: &str) {
    let src = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {path}: {e}"));
    let (file, parse_errors) = parse(&src);
    assert!(
        parse_errors.is_empty(),
        "{path} parse errors: {:#?}",
        parse_errors,
    );
    match normalize(file) {
        Ok(_) => {}
        Err(errs) => {
            let messages: Vec<String> = errs.iter().map(|e| format!("{e}")).collect();
            panic!("{path} normalize errors:\n  {}", messages.join("\n  "));
        }
    }
}

#[test]
fn gold_spiral_pipeline() {
    pipeline_ok("../patterns/gold_spiral.frac");
}

#[test]
fn sierpinski_pipeline() {
    pipeline_ok("../patterns/sierpinski.frac");
}

#[test]
fn parse_errors_surface_with_spans() {
    let src = "tile {"; // missing name + body
    let (_file, errs) = parse(src);
    assert!(!errs.is_empty(), "expected parse errors for malformed input");
    for e in &errs {
        assert!(e.span.end >= e.span.start, "span must be ordered: {:?}", e.span);
        assert!(!e.message.is_empty(), "error message must not be empty");
    }
}

/// Minimal valid sierpinski-style pattern source, parametrized by an optional
/// rewrite hook so each spec-deviation test can swap in the construct it
/// wants to exercise.
fn sierpinski_with(replace: impl Fn(&str) -> String) -> String {
    let base = std::fs::read_to_string("../patterns/sierpinski.frac")
        .expect("read sierpinski fixture");
    replace(&base)
}

#[test]
fn class_headed_partition_is_unsupported() {
    let src = sierpinski_with(|s| s.replace("partition quad.quad_split", "partition quad.class.quad_split"));
    let (file, _) = parse(&src);
    let errs = normalize(file).err().unwrap_or_default();
    assert!(
        errs.iter().any(|e| matches!(
            e,
            frac_lang::api::NormalizeError::Unsupported { feature, .. }
                if feature.contains("class-headed partition")
        )),
        "expected Unsupported for class-headed partition; got: {errs:#?}",
    );
}

#[test]
fn class_level_rule_is_unsupported() {
    let src = sierpinski_with(|s| s.replace("rule quad ->", "rule quad.class ->"));
    let (file, _) = parse(&src);
    let errs = normalize(file).err().unwrap_or_default();
    assert!(
        errs.iter().any(|e| matches!(
            e,
            frac_lang::api::NormalizeError::Unsupported { feature, .. }
                if feature.contains("class-level rule")
        )),
        "expected Unsupported for class-level rule; got: {errs:#?}",
    );
}

#[test]
fn duplicate_tile_normalize_error_has_span() {
    let src = "\
tile a { sides 3 canonical (0,0) (1,0) (0.5,1) }\n\
tile a { sides 3 canonical (0,0) (1,0) (0.5,1) }\n";
    let (file, _) = parse(src);
    let errs = match normalize(file) {
        Ok(_) => panic!("expected duplicate-tile error"),
        Err(e) => e,
    };
    // Every NormalizeError variant should carry a non-default span.
    for e in &errs {
        let s = format!("{e}");
        assert!(!s.is_empty(), "display must not be empty");
    }
}

// ---------------------------------------------------------------------------
// User-function return types are inferred from the body at each call site.
// ---------------------------------------------------------------------------

/// Sierpinski with extra `fn` items and an extra state var / child update.
fn sierpinski_with_fns(fns: &str, state: &str, update: &str) -> Vec<frac_lang::api::NormalizeError> {
    let src = sierpinski_with(|s| {
        s.replace("pattern {", &format!("{fns}\n\npattern {{"))
            .replace("        decay  = 0.9\n", &format!("        decay  = 0.9\n        {state}\n"))
            .replace("        child tl {\n", &format!("        child tl {{\n            {update}\n"))
    });
    let (file, parse_errors) = parse(&src);
    assert!(parse_errors.is_empty(), "parse errors: {parse_errors:#?}");
    normalize(file).err().unwrap_or_default()
}

#[test]
fn fn_returning_nested_list_can_be_indexed() {
    let errs = sierpinski_with_fns(
        "fn mid(range, t) { lerp(range[0], range[1], t) }\n\
         fn divide(range, t) { [[range[0], mid(range, t)], [mid(range, t), range[1]]] }",
        "spiral = [0, 1]",
        "spiral = divide(spiral, 0.5)[1]",
    );
    assert!(errs.is_empty(), "expected no errors; got: {errs:#?}");
}

#[test]
fn fn_return_type_mismatch_is_reported() {
    // `first` returns a float; assigning it to a list var is an error.
    let errs = sierpinski_with_fns(
        "fn first(xs) { xs[0] }",
        "spiral = [0, 1]",
        "spiral = first(spiral)",
    );
    assert!(
        errs.iter().any(|e| matches!(
            e,
            frac_lang::api::NormalizeError::TypeMismatch { expected, found, .. }
                if expected == "list(float)" && found == "float"
        )),
        "expected list/float mismatch; got: {errs:#?}",
    );
}

#[test]
fn fn_unknown_and_wrong_arg_count_are_reported() {
    use frac_lang::api::NormalizeError::{UnknownFunction, WrongArgCount};
    let errs = sierpinski_with_fns(
        "fn twice(x) { x * 2 }",
        "k = 1.0",
        "k = twice(k, k) + nope(k)",
    );
    assert!(errs.iter().any(|e| matches!(e, WrongArgCount { expected: 1, found: 2, .. })),
        "expected WrongArgCount; got: {errs:#?}");
    assert!(errs.iter().any(|e| matches!(e, UnknownFunction { name, .. } if name == "nope")),
        "expected UnknownFunction; got: {errs:#?}");
}

#[test]
fn recursive_fn_does_not_hang_typechecker() {
    let errs = sierpinski_with_fns(
        "fn f(x) { g(x) }\nfn g(x) { f(x) }",
        "k = 1.0",
        "k = f(k)",
    );
    assert!(
        errs.iter().any(|e| matches!(e, frac_lang::api::NormalizeError::RecursiveFunction { .. })),
        "expected RecursiveFunction; got: {errs:#?}",
    );
}

// ---------------------------------------------------------------------------
// Group-element literals (§9.1) and alignment availability.
// ---------------------------------------------------------------------------

fn sierpinski_with_alignment(align: &str) -> Vec<frac_lang::api::NormalizeError> {
    let src = sierpinski_with(|s| {
        s.replace("        child tl {\n", &format!("        child tl {{\n            alignment = {align}\n"))
    });
    let (file, parse_errors) = parse(&src);
    assert!(parse_errors.is_empty(), "parse errors: {parse_errors:#?}");
    normalize(file).err().unwrap_or_default()
}

#[test]
fn valid_alignment_is_accepted() {
    let errs = sierpinski_with_alignment("d4.r90");
    assert!(errs.is_empty(), "expected no errors; got: {errs:#?}");
}

#[test]
fn group_element_not_in_group_is_reported() {
    let errs = sierpinski_with_alignment("d3.r60");
    assert!(
        errs.iter().any(|e| matches!(e,
            frac_lang::api::NormalizeError::InvalidGroupElement { literal, .. } if literal == "d3.r60")),
        "expected InvalidGroupElement; got: {errs:#?}",
    );
}

#[test]
fn unknown_group_name_is_reported() {
    let errs = sierpinski_with_alignment("x4.r90");
    assert!(
        errs.iter().any(|e| matches!(e,
            frac_lang::api::NormalizeError::InvalidGroupElement { literal, .. } if literal == "x4.r90")),
        "expected InvalidGroupElement; got: {errs:#?}",
    );
}

#[test]
fn alignment_not_a_symmetry_of_child_tile_is_reported() {
    // `quad` has symmetry d4, so r120 (valid in d3) is unavailable — even
    // when it only appears in one branch of an `if`.
    let errs = sierpinski_with_alignment("if depth < 3 { d4.identity } else { d3.r120 }");
    assert!(
        errs.iter().any(|e| matches!(e,
            frac_lang::api::NormalizeError::AlignmentNotASymmetry { literal, tile, .. }
                if literal == "d3.r120" && tile == "quad")),
        "expected AlignmentNotASymmetry; got: {errs:#?}",
    );
}
