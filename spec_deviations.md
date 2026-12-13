# Spec Deviations

Where the implementation diverges from
[frac_language_spec.md](frac_language_spec.md). This is a working list,
not a roadmap — entries may be implemented, retracted, or reinterpreted
at any time.

## Unimplemented

### §4.3 Affine-Invariant Matching in Partition Topology

The topology pass (§4.3) should match faces by computing their affine
invariants and comparing against each tile's stored invariants. The
current implementation calls `fit_affine_to_polygon` directly, which is
semantically equivalent (affine-fit succeeds iff invariants match) but
does not use the stored `NormalizedTile.invariants` as the spec describes.

### §3.4 / §7.5.1 Class-Level Semantics (Partition and Rule Bodies)

The parser now accepts `partition tile.class.name { … }` and
`rule tile.class { … }` and stores `tile_is_class: bool` on
`PartitionDecl` and `RuleDecl`. The normalizer does not yet act on this
flag:

- A class-headed partition is still applied only to the named tile, not
  to all tiles in its affine class.
- A class-level rule (`rule tile.class { … }`) is not yet used as a
  fallback for other tiles in the class.

### §7.5.4 Child-Injection Tile Override

`tile = expr` in child injection blocks is parsed and stored as
`ChildInjection.tile_override`, but the normalizer rejects it as
`Unsupported` rather than propagating it to child tile-type selection.

The partition-header form (§4.6: `child N = name : tile` /
`child N : tile`) *is* implemented — `topology.rs` uses the override to
disambiguate when multiple tiles share the same affine class (e.g.
`cut_tri` vs `corner_tri` in `gold_spiral.frac`). What remains
unimplemented for both forms is the `SlotTileClassMismatch` validation,
which only becomes observable once classes have multiple members.

### §8 Slot Order — Static Validation

`slot_order` is parsed, type-checked (must be `perm` or `group_elem`),
and executed in source order in both the reference evaluator and the
compiled VM (including `TileClassRef::All`, `Tile`, and `Class` with
claiming semantics). The `§8.4` static validity checks
(`SlotOrderLengthMismatch`, `SlotOrderUnusedTile`,
`SlotOrderUnusedClass`, `SlotOrderClassMismatch`) are not yet
implemented.

### Canonical Rewrite on Save

The spec and [frac_lang_doc.md](frac_lang_doc.md) state that the
normalizer sorts declarations canonically "on save". This is not wired
up: the LSP
([frac_lang/frac_lang_lsp/src/main.rs](frac_lang/frac_lang_lsp/src/main.rs))
advertises only `text_document_sync` and `hover_provider` — no
`documentFormattingProvider`, no `will_save`/`did_save` handler. The
`printer` module exists
([frac_lang/src/printer.rs](frac_lang/src/printer.rs)) but is not
invoked by the editor, so source files are never rewritten.

### §5.2 DuplicatePattern Error

More than one `pattern` block in a file is not yet reported as an error.
The second block silently overwrites the first during evaluation.

## Errors

*(none recorded; add as they arise)*
