# Language Specification: `.frac` Format

A text-first language for hierarchical substitution tilings. Source files
are *normalized in-place* before any rendering or evaluation: the
normalizer is a hard gate, and downstream tools consume a `NormalizedFile`
rather than the raw AST.

**File extension**: `.frac`

---

## 1. Lexical Conventions

```
# Line comments run to end-of-line
Identifiers:        [a-zA-Z_][a-zA-Z0-9_]*
Tile.partition:     tile_name.partition_name        # partition declarations
Tile.class:         tile_name.class                 # affine-class reference
Group.element:      group_name.element_name         # group-element literals
Child.field:        child.field                     # geometric child access
Field / method:     expr.field, expr.method(...)    # vector, struct, scheme access
Range bounds:       lo..hi                          # inclusive UI range hint
Statement sep:      ;                               # optional between statements
Numbers:            standard float / integer literals
```

Whitespace is non-significant except as a token separator. Semicolons (`;`)
are optional between statements so multiple statements may appear on one line.

---

## 2. Top-Level Items

A file contains zero or more items in any order:

1. `tile` — declare a tile shape
2. `partition` — declare a subdivision of a tile (or tile class)
3. `struct` — declare a pure value type with fields and methods
4. `scheme` — declare a reusable state/shading abstraction (`params`, `state`, `on_split`, methods, `shade`)
5. `fn` — declare a pure helper function
6. `pattern` — declare the root state machine (at most one per file)

The normalizer sorts items into a canonical order on save (`tile`, `partition`,
`struct`, `scheme`, `fn`, `pattern`). No semantic data is written back into
the source.

---

## 3. Tiles

```frac
tile quad {
    sides 4
    canonical (0,0) (1,0) (1,1) (0,1)
    symmetry d4         # optional
}
```

### 3.1 Fields

- **`sides N`** — must equal the number of vertices in `canonical`.
- **`canonical (x,y) (x,y) …`** — vertices in CCW order. The polygon must
  be non-degenerate (the first three vertices must be non-collinear).
- **`symmetry`** *(optional)* — declared symmetry group. Accepted values:
  `trivial`, `c1`…`cn`, `d1`…`dn`. If omitted the normalizer infers it
  under affine equivalence (§3.3). If declared, the normalizer verifies
  the declaration is a subgroup of the inferred group and emits
  `InconsistentSymmetry` otherwise.

Every declared `tile` must have at least one `partition` whose head names
that tile. A tile with no partition has no defined substitution behavior
and is rejected with `TileWithoutPartition`. Termination of recursion
must be expressed explicitly (e.g. via state-guarded rules in the
pattern), never implicitly by omitting a partition.

### 3.2 Symmetry — Affine Semantics

Symmetry is defined under **affine equivalence**. A vertex permutation π
is a symmetry of a polygon iff there exists an affine map (2D linear +
translation, `det ≠ 0`) sending vertex `i` to vertex `π(i)` for every i.

Consequences:

- Every non-degenerate triangle has **D3** symmetry.
- Every non-degenerate parallelogram (rhombus, rectangle, square) has
  **D4** symmetry.
- An isoceles trapezoid has **D1**; a generic quadrilateral has
  **trivial**.

### 3.3 Affine Invariants

For each tile the normalizer computes a deterministic
`(2n − 6)`-tuple of real numbers — the **affine invariants** — that
uniquely identifies the polygon's affine equivalence class.

#### Construction

Given canonical vertices `v_0, …, v_{n-1}` (CCW):

1. Pick three reference vertices `(v_a, v_b, v_c)` along the cycle.
2. Compute the unique affine transform `T` sending
   `v_a → (0, 0)`, `v_b → (1, 0)`, `v_c → (0, 1)`.
3. Apply `T` to the remaining `n − 3` vertices, producing pairs
   `(α_i, β_i)` of affine coordinates in the basis
   `(v_a, v_b − v_a, v_c − v_a)`.
4. Concatenate the pairs into a `(2n − 6)`-tuple.

#### Canonicalization

Enumerate all `2n` valid starting labellings (n cyclic rotations × 2
orientations: forward and reversed). For each, perform steps 1–4 using
the first three vertices of that labelling as the basis. **Store the
lexicographically smallest resulting tuple.** This makes the invariants
independent of the polygon's starting vertex and CCW-vs-CW listing.

#### Contract

The numeric representation is fixed by the construction above. Consumers
rely on:

- **Affine equivalence ⇔ equal invariants**, within numeric tolerance.
- **O(n) comparison** between any two invariant tuples after their
  canonical forms are computed.

#### Examples

| Polygon                              | n | Invariants     |
|--------------------------------------|---|----------------|
| Any non-degenerate triangle          | 3 | `()`           |
| Unit square                          | 4 | `(-1, 1)`      |
| Any sheared parallelogram            | 4 | `(-1, 1)`      |
| Non-parallelogram quad `(0,0)(1,0)(1,1)(0,2)` | 4 | `(-2, 1)` |

### 3.4 Affine Classes

Tiles with equal affine invariants belong to the same **affine class**.
A tile name followed by `.class` refers to its class:

```frac
quad.class       # the affine class containing tile `quad`
tri.class        # the affine class containing tile `tri`
```

Two references to the same class (via different tile-name prefixes)
denote the same class. The class is the equivalence "everything in this
shape, up to affine transformation".

Affine classes have the following roles:

- **Partition matching** (§4.3): a face polygon matches the first
  declared tile of the same class.
- **Class-level rules** (§7.6): a `rule tile.class { … }` applies to
  every tile in the class.
- **Class-level slot_order** (§8): permutes children of the class.
- **Hover display**: the LSP shows each tile's invariant tuple, so the
  author can see at a glance which tiles share a class.

The invariants are also a cache: matching, rule selection, and
slot-order class lookup all key off the same tuple.

### 3.5 Tile Storage Layout

Each `NormalizedTile` stores:

```rust
NormalizedTile {
    symmetry:   SymmetryGroup,         // affine, §3.2
    invariants: Vec<f64>,              // §3.3; length = max(0, 2n − 6)
    group_perm: Vec<GroupPermEntry>,   // §9.4
}
```

---

## 4. Partitions

```frac
partition quad.quad_split {
    edge m_s = (0.5, 0)
    edge m_e = (1, 0.5)
    edge m_n = (0.5, 1)
    edge m_w = (0, 0.5)
    interior center = (0.5, 0.5)

    cut m_s -- center
    cut m_e -- center
    cut m_n -- center
    cut m_w -- center

    child 0 = top_left           # bind a human name to the canonical index
    child 1 = top_right
    # …
}
```

Partition heads may name a specific tile (`partition quad.split { … }`)
or an affine class (`partition quad.class.split { … }`). A class-headed
partition applies to any tile in that class; its cuts are interpreted
relative to the actual tile's canonical polygon via affine pull-back.

### 4.1 Vertices

Three vertex kinds:

- **`edge name = (x, y)`** — a point on the parent's boundary.
- **`interior name = (x, y)`** — a point strictly inside the parent.
- Parent's canonical vertices are implicit and referenced as
  `v0, v1, …`.

### 4.2 Cuts

`cut a -- b` declares a straight segment between two named vertices.
Cuts may cross; the normalizer adds implicit vertices at every
intersection and re-embeds the resulting planar graph.

### 4.3 Tile-Type Matching for Faces

Before matching, **consecutive colinear vertices on a face boundary
are collapsed**. A vertex introduced by a cut that meets a face along
a straight edge (the incoming and outgoing edges at that vertex are
colinear) is not counted toward the face's arity. A corner cut across
a quad therefore yields a 3-vertex triangle and a 5-vertex pentagon,
not two quads. The collapse is per-face: the underlying planar graph
is unchanged, so neighboring faces that need the vertex still see it.

Each interior face of the cut graph is then assigned a tile type:

1. Compute the face polygon's affine invariants (§3.3).
2. Walk declared tiles in **source declaration order**.
3. The first tile whose invariants match wins. The face polygon's
   anchor vertex is determined by the affine fit
   (§4.4).
4. If no tile matches, emit `NoTileMatch`.

This means two tiles sharing an affine class are equally good matches
for any face of that class; the first declared tile wins. To override,
use slot-level tile assignment (§4.6).

### 4.4 Anchor Vertex and Affine Transform

For each matched face the normalizer records:

- The **anchor vertex** — which face vertex corresponds to canonical
  vertex 0 of the matched tile.
- The **affine transform** mapping the tile's canonical polygon to the
  face polygon.

Combined, these determine how state and alignment propagate from the
rule into the child.

### 4.5 Child Indexing

Faces are numbered `0..k` in canonical order (centroid x then y).
Authors may bind names to indices with `child N = name`. Indices are
the canonical *pre-permutation* indexing — they remain stable when
`slot_order` rearranges geometric placement.

### 4.6 Explicit Slot Tile Assignment *(optional)*

By default, each slot's tile type is the result of §4.3 — first
declared tile in the affine class. Authors may override:

```frac
partition quad.quad_split {
    # … vertices and cuts …

    child 0 = top_left : tri        # type override, optional name binding
    child 1 = top_right : tri_alt   # tri_alt must be in the same affine class
}
```

The override must be a tile in the same affine class as the slot's
class (otherwise: `SlotTileClassMismatch` error). If only a class match
is needed without naming, the comma form `child 0 : tri` is permitted.

The slot's default tile type can also be overridden dynamically in a
rule's child-injection block (§7.3.4).

---

## 5. Scopes and Identifier Rules

Identifiers live in named scopes. Within a single scope, no two
identifiers may share a name. Cross-scope shadowing is generally
disallowed unless explicitly noted.

### 5.1 Scopes

| Scope                | Identifiers introduced                         | Parent                   |
|----------------------|------------------------------------------------|--------------------------|
| **File**             | tile, partition, struct, scheme, function, pattern | —                    |
| **Tile**             | (none — `canonical`, `sides`, etc. are keywords) | File                   |
| **Partition**        | edge / interior vertex names; child names      | File                     |
| **Struct**           | field names, method names                      | File                     |
| **Scheme**           | param names, state variable names, method names| File                     |
| **Pattern**          | param names, `use` aliases, state variable names| File                    |
| **Function / Method**| parameter names, local `let` bindings          | File / Struct / Scheme   |
| **Rule body**        | (none — assigns to inherited state)            | Pattern                  |
| **Substitution body**| local `let` bindings                           | Rule body                |
| **Child injection**  | local `let` bindings                           | Substitution body        |

Pattern `params`, `use` aliases, and `state` variables are visible inside every
rule, substitution, child injection, and inline `shade` block. Inside a `struct`
or `scheme` method, that type's own fields/params/state are directly in scope.
`let` bindings are scoped to their enclosing block and do not persist into tile
state.

### 5.2 Duplicate-Name Rules

The normalizer rejects:

- Two `tile` declarations with the same name (`DuplicateTile`).
- Two `partition` declarations with the same `tile_name.partition_name`
  pair (`DuplicatePartition`). Class-headed partitions
  (`tile_name.class.partition_name`) live in the same key space.
- Two `struct` declarations with the same name (`DuplicateStruct`).
- Two `scheme` declarations with the same name (`DuplicateScheme`).
- Two fields/params/state vars with the same name in a `struct` or `scheme`
  (`DuplicateField`).
- Two methods with the same name in a `struct` or `scheme` (`DuplicateMethod`).
- Two `fn` declarations with the same name (`DuplicateFunction`).
- More than one `pattern` block (`DuplicatePattern`).
- Two edge/interior/child names within a partition body
  (`DuplicateVertex`).
- Two parameters with the same name within a function or method
  (`DuplicateParameter`).
- Two names colliding across `params`, `use` aliases, and `state` within a
  `pattern` (`DuplicateState`).
- A `tile` declaration with no corresponding `partition`
  (`TileWithoutPartition`). See §3.1.

### 5.3 Cross-Scope Shadowing

Tile names, partition keys, struct/scheme type names, function names, and
variable names live in distinct namespaces and do not conflict with each other.
(E.g. a tile named `factor` does not collide with a state variable named
`factor`.) Within a function body, parameters see no outer state; within a
method body, parameters may reference the enclosing struct/scheme's fields and
state.

### 5.4 Reference Resolution

Inside an expression, a bare identifier resolves in this order:

1. Local `let` bindings and function/method parameters.
2. Enclosing `struct` fields or `scheme` `params`/`state` (inside a method, `on_split`, or `shade`).
3. Enclosing `pattern` `params`, `use` aliases, and `state` variables.
4. Tile names (yielding a `tile_ref` value, §10).

A reference that does not resolve in a checked context produces `UnknownVariable`
(or `InvalidGroupElement` for dotted literals like `x4.r90`).

---

## 6. Functions, Structs, and Schemes

### 6.1 Functions (`fn`)

```frac
fn blend(val: float, target: float, factor: float(0..1) = 0.5) -> float {
    let diff = target - val
    val + diff * factor
}
```

Pure expression functions: parameters in, value out. Type annotations, default
parameter values, return type annotations (`-> Type`), and leading `let`
bindings inside the body are all optional (untyped functions remain generic and
are checked per call-site signature). Call sites may pass positional or named
arguments (`blend(a, b, factor = 0.25)`). No recursion; the normalizer verifies
the function call graph is acyclic (`RecursiveFunction`).

### 6.2 Structs (`struct`)

```frac
struct Interval {
    lo: float = 0.0
    hi: float = 1.0

    mut fn step_in(t: float(0..1) = 0.5) {
        hi = lerp(lo, hi, t)
    }

    mut fn split(flip: bool, t: float(0..1) = 0.5) {
        if flip { step_out(t) } else { step_in(t) }
    }

    fn mid() -> float {
        (lo + hi) * 0.5
    }
}
```

A `struct` is a **pure value type** (copy-on-branch, no inheritance, no heap
identity or aliasing):

- **Fields**: `name [: Type] [= default]`. Struct fields may themselves have
  other `struct` types, provided containment is acyclic (`CyclicStruct`).
- **Default construction**: declaring `u: Interval` in a `state` block without
  `= ...` automatically constructs `Interval` from its field defaults.
- **Struct literals**: `Interval { lo = 0.0, hi = 0.5 }` (omitted fields use
  their defaults).
- **Pure methods (`fn`)**: return an expression (with optional `let`s). Callable
  in expression position (`u.mid()`); cannot mutate fields.
- **Mutating methods (`mut fn`)**: execute a sequence of statements (§7.5.3)
  mutating the receiver's fields in place (`u.step_in(0.3)`). Callable only in
  statement position; calling a `mut fn` in an expression or a pure `fn` as a
  statement produces `MutabilityMismatch`. Inside a `mut fn`, bare calls like
  `step_in(t)` invoke sibling `mut fn`s on the same receiver.

### 6.3 Schemes (`scheme`)

```frac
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
    }

    # Optional hook executed automatically before child rules on every split:
    # on_split { ... }

    # Pure (`fn`) and mutating (`mut fn`) methods operate on params + state.

    shade {
        let s = spiral.mid()
        let t = in.mid()
        rgba(lerp(lerp(out_spiral, in_spiral, s), lerp(out_edge, in_edge, s), t), 1.0)
    }
}
```

A `scheme` packages a reusable fractal state & shading abstraction with two
distinct lifetimes:

- **`params { ... }`** *(optional)* — immutable, pattern-wide uniforms (never
  copied per tile; assignable only as overrides in `use`). Attempting to assign
  to a `param` in a method, `on_split`, or rule is rejected with
  `ImmutableParam`. Type and range annotations (`color`, `float(0..1)`, `bool`)
  expose typed controls to UI tooling.
- **`state { ... }`** *(optional)* — per-tile evolving state (may include
  `struct` fields like `spiral: Interval`). Initializers may reference the
  scheme's `params` and earlier `state` variables.
- **`on_split { ... }`** *(optional)* — statement block executed automatically
  at the start of every substitution on every active scheme instance, before the
  rule's own tile-level statements and child blocks.
- **Methods (`fn` / `mut fn`)** — pure helpers and mutating operations that
  rules invoke on the scheme instance (e.g. `blend.mix(rgb(0.5, 0.5, 0.5))`).
- **`shade { ... }`** *(optional)* — expression block returning a non-nullable
  `color` or `vec4`, evaluated for leaf tiles (compiled to a GPU shader when
  hardware-accelerated).

---

## 7. Patterns and Rules

```frac
pattern {
    root gold_rect

    params { ... }                           # optional pattern-level uniforms
    use BilinearPalette as pal {             # optional scheme instantiations
        out_spiral = rgb(0.7, 0.5, 0.0)
    }
    state { ... }                            # optional local per-tile state

    shade pal                                # or `shade { ... }` or legacy `color (r, g, b, a)`

    rule gold_rect -> gold_rect.gold_split { … }
}
```

### 7.1 Params (`params`)

Optional pattern-level immutable uniforms (`name [: Type] = expr`). Like scheme
`params`, they are constant across the entire tree, non-nullable, and cannot be
mutated in rules (`ImmutableParam`).

### 7.2 Scheme Instantiation (`use`)

```frac
use SchemeName [as alias] [{
    param_name = expr
}]
```

Instantiates a declared `scheme` under `alias` (defaulting to `SchemeName` if
`as alias` is omitted). Any listed `param_name = expr` overrides the scheme's
default `param` value; unknown names produce `UnknownParam`. Multiple schemes
may be instantiated side by side in the same `pattern`.

### 7.3 State (`state`)

```frac
state {
    r      = 0.0            # inferred float, non-nullable
    u:       Interval       # default-constructed struct, non-nullable
    tag:     float?         # explicitly nullable (starts as `none`)
    legacy                  # untyped without initializer → `none` at root
}
```

The `state` block is optional when all state lives inside `use`d schemes.
Variables declared with an initializer (or a non-nullable `struct` type) are
non-nullable; variables without an initializer (other than default-constructed
structs) or annotated with `?` are nullable (`Option<T>`). Children inherit all
state (including scheme instances) by value.

### 7.4 Shade and Legacy Color (`shade` / `color`)

Every `pattern` must specify how leaf tiles produce an RGBA color using one of
three forms:

1. **`shade alias`** — delegates directly to a `use`d scheme's `shade` block
   (rejected with `MissingShade` if that scheme defines no `shade`).
2. **`shade { ... }`** — inline expression block (with optional `let`s) returning
   a non-nullable `color` or `vec4`. May read pattern `params`, `state`, scheme
   members/pure methods, geometric inputs, and tile-local `local` (`vec2`).
3. **`color (r, g, b, a)`** *(v1 legacy form)* — four non-nullable `float`
   expressions. Fully supported for backward compatibility.

If the typechecker proves nullability `yes` for any shade/color result, the
normalizer rejects the file (`NullableColor`).

### 7.5 Rules

#### 7.5.1 Heading

```frac
rule quad           { … }        # specific tile
rule quad.class     { … }        # entire affine class
rule quad -> quad.split { … }    # shorthand for single substitution
```

A class-level rule applies to every tile in the class, used as a fallback when
no tile-specific rule exists. Two rules with overlapping applicability (e.g. a
tile rule plus its class rule) are allowed: the tile-specific rule wins.

#### 7.5.2 Body

A rule body must terminate in a substitution `-> tile.partition { … }` or
`-> tile.class.partition { … }`. Decision trees with `if/else` are permitted
around substitutions.

#### 7.5.3 Substitution Block & Statements

```frac
-> cut_tri.cut_more {
    # Optional tile-level statements (run after scheme `on_split` hooks):
    # let k = 0.5
    # blend.decay_step()

    child corner, inner       { pal.in.step_out(0.2); alignment = d3.r120 }
    child left_cut, right_cut { pal.in.step_in(0.9) }
    child left_cut            { pal.spiral.step_in(0.5) }
    child right_cut           { pal.spiral.step_out(0.5) }
}
```

Four statement forms are permitted in `mut fn`, `on_split`, substitution
tile-level blocks, and `child` blocks:

- **`let name = expr`** — block-scoped immutable local binding.
- **`lvalue = expr`** — assignment to a state variable or nested mutable field
  (e.g. `r = ...`, `pal.depth_r = ...`, `pal.u.lo = ...`, `v.x = ...`).
- **`[lvalue.]method(args...)`** — mutating method (`mut fn`) call on a struct
  or scheme (or on `self` inside a `mut fn`/`on_split`). Supports positional
  and named arguments (`rate = 0.1`).
- **`if cond { stmts } [else [if ...] { stmts }]`** — statement-level
  conditional.

Execution order on each substitution:

1. Every `use`d scheme's `on_split` block runs (in `use` declaration order).
2. Tile-level statements in the substitution block run sequentially.
3. For each child, inherited state is copied and **every matching `child` block**
   executes sequentially in source order.

#### 7.5.4 Child Selectors & Injections

Each `child` block targets an arbitrary subset of canonical children:

| Selector form               | Targets                                           |
|-----------------------------|---------------------------------------------------|
| `child name` / `child N`    | A single child by author name or canonical index  |
| `child a, b, 2`             | Explicit comma-separated subset of children       |
| `child *`                   | All children of the partition                     |
| `child !c` / `child !a, b`  | Complement — every child *except* those listed    |

Multiple `child` blocks may match the same child; their statements compose
sequentially in source order (and if multiple matching blocks set `alignment` or
`tile`, the last one wins).

Inside a `child` block, alongside statements, authors may set two special slots:

| Field         | Type         | Effect                                            |
|---------------|--------------|---------------------------------------------------|
| `alignment`   | `group_elem` | Override the child's affine orientation (§9.4)    |
| `tile`        | `tile_ref`   | Override the child's tile type (must be in class) |

The `tile` override allows static or expression-driven tile selection:

```frac
child 0 { tile = if depth < 3 { quad } else { rhombus } }
```

The chosen tile must be in the slot's affine class (otherwise
`TileClassMismatch`). Indexing in `child` selectors is the **canonical
pre-permutation** index (§4.5) — injections bind to the tile at that canonical
position before `slot_order` moves it to its geometric slot.

---

## 8. Slot Order

`slot_order` declarations permute which canonical child lands in which
geometric slot.

### 8.1 Forms

```frac
slot_order = perm_expr                       # uniform-type partition
slot_order tile_name = perm_expr             # tiles of that specific type
slot_order tile_name.class = perm_expr       # tiles of that affine class
```

The first form is shorthand allowed only when the partition has exactly
one tile type. The other two forms compose freely.

### 8.2 Source-Order Semantics

`slot_order` declarations are processed **in source order**. Each
declaration permutes a target set of slots:

- **`slot_order T = p`** targets the slots currently holding tiles of
  type `T`.
- **`slot_order C.class = p`** targets the slots currently holding
  tiles in class `C`, **excluding** any tiles that have already been
  the target of a preceding tile-specific `slot_order` in this rule.

The effect: if a tile-specific declaration appears before its class
declaration, those tiles are "claimed" and the class declaration skips
them. If a class declaration appears first, it permutes all class
members; subsequent tile-specific declarations sub-permute within their
already-rearranged positions.

Example A — tile-first:

```frac
slot_order tri        = p_t        # permutes the triangles
slot_order quad.class = p_q        # permutes the remaining quad-class
                                    # tiles (excluding tri, which has its
                                    # own slot_order — even if tri were in
                                    # the quad class, it is now claimed)
```

Example B — class-first:

```frac
slot_order quad.class = p_q        # permutes ALL quad-class members
slot_order tri        = p_t        # sub-permutes tri within its
                                    # already-rearranged positions
```

The permutation length for each declaration equals the number of slots
in its target set at the time it is processed.

### 8.3 Permutation Source

The right-hand side `perm_expr` may be:

- A `perm [i, j, …]` literal.
- A group element (e.g. `d3.r120`), resolved to a permutation via the
  tile or class's `group_perm` table. Only valid when every targeted
  slot holds tiles of the same affine class (so the table is unique).
- Any expression of type `perm` or `group_elem`.

### 8.4 Validity

A `slot_order` is rejected if:

- The permutation length doesn't match the target set size
  (`SlotOrderLengthMismatch`).
- A tile-specific declaration targets a tile that doesn't appear in
  the partition (`SlotOrderUnusedTile`).
- A class-specific declaration targets a class with no members in the
  partition (`SlotOrderUnusedClass`).
- The permutation produces a slot assignment placing a tile in a slot
  whose class differs from the tile's class (`SlotOrderClassMismatch`).

### 8.5 Interaction with `alignment`

`slot_order` rearranges *which child goes where*; `alignment` chooses
*how each child is oriented in its slot*. They are independent
mechanisms applied in this order at evaluation:

1. Resolve tile type for each canonical child (§7.3.4).
2. Apply `slot_order` permutations to obtain final slot assignments.
3. For each placed child, resolve `alignment` (defaulting to the
   slot's canonical orientation, §8.6) and compose with the slot's
   affine transform.

### 8.6 Canonical Orientation

When no explicit `alignment` is given, the child is placed in its
**canonical orientation** within the slot. A slot polygon may admit
several distinct affine fits of the child's canonical vertex list
(one per cyclic rotation of the labelling, times two for reflection);
the canonical orientation is the one that minimizes affine distortion
from a similarity transform.

The four-degree-of-freedom linear part of an affine map decomposes
into rotation, uniform scale, shear, and stretch (non-uniform scale).
Uniform scale and translation are fixed by the slot's position and
size and are identical across all candidate fits, so the canonical
orientation is selected by lexicographically minimizing the remaining
three components, in order:

1. **Shear** — magnitude of the off-diagonal term after extracting
   rotation (equivalently, `|cos θ|` where θ is the angle between the
   linear part's two column vectors).
2. **Stretch** — deviation of the column-length ratio from 1, i.e.
   `|log(‖col₁‖ / ‖col₀‖)|`.
3. **Rotation** — `|θ|` where θ is the angle of the rotation factor
   in the polar decomposition (smallest rotation away from the
   identity / "most upright").

A final tiebreak prefers orientation-preserving (non-reflected) fits
over reflected ones. Comparisons use a small floating-point tolerance
so that fits which are equal up to numerical noise fall through to
the next criterion.

For similarity tilings (Penrose, pinwheel, etc.) every candidate fit
has shear 0 and stretch 1, so this rule reduces to "smallest rotation
from upright". The shear and stretch criteria affect only genuinely
affine-distorted tilings.

---

## 9. Group Elements and Permutations

### 9.1 Group Element Literals

`<group>.<element>` where `<group>` is `trivial`, `cN`, or `dN`, and
`<element>` is a member name:

- **Identity**: `identity`
- **Rotations**: `r{deg}` where `deg = i · 360 / k`, `i = 1 … k-1`.
  Examples: D3 → `r120`, `r240`. D4 → `r90`, `r180`, `r270`.
- **Reflections** *(Dihedral only)*: `fv0`, `fv1`, …, `fv{k-1}`.

### 9.2 Permutation Literals

`perm [0, 1, 2, 3]` — explicit permutation of slot indices.

### 9.3 Operations

- `compose(a, b)` — group / permutation composition.
- `inverse(a)` — inverse element.

### 9.4 Realization as Affine Maps

For a tile, each group element maps to a vertex permutation π via the
normalizer's `group_perm` table. The corresponding affine map is the
unique transform sending `canonical[i] → canonical[π(i)]` (fit from
the first three vertices). This realization holds under affine maps
even when the tile is not Euclidean-symmetric — `d3.r120` on a right
triangle is a valid affine map even though no rigid rotation realizes
it.

---

## 10. Expression Language

### 10.1 Types

- `float` (optionally annotated with UI slider range `float(lo..hi)`)
- `bool`
- `vec2`, `vec3`, `vec4` — fixed-width GPU-native float vectors
- `color` — semantic 4-component RGBA color (interoperable with `vec4`; UI renders a color picker)
- `group_elem(G)` — bound to a specific symmetry group `G`
- `perm(n)` — a permutation of `n` elements
- `tile_ref` — a tile-type identifier
- `list(T)` — ordered, variable-length sequence of values of type `T` (§10.5)
- *User-defined `struct` types* (§6.2) and *instantiated `scheme` types* (§6.3)

Any type may be marked nullable with `?` (e.g. `float?`). Initialized typed
variables and `params` are non-nullable; uninitialized variables (except
default-constructed `struct`s) start as `none`.

### 10.2 Literals & Constructors

- Scalars & logic: `0`, `1.5`, `true`, `false`, `none`
- Vectors & colors: `vec2(x, y)`, `vec3(x, y, z)`, `vec4(x, y, z, w)`,
  `rgb(r, g, b)` (sets alpha `1.0`), `rgba(r, g, b, a)`, `rgba(c, a)` (replaces
  alpha on a `color`, `vec3`, or `vec4`)
- Struct literals: `Interval { lo = 0.0, hi = 0.5 }` (omitted fields use defaults)
- Expression blocks: `{ let a = expr; result_expr }` (inside `fn`, `shade`, and `if/else`)
- Domain literals: group literals (§9.1), permutation literals (§9.2), tile-name
  literals, and list literals (§10.5)

### 10.3 Reads & Member Access

| Form                           | Type        | Notes                                  |
|--------------------------------|-------------|----------------------------------------|
| *(variable name)*              | depends     | Resolves per §5.4                      |
| `pos.x`, `pos.y`               | `float`     | Tile centroid in world space           |
| `local` (`local.x`, `local.y`) | `vec2`      | Tile-local canonical coordinates (`shade`) |
| `scale`                        | `float`     | Tile scale relative to root            |
| `orientation`                  | `float`     | Degrees; first basis vector            |
| `shear`, `stretch`             | `float`     | Affine distortion of this tile         |
| `depth`                        | `float`     | Substitution depth (root = 0)          |
| `random`                       | `float`     | Deterministic per-tile noise           |
| `child.canonical_orientation`  | `group_elem`| Inside child block / tile-level update |
| `child.index`                  | `float`     | Inside child block: canonical index    |
| `v.x/.y/.z/.w`, `v.r/.g/.b/.a`, `v.lo/.hi` | `float` | Vector / color / interval component access |
| `s.field`, `s.method(args...)` | depends     | Struct / scheme field read or pure method call |

### 10.4 Operators and Built-ins

- **Arithmetic**: `+ - * / -x` (scalar, componentwise vector/color, and vector–scalar broadcast)
- **Comparison**: `< > <= >= == !=`
- **Logic**: `&& || !`
- **Null coalescing**: `x ? default`
- **Conditional**: `if cond { e1 } else { e2 }`
- **Math**: `sin cos exp sqrt abs log` (scalar or componentwise vector)
- **Vector / curve math**: `length(v)`, `dot(a, b)`, `min(a, b)`, `max(a, b)`, `smoothstep(e0, e1, x)`
- **Interpolation**: `lerp(a, b, t)` = `a + (b − a) · t` (scalar, vector, or color)
- **Clamp**: `clamp(x, lo, hi)` (scalar, vector, or color)
- **Group / perm**: `compose(a, b)`, `inverse(a)`
- **User functions & pure methods**: positional or named arguments (`f(a, t = 0.5)`)
- **List**: see §10.5

`none` propagates through arithmetic, vector, and group operations; the
typechecker tracks nullability and rejects nullable `shade`/`color` outputs.

### 10.5 Lists

Lists are the language's general-purpose compound value: ordered,
variable-length, homogeneously typed. They exist primarily so that
functions can return composite results and so authors can build up
values (e.g. a color from a 3-component computation plus a separately
chosen alpha) piecewise.

Lists are not intended as a performance-sensitive data structure; the
expression language is small and evaluation is per-tile. Domain values
that happen to be list-shaped (color expressions, vertex coordinates,
function argument lists) remain their own syntactic forms and are
*not* lists — see §10.5.5.

#### 10.5.1 Literal Syntax

```frac
[]                          # empty list
[1, 2, 3]                   # list(float)
[d3.r120, d3.r240]          # list(group_elem(d3))
[[1, 0], [0, 1]]            # list(list(float))
```

Elements are separated by commas. A trailing comma is permitted.

#### 10.5.2 Type

A list literal's type is `list(T)` where `T` is the common type of its
elements. All elements must share a single type `T`; mixed-type lists
are rejected with `ListElementTypeMismatch`.

The empty list `[]` has type `list(?)` and unifies with any concrete
`list(T)` at its use site. If its type cannot be inferred from context
the normalizer emits `AmbiguousEmptyList`.

#### 10.5.3 Operations

| Form              | Result        | Notes                                          |
|-------------------|---------------|------------------------------------------------|
| `x[i]`            | `T`           | Zero-based index into `list(T)`; `i` is `float` and must be a non-negative integer at evaluation. Out-of-range yields `none`. |
| `len(x)`          | `float`       | Element count.                                  |
| `concat(a, b)`    | `list(T)`     | Concatenation; both operands must share `T`.   |
| `append(x, e)`    | `list(T)`     | Returns `x` with `e` appended (`e: T`).        |

Concatenation is the primary composition primitive: a function
returning a 3-element list can be combined with a separately computed
alpha via `concat(rgb(...), [a])`.

#### 10.5.4 Nullability

`none` propagates through list operations: indexing a `none` list,
concatenating with `none`, or taking `len` of `none` yields `none`.
Indexing a non-null list with an out-of-range index also yields `none`.

#### 10.5.5 Relationship to Other Tuple-Shaped Constructs

The following constructs in the language look list-like but are
*not* lists and are not interchangeable with them:

- Vertex coordinates `(x, y)` (§4.1).
- The color expression `(r, g, b, a)` (§7.2).
- Function argument lists `f(a, b, c)` (§6).
- Permutation literals `perm [i, j, …]` (§9.2) — the bracket form
  here is permutation-literal syntax, not a list of floats.

Keeping these nominal preserves domain-specific checking (units,
ranges, arity) and LSP affordances. Conversions between domain types
and lists, if needed, are explicit and provided as built-ins (none
defined yet).

---

## 11. Normalization Pipeline

In order:

1. **Parse** with full error recovery; collect `ParseError`s.
2. **Scope / duplicate-name check** (§5).
3. **Affine-invariant computation** (§3.3) for every declared tile.
4. **Symmetry inference and validation** (§3.2).
5. **Partition topology**: planar graph, face enumeration, affine
   matching (§4.3), record anchor vertex and affine transform.
6. **Acyclicity checks** for `fn` call graphs (`RecursiveFunction`) and
   `struct` field containment (`CyclicStruct`).
7. **Group ↔ permutation tables** (§9.4).
8. **Type, mutability, and nullability check** for every `struct`, `scheme`,
   `fn`, and `pattern`; reject `NullableColor`, `ImmutableParam`, and
   `MutabilityMismatch` failures.
9. **`slot_order` validation** (§8.4).
10. **Canonicalize** source (`tile`, `partition`, `struct`, `scheme`, `fn`,
    `pattern`). Coordinates are rounded; whitespace is reformatted. No semantic
    data is added to the source.
11. **Stage analysis** (§12): extract `NormalizedStruct` / `NormalizedScheme`
    signatures and `PatternInterface` (classifying explicit `params` and
    unmutated v1 `state` vars into `GpuOnly`, `AttributeOnly`, or `Structural`,
    detecting `uses_local`, and computing minimal `leaf_channels` for `shade`).

The pipeline runs to completion; the normalizer returns the collected
error batch rather than short-circuiting at the first error.

---

## 12. Stored Derived Data

```rust
NormalizedFile {
    file:              File,                              // canonicalized AST
    tiles:             HashMap<String, NormalizedTile>,
    partitions:        HashMap<(String, String), NormalizedPartition>,
    function_order:    Vec<String>,                       // callees before callers
    structs:           HashMap<String, NormalizedStruct>,
    schemes:           HashMap<String, NormalizedScheme>,
    pattern_interface: Option<PatternInterface>,
}

NormalizedTile {
    symmetry:   SymmetryGroup,
    invariants: Vec<f64>,
    group_perm: Vec<GroupPermEntry>,
}

NormalizedPartition { children: Vec<ChildInfo> }

ChildInfo {
    tile_type:            String,
    polygon:              Vec<Point2>,    // CCW, in parent coords
    similarity_transform: [f64; 6],       // canonical → actual position
    anchor_vertex:        usize,
    index:                u32,
    name:                 Option<String>,
}

PatternInterface {
    params:        Vec<NormalizedParam>,  // stage: GpuOnly | AttributeOnly | Structural
    uses_local:    bool,                  // true if `shade` reads `local`
    leaf_channels: Vec<LeafChannel>,      // minimal state paths read by `shade`
}
```

All of this is consumed by the evaluator, GPU renderer, UI inspector, and LSP;
none is written back to the source file.
