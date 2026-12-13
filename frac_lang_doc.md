# Writing `.frac` Files

A practical guide

---

## File Structure

A `.frac` file contains six kinds of declarations, written in any order (the normalizer sorts them canonically on save):

1. **`tile`** — declare a tile shape with its canonical polygon
2. **`partition`** — declare how a tile is cut into children
3. **`struct`** — declare a pure value type with fields and methods (e.g. `Interval`)
4. **`scheme`** — declare a reusable state & shading abstraction (`params`, `state`, `on_split`, methods, `shade`)
5. **`fn`** — optional pure helper functions
6. **`pattern`** — the root block: `params`, `use`, `state`, `shade`/`color`, and `rule`s

---

## Tile Declarations

```frac
tile quad {
    sides 4
    canonical (0,0) (1,0) (1,1) (0,1)
}

tile tri {
    sides 3
    canonical (0,0) (1,0) (1,1)
}
```

- `sides` must match the number of points in `canonical`.
- Vertices are listed in CCW order.
- `symmetry d4` (or `d3`, `cn`, `trivial`) is optional — the normalizer infers it and stores it internally; it is never written back to source.

---

## Partition Declarations

Partitions describe how a tile is cut into child tiles using named vertices and cut lines. The normalizer derives the child polygons from the planar graph.

```frac
partition quad.quad_split {
    edge m_s = (0.5, 0)     # midpoint on the bottom edge
    edge m_e = (1, 0.5)     # midpoint on the right edge
    edge m_n = (0.5, 1)     # midpoint on the top edge
    edge m_w = (0, 0.5)     # midpoint on the left edge

    cut m_s -- m_e
    cut m_e -- m_n
    cut m_n -- m_w
    cut m_w -- m_s
}
```

### Vertex types

| Keyword | When to use |
|---|---|
| `edge` | The point lies on a boundary edge of the parent tile |
| `interior` | The point is strictly inside the parent tile |

> **Important:** a point on a boundary edge is always `edge`, even if the JSON source called it an "interior vertex." For example, in `tri.tri_split` the point `(0.5, 0.5)` lies on the hypotenuse of the canonical tri `(0,0)→(1,0)→(1,1)`, so it must be declared `edge`, not `interior`.

### How cuts become children

The normalizer builds a planar graph from the boundary edges of the tile plus the declared `cut` lines, then enumerates faces. Each face becomes a child. The normalizer:
- Matches each face's shape to a declared tile type via affine invariants (side-length ratios).
- Assigns a canonical CCW winding and anchor vertex.
- Numbers children in a canonical order.

You do not specify the child polygons directly — they are computed.

### Naming children

Inside the partition block you can give children names for use in rules:

```frac
child 0 = inner_quad
child 1 = corner_bl
```

If omitted, children are referenced by number in rules.

---

---

## Structs (`struct`)

A `struct` defines a reusable copy-by-value data type with fields, defaults, pure methods (`fn`), and mutating methods (`mut fn`):

```frac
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
```

- Declaring `spiral: Interval` in a `state` block default-constructs it from its field defaults.
- Struct literals override specific fields: `Interval { hi = 0.5 }`.
- `mut fn` methods can only be called as statements; pure `fn` methods can only be called inside expressions.

---

## Schemes (`scheme`)

A `scheme` packages a reusable coloring or state abstraction so patterns can bind tiles to it directly instead of duplicating state-update math:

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

    # Optional: runs automatically at the start of every split
    # on_split { ... }

    shade {
        let s = spiral.mid()
        let t = in.mid()
        rgba(lerp(lerp(out_spiral, in_spiral, s), lerp(out_edge, in_edge, s), t), 1.0)
    }
}
```

- **`params`** are immutable pattern-wide uniforms (with optional slider bounds like `float(0..1)` or `color`). Params read only inside `shade` are GPU-only uniforms.
- **`state`** is per-tile state inherited down the tree.
- **`on_split`** *(optional)* runs automatically on every substitution before tile-level statements and `child` blocks.
- **`shade`** returns a non-nullable `color` (or `vec4`).

---

## Pattern Block

```frac
pattern {
    root gold_rect

    params { ... }                  # optional pattern-level uniforms
    use BilinearPalette as pal {    # instantiate a scheme (with optional param overrides)
        out_spiral = rgb(0.7, 0.5, 0.0)
    }
    state { ... }                   # optional local per-tile state

    shade pal                       # or `shade { ... }` or legacy `color (r, g, b, 1)`

    rule gold_rect -> gold_rect.gold_split { ... }
}
```

- `root` names the tile type of the root tile.
- `state` may be omitted when all state lives in `use`d schemes.
- There is one `rule` per tile type that can appear in the substitution tree.

---

## State & Params

```frac
params {
    decay: float(0..1) = 0.6        # immutable uniform
}

state {
    r      = 0.0                    # inferred float, non-nullable
    u:       Interval               # default-constructed struct
    flag:    bool = false
    foo                             # no value → root tile starts with `none`
}
```

- Variables with an initializer (or a `struct` type) are non-nullable; uninitialized variables or types with `?` (`float?`) are `Option<T>`.
- **Children inherit all state (including scheme instances) by value.** You only write updates or `mut fn` calls for what changes.
- Use `x ? default` (null-coalescing) anywhere a variable might be `none`. The `shade` / `color` output must never be nullable.

---

## Shade & Color

Three ways to produce leaf RGBA colors:

```frac
shade pal                           # delegate to a `use`d scheme's `shade`
shade {                             # inline block returning `color` or `vec4`
    let d = length(local - vec2(0.5, 0.5))
    rgba(d, local.x, local.y, 1.0)
}
color (r, g, b, 1)                  # legacy v1 4-component scalar form
```

---

## Rules

A rule fires when the renderer visits a tile of the given type:

```frac
rule cut_tri -> cut_tri.cut_more {
    child corner, inner       { pal.in.step_out(0.2); alignment = d3.r120 }
    child left_cut, right_cut { pal.in.step_in(0.9) }
    child left_cut            { pal.spiral.step_in(0.5) }
    child right_cut           { pal.spiral.step_out(0.5) }
}
```

### Child selectors

| Form | Meaning |
|---|---|
| `child name` / `child 0` | Single child |
| `child a, b, 2` | Arbitrary subset of children |
| `child *` | All children in the partition |
| `child !c` / `child !a, b` | Every child except the listed ones |

When multiple `child` blocks match the same child, **all matching blocks run sequentially in source order**. Statements inside `child` blocks and substitution blocks support `let` bindings, assignments (`r = ...`, `pal.u.lo = ...`), `mut fn` calls (with optional named args like `rate = 0.1`), statement-level `if/else`, and optional `;` separators.

### Rule branches

```frac
rule quad {
    if depth < 4 {
        -> quad.quad_split { ... }
    } else {
        -> quad.quad_split { ... }
    }
}
```

### Update ordering

On every split:
1. Active schemes' `on_split` blocks run (in `use` declaration order).
2. Tile-level statements in the substitution block run sequentially.
3. For each child, all matching `child` blocks run sequentially in source order.

### Child injection is pre-permutation

`child 0 { ... }` assigns to the canonical child 0 *before* any `slot_order` permutation. If you use `slot_order`, the injected state travels with the tile to its new geometric slot.

---

## Expression Language

| Form | Meaning |
|---|---|
| `1`, `0.5`, `true`, `false`, `none` | scalar, bool, and null literals |
| `vec2(x, y)`, `vec3(x, y, z)`, `vec4(x, y, z, w)` | fixed-width vector constructors |
| `rgb(r, g, b)`, `rgba(r, g, b, a)`, `rgba(c, a)` | RGBA `color` constructors |
| `Interval { hi = 0.5 }` | struct literal (omitted fields use defaults) |
| `v.x/.y/.z/.w`, `c.r/.g/.b/.a`, `r.lo/.hi`, `s.field` | component & field access |
| `s.method(a, t = 0.5)` | pure method call (positional or named args) |
| `let x = expr` | local immutable binding in `fn`, `shade`, or statement blocks |
| `a + b`, `a - b`, `a * b`, `a / b`, `-a` | scalar, componentwise vector/color, and scalar-broadcast math |
| `lerp(a, b, t)`, `clamp(x, lo, hi)` | scalar, vector, or color interpolation / clamping |
| `sin`, `cos`, `exp`, `sqrt`, `abs`, `log` | math (scalar or componentwise vector) |
| `length(v)`, `dot(a, b)`, `min(a, b)`, `max(a, b)`, `smoothstep(e0, e1, x)` | vector & curve helpers |
| `x ? default` | null-coalescing |
| `if c { e } else { e }` | conditional |
| `<`, `>`, `<=`, `>=`, `==`, `!=`, `&&`, `\|\|`, `!` | comparison / logic |
| `compose(a, b)`, `inverse(a)` | group / perm operations |
| `[a, b]`, `x[i]`, `len(x)`, `concat(a, b)`, `append(x, e)` | list operations |

### Geometric read-only variables (available in any expression)

| Name | Type | Description |
|---|---|---|
| `pos.x`, `pos.y` | `float` | centroid of current tile |
| `local` (`local.x`, `local.y`) | `vec2` | tile-local canonical coordinates (usable in `shade`) |
| `scale` | `float` | similarity scale from root |
| `orientation` | `float` | degrees, first basis vector direction |
| `depth` | `float` | recursion depth |
| `random` | `float` | deterministic per-tile random value |

### Additional read-only variables (inside child blocks only)

| Name | Type | Description |
|---|---|---|
| `child.index` | int | canonical index of this child |
| `child.canonical_orientation` | group element | orientation of the slot this child lands in |

---

## Translating from the JSON spec format

The JSON `.spec.json` format uses expression nodes that map directly to frac expressions:

| JSON | frac |
|---|---|
| `{"State": n}` | the state variable at index n (by name) |
| `{"Lit": x}` | float literal `x` |
| `{"Mix": [a, b, t]}` | `lerp(a, b, t)` |
| `{"Mul": [a, b]}` | `a * b` |

State indices 0–N map to the variables in the order they appear in the `state` block.

An update of `{"State": n}` where n is the variable's own index means "inherited unchanged" — just omit it from the child block.

---
