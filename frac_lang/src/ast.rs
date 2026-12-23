/// Source span: byte offsets into the source string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// A value together with the source span it came from.
#[derive(Clone, Debug)]
pub struct Spanned<T> {
    pub node: T,
    pub span: Span,
}

impl<T> Spanned<T> {
    pub fn new(node: T, span: Span) -> Self {
        Self { node, span }
    }
}

// ---------------------------------------------------------------------------
// Typed identifier references
//
// Each reference type is structurally identical (a spanned string) but
// distinct in the type system, so later passes can accept exactly the right
// kind of name without ambiguity.
// ---------------------------------------------------------------------------

/// A tile type name — `quad` in `tile quad { ... }` or `rule quad { ... }`
#[derive(Clone, Debug)] pub struct TileRef(pub Spanned<String>);
/// A partition name — `split` in `partition quad.split { ... }` or `-> quad.split`
#[derive(Clone, Debug)] pub struct PartitionRef(pub Spanned<String>);
/// A named vertex inside a partition — `center` in `cut m_top -- center`
#[derive(Clone, Debug)] pub struct VertexRef(pub Spanned<String>);
/// A state variable or function parameter
#[derive(Clone, Debug)] pub struct VarRef(pub Spanned<String>);
/// A user-defined function name
#[derive(Clone, Debug)] pub struct FuncRef(pub Spanned<String>);
/// An author-assigned child name — `top_left` in `child 0 = top_left`
#[derive(Clone, Debug)] pub struct ChildNameRef(pub Spanned<String>);
/// A struct or scheme type name — `Interval` in `struct Interval` or `u: Interval`
#[derive(Clone, Debug)] pub struct TypeRef(pub Spanned<String>);

// ---------------------------------------------------------------------------
// Top-level file
// ---------------------------------------------------------------------------

/// The root of a parsed `.frac` file.
#[derive(Clone, Debug)]
pub struct File {
    pub items: Vec<Spanned<Item>>,
}

#[derive(Clone, Debug)]
pub enum Item {
    Tile(TileDecl),
    Partition(PartitionDecl),
    Struct(StructDecl),
    Scheme(SchemeDecl),
    Function(FunctionDecl),
    Pattern(PatternDecl),
}

// ---------------------------------------------------------------------------
// Tile declarations
// ---------------------------------------------------------------------------

/// Circular tile declaration (`circle [(cx, cy)] [radius r]`) inside `tile { ... }`.
#[derive(Clone, Debug, PartialEq)]
pub struct TileCircle {
    pub center: Point,
    pub radius: f64,
}

#[derive(Clone, Debug)]
pub struct TileDecl {
    pub name: TileRef,
    pub sides: Spanned<u32>,
    pub canonical: Vec<Spanned<Point>>,
    /// Optional symbolic geometry expression for each canonical vertex (parallel to `canonical`).
    /// Empty or `None` entry means plain numeric `(x, y)` literal.
    pub canonical_exprs: Vec<Option<GeomPoint>>,
    /// Optional curved boundary edge overrides (`edge <i> arc <bulge>` / `bezier <c1> <c2>`).
    pub edge_curves: Vec<Spanned<TileEdgeCurve>>,
    /// Optional exact circular tile boundary (`circle (cx, cy) radius r`).
    pub circle: Option<Spanned<TileCircle>>,
    /// Optional intrinsic warp attached to this tile type (`warp <kind>(...)`).
    pub warp: Option<Spanned<WarpCall>>,
    /// If absent at parse time, the normalizer fills it in.
    pub symmetry: Option<Spanned<SymmetryGroup>>,
}

/// Optional curvature modifier on a canonical tile boundary edge or partition cut.
#[derive(Clone, Debug, PartialEq)]
pub enum EdgeCurve {
    Line,
    /// Circular arc with DXF-style `bulge = tan(sweep_angle / 4)` (optionally symbolic).
    Arc {
        bulge: f64,
        bulge_expr: Option<GeomScalar>,
    },
    /// Cubic Bézier curve with two control points `c1, c2` (optionally symbolic).
    Bezier {
        c1: Point,
        c2: Point,
        c1_expr: Option<GeomPoint>,
        c2_expr: Option<GeomPoint>,
    },
}

/// `edge <index> arc <bulge>` or `edge <index> bezier <c1> <c2>` inside `tile { ... }`.
#[derive(Clone, Debug)]
pub struct TileEdgeCurve {
    pub edge_index: Spanned<u32>,
    pub curve: EdgeCurve,
}

/// `warp <kind>(<args...>)` — composable smooth/conformal 2D warp attached to
/// a `pattern`, `tile`, or `rule` `child` block.
#[derive(Clone, Debug)]
pub struct WarpCall {
    pub kind: Spanned<String>,
    pub args: Vec<Spanned<CallArg>>,
}

/// A symmetry group: trivial, cyclic (Cn), or dihedral (Dn).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SymmetryGroup {
    Trivial,
    Cyclic(u32),    // Cn
    Dihedral(u32),  // Dn
}

// ---------------------------------------------------------------------------
// Partition declarations
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PartitionDecl {
    /// The tile (or representative tile of a class) this partition belongs to.
    pub tile: TileRef,
    /// True when the head was `tile.class.name` instead of `tile.name`.
    pub tile_is_class: bool,
    pub name: PartitionRef,
    pub vertices: Vec<Spanned<PartitionVertex>>,
    /// Construction/guide lines (`guide a -- b`) that aid ruler-and-compass
    /// constructions without splitting polygon faces.
    pub guides: Vec<Spanned<Cut>>,
    pub cuts: Vec<Spanned<Cut>>,
    /// Optional author-assigned names for normalizer-assigned child indices.
    pub child_names: Vec<Spanned<ChildName>>,
    /// Optional self-similar infinite-space peel remainders (`peel (dx, dy) [as name] [: tile]`).
    /// Each peel appends a shifted child slot (`u' = u + dx, v' = v + dy`), letting finite
    /// partitions tile infinite strip/spiral/bipolar domains cleanly with zero center hole.
    pub peels: Vec<Spanned<PeelDecl>>,
}

/// Self-similar shifted remainder child for partitioning infinite warped domains:
/// `peel (dx, dy) [as name] [: tile]`.
#[derive(Clone, Debug)]
pub struct PeelDecl {
    pub shift: Spanned<Point>,
    pub name: Option<ChildNameRef>,
    pub tile: Option<TileRef>,
}

#[derive(Clone, Debug)]
pub struct PartitionVertex {
    pub kind: VertexKind,
    pub name: VertexRef,
    pub pos: Spanned<Point>,
    /// Optional symbolic/parametric construction expression evaluated in declaration order.
    /// When `Some`, `pos` holds the evaluated coordinates and `print_file` preserves `expr`.
    pub expr: Option<GeomPoint>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VertexKind {
    /// On a boundary edge of the parent polygon.
    Edge,
    /// Strictly interior.
    Interior,
    /// Auxiliary ruler-and-compass construction point (not required to lie on boundary or form cuts).
    Aux,
}

/// A cut connecting two named vertices (straight line, circular arc, or cubic Bézier).
#[derive(Clone, Debug)]
pub struct Cut {
    pub from: VertexRef,
    pub to: VertexRef,
    pub curve: EdgeCurve,
}

#[derive(Clone, Debug)]
pub struct ChildName {
    pub index: Spanned<u32>,
    /// `child N = name` — author-assigned human name (optional).
    pub name: Option<ChildNameRef>,
    /// `child N = name : tile` or `child N : tile` — explicit tile-type override (§4.6).
    pub tile_override: Option<TileRef>,
}

// ---------------------------------------------------------------------------
// Type annotations (v2)
// ---------------------------------------------------------------------------

/// A surface type annotation, e.g. `float(0..1)`, `color`, `vec2`, `Interval`, `float?`.
#[derive(Clone, Debug, PartialEq)]
pub struct TypeExpr {
    pub kind: TypeExprKind,
    pub nullable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TypeExprKind {
    /// `float` or `float(min..max)` (optional UI slider bounds).
    Float { range: Option<(f64, f64)> },
    Bool,
    Vec2,
    Vec3,
    Vec4,
    Color,
    Perm,
    GroupElem(Option<SymmetryGroup>),
    TileRef,
    List(Box<TypeExpr>),
    /// User-defined `struct` or `scheme` name.
    Named(String),
}

// ---------------------------------------------------------------------------
// Struct & Scheme declarations (v2)
// ---------------------------------------------------------------------------

/// A field or parameter declaration: `name [: Type] [= default_expr]`.
#[derive(Clone, Debug)]
pub struct FieldDecl {
    pub name: VarRef,
    pub ty: Option<Spanned<TypeExpr>>,
    pub default: Option<Spanned<Expr>>,
}

/// `params { ... }` block on a `scheme` or `pattern`.
#[derive(Clone, Debug)]
pub struct ParamsBlock {
    pub params: Vec<Spanned<FieldDecl>>,
}

/// A method inside a `struct` or `scheme`: `[mut] fn name(params...) [-> RetTy] { body }`.
#[derive(Clone, Debug)]
pub struct MethodDecl {
    pub is_mut: bool,
    pub name: FuncRef,
    pub params: Vec<Spanned<FieldDecl>>,
    pub return_ty: Option<Spanned<TypeExpr>>,
    pub body: MethodBody,
}

#[derive(Clone, Debug)]
pub enum MethodBody {
    /// Pure `fn`: evaluates to an expression (may contain `let` bindings).
    Expr(Spanned<Expr>),
    /// Mutating `mut fn`: executes a sequence of statements.
    Stmts(Vec<Spanned<Stmt>>),
}

/// `struct Name { fields... methods... }` — pure value type with methods.
#[derive(Clone, Debug)]
pub struct StructDecl {
    pub name: TypeRef,
    pub fields: Vec<Spanned<FieldDecl>>,
    pub methods: Vec<Spanned<MethodDecl>>,
}

/// `scheme Name { params? state? on_split? methods... shade? }` — reusable
/// pipeline abstraction (GPU uniforms + per-tile state + mutations + shade).
#[derive(Clone, Debug)]
pub struct SchemeDecl {
    pub name: TypeRef,
    pub params: Option<Spanned<ParamsBlock>>,
    pub state: Option<Spanned<StateBlock>>,
    pub on_split: Option<Spanned<Vec<Spanned<Stmt>>>>,
    pub methods: Vec<Spanned<MethodDecl>>,
    pub shade: Option<Spanned<Expr>>,
}

/// `use SchemeName [as alias] [{ param = expr ... }]` inside a `pattern`.
#[derive(Clone, Debug)]
pub struct SchemeUse {
    pub scheme: TypeRef,
    pub alias: VarRef,
    pub param_overrides: Vec<Spanned<StateUpdate>>,
}

// ---------------------------------------------------------------------------
// Statements & LValues (v2)
// ---------------------------------------------------------------------------

/// Dot-separated assignable path: `r`, `pal.depth_r`, `pal.u.lo`.
#[derive(Clone, Debug)]
pub struct LValue {
    pub base: VarRef,
    pub fields: Vec<Spanned<String>>,
}

/// A single `let name = value` binding.
#[derive(Clone, Debug)]
pub struct LetBinding {
    pub name: VarRef,
    pub value: Spanned<Expr>,
}

/// A positional or named call argument: `expr` or `name = expr`.
#[derive(Clone, Debug)]
pub struct CallArg {
    pub name: Option<VarRef>,
    pub value: Spanned<Expr>,
}

/// Imperative statements allowed in `mut fn`, `on_split`, substitution blocks,
/// and `child` blocks.
#[derive(Clone, Debug)]
pub enum Stmt {
    Let(LetBinding),
    Assign {
        target: Spanned<LValue>,
        value: Spanned<Expr>,
    },
    /// Mutating method call: `blend.mix(rgb(0.5, 0.5, 0.5), hold = 0.1)` or `step_in(0.5)`.
    Call {
        receiver: Option<Spanned<LValue>>,
        method: FuncRef,
        args: Vec<Spanned<CallArg>>,
    },
    /// Statement-level conditional: `if cond { stmts } [else { stmts }]`.
    If {
        condition: Spanned<Expr>,
        then_stmts: Vec<Spanned<Stmt>>,
        else_stmts: Vec<Spanned<Stmt>>,
    },
}

// ---------------------------------------------------------------------------
// User-defined functions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct FunctionDecl {
    pub name: FuncRef,
    pub params: Vec<Spanned<FieldDecl>>,
    pub return_ty: Option<Spanned<TypeExpr>>,
    pub body: Spanned<Expr>,
}

// ---------------------------------------------------------------------------
// Pattern declaration
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PatternDecl {
    pub root: TileRef,
    /// Optional outer warp applied to the root fractal domain (`warp <kind>(...)`).
    pub warp: Option<Spanned<WarpCall>>,
    pub params: Option<Spanned<ParamsBlock>>,
    pub uses: Vec<Spanned<SchemeUse>>,
    pub state: Spanned<StateBlock>,
    pub shade: Spanned<ShadeSpec>,
    pub rules: Vec<Spanned<RuleDecl>>,
}

/// How a pattern produces leaf RGBA colors.
#[derive(Clone, Debug)]
pub enum ShadeSpec {
    /// Legacy v1 form: `color (r, g, b, a)`
    LegacyColor(Spanned<ColorExpr>),
    /// Delegate directly to a `use`d scheme's `shade` block: `shade pal`
    Scheme(VarRef),
    /// Inline shade expression/block returning `color` or `vec4`: `shade { ... }`
    Expr(Spanned<Expr>),
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct StateBlock {
    pub vars: Vec<Spanned<StateVar>>,
}

#[derive(Clone, Debug)]
pub struct StateVar {
    pub name: VarRef,
    /// Optional v2 type annotation (e.g. `u: Interval`, `depth_r: float`).
    pub ty: Option<Spanned<TypeExpr>>,
    /// `None` means either default-constructed (for a `struct` type) or `none` at root.
    pub initial: Option<Spanned<Expr>>,
}

// ---------------------------------------------------------------------------
// Color expression (four components: R, G, B, A)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ColorExpr {
    pub r: Spanned<Expr>,
    pub g: Spanned<Expr>,
    pub b: Spanned<Expr>,
    pub a: Spanned<Expr>,
}

// ---------------------------------------------------------------------------
// Rules
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RuleDecl {
    /// The tile (or representative tile of a class) this rule targets.
    pub tile: TileRef,
    /// True when the head was `rule tile.class { … }` instead of `rule tile { … }`.
    pub tile_is_class: bool,
    pub body: Spanned<RuleBody>,
}

/// A rule body is a decision tree of branches leading to substitutions.
#[derive(Clone, Debug)]
pub enum RuleBody {
    /// `if <cond> { <body> } else { <body> }`
    If {
        condition: Spanned<Expr>,
        then_branch: Box<Spanned<RuleBody>>,
        else_branch: Box<Spanned<RuleBody>>,
    },
    /// `-> tile.partition { <substitution> }`
    Substitute(Spanned<Substitution>),
}

// ---------------------------------------------------------------------------
// Substitution
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Substitution {
    pub tile: TileRef,
    pub partition: PartitionRef,
    /// Tile-level statements (sequential, applied after scheme `on_split` and before children expand).
    pub stmts: Vec<Spanned<Stmt>>,
    /// Per-child state injection (pre-permutation: by canonical child selector).
    pub child_injections: Vec<Spanned<ChildInjection>>,
    /// Slot permutation(s). One entry per tile class (or one with `All` for uniform partitions).
    pub slot_orders: Vec<Spanned<SlotOrder>>,
}

#[derive(Clone, Debug)]
pub struct StateUpdate {
    pub var: VarRef,
    pub value: Spanned<Expr>,
}

/// Which subset of canonical children a `child ... { ... }` block targets.
#[derive(Clone, Debug)]
pub enum ChildSelector {
    /// One or more specific children: `child 0 { ... }`, `child left_cut, right_cut { ... }`.
    List(Vec<Spanned<ChildRef>>),
    /// All children: `child * { ... }`.
    All,
    /// Complement — every child except those listed: `child !c { ... }`.
    Except(Vec<Spanned<ChildRef>>),
}

#[derive(Clone, Debug)]
pub struct ChildInjection {
    pub selector: Spanned<ChildSelector>,
    pub stmts: Vec<Spanned<Stmt>>,
    /// Optional alignment override (discrete orientation from symmetry group).
    /// The specific implementation of this feature is uncertain and subject to change.
    pub alignment: Option<Spanned<Expr>>,
    /// Optional tile-type override for this child slot (§7.3.4).
    pub tile_override: Option<Spanned<Expr>>,
    /// Optional recursive warp applied inside this child tile (`warp <kind>(...)`).
    pub warp: Option<Spanned<WarpCall>>,
}

/// Reference to a child in a substitution block: by author-assigned name or by index.
#[derive(Clone, Debug)]
pub enum ChildRef {
    Name(ChildNameRef),
    Index(u32),
}

/// Which set of children a `slot_order` applies to.
#[derive(Clone, Debug)]
pub enum TileClassRef {
    /// `slot_order quad = ...` — a specific named tile type
    Tile(TileRef),
    /// `slot_order quad.class = ...` — all tiles in the same equivalence class as `quad`
    Class(TileRef),
    /// No qualifier — uniform partition, applies to all children
    All,
}

#[derive(Clone, Debug)]
pub struct SlotOrder {
    pub target: TileClassRef,
    pub value: Spanned<Expr>,
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Expr {
    // Literals
    Float(f64),
    Bool(bool),
    None,
    /// Group element literal, e.g. `d4.r90`
    GroupElem {
        group: Spanned<String>,
        element: Spanned<String>,
    },
    /// Explicit permutation literal, e.g. `perm [0, 1, 2, 3]`
    PermLiteral(Vec<Spanned<u32>>),
    /// List literal, e.g. `[1, 2, 3]` or `[]`.
    ListLiteral(Vec<Spanned<Expr>>),
    /// List indexing: `x[i]`.
    Index(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    /// `len(x)` — list length.
    Len(Box<Spanned<Expr>>),
    /// `concat(a, b)` — list concatenation.
    Concat(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    /// `append(x, e)` — append element to a list.
    Append(Box<Spanned<Expr>>, Box<Spanned<Expr>>),

    // Vector & color constructors (v2)
    Vec2(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Vec3(Box<Spanned<Expr>>, Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Vec4(Box<Spanned<Expr>>, Box<Spanned<Expr>>, Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Rgb(Box<Spanned<Expr>>, Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    /// `rgba(r, g, b, a)` or `rgba(c, a)`
    Rgba(Vec<Spanned<Expr>>),

    // Struct literal: `Interval { lo = 0.0, hi = 0.5 }`
    StructInit {
        ty: TypeRef,
        fields: Vec<Spanned<(VarRef, Spanned<Expr>)>>,
    },

    // Field access & method calls (v2)
    FieldAccess(Box<Spanned<Expr>>, Spanned<String>),
    MethodCall {
        receiver: Box<Spanned<Expr>>,
        method: FuncRef,
        args: Vec<Spanned<CallArg>>,
    },

    // Expression block with `let` bindings (v2)
    Block {
        lets: Vec<Spanned<LetBinding>>,
        expr: Box<Spanned<Expr>>,
    },

    // Variable access
    Var(VarRef),

    // Built-in geometric inputs
    PosX,
    PosY,
    /// `local` — tile-local canonical coordinates (`vec2`), usable in `shade`.
    Local,
    Scale,
    Orientation,
    Shear,
    Stretch,
    Depth,
    Random,
    /// `child.canonical_orientation` — valid inside child blocks and tile-level update
    ChildCanonicalOrientation,
    /// `child.index`
    ChildIndex,

    // Arithmetic
    Neg(Box<Spanned<Expr>>),
    Add(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Sub(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Mul(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Div(Box<Spanned<Expr>>, Box<Spanned<Expr>>),

    // Math functions
    Sin(Box<Spanned<Expr>>),
    Cos(Box<Spanned<Expr>>),
    Exp(Box<Spanned<Expr>>),
    Sqrt(Box<Spanned<Expr>>),
    Abs(Box<Spanned<Expr>>),
    Log(Box<Spanned<Expr>>),

    // Interpolation / clamping / vector math
    Lerp(Box<Spanned<Expr>>, Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Clamp(Box<Spanned<Expr>>, Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Length(Box<Spanned<Expr>>),
    Dot(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Min(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Max(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Smoothstep(Box<Spanned<Expr>>, Box<Spanned<Expr>>, Box<Spanned<Expr>>),

    // Null coalescing: `x ? default`
    NullCoalesce(Box<Spanned<Expr>>, Box<Spanned<Expr>>),

    // Comparisons
    Lt(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Gt(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Le(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Ge(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Eq(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Ne(Box<Spanned<Expr>>, Box<Spanned<Expr>>),

    // Logic
    And(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Or(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Not(Box<Spanned<Expr>>),

    // Conditional expression
    If {
        condition: Box<Spanned<Expr>>,
        then_expr: Box<Spanned<Expr>>,
        else_expr: Box<Spanned<Expr>>,
    },

    // Group / permutation operations
    Compose(Box<Spanned<Expr>>, Box<Spanned<Expr>>),
    Inverse(Box<Spanned<Expr>>),

    // User-defined function call
    Call {
        func: FuncRef,
        args: Vec<Spanned<CallArg>>,
    },
}

// ---------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

// ---------------------------------------------------------------------------
// Symbolic / parametric geometry expressions (ordered constructive DAG)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeomBinOp {
    Add,
    Sub,
    Mul,
    Div,
}

/// Scalar expression used inside `tile` and `partition` geometric constructions.
#[derive(Clone, Debug, PartialEq)]
pub enum GeomScalar {
    Number(f64),
    /// Built-in constant (`phi`, `pi`, `tau`) or pattern float param name.
    Ident(String),
    Neg(Box<GeomScalar>),
    BinOp {
        op: GeomBinOp,
        lhs: Box<GeomScalar>,
        rhs: Box<GeomScalar>,
    },
    /// Built-in math call: `sqrt`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `deg`, `rad`, `abs`, `min`, `max`.
    Call {
        func: String,
        args: Vec<GeomScalar>,
    },
    /// Euclidean distance `dist(a, b)`.
    Dist(Box<GeomPoint>, Box<GeomPoint>),
    /// Direction angle (radians) `angle(a, b)`.
    Angle(Box<GeomPoint>, Box<GeomPoint>),
    /// Point coordinate extraction `x(p)` / `y(p)`.
    CoordX(Box<GeomPoint>),
    CoordY(Box<GeomPoint>),
}

/// Local or cross-partition vertex reference inside a geometry expression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeomVertRef {
    /// Local vertex in the current tile/partition (`v0`, `a`, `mid`).
    Local(String),
    /// Vertex from the surrounding parent partition (`parent.a`), transported into this tile's space.
    Parent(String),
    /// Vertex from a child partition (`child.0.e0` or `child.rc.mid`), transported into this tile's space.
    Child {
        child: String,
        vertex: String,
    },
    /// Vertex from a sibling tile's partition (`sibling.0.a` or `sibling.sq.mid`), transported via parent.
    Sibling {
        sibling: String,
        vertex: String,
    },
}

/// Point-valued symbolic construction expression evaluated strictly in declaration order.
#[derive(Clone, Debug, PartialEq)]
pub enum GeomPoint {
    /// Explicit coordinate expression `(ex, ey)`.
    Coords(Box<GeomScalar>, Box<GeomScalar>),
    /// Local or cross-partition vertex reference.
    Ref(GeomVertRef),
    /// Linear interpolation `lerp(a, b, t)`.
    Lerp {
        a: Box<GeomPoint>,
        b: Box<GeomPoint>,
        t: Box<GeomScalar>,
    },
    /// Midpoint `mid(a, b)`.
    Mid(Box<GeomPoint>, Box<GeomPoint>),
    /// Perpendicular foot (altitude projection) of `p` onto line `a -- b`: `foot(p, a -- b)`.
    Foot {
        p: Box<GeomPoint>,
        a: Box<GeomPoint>,
        b: Box<GeomPoint>,
    },
    /// Line-line intersection `intersect(a -- b, c -- d)`.
    Intersect {
        a: Box<GeomPoint>,
        b: Box<GeomPoint>,
        c: Box<GeomPoint>,
        d: Box<GeomPoint>,
    },
    /// Line through `p` parallel to `a -- b`, intersected with line `e0 -- e1`: `parallel(p, a -- b, e0 -- e1)`.
    Parallel {
        p: Box<GeomPoint>,
        a: Box<GeomPoint>,
        b: Box<GeomPoint>,
        e0: Box<GeomPoint>,
        e1: Box<GeomPoint>,
    },
    /// Shift `p` perpendicular to `a -- b` by signed distance `d`: `offset(p, a -- b, d)`.
    Offset {
        p: Box<GeomPoint>,
        a: Box<GeomPoint>,
        b: Box<GeomPoint>,
        d: Box<GeomScalar>,
    },
    /// Compass circle-circle intersection `circle_hit(c1, r1, c2, r2, sign)` (`+1` or `-1`).
    CircleHit {
        c1: Box<GeomPoint>,
        r1: Box<GeomScalar>,
        c2: Box<GeomPoint>,
        r2: Box<GeomScalar>,
        sign: i8,
    },
    /// Compass circle-line intersection `circle_line(c, r, a -- b, sign)` (`+1` or `-1`).
    CircleLine {
        c: Box<GeomPoint>,
        r: Box<GeomScalar>,
        a: Box<GeomPoint>,
        b: Box<GeomPoint>,
        sign: i8,
    },
    /// Rotate `p` around `origin` by `angle` radians (use `deg(...)` for degrees): `rot(p, origin, angle)`.
    Rot {
        p: Box<GeomPoint>,
        origin: Box<GeomPoint>,
        angle: Box<GeomScalar>,
    },
    /// Vector addition / subtraction of points: `p + q`, `p - q`.
    Add(Box<GeomPoint>, Box<GeomPoint>),
    Sub(Box<GeomPoint>, Box<GeomPoint>),
}

// ---------------------------------------------------------------------------
// Parse errors (carried inline in the AST for error recovery)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}
