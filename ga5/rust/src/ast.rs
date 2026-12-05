//! Expression trees over the variable `n`.

use std::fmt;
use std::sync::Arc;

use crate::pyfmt::float_repr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Abs,
    Neg,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    /// `primorial(x)`: the product of the primes at most x.
    Primorial,
    /// `floor(x)`: the largest whole number at most x.
    Floor,
    /// `ceil(x)`: the smallest whole number at least x.
    Ceil,
    /// `round(x)`: the whole number nearest x; a half goes to the even neighbour.
    Round,
    /// `isqrt(x)`: the largest whole number whose square is at most x.
    Isqrt,
}

impl UnaryOp {
    pub const ALL: [UnaryOp; 13] = [
        UnaryOp::Abs,
        UnaryOp::Neg,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Tan,
        UnaryOp::Asin,
        UnaryOp::Acos,
        UnaryOp::Atan,
        UnaryOp::Primorial,
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::Round,
        UnaryOp::Isqrt,
    ];

    /// The operators the search draws: all but primorial. The product of the primes up to x
    /// is read from the table of primes that formulas are scored against, so it hands a
    /// formula the primes. It is still read and evaluated, for the formulas in older logs.
    pub const SEARCH: [UnaryOp; 12] = [
        UnaryOp::Abs,
        UnaryOp::Neg,
        UnaryOp::Sin,
        UnaryOp::Cos,
        UnaryOp::Tan,
        UnaryOp::Asin,
        UnaryOp::Acos,
        UnaryOp::Atan,
        UnaryOp::Floor,
        UnaryOp::Ceil,
        UnaryOp::Round,
        UnaryOp::Isqrt,
    ];

    pub fn name(self) -> &'static str {
        match self {
            UnaryOp::Abs => "abs",
            UnaryOp::Neg => "neg",
            UnaryOp::Sin => "sin",
            UnaryOp::Cos => "cos",
            UnaryOp::Tan => "tan",
            UnaryOp::Asin => "asin",
            UnaryOp::Acos => "acos",
            UnaryOp::Atan => "atan",
            UnaryOp::Primorial => "primorial",
            UnaryOp::Floor => "floor",
            UnaryOp::Ceil => "ceil",
            UnaryOp::Round => "round",
            UnaryOp::Isqrt => "isqrt",
        }
    }

    pub fn from_name(name: &str) -> Option<UnaryOp> {
        Self::ALL.into_iter().find(|op| op.name() == name)
    }

    /// The functions whose values stay within fixed bounds: sine, cosine and the three inverses.
    pub fn is_bounded(self) -> bool {
        matches!(self, UnaryOp::Sin | UnaryOp::Cos | UnaryOp::Asin | UnaryOp::Acos | UnaryOp::Atan)
    }

    /// The functions whose values are whole numbers.
    pub fn is_whole_valued(self) -> bool {
        matches!(self, UnaryOp::Primorial | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Isqrt)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    /// `nroot(x, k)`: the k-th root of x.
    Nroot,
    /// `log_{b}(x)`: left child is x, right child is the base b.
    Logbase,
    /// `(x % y)`: the remainder of x by y, with the sign of y.
    Mod,
    /// `(x // y)`: the largest whole number at most x / y.
    FloorDiv,
    /// `gcd(x, y)`: the greatest common divisor of two whole numbers.
    Gcd,
    /// `min(x, y)`: the smaller of the two.
    Min,
    /// `max(x, y)`: the larger of the two.
    Max,
    /// `modinv(x, m)`: the whole number that times x leaves 1 modulo m.
    Modinv,
    /// `(x < y)`: 1 where x is below y, 0 elsewhere.
    Lt,
    /// `(x <= y)`: 1 where x is at most y, 0 elsewhere.
    Le,
    /// `(x == y)`: 1 where the two are equal, 0 elsewhere.
    Eq,
}

impl BinaryOp {
    pub const ALL: [BinaryOp; 16] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Nroot,
        BinaryOp::Logbase,
        BinaryOp::Mod,
        BinaryOp::FloorDiv,
        BinaryOp::Gcd,
        BinaryOp::Min,
        BinaryOp::Max,
        BinaryOp::Modinv,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Eq,
    ];

    /// The operators the search draws: all but `gcd` and `modinv`. Each of the two runs a
    /// loop of divisions inside one node, and with it a formula sifts n for what divides it.
    /// They are still read and evaluated, for the formulas in older logs.
    pub const SEARCH: [BinaryOp; 14] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Pow,
        BinaryOp::Nroot,
        BinaryOp::Logbase,
        BinaryOp::Mod,
        BinaryOp::FloorDiv,
        BinaryOp::Min,
        BinaryOp::Max,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Eq,
    ];

    /// The operators whose right operand may be an integer constant.
    pub const INT_RIGHT: [BinaryOp; 3] = [BinaryOp::Pow, BinaryOp::Nroot, BinaryOp::Logbase];

    /// The operators written between their operands, as in `(x + y)`. One that begins with
    /// another's name comes before it, so that reading tries `**` before `*`.
    pub const INFIX: [BinaryOp; 10] = [
        BinaryOp::Pow,
        BinaryOp::FloorDiv,
        BinaryOp::Le,
        BinaryOp::Eq,
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Mod,
        BinaryOp::Lt,
    ];

    pub fn name(self) -> &'static str {
        match self {
            BinaryOp::Add => "+",
            BinaryOp::Sub => "-",
            BinaryOp::Mul => "*",
            BinaryOp::Div => "/",
            BinaryOp::Pow => "**",
            BinaryOp::Nroot => "nroot",
            BinaryOp::Logbase => "logbase",
            BinaryOp::Mod => "%",
            BinaryOp::FloorDiv => "//",
            BinaryOp::Gcd => "gcd",
            BinaryOp::Min => "min",
            BinaryOp::Max => "max",
            BinaryOp::Modinv => "modinv",
            BinaryOp::Lt => "<",
            BinaryOp::Le => "<=",
            BinaryOp::Eq => "==",
        }
    }

    /// Written between its operands, as in `(x + y)`.
    pub fn is_infix(self) -> bool {
        Self::INFIX.contains(&self)
    }

    /// Written as its name before its two operands, as in `gcd(x, y)`. The logarithm is
    /// neither this nor infix: its base goes in braces.
    pub fn is_function_form(self) -> bool {
        !self.is_infix() && self != BinaryOp::Logbase
    }

    pub fn from_name(name: &str) -> Option<BinaryOp> {
        Self::ALL.into_iter().find(|op| op.name() == name)
    }

    pub fn allows_int_right(self) -> bool {
        Self::INT_RIGHT.contains(&self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NamedConst {
    Pi,
    E,
    Phi,
    EulerGamma,
    Catalan,
}

impl NamedConst {
    pub const ALL: [NamedConst; 5] =
        [NamedConst::Pi, NamedConst::E, NamedConst::Phi, NamedConst::EulerGamma, NamedConst::Catalan];

    pub fn name(self) -> &'static str {
        match self {
            NamedConst::Pi => "pi",
            NamedConst::E => "e",
            NamedConst::Phi => "phi",
            NamedConst::EulerGamma => "euler_gamma",
            NamedConst::Catalan => "catalan",
        }
    }

    pub fn from_name(name: &str) -> Option<NamedConst> {
        Self::ALL.into_iter().find(|c| c.name() == name)
    }

    pub fn value(self) -> f64 {
        match self {
            NamedConst::Pi => std::f64::consts::PI,
            NamedConst::E => std::f64::consts::E,
            NamedConst::Phi => (1.0 + 5.0_f64.sqrt()) / 2.0,
            NamedConst::EulerGamma => 0.5772156649,
            NamedConst::Catalan => 0.915965594,
        }
    }
}

/// A literal number read from text. Whole and fractional literals print differently
/// (`1` and `1.0`), and an expression's text is its identity in `seeds.csv`, so the
/// distinction is kept.
#[derive(Clone, Copy, Debug)]
pub enum ConstValue {
    Int(i64),
    Float(f64),
}

impl ConstValue {
    pub fn as_f64(self) -> f64 {
        match self {
            ConstValue::Int(value) => value as f64,
            ConstValue::Float(value) => value,
        }
    }
}

impl PartialEq for ConstValue {
    /// Equal when numerically equal, so `1` equals `1.0`.
    fn eq(&self, other: &Self) -> bool {
        self.as_f64() == other.as_f64()
    }
}

impl fmt::Display for ConstValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConstValue::Int(value) => write!(f, "{value}"),
            ConstValue::Float(value) => f.write_str(&float_repr(*value)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    /// The variable `n`.
    Var,
    /// A literal read from text. Free in the fitness score.
    Const(ConstValue),
    Named(NamedConst),
    /// An integer constant placed by the search (1 to 10). Costs 3 in the fitness score and
    /// is only valid as the right operand of `**`, `nroot` and `logbase`.
    Int(i64),
    Unary(UnaryOp, Operand),
    Binary(BinaryOp, Operand, Operand),
    /// `if(c, x, y)`: a choice between two cases. It is x where the condition c is not zero
    /// and y where it is zero; only the case taken has to have a value.
    If(Operand, Operand, Operand),
}

/// An operand of an operator: a tree, held so that any number of trees can share it.
///
/// A tree is never changed once it is made. A copy of a tree holds the same operands, and a
/// tree that differs from another in one place holds new nodes from that place up to the root
/// and shares the rest ([`Node::with_replaced`]). So a child of a crossover or a mutation costs
/// the nodes on the way down to the change, however large its parents are.
///
/// Because it never changes, an operand keeps what is worked out about it when it is made:
/// its depth, its counts and a hash of its shape. A tree answers for these from its operands,
/// without a walk.
#[derive(Clone)]
pub struct Operand(Arc<Held>);

struct Held {
    node: Node,
    counts: Counts,
    shape: u128,
}

/// What a tree knows of itself without a walk.
#[derive(Clone, Copy)]
struct Counts {
    depth: usize,
    nodes: usize,
    /// Nodes that are operators, the root among them if it is one.
    operators: usize,
    named: usize,
    ints: usize,
    has_variable: bool,
    outside_search: bool,
    ints_placed_well: bool,
}

impl Counts {
    /// A tree's counts from those its operands keep. No count can pass what a walk of the
    /// tree would take, but a tree that shares its parts can be larger than any walk, so the
    /// sums stop at the largest number.
    fn of(node: &Node) -> Counts {
        let is_int = |operand: &Operand| matches!(**operand, Node::Int(_));
        let (outside_search, ints_placed_well) = match node {
            Node::Unary(op, _) => (!UnaryOp::SEARCH.contains(op), true),
            Node::Binary(op, left, right) => {
                (!BinaryOp::SEARCH.contains(op), (op.allows_int_right() || !is_int(right)) && !is_int(left))
            }
            Node::If(condition, then, otherwise) => (false, !is_int(condition) && !is_int(then) && !is_int(otherwise)),
            _ => (false, true),
        };
        let mut counts = Counts {
            depth: 0,
            nodes: 1,
            operators: usize::from(!node.is_leaf()),
            named: usize::from(matches!(node, Node::Named(_))),
            ints: usize::from(matches!(node, Node::Int(_))),
            has_variable: matches!(node, Node::Var),
            outside_search,
            ints_placed_well,
        };
        for operand in node.held() {
            let below = &operand.0.counts;
            counts.depth = counts.depth.max(below.depth);
            counts.nodes = counts.nodes.saturating_add(below.nodes);
            counts.operators = counts.operators.saturating_add(below.operators);
            counts.named = counts.named.saturating_add(below.named);
            counts.ints = counts.ints.saturating_add(below.ints);
            counts.has_variable |= below.has_variable;
            counts.outside_search |= below.outside_search;
            counts.ints_placed_well &= below.ints_placed_well;
        }
        counts.depth += 1;
        counts
    }
}

impl Operand {
    pub fn new(node: Node) -> Operand {
        let (counts, shape) = (Counts::of(&node), node.shape());
        Operand(Arc::new(Held { node, counts, shape }))
    }

    /// The tree, taken out. Other trees that hold this operand keep it.
    pub fn into_node(self) -> Node {
        Arc::try_unwrap(self.0).map_or_else(|shared| shared.node.clone(), |held| held.node)
    }

    /// Whether the two are one operand held twice, not two that are alike.
    pub fn is_shared_with(&self, other: &Operand) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    // What the tree below answers by adding up its operands, this one has at hand.

    pub fn depth(&self) -> usize {
        self.0.counts.depth
    }

    pub fn count_nodes(&self) -> usize {
        self.0.counts.nodes
    }

    pub fn count_operators(&self) -> usize {
        self.0.counts.operators
    }

    pub fn has_variable(&self) -> bool {
        self.0.counts.has_variable
    }

    /// See [`Node::shape`].
    pub fn shape(&self) -> u128 {
        self.0.shape
    }
}

impl std::ops::Deref for Operand {
    type Target = Node;

    fn deref(&self) -> &Node {
        &self.0.node
    }
}

impl PartialEq for Operand {
    /// Equal as trees. One operand held twice needs no look inside.
    fn eq(&self, other: &Operand) -> bool {
        let (ours, theirs) = (&self.0.counts, &other.0.counts);
        self.is_shared_with(other)
            || (ours.nodes == theirs.nodes && ours.depth == theirs.depth && self.0.node == other.0.node)
    }
}

impl fmt::Debug for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0.node, f)
    }
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0.node, f)
    }
}

/// One step of a 64-bit hash: take `part` into `hash`. For either one fixed, each value of
/// the other gives another result.
fn hash_step(hash: u64, multiplier: u64, part: u64) -> u64 {
    let mut mixed = hash.wrapping_mul(multiplier).wrapping_add(part);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    mixed ^ (mixed >> 31)
}

/// Two 64-bit hashes of the same parts, with a start and a multiplier of their own each,
/// side by side as one number.
#[derive(Clone, Copy)]
pub(crate) struct TwoHashes(u64, u64);

impl TwoHashes {
    pub(crate) fn new() -> TwoHashes {
        TwoHashes(0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344)
    }

    pub(crate) fn take(self, part: u64) -> TwoHashes {
        TwoHashes(
            hash_step(self.0, 0x9e37_79b9_7f4a_7c15, part),
            hash_step(self.1, 0xc2b2_ae3d_27d4_eb4f, part ^ 0xa5a5_a5a5_a5a5_a5a5),
        )
    }

    /// Take a number that is itself two hashes: each half goes to its own side.
    pub(crate) fn take_two(self, parts: u128) -> TwoHashes {
        TwoHashes(
            hash_step(self.0, 0x9e37_79b9_7f4a_7c15, (parts >> 64) as u64),
            hash_step(self.1, 0xc2b2_ae3d_27d4_eb4f, parts as u64),
        )
    }

    pub(crate) fn both(self) -> u128 {
        (u128::from(self.0) << 64) | u128::from(self.1)
    }
}

impl Node {
    pub fn unary(op: UnaryOp, child: Node) -> Node {
        Node::Unary(op, Operand::new(child))
    }

    pub fn binary(op: BinaryOp, left: Node, right: Node) -> Node {
        Node::Binary(op, Operand::new(left), Operand::new(right))
    }

    /// `if(condition, then, otherwise)`.
    pub fn if_else(condition: Node, then: Node, otherwise: Node) -> Node {
        Node::If(Operand::new(condition), Operand::new(then), Operand::new(otherwise))
    }

    pub fn is_leaf(&self) -> bool {
        !matches!(self, Node::Unary(..) | Node::Binary(..) | Node::If(..))
    }

    /// The operands of an operator as they are held, in the order they are written.
    pub(crate) fn held(&self) -> impl Iterator<Item = &Operand> {
        let operands: [Option<&Operand>; 3] = match self {
            Node::Unary(_, child) => [Some(child), None, None],
            Node::Binary(_, left, right) => [Some(left), Some(right), None],
            Node::If(condition, then, otherwise) => [Some(condition), Some(then), Some(otherwise)],
            _ => [None, None, None],
        };
        operands.into_iter().flatten()
    }

    /// The operands of an operator, in the order they are written; none for a leaf.
    pub fn operands(&self) -> impl Iterator<Item = &Node> {
        self.held().map(|operand| &**operand)
    }

    /// The same operator over operands of the caller's making: `operand_for` is asked for
    /// each in the order they are written, and gives back the one it was shown to keep it.
    /// A leaf comes back as it is.
    pub fn with_operands(&self, mut operand_for: impl FnMut(&Operand) -> Operand) -> Node {
        match self {
            Node::Unary(op, child) => Node::Unary(*op, operand_for(child)),
            Node::Binary(op, left, right) => {
                let left = operand_for(left);
                let right = operand_for(right);
                Node::Binary(*op, left, right)
            }
            Node::If(condition, then, otherwise) => {
                let condition = operand_for(condition);
                let then = operand_for(then);
                let otherwise = operand_for(otherwise);
                Node::If(condition, then, otherwise)
            }
            leaf => leaf.clone(),
        }
    }

    /// Whether the two are one tree: the same root over the very operands the other holds.
    /// Two trees that are alike but were made apart are not.
    pub fn is_same_tree(&self, other: &Node) -> bool {
        match (self, other) {
            (Node::Var, Node::Var) => true,
            (Node::Const(ConstValue::Int(ours)), Node::Const(ConstValue::Int(theirs))) => ours == theirs,
            (Node::Const(ConstValue::Float(ours)), Node::Const(ConstValue::Float(theirs))) => {
                ours.to_bits() == theirs.to_bits()
            }
            (Node::Named(ours), Node::Named(theirs)) => ours == theirs,
            (Node::Int(ours), Node::Int(theirs)) => ours == theirs,
            (Node::Unary(ours, _), Node::Unary(theirs, _)) if ours != theirs => false,
            (Node::Binary(ours, ..), Node::Binary(theirs, ..)) if ours != theirs => false,
            (Node::Unary(..), Node::Unary(..))
            | (Node::Binary(..), Node::Binary(..))
            | (Node::If(..), Node::If(..)) => {
                self.held().zip(other.held()).all(|(ours, theirs)| ours.is_shared_with(theirs))
            }
            _ => false,
        }
    }

    /// Nodes on the longest path from the root; a leaf has depth 1.
    pub fn depth(&self) -> usize {
        1 + self.held().map(Operand::depth).max().unwrap_or(0)
    }

    pub fn count_nodes(&self) -> usize {
        self.held().fold(1, |sum, operand| sum.saturating_add(operand.count_nodes()))
    }

    /// How many operators the tree holds below its root.
    pub fn count_inner_operators(&self) -> usize {
        self.held().fold(0, |sum, operand| sum.saturating_add(operand.count_operators()))
    }

    pub fn count_named_constants(&self) -> usize {
        Counts::of(self).named
    }

    pub fn count_int_constants(&self) -> usize {
        Counts::of(self).ints
    }

    pub fn has_variable(&self) -> bool {
        matches!(self, Node::Var) || self.held().any(Operand::has_variable)
    }

    /// Whether the tree holds an operator the search does not draw (see [`UnaryOp::SEARCH`]
    /// and [`BinaryOp::SEARCH`]).
    pub fn has_operator_outside_search(&self) -> bool {
        Counts::of(self).outside_search
    }

    /// True when every integer constant sits where one is allowed: as the right operand of
    /// `**`, `nroot` or `logbase`. An integer constant directly under a unary operator, or
    /// as the whole tree, passes.
    pub fn validate_int_constants(&self) -> bool {
        Counts::of(self).ints_placed_well
    }

    /// A hash of the tree's shape: two trees have the same one exactly when they are the same
    /// tree, node for node (but for a chance in 2^128). A constant read as `1` is not the one
    /// read as `1.0`, and neither is the constant 1 the search placed.
    ///
    /// It is made from the hashes the operands keep, so it costs the same for any tree.
    pub fn shape(&self) -> u128 {
        // A mark for the kind of node, then what tells two nodes of that kind apart, then the
        // operands. Each kind has a fixed number of operands.
        let hashes = TwoHashes::new();
        let hashes = match self {
            Node::Var => hashes.take(0),
            Node::Const(ConstValue::Int(value)) => hashes.take(1).take(*value as u64),
            Node::Const(ConstValue::Float(value)) => hashes.take(2).take(value.to_bits()),
            Node::Named(constant) => hashes.take(3).take(*constant as u64),
            // A constant the search placed prints like one read from text, and costs more.
            Node::Int(value) => hashes.take(4).take(*value as u64),
            Node::Unary(op, _) => hashes.take(5).take(*op as u64),
            Node::Binary(op, _, _) => hashes.take(6).take(*op as u64),
            Node::If(..) => hashes.take(7),
        };
        self.held().fold(hashes, |hashes, operand| hashes.take_two(operand.0.shape)).both()
    }

    /// The node at a position in pre-order (root is 0, then each operand's subtree in turn).
    pub fn node_at(&self, index: usize) -> &Node {
        let mut node = self;
        // Nodes still to pass, counted from `node`.
        let mut remaining = index;
        'down: while remaining > 0 {
            remaining -= 1;
            for operand in node.held() {
                if remaining < operand.count_nodes() {
                    node = operand;
                    continue 'down;
                }
                remaining -= operand.count_nodes();
            }
            panic!("pre-order index inside the tree");
        }
        node
    }

    /// A copy of the tree with the subtree at a pre-order position swapped for `replacement`.
    ///
    /// The copy holds new nodes from the swap up to the root and shares every other node with
    /// this tree.
    pub fn with_replaced(&self, index: usize, replacement: &Node) -> Node {
        assert!(index < self.count_nodes(), "pre-order index inside the tree");
        if index == 0 {
            return replacement.clone();
        }
        // Nodes still to pass before the swap, counted from the operand being looked at.
        let mut remaining = index - 1;
        let mut swapped = false;
        self.with_operands(|operand| {
            if swapped {
                return operand.clone();
            }
            if remaining < operand.count_nodes() {
                swapped = true;
                return Operand::new(operand.with_replaced(remaining, replacement));
            }
            remaining -= operand.count_nodes();
            operand.clone()
        })
    }

    /// Pre-order positions of the operator nodes below the root.
    pub fn inner_positions(&self) -> Vec<usize> {
        fn walk(node: &Node, next: &mut usize, out: &mut Vec<usize>) {
            let here = *next;
            *next += 1;
            if here != 0 && !node.is_leaf() {
                out.push(here);
            }
            for operand in node.operands() {
                walk(operand, next, out);
            }
        }
        let mut out = Vec::new();
        walk(self, &mut 0, &mut out);
        out
    }

    /// The pre-order position of one operator below the root: `inner_positions()[which]`,
    /// found without walking the tree.
    pub fn inner_position(&self, which: usize) -> usize {
        assert!(which < self.count_inner_operators(), "an operator below the root");
        let mut node = self;
        let mut position = 0;
        // Operators still to pass, counted from the first operand of `node`.
        let mut remaining = which;
        loop {
            // The position of the first operand of `node`.
            position += 1;
            let mut holder = None;
            for operand in node.held() {
                if remaining < operand.count_operators() {
                    holder = Some(operand);
                    break;
                }
                remaining -= operand.count_operators();
                position += operand.count_nodes();
            }
            // It holds operators, so it is one, and the first of them in pre-order.
            let operator = holder.expect("the count of operators says there is one");
            if remaining == 0 {
                return position;
            }
            remaining -= 1;
            node = operator;
        }
    }
}

impl fmt::Display for Node {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Node::Var => f.write_str("n"),
            Node::Const(value) => write!(f, "{value}"),
            Node::Named(constant) => f.write_str(constant.name()),
            Node::Int(value) => write!(f, "{value}"),
            Node::Unary(op, child) => write!(f, "{}({child})", op.name()),
            Node::Binary(BinaryOp::Logbase, left, right) => write!(f, "log_{{{right}}}({left})"),
            Node::Binary(op, left, right) if op.is_infix() => write!(f, "({left} {} {right})", op.name()),
            Node::Binary(op, left, right) => write!(f, "{}({left}, {right})", op.name()),
            Node::If(condition, then, otherwise) => write!(f, "if({condition}, {then}, {otherwise})"),
        }
    }
}
