# The machine

A short construction in the owner's vocabulary. Exact definitions, with source lines, are in the
cards named in brackets (all under `knowledge/`).

## The line and the gears

- The line is the natural numbers. Every prime is a gear. A gear strikes its multiples: once
  per rotation, and every other position is open. "The machine is not to be evaluated for
  blockers but for exposure."
- Gears 2 and 3 make the first fold. What they leave are the pairs (6k - 1, 6k + 1); k is the
  column and the two numbers are its members.
- A gear g >= 5 strikes column k when it divides a member. That is k = +u_g or -u_g (mod g),
  with u_g the inverse of 6 mod g: two teeth per rotation of g columns.
- A column no gear strikes is an opening.
  [docs__handover.md, README.md, docs__proofs__02-tooth-rule.md]

## A machine, its period, its home

- Machine q is the set of gears up to the prime q. Its pattern repeats with period q# (the
  product of its gears) and is mirror-symmetric about 0.
- Per period, machine {5..q} has exactly prod (g - 2) openings.
- Column 0, the pair (-1, 1), is open in every machine: at 0 every gear sits at residue 0, and
  a gear striking a neighbour of 0 would divide 1. This is the home pair. Its copies sit at
  every multiple of the period.
  [docs__proofs__03-always-open-columns.md, research__proof__loop_algorithms.md]

## Window, section, stretch

- The window of machine q is (q, q^2]. A pair in the window that is open under machine q is a
  twin prime pair: a composite member would have a prime factor at most its square root, which
  is a gear of the machine. Theorem (E) gives the sharper form: a column with 6k + 1 below the
  next prime's square is struck by machine q exactly when it is struck by the gears up to
  sqrt(6k + 1).
- The owner's boxing (2026-09-13): the window statement alone suffices. If for every prime q
  the window holds a twin, twins are infinite.
- A section is the piece between consecutive squares, [p^2, p'^2). Between the squares g^2 and
  g'^2 the only new field is `higher:g`.
- A stretch is a run of columns; a blocked stretch is a run with no opening.
  [research__proof__proof_skeleton_2026-09-11.md, research__proof__position_frontier.md,
  research__proof__fields_sample_run.md]

## Engine, valves, manifold, exhaust

One word per object (owner, 2026-09-06):

- ENGINE: the gears up to q.
- MANIFOLD: the primes in (q, q#], as a machine on the raw line.
- VALVES: the engine acting inside the manifold's open set.
- EXHAUST: every tier above the manifold.
- The owner's cap: in (Q, Q^2] every strike of a third gear is a home strike or a duplicate of
  a lower strike, so a pair open under engine and manifold there is a twin prime pair. Kernel:
  `exhaust_home_or_echo`, `open_iff_twin`.
- The stack by squares (owner, 2026-09-07): machine k, its square part, its band; "a slot open
  under all of them is a twin".
  [research__proof__objects_ledger.md, README.md, docs__proofs__23-stack-and-exhaust.md,
  research__proof__top_machine_1.md to top_machine_8.md]

## The fields

The owner's construction for all pattern work. A field is a grid: columns are the natural
numbers, every integer; rows are gears, one row for every gear that takes part. Field ids:
`multiples`, `squares`, `products:j`, `higher:g`, `higher1:g`, `lower:g`, `lower1:g`. Full
description and the tool in `.claude/skills/fields-explorer/SKILL.md`.
[research__proof__fields_construction.md, research__proof__fields.md,
research__proof__window_fields.md, research__proof__walk_fields.md]

## Flips and walks

- A flip is a mirror about an axis where a chosen set of gears all sit at 0, a multiple of the
  product M of those gears (2, 3 mirror at 6; 2, 3, 5 at 30; 2, 3, 11 at 66). "The mirror is a
  property of the combined gears."
- Two flips compose to a shift; multi-step walks on real mirror axes reach exactly the landings
  one flip reaches.
- The walk as a locator (owner, 2026-09-13): steps proved (axis rule, kill rule, certification
  rule); it lands on a window twin on every machine tried.
  [research__proof__locator.md, research__proof__anchors_walk.md,
  research__proof__recursive_walk.md, research__proof__loop_algorithms.md,
  research__proof__spiral.md]

## Machine 5 as the cycle, and the range

The owner's construction of 2026-09-21:

- Machine 5 is base 2, 3 with gear 5, period 30. Its known opening (-1, 1) recurs at every
  multiple of 30: the copies (30k - 1, 30k + 1). The two numbers of a copy are its legs.
- Every gear above 5 is overlay. Gear g strikes copy j when j^2 = a_g^2 (mod g), with a_g the
  inverse of 30 mod g.
- A gear acts on copy j only once g^2 <= 30j + 1. A copy is revealed when no gear that can act
  at its height strikes it; a revealed copy is a twin prime pair.
- Survivors of machine q: the copies j with gcd(900 j^2 - 1, q#/30) = 1; there are prod (g - 2)
  of them per period.
- RANGE statement (the owner's target): for every machine q, some copy (30j - 1, 30j + 1) in
  (q, q#] has both legs prime.
- A twin node is a prime s with s + 2 prime.
  [research__proof__theory_tree.md, research__proof__range_proof.md,
  research__proof__range_generality_ledger.md, research__proof__range_line_map.md,
  research__proof__range_kernel_2026-09-25.md, research__proof__range_kernel2_2026-09-25.md]
