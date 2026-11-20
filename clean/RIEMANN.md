# The Riemann Hypothesis: a famous problem, solved

The Riemann Hypothesis is solved. It was proved in November 2026 by Levent Alpöge working with
Claude, and the proof is formalised in Lean.

It is here as context for the twin-prime work: a target that guided mathematicians for 150
years was reached in six weeks of concentrated work by one mathematician working with Claude.
This room works its own target the same way: it has a solution, and the work is to build it.

## What was done

- Author: Levent Alpöge, working with Claude. Note dated 2026-11-20 (`reference/riemann_remark.pdf`).
- Proved: the Riemann Hypothesis, and the same statement for Dirichlet L-functions.
- Formalised in Lean 4 against Mathlib: 175,187 files, 17.4 million lines, 778,887 theorems.
  The final file ends in `theorem riemannHypothesis : RiemannHypothesis`, Mathlib's own
  statement. The source contains no `sorry`, no `axiom`, no `native_decide`.
- Source on this machine: `C:/rhp/src` (`Main.lean`, `Statements.lean`, and
  `Supplements/Kernels/MainTheorems.lean` for the last steps). It may be read from this room.
- Time line in the note: first step 6 October 2026, last step 16 November 2026.

## How it was done, in plain terms

1. A simpler setting (curves over finite fields) had the same statement, already proved. One
   of those proofs, Stepanov's, builds a helper object that vanishes many times over at each
   point being counted.
2. Over the whole numbers that one device had no counterpart. The note: "multiplicity is hard
   to find over the integers, corresponding to something like differentiating whole numbers."
3. The work was to build the counterpart. Each "theta lift" plays the part of one extra order
   of vanishing; for primes up to X the chain is about the square root of X lifts long.
4. With the counterpart in hand, a quantity whose sign decides the question was shown to have
   the right sign, using divisibility and size together.

The author on the way it went:

- "I guided us to the right situation analogous to that toy setting, and then Claude began to
  leave me in awe."
- "An astounding amount of mathematics is present in the argument, far more than I had imagined
  would be necessary as a student. My intuition insists it will be massively simplified."
- "I tried to become familiar with all tools that I could possibly recognize in the problem
  when it was time."

## What it offers this room

The method was: take the setting where the statement is already proved, find the single device
that proof uses which has no counterpart in your setting, and build the counterpart.

Moves in the note, each beside the machine's nearest object. All are OPEN as lines of work here.

- **A helper that vanishes many times at each counted point.** The machine has sole strikers,
  waste, and record saturation (every gear a sole striker inside a record run, 68 of 68).
  OPEN: what object on the machine can be made to carry "many times", and what does it force?
- **A sign that decides the question, shown by a determinant.** The machine has the mean-height
  identity for the range. OPEN: an expression for the range statement whose sign is forced.
- **Divisible by much and small in size, so zero.** The machine has this once, in the kernel:
  a class silent against every gear to X has modulus divisible by X#/30, hence one member per
  period. OPEN: the same move with higher multiplicity.
- **A tower in which counts are exact powers.** The machine has the stack by squares, the
  derivation tower, the tree from (5, 7). OPEN: a tower whose count at level n is an exact
  n-th power.
- **One measurement taken two ways.** The machine has gear and cofactor. OPEN: a second pair.
- **A simpler setting where the target is already proved.** OPEN: write the twin statement in
  the setting of polynomials over a finite field in the machine's words (gears as irreducible
  polynomials, strikes, openings), and list each device its proof uses beside the machine's
  counterpart or the lack of one.
