# Session 41: one idea from unstick3.md, built

Owner: session 40 checks out (phases, uncovered sets, depth 17, the control 20.34%); the fiber test is not run (by
session 38 size enters only where R' <= g, and in the fiber that is R' = 29 alone, the real point). Foreground only.

## 1. The choice (written before building)

What each untried tool could prove that a count over phase vectors cannot, and what would show it is the count again:
- Linear algebra over the phase vectors: the covering condition as a system of congruences, its rank and Smith form.
  Could prove: the exact lattice of positions blocked by a set of rows. Count again if: by CRT every squared vector is
  the square of some integer, so the real vector satisfies no linear relation the others lack; only the lattice of
  the free torus results. Weak.
- Gap words and deletion automata: the home pattern as a word, rows as deleting automata. Could prove: the language
  of surviving words. Count again if: the language at the actual phases is one word of the period census (excluded by
  the owner). Weak.
- The walk transposed (position fixed, turn varying): rows join at m_p, so size is in it. Could prove: the first open
  turn of a position. Count again if: the m-sieve is a twin problem in a progression of step Q, with phases again the
  residues of one integer. Medium.
- Bitwise on the masks: parity words. Count again if: the parity is a function of the residues only. Weak.
- Transfer automaton over the gears with the gears' capacity. States are the uncovered sets, processed gear by gear.
  A gear h above L - 1 strikes at most 2 offsets of [1, L - 1], whatever its phase (two classes mod h, one offset each).
  - Could prove: a certificate of passing for a specific state, "|U_k| exceeds the capacity of the remaining gears",
    which does not depend on the phases of the remaining gears at all. Its exact form is a closure statement about one
    state, not a share of vectors.
  - Count again if: the certificate at the real point needs a lower bound on |U_k|, the number of offsets the low gears
    leave open, i.e. a sieve count on the real vector (R.9.3's form).
Choice: the transfer automaton with capacity. Reason in three lines:
- It is the only tool here whose exact statement (capacity safety) is phase-free on the top gears, the part where
  size was claimed to act.
- It gives a certificate attached to one state, a closure property, and so cannot be a share.
- Its failure mode is named in advance: the certificate reduces to a survivor count of the low gears.

## 2. The construction (pre-registered)

Automaton A_g for the family S_g (phi_h a nonzero square for h < g, phi_g = 0), offsets [1, L - 1].
- Levels: the gears in increasing order. Level-k state: U_k, the offsets not struck by the gears up to h_k.
- Transitions: for every allowed phase of the next gear, U -> U minus strike(h, phi).
- Safe(U, k): every completion by the remaining gears at allowed phases leaves an offset (exact, by backward
  recursion).
- Capacity (PROVED bound): cap(U, k) = sum over the remaining gears h of max_phi |strike(h, phi) intersect U|. If
  |U| > cap(U, k), U is safe (capacity-safe). For a gear h >= L - 1 the max is at most 2. For the gear g at phase 0
  the strike set is fixed: offsets i = 0 and i = 2/6 mod g.
- Report the object: reachable states per level, the safe ones, the capacity-safe ones; the real path's states, its
  first safe level, its first capacity-safe level.
### T1 (pre-registered): g = 5, 7, 11, 13, 17 (S_g has no covering vector)
Predictions:
- Every reachable state at every level is safe (S_g has no covering vector at these g): 0 exceptions.
- The real path is capacity-safe at the level where the remaining gears are all above L - 1, or earlier.
- The number of reachable states at the last level equals the number of distinct real-shaped uncovered sets, reported.
### T2 (pre-registered): g = 29 (382 covering vectors)
Predictions:
- The real path is capacity-safe from level 19 on: U_19 = {2, 3, 7, 17} has 4 offsets; the remaining gears are 23 (at
  most 2 offsets of [1, 19]) and 29 at phase 0 (strikes only offset 10, outside U_19), so cap = 2 < 4.
- No state on the path of a covering vector is capacity-safe or safe at any level (PROVED: a safe state has no covering
  completion): 0 exceptions.
- The real path's first exactly-safe level is at most its first capacity-safe level.
Refuted by: an exception (a fault), or the real path not capacity-safe at 19.

## 3. What the construction gives at the real point (pre-registered)

At the real point it gives a certificate (U_k, cap) at a definite level; at a covering vector it gives none, at any
level. Prediction: the certificate at the real point needs |U_k(real)| > cap, and |U_k(real)| is the survivor count of
the gears up to h_k at the real phases. So for every g the route asks for "the low gears leave more offsets than twice
the number of top gears", the count again (R.9.3's form). This is stated as the expected outcome, to be confirmed or
refuted by what the automaton shows.

## T1 results (`session41.py t1`)

The automaton A_g for S_g, per level (gear: reachable states, safe, capacity-safe; capacity-safe but not safe):
- g = 5 (offsets 1..3): 5: 1, 1, 1; 0. Real path {1, 3}.
- g = 7 (1..11): 5: 2, 2, 2; 7: 2, 2, 2; 0. Real path {2, 4, 5, 7, 9, 10} (cap 2) -> {2, 4, 9, 10}.
- g = 11 (1..7): 5: 2, 2, 2; 7: 6, 6, 6; 11: 6, 6, 6; 0. Real path {2, 3, 5, 7} (cap 2) -> {3, 5}.
- g = 13 (1..19): 5: 2, 2, 2; 7: 6, 6, 6; 11: 28, 28, 28; 13: 28, 28, 28; 0. Real path: 11 offsets (cap 8) -> 10 (cap 3)
  -> 8 (cap 1) -> {2, 4, 5, 10, 12, 17, 19}.
- g = 17 (1..11): 5: 2, 2, 0; 7: 6, 6, 6; 11: 20, 20, 20; 13: 36, 36, 36; 17: 36, 36, 36; 0. Real path
  {2, 4, 5, 7, 9, 10} (cap 6) -> {4, 5, 10} (cap 2) -> {4, 10} (cap 1) -> {4, 10}.
- Every reachable state is safe at g = 5..17 (0 exceptions). The real path is first safe at gear 5, and first
  capacity-safe at gear 5 (g = 5, 7, 11, 13) and at gear 7 (g = 17).
- The family statement this gives (PROVED by the automaton, exact): for g = 5..17 every state of S_g is capacity-safe
  from gear 7 on (from gear 5 at g <= 13). So S_g passes for g <= 17 by capacity alone: after the gears 5 and 7, every
  uncovered set is larger than the most the remaining gears can strike, whatever their phases. This is a second
  structural pass through g = 17, beside U (session 37).
Scorecard: holds.

## T2 results (`session41.py t2`)

The automaton A_29 (offsets 1..19), per level (gear: reachable states, safe, capacity-safe):
5: 2, 0, 0; 7: 6, 1, 0; 11: 28, 13, 3; 13: 120, 93, 64; 17: 502, 461, 418; 19: 1031, 1013, 1003; 23: 1395, 1393, 1393;
29: 741, 740, 740 (the one unsafe final state is the empty set). Capacity-safe but not safe: 0 at every level.
- Real path: {2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18} (cap 15), {2, 3, 5, 7, 10, 12, 17, 18} (cap 12),
  {2, 3, 7, 10, 17, 18} (cap 7), {2, 3, 7, 10, 17} (cap 5), {2, 3, 7, 17} (cap 3), {2, 3, 7, 17} (cap 2), {3, 7}, {3, 7}.
  First safe level: 17. First capacity-safe level: 17 (4 offsets against capacity 3: gear 19 at most 1 of them, gear 23
  at most 2, gear 29 at phase 0 none). The prediction "capacity-safe from 19 on" holds (it is so already from 17).
- Covering paths: 382; states on them that are safe or capacity-safe: 0.
Scorecard: holds.

## 3. What the construction gives at the real point

At the real point it gives a certificate: the state U_17 = {2, 3, 7, 17} with capacity 3. That state passes for every
phase of the gears 19, 23 (and 29 at 0), with no reference to the real top phases. At a covering vector it gives none,
at any level (0 of the states on the 382 covering paths). Read against session 39's claim: the certificate does not use
the top comb at all. The top gears enter only through their capacity (at most 2 offsets each when h >= L - 1), which is
the same for every phase. So at g = 29 size does not act through the top gears' phases; the real vector is decided by
the low gears 5..17 leaving 4 offsets where the remaining gears can strike at most 3.

What it is, for every g. The certificate exists at the real point iff at some level k the real survivors U_k exceed
the remaining gears' capacity. The top gears' capacity is about 2 per gear above L - 1. So the route asks: the gears
up to about L - 1, at the real phases, leave more offsets of [1, L - 1] than twice the number of gears in (L - 1, g].
That is a survivor count on the real vector, the form of R.9.3 (C7-2 capacity against the rows below): the count
again, as predicted.

What is not the count: the family statement of T1 (every state of S_g capacity-safe after gears 5, 7 for g <= 17).
It is a closure property that holds without looking at any vector's phases beyond 5 and 7. It is lost at g = 29,
where 2 states after gear 5 and 5 of 6 after gear 7 are unsafe.

## Laws (register)

- CA (line V, PROVED, exact bound). A state U after gear h_k is safe when |U| > the sum over the remaining gears of
  max_phi |strike(h, phi) intersect U| (at most 2 per gear h >= L - 1); 0 states capacity-safe and not safe at
  g = 5..17 and 29.
- CA17 (line V, PROVED by the automaton). For g = 5..17 every reachable state of S_g is capacity-safe from gear 7 on.

## Next

Line V stands at S2 (OPEN). The automaton gives the real point a phase-free certificate at g = 29 (U_17 = {2, 3, 7, 17},
capacity 3), and reduces every g to a survivor count of the low gears at the real phases. Next construction: the
family-level form, which was not the count. For which g does a level k(g) exist at which every state of S_g reachable
from the real low prefix is capacity-safe? This holds at g <= 17 with k = 7. Build it for the next g with covering
vectors (29: the real prefix's states at levels 11, 13, 17), and find whether a prefix-closure certificate (all
completions of the real prefix up to level k are capacity-safe) appears at a level below the real path's own (17).
