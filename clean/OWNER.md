# The owner's words

The premises, target statements, ideas and instructions of the project's owner, quoted from the
record with the card that holds each. Under some entries, "On record" gives what has been built
or measured, and "Open" gives the exact statement the work stands at.

## The proof shape

- "a known object we can point at and say 'this is always in the window, because the machine
  works this way, and nothing the machine does can prevent it'" [docs__proof-search__human.md]
- "we don't have to see position, although that would be strong; just knowing there exists any
  position regardless of where it's located would be proof."
- "this is the mechanism that generates twin primes; for it to stop, condition X would have to
  hold; X cannot hold because of Y." [docs__handover.md, premise 7]
  On record: condition X is written in the kernel (`covering_of_not_infinite`).
  Open: Y, the reason X cannot hold.

## The premises [docs__handover.md]

1. "The lower bound is 2, and the task is to reach it."
2. "There is a reason the open slots always admit a twin pair inside the current window ... it
   lies in how the cycles interact to expose the 1 and 5 slots of the 6-cycle."
3. "The gears return to their starting point, and no gear can outpace the base cycle ... a
   larger circumference means a slower walk across the slots." On record: both halves are
   theorems; "This argument predicted a result before the result was found."
4. "The machine is fully constructed up to infinity, and infinite rotation resets it to its
   state at 0." On record: slot 0 always exposed, the pattern periodic and symmetric about 0,
   all theorems.
5. "Gears block once per rotation; every other position is open." "The machine is not to be
   evaluated for blockers but for exposure."
6. "Efficiency is not the goal; a closed form is ... a formula that yields the position." On
   record: a closed form for the next twin, verified to 10^16.
7. The contradiction form above.
8. "Rare mechanisms still count ... a low hit rate is not a defect."
9. "State-of-the-art difficulty is not evidence of impossibility." On record: correct twice in
   this programme.

The working rule: "Focus on the mechanics. Work out how the machine actually works and how its
components interact. Build and test, build and test. Use statistics only to verify a
construction that is already built and tested." "A hit that lands at a frequency approaching
zero at infinity still lands."

The measurement directive (2026-08-18): "Focus on finding NEW measurements, by exploring new
machine constructs derived from RELATIONSHIPS BETWEEN ITS PARTS. When the analysis points at
complexity - that's not a wall, that's the solution space we need to push into."

## The owner's argument, as the spine [research__proof__loop_algorithms.md]

"1. the machine always generates twin gaps; 2. sometimes a gap is blocked; 3. no mechanic of the
machine blocks the gaps permanently; 4. therefore the machine generates twins without end."
On record: kernel `OwnerArgument.lean`; lines 1 and 2 proved; line 4 proved from line 3.
Open: line 3, named Survival.

The argument that no gear set blocks for ever: five steps, each marked true in the record; it
proves the statement over the whole line. Open: the same statement inside the window.

The alignment at zero: "home is open because at 0 every gear sits at residue 0, and the two
neighbours are the one place no gear can reach - a gear striking them would divide 1."
On record: kernel `AlignmentLimit.lean`, `aligned_neighbour_factor`.

## Target statements

- The window statement (the boxing, 2026-09-13): "the window statement alone suffices. If for
  every prime q the window (q, q^2] holds a twin, then twins are infinite ... No layers, cycles
  or lookahead are needed." [research__proof__proof_skeleton_2026-09-11.md]
- The RANGE statement (2026-09-21): "for every machine q, some copy (30j - 1, 30j + 1) in
  (q, q#] has both legs prime." On record: 21 kernel modules; the kernel theorem
  nextprime(X)^2 < X# for every X >= 7; Lemmas 1-28 and N1-N28 proved by argument; the range
  statement holds at every twin node up to 39,377,242,978.
  Open: K, "for every twin node s >= 29 the least twin node t above s exists and satisfies
  t + 2 <= s#". K is equivalent to the range statement at every q.
  [research__proof__range_proof.md, research__proof__theory_tree.md]
- Only statements for every machine size count (rule of 2026-09-26).

## The machine's parts

- Engine, valves, manifold, exhaust (2026-09-06): "the motor is the engine, its pistons driving
  the prime gaps on an infinite camshaft; its combustion byproducts are the squares and
  compounds of its own primes (the q-smooth numbers); the clutch is the valve train that vents
  byproducts off the engine through the wheels' manifold into the exhaust. In the quiet zone
  every wheels-open number is byproduct times one wheel prime, each family (s, s') of smooth
  cofactors is a valve, the motor striking the cofactor vents every family but (1, 1), and the
  manifold's outlet is p_1^2". [README.md]
- The proof space (2026-09-07): "the valves' domain (Q, Q^2] with the manifold's and the
  valves' laws on the raw line; no descent to the engine's coordinate."
- The self-similar map (2026-09-07): "the exhaust's cap says nothing above Q acts inside
  (Q, Q^2] and the descent through theorem (E) says turn m of the manifold at Q is the engine's
  window at sqrt((m+1)Q): the same object at every scale, a self-similar map rather than an
  ascent." Open: nothing has been built on the map yet.
- The period as the arena (2026-09-06): "the machine {5..q} opens exactly prod(g-2) twin slots
  per period P and ... a twin is exactly one of those openings that also survives the primes
  above q." On record: two machines on one track, bottom and top; "the top machine has a doubly
  occupied placement for every q" is proved equivalent to the target.
  [research__proof__period_scale.md]
- The fold (the seed of the nesting): "that very first fold at 2, 3 creates the left / right
  blocking / open pattern that grows with each new gear, which also add their own left / right
  blocking patterns (but can never cancel the 2/3 one, they just cover some of its runs with
  theirs)". On record: proved exact, 0 mismatches over 198,798 members.
  [research__proof__fold_mechanic.md, research__proof__origin_mechanic.md]
- The base case (2026-09-07): "definitely worth pursuing the base case; the smallest machine
  that builds a twin pair is 2, 3." [research__proof__base_and_step.md]

## The fields [research__proof__fields_construction.md and the fields cards]

- "break each striking part out into a field, prove each field's behaviour systematically, then
  deal with their relationships bit by bit."
- "not the imprint (CRT, sieve) but the mechanism: pull the machine apart one step at a time,
  see how each field advances, how the fields' elements shift relative to each other, as
  numbers, as offsets from an origin." On record: steps 5->7 to 19->23, every arrow exact.
  Open: "which squared vectors leave a blind offset within (g'^2 - g^2)/6 columns".
- "each structure says where twins are not, hence where they are; use all of them." On record
  at g = 101: "the band parabolas remove 78%, and what they leave is a twin 997 times in 1000".
- "each result has specific locations." On record: "the twins are the offsets that lie on none
  of the progressions above, every progression being given by g alone" (233 ranges, 0
  disagreements).
- The draft proof (2026-09-20): "the machine always produces twin slots; no future state can
  prevent them, because every field of residues has a fixed shape and phase that can never
  enter a permanent covering state, and no set of gears creates a cycle that always blocks.
  Write the proof as if these facts hold ... then solidify each lemma one at a time."
  On record: every lemma but one is in the kernel. Open: lemma E4.
  [research__proof__field_proof_draft.md]
- "the products field lands h p at one column between h^2 and p^2" (the owner's law).
- "the fields are the many-body property split into distinct parts, so the next part is pairs."
  On record: pairs, triples, quadruples built.
- The window across cycles: on record, "the window across cycles is the machine's fixed
  openings being eaten only by higher:g fields of the next gears, one field per opening eaten
  ...; the first eater is always q' with the largest count." [research__proof__window_fields.md]

## The walk [research__proof__locator.md, anchors_walk.md, recursive_walk.md, loop_algorithms.md]

- "do not prove that the teeth cannot cover the landing zones; prove that nothing stops the walk
  from landing. Identify which fields each step of the walk passes through, and for each field
  prove why it steers toward the landing zone." [research__proof__walk_fields.md]
- "we just need one location." On record: at offsets 2, 10, 17 after a square, every machine 11
  to 20000 has a located twin.
- "a walk proven needs stepwise rules that pick the next anchor, no search, no pre-checking of
  landings, certification afterwards."
- "anchor decisions tied to squares and roots, plus a start rule, should navigate straight to an
  open twin." On record: 2258 of 2258 machines, offset at most 27 columns.
- "an axis must be an actual mirror of a gear combination, a multiple of M = the product of the
  chosen gears ...; no offsets; the mirror is a property of the combined gears." On record: 665
  of 665 landings are twins for {2, 3} and {2, 3, 5}.
- The owner's assessment (2026-09-13): "the walk is a working locator algorithm. Its steps are
  proved (axis rule, kill rule, certification rule). Started at (5, 7) with the square,
  blind-class and caustic anchors, it lands on a window twin on every machine tried, and in its
  reduced form (the landing is the column two after the square of a gear between sqrt q and q)
  on every machine to 20000."
  Open: "a termination proof: that a landing place exists in (sqrt q, q] for every q."
- The primorial flip (2026-09-14): "a walk that carries every residue from an open pair (the
  primorial does) and still converges in the window: flip on the machine's primorial, then flip
  back on partial primorials." On record: kernel `MirrorWalkDescent.lean`; a twin among the
  landings at all 299 machines 11 to 2000. Open: "That the stripes of P_s have a gap at some t
  at most (q^2 - 1)/(2 P_s)".
- The loop charter (2026-09-15): "the mirror action is the only provable way to bring residues
  along the number line; construct an algorithm that picks up all the required residues along a
  walk to guarantee an open flip in the window". On record: a walk that carries residues by
  mirrors only, reads only its own phases, and lands on a twin at every machine tested; a reach
  theorem. Open: its proof for every machine.

## Questions the owner asked, with what is on record

- "what is the longest open stretch made from - is it alignment of the ends, or the middle
  parts of the meta sieves?" On record: "It is the ends ... a row of ordinary lower gaps whose
  junctions the top three gears strike." [research__proof__ends_or_middles.md]
- "four engines with the identical gap, more than a coincidence?" On record: "Yes, a
  mechanism" (Law W103). [research__proof__manifold_census_large.md]
- "name the properties a future gear would need to kill a twin slot." On record: kernel
  `new_gear_only_square`; `top_gear_cofactor`; `teeth_separation`.
- How the gears strike adjacent stretches: on record, the two stretches of p and q see
  identical phases at every gear dividing (q - p)(q + p).

## The tools list (to be extended as tools are tried)

"set theory (the objects as sets and their algebra: unions, complements, products, fibres,
quotients); bitwise operations, on the numbers themselves and on the sieve and gap structures
(blocked patterns as bit strings, strikes as masks, AND/OR/XOR of gears' patterns, shifts as
re-phasings, popcounts as coverage); linear algebra (incidence and transfer matrices, ranks,
kernels, eigenstructure of the gears' actions); complex numbers and characters (roots of unity,
Fourier and pole-phase views); the walk (the path from any point to the next event, its layered
form, its closed form as a least-excluded value); and any other method with a different native
object (order theory, topology of the torus, formal languages for gap words, generating
functions)."
