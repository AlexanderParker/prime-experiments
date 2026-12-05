# Unstick protocol, round 3 (session 39): the parabola line, line M, line V

Line V parked (owner): OPEN at S2 for every g; size rule VL MEASURED at g = 17, 29, 37; in S_g the real class is
R = g exactly. The run census mod 6 P_g is not run. No new computation in this round.

## 1. The wall: one statement

In the machine's words. Take a square origin R^2 and the segment of columns after (or around) it up to the next
rung's square. Every active row k (the primes from 5 up to the rung) strikes the segment in two classes of columns,
placed by the phase R^2 mod k. The wall statement:

  W(R, segment): the active rows, each at the phase R^2 mod k, do not cover the segment.

The segment's columns are actual numbers below the square of the next row, so an uncovered column is a twin pair.

| line | the form W takes there | segment | active rows and phases | last law proved before the wall |
|---|---|---|---|---|
| parabola (R.9.4 in (u, j, d)) | some home-open non-SD column has neither member on a point (j, y) of u = j(12P + j) - y^2, 0 <= j <= J_top | home period around (6 P_s)^2, \|u\| <= 3 P_s - 2 | home rows <= s at phase 0 (the home pattern); rows s < k <= 6 P_s + 1 at (6 P_s)^2 mod k, i.e. the points (j, y) = factor pairs | TO (session 33): the top-open columns are exactly the complement of the admissible bundle images; flat in u; no position-named family top-open for every s |
| line M (R.9.4 in walk coordinates) | the joining rows s < p <= y* do not strike every opening of the home pattern Seg_s(-3 P_s, 6 P_s) | the same home period, as a segment of the periodic machine {5..s} | joining rows, each two forbidden classes -o, -o - 2 mod p (o the offset), moving by -Q' per turn | JR (session 36): an opening is carried past p iff it avoids the two classes; inside p's stretch the strikes are p m' (C7-2), 252 of 276 first strikes come from rows past their stretch |
| line V (S2 at every g) | the real squared vector (g^2 mod h), h <= g, leaves a blind offset in [1, L - 1] | the stretch [g^2, g'^2), L = (g'^2 - g^2)/6 | gears 5..g at phases (g mod h)^2, the newest at phase 0 | VL (session 38): in S_g the real class is the least lift R = g; failing lifts start at 1423, 5717, 2117, all above g'^2 (MEASURED) |

## 2. Per line: object, vectors, stop, ideas

### The parabola line (R.9.4 in (u, j, d))

Object: the home period around (6 P_s)^2 against the points of the family u = j(12P + j) - y^2.
Vectors and what each measured:
- PB and PBm: each parabola hits half the home-open classes of each home row; the sieve on j by small moduli is flat
  against the twins.
- NS: above J1 one point per j, i.e. the row field read along j.
- TR, GK/AB, TL/T: one strike per top row; adjacent parabolas co-strike once per (t, c); the transpose exchanges
  factors and gaps.
- TO and F1..F5: top-open is flat in u, and no family named by position is top-open.
Where it stopped: "u is in no top image" is "36P^2 + u has no divisor in (3P - 2, sqrt N]". TL/T sends it back to
the same two-apart question at M = k(2x - k) - 2. PBm shows every residue class is reachable. TO shows the
complement has no position law. The part's openness is a divisor-free condition with no residue or position
obstruction inside the part.
Ideas not tried:
- P1, bitwise on the strike patterns (toolbox). Treat the top images as a bit string over u, produced run by run in
  d. Inside a run of fixed j the images step by 4(j + d + 1), so the bit string is a union of quadratic progressions.
  (a) Take the AND-NOT of the top-image mask with the middle-row mask: the bit string of columns that only the
  middle rows decide. Read its run-length word, the gap-word language. (b) XOR the top-image masks of consecutive
  scales s and s' through PX, c_k(s') = s'^2 c_k(s): which bits persist, as a bitwise law in place of a share.
- P2, the sawtooth as a rotation. The top image is u(d) = -2a{d^2/(2a)}, with a = 6P - d and the rotation number
  d^2/(2(6P - d)) of second difference near 1/(6P). (a) Find the resonant d, where d/(6P) is near p/q with q small.
  There the images cluster, and the windows between clusters may be provably empty of top images. Prove a window
  per resonance. (b) The three-gap structure of the rotation: inside a run of j the gaps between consecutive images
  take at most three lengths, which would give an exact gap word of the top images per run.
- P3, transfer matrix over the gear phases (toolbox). The admissibility of a bundle point (d != 0, -2j mod p) as j
  -> j + 1 is a walk on the classes (j mod p, d mod p). (a) Build the transfer matrix of the allowed (j, d) classes
  over the home rows, and its powers: which bundles' images are forced to avoid the home-open classes together.
  (b) Its spectrum against the flat share: an eigenvector concentrated on a class set would be a structured family.

### Line M (R.9.4 in walk coordinates)

Object: the tracked walks Q' = Q + 6 P_y t, and the joining rows acting on the home pattern.
Vectors:
- SM (the map), RE (reach), WK (the walk), SO / N3 (same object, carried only at the full period), TSG / DMP (turn
  = segment of the periodic machine; SO = F1, tracked walks = chain of centres).
- JR (joining rows as two classes each, built from the walk phases).
Where it stopped: N3 and DMP show the same-object relation is carried only by Q' = Q mod 6 P_y, the primorial period
itself, so no smaller scale carries an opening up to the larger one. JR reduces R.9.4 to a covering of the home
pattern by joining rows with two classes each. Their phases are the residues of one integer, (6 P_s)^2, and no law
was found that relates the phases of different joining rows.
Ideas not tried:
- M1, the walk as a path, transposed (toolbox). Fix the local position n and follow the turn index m. Row p blocks
  n at the turns with m Q' = -n or -n - 2 (mod p): one or two classes of m mod p. So along the walk each position
  sees a sieve in m with at most two classes per row, the same shape with the roles of position and time exchanged.
  (a) Build the m-sieve of one position n: its first open turn, and whether the m-sieve has a structure the
  n-sieve lacks (the rows join at m_p, so small m sees few rows). (b) Prove a pairing law between the n-sieve at
  turn m and the m-sieve at position n, both sets of the same integers mQ' + n, read in two orders.
- M2, linear algebra over the phase vectors (toolbox). The offsets mQ' mod p for p in the joining band form a line
  in the torus; the forbidden sets are pairs of parallel slabs. (a) The lattice of (m, n) pairs that hit a given
  set of slabs: write the covering condition as a system of linear congruences and find its rank over the joining
  rows. (b) Smith normal form of the system for two joining rows at once: the exact set of (m, n) blocked by both, as
  a lattice, against the single-row lattices.
- M3, gap-word languages (toolbox). The home pattern Seg_s is a fixed word over {open, struck}. Each joining row
  deletes the letters in two classes mod p. (a) The language of gap words of Seg_s, finite for each s, and the
  automaton of one row's deletions; the surviving language after the rows s < p <= y* at their actual phases.
  (b) The least number of rows at free phases needed to delete every open letter of Seg_s (an exact cover number
  of the word), against the joining rows' actual phases.

### Line V (S2 at every g)

Object: the squared phase vector of g on the gears 5..g, and its covering of [1, L - 1].
Vectors:
- VX (blind = twin), C (covering), R (record route), U (universal blind class).
- VC (gear 5 in every minimal cover; no shared class at 29), VL (lifts).
Where it stopped:
- U gives a structural pass through g = 17. The blind set of the gears to 23 has share about 0.01%, and from 37 none.
- R covers g = 19, 23.
- At g = 29 the real vector is one of 142,560 vectors of S_29, of which 382 cover, and every phase of every gear
  occurs among those 382.
- The one property that separates the real class is the size of its lift (R = g, the least of S_g). For R <= g the
  columns are actual numbers below g'^2, where covering is "no twin in the stretch", which is S2 again.
Ideas not tried:
- V1, transfer matrix over the gear phases (toolbox). Process the gears in increasing order, the state being the
  set of offsets still uncovered. The real vector is one path, the covering vectors are the paths to the empty
  state. (a) Build the automaton at g = 17 and 29 explicitly. Record the reachable states per gear level, the real
  path's state at each level, and the last gear at which the real path's surviving offset loses its last
  competitor. (b) The lineage of the twin: which offset of the real path survives, and at which depth every other
  offset was struck, as a law in the roots.
- V2, the quotient profile. The real roots are r_h = g - h floor(g/h): one integer read on every gear, with the
  quotient profile (floor(g/h))_h. A covering class's least lift R' has a large quotient profile. (a) The family of
  vectors whose roots share the real quotient profile is exactly the integers R' with floor(R'/h) = floor(g/h) for
  every gear (an interval of roots near g). Prove that and read its covering. (b) Bound how far a covering lift's
  quotient profile must sit from the real one, as a law in the gears.
- V3, bitwise on the strike masks (toolbox). (a) The parity (XOR) of the strike masks per offset, i.e. the number of
  gears striking an offset, mod 2: whether the real vector's parity word differs from the covering vectors' in a
  fixed pattern. (b) The AND of the complements, built gear by gear as a bit string: the real lineage as a sequence
  of bit operations.

## 3. The shadow

What each line needed and could not build:
- The parabola line needed a reason why the single strikes of the many top and middle rows, each at a position fixed
  by the square, leave a home-open column.
- Line M needed a relation between the phases of different joining rows, all of them residues of one square.
- Line V needed a property of the real squared vector, again the residues of one square, that the covering vectors
  lack, and found only the size of the root.

The object all three trace around: the phase vector of a square origin is not a free point of the torus; it is the
image of one integer R under k -> R^2 mod k, and every line used only its residues. Read through the root R, each
row's phase is (R mod k)^2 = (R - k floor(R/k))^2: the residues of the root are fixed by the quotient profile
(floor(R/k))_k. A covering vector of the residue world has an arbitrary profile, and its least lift is a large
integer (1423, 5717, 2117 at g = 17, 29). The real vector has the profile of a small integer.

The shadow, defined. For a set of rows H and an integer R, the quotient profile is q_R = (floor(R/k))_(k in H), and
the root vector is r_R = (R - k q_R(k))_(k in H). Two integers R, R' have the same root vector mod every row iff
R = R' mod prod H. They have the same quotient profile iff they lie in one cell of the arrangement of the lines
R = k m (k in H, m integer): an interval of integers. The shadow object is the arrangement of these cells, the floor
lattice of the rows, read together with the covering set. W at a square origin R^2 asks whether the cell containing
R holds a covering root. The residue world sees the class of R mod prod H; the floor lattice sees the cell. Every line
so far worked in the residue world.

### Where size enters, exactly (PROVED, one line)

For the gears H = 5..g and the real root g, the cell C(g) = {R' : floor(R'/h) = floor(g/h) for every h in H} is
[g, m(g) - 1], with m(g) the least multiple of a gear above g. At g = 29 this is [29, 29] (30 = 5 x 6). So the
residue class together with the quotient profile is the integer itself. The floor lattice adds no structure beyond
the integer R. The shadow is the size of the root acting inside the residue world.

Size enters through the rows where R mod k is itself small: the top rows k in (R/2, R], whose residues are R - k (the
gap to the root), and whose phases are (R - k)^2, actual squares of small integers. These are:
- in line V, the gears h in (g/2, g], with phases (g - h)^2;
- in the parabola line, the top rows a = 6P - d, with phases d^2 (the level law, TR);
- in line M, the joining rows near the rung.
Below R/2 the residues R - k floor(R/k) carry the quotient floor(R/k) >= 2 and look like free residues; that is
where every line found the real vector typical.

### The first exact construction (pre-registered; the next session's test)

Construction SE (separation depth), line V at its smallest case with covering vectors in the real family, g = 29.
- Objects. Order the gears 5 < 7 < ... < 29. For a vector of S_29, its uncovered set after the gears up to k is
  U_k, a subset of [1, 19]. The real vector's path is U_k(real), ending at {3, 7} (the twins). Each of the 382 covering
  vectors' paths ends at the empty set.
- The separation depth k*: the least gear k at which U_k(real) differs from U_k(v) for every covering vector v, and
  more finely, the least k from which the real path's uncovered set contains an offset that no covering path keeps
  at depth k.
- Prediction. k* is a top gear, k* > 29/2 (one of 17, 19, 23, 29). Below k* the real path's prefix (phases at
  5..13, i.e. the residues g mod h with quotient >= 3) coincides with the prefix of some covering vector. So the
  real vector separates from the covering set only where size enters, in the top gears with phases (29 - h)^2 =
  144, 100, 36, 0 mod h.
- Exact form to report. k*; the covering vectors sharing the real prefix up to each depth; at k*, the offsets the
  real path keeps against all covering paths.
- Refuted by: k* <= 13. Then a gear with quotient >= 3 already separates the real vector, and its residue is the
  next object.
- Next child if it holds. The top gears' phases (g - h)^2 for h in (g/2, g] as one explicit comb (M2 of the card for
  V, TR for the centre), against the uncovered set the lower gears leave. This is the construction of the part where
  the integer's size acts: a law on the comb {(g - h)^2 mod h : g/2 < h <= g} that keeps an offset of the lower
  uncovered set open.
