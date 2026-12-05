# Session 40: SE, the separation depth at g = 29, with the control

Parent: unstick round 3 (session 39, `work/unstick3.md`). Owner: the write-up checks out; the top-gear phases at
g = 29 (8, 5, 13, 0 at 17, 19, 23, 29) checked by hand. "Residues plus quotient profile determine R" is trivial (one
gear gives R = k floor(R/k) + R mod k); the content is the claim that size acts only through the gears k > R/2, phase
(R - k)^2. Test that. Foreground only.

Setting. g = 29, gears 5 < 7 < 11 < 13 < 17 < 19 < 23 < 29, L - 1 = 19 offsets. S_29: phi_h a nonzero square for
h < 29, phi_29 = 0 (142,560 vectors; 382 covering, 142,178 passing). Real vector: phi = (1, 1, 5, 9, 8, 5, 13, 0).
U_h(v): the offsets of [1, 19] not struck by the gears 5..h of v.

## T1 (pre-registered)

- Uncovered-set depth of v: the first gear h at which U_h(v) differs from U_h(c) for every covering vector c.
  Phase-prefix depth: the first h at which v's phases on 5..h differ from every covering vector's. Both for the real
  vector and for every passing vector of S_29.
- The control, stated before computing. The real vector's separation counts as unusual only if the share of passing
  vectors whose uncovered-set depth is at least the real depth is below 5%. If it is 5% or more, the real depth is the
  counting effect (the covering set has fewer prefixes as the depth grows) and the prediction "the real vector
  separates at a top gear" carries no content about size.
- Prediction (session 39): the real uncovered-set depth is a top gear (17, 19, 23 or 29). Prediction for the
  control: the passing vectors' depths concentrate at the top gears too (most passing vectors separate at 17 or later),
  so the real vector is not unusual by depth; reported with the full distribution.
- Mechanism at the real separating gear k*: the covering vectors c with U_(k* - 1)(c) = U_(k* - 1)(real); for each,
  the offsets the real gear-k* phase leaves open that c's gear-k* phase strikes, and the two phases. Reported.
Refuted by: (for the session 39 claim) real depth <= 13, or a share below 5% with depth at a top gear (then size acts
through the top gears in a way the passing vectors do not share, and item 3 runs).

## Item 3 (pre-registered, conditional)

Run only if the real vector is unusual at g = 29. At g = 17: the real vector (phases 17^2 mod h, phi_17 = 0) against the
card's 8 covering vectors (phi_17 nonzero); control the passing vectors of S_17 (180, none covering). If not unusual
at 29: record the depth as the counting effect and name the next construction.

## T1 results (`session40.py 29`)

- S_29: 142,560 vectors, 382 covering, 142,178 passing. Real phases (1, 1, 5, 9, 8, 5, 13, 0).
- Real uncovered sets after the gears 5, 7, 11, 13, 17, 19, 23, 29:
  {2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18}, {2, 3, 5, 7, 10, 12, 17, 18}, {2, 3, 7, 10, 17, 18}, {2, 3, 7, 10, 17},
  {2, 3, 7, 17}, {2, 3, 7, 17}, {3, 7}, {3, 7}.
- Real uncovered-set depth: gear 17. Real phase-prefix depth: gear 17. The session 39 prediction (a top gear) holds
  literally.
- Control, passing vectors by uncovered-set depth: 7: 23,760; 11: 42,768; 13: 46,728; 17: 17,820; 19: 8646; 23: 2456
  (none at 5 or 29). By phase-prefix depth: the same distribution, gear for gear.
- Share of passing vectors with depth at least the real depth (17): 0.2034. That is above the 5% bar fixed before
  computing, so the real vector is not unusual: its separation at a top gear is the counting effect (the covering
  set's prefixes thin out with depth: 2, 6, 30, 180 prefixes of the 382 by gear 13). The claim "the real vector
  separates from the covering set only where size enters" is FALSE AS STATED as a statement with content: 20.3% of the
  passing vectors separate at 17 or later too.
- Mechanism at gear 17, for the record. After gear 13 the real uncovered set {2, 3, 7, 10, 17} is shared by 3 covering
  vectors. Gear 17 at phase phi strikes the offsets i = -3 phi and 3(2 - phi) (mod 17), as 6^(-1) = 3 mod 17.
  The real phase 8 = (29 - 17)^2 mod 17 strikes 10 and 16. The three covering vectors have phases 1, 9, 16, striking
  {14, 3}, {7, 13}, {3, 9}: each takes 3 or 7, offsets the real keeps (they become the twins). So the real phase keeps
  the twins open by striking 10 in place of 3 or 7. This is the choice of one class pair out of 8 at gear 17, the same
  kind of event that separates the 17,820 passing vectors of depth 17.
Scorecard: real depth at a top gear holds; unusual (below 5%) does not (20.3%); item 3 not run.

## What the test shows, and the next construction

The test is SE with the control, and the control decides: depth alone does not see size. What it gives exactly: 3 covering
vectors share the real uncovered set {2, 3, 7, 10, 17} after gear 13, and at least one of them shares the real phase
prefix (1, 1, 5, 9) as well (the real phase-prefix depth is also 17); the fiber of the real prefix holds 8 x 9 x 11 = 792
top combinations (phases at 17, 19, 23), of which at most 3 cover, and the real top comb (8, 5, 13) passes.
Next construction (named, not run): the fiber over the real low prefix, indexed by the integer roots. The roots with the
real low phases are R' = +-29 mod each of 5, 7, 11, 13 (R' in 16 classes mod 5005). Their top combs ((R' mod h)^2 for h =
17, 19, 23, and 0 at 29 when 29 | R') run over the 792 combinations as R' runs over the period. The size claim, tested
directly in that fiber: whether its covering combinations (at most 3) are reached only by roots R' far above 29, and how far,
i.e. VL inside one fiber, where the low gears are held fixed and only the top comb moves with the root.
