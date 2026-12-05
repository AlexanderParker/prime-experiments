# Session 36: lines M and P meet; joining rows; the kernel file for RE, WK, SO

Parent: line M (session 35). Owner's checks by hand: RE (12k >= y^2 + 3, the m = 1 range of Q, the column by its lower
member; (11, 13) at rung 5), SO at (6, 4) / (9, 6), N3 at (8, 3) / (9, 6); the S range fix right; the owner's reach
guess wrong. Owner's note: a turn at rung y is under rows 5..y only, so it is the length-Q segment at offset mQ mod
6 P_y of the periodic machine {5..y}; Q' = Q + 6 P_y t is the primorial period; "rows joining Q''s walk strike every
opening of Q" is R.9.4 in walk coordinates. Foreground only.

Notation. P_y = prod of primes 5..y. Seg_y(o, L) = {n in [1, L] : o + n = 5 mod 6, no p <= y divides (o + n)(o + n + 2)}
(o an integer, read mod 6 P_y). Turn (Q, m), rung y_m(Q), local n = N - mQ.

## Item 1. The correspondence (PROVED)

(TS) Turn as segment. For Q >= 3, 1 <= m <= Q - 1, y = y_m(Q): the local lower members of the twins of turn (Q, m) are
Seg_y(mQ mod 6 P_y, Q). Proof: by M1/M4 the twins are the columns open under 5..y; divisibility by p <= y and the
class mod 6 of mQ + n depend on mQ mod 6 P_y only.
(D) Dictionary.
- Segment of the periodic machine {5..s} <-> home pattern of P_s. The home period around a centre (6 P_s t)^2 is
  Seg_s(o_t, 6 P_s) with o_t = (6 P_s t)^2 - 3 P_s: its members (6 P_s t)^2 + 6i +- 1, |i| <= (P_s - 1)/2, are
  o_t + n, n in [2, 6 P_s - 2].
- SO (two segments with starts congruent mod 6 P_y are one object under 5..y) <-> F1. F1 says every row of P_s acts on
  (6 P_s t)^2 + 6i + e as on 6i + e; in segment words o_t = -3 P_s (mod 6 P_s) for every t: all centres give one
  segment of {5..s}, the home pattern. F1 is SO on the family of centres, with absorption empty (rows <= s only).
- Tracked walks (Q' = Q + 6 P_y t, offsets congruent at every m) <-> the chain of centres t -> t + 1: consecutive centres
  differ by 36 P_s^2 (2t + 1), = 0 mod 6 P_s, so the centres track each other at every t (N3's condition holds).
- Joining rows of the tracked walk (rows p > y in turn (Q', m)) <-> the rows s < p <= y* of the home period, y* the rung
  of the period (largest prime <= sqrt(36 P_s^2 + 3 P_s)); by M1 these are the rows that decide it.
- R.9.4 <-> "the joining rows do not strike every opening": R.9.4 at s is: some n in Seg_s(-3 P_s, 6 P_s) (the home
  pattern) has (36 P_s^2 - 3 P_s + n)(... + 2) free of every row s < p <= y*.
- FL <-> placement (M3): the segment's members lie in (q, q^2] for every q with 6 P_s + 1 <= q and q + 3 P_s <=
  36 P_s^2 + 1, as a turn's members lie in the window of its rung.
### T1 (pre-registered)
`session36.py t1`:
- TS at Q <= 150, every m with y_m(Q) <= 13 (6 P_y <= 30030): the twins of the turn against a table of
  Seg_y(., .) built once per rung from the periodic machine (residues mod 6 P_y): 0 differences; every m with
  y_m(Q) > 13 by direct divisibility: 0 differences.
- D at s = 7, 11: the home periods around (6 P_s t)^2, t = 1..5, as segments of {5..s}: one pattern (0 differences);
  their twins equal the openings of the home pattern free of the rows (s, y*_t]: 0 differences.
Prediction: 0 differences in each.

## Item 2. Joining rows, built from the walk and C7-2

Set-up. Q in [5, 150], y prime >= 5 with 6 P_y <= 2310 (y = 5, 7, 11), Q' = Q + 6 P_y. The y-regime of Q: the m with
y_m(Q) = y. For such m, turn (Q', m) has offset mQ' = mQ (mod 6 P_y), so its {5..y} pattern on [1, Q] is that of
(Q, m) (SO). A carried opening: n in the twins of (Q, m) with mQ' + n, mQ' + n + 2 both prime. Joining rows of (Q', m):
p in (y, y_m(Q')], each at walk phase -mQ' mod p, joined at m_p(Q') = ceil((p^2 - 2)/Q') - 1.
Build (B). For each opening n of (Q, m), the first joining row that strikes it: the least p in (y, y_m(Q')] with
n = -mQ' or n + 2 = -mQ' (mod p). By C7-2 (with the opening free of rows <= y, and p the least striking row) the struck
member is p m' with m' prime, p <= m', when it is below p'^2.
Exact statement (PROVED). An opening n of (Q, m) at offset o = mQ is carried past row p in the tracked walk of
Q' = Q + 6 P_y iff o + 6 P_y m + n and o + 6 P_y m + n + 2 are both nonzero mod p, i.e. n is outside the two classes
-(o + 6 P_y m) and -(o + 6 P_y m) - 2 mod p; it is carried through the whole stretch of p (all turns m of Q' whose
members lie in [p^2, p'^2)) iff it avoids these two classes, which move by -Q' mod p per turn, at every such m; in that
stretch the members it would meet are exactly the p m' (m' prime >= p) of C7-2.
### T2 (pre-registered)
`session36.py t2`: for every (Q, y) of the set-up and every m of the y-regime: B against the direct walk of Q' (twins of
(Q', m), least prime factor of the struck member): 0 differences in "carried or struck" and in the first striking
row; C7-2 form p m' (m' prime >= p) on every first strike with the member below p'^2: 0 exceptions (the count of first
strikes at members >= p'^2 reported). The first m at which a joining row strikes a carried opening, per (Q, y), and
the smallest instance (ordered by Q, then y, then m): predicted at Q <= 20 with y = 5.

## Item 3 (formalisation)
`C:/dev/primes/proofs/MapWalk.lean`: RE (the reach equivalence, with Y = y^2 odd and Y' = y'^2 = 1 mod 6), WK (the shift
p | (m + 1)Q + n iff p | mQ + (n + Q), the alignment mod 6, joined rows stay joined), SO (divisibility and the class
mod 6 depend on the offset mod p, mod 6; equal offsets mod every row plus absorption give equal open status).
### T3 (pre-registered)
Built alone with --threads=1: no errors, no sorry, axioms within propext, Classical.choice, Quot.sound.

## T1 results (`session36.py t1`)

- TS: Q <= 150, every m with rung >= 5: 537 turns of rung <= 13 against the periodic table of {5..y} mod 6 P_y, 0
  differences; 10,621 turns of rung above 13 by direct divisibility under 5..y, 0 differences.
- D: at s = 7 and s = 11 the home periods around (6 P_s t)^2, t = 1..5, are one segment of {5..s} (the home pattern,
  15 and 135 open columns, the SD columns included), 0 differences; their twins are exactly the openings of the home
  pattern free of the rows s < p <= y*_t, 0 differences. Code fault on the first run, corrected before the reading:
  the row list stopped at 3000 while y*_t reaches 11,549 at s = 11, t = 5; that run reported 4 differences at s = 11,
  all from rows above 3000.
Scorecard: holds.

The dictionary, as built:

| line M (walk coordinates) | line P (primorial flip) |
|---|---|
| segment Seg_y(o, L) of the periodic machine {5..y} | home pattern of P_s around a centre (Seg_s(-3 P_s, 6 P_s)) |
| SO: starts congruent mod 6 P_y give one object under 5..y | F1: every centre (6 P_s t)^2 = 0 mod 6 P_s gives the same home pattern |
| tracked walks Q' = Q + 6 P_y t (N3's condition) | the chain of centres t -> t + 1 (difference 36 P_s^2 (2t + 1) = 0 mod 6 P_s) |
| joining rows of (Q', m): y < p <= y_m(Q') | the rows s < p <= y* of the home period (y* its rung) |
| "the joining rows strike every opening of Q" fails | R.9.4 at s holds |
| placement M3 (a turn inside the window of its rung) | FL (the home period inside (q, q^2] for 6 P_s + 1 <= q, q + 3 P_s <= 36 P_s^2 + 1) |

## T2 results (`session36.py t2`)

Q in [5, 150], y in {5, 7, 11}, Q' = Q + 6 P_y, every m of the y-regime of Q:
- 412 openings of Q: 136 carried to (Q', m), 276 struck there; the {5..y} part carried at every one (0 exceptions,
  SO); "carried" and the first striking row built from the walk phases (least joining p with n = -mQ' or n + 2 = -mQ'
  mod p) agree with the direct walk (least prime factor of the struck member): 0 differences.
- C7-2 form p m' (m' prime >= p) on every first strike whose member lies below p'^2 (in the stretch of p): 0
  exceptions; such strikes are 24 of the 276. The other 252 first strikes fall on members above p'^2, past the
  stretch of their row: there the cofactor is free of the rows below p but need not be prime.
- (Q, y) with a carried opening struck: 115. Smallest instance (Q, y) = (8, 5): turn m = 2 of Q = 8 is (16, 24] with
  the opening n = 1, (17, 19); in the walk of Q' = 38, turn 2 is (76, 114] and the same local n gives 77 = 7 x 11, struck
  by the joining row 7 (cofactor 11 prime, 77 < 11^2, the C7-2 form). Next: (8, 7) at m = 7, n = 3, 1529 = 11 x 139;
  (9, 5) at m = 3, n = 2, 119 = 7 x 17; (9, 7) at m = 7, n = 8, 1541 = 23 x 67.
Scorecard: 0 differences, 0 exceptions; smallest instance at Q <= 20 with y = 5: holds.

Which openings are carried (PROVED, stated in (Q, p, offset)). With o = mQ and Q' = Q + 6 P_y, the opening n of turn
(Q, m) is carried past the joining row p iff n is outside the two classes -(o + 6 P_y m) and -(o + 6 P_y m) - 2 mod p;
through the stretch of p (the turns m of Q' whose members lie in [p^2, p'^2)) iff it avoids these classes at each such
m, the classes moving by -Q' mod p per turn; inside the stretch the members it would meet are the p m' of C7-2. The
measured fact beside it: 252 of 276 first strikes come from rows past their stretch, so the stretch-by-stretch form
(C7-2) covers the minority of the strikes; the walk-phase form covers all.

## T3 results

`C:/dev/primes/proofs/MapWalk.lean` (lakefile target `MapWalk`, not default), built alone with
`lake env lean --threads=1 MapWalk.lean`: no errors, no warnings, no sorry. Axioms: reach, wk_join: propext,
Classical.choice, Quot.sound; so_dvd, so_align, so_open: propext, Quot.sound; wk_shift, wk_align: propext.
Content: `reach` (RE as an iff, with Y = y^2 odd, Y' = y'^2 = 1 mod 6, Y >= 25, the witness Q = max((Y - 1)/2, 3k) at
m = 1); `wk_shift`, `wk_align`, `wk_join` (WK); `so_dvd`, `so_align`, `so_open` (SO with absorption, rows as a list).
Scorecard: holds.

## Laws (register)

- TSG (line M, PROVED). The twins of turn (Q, m) are Seg_(y_m)(mQ mod 6 P_(y_m), Q).
- DMP (lines M, P, PROVED). Dictionary: SO is F1 on the family of centres; the tracked walks are the chain of centres;
  the joining rows are the rows (s, y*] of the home period; R.9.4 is "the joining rows do not strike every opening";
  M3 is FL's placement.
- JR (line M, PROVED). An opening n of (Q, m) is carried past the joining row p of Q' = Q + 6 P_y iff
  n != -(mQ + 6 P_y m), -(mQ + 6 P_y m) - 2 (mod p); first strikes inside the row's stretch are p m' (C7-2).

## Next

Lines M and P meet at R.9.4, which stays OPEN: in walk coordinates, for every prime s >= 7 the joining rows
s < p <= y* do not strike every opening of the home pattern Seg_s(-3 P_s, 6 P_s) at the centre (6 P_s)^2. The measured
fact of T2 (most first strikes come from rows past their own stretch) points at the rows well below the root: at the
home period those are the rows s < p <= sqrt(6 P_s) or so, the middle rows of session 28. Next test: in the walk form,
for the centre (6 P_s)^2 at s = 7..13, which joining rows make the first strike of each opening of the home pattern,
split by the row's stretch (in the stretch: the C7-2 form; below: the middle rows), against the session 28 split
(middle rows leave 10, 62, 471; band rows remove 6, 48, 380).
