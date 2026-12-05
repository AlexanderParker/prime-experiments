# Session 4 (2026-11-21): least period, the stretch law, the map between scales, pairs of rows

Scripts: `stretch.py`, `stretch_fast.py`, `pairs_and_map.py`. Kernel: `GearColumnStretch.lean`,
`GearColumnPairs.lean` (standard axioms only, no sorry). Field: `gearcol_field.py` (gearcol3);
the twin's own file is back to its original fields.

## Least period. PROVED, kernel `GearColumnRun.least_period`

For any finite set S of prime rows and any integer d: d is a period of the open set exactly when
prod S divides d. Argument: if a row h does not divide d, some residue a is open for h while
a + d is struck (the open residues of h are not closed under + d, since d walks through every
residue and 0 is struck); a position p with p = a (mod h) that is open for the other rows exists
by CRT (`exists_open`), so p is open and p + d is not. With rows 2, 3 and the gears to Q, the
least period is Q#.

## Deliverable 1. The stretch law, C6. PROVED, kernel `GearColumnRun.stretch_law`

Stretch of row h (h' the next prime): positions p with h^2 <= 6p + 1 < h'^2. A new strike: p in
the stretch, struck by row h, struck by no row below h.

Law C6: for h >= 7, a new strike of row h has 6p - 1 = h m or 6p + 1 = h m, with m prime,
h < m, h m < h'^2.

Argument from the construction:
1. h' <= 2h (Bertrand), so h'^2 <= 4h^2 <= h^3.
2. Any prime factor of p, 6p - 1 or 6p + 1 is >= h, since no row below h strikes p.
3. Tooth 0 (h | p): p = h t. t = 1 gives p = h and h^2 <= 6h + 1, so h <= 6. t >= 2 has a
   prime factor >= h, so p >= h^2 and 6p + 1 > h'^2. Neither is in the stretch.
4. A member N = 6p +- 1 = h m: every prime factor of m is >= h. If m were composite then
   m >= h^2 and N >= h^3 >= h'^2, outside the stretch. So m is prime, m >= h.
5. m = h: N = h^2. 6p - 1 = h^2 is impossible (h^2 = 1 mod 6). 6p + 1 = h^2 gives
   p = (h^2 - 1)/6 = 0 (mod 4), so row 2 strikes p (`square_not_new`).
6. So m is prime, h < m, and h m <= 6p + 1 < h'^2.
The proof uses h' only through h' <= 2h; primality of h' is not needed.

At h = 5 the law has one extra case: p = 5 (tooth 0; 6*5 + 1 = 31 lies in [25, 49)).

Measured (gate passed): rows 5 to 113 give 4 new strikes, at rows 5 (p = 5), 7 (p = 13,
77 = 7*11), 13 (p = 37, 221 = 13*17), 19 (p = 73, 437 = 19*23); none from 23 to 113, as the owner
measured. Rows 5 to 30,000: 44 new strikes, every one of the form (0 outside it). The next rows
with a new strike are 139, 229, 277, 293, 307, 439, 643, 823, 1933, 1999. The cofactor m is the
next prime h' in 28 of the 44; m - h is 4 in 25 of them, then 18 (11 times), 44 (4), 30, 40, 100
(once each). m - h = 2 never occurs: for h = 5 (mod 6), 6p - 1 = h(h + 2) gives p = (h + 1)^2 / 6,
a multiple of 6; for h = 1 (mod 6), h + 2 is a multiple of 3.

## Deliverable 2. The map between scales, C7. PROVED, kernel `GearColumnRun.stretch_map`

For every row h >= 7 and every p in stretch(h):

  p is an open gear column  <=>  p is open under the rows below h, and p is not in
  N_h = {p : 6p - 1 or 6p + 1 = h m, m prime, h < m, h m < h'^2}.

The map is the identity on positions: stretch(h) is the segment of positions
[(h^2 - 1)/6, (h'^2 - 2)/6] of the machine with rows below h, read off directly from its first
period (period prod of the rows below h, far longer than the segment).

- Carried across unchanged: every strike and every opening of the rows below h in the segment;
  the segment's mirror image at -p (the lower machine is symmetric about 0); its position inside
  the lower machine's period.
- Changed: only the located positions N_h that are still open under the rows below h. Those are
  exactly the new strikes of C6: 44 positions in the stretches of all rows up to 30,000. In every
  other stretch the map is the identity. Rows h >= h' play no part (by C3 they do not act).
- Check: every position of every stretch for rows 7 to 2000, 0 mismatches.

Worked instance, h = 23 (h' = 29):
- Stretch: positions p = 88..139 (52 positions), members 527..835.
- Rows below: 2, 3, 5, 7, 11, 13, 17, 19; period 9,699,690. The stretch is positions 88..139 of
  the first period of that machine.
- Open under the rows below 23: p = 103, 107, 137.
- First striker of each of the 52 positions: row 2 for 26, row 3 for 8, row 5 for 11, row 7 for 4;
  rows 11, 13, 17 and 19 are never the first striker here; 3 positions open.
- Row 23 strikes 88, 92, 96, 111, 115, 119, 134, 138, every one already struck below
  (88: 2, 11, 17; 92: 2, 7, 19; 96: 2, 3, 5; 111: 3, 5, 7, 19; 115: 5, 13; 119: 5, 7, 11, 13, 17;
  134: 2, 5, 7, 11; 138: 2, 3).
- N_23: m prime in (23, 841/23 = 36.6), so m = 29, 31: 23*29 = 667 = 6*111 + 1 (p = 111) and
  23*31 = 713 = 6*119 - 1 (p = 119). Both are struck below (111 by 3, 5, 7, 19; 119 by 5, 7, 11,
  13, 17). N_23 removes nothing.
- Open gear columns of the stretch: 103 (617, 619), 107 (641, 643), 137 (821, 823), equal to the
  lower machine's openings. At h = 23 the map is the identity.

## Deliverable 3. Pairs of rows, C8. PROVED for every pair

Rows 5 <= h < k; a position is struck when row h or row k strikes it; L(h, k) is the longest
struck run over the period hk. c_h = 1 for 5, 7; 2 for 11, 13; >= 3 for every h >= 17.

| pair | L | alignment that gives it |
|---|---|---|
| (5, 7) | 8 | 5 at 4, 5, 6; 7 at 6, 7, 8; 5 at 9, 10, 11 (positions from 4) |
| (11, 13) | 6 | 13 at y, y + 2, y + 4 (teeth -2, 0, 2); 11 at y + 1, y + 3, y + 5 |
| 5 or 7 with k = 11, 13, 23 | 5 | the row's block jh - 1, jh, jh + 1, with k at both ends (jh -+ 2) |
| 5 or 7 with any other k >= 11 | 4 | the block with k at one end |
| 11 or 13 with k >= 17 | 3 | h at x and x + 2 (teeth 0, 2), k at x + 1 |
| h, k >= 17 | 2 | h at p, k at p + 1 |

Exhaustive check: every pair of primes 5 <= h < k <= 300 (1770 pairs), 0 off the rule;
L = 2 for 1540 pairs, 3 for 112, 4 for 110, 5 for 6, 6 for 1, 8 for 1.

Argument from the construction (two facts per row: C5, a row >= 11 never strikes neighbours; and
the gap lemmas below):
- Gap lemma 2 (kernel `row_no_gap_two`): a row h >= 17 never strikes p and p + 2; the obstruction
  is h | 2, 10, 11, 12, 13 or 14.
- Gap lemma 4 (kernel `row_no_gap_four`): a row k >= 11 strikes p - 2 and p + 2 only for
  k = 11, 13, 23; the obstruction is k | 4, 22, 23, 24, 25 or 26.
- Both >= 17 (kernel `pair_run_le_two`, `pair_run_two`): in three consecutive struck positions
  neighbours belong to different rows, so the two ends belong to one row, at distance 2: excluded
  by gap lemma 2. A run of 2 exists by CRT (p = 0 mod h, p = -1 mod k).
- 11 or 13 with k >= 17: in four consecutive struck positions, k holds at most the two ends (gap
  lemma 2 and C5), so h holds two neighbours: excluded. So L <= 3; L = 3 at h's teeth 0, 2 with k
  between (CRT).
- 5 or 7 with k >= 11: row 5 strikes the block 5j - 1, 5j, 5j + 1 and leaves 2, 3 (mod 5) open;
  row 7 strikes 7j - 1, 7j, 7j + 1 and leaves 2..5 (mod 7) open. Row k cannot strike two
  neighbours, so it cannot bridge two blocks: a run holds one block and at most one k-position on
  each side, L <= 5, and L = 5 exactly when k strikes jh - 2 and jh + 2 (gap lemma 4: k = 11, 13,
  23); otherwise L = 4 (CRT puts a k tooth next to a block).
- (5, 7) and (11, 13): finite, computed exactly over the periods 35 and 143.
In the kernel: the gap lemmas and the class h, k >= 17. The classes with 5, 7, 11, 13 are proved
by the argument above and by the exact check.

What decides the alignment: the distances between one row's teeth, 6x in {0, +1, -1} (mod row).
Two teeth of one row at distance d need 6d = 0, +-1 or +-2 (mod row). A small distance is
therefore available only to rows dividing 6d, 6d +- 1 or 6d +- 2: distance 1 to rows 5, 7;
distance 2 to rows 11, 13; distance 3 to rows 17, 19; distance 4 to rows 11, 13, 23. From row
29 on, two teeth of one row are never within distance 4 of each other, and from row 17 on never
within distance 2, so two rows >= 17 strike one run of two and stop.
