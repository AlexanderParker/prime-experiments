# Session 12: the island family F_K(h) (R.8.1.10)

Parent: R.8.1.9. Link (owner): 285 and 439 (mod 1001) are law I's combined classes for B = 13
(session 6, kernel `island_B13`); the clue of session 11 is law I acting on the open positions.
A fixed offset j is open at h exactly when h^2 + 6j - 2 and h^2 + 6j are prime and
(h^2 + 6j - 1)/6 is prime; rows 7, 11, 13 never divide these for j = 285, 439 (mod 1001), for
any h. So the object is the family, not the single offset. Session 6 counted free islands per
stretch (B = 7, 11, 13); here the family is taken over the run-of-four union and struck member
by member.

Coordinates. Run h1 = h < h2 < h3 < h4, h5 the next prime; offsets j from the stretch start
s_h = (h^2 - 1)/6, position p = s_h + j, x = 6p + 1 = h^2 + 6j, j in [0, J), J = (h5^2 - h^2)/6;
r(j) the row of j's stretch. Row k (5 <= k <= r(j)) strikes j exactly when x mod k is in {0, 1, 2}
(law X): k divides x (= 6p + 1), p (x - 1), or 6p - 1 (x - 2). Rows 2 and 3 strike when they
divide p. F_K(h) = the offsets j < J in the combined island classes of rows 7..K (law I, B = K):
B = 13: 285, 439 (mod 1001); B = 17 and 19 by CRT with 17: 2, 4 and 19: 1, 17.

## T1 (pre-registered): which rows can strike F_K(h); the census, h prime in [41, 2000]

Statement (PROVED before the test).
- Row 2 strikes j exactly when j is even, for every prime h >= 5: h^2 = 1 (mod 24) and
  h^2 mod 36 is 1, 13 or 25, so s_h = 0, 2, 4 (mod 6) is even.
- Row 3 strikes j exactly when j = -s_h (mod 3); s_h = 0, 2, 1 (mod 3) as h^2 = 1, 4, 7 (mod 9).
  Each offset is struck by row 3 for one of the three classes of h^2 mod 9.
- Row 5 has no island (A_5 empty). With W = {-6j, 1 - 6j, 2 - 6j} = {-j, 1 - j, 2 - j} (mod 5) and
  h^2 in {1, 4}: j = 1 (mod 5) is struck at every h (W holds 1 and 4); j = 0, 4 exactly when
  h^2 = 1 (mod 5) (h = +-1); j = 2, 3 exactly when h^2 = 4 (mod 5) (h = +-2).
- Rows 7, 11, ..., K never strike F_K(h) (law I).
- A row k > K (k <= r(j)) strikes j exactly when (h mod k)^2 is in W_k(j); never when j lies in a
  law-I island class of k (lists: 17: 2, 4; 19: 1, 17; 23: 8, 12, 16; 29: 2, 8; ...).
So the rows that can strike F_K(h) are 2 (half the family, every h), 3 (each member at one class
of h^2 mod 9), 5 (each member at one or both classes of h^2 mod 5) and the rows K < k <= h4.

Predictions.
- The rule above matches the direct divisibility test for every (h, member, row): 0 mismatches.
- |F_13(h)| is about 2J/1001: 1 at h = 41 (J = 300, member 285), tens near h = 2000.
- Open members: present at 15% to 40% of the h for K = 13; at most a few per h.
- F_17(h): 4 classes mod 17,017, empty for most small h; F_19(h): 8 classes mod 323,323, empty
  at most h <= 2000, nonempty at some.
Refuted by a strike from row 7 or 11..K (a code fault) or any rule mismatch.

## T1 results (`session12.py t1`; lists `s12_family_13.txt`, `_17.txt`, `_19.txt`)

Combined classes: B = 13: 285, 439 (mod 1001); B = 17: 5444, 6445, 13298, 14299 (mod 17,017);
B = 19: 13298, 73512, 98383, 159598, 184469, 244683, 269554, 311750 (mod 323,323).

- The strike rule holds exactly: over 6100 (h, member) pairs, rows 2, 3, 5 strike exactly as
  stated (0 mismatches); rows 7..K strike no member (0); rows above K strike exactly by law X
  (0 mismatches).
- K = 13: F_13(h) is nonempty at all 291 primes h in [41, 2000]; |F_13| from 1 to 62 (1 at nine
  h); an open member at 52 h (17.9%; prediction 15% to 40% holds), 56 open members in all.
- K = 17: F_17(h) first nonempty at h = 503; nonempty at 189 of 291 h, |F_17| <= 7; an open
  member at 6 h.
- K = 19: F_19(h) first nonempty at h = 1109; nonempty at 72 h, one member each (13298, the
  smallest class); never open.

## T2 (pre-registered): the smallest h with F_K(h) fully struck, and the strikers

Fully struck: F_K(h) nonempty and every member struck.

Predictions.
- K = 13: the smallest fully struck h is 41: F_13(41) = {285}, p = 565 = 5 x 113 (41^2 = 1 mod 5,
  285 = 0 mod 5, rule of row 5). Fully struck at 239 of the 291 h (all but the 52 with an open
  member), and still at 20 or more of the h in [1500, 2000]: no h up to 2000 from which F_13 is
  never fully struck.
- K = 17: smallest fully struck h = 503 (the first nonempty); K = 19: 1109.
- Strikers: rows 2, 3, 5 alone strike all of F_13(h) at half or more of the fully struck h with
  |F_13| <= 2, and at none with |F_13| >= 10 (there rows above 13 are needed). The share of
  members whose only strikers are rows above 13 grows with |F|.
Refuted by: a smaller fully struck h; a value differing from these.

## T2 results (`session12.py t2`)

- K = 13: smallest fully struck h = 41 (F_13(41) = {285}, p = 565 = 5 x 113: row 5 on p). Fully
  struck at 239 of 291 h, at 44 of the 64 h in [1500, 2000], the largest at 1999. Next anatomies:
  h = 53: 3 | p = 753 = 3 x 251; h = 59: 5 | p = 865 = 5 x 173 and 29 | 6p + 1 = 5191 = 29 x 179.
- K = 17: smallest fully struck h = 503: j = 5444 (p = 47612, row 2: 2 x 23806; and
  463 | 6p - 1 = 463 x 617); j = 6445 (p = 48613: 31 | 6p + 1 = 31 x 9409, 97 | 6p + 1 = 97 x 3007,
  173 and 281 | p = 173 x 281). Fully struck at 183 h, 62 of 64 in [1500, 2000].
- K = 19: smallest fully struck h = 1109: F_19 = {13298}, p = 218278, row 2 (2 x 109139), with
  29 | 6p + 1 (29 x 45161) and 101 | 6p - 1 (101 x 12967). Every nonempty F_19(h), h <= 2000, is
  the single even member 13298, struck by row 2: fully struck at all 72 h.
- Strikers by |F_13| (fully struck h; of them struck by rows 2, 3, 5 alone; members needing a
  row above 13): 1: 6, 5, 1; 2: 17, 10, 9; 3: 3, 2, 2; 4: 10, 6, 6; 6: 17, 4, 15; 8: 15, 5, 11;
  10: 11, 0, 16; 14: 16, 0, 32; 20: 17, 0, 44; ... 60: 1, 0, 8 (full table in the output). Rows
  2, 3, 5 alone at 15 of the 23 fully struck h with |F_13| <= 2; at none with |F_13| >= 10.
- Members of F_13 left to rows above 13 after rows 2, 3, 5: 778 of 5494 (0.142). Smallest row
  striking them: 17: 140, 19: 72, 23: 60, 29: 45, 31: 33, 37: 22, 41: 19, 43: 16, 47: 5, 53: 17,
  59: 11, ... up to rows near h.
- |F_13(h)| >= 2 at every h from 103 to 2000 (last h with one member: 101).
Scorecard: all T2 predictions hold.

## T3 (pre-registered): the residual family

Statement (PROVED from the T1 rule). The members of F_13(h) that rows 2, 3, 5 leave for the rows
above 13 are the j in 8 classes mod 30,030 = 2 x 3 x 5 x 1001, fixed by (h^2 mod 9, h^2 mod 5):
- (1, 1): 2287, 8293, 8447, 14453, 18457, 22307, 24463, 28313
- (1, 4): 439, 4289, 6445, 10295, 14299, 20305, 20459, 26465
- (4, 1): 4443, 8447, 12297, 14453, 18303, 22307, 28313, 28467
- (4, 4): 285, 4289, 10295, 10449, 16455, 20459, 24309, 26465
- (7, 1): 2287, 4443, 8293, 12297, 18303, 18457, 24463, 28467
- (7, 4): 285, 439, 6445, 10449, 14299, 16455, 20305, 24309
(count: 2 classes mod 1001, odd, 2 of 3 mod 3, 2 of 5 mod 5: 8 of 60 per 30,030, 2/15 of the family.)
Consequence: when h = +-1 (mod 5), the residual starts at 2287 or 4443, so F_13(h) is fully struck
by rows 2, 3, 5 alone whenever J(h) <= 2287; when h = +-2 (mod 5), it starts at 285 (h^2 = 4, 7
mod 9) or 439 (h^2 = 1 mod 9), and its first member is left to the rows above 13.

Predictions.
- The residual computed this way equals the members struck by no row 2, 3, 5 in the data, 0
  mismatches (778 members).
- Every h with an empty residual in [0, J) is fully struck; no open member at any h with
  h = +-1 (mod 5) and J <= 2287.
- The 56 open members are all residual members; the 52 h with an open member split by class
  with more in the classes whose residual starts at 285 or 439 than in those starting at 2287 or
  4443.

## T3 results (`session12.py t3`)

- Residual law holds exactly: the residual classes equal the members struck by no row 2, 3, 5 at
  every h (0 mismatches; 778 members).
- 34 h have an empty residual in [0, J): 41, 53, 59, 61, 71, 79, 89, 101, 109, 131, 139, 149, 151,
  179, 181, 191, 199, 211, 229, 239, 241, 251, 269, 271, 281, 331, 349, 389, 421, 439, 461, 479,
  601, 641. All fully struck, by rows 2, 3, 5 alone. The last h with J <= 2287 is 271.
- No open member at h = +-1 (mod 5) with J <= 2287 (0); no open member outside the residual (0).
- h with an open member, by (h^2 mod 9, h^2 mod 5): (1, 1): 8 of 46; (4, 1): 4 of 48; (7, 1): 5 of 48
  (residual starting at 2287 or 4443): 17 of 142; (1, 4): 9 of 48; (4, 4): 11 of 49; (7, 4): 15 of
  52 (residual starting at 439 or 285): 35 of 149.
Scorecard: all T3 predictions hold.

## What the strikers share (item 2)

Rows 2, 3, 5 strike the island family by a rule in h alone: row 2 every even member, row 3 the
members j = -s_h (mod 3) set by h^2 mod 9, row 5 the members j = 1 (mod 5) always and the others by
h^2 mod 5. What they leave is the residual: 8 classes mod 30,030 for each of the six classes of
(h^2 mod 9, h^2 mod 5), 2/15 of the family. At h = +-1 (mod 5) the residual starts at 2287 or 4443,
so a union shorter than that is fully struck by rows 2, 3, 5 alone; at h = +-2 (mod 5) it starts
at 285 or 439, inside every union from h = 41 on. The residual is the part of the family the rows
above K must strike; there each row k acts through its own phase h mod k (law X), its first
striker distributed 17: 140, 19: 72, 23: 60, 29: 45, 31: 33, ... (778 members). A full strike of
F_13(h) is exactly a strike of every residual member below J by a row 17..r(j): member j needs
some row k with (h mod k)^2 in W_k(j). A row strikes j at no phase when j lies in that row's law-I
island class (17: j = 2, 4; 19: j = 1, 17; 23: 8, 12, 16; ...).

## Next

R.8.1.11 (OPEN). The residual against the rows above 13. Per class of (h^2 mod 9, h^2 mod 5), the
residual members below J and, for each, the rows 17..r(j) that can reach it (not in a law-I
island class) with their closing phases; the h at which some residual member is reachable by no
row at all except at phases the actual h does not take. Next test: for h in [41, 2000], per residual
member, the number of rows above 13 that can strike it and the number that do, and the smallest h
from which every union holds a residual member reachable by at most two rows.
