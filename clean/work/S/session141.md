# Session 141, line S: the unstick round, part 3 (C19-C32 and the stop objects of sessions 128 to 140)

Child of S140 (the walk read by depth). The reading itself is Part 3 of `unstick_S.md` (sections 7 to 10 there).
This file holds the selection, the pre-registration, the test, its result, counterpoints and adjudications, and
the open items.

## 0. Record points applied

Applied to `session140.md` first:
- D1's general form: `pm_cancel`, `pm_mul`, `pm_prod` hold at any modulus; `depth_pair`, `least_twice` and
  `two_depth` are stated for the moduli N_j = 2 * 3^(j+1).
- D5 (a), (b), (c) are recorded WRITTEN, with the kernel pieces named.
- The converging statement in the depth reading is recorded as `twinUnb` itself. Every twin column is the end of the
  walk from itself; content lies in a walk from a given object whose end level grows.
- The D1 to D4 counts count primes once per walk. primes-ce's distinct counts and their k = 5..9 check of the open
  item are recorded.

## 1. The selection (from Part 3, section 9 of `unstick_S.md`)

Weak point selected: **the level coordinate read from a given object**, specifically the walk from the leg column of
one base, kept on the lattice of its level. Definitions:
- Base n >= 1, level k >= 1, X = 6n, Y = T^k(X). The leg column is y = Y / 6, with members Y - 1 and Y + 1. Its
  rows are the prime factors of the composite members. Each row has depth >= k (`tower_deep`, K89), so its column
  lies on the lattice of level >= k (`gear_level`, K101).
- A **kept step** goes from a prime p of depth >= k to a gear g of the slot 2 - p* with depth(g) >= k.
- The **keep tree** K_k(n) is the set of primes reached from the rows by kept steps.
- **keepSink n k**: some prime of K_k(n) has a prime slot, so its column is a twin column of level >= k. Each member
  of that column is then >= F_k (`keep_gear`).
- **keepFree n**: keepSink n k holds at unboundedly many k.

What keepFree would give:
- levelFree n => keepFree n: a row with a prime slot is a kept walk of length 1.
- keepFree n => highSink n => the twin statement. A kept end is a twin column of level >= k, hence above the floor
  of level k, and it is reached by a floor walk.
- keepFree n gives twin columns of every level from one base. So it gives `twinUnb` with the levels attached.
- With the base free it is the same statement at some base for each k, so for baseFree it adds nothing.
- windowFree is not touched.
- keepFree sits between levelFree n and highSink n. It is a form of the box with a weaker existence step: "some kept
  walk ends" in place of "some row's slot is prime".

The structural law it rests on, proved this session (`LineSK102Keep`):
- `keep_both`: in a slot of depth >= k, a gear of depth >= k leaves a cofactor of depth >= k.
- `keep_step`: if the cofactor is not +-1, then F_k * |g| <= |s|. Each kept step costs a factor F_k.
- `keep_gear`: every gear of depth >= k is >= F_k.

So a kept walk from a row r has at most log|r| / log F_k steps. It can continue only while the current prime is at
least F_k^2 - 2 (`step_down`), and it ends at a twin column of level >= k.

Constraints it must respect, and how it does:
- C21 (one base): the base is fixed; the statement is the infinite form.
- C23 (laws modulo finitely many gears are shared by a blocked set): the kept step reads depth, the one growing-range
  law; the modulus N_k grows with the level.
- C27 (the end is forced, its height is not): the keep tree restricts the height to level >= k.
- C28 (floor walks; floorSink fails at (1, 34), (1, 2600), (2, 11)): the keep tree is inside the floor tree, so
  keepSink fails wherever floorSink fails. The statement has to be at unboundedly many k.
- C31 and C32 (descent in the window): a kept step needs a slot >= F_k^2. Rows of a level-k leg are not bounded by
  F_k^2; the legs grow like X^(3^k).
- C20 (the legs are deep at every level): this supplies the first kept step for free.
- C25 (alignment is a property of the support): a kept end is aligned at level k (both members deep at k,
  `aligned_iff_deep`), so one base carries it on its two legs, but not necessarily the base n.

## 2. Pre-registration (written before `session141b.py` was written or run)

Whether K50-K102 decide each statement:
- KS0 is decided by K97 and its record at the trees (session 136: 23 of 23; session 137: (1, 34), (1, 2600), (2, 11)).
- KS3 is decided by `keep_step` (this session).
- KS1 and KS2 are decided by nothing in the kernel.

| id | statement | prediction | refuted if |
|---|---|---|---|
| KS0 | gate: floorSink n k at n = 1..12, k = 1, 2 and at (1, 34), (1, 2600) | true at the 23 trees except (2, 11); false at (2, 11), (1, 34), (1, 2600) | any other value |
| KS1 | the keep tree is a different object from the floor tree: keepSink != floorSink at some tree | at least one tree among the 27 with floorSink and not keepSink | keepSink = floorSink at all 27 trees |
| KS2 | a kept walk of length >= 2 is needed somewhere: some tree has keepSink with no row of a prime slot | at least one such tree | keepSink <=> (some row has a prime slot) at all 27 trees |
| KS3 | every kept step p -> g with a cofactor other than 1 has F_k * g <= |s| | 0 exceptions | one exception |

Also printed, with no prediction:
- per tree: the number of rows, the rows with a prime slot, the size of the keep tree, and the kept ends with
  their levels;
- H(n, k), the greatest end level of any walk from the rows (all steps, no floor);
- the floor ends.

Next child if KS1 is refuted: depth adds nothing to the floor at the small trees. The next object is then the floor
walk's own height (session 136, LW). If KS2 is refuted, keepSink is the one-step statement at the small trees. The
next object is then the prime slot of a row (levelFree itself).

### 2.1 Scorecard

| id | prediction | result | verdict |
|---|---|---|---|
| KS0 | floorSink false at (2, 11), (1, 34), (1, 2600), true at the other 23 | as predicted | gate passed |
| KS1 | keepSink != floorSink at some tree | 5 trees: (n, k) = (1, 2), (2, 2), (7, 2), (8, 2), (9, 2) | as predicted |
| KS2 | some tree with keepSink and no row of a prime slot | none; keepSink <=> rowTwin at all 26 trees | FALSE AS STATED |
| KS3 | F_k * g <= |s| at every kept step with a cofactor | 10 kept steps, 0 exceptions | as predicted |

Correction of section 2: the trees number 26 (n = 1..12 at k = 1, 2, plus (34, 1) and (2600, 1)), not 27. The tree
(11, 2) is among the 24.

## 3. Kernel: `proofs/LineSK102Keep.lean` (imports `LineSK101Depth`, namespace `LineS`, 3 theorems)

| name | statement |
|---|---|
| `keep_gear` | `atDepth k g`, g != +-1 gives 6 * 3^k - 1 <= |g| |
| `keep_both` | s = g * c, `atDepth k s`, `atDepth k g` give `atDepth k c` |
| `keep_step` | the same with c != +-1 gives (6 * 3^k - 1) * |g| <= |s| |

Build: `lake env lean --threads=1 LineSK102Keep.lean`, exit 0, empty log. The olean was written by hand. Audit
(`session141_axioms.txt`): 1,396 theorems, 0 errors, sorryAx 0. `keep_both` uses propext and Quot.sound; the other
two use propext, Quot.sound and Classical.choice. The build logs are kept outside `work/S`.

## 4. The test (`session141b.py`, `session141b_out.txt`, every tree in full there)

| n | k | rows | rows with a prime slot | kept ends (level) | H | floorSink | keepSink |
|---|---|---|---|---|---|---|---|
| 1 | 1 | none (legs 197, 199 prime) | none | the leg column is twin | - | True | True |
| 2 | 1 | 19, 89 | 19 | (17, 19) (1) | 1 | True | True |
| 3 | 1 | 53, 109 | 109 | (107, 109) (2) | 2 | True | True |
| 4 | 1 | 17, 809 | 17, 809 | (17, 19) (1), (809, 811) (3) | 3 | True | True |
| 5 | 1 | 17, 71, 379, 1583 | 17, 71 | (17, 19), (71, 73) (1) | 1 | True | True |
| 6 | 1 | 89, 523 | 523 | (521, 523) (1) | 1 | True | True |
| 7 | 1 | 37, 1999 | 1999 | (1997, 1999) (2) | 2 | True | True |
| 8 | 1 | 17, 19, 73, 89, 5813 | 17, 19, 73 | (17, 19), (71, 73) (1) | 1 | True | True |
| 9 | 1 | 17, 19, 487 | 17, 19 | (17, 19) (1) | 1 | True | True |
| 10 | 1 | 19, 37, 107, 307, 2017 | 19, 107 | (17, 19) (1), (107, 109) (2) | 2 | True | True |
| 11 | 1 | 19, 15121 | 19 | (17, 19) (1) | 1 | True | True |
| 12 | 1 | 17, 233, 1601, 21943 | 17 | (17, 19) (1) | 1 | True | True |
| 1 | 2 | 53, 146449 | none | none | 0 | True | False |
| 2 | 2 | 53, 163, 1889, 48383, 29717551 | none | none | 1 | True | False |
| 3 | 2 | 2269, 3079, 4373, 19441, 62650261 | 2269 | (2267, 2269) (3) | 3 | True | True |
| 4 | 2 | 109, 23860035539 | 109 | (107, 109) (2) | 2 | True | True |
| 5 | 2 | 53, 10639, 12959, 28372247, 1831640689 | 28372247 | (107, 109) (2), (28372247, 28372249) (2) | 2 | True | True |
| 6 | 2 | 53, 109, 163, 1567, 590483249, 11674535291 | 109, 590483249 | (107, 109), (590483249, 590483251) (2) | 2 | True | True |
| 7 | 2 | 487, 830800936943 | none | none | 1 | True | False |
| 8 | 2 | 53, 2377, 10694697787 | none | none | 1 | True | False |
| 9 | 2 | 1440883, 2701307447 | none | none | 1 | True | False |
| 10 | 2 | 53, 163, 757, 32833, 404453519, 1163621107619 | 32833 | (32831, 32833) (2) | 2 | True | True |
| 11 | 2 | 3814561, 6216604577 | none | none | 1 | False | False |
| 12 | 2 | 53, 27541, 35561714527 | 27541 | (27539, 27541) (3) | 3 | True | True |
| 34 | 1 | 397, 21383 | none | none | 0 | False | False |
| 2600 | 1 | 37, 53, 6841, 10470763, 102605836573 | none | none | 0 | False | False |

The one kept walk of length 2 is at (5, 2): 1,831,640,689 -> 109 -> end (107, 109), level 2. Its slot is
1,831,640,687 = 109 * 1,277 * 13,159. The cofactor 16,804,043 = -1 mod 54 is the product of two gears of depth 0
(D1), and 16,804,043 >= 53 as `keep_step` requires.

## 5. Decision, counterpoints and adjudications

- KS1 holds. The keep tree is a different object from the floor tree: at five level-2 trees the floor is reached
  only through twin columns of level <= 1 whose members are above F_2 = 53, so size keeps the floor and the level
  does not.
- KS2 FALSE AS STATED. At every tree with keepSink some row has a prime slot.
  - Counterpoint: the trees are at k <= 2, where rows are small (legs up to 5 * 10^16). A kept second step needs a
    prime >= F_k^2 - 2 holding a gear of depth >= k with a cofactor >= F_k. At larger k the rows grow like
    X^(3^k), so this could change.
  - Adjudication: the statement is refuted at the trees as stated. Whether keepSink n k can hold without a prime
    row slot at larger k is OPEN. The one instance of a kept second step, (5, 2), shows that it occurs.
- The selection stands: [L] is the weak point most sections point at. Its first object, the keep tree, coincides at
  these sizes with the prime slot of a row. The next object is that slot, read by depth and alignment ([L] with
  [A]).

## 6. Open items

- OPEN: keepSink n k without a row of a prime slot, at some (n, k). Next test: the trees at k = 3 for n <= 3,
  whose legs reach 10^33 (session 136 factored them), read for kept walks of length >= 2.
- OPEN, the next test, from KS2: the prime slot of a row read with [A]. For each row of base n at level k with a
  prime slot, is the slot itself a row of n on the opposite leg (the twin column aligned with n, A(n) of idea 19a)?
  At the trees: (2, 1) no ((17, 19); 17 divides no leg of base 2); (8, 1) yes (19 | 110,447, 17 | 110,449).
  - Statement to test: for a row r of n at level k with a prime slot s, s is a row of n at level k exactly when
    n mod s lies in the 2 * 3^k classes of `window_order`.
  - Theory: the two members' conditions are independent classes of n mod r and mod s, joined by CRT (C21). So the
    aligned rows of a fixed base are the ones whose two classes meet at n.
  - What would refute: an aligned pair at a base outside the predicted class.
- WRITTEN, kernel-ready: the reverse step (idea 32b). For every prime p >= 5 and every k there are infinitely many
  tower primes r of level >= k whose slot holds p: r = 1 mod N_k and r = 2 mod p, by Dirichlet (Mathlib
  `Nat.forall_exists_prime_gt_and_zmodEq`). It supplies tower primes of some base, never of a given one (C21).

## 7. Files

- `work/S/session141.md` (this file), `work/S/unstick_S.md` Part 3 (sections 7 to 10), `session141b.py` with
  `session141b_out.txt` (13 KB), `session141_axioms.txt`.
- `C:/dev/primes/proofs/LineSK102Keep.lean` (imports `LineSK101Depth`); olean written by hand.
