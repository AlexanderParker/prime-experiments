# Session 9: covering vectors (R.8.1.4) and the window that does not grow (R.8.1.5)

Date 2026-11-24. Script `session9.py` (modes `t1`, `t1b`, `t2`, `t3`). Lists: `s9_cover_17.txt`
(232 vectors), `s9_cover_19.txt` (2157), `s9_cover_29.txt` (691,714; 15 MB, not for git). Each
file's first line names the rows; each further line is one covering vector (h^2 mod k, in row
order).

## Kernel (item 0)

`GearColumnM.lean` (new; imports `GearColumnX`, `GearColumnGenCheck`; lakefile target added, not
default): `rough_lt_sq_prime`, `law_M_unstruck`, `law_M_struck`, `row_one_member`,
`law_M_members` (law M); `dvd_iff_mod_x` (law X on natural numbers), `FrameOpen`,
`covering_position`, `covering` (the covering condition, offset form with `h^2 mod k`).
Compile 1 (alone, 481 s): failed at the small-row case split in `covering_position` (the
`by norm_num` inside `first` is elaborated after the `first` has committed). Compile 2 (651 s):
the same split, a layout error. Fix 3 applied (alternatives reordered, `norm_num at hk` last).
Compile 3 and a fourth `lake build` were stopped by the system for low memory. Kernel check
(2026-11-24): the file alone with one thread (`lake env lean --threads=1` on a copy with
`#print axioms` appended), 530 s, exit 0, no errors. `law_M_unstruck`, `law_M_struck`,
`law_M_members`, `dvd_iff_mod_x`, `covering_position`, `covering`: each depends on
[propext, Classical.choice, Quot.sound]. Law M and the covering condition are kernel-checked.

## R.8.1.4 restated

The union length ((h + G)^2 - h^2)/6 and the rows up to h4 grow with h, so a covering count at
one h, start class and gap pattern speaks for that h alone.

## T1. Covering vectors at h = 17, 19, 29

Residue vectors v = (v_k), k prime from 11 to h4, v_k a nonzero square mod k, v_h = 0, frame
fixed by the actual h^2 mod 1260. A vector covers when every frame-open offset of the union has a
row k <= r(j) with v_k in {-6j, 1 - 6j, 2 - 6j} (mod k).

| h | rows | frame-open offsets (p) | vectors | covering | share | actual vector covers |
|---|---|---|---|---|---|---|
| 17 | 11..29 | 53, 67, 73, 103, 107, 137, 143, 157 | 41,580 | 232 | 0.56% | 5 of 8 |
| 19 | 11..31 | 67, 73, 103, 107, 137, 143, 157, 163, 173, 187, 193, 227 | 554,400 | 2157 | 0.39% | 9 of 12 |
| 29 | 11..41 | 143, 157, 163, 173, 187, 193, 227, 233, 247, 257, 263, 277, 283 | 128,304,000 | 691,714 | 0.54% | 12 of 13 |

The covering vectors nearest the actual vector (fewest rows changed), all of them:

- h = 17 (actual 11: 3, 13: 3, 17: 0, 19: 4, 23: 13, 29: 28), three rows changed, 3 vectors:
  - row 11: 3 -> 5, row 23: 13 -> 16, row 29: 28 -> 13
  - row 11: 3 -> 5, row 19: 4 -> 11, row 23: 13 -> 16
  - row 11: 3 -> 5, row 13: 3 -> 10, row 19: 4 -> 1
- h = 19 (actual 11: 9, 13: 10, 17: 4, 19: 0, 23: 16, 29: 13, 31: 20), three rows changed,
  22 vectors:
  - 11: 9 -> 1, 23: 16 -> 18, with 31: 20 -> 2 or 4, or 29: 13 -> 20 or 22 (4)
  - 11: 9 -> 4 or 5, 17: 4 -> 15, with 23: 16 -> 3 or 4, or 31: 20 -> 2 or 4 (8)
  - 11: 9 -> 4 or 5, 17: 4 -> 16, 31: 20 -> 2 or 4 (4)
  - 17: 4 -> 15 or 16, 23: 16 -> 18, 31: 20 -> 4 or 5 (4)
  - 13: 10 -> 12, 17: 4 -> 15 or 16, 23: 16 -> 18 (2)
- h = 29 (actual 11: 5, 13: 9, 17: 8, 19: 5, 23: 13, 29: 0, 31: 4, 37: 27, 41: 21), one row
  changed, 5 vectors: 13: 9 -> 1; 31: 4 -> 10; 37: 27 -> 30; 41: 21 -> 4; 41: 21 -> 5. Each
  closes 283 and leaves the other twelve closed. (Rows 11, 17, 19, 23 could close 283 too, but
  each such change opens another offset.)

Distance from the actual vector over all covering vectors: h = 17 {3: 3, 4: 48, 5: 181};
h = 19 {3: 22, 4: 226, 5: 866, 6: 1043}; h = 29 {1: 5, 2: 208, 3: 3112, 4: 20,572,
5: 65,117, 6: 149,771, 7: 252,757, 8: 200,172}.

Forced residue: at h = 17 every covering vector has 17^2 mod 11 in {4, 5} (residues 1, 3, 9 occur
in none). p = 73 (j = 25) can be struck only by row 11 at residue 4 or 5 or by row 19 at residue
4, and in 230 of the 232 vectors it is row 11 alone.

## T2. Realisation at the same stretch lengths

The first stretch length L1 = g(2h + g)/6 >= (2h + 2)/3 bounds h <= 3 L1 / 2. Primes with the
same four stretch lengths:

| h | lengths | primes with the same four lengths |
|---|---|---|
| 17 | 12, 28, 52, 20 | 17 only |
| 19 | 28, 52, 20, 68 | 19 only |
| 29 | 20, 68, 52, 28 | 29 only |

So no prime realises any covering vector at these stretch lengths: the lengths pin h, and the
vector of h itself is not covering. A covering vector at one of these h is a residue pattern no
prime row has.

## T3. The window of the first 30 offsets (R.8.1.5)

Window: j = 0..29, x = h^2 + 6j. It lies inside stretch h exactly when
(h' - h)(h' + h) >= 180; the primes failing it are 5, 7, 11, 13, 17, 19, 29, 41, so the
window is inside the stretch for every prime row h >= 43 (and for 23, 31, 37). PROVED for
h >= 44 by h' - h >= 2; the rest checked.

Class of h: c = (h^2 mod 1260, h^2 mod 11, 13, 17, 19, 23): 18 x 23,760 = 427,680 classes, each
met by primes (Dirichlet). Rows 2..7 act on the window through h^2 mod 1260, row k = 11..23
through h^2 mod k (law X), so the struck pattern of rows 2..23 on the window is periodic in h,
fixed by h^2 mod 1,338,557,220. U(c) = the frame-open offsets of the window that rows 11..23
leave open.

### The rule (pre-registered, PROVED, exact)

For a frame class with frame-open offsets F and a set S of them, the number of classes with
U(c) containing S is

  prod over k = 11, 13, 17, 19, 23 of #{nonzero squares mod k outside N_k(S)},
  N_k(S) = {t - 6j : j in S, t = 0, 1, 2} (mod k).

Proof: row k strikes offset j exactly when h^2 mod k is in {t - 6j} (law X), and the rows'
residues are independent (CRT). Test: every frame class, every subset S, against the enumeration
of all 427,680 classes: 0 mismatches. The exact U-distribution follows by inclusion-exclusion.

Consequence (forced strike): if every nonzero square mod k lies in N_k(F), row k strikes some
offset of F in every class. It happens once: frame class h^2 = 169 (mod 1260), F = {9, 19, 25},
row 11: N_11 = {1, ..., 9}, which holds all five squares 1, 3, 4, 5, 9. So in that class rows
11..23 never leave all three open.

### Results

- Frame-open offsets in the window: 1 to 3 per frame class (prediction 2 to 6: FALSE AS
  STATED).
- |U| over all 427,680 classes: 0: 195,418 (0.457); 1: 180,384; 2: 48,834; 3: 3044.
- The largest |U| equals |F| in 17 of 18 frame classes; the exception is 169 (largest 2,
  forced strike of row 11).

| h^2 mod 1260 | r | F | U patterns (classes) |
|---|---|---|---|
| 1 | 0 | 17, 23 | {}: 7824; 17: 5568; 23: 7296; 17,23: 3072 |
| 109 | 18 | 5, 19, 29 | {}: 9762; 5: 1774; 19: 6846; 29: 2362; 5,19: 338; 5,29: 1670; 19,29: 758; all: 250 |
| 121 | 20 | 3, 17, 27 | {}: 8796; 3: 2880; 17: 6732; 27: 2004; 3,17: 1152; 3,27: 1440; 17,27: 468; all: 288 |
| 169 | 28 | 9, 19, 25 | {}: 5460; 9: 3388; 19: 4328; 25: 5320; 9,19: 1512; 9,25: 1400; 19,25: 2352; all: 0 |
| 289 | 48 | 5, 19, 25 | {}: 7812; 5: 1036; 19: 5588; 25: 4312; 5,19: 252; 5,25: 2408; 19,25: 2016; all: 336 |
| 361 | 60 | 7, 13 | {}: 10884; 7: 3276; 13: 7584; 7,13: 2016 |
| 421 | 70 | 3 | {}: 18000; 3: 5760 |
| 529 | 88 | 15, 19 | {}: 13132; 15: 2436; 19: 5252; 15,19: 2940 |
| 541 | 90 | 13, 17 | {}: 8112; 13: 7008; 17: 6048; 13,17: 2592 |
| 589 | 98 | 5, 9 | {}: 14238; 5: 3222; 9: 5490; 5,9: 810 |
| 709 | 118 | 19, 25 | {}: 8848; 19: 5840; 25: 6720; 19,25: 2352 |
| 781 | 130 | 7, 13, 27 | {}: 9000; 7: 2256; 13: 6708; 27: 1884; 7,13: 1596; 7,27: 1020; 13,27: 876; all: 420 |
| 841 | 140 | 3, 17, 23 | {}: 6080; 3: 1744; 17: 4912; 23: 4720; 3,17: 656; 3,23: 2576; 17,23: 2288; all: 784 |
| 949 | 158 | 5, 15, 29 | {}: 12114; 5: 1902; 15: 4494; 29: 2598; 5,15: 210; 5,29: 1770; 15,29: 522; all: 150 |
| 961 | 160 | 3, 13, 27 | {}: 8256; 3: 3000; 13: 7272; 27: 1656; 3,13: 1032; 3,27: 1248; 13,27: 816; all: 480 |
| 1009 | 168 | 5, 19, 25 | as 289 |
| 1129 | 188 | 5 | {}: 19728; 5: 4032 |
| 1201 | 200 | 27 | {}: 19560; 27: 4200 |

### What the rows above 23 must do

In a class with U nonempty, the rows 29..h must strike every offset of U. A row k > 182 strikes
at most one offset of the window (C9). A row 29 <= k <= 182 strikes two offsets at distance d only
when k divides (6d - 2)(6d - 1)(6d)(6d + 1)(6d + 2), and then only at one pair of teeth. The rows
that can, per distance:

| d | rows | d | rows | d | rows |
|---|---|---|---|---|---|
| 1-4 | none | 12 | 37, 71, 73 | 22 | 67, 131 |
| 5 | 29, 31 | 13 | 79 | 23 | 137, 139 |
| 6 | 37 | 14 | 41, 43, 83 | 24 | 29, 71, 73 |
| 7 | 41, 43 | 15 | 89 | 25 | 37, 149, 151 |
| 8 | 47 | 16 | 47, 97 | 26 | 31, 79, 157 |
| 9 | 53 | 17 | 101, 103 | 27 | 41, 163 |
| 10 | 29, 31, 59, 61 | 18 | 53, 107, 109 | 28 | 83, 167 |
| 11 | 67 | 19 | 29, 113 | 29 | 29, 43, 173 |
| | | 20 | 59, 61 | | |
| | | 21 | 31, 127 | | |

So every offset of U is struck by its own row, except a pair at one of these distances, which one
row from that list can strike together. Two offsets at distance 1 to 4 always need two rows.

## Where the line stands

R.8.1 OPEN: no four consecutive prime rows h >= 17 all have empty stretches. The covering
condition at 17, 19 and 29 is met by about 0.4% to 0.6% of residue vectors, and by no prime: the
stretch lengths pin h. The window rule gives, for every h >= 43, the offsets rows 2..23 leave
open after h^2 as an exact product over rows. Next test (R.8.1.6): extend the window to the
whole first stretch at the smallest h with four stretches of each gap pattern, and count, per
class of h^2 mod 1260 x 11..23, the frame-open offsets the rows above 23 must strike against the
number of rows above 23 available (each striking 3 per k positions).
