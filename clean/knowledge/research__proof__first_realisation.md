# research/proof/first_realisation.md

## Objects

1. **Column** (L19): "Column `k` is the pair of numbers `(6k - 1, 6k + 1)`. Column 0 is `(-1, 1)`."
2. **Gear and teeth** (L20-22): "Gear `g` (a prime `>= 5`) strikes column `k` iff `k = +-u_g (mod g)`, `u_g = 6^{-1} mod g`; equivalently iff `g` divides a member of the column. The gear's two **teeth** are the residue classes `u_g` and `-u_g`; their distance is `d_g = 2 u_g mod g`."
3. **Engine `{5..p}` and its period** (L23-25): "`P_p = prod_{5 <= g <= p} g`; the struck/open pattern repeats with period `P_p` and is symmetric under `k -> -k` (the mirror)".
4. **Open column** (L26-27): "no gear strikes it; column 0 is open under every engine".
5. **Run** (L28-30): "A **run** of length `l` at column `x` is: columns `x, x+1, ..., x+l-1` all struck ... The project's record `F(p)` is the largest DISTANCE between consecutive openings, so the longest run has length `F(p) - 1`."
6. **`x_min(p, l)`** (L31-32): "the least `x >= 1` such that the engine `{5..p}` has a run of length `l` at `x`."
7. **The cut, `a`, `b`, the section, `l_p`** (L35-40): "`a := (p^2 - 1)/6` is the column whose upper member is `p^2` (struck by `p`); `b := (p'^2 - 1)/6` ... The **section** at the cut `p` is the columns whose members lie strictly between `p^2` and `p'^2`: columns `a+1 .. b-1`, of which there are `l_p - 1` with `l_p := (p'^2 - p^2)/6 = b - a`."
8. **Step 8 in position form** (L41-47): "Step 8 at the cut `p` says the section holds an open column ... Since `a` is struck, that is: **no run of length `l_p` starts at column `a`.**"
9. **The covering instrument** (L48-55): "A pattern (a set OPEN of offsets that must be open, its complement CLOSED in `[0, S]` that must be struck) is realised iff some phase vector strikes no offset of OPEN and every offset of CLOSED ... it decides existence over the whole period."
10. **A cover of a run, `M_C`** (L56-63): "an assignment of each offset `o` in `[0, l-1]` to a gear `g(o)` and a tooth `s(o) in {+1, -1}` ... the columns realising a given cover form ONE residue class mod `M_C = prod_{g used} g`".
11. **Sole strike, forced gear, `U(p, l)`, `M_U`, `r_U`** (L67-70): "an offset struck by exactly one gear is a **sole strike**; the gear is **forced** at that run ... `U(p, l)` := the set of forced gears of the run at `x_min(p, l)`, `M_U := prod U`, `r_U := x_min mod M_U`."
12. **Twin-gear coincidence columns** (L73-76, cited): "for twin gears `(g, g+2)` the columns struck by both are the four classes mod `g(g+2)`: `(g+1)/6` ..., `(g^2 + g - 1)/6`, `(g(g+2) + 1)/6` (the twin-product column) and `(5 g(g+2) - 1)/6`."
13. **`S_p(l)`** (L117-119): "`S_p(l) = sum_{d >= l+1} (d - l) c_p(d)` is the number of columns per period at which a run of length `>= l` starts (`c_p(d)` the gap census)"; `rho = S_p(l) / X` on the scanned range (L381).
14. **`L_a(p)`** (L208-209): "the length of the run at the square column `a` measured from `a` (the columns `a, a+1, ...` up to the first open column)"; "`L_a(p) = L_1(p)`, the first-twin offset above `p^2` in columns" (L216-217).
15. **`x^{>=a}(p, l_p)`** (L294): "the first run of length `l_p` starting at or after `a`."
16. **The staircase** (L237, L253-254): "the running-record staircase `(x_i, r_i)` (which is `x_min(p, .)`)"; "One row per record-breaking run".
17. **The CRT-minimum instrument (`xm_words.py`)** (L238, L607-610): "exact-cover search over (gear, residue) ..., every leaf walked upward to the least column that also satisfies the free gears"; "It extends `ol_pattern.py` from existence to position."
18. **Kill map** (L239, L480): "gear per column, `+` = struck by both".
19. **The tooth family and its killers** (L168-169, L417-418): "Every gear `g` of `{5..p}` with teeth `+-v_g`, `1 <= v_g <= (g-1)/2` (the real engine is `v_g = min(u_g, g - u_g)`); does the member strike every column of the section `a+1 .. b-1`?"
20. **The initial run of home strikes** (L274-276): "the columns `1..` holding `5, 7, 11, 13, ...` themselves, E7's initial run".

## Laws, each with its status

Status line of the document: "PROVED (in writing): C1-C5. Kernel: none." (L644)
1. **C1** (L186-195): "the set of realising columns is a union of `|V|` classes, and the first realisation is the least positive element of that union ... `x_min(p, l) = min_C (least element of C's class)`". Proved in writing; the two instruments "agree at every gate".
2. **C2** (L197-199): "`M subset M'` implies every run of `M` is a run of `M'`, so `x_min(M', l) <= x_min(M, l)` for every `l`." Proved in writing.
3. **C3** (L201-206): "For `x + l - 1 < b` ... a run of length `l` at `x` under `{5..p}` is `l` consecutive columns with no twin prime pair". Proved in writing. Measured: "`x_min = 1, 53, 59, 111` for `l` up to `4, 5, 11, 24` at every engine from m19 to m53."
4. **C4** (L208-218): "step 8 at p <=> L_a(p) < l_p <=> the first run of length l_p at or after a does not start at a"; "`L_a(p) = L_1(p)`". Proved in writing.
5. **C5** (L226-231): "the run's column is at least the least element of its forced class `r_U mod M_U`". Proved in writing. Measured: "`x_min(p, l)` IS the least element of its forced class at 82 of 82 rows with at least two forced gears".
6. **`x_min(p, l) <= P_p / 2`** for every realised `l` (L32-34), by the mirror.
7. **`L_1 < (2p+1)/3 <= l_p - 1/3`** (cited, L218-220): "measured at every prime cut to `10^7` with 0 exceptions ... (`frontier_floor_1e7.md` section 5, the r3 first-twin scan, node R4.d.i.a's arc bound)". "measured to `10^7`, mechanism: open" (L579).
8. **Gates** (L237-238): `F = 7, 11, 18, 25, 34, 43, 58, 88` at m11..m37 (8 of 8); `x_min(23, 33) = 12,694,429`; `x_min(23, 24) = 111`; `x_min(47, 27) = 398`; widest gaps 63, 65, 65, 72 at m41..m53 (4 of 4); openings before the first record runs 3 of 3 against the scan; m37 `90,816,580,902` against the scan's `90,816,580,903`.
9. **The staircases `x_min(p, l)`** (table L257-270): complete at m11..m37, prefixes at m41..m53. Status: exact scan.
10. **Shared prefix rows** (L274-278): `x_min = 1` up to the initial run of home strikes ("length `2, 2, 4, 4, 4, 6, 6, 6, 9` at m11..m41"), then `53`, `59`, `111` "at every engine from m19 on: these are the twin gaps `(311,313)..(347,349)`, `(347,349)..(419,421)`, `(659,661)..(809,811)`, by C3."
11. **Nested rows** (L279-284): `5,643`, `6,024/6,026`, `35,561/35,564`, `102,273`, `254,736`, `27,819,088`, `16,365,163,681` recur across engines; "`x_min(31, 30) = 6,026 < x_min(29, 30) = 102,273`".
12. **Section rows** (table L296-309): "the first twin above `p^2` sits at column `a + L_a` at all 12 cuts, 12 of 12" (L293); "`L_a / l_p` ... is at most 0.375 (`p = 11`) on these twelve cuts" (L325); frontier scan maximum to `10^7` "`0.7714 x (2p+1)/(3 l_p) <= 0.7714` at `p = 53`" (L327-328).
13. **P4 at `p = 29`** (L311-318): "the engine `{5..29}` has its first run of length 20 at column 111 ..., below the square column 140; and its first run of length 20 AT OR AFTER the square column starts at 148, eight columns into the twenty-column section, and runs to 169 past the section's end at 160."
14. **Record first realisations** (table L332-345): m11 151, m13 123, m17 118, m19 111, m23 12,694,429, m29 200,906,186, m31 1,468,940,243, m37 90,816,580,903, m41 630,700,131,373 ("two methods agree"); m43 "`<= 233,885,349,904,191` (a verified realisation ... stopped ... before certifying it as the first)"; m47, m53 not decided.
15. **Words of m37 w.r.t. 41** (table L354-361): first realisations; `(27, 41)` and `(41, 27)` mirror, "`x + x' = P - 68`"; `(21, 14, 41, 22)` "not realised".
18. **The tooth family at the section** (table L420-434): killers 0 at cuts 7, 11, 13, 19, 23, 31 (exhaustive); 15 of 1,440 at 17 (1.042 %); 6,030 of 1,995,840 at 29 (0.302 %); `>= 1` by search, verified, at 37, 41, 43, 47, 53. "Second measurement: a plain per-member loop (no bitmasks) gives 15 and 6,030 at 17 and 29" (L436).
19. **Every gear used** (L458-459): "At every row with run length `>= 11` every gear of the engine is used (m23..m41, 78 rows, 0 exceptions), the columns are struck `1.29` to `1.74` times on average".
20. **Every gear forced at the record** (L472-473, L589): "7 of 7 engines have every gear forced at the record (m11 and m13 too: 3 of 3, 4 of 4)"; "9 of 9 engines".
21. **`k* = 0`** (L473-477): "at 82 of 82 rows with at least two forced gears `x_min` is the least element of its forced class"; "`M_U / x_min >= 4.5 x 10^2` at m31's `r = 32`, the tightest".
22. **Twin-gear coincidences** (table L503-512): 44 observed against 51.6 by chance over 70 rows.
23. **Sparse large gears in the section** (L97-100): gears `g > l_p` make "at most `2` strikes" in the section "(at most one column per class)". Status: from the construction.

## Regularities whose mechanism is open

1. `L_1(p) < l_p` at every cut "measured to `10^7`, mechanism: open" (L579); the stronger `L_1 < (2p+1)/3` with 0 exceptions (L218-220).
2. Every gear of the engine is forced at the record, 9 of 9 engines m11..m41 (L472-473, L589). mechanism: open.
3. Every gear is used at every row with run length `>= 11`, 78 rows, 0 exceptions (L458-459). mechanism: open.
4. `L_a / l_p <= 0.375` on the twelve cuts with the real teeth (L325, L569-571), while two-tooth family members with other teeth kill the section at 17, 29, 37..53.
5. Which cuts have family killers: none at `p = 7, 11, 13, 19, 23, 31` (exhaustive), some at `17, 29` and every cut from 37 to 53 (L444-452). The document says "what decides is the gears' capacity against the section" and "The pattern is not \"short sections only\"" (L447-449); no rule for which cuts is given.
6. The fraction of the period at which the record first appears: 0.39, 0.025, 0.0014, 0.00007, 0.34, 0.19, 0.044, 0.073, 0.012 (L672-673); "is the first realisation of the record at a fraction of the period that falls with `p`" is posed (L678-680).
7. Coincidence columns appear "at the chance rate or below it (44 against 51.6)" (L514); at m31 6 against 10.74 (L509). mechanism: open for "below".
8. "The steps are erratic" (L285-288): thirteen levels in one step then `472 x` later at m37; seventeen levels then `38.5 x` at m41. Recorded as "a sequence of outliers".
9. Runs of the record length per period: 2, 2, 20, 20, 4, 2, 4 at m11..m31 (L334-340). mechanism: open.

## Construction arguments

1. **Column 0** (L26-27): "column 0 is open under every engine (`0 = +-u_g` is impossible)."
2. **The mirror halves the search** (L32-34): "the mirror sends a run at `[x, x+l-1]` to one at `[P_p - x - l + 1, P_p - x]`, and one of the two starts at or below `P_p / 2`".
3. **A cover fixes one residue class** (L58-66, C1 L186-195): "Given the cover, every gear that is used has its residue fixed ... and every gear that is not used is free. So the columns realising a given cover form ONE residue class mod `M_C`".
4. **Monotone in the gear set** (L84-89, C2): "Adding gears moves every first realisation EARLIER or leaves it. Hence a LOWER bound on `x_min({5..p}, l)` cannot come from a smaller engine; it must come from the engine itself or from a larger one."
5. **Every gear is engaged at the section** (L90-100): "For `x >= a = (p^2 - 1)/6` every gear `g <= p` has `x / g >= (p^2 - 1)/(6p) > p/6 - 1`, so every gear has struck at least `2 floor(x/g) - 1 >= p/3 - 3` columns below `x`: inside the section no gear is in the state \"not yet engaged\" ... So E6/E7-type arguments, which locate the FIRST strikes of each gear, say nothing about the section".
6. **Section openings are twins; step 8 as a run at `a`** (L41-45, C3 L201-204, C4 L213-217): "Below `b` a column is open under `{5..p}` iff both its members are `p`-rough, and a number below `p'^2` that is `p`-rough is 1 or a prime ..., so the section's open columns are exactly its twin prime pairs ... Since `a` is struck, that is: **no run of length `l_p` starts at column `a`.**"
8. **Capacity bounds** (L108-110): "each gear strikes at most `2 ceil(l/g)` offsets, at most one per class when `g > l`".
9. **Nesting across engines** (L281-284): "a first realisation of the smaller engine is lengthened in place by the added gears (C2 and E7's \"lengthen\"), and the added gear also creates earlier first realisations at some levels".
10. **The m41 record is not the fusing word's first copy** (L363-366): "the gear 41 has one admissible residue in 41, and the first admissible realisation among the word's copies is `3.6 x` later". Stops there.
11. **A run is a residue vector** (L489-493): "a run is a residue vector, the vector's CRT image is the column, and the same vector's copies sit at every `x + t P`. Which vector is realised first is the order of the CRT images of the realising vectors, and that order has no structure the maps show".
12. **The attempted lower bound** (L546-551): "A lower bound on `x_min(p, l)` from the construction would have to bound the least element of a residue class `r_C mod M_C` from below. There is no such bound ... The one inequality available, C5, is `x >= r_U`, and at every measured row `r_U = x`."
13. **The exact obstruction** (L553-560): "Take the gears `5, 7, 11, 13, 17` with teeth `+-1, +-1, +-2, +-6, +-1` ... It has two classes per gear at a fixed distance and one free phase per gear, so the covering instrument, the CRT description of `x_min`, C1, C2 and C5 hold for it verbatim, and it strikes every column of the section of the cut 17 (columns 49..59) ... So no argument that uses only the gears' sizes and the two-classes-per-gear structure can prove `L_a(p) < l_p` even at `p = 17`; the argument must use `u_g = 6^{-1} mod g`".
14. **The six unkillable cuts** (L566-569): "at those six cuts step 8 is a fact of every two-tooth engine with those gears (the cover problem over the teeth is unsatisfiable), so no real-teeth mechanism is needed there; at 17, 29 and from 37 on the real teeth are the whole content."
15. **No bound from counts** (L573-578): "What is not available is a lower bound on a position, because the construction fixes residues and a residue is not bounded below."

## The owner's words

None attributed to the owner. The document answers "the brief" (author not named) and its parent document; those items, as written:

## Open leads

1. Record positions at m43, m47, m53: "Not finished, measurement only ... the CRT instrument needs more than its time limits there; a resumable search with a memo, as r73's `fl_next.py` has, would finish m43 in a few hours." (L669-671); m47 "running when this was written" (L344).
2. "The order of the CRT images: is the first realisation of the record at a fraction of the period that falls with `p` (0.34, 0.19, 0.044, 0.073, 0.012 at m23..m41)? A count of record runs per period by the census instrument (`u45_census.py`) at m37 and m41 would say whether the first is early relative to its copies or whether the copies are many; measurement only." (L678-682)
3. "The nested staircase: at which levels does the added gear PRECEDE (create an earlier first realisation) rather than lengthen in place, as a function of the gear's residue at the old run; r69's full-period exceptions are the same object." (L682-685)
4. "the argument must use `u_g = 6^{-1} mod g`, i.e. that gear `g`'s two classes are exactly the multiples of `g` among `6k -+ 1`." (L559-560). No argument using it is given.
6. "That last fact is the one structural constraint the section's position imposes: the gears above `l_p` are sparse in it, at most 2 strikes each." (L99-100). Not used later in the document.
7. `p = 29`: "the at-or-after quantifier is tight to 8 columns" (L317-318); the run at 148 inside the section. Not followed further.
8. P4's size prediction at 47 and 53 "is not decided: the scans stop at `4 x 10^11`" (L321-322).
9. The family at the cuts beyond 53: "the cuts 43..59 is one millisecond search each" (L677-678); the table ends at 53 -> 59 (L434).
10. Hand-off: "What survived and where it goes: the CRT-minimum instrument ..., the nested staircases, the family's section killers as the obstruction's smallest instance. Node R4.c.iii.a / R4.d.i.a: the position form is theirs." (L648-650)
