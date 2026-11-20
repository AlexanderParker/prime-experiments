# docs/proofs/04-alignment-law.md

## Objects

1. Opening and run for a gear set `G` (l.16-17): "an **opening** is a column no gear of `G`
   strikes; a **run** is a maximal set of consecutive open columns."
2. The long arc `A(q)` (l.17-19): "`A(q) := q - 2u_q - 1`, the number of consecutive open residues
   of `q` between its two teeth on the long side".
3. `q_0` (l.26): "`G` a finite nonempty set of gears with smallest gear `q_0`".
4. Dominoes and isolated openings (l.31-32, l.35-36): "the opening set is a disjoint union of
   isolated openings and adjacent pairs ("dominoes")".

## Laws, each with its status

1. Lemma (l.43-47): "the long arc is strictly increasing in the gear"; "`A(q) = (2q - 2)/3`" for
   `q = 1 (mod 3)`, "`A(q) = (2q - 4)/3`" for `q = 2 (mod 3)`. Status: written proof.
2. (i) (l.28-29): "The longest run of consecutive openings of `G` has length exactly `A(q_0)`,
   whatever the other gears are: `2, 4, 6, 8, 10, 12` for `q_0 = 5, 7, 11, 13, 17, 19`." Status:
   "Kernel: none (written proof only)" (l.87). Check: "zero failures over 103 gear sets, including
   sets of five and six gears" (l.90).
3. (ii) (l.31-32): "If `5 in G` the longest run is 2". Status: written proof (l.61).
4. (iii) (l.34-36): "The number of adjacent open pairs per period is `prod_{q in G} (q - 4)`";
   isolated openings "`prod (q - 2) - 2 prod (q - 4)`". Status: written proof; "the domino count
   checked at small sets" (l.91-92).
5. (iv) (l.38-39): "If `5 in G`, or `7 in G`, or `|G| >= 2`, isolated openings exist: the shortest
   run has length 1." Status: written proof; with step 9 "(The hypothesis is needed: a single gear
   `q >= 11` has shortest run `2u_q - 1 >= 3`.)" (l.83). (rule_register_2026-09-20.md, same lane, row A10 l.35, lists this law's status as "MEASURED, 103
sets incl. 5-6 gears, 0 failures"; this file gives a written proof and "Kernel: none". Reported, not
resolved.)

## Construction arguments

1. The smallest gear decides (l.5-8): "it is the long untouched stretch of that gear, and adding
   more gears never shortens it, because somewhere in the cycle all the other gears line up so that
   their strikes miss that stretch."
2. Upper bound (l.51-54): "A run of consecutive openings contains no column struck by `q_0`, so it
   lies strictly between two consecutive struck columns of `q_0` ... so the run has at most `q_0 -
   2u_{q_0} - 1 = A(q_0)` columns."
3. Lower bound (l.55-59): "For every `q in G`, `A(q) >= A(q_0)` by the Lemma ... By the Chinese
   remainder theorem choose `k` with `k = u_q (mod q)` for every `q in G` simultaneously. Then `k +
   1, ..., k + A(q_0)` are open for every gear".
4. Gear 5 (l.8-10, l.61, l.70): "With gear 5 present the longest such stretch is two columns, so
   openings come only as single columns and as pairs of neighbours"; "With `5 in G` no run has
   three columns, so every adjacent open pair is a whole run".
5. Domino count (l.65-69): "These four residues are distinct for `q >= 5` ... So each gear admits
   `q - 4` residues, and by CRT there are `prod (q - 4)` adjacent open pairs per period."
6. Isolated openings (l.76-82): "take `k = 0 (mod 5)`; then `k - 1 = 4 = -u_5` and `k + 1 = 1 =
   u_5` are both struck by 5, while `k` is open for 5; choose `k` open for the other gears by CRT";
   for two gears "`k - 1 = u_{q_1}`, `k + 1 = u_{q_2}` are struck".
---

## Open leads

1. l.87: "Kernel: none (written proof only)."
3. l.10-11: "What it says nothing about is how far apart the openings are, which is the real
   question."
4. l.126: "(so the pattern supports prime quadruplets at every level)" - stated; not taken further
   in this file.
