# research/proof/structured_families.md

## Objects

- a1. Vocabulary (L5-8): "column `k` is the pair `(6k-1, 6k+1)`; gear `g >= 5` strikes `k` iff
  `k = +-u_g (mod g)` with `6 u_g = g -+ 1`, i.e. the teeth of `g` are `+-6^{-1} (mod g)`; machine `{5..y}`;
  window = the certified range `(y, y'^2]` in columns, never a sliding run; section = the window's new part
  `(y^2, y'^2)`".
- a2. Window and section columns at level `q` (L29-32): "`k_lo = floor((q+1)/6) + 1 .. k_hi =
  (q'^2 - 1)/6 - 1`, `W = k_hi - k_lo + 1`"; "`k_s = (q^2 - 1)/6 + 1 .. k_hi`, `S = k_hi - k_s + 1`".
- a3. `P_y`, `m_y` (L38-39): "`P_y = 5 * 7 * ... * y` (the small primorial, gears only - the anchor 2, 3 is
  not in it), `m_y` = the number of gears `5..y`".
- a4. Family (a), primorial multiples (L41-43): "`A_y = { k : k = 0 (mod P_y) }` ... these are the translates
  of column 0 by the small machine's period (node 3(a)). Density `1/P_y`".
- a5. Family (b), neighbours of a full hit (L45-51): "`B_y = { k : k = c +- 1 (mod P_y), 36 c^2 = 1 (mod
  P_y) }` ... `c` is struck by EVERY gear up to `y`"; "`2^{m_y}` classes `c` and hence at most `2^{m_y + 1}`
  classes `k`".
- a6. Family (c)/(e), the small machine's own openings (L53-57): "`O_y = { k : k not a tooth of any
  g <= y }`, `|O_y| = prod_{5<=g<=y} (g-2)` classes mod `P_y`. `y = 7` is the corridor `E_35` (15 of 35),
  `y = 11` the corridor mod 385 (135 of 385), `y = 13` the anchor `{5..13}` of node 7b (1485 of 5005)."
- a7. Family (d), the islands (L59-62): "`I = { k : (k - k_0) mod 35 in {5, 10, 12, 17}, k > k_0 }` with
  `k_0 = (q^2 - 1)/6` the column of `q^2` (R2.a.i.a I6)".
- a8. Fair rate and excess (L68-70): "`rate_y(q) = prod_{y < g <= q} (1 - 2/g)`, excess
  `E = survivors / (n * rate_y(q))`"; normalised excess (L95, L188): "the excess divided by the window's".
- a9. Location rule (L13-16, L72-73): "naming such a set - a location rule"; "the family is open for them by
  construction - that is the whole content of a location rule".
- a10. Thickness (L105, L295): "`s = ln n / ln q`, `n` the family's size in the window".
- a11. Witness threshold (L126-127): "the last rung at which the family has no survivor in the window (and
  separately in the section)".
- a12. Per-gear take (L121, L381): "Take `= fresh_g / N_cur(g)` divided by `2/g`, binned by
  `t = ln g / ln q'` (7b's coordinate)".
- a13. Rungs (L160): "every prime `q` from 23 to 4999 (661 rungs)".
- a14. Matched-rate two-sample form (L212-214): "each family against the REST of `O_y` in the same sections
  ... a plain ratio of twins per member".

## Laws, each with its status

- b1. (L34) "Kernel fact used throughout: a column open under `{5..q}` in the window is a twin prime pair."
  Status: kernel fact (as named by the document).
- b2. (L47-49) "a gear's two teeth are never adjacent (`neighbour-of-hit`, kernel): teeth at distance 1
  would need `g - 2u_g = +-1` ... impossible for `g >= 5`". Status: kernel (as named).
- b3. (L64-68) Fair take: "For a gear `g > y`, `M` is invertible mod `g`, so `k mod g` is equidistributed
  over each class of the family; `g` strikes exactly two residues mod `g`; hence the take of `g` on the
  family is exactly `2/g` and NO CRT adjustment arises." Status: argued in the document.
- b4. The same constant is written 0.79305 at L145, L207, L479.
- b5. (L172-173) "The SECTIONS `(q^2, q'^2)` are disjoint and tile `(529, 25030009]` - 4,170,919 columns,
  130,644 twins, each counted once." Status: exact construction, counted.
- b6. (L177-182, L505) "`O_y` ... contains EVERY twin of the window ... its excess is the window's excess
  identically"; "661 of 661 rungs, 5 values of `y`". Status: IDENTITY.
- b7. (L206-210; table L190-204) Section excess: "The common value is `0.7987 +- 0.0022`"; "flat across `q`
  (0.842, 0.798, 0.799, 0.804, 0.797 in the bands `q < 100, 300, 1000, 2500, 5000`)"; "Nothing is 2 sigma
  from 1" in the normalised excess. Status: measured, 661 rungs, 130,644 twins.
- b8. (L216-229) Matched-rate ratios: islands "1.00861 +- 0.00628 (1.4 sigma)", `b7` "1.00210 +- 0.00555",
  `a7` "0.98960 +- 0.01104", and six further rows. Status: measured.
- b9. (L233-240) Per-rung window excess at `q = 4999`: "window and every `o_y` 0.9121 +- 0.0025"; window fit
  "`0.7824 + 1.121/ln q`". Status: measured / fit.
- b10. (L268-274) "The emptiness is Poisson at the fair rate": observed against expected empties "`a7`
  28 / 32.3 (0.87), `a11` 253 / 266.0 (0.95), `a13` 579 / 585.0 (0.99), `a17` 656 / 655.7 (1.00), `a19`
  661 / 660.8 (1.00), `b13` 120 / 115.7 (1.04), `b17` 442 / 445.5 (0.99), `b19` 618 / 623.5 (0.99), `isl`
  3 / 3.0 (1.01)". Status: measured on sections.
- b11. (L276-278) "The window last-0 rung is where the expected count crosses one: `a13` last empty 419
  against `E < 1` last at 379; `a17` 2011 against 1879; ... `b17` 281 against 97; `b19` 1009 against 947."
  Status: measured.
- b12. (L286-291, L152) "`survivors(F) / survivors(window) = density(F) / prod_{5<=g<=y} (1 - 2/g)` ... the
  ratio is at most 1 with equality only for `F = O_y`." Status: "an identity, not a measurement".
- b13. (L316-323) "No row reaches 4.27, and no row reaches 2. The whole window sits at
  `s = 2 - ln 6/ln q`, rising from 1.62 to 1.79 over the range". Status: computed table (L298-314).
- b14. (L354-355, L501) "`A_y` is contained in `I` or disjoint from it, all-or-nothing at 661 of 661 rungs
  for `y = 7, 11, 13`, because `35 | P_y`. Non-empty at 217, 211, 149 rungs." Status: PROVED (`35 | P_y`).
- b15. (L356-360, L499) "gear 5 is barred at the column-0 offset for every `q`, without exception (661 of
  661)". Status: PROVED ("one line from `q^2 = 1, 4 mod 5`").
- b16. (L360-364, L500) "the primorial family is a `B = 7` island family exactly when `q = +-2 (mod 7)` -
  217 of 661 rungs (108 at `q = 2 mod 7`, 109 at `q = 5`, 0 at the other four classes), 0 disagreements". Status: PROVED (QRs `{1,2,4}` mod 7).
- b17. (L365-367, L502) "`A_7` is contained in `B_7` always ... `A_13 n B_13` is empty at every rung". Status: PROVED (`c = +-1 mod 35` is a full hit).
- b18. (L368-369, L504) "`k_0 mod 35` takes exactly six values - `{0, 13, 18, 20, 25, 28}`, one sixth of the
  rungs each - because `q^2` is a square mod 35." Status: PROVED.
- b19. (L369-372, L503) "`|B_7 n I|` is 1, 1, 3, 2, 4, 2 on them: at every rung at least one of `B_7`'s
  seven classes is an island class, mean 2.145". Status: EXACT (six shifts).
- b20. (L402-408, L508) Per-gear take: "All families with usable statistics agree to within 2% in every bin,
  and the small gears (`t < 0.65` ...) take exactly `2/g` to four decimals on every family". Status:
  MEASURED ("4 decimals, 5 families, 3 rungs").
- b21. (L506-507) "`b7` and every `O_y` have a survivor in the window and in the section", 661 of 661 rungs; "`a7` has a survivor in the window", 661 of 661 (28 empty sections). Status: MEASURED.
- b22. (L266) Islands: section last empty at 461, "3 (`q = 29, 41, 461`)" empties. Status: measured.
- b23. (L346-350) "Every intersection excess lies within 2.5 sigma of both family excesses". Status:
  measured (table L333-344).

## Regularities whose mechanism is open

- c1. (L339-340, L348-350) `b11 n isl` excess "0.7756 +- 0.0113", "2.5 sigma below 0.8035"; `b13 n isl`
  "0.7649 +- 0.0264", "1.5 sigma below"; both below. Disposal in the text: "nothing survives a multiplicity
  correction over ten pairs".
- c2. (L370-373) Mean `|B_7 n I|` 2.145 "against 1.867 under a uniform-within-the-corridor null ... the
  residual factor is 1.15 and carries no survival effect" - the residual 1.15 is given as the six-shift
  count, with no further account.
- c3. (L386-391, L397-400) The per-gear take curve at `t >= 0.65`: the `<0.65` bin reads 0.9838 / 0.9838 /
  0.9828 / 0.9835 / 0.9837 at `q = 4999` and 0.9888-0.9926 on sections, the same across families; bins above
  read 1.09, 1.34, 1.21, 0.59 (window) and 1.00, 1.32, 1.60, 1.82 (sections). Account given (L406-408): "the
  window-versus-section geometry (a gear above `sqrt(N)` strikes a survivor only when the cofactor is
  small) ...; this is 7b's curve reproduced".
- c4. (L208, L244) Section excess in the first band `q < 100` is 0.842 against 0.798-0.804 in the others;
  not discussed.
- c5. (L277) `b17` window last-0 "281 against 97" (the other rows agree more closely: 419/379, 2011/1879,
  1009/947); not discussed.
- c6. (L218) Islands against corridor non-islands "1.00861 +- 0.00628 (1.4 sigma)", and normalised 1.0061
  (1.1 sigma, L209-210): the largest tight departure in the table, read as "no excess" (L471-472).
- c7. (L269) `a7` empties 28 against 32.3 expected (0.87), the lowest ratio in the list.

## Construction arguments

- g1. Family (a) (L41-43): "Open for every `g <= y` because `0` is not a tooth (`+-6^{-1} != 0`); these are
  the translates of column 0 by the small machine's period".
- g2. Family (b) (L45-51): "`k = c +- 1` is then open for every `g <= y` because a gear's two teeth are never
  adjacent".
- g3. Family (d) (L59-62): "An island offset is one no gear `<= 7` can reach at any `q`, so island columns
  are open for gears 5 and 7 by construction".
- g4. The fair rate (L64-73): "`M` is composed of gears `<= y` only. For a gear `g > y`, `M` is invertible
  mod `g`, so `k mod g` is equidistributed over each class of the family ... The small gears contribute
  nothing because the family is open for them by construction - that is the whole content of a location
  rule, and it is already priced in `n`."
- g5. P8 (L134-139): "the located family therefore beats the window only if
  `delta > prod_{5<=g<=y}(1-2/g)`, which is impossible since the family is a subset of `O_y`, whose density
  IS that product."
- g6. (L177-182) "`O_y` ... contains EVERY twin of the window, because a twin is open for every gear".
- g7. (L169-175) "consecutive windows share almost everything, so a pooled window statistic over many rungs
  counts the same twins hundreds of times". Stopped there (sections used instead).
- g8. (L236-238) "The window sits above the section (0.912 against 0.799) for a mechanical reason: the window
  reaches down to `q`, where twins are four times denser than at `q'^2`, and the fair rate is a single
  number for the whole range." Stopped there.
- g9. The QR law (L356-364): "the column-0 translates sit at offset `i = -k_0`, so `-6i = q^2 - 1` and
  `2 - 6i = q^2 + 1` ... gear 5 is barred at the column-0 offset for every `q` ... the primorial family is a
  `B = 7` island family exactly when `q = +-2 (mod 7)`".
- g10. (L365-373) "`c = 1` and `c = 34` are struck by both 5 and 7, so column 0 is a neighbour of a full
  hit"; "`k_0 mod 35` takes exactly six values ... because `q^2` is a square mod 35. The island set
  therefore has only six positions relative to the corridor".
- g11. (L406-408) "The departures at `t > 0.8` are the window-versus-section geometry (a gear above
  `sqrt(N)` strikes a survivor only when the cofactor is small), identical family by family". Stopped there.
- g12. (L319-323) "Every proper family is thinner: `b7` by a constant factor (its whole `s` loss is
  `ln 5 / ln q`), the primorial families by `ln P_y / ln q` ... The thickness order is permanent".
- g13. Final stop (L465-469): "cannot be reached by any family whose definition is a residue condition
  modulo the lower machine's period, because that period is invertible modulo every gear above it ... A
  location rule can beat existence only if its definition involves the gears above `y`."
---

## The owner's words

- d1. (L13-16) "The question this branch asks is the owner's: does naming such a set - a location rule - buy
  anything over 'somewhere in the window', or is the set's survival decided by the same counting that the
  window is decided by?" (given in the document's words; only "somewhere in the window" is in quotation
  marks).
- Not the owner (recorded for attribution): "the brief's `1.00 +- 0.05`" (L90, L478); "the brief's (c) and
  (e)" (L177); "Item 4's condition" (L377); "The five families of the brief" (L456-457); "The trade-off the
  brief asked to state" (L460); "the round's goal - pinpoint a location inside the window with the lower
  machine only" (L465-466).

## Open leads

- f1. (L468) "A location rule can beat existence only if its definition involves the gears above `y`."
  Nothing later in the document builds such a family; the islands are named as "the closest thing on the
  tree to such a definition" (L469) and measured at no excess.
- f2. (L339-340, L348) `b11 n isl` at 2.5 sigma below and `b13 n isl` at 1.5 sigma below: not re-tested.
- f3. (L336) `a11 n isl` excess "0.8697 +- 0.0464": not discussed.
- f4. (L209, L197-198) `b17` 1.052 and `b19` 1.054 normalised: "usable statistics" only for `b17` (1.0
  sigma); not extended.
- f5. (L321) "`a13` is at `s = 0.79` at `q = 4999` and reaches `s = 1` only near `q ~ 3e5`" - stated, not
  run (rungs stop at 4999).
- f6. (L436-438) The QR law: "This links node 3 and node R2.a.i.a for the first time." No next step named.
- f7. (L441-442) "Every rung has a neighbour-of-a-full-hit class that is also an island class." Recorded; no
  next step.
- f8. (L484-485) "Any branch pooling window counts across rungs must use sections instead." A method
  instruction to later branches.
- f9. (L508, L121-124) The per-gear take is reported at `q = 4999` (window) and pooled sections `q >= 101`;
  the summary row says "3 rungs"; the other "named rungs" are not tabulated in the document.
