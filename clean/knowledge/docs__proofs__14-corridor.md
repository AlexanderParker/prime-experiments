# docs/proofs/14-corridor.md

## Objects

- Exposed column: "A column `k >= 1` is **exposed** if neither 5 nor 7 divides either member" (L17-18).
- `E_35`: "`E_35 := {0, 2, 3, 5, 7, 10, 12, 17, 18, 23, 25, 28, 30, 32, 33}` (15 residues)" (L33).
- Shape, occurs: "A **shape** is a finite list of offsets `X = {0 = o_0 < o_1 < ... < o_{n-1}}`; the shape **occurs** at column `k` in machine `M` if `k + o` is an opening of `M` for every `o in X`" (L18-20). A shape fits gear `q` when some translate avoids both teeth (L50-51).
- Carrier: "the **carrier** of a list of gaps `g_1, ..., g_l` is the set of residues `r` mod 35 such that every partial sum `r, r + g_1, r + g_1 + g_2, ...` is in `E_35` (mod 35)" (L20-22).
- Padded link: "a pair of consecutive openings of `M` both struck by `q'` in one copy on the same tooth, so their gap is `= 0 (mod q')` (file 05)" (L22-24).
- Tier A: "an empty carrier forbids the configuration in every machine containing 5 and 7, with no period scan" (L43-44).
- Flank-word-flank triples "with the binding word and record of each step", e.g. "`(7; 4; 7)`" (L44-45).

## Laws, each with its status

- (a) Exposed set: "`k` is exposed iff `k mod 35 in E_35`"; "Every opening of every machine containing 5 and 7 is exposed" (L32-34). Status: kernel `Corridor.Exposed`, `Corridor.exposedSet`, `Corridor.exposed_iff_mem` (L157).
- (b) Endpoint and adjacency laws: "for `G = 34 (mod 35)` this is `{3, 18, 33}`"; "exactly 294 of the 1225 pairs `(g_1, g_2) mod 35` have empty carrier and never occur as adjacent gaps in any machine containing 5 and 7" (L36-40). Status: kernel `Corridor.endpoint_law`, `Corridor.endpoint_law_34`, `Corridor.allowed3`, `Corridor.adjacency_law`, `Corridor.no_chain_of_forbidden`, `Corridor.forbidden_first_examples`, `Corridor.forbidden_pairs_count` (L158-160).
- (c) Tier A: "`(7; 4; 7)`, `(11; 6; 11)`, `(18; 13; 18)`, `(34; 19; 34)`, `(43; 10; 43)` have empty carrier (no word occurrence at 11->13, 13->17, 17->19, 23->29, 29->31 has the old record on both flanks); `(25; 8; Status: kernel `TierA.offsets`, `TierA.carrier`, `TierA.mem_carrier_of_chain`, `TierA.no_chain_of_carrier_empty`, `TierA.flanked`, `TierA.no_maximal_flanks`, `TierA.flanks_11_13`, `flanks_13_17`, `flanks_17_19`, `flanks_23_29`, `flanks_29_31`, `TierA.flanks_19_23_nonempty`, `TierA.no_adjacent_maximal_13` (L160-164).
- (e) The 32-cap: "For `k >= 2`, `k = 1 (mod 35)` or `k = 34 (mod 35)` forces both members composite"; "a run of columns each carrying at least one prime member has length at most 32, at every scale; and any `W` consecutive columns contain at least `floor(W/33)` columns with both members composite" (L56-59). Status: kernel `Corridor.exists_class_in_run`, `Corridor.both_composite_of_class`, `Corridor.both_composite_in_run`, `Corridor.double_slot_in_run`, `Corridor.prime_adjacent_run_le`, `Corridor.n2_packing` (L164-166). Measured: "the 32-cap unchanged by adding gears through 23" (L179).
- (f) Adjacent-gap exclusion law (mod 5): three openings are impossible when "`(g_1 mod 5, g_2 mod 5) in {(1,1), (1,3), (2,4), (3,1), (4,2), (4,4)}`; for each of the other 19 classes such a triple occurs in every machine" (L61-64). Status: written proof only (L171). Measured: "full-period censuses m11..m31 (1,589 populated lag-1 cells, none in a forbidden class)" (L176-177).
- (g) AP lemma: "No four openings of a machine containing gear 5 form an arithmetic progression with common difference coprime to 5"; openings AP theorem: "an arithmetic progression of `L` openings has common difference divisible by every gear `q <= L + 1` of the machine" (L66-70). Status: written proofs only (L171-172). Measured: "the AP lemma over all `(r, g)` mod 5; the openings AP theorem on full periods m13..m29 (longest run of equal gaps 3-4, always `g = 5`)" (L177-178).
- (h) Padding: onset gate "padded links exist only if `q' <= F(M)`"; count "`6 p q' <= 6F + 5q'`; below onset at most one; once `F >= (13/6) q'` the budget no longer excludes three"; adjacent equal padded links "impossible by the corridor iff `q' mod 35 in {1, 4, 6, 9, 11, 16, 19, 24, 26, 29, 31, 34}` (12 of the 24 invertible classes), e.g. at `q' = 41`; and the equal shape `(1, 1)` is corridor-impossible iff both unequal shapes `(1, 2)` and `(2, 1)` are corridor-possible" (L72-79). Status: kernel `TierA.onset_gate`, `TierA.padding_count_le`, `TierA.padding_three_not_excluded`, `TierA.padding_at_most_one_below_onset`, `TierA.no_adjacent_equal_padded`, `TierA.no_adjacent_padded_41`, `TierA.equal_padding_forbidden_classes`, `TierA.equal_padding_forbidden_card`, `TierA.padding_shape_dichotomy` (L167-170). Measured: "padding shapes for every prime to 4000" (L179-180).
- Recorded limitation: "every pair of gap residues mod 35 is within distance 1 of an allowed pair, and lifting the modulus adds no exclusion tier A did not already give" (L186-187). Status: "Recorded limitation"; no kernel name given.
- Use: "`j = 2, 4` literal links between two padded links are impossible" (L219).

## Regularities whose mechanism is open

- "the equal shape `(1, 1)` is corridor-impossible iff both unequal shapes `(1, 2)` and `(2, 1)` are corridor-possible" (L78-79): a dichotomy found by "finite evaluations (kernel)" (L153); reason: open stated.
- Exactly "12 of the 24 invertible classes" forbid two equal padded links (L77): finite evaluation; reason: open for the half split stated.
- "longest run of equal gaps 3-4, always `g = 5`" on full periods m13..m29 (L178): measured.
- "every pair of gap residues mod 35 is within distance 1 of an allowed pair" (L186): recorded as a property; mechanism: open.
- "the 32-cap unchanged by adding gears through 23" (L179): measured; no statement of whether or why further gears leave it unchanged.
- Tier A closes five of six listed steps and not 19->23 (L44-48): no account of why that step differs.

## Construction arguments

- Every opening sits on one of fifteen positions, so shapes with empty carrier cannot occur: "Every partial sum lands on an opening, hence in `E_35`, so `x mod 35` is in the carrier; if the carrier is empty there is no such `x`" (L92-93).
- Only small gears can forbid a shape: "Gear `q` blocks the translate `t + X` iff ... `t in {+-u_q - o : o in X}`, a set of at most `2n` residues. If `q > 2n` some `t` is not in it" (L96-98).
- The 32-cap: "The residues `1` and `34` are cyclically `33` and `2` apart, so among any 33 consecutive integers one is `= 1` or `= 34 (mod 35)`" (L110-111). No
- Mod-5 exclusion: "Openings of a machine containing 5 have `k mod 5 in {0, 2, 3}`. For each forbidden class the three residues ... cannot all lie in `{0, 2, 3}`" (L116-117).
- AP: "Four terms `k, k + g, k + 2g, k + 3g` with `g` invertible mod 5 occupy four distinct residues mod 5, but openings occupy only the three residues `{0, 2, 3}`" (L136-137); "if `L >= q - 1` that is more than the `q - 2` open residues, contradiction" (L141-142). No
- Padding onset: "A padded link's two openings are on the same tooth, so their gap `w` satisfies `q' | w`, `w > 0`, hence `w >= q'`; and `w` is a gap of `M`, so `w <= F(M)`" (L145-146).

## Open leads

- "Written proofs only: (d) the completeness lemma, (f) the exclusion law, (g) the AP lemma and the openings AP theorem" (L170-172).
- "(Occurring as three openings, not necessarily as three CONSECUTIVE openings: the exclusion is what is proved.)" (L132-133): occurrence as consecutive openings is open.
- "gear 11 first matters at `n = 6`, gear 13 at `n = 7`" (L53-54): shapes of six or more points, where further gears obstruct, are not developed in this document.
- "once `F >= (13/6) q'` the budget no longer excludes three" (L75): the count of padded links past that point is left unbounded here.
