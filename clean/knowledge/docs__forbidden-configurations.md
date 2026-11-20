# docs/forbidden-configurations.md

## Objects

- W_q(S): "W_q(S) = { s-1, s : s in S } mod q" (L9), in the halved frame where "each odd prime `q <= y` blocks the adjacent pair `{o, o+1} mod q`" (L6-7).
- Forced gear / exposure criterion: "Gear `q` is **forced** to block one of `S` exactly when `W_q(S) = Z_q`, since then no offset avoids all of `S`. If `|W_q(S)| < q` there is an offset leaving every position of `S` exposed at once." (L11-13).
- Domino: "Each position contributes a domino `{s-1, s}` of at most 2 residues" (L17).
- Forbidden configuration of a gear and its minimal span (positions restricted to multiples of 3) (L41-49).
- Minimal forbidden words of a gear in the gap word (L59-66).
- w(S): "`w(S) = |{s-1, s : s in S}|` counted over the **integers**, so `w(S) = 2|S| - adj(S)`" (L70-71).
- c_j(L): "N(L) = sum_j c_j(L) * prod_{L < q <= y} (q - j), c_j(L) = sum_{T : w(T) = j} (-1)^{|T|} prod_{q <= L} ( q - |W_q(T)| )" (L94-95). "shape gears" = the gears q <= L (L100, L111).
- Factor-closed admissibility and minimally forbidden word: "a word is *minimally* forbidden exactly when it is forbidden while both of its length-`(n-1)` factors are admissible" (L117-120). Antidictionary = the set of minimal forbidden words (L140).
- The automaton: "state 'accumulated `W_q` per gear plus phase', though its size is `prod q 2^q`" (L145-146).
- rho(L): "`h(L) = 1 - rho(L)` with `rho(L) = N(L+1)/N(L)`" (L174).
- e: "`P(0 and 1 both exposed) = prod (1 - 3/q) =: e`" (L185).
- Usefulness of an offset: "`u(o) = n(o) + n(o+1)`" with n(r) = #{i in [0,L) : i = r mod q} (L211-212).
- A(L): "`A(L) = {m : m, ..., m+L-1 all blocked}`" (L251); hazard as "h(L) = P( position m+L exposed | m in A(L) )" (L254).
- Claims (M) and (N): "(M) the per-gear marginals do not rise ... (N) weak negative association" (L260-261).
- Tight block starts / tight list / tight core (L283-340).
- kappa: "kappa(L) = ( h(L)/d - 1 ) / d, so kappa(1) = 1/(1-d) exactly" (L349).
- v(T), n(L), A_L, B_L, psi: "v(T) = prod_q ( 1 - |W_q(T)|/q )" (L378); "A_L = sum_delta (L - delta) v(delta)", "B_L = A_{L+1} - A_L = sum_{delta <= L} v(delta)" (L383-384); "`psi(delta) = v(delta)/d^2`" (L387).
- C: "C = prod_{q >= 5} ( 1 - 4/(q-2)^2 ) = 0.396880415, 3C = 1.190641246" (L398).
- Repulsion form: "conditioning on an exposed position at 0 reduces the expected number of exposed positions in `(0, L]` by at least `d`" (L444-445).

## Laws, each with its status

- Minimal size law: "**Gear `q` can be forced to block one of `S` only if `|S| >= (q+1)/2`, and that bound is attained.**" (L23). Status: argued in line (L17-21); "Verified exhaustively for `q = 3` to `19`, and the explicit construction checked for all 45 odd primes below 200 - zero failures." (L29-30).
- Exposure form: "**any `(q-1)/2` positions can be simultaneously exposed to gear `q`**, whatever their spacing." (L25-26).
- "This subsumes the two known laws as its first two cases: `q = 3` gives `|S| >= 2` ... `q = 5` gives `|S| >= 3`" (L36-37).
- Minimal span: q = 5, 7, 11, 13, 17, 19, 23, 29, 31 give span 6, 12, 18, 24, 30, 36, 42, 54, 60, span/q from 1.20 to 1.94 (L44-46). Status: "exact minima, not search artefacts" by "a bitmask dynamic programme" (L48-49). "The span grows like `1.9 q`" (L49).
- "Gear 3 has **no** forbidden configuration inside a single class mod 3" (L51).
- Minimal forbidden words: "q = 5 10 words: 11, 13, 16, 24, 31, 42, 61, 121, 151, 222"; "q = 7 17 words ..."; "q = 11 170 words, lengths 5 to 9" (L63-66). Status: enumerated.
- Factorisation law: "**`|W_q(S)| = w(S)` for every gear `q > span(S) + 1`.**" (L73). Status: "Verified with zero exceptions for `L = 9, 12, 15, 18` against gear sets to 31 once the threshold was corrected." (L78-79).
- Decomposition: "N(L) = sum_{T subset of [0,L)} (-1)^{|T|} prod_q ( q - |W_q(T)| )" (L90); "**The `c_j(L)` do not depend on `y`.** Verified by computing them once and reassembling `N(L)` at `y = 13, 19, 23, 31`, matching direct inclusion-exclusion in every case" (L97-98); table of c_j for L = 2, 3, 4, 6, 9, 12 (L100-106); "`c_0(L) = prod_{q <= L} q` throughout" (L108).
- Result 1: minimal forbidden words in a box of length 16, letters up to 6: 25060 (gears to 19), 25270 (gears to 23), then 25270 for gears to 29, 31, 37, 41, 47, "Zero new words from gear 29 onward, reproduced at a smaller box (length 12, letters 5), where the count settles at 1908 from `y = 23`" (L126-131). Status: measured in two boxes; "Gears from 37 up need 18+ letters and are untested at this width." (L134).
- Result 2: "At both box widths the longest minimal forbidden word equals the box length and the per-length count is still rising at the boundary (273 new at length 12, and 25270 total at length 16 with no sign of decay)." (L140-142). Status: measured.
- Letter frequencies, pattern against automaton, y = 7, 11, 13 (L155-161): e.g. letter 2: pattern 0.5333, 0.4148, 0.3394; automaton 0.1539, 0.1497, 0.1492.
- "**`G(L) = N(L) - N(L+1)`**" (L174). Status: argued (L171-172); "Verified for gear sets to 7, 11, 13" (L176).
- "rho(1) = (1 - 2d)/(1 - d) and h(1) = d/(1 - d), exactly." from "**`e = 0` always, because `3` is in the gear set**" (L192-195). Status: proved (listed L523); "Matches measurement to 8 digits at `y = 7, 11, 13, 17, 19`" (L198-199).
- One-gear usefulness threshold: "u(L-1) = 2a + 1, u(L) = 2a, sum = 4a + 1 against 2 * average = 4a + 4b/q. So those offsets are jointly below average only when `b >= q/4`." (L215-217). Status: exact.
- rho peaks at L = 1: "Checked exhaustively over **every** `L` up to `F_h`" for y = 7, 11, 13, 17, 19 (table L227-232); "The peak is at `L = 1` every time, with no near-ties elsewhere." (L234).
- Tight block starts by (h/d, L) for y = 7..31 (L284-291). "`y = 23` was computed twice ... with identical results to four decimals. `y = 29` and `y = 31` are the Rust enumeration only - 3.2 billion and `10^11` vectors" (L293-295). "`F_h(29) = 129` and `F_h(31) = 174` in halved coordinates are new values from these runs." (L298).
- "The list is `1, 3, 6, 9, 21, 24` with `39` and `54` entering at larger `y`, while `L/F_h` for `L = 24` falls from `0.727` at `y = 13` to `0.32` at `y = 19`." (L302-304). "**The four tightest are `1, 6, 3, 9` - exactly the four cases already proved**" (L306).
- Ordering of block starts to L = 63 by h/d at y = 71, 101, 199, 401 (L334-337): "The order is frozen from `y = 199` on, and the first seven - `1, 6, 3, 21, 15, 9, 24` - are the same at every `y` measured from 13 upward." (L339-340).
- kappa table at y = 401, 1601, 6401, 25601, 100003 (L356-361): k(1) = 1.0233 down to 1.0063; k(3) 1.9402 to 1.8441; k(6) 1.7876 to 1.6747; k(9) 2.5323 to 2.3254; k(15) 2.4101 to 2.0852; k(21) 2.4093 to 2.1608. "Computed from the closed forms at 80-digit precision" (L351-352).
- Second-order expansion: "**`kappa(L) = L - sum_{delta <= L} psi(delta) + (small)`.**" (L389). Status: derived to second order; error term "currently only measured" (L548-549).
- Pair collisions: "the four values `t-1, t, t+delta-1, t+delta` collide mod `q` exactly when `q | delta` (two collisions, `|W_q| = 2`), or `q | delta-1` or `q | delta+1` (one collision, `|W_q| = 3`); otherwise `|W_q| = 4` ... **only `delta = 0 mod 3` contributes**" (L391-395).
- "psi(delta) = 3C * prod_{q | delta, q >= 5} (q-2)/(q-4) * prod_{q | delta^2-1, q >= 5} (q-3)/(q-4)" and "`psi(3) = 3C` exactly" (L397-400).
- Expansion against measured kappa at y = 100003, L = 3..63: diff 0.035 to 0.422 (L404-407). Tight ordering reproduced: "ranking `L - sum psi` gives `6, 3, 15, 21, 9, 24, 30, 45`" (L410-411).
- "**The mean of `psi` is exactly 3.**" Running means 2.6926, 2.9320, 2.9858, 2.9980, 2.99976 up to L = 63, 300, 3000, 30000, 300000 (L414-417). Status: stated as exact; the figures given are running means.
- Leading-order target: "**`sum_{delta <= L, 3 | delta} psi(delta) <= L - 1` for every `L >= 3`.** Verified with a smallest-prime-factor sieve over every block start to `L = 5 * 10^6` - 1.67 million cases" (L426-429); "**The minimum is `1.6343` at `L = 6` throughout, and no block start comes below 1.**" (L435). L - sum = 22.397, 30.089, 34.821 at 10^5, 10^6, 5*10^6 (L431-433).
- "`v(1) = v(2) = 0` outright, because `W_3({0,1})` and `W_3({0,2})` are both all of `Z_3`" (L448-449).
- C truncated at 10^4, 10^5, 10^6, 2*10^6: 0.396895950, 0.396881637, 0.396880471, 0.396880415 (L462-463).
- Pruned scan: visited subsets 2, 4, 10, 19, 61, 181, 289, 353, 721, 2548 at L = 1, 3, 6, 9, 15, 21, 24, 25, 30, 39 against 2^L (L486-488). Exact coefficients c_j for L = 1, 3, 6, 9, 15, 21, 24 (L493-499).
- Validity condition: "its condition is `y >= L + 1`" (L502-503); "the closed forms reproduce `N(L)` exactly at every tight `L` in range, checked against direct construction of the pattern at `y = 13, 17, 19, 23`" (L506-507).
- "every tight case verified from closed forms alone for `y = 23` through `199`, worst case always the proved `L = 1`" (L526-527).

## Regularities whose mechanism is open

- "The span grows like `1.9 q`" (L49). Exact minima; mechanism: open for the constant.
- The forbidden set saturates: "Zero new words from gear 29 onward" in two boxes (L126-131). The stated reason, "a stretch of exposed positions that long has already violated a small gear" (L137-138), is given as a blockquote with no derivation; tested only for gears 29 and 31 at this width (L131-134).
- rho peaks at L = 1 "every time, with no near-ties elsewhere" for y = 7..19 (L234). Open (L539).
- "The tight `L` are fixed small numbers, not a fixed fraction of `F_h`" (L302); "The order is frozen from `y = 199` on" (L339). "The core is real; the arithmetic story about it was not." (L340). The pair expansion reproduces the ordering (L410-412); reason: open for the particular list.
- Each individual gear becomes more likely to block under conditioning while the joint block probability falls: "The gears become strongly correlated under the conditioning, and the union of their blocking events is smaller than independence would predict even though each marginal has risen." (L273-275). mechanism: open.
- "`kappa(1)` goes to 1 while every other `kappa(L)` settles on a constant comfortably above it - the smallest being `kappa(6)` at about `1.67`" (L363-364).
- "The minimum is `1.6343` at `L = 6` throughout" to L = 5*10^6 (L435).
- "The mean of `psi` is exactly 3" (L414): no derivation in the text, only running means.
- "`L - sum psi` rises and decelerates - `22.4, 30.1, 34.8` - consistent with logarithmic growth." (L435-436).
- The residual of the expansion: "small and growing slowly with `L`" (L409), 0.035 at L = 3 to 0.422 at L = 63.
- Pattern letter frequencies shift with y while the automaton's stay nearly static: "they move in opposite directions" (L163-164).

## Construction arguments

- Exposure criterion: "Gear `q` is **forced** to block one of `S` exactly when `W_q(S) = Z_q`, since then no offset avoids all of `S`." (L11-12). Complete; "everything below is a consequence of it" (L13).
- Minimal size: "Each position contributes a domino `{s-1, s}` of at most 2 residues, so covering `Z_q` needs at least `ceil(q/2) = (q+1)/2` positions" (L17-18); "A gear only starts constraining once the configuration is half its circumference." (L26-27). Complete.
- Factorisation: "the extreme members of `{s-1, s}` are `min(S) - 1` and `max(S)`, which differ by `span(S) + 1` and so collide mod `q` exactly at `q = span(S) + 1`" (L75-76); "All placement dependence lives in the gears at or below `span(S) + 1`." (L83).
- Large gears force nothing new: "Gear `q` needs `(q+1)/2` exposed positions spread over a span of about `1.9 q` before it can force anything, and a stretch of exposed positions that long has already violated a small gear." (L136-138).
- Automaton is circular: "its letter statistics are the frequencies of letters across *admissible words*, a set whose size does not depend on `y`. The `n_j` are counts of shifts of one specific word ... and they scale with `P`." (L146-149).
- rho(1) is free: "gear `q` blocks position `i` exactly when `o_q in {i-1, i} mod q` ... for two adjacent positions gear `q` must avoid three offsets ... `e = 0` always, because `3` is in the gear set and contributes the factor `1 - 3/3 = 0`. Gear 3 cannot avoid two adjacent positions at all" (L183-193). Complete.
- The domino mechanism for the first step: "given position 0 blocked by gear `q`, position 1 comes free whenever that gear's domino points right - half of the offsets that block 0. No later position can share a domino with position 0, so no later step is cheap in the same way." (L204-206).
- Gear exhaustion: "a gear whose one block per rotation has been spent inside the run is not available to block just past it" (L240-241).
- Hazard from per-gear events: "Unconditionally the per-gear events 'gear `q` blocks the next position' are independent with probability `2/q` ... So `h(L) >= d` would follow from two claims" (L256-261).
- Pair weight by collision counting: "Gear 3 divides one of the three, and if it divides `delta +- 1` the factor is `1 - 3/3 = 0`. So **only `delta = 0 mod 3` contributes** - the gear-3 law reappearing term by term rather than being imposed." (L393-395). Complete for pairs; triples and above are "neglected" (L409).
- Repulsion: "gear 3 blocks one of any two positions less than 3 apart. Those two vanishing terms are a deficit of `2 d^2` against the unconditional `L d^2`. The whole question is then whether the surviving multiples of 3 over-compensate" (L449-451).
- Term annihilation: "`prod (q - |W_q(T)|)` is zero the moment **one** gear has `W_q(T) = Z_q`, and a depth-first scan that prunes on the first fully covered gear never visits the rest." (L483-484). Complete as a computing fact.
- Validity of closed forms: "`c_j(L)` is built from the gears `q <= L`, so it describes the machine only when the gear set contains all of them." (L501-502). Complete.
---

## The owner's words

No statement is attributed to the human by name. The document refers to a session note:

## Open leads

- "Still open: `rho(L) <= rho(1)`, the whole of the remaining gap in one inequality - equivalently `kappa(L) >= 1/(1-d)` for `L >= 2`." (L539-540).
- "What remains is a lower bound on `kappa(L)` uniform in `L`" (L542-543); No such bound is given.
- "The two ingredients still needed are the error term of the second-order expansion, currently only measured, and a lower bound on `L - sum psi`, which is an averaging statement about `psi`" (L548-550).
- "Gears from 37 up need 18+ letters and are untested at this width." (L134).
- "What survives is Result 1, which is about mechanics rather than counting, and is new." (L167). Result 1 ("Large gears force nothing new") is not used again in this document.
- "Any proof therefore has to use the gears jointly rather than one at a time" (L218-219); "the bound is a genuinely **joint** property" (L273). No joint argument is given.
- "This is what makes the tight list of section 8 actionable: each of those cases is a finite, explicit inequality between products over the gear set" (L509-510). The cases L = 15, 21, 24 (and 39, 54) are verified from closed forms for y = 23 through 199 (L526-527); they are open here.
- "If only a fixed finite list of `j` is actually tight, the rest need nothing better than a crude bound with a factor of `1.13` of slack" (L311-312). The crude bound for "the rest" is not supplied.
- "The falsification test is whether the tight list keeps growing with `y`; the measurement above says it has not through `y = 29`." (L313-314). Picked up: ordering to y = 401 (L332-340).
- "The mean of `psi` is exactly 3" (L414) and "consistent with logarithmic growth" (L436): no proof and no later follow-up.
- The Status list says the tight list is "stable through `y = 23`" (L524) while section 8 reports y = 29, 31 (L295-296) and section 8a reports y = 71 to 401 (L334-337).
- Not picked up from docs/chain-conditions.md L109-112 ("the minimal-size law and the factorisation law apply to it - that is the natural next tool to bring to bear"): this document does not mention the chain-extending words.
