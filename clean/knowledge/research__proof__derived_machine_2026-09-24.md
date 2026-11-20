# research/proof/derived_machine_2026-09-24.md

## Objects

- 5.a1 Cases and constants (L25-28): "Case κ ∈ {1, 19}. (A, B, c, B') = (28, 30, 29, 30) for κ = 1, and (10, 12, 11, 10) for κ = 19. L_1 = {±1, ±11} mod 30 and L_19 = {±7, ±13} mod 30. 'Lattice' means all residues mod h; 'units' means the nonzero residues."
- 5.a2 Derived machine, J(x) and its legs (L36, L357-359): "J(x) = (x² + c)/30 is an integer on L_κ, and its legs are 30J − 1 = x² + A and 30J + 1 = x² + B"; points "Columns x ∈ L_κ (x² ≡ 1 or 19 mod 30); gear version: primes in L_κ"; "For prime x, J(x) = J_x (the missed copy c_x)".
- 5.a3 Struck classes E_h, counts e_h (L40, L360-361): "h | (x²+A)(x²+B) = 900J² − 1 iff x mod h ∈ E_h = {±r_A, ±r_B} = J⁻¹{±30⁻¹}"; lattice class count |E_h|, unit count e_h.
- 5.a4 Striker states (L96, L362): "inert, A-only, B-only or both, by ((−A/h), (−B/h))".
- 5.a5 Pair count N(D) and pair polynomials (L49, L367-368).
- 5.a6 Missed copy (L376, L180): "c_g = copy ⌈(g²+1)/30⌉"; derived "Column x = g".
- 5.a7 Acting, revealed (L363-364): original "g² ≤ 30j + 1", derived "h ≤ x"; revealed "No acting striker; for j ≥ 1, both legs prime".
- 5.a8 Derived period and range (L83, L365-366): "The derived period is q#, and the derived range is x ∈ (√(q − A), √(q# − B)]."
- 5.a9 Dormancy set and row split (L382-384): "D_h^c = {r unit : ρ² < h − B, or (ρ even and ρ² < 2h − B')}"; "units = E_h ⊔ D_h ⊔ F_h. The 0-child holds only the gear h."
- 5.a10 Live row and λ(g) (L385-386): "h is live on g iff 7 ≤ h < g, e_h^{c(g)} > 0, and g mod h ∉ D_h. λ(g) is the maximum live row"; "d0(g) is the least even d ≥ 2 with (d+1)² ≥ 2g + 1 − B'. h* = max{h prime ≤ g − d0 : h non-inert}."
- 5.a11 Esc, Pull (L124-126, L387, L390): "Esc(q) = Pull(q) ∩ units"; "|Pull(q)| = 4∏(h − e_h − [κ = 1, h = 7])".
- 5.a12 Capped set (L388): "Cap(P) = {g > P : λ(g) ≤ P}".
- 5.a13 Doomed class (L141): "C ∈ Esc(P) is doomed iff no escaping descendant at any level P' ≥ P meets Cap(P')."
- 5.a14 Entering identity and κ (L135-137, L277, L389): "4(g² + B') = (d² + B')((d+2)² + B')"; "κ = (d² + A')/h = h + m − 2g".
- 5.a15 Hand-off, X(g), σ (L395): "g → g' holds iff g' ≤ X(g) = isqrt((g² + A)# − 41) ... Here σ(y) = min{q prime : q# ≥ y}."
- 5.a16 Serving interval, chain, RANGE (L158-160, L396-397): "A copy with legs (p, p+2) serves exactly the q in [σ(p+2), p)"; "chain(S) ⇔ S is infinite, p_0 + 2 ≤ 210, and p_{k+1} + 2 ≤ p_k#"; "RANGE ⇔ p_0 + 2 ≤ 210 and p_{k+1} + 2 ≤ p_k# on all revealed copies".
- 5.a17 W(g), Δ_i, H*(g), G (L398-401): "chain(G) ⇔ G meets W(g) = (g, X(g)] for every g ∈ G"; "Δ_i = θ(g_i² + A_i) − ln(g_{i+1}² + B_{i+1})"; "H*(g) = max{H : H# ≤ X(g) − g}"; "G = {n : n lies in a level-(n−1) escape class}".
- 5.a18 Regions, shelf start, head copies (L173, L438): "The regions [J_g, sh(g'))"; "sh(g') = ⌈(g'² − 1)/30⌉"; "the case-1 head copies (h² − 1)/30, whose upper leg is h²".
- 5.a19 Families S_1, S_stretch, S_region, SQ_unit, SQ_all (L181, L402-405), used in the implication lattice.
- 5.a20 Witness and binding machine (L184, L191): "Witnesses (least revealed copy with lower leg > q)"; "the 72 binding machines".
- 5.a21 Cell, field, comb (L409-411): "Cell: (g, n) = copy J_g + n − 1"; "Field: C_h = {(x, y) : x² + 30(y−1) ≡ −A or −B}"; "Comb: teeth {λ_h(g), λ_h(g) − t_h} + hZ, with m_h = min(t_h, h − t_h) ≥ (h − 1)/15".
- 5.a22 Stretch length, p1, abut table (L426-438): "l = min(p1, L), with L = sh(g') − J_g"; abut table s by g mod 30; "p1 = (k·g − leg)/30".
- 5.a23 Covered-run tables D_all, D_sq (L245-255).
- 5.a24 Killers at distance d (L442-447): "K(d) = ⊔_{A'} {h ≥ 7 prime : h | d² + A', (h + d)² ≡ s_{A'} mod 5}"; "K°(d) = {h ∈ K(d) : h ∤ d}. K*(d): h + d prime"; "Mirror: leg = (g − d)(g + d + κ)"; "S(D): branches (i)/(ii) of E7"; "H(w) = max_{D≤w} S(D) < (w² + 58)²/4"; ALL-KILLED(W) (L278); F30, F10 (L271).
- 5.a25 Forced pair, r_Y(j), orbit F (L451-455, L330-334): "Forced: j'² ≡ j² mod M_{max(q, sh(j'))}"; "F = {x : 25x² ≡ n² mod M_X}, with n = 5j + e and X = sh(j)".
- 5.a26 Exposure, V1, V2 (L337-339, L513, L558): "V1 (the orbit statement)"; "Exposure (0,2) gives exactly the range statement".
- 5.a27 Overloaded symbols (N4, L634-639): λ is "λ_h(x), the field level-set function" in angle D and "λ(g), the top live row" in angle B; sh is "sh(g'), a gear's shelf start" in D and C and "sh(j), the top acting gear of a copy" in F.

## Laws, each with its status

- 5.b1 A1 (L36-39): J integer on L_κ, strictly increasing; "The images of the two cases are disjoint ... PROVED. [Asm: x ≤ 2·10⁵, 0 repeated J.]"
- 5.b2 A2 (L40-42): "|E_h| = 2 + (−A/h) + (−B/h). It equals the unit count e_h except at (7,1)". "[Checked h = 7..3000.]" "[Asm: h ≤ 2000, 0 failures ... E^(1) ∩ E^(19) = ∅ on units for h ≤ 2000.]"
- 5.b3 A3 Separation law (L43-48): "(v − u)(v + u) ≡ τ_v − τ_u mod h"; "{0, ±2} for a same-case pair and ... {±16, ±18, ±20} for a cross-case pair". "[Checked lattice h ≤ 3000, and gear pairs ≤ 5000 (54,622 same-case, 19,664 cross-case). The cross-case offset is exactly ±18.]"
- 5.b4 A4 Leg rule (L49-54): N(D) formula; "exact except at (7,1) with D = 0"; "On the lattice it is exact everywhere"; "[Checked 2,375,252 cases, h ≤ 3000.]"
- 5.b5 A5 Type coincidences (L55-62): only for h | 4(4A − 1)(4B + 1); gear-level sets "exactly {11, 37} in case 1 and {7, 13} in case 19, at any D". "[Checked residues h ≤ 3000 and gears ≤ 20000.]"
- 5.b6 A6 Bridging (L63-64): "Twin gears share leg strikers only from {11, 29, 31} ... or from {13, 23, 37}". "[Asm: all twin gears ≤ 10⁶ ...]" (same content as E9, L294-295).
- 5.b7 A7 Acting in the coordinate x (L65-68): "h acts on x iff h ≤ x, and h = x never strikes." "[Checked 266,665 columns up to 10⁶.]"
- 5.b8 A8 Symmetry (L69-75): stabiliser {x → ±x} "for every non-inert striker except (29,1)"; "No stabiliser contains a translation." "[Checked h ≤ 3000.]"
- 5.b9 A9 (L76): "±1 is a struck class exactly at {29, 31} in case 1 and {11, 13} in case 19. [Asm: h ≤ 3000.]"
- 5.b10 A10 Joint classes (repaired) (L77-82): "PROVED by CRT. [Checked 420 residue cases and 112 raw full-period cases.]"
- 5.b11 A11 Derived period and range (L83-85): "Each nonzero survivor class occurs once." No status word.
- 5.b12 A12 Lattice hand-off (L86-89): "The chain condition is x_{i+1}² + B ≤ (x_i² + A)#. Only the sufficient direction is proved."
- 5.b13 A13 (L90-93): "One acting striker can strike the missed copies of three consecutive same-case gears", first incidences listed. "[Asm: gears < 20000.]"
- 5.b15 B1 (L104-107): "D_h ∩ E_h = ∅, by a parity argument." "[Checked rows 7..3000; raw silence test h ≤ 400 (82,920 tests).]"
- 5.b16 B2 (L108-113): "Every striker of c_g is live, so no striker lies above λ(g). Hence c_g is revealed iff g mod 30∏_{7≤h≤λ(g)} h lies in Esc({7..λ(g)})"; "λ(g) = h* whenever h* > 2g/3; with B5(d) this covers every gear g ≥ 41." "[Checked full-definition λ for all 664,576 gears ≤ 10⁷.]" "Measured: min λ/g on [1000, 10⁷] is 0.9398 (at 1129); max (g − λ − d0) is 208 (at 1,469,893)."
- 5.b17 B3 (L114): "λ ≥ 7 for case-19 gears > 7, and λ ≥ 11 for case-1 gears > 11 ... PROVED."
- 5.b18 B4 (L115-116): "For every level-{7} escape class and every later non-inert row h, some prime gear g > h in the class is struck by h." "[Checked 360 pairs ...]"; infinitude "by Dirichlet, inherited from the brief".
- 5.b19 B5 repaired (L117-131): (a),(c) "for g ≥ 19, λ(g) ≤ g − d0(g) and d0 − 1 < g/3"; (d) "λ(g) > 2g/3 for every gear g ≥ 41. Hence Cap(P) ⊂ (P, max(37, 3P/2)] for every level P ≥ 7", proof pieces "the k = 1 lemma; full-definition λ for 41 ≤ g ≤ 10⁷; certified chains of non-inert primes ... on [6.6·10⁶, 1.26·10¹²]; and BMOR 2018 for g ≥ 1.2·10¹⁰"; (e) "at most one capped gear per class mod 30∏(7..P)"; (f) "Esc(q) = Pull(q) ∩ units"; "Proved span: P+ ≤ max Cap(P) ≤ max(37, 3P/2). The span ≈ √(2P)(1 + o(1)) is a measurement only."
- 5.b20 B6 (L132-134): "For g ∈ Cap(P) with g ≠ P+, P+ is silent on g, and g mod P+ = g − P+. [Checked P ≤ 10⁵.] [Asm: P ≤ 132,661, 0 strikes.]"
- 5.b21 B7 Entering law (L135-140): "Row λ(g) strikes c_g iff g − λ is an even root of x² ≡ −A' mod λ"; "Converse PROVED"; "[Checked ≤ 10⁷: 42 kills, 39 with κ = 2 ... and 3 with κ = 4 ...]".
- 5.b22 B8 (L141): doomed-class iff; "This iff stands."
- 5.b23 B9 (L142-145): "Every escape class at levels 7, 11, 13, 17 and 19, in both cases, holds a gear g > level whose c_g is revealed." Class counts listed; "The largest witness is 42,561,936,551."
Angle C:
- 5.b24 C1 (H1) (L149-157): four-way equivalence "(PROVED)"; "X is non-decreasing along the gears"; strict increase "PROVED when g is revealed; it is measured for g'² + A' ≤ 3·10⁸".
- 5.b25 C2 (H2) (L158-162): "RANGE ⇔ chain(T). PROVED. Measured for j ≤ 10⁷: |T| = 388,397, chain(T) holds, and the tightest ratio is 29/7 (at 29 → 59)."
- 5.b26 C3 (H3) (L163): "chain is upward-closed."
- 5.b27 C4 (H4) (L164-170): "If a hand-off is strong (g_{i+2} ≤ p_{i+1}), then Δ_{i+1} > Δ_i ... PROVED. Measured below 10⁷: 6,548 revealed gears and 6,547 hand-offs; all hold and all are strong."
- 5.b28 C5 (H5) (L171-172): "For every integer n ≥ 2, n ∈ G iff n lies in a level-(n−1) escape class. PROVED."
- 5.b29 C6 (H6) (L173-179): "The regions [J_g, sh(g')) do not overlap. They tile every j ≥ 2 except the case-1 head copies"; "chain(S_region) ⇔ RANGE"; tallies for j ≤ 10⁷.
- 5.b30 C7 (H7) (L180-183): "The gears acting on c_m = copy ⌈(m² + 1)/30⌉ are exactly the primes 7..m, for every m ≥ 0 except m = 6 and m = 10. PROVED. Forward arrows PROVED, with family bound m ≥ 7: chain(G) ⇒ chain(SQ_unit) ⇒ chain(SQ_all) ⇒ RANGE."
- 5.b31 C8 (H8 i) (L184-191): witness list; "Of the 72 binding machines, the witness is a missed copy only at q = 59 and q = 149. [Asm: q < 200.]"
- 5.b32 C9 (H8 ii) (L192-195): "measured for j ≤ 10⁷": chain(T − S_1), chain(T − stretch copies), chain(T − SQ) hold.
- 5.b33 C10 (H8 iii) (L196-197): "reduction (PARTIAL). RANGE ⇒ chain(G) is exactly chain(S_region) ⇒ chain(S_1). Position lemma PROVED". Angle D:
- 5.b34 D1 Field (L201-209): "|C_h| = 2(h − 1)", row distribution, "[Checked h ≤ 211 raw.]"
- 5.b35 D2 Comb (L210-215): "Gaps alternate m_h and h − m_h. Three consecutive teeth span exactly h. Two teeth are D apart iff h | D(225D² − 1). There is at most 1 tooth per m_h consecutive cells and at most 2 per h cells. [Checked gears ≤ 12000: 7,558,134 strikes.]"
- 5.b36 D3 (L216-219): "Per striker, the tooth count lies between 2⌊l/h⌋ and 2⌈l/h⌉."
- 5.b37 D4 (L220): "Two strikers cover three consecutive cells only if 7 takes an adjacent pair or 29/31 takes the end cells ... No striker takes all three cells. PROVED."
- 5.b38 D5 Depth caps (L221-226): "W = ρ² + L + 30(n−1) = mh"; silence floors; "The top band h = g − d is silent." No status word.
- 5.b39 D6 Fold (L227-235): "A stretch is covered iff it is comb-covered iff it contains no twin copy"; abut rule; "[Checked all 5,761,452 gears ≤ 99,999,989.]"
- 5.b41 D8 (L239-241): "Fixed finite striker sets (PROVED). No fixed finite set S of strikers forces a revealed cell at fixed depth." "The construction ran to N = 10 over all 5760 classes. The K gears being consecutive rests on Shiu."
- 5.b42 D9 (L242-244): "The fully covered stretches among gears 7..99,999,989 are exactly 17, 29, 37, 41 and 149 (l = 2, 1, 7, 5, 9). The only consecutive covered pair is {37, 41}, and there is no run of three."
- 5.b43 D10 (L245-256): covered-run tables for H = 7..y, y = 13..29; "In each case D_sq for the next gear's case is ≥ that gear's l: 4 ≥ 2, 6 ≥ 5, 10 ≥ 10, 14 ≥ 1, 22 ≥ 13."
Angle E:
- 5.b44 E1 (L260-265): "h kills c_{h+d} iff h ∈ K(d)"; "This restates A4.2. [Asm: 32,230 kills with g ≤ 10⁵, all in K(g − h).]"
- 5.b45 E2 (L266-269): "max K(d) ≤ (d² + 30)/2 ... This restates A4.2."
- 5.b46 E3 Distance law (L270-276): "(d+1)² ≥ 2g − 29 in case 1 and ≥ 2g − 9 in case 19 ... No killer lies in (g + 1 − √(2g − 29), g) ... This restates A4.5/A4.6. [Asm: kills with g ≤ 10⁵, 0 violations.]"
- 5.b47 E4 (L277): "κ = (d² + A')/h = h + m − 2g ... This restates A4.4."
- 5.b48 E5 (L278): "ALL-KILLED(W) iff every g ∈ W has a composite leg. The proof step is repaired".
- 5.b49 E6 repaired (L279-283): "K°(d) ∩ K°(d + D) ⊆ S(D)"; "[Checked 7,701,120 cases.]"
- 5.b50 E7 repaired (L284-288): two-branch criterion for a shared prime; "[Checked 14,923,808 residue cases.]"
- 5.b51 E8 Sharing law (L289-293): "Every shared prime factor ≥ 7 of the legs of two gears D apart lies in S(D)"; "Privacy: a prime above H(w) divides a leg of at most one gear in any window of width w"; "[Checked consecutive gear pairs ≤ 10⁷: 206,715 shared primes, 0 outside S(D).]"
- 5.b52 E9 (L294-295): twin gears' shared killers; "7 never occurs. [Asm: twin gears ≤ 10⁶.]"
- 5.b53 E10 H values (L296-310): table H(2) = 37 up to H(154) = 140,873,041.
- 5.b54 E11 (L311): "Gears ≡ 301 mod 330 are case 1 with 11 | g² + 28. By Shiu there are arbitrarily long runs of consecutive gears whose missed copies are all killed."
- 5.b55 E12 (L312): "The hand-off equivalence is restated ... with intervals (g_i, G_i]. This is LOCATING."
- 5.b56 E13 (L313): "Table A4.2 is K*(d), not K(d)."
Angle F:
- 5.b57 F1 Tie identities (L317-321): "(30x−1)(30x+1) − (30y−1)(30y+1) = 900(x² − y²)"; "(30x−1)(30x+1) − (6n−1)(6n+1) = 36(25x² − n²)". "[Asm: identities checked.]"
- 5.b59 F3 (L323-324): "Forced pairs never go upward: forced ⇒ j' < j. PROVED."
- 5.b60 F4 Preservation (L325): "On a forced pair, REV(j) ⇒ REV(j'). [Checked q = 7..23: 0 violations.]" Measured.
- 5.b61 F5 Criterion (L326): "A pair is forced iff P(q, sh(j')] | ab".
- 5.b62 F6 Reach (L327-329): "P(q, sh(j')] ≤ ab < M_q. A source with j² < M_q has no forced target. There is at most one forced target per shelf and one in the window."
- 5.b63 F7 Orbit repaired (L330-336): "|F| = 2^(k − w)"; "The machine orbit is one of these orbits, and is all of F iff X = q."
- 5.b64 F8 Measurement (L337): "Every window exposure has a revealed orbit copy in the range for q ∈ [7, 61]; this is exact. For q = 67..113 the witnesses are BPSW-probable."
- 5.b65 F9 (L338): "Exposures (0,2), (0,3) and (1,2) have M = 1. Exposure (0,2) gives exactly the range statement."
- 5.b66 F10 (L339): "The orbit statement is equivalent to the fibre chain from q_e = max(7, sh(j)), with 30y⁺ + 1 ≤ (30y − 1)#. This is an equivalence, not a claim."
- 5.b67 F11 (L340-343): the nine exposure-to-own-fibre forced ties; "The list is complete for j ≤ 300, and every target is revealed. Tied pairs lie only on copies {1, 2, 5, 6, 8, 9, 14, 27}. Transfers land on {1, 2, 5, 6, 8, 9}; the last is at q = 263."
- 5.b68 F12 (L344-347): "(a) For j ≥ 12, every fibre copy lies above its column: 5x > n. (b) An untied acting gear lies in (X, sh(x)]."
Other:
- 5.b69 Implication lattice (L403-405): "forward arrows only": "chain(S_1) = chain(G) ⇒ chain(S_{≤N}), chain(S_stretch) ⇒ chain(S_region) ⇔ RANGE; chain(S_1) ⇒ chain(SQ_unit) ⇒ chain(SQ_all) ⇒ RANGE." N3 (L628-633): "This record counts only the forward arrows as proved."

## Regularities whose mechanism is open

- 5.c1 (L142-145) B9: every escape class at levels 7..19 in both cases holds a gear whose c_g is revealed (class counts up to 362880+114688); mechanism: open; level 23 "not run" (L570).
- 5.c2 (L161, L165) chain(T) holds for j ≤ 10⁷ with tightest ratio 29/7; "6,547 hand-offs; all hold and all are strong."
- 5.c3 (L242-244, L176) The fully covered stretches among gears to 99,999,989 "are exactly 17, 29, 37, 41 and 149"; "there is no run of three". Open question at L545-547.
- 5.c4 (L256) "In each case D_sq for the next gear's case is ≥ that gear's l: 4 ≥ 2, 6 ≥ 5, 10 ≥ 10, 14 ≥ 1, 22 ≥ 13." Five cases, 0 exceptions; open question at L546.
- 5.c5 (L139, L533) Entering kills: "42 kills, 39 with κ = 2 ... and 3 with κ = 4: 23→31 (leg 28), 67→83 (leg 12), 199→227 (leg 12)"; "Only g = 31, 83 and 227 occur up to 10⁷."
- 5.c6 (L131) "The span ≈ √(2P)(1 + o(1)) is a measurement only. Decade maxima of (maxCap − P)/√(2P) are 2.387, 2.018, 1.709, 1.378, 1.223, 1.122".
- 5.c7 (L113) "min λ/g on [1000, 10⁷] is 0.9398 (at 1129); max (g − λ − d0) is 208 (at 1,469,893)."
- 5.c8 (L325) F4: "On a forced pair, REV(j) ⇒ REV(j'). [Checked q = 7..23: 0 violations.]" No proof or mechanism is stated.
- 5.c9 (L337) F8: every window exposure has a revealed orbit copy in the range for q ∈ [7, 61] (exact) and q = 67..113 (BPSW-probable); V1 "open" (L558).
- 5.c10 (L341-343) F11: nine forced ties, "every target is revealed"; tied pairs only on copies {1, 2, 5, 6, 8, 9, 14, 27}; transfers "the last is at q = 263".
- 5.c11 (L191) "Of the 72 binding machines, the witness is a missed copy only at q = 59 and q = 149."
- 5.c12 (L177) "l ≥ 3 for g ∈ [31, 20000]."
- 5.c13 (L273-274) "F30 up to 10⁶: d = 2, 26, 362, 392, 752, 1166. F10 up to 10⁶: 11 instances, all with d ≡ 4 or 24 mod 30."
- 5.c14 (L193-195) chain(T − S_1), chain(T − stretch copies), chain(T − SQ), chain(T − (S_1 ∪ stretch ∪ SQ)) all hold for j ≤ 10⁷.
- 5.c15 (L513-517, L562) V2's failure at q = 19, n = 33: "All 16 copies are in the range and none is revealed"; open item "A structural reason for the q = 19 V2 failure."
- 5.c16 (L525) Bridging at distance D ≥ 4: "the observed sets up to 2·10⁵ are proper subsets" of the predicted ones.
- 5.c17 (L166-168) "Δ_0 = 43.9908. First five budgets: 10.238%, 3.949%, 5.388%, 0.146%, 0.117%. Maximum ratio 79/13. Maximum gap 14,160".

## Construction arguments

- 5.g1 (L38) "The images of the two cases are disjoint, because (y − x)(y + x) = 18 has no factorisation into two factors of equal parity. PROVED." Complete.
- 5.g2 (L65-66) "For prime h ≥ 7 and lattice x ≥ 7, h acts on x iff h ≤ x, and h = x never strikes. This is exactly h² ≤ 30J(x) + 1. Any statement about acting and striking on columns x is a statement about copies J(x)."
- 5.g3 (L97-100) Window thresholds: "D is even; a fold needs h ≤ (D² + 4B)/4; a cross needs h ≤ quartic/4; three struck columns contain a same-leg pair."
- 5.g4 (L108-109) "Every striker of c_g is live, so no striker lies above λ(g). Hence c_g is revealed iff g mod 30∏_{7≤h≤λ(g)} h lies in Esc({7..λ(g)})."
- 5.g5 (L120-121) "λ(g) > 2g/3 for every gear g ≥ 41. Hence Cap(P) ⊂ (P, max(37, 3P/2)] for every level P ≥ 7".
- 5.g6 (L123, L129) "(e): there is at most one capped gear per class mod 30∏(7..P)"; "Range clause: g ∈ Cap(q) implies q < g² + A and g² + B ≤ q#." Stand; filed as locating at L588-590.
- 5.g7 (L135-138) Entering law: "g² + B' = h·((d+2)² + B')/2, from 4(g² + B') = (d² + B')((d+2)² + B'). Converse PROVED".
- 5.g8 (L158-160) "A copy with legs (p, p+2) serves exactly the q in [σ(p+2), p) ... RANGE ⇔ chain(T). PROVED."
- 5.g9 (L164) "If a hand-off is strong (g_{i+2} ≤ p_{i+1}), then Δ_{i+1} > Δ_i ... PROVED."
- 5.g10 (L180-181) "The gears acting on c_m ... are exactly the primes 7..m ... Forward arrows PROVED ...: chain(G) ⇒ chain(SQ_unit) ⇒ chain(SQ_all) ⇒ RANGE."
- 5.g11 (L173-175) "The regions [J_g, sh(g')) do not overlap. They tile every j ≥ 2 except the case-1 head copies ... Every revealed j ≥ 2 lies in the region of its top acting gear ... chain(S_region) ⇔ RANGE."
- 5.g12 (L210-216) Comb: "Gaps alternate m_h and h − m_h. Three consecutive teeth span exactly h ... at most 1 tooth per m_h consecutive cells and at most 2 per h cells"; "the tooth count lies between 2⌊l/h⌋ and 2⌈l/h⌉". Stand as checked.
- 5.g13 (L220) "Two strikers cover three consecutive cells only if 7 takes an adjacent pair or 29/31 takes the end cells; otherwise three distinct strikers are needed. No striker takes all three cells. PROVED."
- 5.g14 (L224-226) "Silence floors: h − B for every k, and 2h − B'_n when k is odd ... The top band h = g − d is silent."
- 5.g15 (L229) "A stretch is covered iff it is comb-covered iff it contains no twin copy."
- 5.g16 (L236-241) "No fixed finite set S of strikers forces a revealed cell at fixed depth. For any unit class a mod P_S = 30∏S, and any N and K, there are K consecutive gears ≡ a with l ≥ N and every cell n ≤ N struck by a prime below the gear."
- 5.g17 (L270-272) "No killer lies in (g + 1 − √(2g − 29), g)." Filed at L609 as a restatement of A4.5/A4.6.
- 5.g18 (L289-292) "Privacy: a prime above H(w) divides a leg of at most one gear in any window of width w."
- 5.g19 (L311) "Gears ≡ 301 mod 330 are case 1 with 11 | g² + 28. By Shiu there are arbitrarily long runs of consecutive gears whose missed copies are all killed."
- 5.g20 (L323, L327-329) "Forced pairs never go upward: forced ⇒ j' < j. PROVED."; "A source with j² < M_q has no forced target. There is at most one forced target per shelf and one in the window." Filed as locating (L613).
- 5.g21 (L330-336) "Over machine q, F splits into ∏_{X<g≤q}(g+1)/2 orbits, of which ∏_{X<g≤q}(g−1)/2 are survivor orbits. The machine orbit is one of these orbits, and is all of F iff X = q."
- 5.g22 (L339) "The orbit statement is equivalent to the fibre chain from q_e = max(7, sh(j)), with 30y⁺ + 1 ≤ (30y − 1)#." Stopped in the same line: "This is an equivalence, not a claim."
---

## The owner's words

None quoted. The document refers to "the brief" (L42 "The e-table for 7..61 matches the brief"; L86 "restatement of the brief"; L115 "by Dirichlet, inherited from the brief"; L377 "Hand-off (brief)"; L510 "The brief's K(8) is {19, 23}, while table A4.2 has {23}") without quoting an instruction, idea or prediction of the human. Section 6's heading "Locating and counting residue in what stands" (L578) applies a sorting rule whose source is not stated in this document.

## Open leads

Section 4, "Open (open questions)" (L522-562):
- 5.f1 (L525) "Does each predicted bridging striker occur on some gear pair at distance D? For D ≥ 4, the observed sets up to 2·10⁵ are proper subsets."
- 5.f2 (L526) "Which rational residues u/v are open under every striker? This is an S-unit search on (u² + Av²)(u² + Bv²), not run."
- 5.f3 (L527) "The converse direction of the lattice chain. Do revealed composite columns shorten any hand-off? Not measured."
- 5.f4 (L528) "A derived counterpart of the lap-machine centre." (Also L358: "No derived lap-machine centre was built".)
- 5.f5 (L529) "The distribution of fold half-separations."
- 5.f6 (L530) "Consequences (1)–(3) of item (9): their text is not on disk."
- 5.f7 (L533) "Are the κ = 4 entering kills finite? Only g = 31, 83 and 227 occur up to 10⁷."
- 5.f8 (L534) "Is Cap(q) ∩ Esc(q) = ∅ at infinitely many q?"
- 5.f9 (L535) "Is any escape class doomed? No structural statement decides it."
- 5.f10 (L538) "RANGE ⇒ chain(G), equivalently chain(S_region) ⇒ chain(S_1)."
- 5.f11 (L539) "The reverse arrows chain(S_region) ⇒ chain(S_stretch) ⇒ chain(S_1), and chain(SQ) ⇒ chain(G)."
- 5.f12 (L540) "A property weaker than the hand-off that still implies it."
- 5.f13 (L541) "Strict increase of X at every consecutive gear pair."
- 5.f14 (L542, L170) "A primality certificate for g* and its 71-digit legs"; "g* itself is BPSW-probable only".
- 5.f15 (L545) "Full covering of three or more consecutive gears beyond 10⁸."
- 5.f16 (L546) "Is D_sq(primes < g) ≥ l(g) for all g > 31?"
- 5.f17 (L547) "Are only finitely many stretches fully covered?"
- 5.f18 (L548) "A version of D8 with N growing with g."
- 5.f19 (L549) "The whole-stretch S-free variant."
- 5.f20 (L552) "ALL-KILLED on the intervals (g_i, G_i]."
- 5.f21 (L553) "Is K(d) empty for infinitely many d?"
- 5.f22 (L554) "Are F30 and F10 infinite?"
- 5.f23 (L555) "Is each realizable member of S(D) realized infinitely often? For example, 21841 (D = 16) and 128521 (D = 26) are not realized below 10⁶."
- 5.f24 (L558) "V1 (the orbit statement): open."
- 5.f25 (L559) "V2 beyond q = 113."
- 5.f26 (L560) "Control of the untied gears (X, sh(x)]."
- 5.f27 (L561) "Fibre chains other than via the range statement."
- 5.f28 (L562) "A structural reason for the q = 19 V2 failure."
Section 5, computations not finished or not run (L566-574):
- 5.f29 (L569) "all-pairs forced enumeration for q ≥ 29 was not run; M_29 is too large for the array method. Above-window pairs were checked only for q = 11..53. The V1 witnesses for q ≥ 67 are BPSW-probable and were not rerun."
- 5.f30 (L570) "level-23 witnesses were not run. That is 8,825,600 classes, estimated at about 60 CPU-minutes".
- 5.f31 (L571) "the S-unit search and the gear-level bridging converse were not run."
- 5.f32 (L572) "D_sq at y = 31 was not computed (the period exceeds 6·10⁹). Consecutiveness in D8 cannot be computed at those moduli."
Input gaps noted by the assembler:
- 5.f33 (L94, L471, L642) "Their numbered texts are not in the assembly input" (items (4), (7), (10), (11)); "(17). The statement text is not in the input."
- 5.f34 (N3, L628-633) "H7's adjudicated text closes a cycle, '… ⇒ RANGE ⇒ chain(G)', citing the hand-off equivalence", while three other places record RANGE ⇒ chain(G) as open; "This record counts only the forward arrows as proved."
- 5.f35 (L11) The six assembly scripts are in a Temp scratchpad directory, not under the repository.
