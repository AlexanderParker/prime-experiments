# research/proof/rule_register_2026-09-20.md

## Objects

1. The register form (l.9): "Form: RULE | SCOPE | STATUS | KIND | SOURCE. Count-based lines are
   flagged."
2. The range of machine q (l.11-12, manager's reading): "the range of machine q, from q to q#, is
   the window of the machine whose gears run to sqrt(6 q#)".
3. Turn (A1, l.26): "from k0 open under set S (period P), gear q strikes exactly the two turns
   t = (±u_q − k0)P^{-1} mod q".
4. The two slips (A2, l.27; C35, l.305): "cycle slip |P_S − P_T| realigns only at P_S·P_T (2·3 vs
   5·7 slips 29); machine slip P_S mod q is what governs blocking"; "Cycle slip (difference of two
   gear-set products) ...; machine slip (period mod a new gear)".
5. Laps (A5, l.30): "adding q' is q' copies of the old pattern each thinned at a different phase".
6. Kill spacings `{a, b}` (A9, l.34): "{a,b} = {2u', q'−2u'}, a+b=q'".
7. The all-gear threat set (A13-A14, l.38-39): "the slots threatened by every gear at once are
   6^{-1}·{X : X² ≡ 1 mod P}, the 2^n sign lifts"; "one coset".
8. Crossed threats and the crossed cloud (A15-A17, l.40-42): "an n-gear machine = one composite
   gear ... + a crossed cloud of 2^n − 2 mixed lifts, mirror-paired".
9. The class tree (A66, l.91): "adding q splits each node into q children, exactly 2 killed at
   closed-form slip positions; never extinct".
10. Shield, killers, misses (A75, l.103): "per lap exactly one shield (q | k), two killers
    (k ≡ ±6^{-1}), q−3 misses".
11. Arcs (A76, l.104; D l.413): "a long arc q−2u−1 ≈ 2q/3 and a short arc 2u−1 ≈ q/3 centred
    exactly on the shield".
12. Root block / root event (A46, l.71; A87, l.115): "unique root (one least prime factor per
    blocked slot, all other hits redundant); first root block is q²".
13. Fragile slots (A48, l.73): "slots ... [with] exactly one exposure-ending".
14. Forcing channels (A88, l.116): "gear q cannot bite whenever q | 6k+c for any c ≢ ±1 mod q".
15. Generating polynomial (A90, l.121): "p(x) = prod(q−2+2x)".
16. Collision count `c(g,h;L)` (B l.145): "c(g,h;L+gh)=c(g,h;L)+4".
17. Phase zero / saturation (B l.153; D l.394): "all phases zero <=> struck set a union of ideals
    <=> open set closed under divisors and under multiplication by numbers coprime to G".
18. Openings as blocks (B l.156): "an opening of L>=2 pairs is a maximal block of L+2 open
    integers".
19. Twisted copies (B l.159): "the top machine is 2(pi(Z)−pi(q)) coherent twisted copies of the
    bottom one".
20. Home columns / placement (B l.160).
21. Squared phase (B l.164): "adding g places every lower gear h's field in (g²,g'²) at the SQUARED
    phase (g mod h)²".
22. Failing vectors (B l.165): "a phase vector fails iff it sits just before a struck wheel run of
    length >= L".
23. Bands and caustics (B l.167): "first strike at e=sh−r² - a parabola per band with apex at
    h=g/q".
24. Gear field (B l.170): "gear g's field is g·(survivors of {5..g−1}), period g·prod h".
25. Field ids (B l.174-176): "higher:g", "higher1:g", "products:j", "squares", "largest-factor
    fields".
26. Dilates `F_j` (B l.172, l.236): "F_{j−1} = (F_j ∩ 5S)/5".
27. CRT glue, shadow, move (B l.177-180): "a two-colouring of the whole gear set with bases x_0+1 /
    x_0+1+v"; "exactly two single-sided offsets, h±v".
28. Half-column and fibre (B l.187): "exactly three distances have half-column c - 2c, 4c−1,
    4c+1".
29. Uncoupled distances (B l.188).
30. Letter gap `a_L`, forced gear, spare gear, sole striker (B l.192-196).
31. Fibres, head, freeze (B l.202-205).
32. Families `A_y`, `B_y`, `O_y` (B l.209-211): "O_y contains every twin of the window and has
    |O_y|/W = prod(1−2/g) exactly".
33. Square-built machine, band, cycle (B l.212-216, l.248).
35. The bar (B l.235; C45, l.315; D l.415): "|Bar(g)| = (g+1−χ(2)−χ(−2))/4".
36. Descent teeth on the t-line; the primorial spiral's landing `E` (C32-C34, l.302-304).
37. Junction (C36, l.306; A61, l.86).
38. Prefix `[1,W(q)]`, twin column `d_0`, square column `W` (C31, l.298).
39. Letters PAD/UP/DOWN, legal words, `J_max`, `A_kill`, `PSORD` (D l.338-341).
40. `Q*_J`, `Φ = B_{L+1}`, remainder `R`, `B_k`, `D_k(M)` (D l.342-350).
42. `A(K)` (D l.368): "A(K) = 2,5,7,16,22,28,37,45,68,88,101,115 at K=1..12".
43. Shift vector, kill distance `d(p)` (D l.370-371).
44. Valve family label, air, onset, port, inventory (D l.390-393): "every open pair of the quiet
    zone carries a label (s,s') with gcd | 2 ... one valve per family".
45. The descent / turn `m` (D l.396): "turn m of Q is the top slice of the window of the machine
    {5..y_m}, y_m = sqrt((m+1)Q)".
46. Frontier constant `c` (D l.397-398).
47. Mirror axes, flips, walk of flips (D l.401); the carry wall (D l.402); landings (D l.403-404).
49. D3 nesting `R_g` (D l.409): "the struck set is the disjoint union over gears of g·R_g".

## Laws, each with its status

### Lane A (numbered 1-103; pattern unless marked count)
1. A1 (l.26) Turn law - "PROVED paper, brute-forced all sub-machines <=3 gears from 5..29, 0
   mismatches".
2. A2 (l.27) Two slips - PROVED paper.
3. A3 (l.28) Slip covers - PROVED paper.
4. A4 (l.29) CRT composition - "PROVED paper + verified".
5. A5 (l.30) Merge/lap law - "PROVED paper, full gap histograms matched, 4 extensions".
6. A6 (l.31) Chain condition - "PROVED paper, exact 15 cases; necessity KERNEL
   (MergeLaw.interior_gap_mod)".
7. A7 (l.32) Deletion spacing - "PROVED paper, tight at q=13,19".
8. A8 (l.33) Saturation - "PROVED paper, 48 pairs, 0 violations".
9. A9 (l.34) Two-teeth kill spacing T1-T4 - "PROVED kernel (TwoTeeth.*); value law MEASURED full
   joint periods 11->13...29->31".
10. A10 (l.35) Alignment law - "MEASURED, 103 sets incl. 5-6 gears, 0 failures".
11. A11 (l.36) Shortest run 1; two consecutive exposed slots - "MEASURED / PROVED".
12. A12 (l.37) k-fold validity - "PROVED + MEASURED".
13. A13 (l.38) Square roots of unity - "PROVED paper, verified n=1..4".
14. A14 (l.39) the threat set is a group - "MEASURED, 8,985 checks, 0 disagreements".
15. A15 (l.40) Crossed threats = slip inverse - "PROVED paper, all 28 pairs to 29, 0 failures".
16. A16 (l.41) Pair coincidence taxonomy - "PROVED paper, 66 pairs".
17. A17 (l.42) Accumulation model - "verified to n=3".
18. A18 (l.43) Lap-phase transfer - "PROVED paper, validated r=1 (5 steps), r=2".
19. A19 (l.44) Deletion ladder - "PROVED paper, 32 (M,j) pairs".
20. A20 (l.45) Q*_J word-legal criterion - "PROVED paper, exact 8 steps 11->13...37->41".
21. A21 (l.46) Phase saturation - PROVED paper.
22. A22 (l.47) Tooth-sharing pinning - "PROVED paper, 60/60 pairs p<2000".
23. A23 (l.48) Mirror/affine group - "PROVED paper + KERNEL pieces, exhaustive at m11/m13".
24. A24 (l.49) Antipode law - "PROVED kernel (antipode_exposed11/29)".
25. A25 (l.50) Reversal law - "PROVED paper, dictionaries m23-m37 exactly reverse-closed".
26. A26 (l.51) Feedback loop / square-root tower - "PROVED paper, exact y=11..1009".
27. A27 (l.52) Bounded-depth blindness - "PROVED paper, constructions z=13..997".
29. A29 (l.54) Gear/cofactor duality - MEASURED.
30. A30 (l.55) Counts are phase-blind - PROVED paper.
31. A31 (l.56) Phase is complete - PROVED paper.
32. A32 (l.57) Sub-machine phase floor is weak - MEASURED.
34. A34 (l.59) Stride = mex of the union of tooth schedules - "PROVED paper + script".
35. A35 (l.60) Span law - PROVED paper.
36. A36 (l.61) Maximal-chain anatomy - "MEASURED full period".
38. A38 (l.63) Maximal gaps are strongly isolated - "MEASURED y=19..29".
39. A39 (l.64) No design freedom (CRT collapse) - "PROVED paper, ratio 1.000 at y=7..29".
40. A40 (l.65) Free covering symmetries are translation + reversal - "PROVED, all eleven y=5..41
    recomputed".
41. A41 (l.66) Factorised spectrum + no truncation - "PROVED + MEASURED".
43. A43 (l.68) Independence / E_q = 0; lockstep - PROVED kernel.
44. A44 (l.69) Class-count floor + periodicity + nesting (L6, L9, L10) - "PROVED kernel / paper".
45. A45 (l.70) External impotence (L4) - PROVED paper.
46. A46 (l.71) Root law in the window - "PROVED + MEASURED" ("4,327 events, 4,327 root, 0
    redundant").
47. A47 (l.72) Which gears can bite - "PROVED + MEASURED".
48. A48 (l.73) Fragile slots - MEASURED ("55 of 1,024 slots").
50. A50 (l.75) Gear-restriction dichotomy - PROVED paper.
51. A51 (l.76) Stack non-containment X5, exhaust cap X6 - "PROVED kernel (proofs/MachineStack.lean,
    48 decls, 0 sorries)"; kind "pattern (X6 KNOWN)".
52. A52 (l.77) Record parity law W17/W90 - "PROVED kernel (parity_law)".
53. A53 (l.78) Collision law W29 - "KERNEL + MEASURED 11/11".
54. A54 (l.79) Domino form W3/W4 - PROVED kernel.
55. A55 (l.80) Loaded record rule W88 - "PROVED kernel both directions, 6,659 sets, 0 mismatches".
56. A56 (l.81) Half-turn W101 - "PROVED (CRT) + 19,896 phase vectors".
57. A57 (l.82) Mex walk W39/W66 - "PROVED kernel (IsLeast) + 1.4M positions".
58. A58 (l.83) Anchor rescaling W72 - "PROVED + 30/30 exact".
59. A59 (l.84) Smooth zone W55 - "PROVED kernel (smooth_zone)"; kind "pattern - KNOWN
    (Størmer/Lehmer)".
60. A60 (l.85) Quiet-zone families W79 - "PROVED + 5.4M pairs".
61. A61 (l.86) Junction theorem - EXACT.
62. A62 (l.87) Walk-tooth frame - "PROVED + 832,915 checks, 0 mismatches".
63. A63 (l.88) Square phase vector; QR bar - "PROVED + 493,101,490 checks, 0 disagreements".
64. A64 (l.89) Island witness / reachability - "EXACT, 0 exceptions in 17,748 primes to 200,000".
65. A65 (l.90) Corridor resonance - "MEASURED m17-m31 full period".
66. A66 (l.91) Class tree - PROVED paper.
67. A67 (l.92) Event horizon + layer law - "PROVED + y=13..79 / 9 layers".
68. A68 (l.93) Composite root law - "verified (13-window)".
69. A69 (l.94) Anchor chain law L1-L3 - "PROVED kernel (chain_law, neighbour_of_hit,
    phase_bijective)".
70. A70 (l.95) Phase-vector reordering - PROVED paper; kind "pattern - DEFLATED: the count is blind
    to F".
71. A71 (l.96) Combining more small gears filters out the cheapest candidates - "MEASURED
    k=10^9..10^11".
72. A72 (l.97) Extremal coverings have no pattern across y - "MEASURED y=17..31".
73. A73 (l.101) ±1 walk - "PROVED paper, all sub-machines <=4 gears from 5..59".
74. A74 (l.102) Frame correction - "PROVED + 3,335 comparisons, 0 disagreements".
75. A75 (l.103) Tooth budget - PROVED paper.
76. A76 (l.104) Arcs - "PROVED, 0 failures to 20,000".
77. A77 (l.105) Self-blocking - "PROVED, 0 failures to q=2000".
78. A78 (l.106) u_q = k iff q is 6k±1 - "MEASURED every gear to 60".
79. A79 (l.107) Slot 0 always exposed - PROVED paper.
80. A80 (l.108) Forward schedule closed form - "PROVED + MEASURED (60 of 179,643 gears constrain at
    W=16)".
81. A81 (l.109) One-kill lemma - "PROVED, brute-forced L=5..40, gears to 400".
82. A82 (l.110) Minimal size law - "PROVED, exhaustive to q=19, construction for all 45 odd primes
    <200".
83. A83 (l.111) Factorisation law - "PROVED, 0 exceptions".
84. A84 (l.112) Gear 3 / gear 5 laws - PROVED paper.
85. A85 (l.113) Per-gear usefulness threshold - "PROVED + 4,525 (q,L), 0 exceptions".
86. A86 (l.114) Shield law in one line - "PROVED / MEASURED 8,985 checks".
87. A87 (l.115) L2/L3/L5 - PROVED paper.
88. A88 (l.116) Forcing channels - "PROVED + widened family verified to k=300,000".
89. A89 (l.120) Survivors per period prod(q−2) - PROVED kernel - count.
90. A90 (l.121) Generating polynomial - "MEASURED, 67 sets, 0 failures" - count.
91. A91 (l.122) F_k(y) table; F_k <= (y²−y)/6 "with ratio 0.31-0.71, flat" - "MEASURED exact to
    y=43" - count.
94. A94 (l.125) Overlap counting - "PROVED + MEASURED" - count.
95. A95 (l.126) Hazard - "PROVED (L=1,2,3) / MEASURED to y=100003" - count.
97. A97 (l.128) Window identity survivors(y,K) = T(6K+1) − T(y) - "MEASURED y=11..1009" - count.
98. A98 (l.129) Forcing budget - "PROVED + MEASURED" - count.
99. A99 (l.130) Spectral L1 ≈ 2.06 per gear - MEASURED - count.
100. A100 (l.131) Band attribution - "MEASURED to 6e6" - count.
101. A101 (l.132) Suppression law, renewal ladder, paired-Holt recursion, depth-sum identity, gap
     census, j2 bounds, twin percentile; "literal-cap <=6, L_bare <= PSORD(q' mod 210) <= 5,
     L <= 2F(M+q')/q' + 1" - "MEASURED / PROVED / KERNEL" - count.
102. A102 (l.133) Conditional density 2C2 = 1.3203 - MEASURED - count.
103. A103 (l.134) First survivor above y at most 169 above y across 5 <= y <= 3163 - MEASURED -
     count.
### Lane B (bullets, cited by line; section A sets/slip/phase l.144-221, B single gear l.225-239, C count flagged l.243-258)
104. l.144 One-orbit reduction - PROVED paper.
105. l.145 Collision period law `c(g,h;L+gh)=c(g,h;L)+4` - "PROVED paper; 248,334 real + 67,400
     random instances, 0 exceptions".
107. l.147 Shared-arc law - "PROVED paper; 14,340 configurations, 0 exceptions".
108. l.148 Twin gears share arc (g+1)/3 - "PROVED paper; 7 of 7 twin, 0 of 246 non-twin".
110. l.150 Bounded-order obstruction - PROVED paper.
111. l.151 Adding q' contributes (2/q')(1−2 sum 1/g), negative from {5,7,11,13} on - "PROVED paper +
     MEASURED".
112. l.152 Translation lemma - "PROVED paper; 15 of 15 wheels exact translates".
113. l.153 Phase zero = saturation - PROVED paper.
115. l.155 Period alignment is phase-blind - "PROVED paper (CRT), 0 mismatches".
116. l.156 Openings are blocks - PROVED paper.
117. l.157 Onset - "MEASURED, 0 of 65,115".
119. l.159 Twisted copies - "PROVED paper; 17,035,903 cofactors, 0 mismatches".
120. l.160 Placement residue law - "PROVED paper, 0 exceptions".
121. l.161 Origin law - "MEASURED, 5 machines".
122. l.162 The window is the clutch's zero-interaction region - "PROVED paper + 5 of 5".
123. l.163 The twin-free record is a joint object - MEASURED.
124. l.164 Machine slip in phase (squared phase) - "PROVED kernel (SquareColumn.offset_strike)".
125. l.165 Failing vectors - "PROVED paper + exhaustive period scans".
126. l.166 Complete location of a new range - "PROVED paper; 233 ranges, 0 disagreements".
127. l.167 Bands and caustics - "PROVED paper, 61,772/61,772".
129. l.169 Below the next square the twin locator is CLOSED - "MEASURED exact, machines 5..23".
130. l.170 Gear-field period law - "PROVED kernel (FieldsC)".
131. l.171 No field is periodic while the overlay is - PROVED paper.
132. l.172 Mirror law of a dilate - "PROVED paper, 0 of 171,243 axes".
133. l.173 The mirror about 6gm is carried by the primes dividing 6gm - "MEASURED with mechanism"
     (12 of 12 both ways).
134. l.174 Window-cycle law - "MEASURED, machines 5-31".
135. l.175 Mirror separation of fields - MEASURED ("495/495", "494/495", "products:j mirror at 0.26
     and squares and largest-factor fields at 0").
136. l.176 Order ceiling `j_max = floor(2 log_5 q)` - "PROVED paper + exact".
137. l.177 CRT glue - PROVED paper.
138. l.178 J-run outer law - "MEASURED, 0 of 3,278,972 J-runs".
139. l.179 Shadow lemma - "PROVED paper, 23,880/23,880".
140. l.180 Move lemma - PROVED paper.
142. l.182 Machine slip, concrete - PROVED paper.
143. l.183 No hard attaining run is separable; gears 5,7 in every minimum shared set - "MEASURED
     0/106, 106/106, 0/106, 10/10".
144. l.184 Two diagonals of the rectangle mod gh - PROVED paper.
145. l.185 The machine eats its own denominators - "PROVED paper, 0 exceptions".
147. l.187 Fibre theorem - "PROVED paper, 0 exceptions".
148. l.188 Uncoupled characterisation - "MEASURED 5,505/5,505".
149. l.189 Twin column = fixed point of the halving descent - PROVED paper.
150. l.190 Pair filter - "PROVED paper, 0 of 872".
151. l.191 Phase-space capacity `prod_p (p−C_p)` - PROVED paper.
152. l.192 Closer law - "PROVED paper, 9/9 rungs".
153. l.193 Forced-gear law - "PROVED paper, 45/45 by class enumeration".
154. l.194 Twin-partner law - "PROVED paper, 4/4 rungs".
155. l.195 Spare-gear lemma - "PROVED paper, 0 of 13,616".
156. l.196 At the attaining 2-run every gear is a sole striker - "MEASURED 90/90".
157. l.197 Correspondence - "PROVED paper, 0 mismatches".
158. l.198 Transfer rule N3 - "PROVED paper, 0 of 832,915".
159. l.199 One-strike rule / pair frame - "MEASURED, 667 walks, 1 exception (q=53), 0 failures".
160. l.200 Square field locates the cuts - "PROVED kernel (Fields.square_column_unique)".
161. l.201 SF-CAP - "PROVED paper; reaches no window from q=17 up".
162. l.202 E2/E3, head and freeze - PROVED paper.
163. l.203 E4 - "PROVED paper, verified g=11,13,17".
164. l.204 Induced-phase law - "MEASURED, 502 sweeps".
165. l.205 The head converts kills into a loss of fibres - PROVED paper.
166. l.206 Fair-rate rule - PROVED paper.
167. l.207 Consequence (no family modulo the lower period pinpoints anything) - PROVED paper.
168. l.208 QR bar law - "PROVED paper, 661/661 and 217/661".
169. l.209 `A_y` contained in the island set or disjoint - "PROVED paper, 661/661".
170. l.210 `k_0 mod 35` takes exactly six values - "PROVED paper, 661/661".
171. l.211 `O_y` is the window in different coordinates - "PROVED paper (identity)".
172. l.212 Band composition S4 - "PROVED paper, 0 failures".
173. l.213 Rough-to-prime law S6 - PROVED paper.
174. l.214 Cross-machine identity S7 - "PROVED paper, 0 mismatches at 16 bands".
175. l.215 Single-gear cycle law S3 - "PROVED paper, minimum 3 in every sample".
177. l.217 Node 5e - "PROVED paper, exact in all five rows".
178. l.218 Record allocation law - "MEASURED 340 of 348 gear-cells".
179. l.219 Hinge gear non-increasing in q - "PROVED paper + MEASURED, no exception".
180. l.220 Gap spectrum isolates the record - MEASURED exact.
182. l.225 Partner law - PROVED kernel.
183. l.226 Forbidden gap 4 - PROVED kernel.
184. l.227 Mirror - PROVED kernel.
185. l.228 Chain law - PROVED kernel.
186. l.229 Piece law - PROVED kernel.
187. l.230 Real separation `3d_g = 6u_g = 1 mod g` - PROVED paper.
188. l.231 Both letters of a gear point at its own home column - "PROVED paper, 1228/1228".
189. l.232 Gear-5 lock - "PROVED paper, >1.7M stretches, 0 exceptions".
190. l.233 Gear 5 owns a flank - "PROVED paper, 8,309 openings, 0 exceptions".
191. l.234 S1 (g² = 1 or 19 mod 30) - "PROVED paper, 23/23".
192. l.235 The bar - "PROVED paper (reciprocity), 0 disagreements to 200,000".
193. l.236 Every field is the primes dilated - PROVED paper.
194. l.237 Confinement - "PROVED kernel (FieldsB.field_confined), 0 of 20 sections".
195. l.238 Neighbour-of-hit - PROVED kernel.
197. l.243 Quiet-zone opening spectrum exceeds CRT - MEASURED - count.
198. l.244 Alignment fraction 0.78-1.0x uniform - MEASURED - count.
199. l.245 Slice profile - "MEASURED with mechanism" - count.
200. l.246 Clutch coupling - MEASURED - count.
202. l.248 Half law S5 - "PROVED paper + MEASURED to 0.5%" - count.
203. l.249 S6's independence ratio - MEASURED - count.
204. l.250 Family-excess identity - "PROVED paper + MEASURED, 130,644 twins" - count.
205. l.251 Location-thickness trade-off - PROVED paper - count.
206. l.252 eta_SF monotone; C* ~ q^{1.30} against q^{0.66} - "MEASURED, 27
     cells / 14 machines / 21 cells" - count.
208. l.254 Uncoupled sizes are depleted - MEASURED - count.
209. l.255 Counting floor for separability (first reached at y=109) - PROVED paper - count.
210. l.256 The one-third separation maximises expected sharing - MEASURED ("256/256 cells") - count.
211. l.257 Forced-cover count - MEASURED exact - count.
212. l.258 Record capacity A5 - MEASURED exact - count.
### Lane C (numbered 1-52)
213. C1 (l.268) stride containment - "PROVED kernel (stride_containment)".
214. C2 (l.269) non-containment - PROVED kernel.
215. C3 (l.270) Exhaust cap - "PROVED kernel (exhaust_home_or_echo)".
216. C4 (l.271) a pair left open on (cut, cut²] is a twin - "PROVED kernel (stack_open_iff_twin,
     wheels_open_iff_twin)".
217. C5 (l.272) cuts nondecreasing from q = 5; false at q = 2, 3 - "PROVED kernel
     (cutMono_of_five_le)".
218. C6 (l.273) Gear-zone identity - "PROVED paper + kernel (smooth_zone)".
219. C7 (l.274) Zone rule - "PROVED paper + kernel (quiet_zone)".
220. C8 (l.275) The two edges - "PROVED (45 machines, 0 exceptions)".
221. C9 (l.276) Stratification - PROVED.
222. C10 (l.277) Family decomposition - PROVED.
223. C11 (l.278) Alignments always occur - "PROVED (48 machines, 0 exceptions)".
224. C12 (l.279) No upper bound on the zone record - "PROVED (as an obstruction)".
225. C13 (l.280) In-use record = largest gap of the Stormer list - "PROVED paper (36 machines, 0
     exceptions)".
226. C14 (l.281) In use the tail is empty - "PROVED by certificate (26 of 27)".
227. C15 (l.282) No saturation - "PROVED + MEASURED (Q to 10^6)".
228. C16 (l.283) No top-machine anchor exists - PROVED.
229. C17 (l.284) Removal law - "PROVED (16 steps, 0 deviation)".
230. C18 (l.285) Removal independence - "PROVED (9 of 9)".
231. C19 (l.286) Conjugacy - "PROVED kernel (conjugacy)".
232. C20 (l.287) Anchor rescaling - "PROVED paper (30 of 30)".
233. C21 (l.288) Partner law - "PROVED kernel (partner)".
234. C22 (l.289) Gap of exactly 4 impossible - "PROVED kernel (no_gap_four), re-derived from the
     census".
235. C23 (l.290) Alignment law - "PROVED kernel (run_attained, chain2_attained)".
236. C24 (l.291) Piece law - "PROVED kernel (trace_subset_domino, trace_crosses_parity_iff)".
237. C25 (l.292) Matching lemma - "PROVED kernel (lower bound + parity split general)".
238. C26 (l.293) Loaded record rule - "PROVED kernel (loaded_record_rule), 0 of 6,659 sets".
239. C27 (l.294) Parity law with sharp threshold - "PROVED kernel (parity_law), threshold derived".
240. C28 (l.295) Mex form - "PROVED kernel (mex_form) + L50".
241. C29 (l.296) Hop collapse - "PROVED paper (12 layers, 0 exceptions)".
242. C30 (l.297) The zone walk - "PROVED (11.5M positions, 0 mismatches)".
243. C31 (l.298) Prefix inheritance E6/E7 - "PROVED paper (428 rungs; 0 of 8,152 cells)".
244. C32 (l.302) Descent teeth on the t-line - "PROVED kernel (descent_strikes_iff, descent_gap)".
245. C33 (l.303) Landing is column h modulo the base - "PROVED kernel (landing_open_base_iff,
     primorialEnd_modEq)".
246. C34 (l.304) Band gears' forbidden classes; no closed form - "MEASURED (machines 11-2000)".
248. C36 (l.306) Junction theorem - PROVED.
249. C37 (l.307) Arc identity - "PROVED (0 of 10.3M pairs)".
250. C38 (l.308) The origin is the unique total collision - "PROVED (14 of 14)".
251. C39 (l.309) Collision law - "PROVED (0 of 1,354 triples)".
253. C41 (l.311) Symmetry group - "PROVED kernel (affine_group_form, sign_count)".
254. C42 (l.312) Spectral - "PROVED paper (32,077 frequencies)".
255. C43 (l.313) Metric anchor - "PROVED (14 of 14)".
256. C44 (l.314) Record blocks pinned modulo the small gears - "MEASURED, exact over a 6.7e9
     period".
257. C45 (l.315) Quadratic-residue bar - "PROVED (0 of 4.9e8 checks)".
258. C46 (l.319) Wheel count, dominoes, chains - "PROVED kernel (wheel_count)" - count.
259. C47 (l.320) Gap census - "PROVED kernel (gap_census)" - count.
260. C48 (l.321) Universal signature = cover polynomial; record multiplicities - PROVED paper -
     count.
261. C49 (l.322) Range record = first hit - "MEASURED (19 of 21 checkpoints within 1)" - count.
262. C50 (l.323) Exact admissible count - "PROVED (13 machines, 0 mismatches)" - count.
263. C51 (l.324) Capacity bounds - "PROVED (0 violations of 6,659)" - count.
264. A l.335-409, B l.413-420, C l.424-431)
265. l.335 The copy law - "PROVED kernel (AnchorChain.copy_phase, phase_bijective)".
266. l.336 CHAIN LAW (machine slip) - "PROVED kernel, no hypothesis (AnchorChain.chain_law,
     TopMachine.chain_law)".
267. l.337 MERGE LAW - "PROVED kernel, no hypothesis (MergeLaw, TopMachine.merge_law)".
268. l.338 Letters PAD/UP/DOWN, realisable words - "PROVED kernel (docs/proofs/05 F, 10 Thm 1)".
269. l.339 Depth cap `J_max = L(M)+2`, `A_kill = L+1` - "PROVED kernel (WordLegal.chain_iff_word,
     jmax)".
270. l.340 BARE-WORD CAP `L_bare(M) <= PSORD(q' mod 210) <= 5` - "PROVED kernel (BareAlt.*,
     docs/proofs/12)".
271. l.341 The merge depth L is fixed by q' mod 210 - "PROVED paper + MEASURED m37-m53".
272. l.342 ATTAINMENT IDENTITY - "PROVED paper, part kernel".
273. l.343 AUTOMATIC FLANKS - "PROVED paper (Lemma 2)".
274. l.344 CLOSED FORM OF THE MONOTONE FUNCTIONAL - "PROVED paper (Theorem A)".
275. l.345 ONE FLANK SUBSTITUTION - "PROVED paper (Cor. B)".
276. l.346 Fusion lemma ≡ budget inequality AND remainder `R <= F(M)+q'` - "PROVED paper (Thm C) +
     MEASURED 11 rungs (margins 3...31)".
277. l.347 `B_k = max(F(M+q'), relaxed terms J>k)` - PROVED paper.
280. l.350 Local-pattern membership in `D_k(M)` - "PROVED paper, gated 95,204 windows, 0
     disagreements".
281. l.351 Subadditivity `F_j <= F_a + F_b` - PROVED paper.
282. l.352 DELETION LADDER - "PROVED paper (docs/proofs/07)".
283. l.353 SATURATION - "PROVED paper (docs/proofs/06)".
284. l.354 J-RUN OUTER LAW - "MEASURED, 0 exceptions, m13-m31 full periods (3.28M runs) + m37 at
     J=3,4".
286. l.356 `N(v) <= F_2(M)` for every realised gap v >= 6 - "MEASURED, 8 machines to m37 (87 <= 90),
     tight once at m29".
287. l.357 GLUE LEMMA - "PROVED paper (mechanism)".
288. l.358 SHADOW LEMMA and MOVE LEMMA - PROVED paper.
289. l.359 `Leg(v) = {g : g | 3v−1 or 3v+1}` - "PROVED paper, 400/400".
290. l.360 L6 across a gap - "PROVED paper, 0 in 10.3M / 2.39M".
291. l.361 JUNCTION THEOREM - PROVED paper.
292. l.362 SHARED-ARC LAW - "PROVED paper + EXACT 14,340 configs".
293. l.363 COLLISION DEFICIT is linear - "PROVED paper, 315k instances" - count flagged.
294. l.364 ARC FLOOR - "PROVED paper (E4 generalises it to any separations)".
296. l.366 SPAN LEMMA - PROVED paper.
297. l.367 TYPE LEMMA - PROVED paper.
298. l.368 The gear SET matters more than gear size; `A(K)` - "PROVED paper (K<=10 certified) +
     EXACT".
299. l.369 De-twinning LOWERS the record - "EXACT, 5,383 sets, no exception".
300. l.370 EVERY SHIFT VECTOR IS A WINDOW OF THE REAL PATTERN - "PROVED kernel
     (RigidShift.window_realises_shift)".
301. l.371 KILL DISTANCE - "MEASURED exact by ILP to p = 109".
302. l.372 THE ZONE / REDUNDANCY LEMMA - "PROVED paper (X15/X16), 7.36M strikes".
303. l.373 EXHAUST CAP - "PROVED kernel (exhaust_home_or_echo, open_iff_twin) + EXACT 57,344
     incidences".
304. l.374 CUTMONO - "PROVED kernel (cutMono_of_five_le)".
305. l.375 SELF-SIMILARITY - "MEASURED 18,095,756 residues, 15 checks × 4 wheels, 0 exceptions".
306. l.376 PARTNER LAW - "PROVED kernel, no hypothesis (TopMachine.strikes_iff_domino)".
307. l.377 FORBIDDEN GAP 4 - "PROVED kernel, no hypothesis (no_gap_four; derived from the census as
     gap_four_zero)".
308. l.378 TWO CEILINGS - PROVED kernel.
309. l.379 PARITY LAW - "PROVED kernel (parity_law, IsGreatest)".
310. l.380 LOADED RECORD RULE - "PROVED kernel both directions, coprimality alone
     (loaded_record_rule)".
311. l.381 PIECE LAW - "PROVED kernel (trace_subset_domino, ends_join_iff)".
312. l.382 GAP CENSUS LAW - "PROVED kernel, gears positive and pairwise coprime only (gap_census)" -
     count flagged.
313. l.383 COVER POLYNOMIAL - "PROVED paper (W95), 0 mismatches to d=26".
314. l.384 MEX FORM - "PROVED kernel (mex_form IsLeast)".
315. l.385 TRIPLE RECORD - "PROVED kernel (triple_law)".
316. l.386 CONJUGACY - "PROVED kernel (conjugacy), 2.2M residues".
317. l.387 ANCHOR RESCALING - "PROVED paper + EXACT 30/30".
318. l.388 REMOVAL LAW - "EXACT, 16 steps / 9 of 9".
319. l.389 ZONE LAW / QUIET-ZONE RULE - "PROVED kernel (smooth_zone, quiet_zone)".
320. l.390 FAMILY DECOMPOSITION / IMPRINT - "PROVED paper (CRT), 0 in 45,358 families".
321. l.391 ONSET - "PROVED paper + EXACT".
322. l.392 PORT - "PROVED paper, 0 in 23,969,812 pairs".
323. l.393 INVENTORY - "PROVED paper (local solvability)".
324. l.394 SATURATION (X) - "PROVED paper (V14)"; "0 violations in 107,750,211 closure tests".
325. l.395 PHASE ZERO is the sole invariant - "PROVED paper (V12), EXACT".
326. l.396 THE DESCENT - "PROVED paper (V6), 0 mismatches in 19,998 cells".
327. l.397 THE FRONTIER CERTIFIES TURNS - "PROVED with hypothesis (V8) + EXACT (V9)".
328. l.398 THE FRONTIER'S CONSTANTS ARE THE FIRST TWIN GAPS - "EXACT (V9)".
330. l.400 THEOREM (E) - "PROVED kernel (blocked_iff_sqrt; E_needs_prefix for the hypothesis)".
331. l.401 MIRROR AXES - "PROVED kernel (flip_carries, walk_eq, openTo_walk_iff)".
332. l.402 CARRY WALL - "PROVED kernel (carried_le_log, silence_costs_primorial,
     free_regime_unreachable)".
333. l.403 ONE-FLIP TEETH LAW - "PROVED kernel (mirror_gear_never_strikes, oneflip_teeth)".
334. l.404 CHAIN OF LANDINGS - "PROVED kernel (chain_covers, mult_chain_window)".
335. l.405 WALK ON THE FIELDS - EXACT.
336. l.406 THE INDEPENDENCE LAW - MEASURED ("all within 1.5σ over 4.27M columns").
337. l.407 STRETCH / LOCATION LAW - "PROVED kernel (plug_law, strike_after_square_isSquare,
     kill_needs_run)".
338. l.408 No field combination forms a blocking state on its own - "PROVED kernel + MEASURED".
339. l.409 D3 NESTING - "PROVED paper, 0 mismatches over 198,798 members".
340. l.413 TOOTH RULE - "PROVED kernel (strikesR_iff, TwoTeeth.kill_spacing), 493M checks".
341. l.414 A gear exposes nothing below its own square - "PROVED kernel
     (Gear.R_eq_zero_of_below_sq)".
342. l.415 QUADRATIC-RESIDUE BAR / BLIND CLASSES - "PROVED paper, kernel (blind_class)".
343. l.416 DOUBLING LAW - "PROVED paper, 0 of 21,531 cells".
344. l.417 GEAR-5 LOCK - "PROVED paper (five cases) + EXACT to L = 2000, 62 records".
345. l.418 A gear dividing q relocates its strikes - "PROVED paper, 13,333/13,333".
346. l.419 The top gear is INERT on its own walk - "EXACT, 0 of 337,011 teeth".
347. l.420 L4 (every gear a sole striker in any above-record stretch) - "PROVED paper
     (docs/proofs/19)".
348. l.424 F/W = 0.25 flat at y = 7..53 - MEASURED - count.
349. l.425 `K(d)` - "EXACT + PROVED" - count.
351. l.427 Exact full-period gap census `c(d)` as a covering DP - "EXACT instrument" - count.
353. l.429 Turn ledger - "PROVED paper (V1, V2)" - count.
354. l.430 Distortion budget `sum 4/g² < 0.36455`; COLLAPSE LEMMA - PROVED paper - count.
355. l.431 Two-layer plug rate 0.646, twin share 0.355 - "MEASURED, 4.27M columns" - count. Status as written here differs from the law_register.md row for the same law (both in this lane;
reported, not resolved): removal law "PROVED (16 steps, 0 deviation)" (C17, l.284) against W37
"MEASURED, 16 steps" (law_register l.122); removal independence "PROVED (9 of 9)" (C18, l.285)
against W38 "MEASURED, 9 of 9" (l.123); metric anchor "PROVED (14 of 14)" (C43, l.313) against W36
"MEASURED, 14 wheels" (l.121); tail empty "PROVED by certificate (26 of 27)" (C14, l.281) against
W61 "MEASURED" (l.156); gap census "PROVED kernel (gap_census)" (C47, l.320; D l.382) against W22
"**not in the kernel**" (l.107); arc floor "MEASURED" (B l.146) against "PROVED paper" (D l.364)
inside this file; alignment law "MEASURED, 103 sets" (A10, l.35) against "PROVED kernel" (C23,
l.290) inside this file; CutMono "PROVED kernel" (C5, l.272) against the lane C closing line
"CutMono beyond the first step needed an external Chebyshev-type input" (l.327). (Subsections c to g of this section were written by the second reader of the lane after a full
re-read of lines 1-435; a and b above are the first reader's. Rows are cited as in b: lane A and C by
number with the line, lane B and D by line.)

## Regularities whose mechanism is open

Rows whose status is MEASURED / EXACT / "verified" with zero or few exceptions and mechanism: open in
the row. Rows flagged "count" in the file are marked (count). Lane A:
1. A9 value law (l.34): "realised values are only a, b, q'" - "value law MEASURED full joint
   periods 11->13...29->31".
2. A10 (l.35): alignment law "MEASURED, 103 sets incl. 5-6 gears, 0 failures" (the row carries a
   reason: "by CRT some phase leaves that arc intact, and added gears cannot remove that position";
   lane C #23, l.290, gives the same law as "PROVED kernel").
3. A14 (l.39): "the all-gear threat set is one coset" - "MEASURED, 8,985 checks, 0 disagreements".
4. A17 (l.42): accumulation model "verified to n=3"; A68 (l.93): composite root law "verified
   (13-window)".
5. A29 (l.54): "gear-side blocks collapse below 1 exactly as q -> sqrt(6m) while cofactor-side
   blocks stay >=1 exactly for q <= sqrt(6m)" - MEASURED.
6. A36 (l.61): "all 62 k=3 runs at (<=19, q=23) have interior word (s,q−s) or its mirror; the first
   k=4 is (10,21,10) at (<=29, q=31), four occurrences in two mirror pairs summing pairwise to P" -
   "MEASURED full period".
7. A38 (l.63): "Maximal gaps are strongly isolated: flanking gaps are minimal ((2,2) in k-units at
   y=29), strengthening with y" - "MEASURED y=19..29".
8. A48 (l.73): "55 of 1,024 slots at k0=10^12+1 have exactly one exposure-ending, closing gears up
   to 353,057" - MEASURED.
9. A64 (l.89): "one class 12 mod 35 suffices from 5477" - "EXACT, 0 exceptions in 17,748 primes to
   200,000".
10. A65 (l.90): "extreme gaps are phase-locked mod 35 ... autocorrelation peaks at separations
    35/70/105, invariant pinned classes {10,12,18}; the process's memory is corridor phase, not the
    last gap" - "MEASURED m17-m31 full period".
11. A71 (l.96): "Combining more small gears filters out the cheapest candidates ...; one gear never
    advances a candidate by more than one step, a group does" - "MEASURED k=10^9..10^11".
12. A72 (l.97): "every divisor is used at every y" - "MEASURED y=17..31".
13. A78 (l.106): "the tooth-index multiset is exactly the slots whose pair contains a prime <= y,
    and it doubles precisely at twin slots" - "MEASURED every gear to 60".
14. A90 (l.121): generating polynomial "every alignment law is one evaluation" - "MEASURED, 67 sets,
    0 failures" (count).
15. A91 (l.122): "F_k <= (y²−y)/6 holds with ratio 0.31-0.71, flat" - "MEASURED exact to y=43"
    (count).
16. A95 (l.126): "k-frame kappa minimum drifts to the exact limit 2−(11/3)C = 0.5448" - "MEASURED
    to y=100003" (count).
18. A97 (l.128): "survivors(y,K) = T(6K+1) − T(y) for 6K+1 <= y²" - "MEASURED y=11..1009" (count).
19. A100 (l.131): "{5,7} carry 39.6% of kills; at the twin-deciding margin the lone killer is
    exclusively a fresh semiprime q·r from a far band" - "MEASURED to 6e6" (count).
20. A103 (l.134): "First survivor above y sits at most 169 above y across 5 <= y <= 3163 ...; gain
    side never zero over 429 steps to y=3000" - MEASURED (count). Lane B:
22. l.157: onset "slot-free openings can enter at turn L+2, slot-holding ones not before turn
    6/12/16/18" - "MEASURED, 0 of 65,115"; reason in the row only "by arithmetic".
23. l.161: origin law "from q=19 the period's longest both-open stretch starts at column 0 and ends
    at the first twin above Z; inside its placement prefix the top machine sits at 3% of its own
    density" - "MEASURED, 5 machines".
24. l.163: the twin-free record is "1.85-3.66x the SUM of the two machines' own longest closed
    runs, with the bottom machine closed at 1.005x its average rate inside it" - MEASURED.
25. l.169: "Below the next square the twin locator is CLOSED: the wheel's open columns plus the
    machine's own twin-gear home columns" - "MEASURED exact, machines 5..23".
26. l.174: window-cycle law "its fixed openings are eaten only by higher:g of gears above q, one
    field per opening, first eater always q'; higher:g for g<=q is periodic, higher1:g and
    largest-factor fields never" - "MEASURED, machines 5-31".
27. l.175: "every window kill's mirror is a kill (495/495); the machine's own fields mirror exactly
    (494/495) while products:j mirror at 0.26 and squares and largest-factor fields at 0" -
    MEASURED.
28. l.178 and l.354: J-run outer law "g_1+g_J <= F_2(M)" - "MEASURED, 0 of 3,278,972 J-runs"; "m13-m31 full periods (3.28M runs) + m37 at J=3,4".
29. l.183: "No hard attaining run is separable; at least one of gears 5,7 in every minimum shared
    set; shared gears never the movable ones; the top gear never shared" - "MEASURED 0/106, 106/106,
    0/106, 10/10".
30. l.188: "v is uncoupled in {5..y} iff y-rough with a twin half-column above y - the even
    distances a machine cannot couple are twice the twin columns above it" - "MEASURED 5,505/5,505".
31. l.196: "At the attaining 2-run of every realised size, every gear of M is a sole striker of some
    interior column - no idle gear to spend" - "MEASURED 90/90".
32. l.199: one-strike rule "its next strike is exactly 2·6^{-1} mod q columns on" - "MEASURED, 667
    walks, 1 exception (q=53), 0 failures".
33. l.204: induced-phase law "no phase can be bad in all of them" - "MEASURED, 502 sweeps".
34. l.218: record allocation law - "MEASURED 340 of 348 gear-cells".
35. l.220: "m29 has no gap of 41 or 42 below its record 43, m31 none of 56 or 57 below 58" -
    "MEASURED exact".
36. l.243: "Quiet-zone opening spectrum exceeds CRT by a factor rising with L: 1.09->1.38 at
    (5,10^4), to 4.2 at L=10; free-phase copy at 1.00" - MEASURED (count).
37. l.244: "Alignment fraction on the zone is 0.78-1.0x uniform |S_L|/q#" - MEASURED (count).
38. l.246: "all bottom/top correlation sits in the both-open cell, 1.02->0.83 falling - the s=2
    handicap" - MEASURED (count).
39. l.247: "Every joint moment of the top machine on the bottom machine's openings is exact to 2^m"
    - "MEASURED, 0 exceptions" (count).
40. l.252: "the needed cross-fibre constant C* grows like q^{1.30} against a measured discrepancy
    growing like q^{0.66}" - MEASURED (count).
41. l.253: twin cell of the joint field-index table is "prod(1−1/(p−1)²)=0.8802 times independence"
    - "MEASURED, 5 sections" (count).
42. l.254: "Uncoupled sizes are depleted, r<1 at 10 of 10 cells - a STEP at zero coupling gears, not
    a gradient" - MEASURED (count).
43. l.256: "The one-third separation MAXIMISES expected sharing, above the family mean at 256/256
    cells" - MEASURED (count).
44. l.257: "forced minima sum to exactly a_L−1 at 6 of 9 rungs, surplus 1,1,3 at the top three" -
    "MEASURED exact" (count).
45. l.258: "sum_g m_g/L at the records is 1.200->1.544 at m13..m31, rising at every rung" -
    "MEASURED exact" (count). Lane C:
46. C34 (l.304): band gears' forbidden classes "fixed by E mod g; E mod g takes every residue with
    no shape" - "MEASURED (machines 11-2000)".
47. C44 (l.314): "Record blocks are pinned modulo the small gears (two residues mod 1001, mirror
    pair)" - "MEASURED, exact over a 6.7e9 period".
48. C49 (l.322): range record = first hit - "MEASURED (19 of 21 checkpoints within 1)" (count). Lane D:
49. l.346: remainder "R <= F(M)+q'" - "MEASURED 11 rungs (margins 3...31)"; "failing on 8.6%/18.3%
    of budget-holding tooth families".
51. l.356: "N(v) <= F_2(M) for every realised gap v >= 6" - "MEASURED, 8 machines to m37 (87 <= 90),
    tight once at m29".
52. l.368: "F({5,7,11,g}) = 11 for every prime g in [13,103] except g = 17, 19 (arc 6), where it is
    16"; "A(K) = 2,5,7,16,22,28,37,45,68,88,101,115 at K=1..12" - "PROVED paper (K<=10 certified) +
    EXACT".
53. l.369: "De-twinning LOWERS the record at every rung (ratio 1.10...1.70) and mean F rises with
    duplicated arcs" - "EXACT, 5,383 sets, no exception".
54. l.371: kill distance "stretches at p = 7,11,13,19,23,31 are UNKILLABLE by any rigid re-phasing;
    from 37 on d(p) = twins/2 (0.33-0.67)" - "MEASURED exact by ILP to p = 109".
55. l.388: removal law "drops F_top by 3 (m even) or 1 (m odd); F_top(G∖g) is the same whichever
    gear leaves" - "EXACT, 16 steps / 9 of 9".
56. l.397-398: "c = 4.625 measured gives turns 1-4 to Q <= 8×10^7, and no constant reaches turn 5"; "4.625 = 111/24 is 661->809; 3.25 = 13/4 is 73->101" - "EXACT (V9)".
57. l.406: independence law "12 distance buckets, 13 neighbour patterns, all within 1.5σ over 4.27M
    columns" - MEASURED.
58. l.419: "The top gear is INERT on its own walk - it is the smallest striker of no path column but
    offset 0" - "EXACT, 0 of 337,011 teeth".
60. l.425: `K(d)` "growth d/(ln d)³"; "~2.7^m covers" - "EXACT + PROVED" (count).
61. l.431: "Two-layer plug rate 0.646 stable, twin share 0.355 = (log B / log q²)² e^{2γ}" -
    "MEASURED, 4.27M columns" (count).

## Construction arguments

Each item: the argument as the row states it; "
1. A1 (l.26): "gear q strikes exactly the two turns t = (±u_q − k0)P^{-1} mod q; q−2 of every q
   survive".
2. A2-A3 (l.27-28): "machine slip P_S mod q is what governs blocking"; "gcd(P_S,q)=1, so gear q's
   tooth visits all q residues in exactly q turns of S, each once".
3. A5 (l.30): "adding q' is q' copies of the old pattern each thinned at a different phase; ...
   every phase occurs in exactly one lap and every opening is deleted in exactly 2 of the q' laps".
4. A6 (l.31): "k+1 old gaps merge iff the partial sums of the k−1 interior gaps lie all in {0,+s}
   or all in {0,−s} mod q' ... so F(M+q') is fixed by the old gap word and q' alone".
5. A8 (l.33): "q−1 > F(M) => F(M+q) = F2(M); above threshold the increment is q-independent".
6. A9 (l.34): "an added gear's kill spacings lie in {a,b} = {2u', q'−2u'}, a+b=q', alternate
   strictly in sign, are >= a".
7. A10 (l.35): "the longest exposed run of ANY gear set equals the long arc of its smallest gear ...
   by CRT some phase leaves that arc intact, and added gears cannot remove that position".
8. A11-A12 (l.36-37): "the pattern always contains two consecutive exposed slots, so quadruplets are
   structurally supported at every level"; "any set containing gear 5 caps at run 2".
9. A13-A17 (l.38-42): "an n-gear machine = one composite gear (all single-gear laws lift verbatim)
   + a crossed cloud of 2^n − 2 mixed lifts, mirror-paired".
10. A18-A19 (l.43-44): "a window of the machine r gears ahead is a window of this machine plus r
    free, independent CRT phases"; "r new gears buy r rungs, one designated kill each".
11. A21 (l.46): "a word is impossible if some gear has (X mod q) ∪ ((X−s_q) mod q) = Z_q; |FREE_q|
    >= q−2k, so all content sits at gears 5, 7, 11".
12. A23 (l.48): "only c ≡ ±1 mod P preserves adjacency, so the isometry group is {id, mirror} = Z/2
    - one parity unit, never mod-4".
13. A26 (l.51): "the machine resolving band (y, y²] is built from the primes up to y, and the twins
    among those gears are exactly the indices it self-blocks - each level's output becomes structure
    in the next level's machine".
14. A27 (l.52): "for any z, k1 and k1+mP(z) agree at every gear <= z yet differ in twinhood - no
    rule using the positions, cycle lengths, slips, arcs or sub-machine periods of a fixed gear set
    can compute the stride". Stops there (the manager's reading at l.15-16 rests on it).
15. A30-A31 (l.55-56): "the generating polynomial is invariant under relabelling residues, so it
    cannot distinguish two sets of equal sizes but different phases"; "ph(m) = (m mod q)_q walks the
    diagonal of the product of cyclic groups and by CRT covers it exactly once per period - all
    localisation lives in phase".
16. A33 (l.58): "any rule built from a bounded number of threats per gear must under-block, since
    each gear threatens with full periodicity".
17. A35 (l.60): "a run of k qualifying openings has span >= floor((k−1)/2)·q".
18. A39 (l.64): "every offset vector is one residue c mod P, so all P configurations are the P
    translates of one pattern".
20. A43 (l.68): "no two gears cooperate beyond it; lockstep: advancing to the next gear y' destroys
    at most one surviving pair, and only y' itself".
21. A44 (l.69): "no combination of gears removes every class; a class is blocked always or never;
    survivor sets are nested, an infinite tree with a child at every node".
22. A45 (l.70): "no gear above y, no prime power, no composite divisor can root-block inside (y,
    y²] - the window is closed under its own gear set".
23. A46-A47 (l.71-72): "every exposure-ending inside (y,y²] is a root event"; "the gears
    constraining the next W steps are precisely those dividing one of the 2W window numbers
    6(k0+J)±1".
24. A49 (l.74): "Blocked pair = the unique order-2 subgroup of (Z/q)*".
25. A51 (l.76): "a gear never spans its own tier and spans the tier below only by equalling its
    period - room appears exactly two floors up, not before".
26. A62-A63 (l.87-88): "the walk from q² under {5..q} starts on a tooth of the top gear ..., which
    strikes the whole walk exactly once"; "the phase vector of the walk from q² is a square in every
    coordinate - one part in 2^π(q) of the phase space"; "gear g reaches offset i only if 2−6i or
    −6i is a nonzero QR mod g".
27. A66 (l.91): "adding q splits each node into q children, exactly 2 killed at closed-form slip
    positions; never extinct".
28. A67 (l.92): "the top gear is never the root cause of an interior kill; a new layer's entire
    novel workload is the retiring square y² plus one-to-three semiprimes y·c".
29. A69 (l.94): "the neighbour of a hit is never a hit (from 6u=1 alone); the g copies realise every
    deletion phase exactly once".
30. A73-A74 (l.101-102): "every gear AND every sub-machine steps the 6-cycle by exactly ±1 per
    rotation"; "rotation j puts the block in slot jq mod 6, so four of every six rotations are
    harmless - "two teeth" is derived, not primitive".
31. A75-A76 (l.103-104): "per lap exactly one shield (q | k), two killers (k ≡ ±6^{-1}), q−3 misses
    - universal"; "ratio locked 1:2 at every scale".
32. A77 (l.105): "the lower tooth u_q is the index of the pair containing q, so every gear's first
    tooth kills its own pair; twin gears share that tooth at k ≈ p/6, well inside the window, where
    a generic pair's first coincidence sits at CRT scale qq'".
33. A80-A81 (l.108-109): "it can only matter over the next W steps if d_q <= W"; "in any window of
    L <= 2u_q slots gear q kills at most one slot; so every q >= 3L−1 kills at most one".
34. A82-A83 (l.110-111): "gear q is forced to block one of S only if |S| >= (q+1)/2"; "all
    placement dependence lives in gears at or below span(S)+1".
35. A84 (l.112): "gear 5 blocks one of any three positions spaced 3 apart, so exposed runs have
    length <= 2 - the pattern is exactly isolated points and dominoes".
36. A85 (l.113): "the two offsets blocking position L are jointly below average at covering [0,L)
    only when b >= q/4".
37. A86 (l.114): "gcd(36m²−1, m) = 1 identically, so shields and threats are automatically
    disjoint".
38. A87 (l.115): "first root block is q², so only q <= sqrt(m) is root-capable; every block is a
    full residue class, so window growth cannot dilute it".
39. A88 (l.116): "gear q cannot bite whenever q | 6k+c for any c ≢ ±1 mod q - the midpoint shield
    is one channel among many". Lane B:
40. l.144: "a pair's phases are a diagonal CRT translate, so "over all phases" = sliding a window of
    length L over one fixed pattern of period gh with 2g+2h−4 marks".
41. l.147-148: "a_g=a_h=a forces c(g,h;a+1)>=1 - one place a two-tooth strike can sit, so both gears
    sit there"; "Twin gears share arc (g+1)/3, so every twin pair collides at L0=a+1<g".
42. l.150: "so b>=K−3 from K=6 - no interaction law of fixed order reaches the lemma for all K". Stops there.
43. l.152-154: "a free-phase manifold's open set is the real one translated by the CRT t, so every
    translation-invariant law is phase-free - 13 of 24 laws have no phase-zero content"; "all phases
    zero <=> struck set a union of ideals".
44. l.155: "openings of length L start in every class mod q# exactly count(L) times, so exactly
    |S_L|/q# hold an engine slot, at every phase".
45. l.156: "an opening of L>=2 pairs is a maximal block of L+2 open integers, per-gear factor
    (g−L−2)/g, ceiling q'−3".
46. l.159-160: "a top gear's strikes on the bottom machine's openings are, in the cofactor, the
    bottom machine with separation 2g^{-1}"; "home columns meet each non-tooth class of a bottom gear
    exactly twice and each tooth class once - the exact 2:1 law, why placement is dimension 1".
47. l.162: "The window is the clutch's zero-interaction region - first proper kill at
    28,60,60,140,140 against window tops 20,28,48,60,88".
49. l.166-167: "the twins are the offsets on no progression"; "a parabola per band with apex at
    h=g/q, apexes the harmonics g/3, g/6, g/9 of the newest gear's own first strike".
50. l.170-171: "gear g's field is g·(survivors of {5..g−1}), period g·prod h"; "No field is periodic
    while the overlay is".
51. l.172: "the symmetric pairs of F_j through g about 6gm are the dilates of {6m−i,6m+i} with both
    members in F_{j−1}; radius 1 is a twin column".
52. l.176: "products:j kills in (q,q²] iff 5^j<=q², so j_max = floor(2 log_5 q) exactly".
53. l.177, l.179-180: "a two-colouring of the whole gear set ... certifies F_2 >= L+R from the
    residues x_0 mod g alone"; "the constant colouring covers all else, so the glue's whole task is
    buying one column"; "pads move free but cannot cover the shadow, all others lose everything".
54. l.182: "the m31 record class read in {5..29} is exactly the run no local certificate can prove".
55. l.184-185: "Two gears strike a rectangle mod gh with TWO diagonals; coherence fixes only
    d+=3^{-1}, d− is arbitrary"; "1/3 survives only because 3 is anchor, not gear".
56. l.187, l.189: "exactly three distances have half-column c - 2c, 4c−1, 4c+1 - and they are
    exactly the letters of column c's two gears"; "A column is a fixed point of the halving descent
    iff it is a twin column".
57. l.190-191: "every gear p>=7 leaves some class of x_0 open for every (a,v) ... only gear 5 can
    forbid a neighbour"; "joint configurations exist for every gear set however large unless gear 5
    kills it".
58. l.192-194: "only q' itself, and q'+2 when q'=2 mod 3 and q'+2 prime, can close an a_L-gap of M"; "the bottom half of the machine cannot avoid the letter gap, the top few can"; "the one big gear
    completely pinned, and pinned to "almost never strikes"".
59. l.195: "a 2-run with a gear neither obstructed nor busy has span <= F(M)".
60. l.197-198: "the openings of {5..y} in its window are exactly the columns u_g of the twin pairs
    (g,g+2) with y<g and g+2<=y²; level n's window is the top of level n+1's pre-window"; "neither k
    nor g appears, so the offsets alone decide what carries across a level".
61. l.201-203, l.205: SF-CAP "if every alpha_i<=1/2 and sum alpha_i²<1 the gears do not cover the
    interval"; "the freeze buys exactly ONE further gear, and from the second big gear CRT says
    nothing"; "the joint opening pattern is identical in every fibre and the cross-fibre term is
    purely an interval effect"; "in a live fibre the head has removed nothing".
62. l.206-207: "M invertible mod every g>y, so g's take is exactly 2/g with no CRT adjustment".
63. l.208-210: "gear 5 is barred at the column-0 offset for EVERY q, gear 7 iff q=±2 mod 7"; "all-or-
    nothing, because 35 divides P_y"; "k_0 mod 35 takes exactly six values {0,13,18,20,25,28}
    because q² is a square mod 35".
64. l.212-215: band composition S4; "machine k's entire action there is to strike the rough
    composites, every strike new"; "the gears of machine k+1 are exactly the primes of band k, and
    the twins of band k are exactly the slots where k+1 makes two home strikes"; "a machine of gears
    >=11 needs three distinct gears per closed cycle".
65. l.216: "the cycle at q# is the mirror of cycle 0 - q#+e is struck by p<=q iff p divides e".
66. l.217: node 5e, "naming which twin slot a record gap can open on".
67. l.219: "a sole column can gain a striker, never lose one - so any rule L<=f(g_h) with f
    increasing must break".
68. l.230-231: "3d_g = 6u_g = 1 mod g, so the teeth divide every gear's period in ratio 1:2"; "Both
    letters of a gear point at its own home column".
69. l.232-233: "gear 5 is automatically at its coverage-maximal phase, leaving exactly floor(3L/5)
    columns for {7..q} in a fixed two-and-one alternation"; "every opening has at least one
    neighbour struck by gear 5".
70. l.234: "for every prime g>=7, g² = 1 or 19 mod 30, so a prime's square is always the upper
    member of a twin slot and a machine's first genuine strike lands on one".
71. l.235: "a gear can never touch an offset at which both −6i and 2−6i are non-residues".
72. l.236-237: "F_{j−1} = (F_j ∩ 5S)/5, so no field has a location rule the primes lack"; "F_j hits
    only the teeth of gears below P^{2/j} in the section under P²".
73. l.238: "a gear's two teeth are never adjacent, so k=c±1 is open for every gear <=y whenever c is
    struck by all of them". Lane C:
74. C1-C2 (l.268-269): "A gear of tier k+2 exceeds tier k's period, so inside any window of that
    period it has at most one multiple and strikes at most two pair positions"; "spanning begins
    exactly two tiers down".
75. C3-C4 (l.270-271): "on (C, C²] every strike of any divisor above the cut C is a home strike (n
    = p) or an echo"; "A pair left open ... is a twin prime pair".
77. C11-C12 (l.278-279): "any q-smooth-free prime gap in (Q,2Q] is a run of struck pairs, so the
    zone record >= that gap".
78. C14-C15 (l.281-282): "every gear is a core gear"; "the record is linear in the largest gear Q at
    fixed N, because the gear zone is [1,Q] not [1,sqrt N]; added gears keep merging blocks above
    the zone".
79. C16 (l.283): "every gear >= 5 leaves >= 3 slots, so the smallest top gears give a corridor,
    uniformly filled".
80. C19 (l.286): "counting/symmetry laws transfer, metric laws do not".
81. C24-C27 (l.291-294): piece law, matching lemma, loaded record rule "hence F_top = max such L",
    parity law.
82. C28-C30 (l.295-297): mex form "sharp hypothesis is F_top(G) < q', not q' > 2m"; hop collapse; "the residue mex becomes a next-prime".
83. C31 (l.298): "adding the next gear q' changes the prefix [1,W(q)] at exactly two columns (the
    twin column d_0, the square column W) and every non-initial run of the prefix is inherited
    unchanged".
84. C32-C33 (l.302-303): "two classes t_0, −t_0 fixed by g and P alone"; "base gears' forbidden
    classes of h are ±6^{-1}, independent of E and direction".
85. C36 (l.306): "being a tooth of q' is a congruence mod q', coprime to the lower period, so over
    the full period the flank-pair multiset at junctions equals that at all openings, doubled".
86. C37 (l.307): "b+_g + b−_g ∈ {a_g, g−a_g}; hence both-sides bar ... and umbrella bar".
87. C38-C39 (l.308-309): "the origin clump is its shadow"; "three gears share a position only if
    two do the same job".
88. C40 (l.310): "the two parity classes of [0,L) are two windows of ONE adjacent-teeth core
    wheel".
89. C45 (l.315): "|Bar(g)| = (g+1−χ(2)−χ(−2))/4, fixed by g mod 8". Lane D:
90. l.335-337: copy law, chain law, merge law ("every gap of M+q' is a gap of M or a merge of
    consecutive gaps of M whose interior openings q' strikes").
91. l.338-341: "a word is realisable iff no two equal non-zero letters are adjacent, and a word with
    a non-zero letter has exactly one consistent phase"; "J_max = L(M)+2"; "L_bare(M) <= PSORD(q'
    mod 210) <= 5, PSORD ∈ {1,2,3,5}, never 4"; "The merge depth L is fixed by q' mod 210, not by
    the engine".
92. l.342-347: attainment identity; "the flank openings are unstruck for free, so Q*_{J_max} is
    phase-free"; "The relaxation's whole overshoot is ONE FLANK SUBSTITUTION"; "Fusion lemma ≡
    budget inequality AND remainder R <= F(M)+q'".
93. l.350: "Local-pattern membership in D_k(M) is one covering problem over free per-gear phases
    (CRT independence); a YES certifies an explicit column of M".
94. l.357-358: "a glued 3-run is an adjacent PAIR bounded by F_2, never by F"; "the glue buys one
    column".
95. l.359-362: "Leg(v) = {g : g | 3v−1 or 3v+1}"; "the left tiling is the negated right tiling gear
    by gear"; "a junction is an ordinary opening ..., so the maximum flank sum at junctions IS
    F_2(M)"; "3a_g = g∓1, so two gears share an arc iff they are a twin prime pair ... every twin
    pair collides at (g+4)/3, the earliest possible".
96. l.366-367: "a distance names at most two primes"; "a gear beyond its umbrella contributes a bare
    domino at distance a_g, its size invisible".
97. l.369: "the machine's own twin gears make it a worse coverer than a free K-gear adversary".
98. l.370: "by CRT the re-phasing adversary never leaves the machine, F_shift = F(M), and a stretch
    is killable in residue space iff its length is below the record".
100. l.375: "every manifold law is stated in (smallest gear, gear count) only, so tier k+1 obeys
     them at its own split".
101. l.376-381, l.385: "the manifold is a DOMINO machine"; "the metric is fixed by q' alone, the
     record by m alone"; "the record is decided by the parity of the gear COUNT, not by gear sizes"; "a gear strikes both ends iff g = L+1 exactly"; "the solid triomino tiles, the gapped domino
     does not: the parity defect belongs to the separation, not the tooth count".
102. l.390-393: "one valve per family"; "a family (s,s') has no member before turn max(s,s')"; "a
     family's class mod 6 is fixed by its air"; inventory.
103. l.394-395: saturation (X); "no adversary on record has it".
104. l.396-398: "turn m of Q is the top slice of the window of the machine {5..y_m}"; "a frontier
     constant c at rung y_m certifies exactly the turns m < c"; "they stay the constants of every
     larger machine because new gears lengthen runs rather than precede them".
105. l.399: "on the PREFIX [1,W] the frontier is inherited exactly up the ladder".
106. l.400: Theorem (E), "the exception set is exactly the twin gear pairs on their home columns".
107. l.401-404: "a flip about a multiple of the product M of a gear set S carries the openness of
     every gear dividing 2a"; "a mirror that fits the window carries at most log2(q²) gears,
     silencing gears to X costs X#"; "a gear dividing the mirror never strikes the landing family"; "a landing t serves every machine sqrt t <= q < t−1, so the construction needs one landing per
     primorial".
108. l.405: "only the multiples rows paint (two teeth per period h) ...; only a painted run anchored
     at the zone start can stop the walk".
109. l.407-408: "the arriving gear adds only its square; a gear strikes p²+a only if −a is a square
     mod it; a kill needs a struck run from the square as long as the stretch".
110. l.409: "the struck set is the disjoint union over gears of g·R_g".
111. l.413-416: tooth rule; "A gear exposes nothing below its own square; its first non-echo strike
     is g²"; "which gears reach an offset is q-free ... no gear reaches every offset (5 blind at i ≡
     0,2 mod 5; 7 at i ≡ 3,5 mod 7)"; "gear g strikes offset i for exactly 2χ_g(i) residue classes
     of q mod g, never an odd number".
113. l.433: "the maps keeping all of q's gears are exactly the wheel's own symmetries mod q#, so
     they change nothing in the window"; "the depth k = L+1 is set by q' mod 210 while the thing it
     must bound is set by the engine"; "the counter line has every striking mechanic and never
     survives a stretch, so line 3 is independent of the mechanics of striking".
114. l.435: "every rate the machine has is exact while the step from a rate to a maximum is never
     available"; "the record escapes every such constraint by one column".
---

## The owner's words

1. l.3-6: "Owner's direction: re-read all work to date and surface the relationships between the
   striking patterns of gears acting alone and in sets, the slip between gear patterns, phase laws,
   and any rule for what the phase space of overlapping openings allows at any scale - pattern and
   shape rules, not counts."
2. l.260 (lane B closing lines; the asker is not named in the file): "Experiments asked for as
   pattern discovery but carried out as counts: structured_families.md 5-6, 8; fields.md 4 and 6;
   fields_construction.md R and S; square_vector.md 3-5; half_column.md 2.3-2.4; separability.md
   2.6 and 2.10; glue_covering.md 2.2, 2.4, 2.7; compatibility_chain.md 2.4-2.5, 5.1-5.2;
   chain_from_teeth.md 2.1-2.2; pinned_arithmetic.md 2.4 and 4.1; stacked_squares.md 4-5;
   gear5_lock.md R1 and R4; submachine_fibres.md R3 and R5." Nothing in the file records these
   being redone. No other sentence in the file is attributed to the owner.

## Open leads

1. l.11-16: the manager's one-line reading was "put to the owner 2026-09-20 23:30"; the file
   records no answer and no next step.
2. A17 (l.42): "the cloud doubles per gear and its placement is the whole open question"; the model
   is "verified to n=3" only.
3. A68 (l.93): composite root law "verified (13-window)" - one window.
4. A91 (l.122): "F(2,47) >= 354, F(2,53) >= 416" - lower bounds only, beyond the exact table to
   y=43.
5. A96 (l.127): "Covering conjecture N(L) <= P(1−d)^L" - named a conjecture; MEASURED only.
6. l.260: the 13 experiments "asked for as pattern discovery but carried out as counts" - listed;
   nothing later in the file returns to them.
7. l.260: "Vocabulary: "slip" appears nowhere in submachine_fibres, stacked_squares,
   structured_families or gear5_lock; the slip content sits in collision_laws.md ...,
   fields_construction.md K3 ..., short_letter_row.md:170 ... and separability.md:553."
8. l.327: "tier non-emptiness at height >= 2 is open".
9. l.327: "CutMono beyond the first step needed an external Chebyshev-type input" (rows C5 l.272
   and D l.374 give "PROVED kernel (cutMono_of_five_le)").
10. l.327: "The super machine whose window reaches the lower range is proved as a construction and a
    window statement ... and is a programme as an existence instrument: nothing in it produces an
    opening in the window".
11. l.327: "Strongest exact rule: top_machine_7.md L69, the loaded record rule" - named, no use
    stated.
12. C34 (l.304): band gears' forbidden classes - "no closed form".
13. l.397: "c = 1.25 proved gives turn 1 for every Q ∈ [30,1859]" under "PROVED with hypothesis
    (V8)"; the hypothesis is not stated in the row.
14. l.435 (face C): "with gluability the single measured exception" - the one exception to "the
    real machine is typical"; nothing in the file follows it.
15. l.435 (face E): "leaving the whole window, with its factor-four slack, as the only formulation
    that does not over-ask".
16. Rows left at MEASURED with no proof recorded in this file: J-run outer law (l.178, l.354); `N(v) <= F_2(M)` (l.356); flank identity (l.349, "3 rungs"); kill distance (l.371); independence
    law (l.406); the remainder `R <= F(M)+q'` (l.346, "11 rungs").
17. l.346: "the remainder is a real-teeth fact, failing on 8.6%/18.3% of budget-holding tooth
    families" - which real-teeth fact is not stated in the row.
