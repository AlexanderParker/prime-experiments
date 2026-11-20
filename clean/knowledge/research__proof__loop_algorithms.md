# research/proof/loop_algorithms.md

## Objects

- a2. Walk from home on mirrors, and its landing: "A walk from home on mirrors M_1, M_2, ... lands at -1 +
  2 (integer combination of the M_i)" (L14).
- a3. Phase and teeth: "A gear's phase at a column is the column mod the gear; it strikes the slot when the
  phase is 0 or gear - 2" (L17-18).
- a4. The pick-up walk, greedy (entry 1): "Visit the gears above the base in order; at gear g the mirror is
  {base, g}; choose the first (periods k in 1..K, direction) such that every gear visited so far, g
  itself and the base are off their teeth at the new column, and the column stays in [0, q^2]. Uses the
  walk's own phases, no primality." (L25-28).
- a5. The invariant: "every visited gear off its teeth" (L47, L234-235).
- a6. The pick-up walk with backtracking (entry 2): "Same invariant, depth-first search over (periods 1..3,
  direction), node budget 200000, machines 11 to 600 ... Not a rule: a feasibility check." (L39-40).
- a7. Rule C and Rule D (entry 3): "Rule C: descending; at gear g's step the periods k are chosen so the
  previous gear's phase lands at the centre of its open arc (k = (centre - phase) times the slip inverse
  mod the previous gear). Rule D: the previous two gears centred at once (k from the CRT of the two)."
  (L53-55).
- a8. The landing offset D and the slip (entry 4): "Every walk from home lands at -1 + 2D, open by
  construction exactly to the gears dividing D. Two flips about axes a1 and a2 give D = a2 - a1: the
  owner's slip, the difference of two mirror sizes (times periods) ... A blind walk is therefore a blind
  choice of D at most q^2 / 2." (L69-72).
- a9. The blind rules D1 to D6: "D1 the largest primorial at most q^2/2", "D2 the largest lcm(1..m) at
  most q^2/2", "D3 the largest factorial", "D6 the largest 2^a 3^b (D a multiple of 3)", "D4 the slip of
  the top two spiral steps, P (q - p) with p the prime below q (the difference of the mirrors {base, q}
  and {base, p})", "D5 the primorial spiral" (L74-81).
- a10. The slip families of entry 5: "the slip of consecutive pair j (S(j), j = 1..6)", "the first pair
  whose slip clears the window's start (W)", "the spiral over the top m gears (A(m))", "the slip across a
  gap of two gears (q - g3)" (L88-92).
- a11. Handing forward (entry 6): "Origin for machine q = the previous machine's landing (open to every
  gear up to p when it is a twin); one flip up about {2,3,q}, {2,3,5,q} or {base, q}, the fewest periods
  that put the landing above q." (L100-102).
- a12. The band, or base-open share: "a quarter to a third of the machines where it is in the window, which
  is the share of twins among the columns open to the base low in the window" (L93-95); "the share of
  twins among the base-open columns near its landing (a quarter to a third low in the window, less higher
  up)" (L114-116).
- a13. P_max and t (entry 10): "a pair of flips can carry at most the largest primorial P_max at most q^2 /
  2, and the landing is 2 t P_max - 1 with t free" (L152-154).
- a14. The descent's first-gap table: "one integer per primorial, the first t with 2 t P_max +- 1 both
  prime" (L155-156); the reach: "about 2 P_prev / p (the reach at the smallest machine)" (L161-162).
- a15. P_s and the descent: "B*g = P_s, the first primorial above q/2" (L370); "'descent' (landing 2 t P_s -
  1 with a t rule)" (L453).
- a16. The scoring pick-up walk (entry 13): "the move among periods 1..K and both directions is the one
  that keeps every visited gear off its teeth and maximises the smallest distance of any visited phase
  from its nearer tooth; if none keeps the invariant, the move with the fewest gears on a tooth. Deterministic; uses the walk's own phases, never primality." (L192-196).
- a17. The flex walk with two repair flips (entry 14): "the chosen move keeps every visited gear off its
  two teeth and, among those, leaves the next gear's step the most such moves ('flex'), ties by the
  largest distance of any phase from a tooth then the smaller move; after the last gear up to two repair
  flips about {base, s}, s a gear at most sqrt q, by the same rule over all gears" (L209-213); "Base with
  2 and 3 forced in" (L208).
- a18. A flip "on P": "Convention (owner): a flip 'on P' has its axis at P/2 from the origin centre,
  landing O + P; the pair map n -> 2a - n - 2 carries the gears dividing 2a = P." (L247-248).
- a19. The owner's chain (entry 16): "from the origin twin, base = the lowest gears with product at most
  q^2 that do not strike the origin ...; landing O + P; next machine = the larger (or smaller) member of
  the landing" (L248-251); "The family O + kP over the window at each machine" (L256).
- a20. The twin mex (entry 17): "TopMachineWalk.lean defines Res G x as the union over gears of the TWO
  offsets, of the left member and of the right, and mexS G x as the first j outside it"; the free regime
  "(every gear larger than twice the gear count)" (L269-272). The single prime's form: "the mex (the first
  residue missing) over the union of every gear's progression (-y) mod g + j g on the line" (L267-268).
- a21. The settle step (entry 18): "base = the carried gears (product P); the next gear g = the first
  prime not in the base; flip on P (landing O + kP) taking the first k whose landing is off g's two teeth
  ...; g joins the base; the machine grows." (L285-288). Two machine rules: "Machine = the newest gear"
  (L289), "Machine = the twin member found" (L293).
- a22. The family of settle-and-grow walks (entry 19): "72 variants: settle order ... x mirror ... x k rule
  (first k off the new gear's teeth; first k off the teeth of the new gear AND every previously settled
  gear; k = 1) x base rule ... x machine rule (newest gear; twin member). Chain from (-1, 1)." (L304-308);
  the second k rule is the 'keep' rule (L309, L320).
- a23. The gcd wall: "the base 210 exceeds the window (11, 121], the gcd wall" (L291-292); "the window
  allows one flip: the gcd wall" (L315).
- a24. The rule grammars (entries 22, 23): origins, mirrors, "Periods 1 to 3, both directions. 480 one-flip
  and 28800 two-flip fixed rules, each scored by the machines where it lands on a twin in the window"
  (L362-366); "1152 one-flip, 110592 two-flip and 46875 restricted three-flip rules" (L388-389).
- a25. Per-range constant: "a base-only offset, one landing per primorial range, its score a count of
  ranges" (L376-377); later "a lookup table keyed on a slowly varying quantity (the base, or sqrt q)"
  (L587).
- a26. The evolutionary search (entry 24): "Genome = origin rule + steps of (mirror rule, period rule,
  direction rule) from a grammar of machine quantities ...; no residue or primality test of a candidate
  column anywhere. Fitness: the streak of consecutive machines from q = 31 landing on a twin in the
  window, then the streak from 11, then the total, then fewer steps." (L400-405).
- a27. Macro steps (entry 25): "'spiral' over a gear set ..., 'descent' (landing 2 t P_s - 1 with a t
  rule), 'levels' (the recursive spiral), and flips with mirrors 3h, 6h, 30h, B*h for h the a-th gear
  above sqrt q" (L450-454).
- a28. Islands (entry 26): "Five populations, no migration, each with a membership rule enforced in
  fitness: spiral ..., spiral+flip ..., levels, descent, flips" (L474-477).
- a29. Residue-selection rules (entry 27): "hi_free (a gear above sqrt q whose phase is off its two teeth,
  so the flip about {3, h} cannot be struck by h: a provable step), hi_far ..., hi_mod6, hi_adj (2 P_s =
  1 mod h), hi_res ...; and period rules steering one named gear (k_avoid: the smallest k off that gear's
  teeth; k_center: the k centring its phase)"; "purity (1 without residue rules, as a tie-break)"
  (L520-526).
- a30. Settled-set mirrors (entry 28): "at the current column the gears whose phase is off their two teeth
  are settled; a flip may take the mirror B times the first (a+1) settled gears above the base
  (set_free), above sqrt q (set_free_hi), or all settled gears above the base whose product keeps the
  mirror at most q^2/4 (set_free_fit); such a flip carries every settled gear in it"; fitness term "the
  mean number of the machine's gears on a tooth at the landing" (L544-549).
- a31. Modes of entry 29: "Mode 'varying' (a genome whose landings coincide within every base range scores
  zero)" (L565-566); "Mode 'teeth' (mean gears on a tooth first)" (L573).
- a32. The distance fitness (entry 30): "Each landing scored by its distance in slots to the nearest twin
  inside the window (0 at a twin; outside the window, the window's width plus the overshoot); primary
  fitness the mean of log2(1 + distance), averaged per base range and then over the ranges" (L595-598);
  the "distinct-landings requirement (at least 80 percent of the machines must land on different
  columns)" (L611-612).
- a33. Field sets as one mirror (entry 32): "15 field sets (base, sqout, sqin, coltwin, colopen, col5,
  col7, twinL, twinR, solo, 1 and 5 mod 6, divisors of q - 1 and of q + 1, top three gears), the set as
  ONE mirror (the product of all its gears), plus every union and intersection of two sets and each set
  joined with the base" (L639-642).
- a34. Memory w (entry 31): "at each gear's step the period and direction are chosen so that the gear and
  the last w visited gears are off their teeth (w = 0: the flip's own gear only, a provable step; w =
  all: entry 14)" (L660-663); the carrying variant: "the mirror at each step is the base times the
  remembered settled gears that fit (product times sixty at most q^2), so those gears keep their phase
  without being checked" (L692-694).
- a35. Keeping move and keeping path: "taking the first keeping move (no flex scoring) and demanding a
  keeping path of depth d ahead" (L714-715).
- a36. The affordability limit, later the affordability wall: "targeted phase control is affordable only
  between gears whose product is at most q^2 / (2P)" (L63-64); "at the large gears the mirror 2Pg is a
  sizeable fraction of q^2 and one or two candidates fit" (L750-751).
- a37. The settle walk with the smallest base (entry 36): "Mirror {2, 3, g} at every step, 5 and 7 visited
  as gears, full memory" (L759-760).
- a38. The softer target (entry 38): "primorial spiral with the base bounded by q^e / 2, landing in (q,
  q#] and a twin by primality test" (L797-798).
- a39. Prefix and tail (entry 39): "The prefix = the free-regime steps; the tail = the gears below about q
  / 4.5 down to 5; the big gears stay in memory." (L805-807).
- a40. The last flip and its proxy (entry 40): "The last flip is about {2, 3, 5} from a column L open to 2,
  3, 5 (L = 11, 17 or 29 mod 30); candidates L +- 60 k inside the window. Proxy: 200 columns per q drawn
  from the window with the right residue." (L826-828).
- a41. The construction as it stands at the end of the range: "gears q down to 7, mirror {2, 3, g}, K = 40
  periods each way, memory every visited gear, score = keep all visited settled, then maximise the next
  gear's options" (L870-872; restated L884-886).
- a42. The final step's requirement: "among the eighty columns L +- 84k, one is open to every gear from 5
  to q" (L887-888).
1. Spacing route (E44, L896-898): "a gear h strikes at most 2K/h + 2 of the 2K candidates, so the prefix survives while the sum of 1/h over the visited gears stays below 1".
2. Free regime / proved prefix / first cut (E44 L901-907; E51 L1002-1004, L1014-1016): a keeping move exists "among 2n + 1 candidates when the n visited gears all exceed 2n"; the proved prefix "is then the first cut".
3. Carried primorial base (E45, L917-921): "A flip about {B, g} keeps the phases of every gear dividing B, so a carried primorial base would make the later steps immune to the small gears."
4. Last-stride family (E46, L930-936): "the last stride is tried over the first eight gears above sqrt q"; "a union of eight progressions with K = 4, that is sixty-four candidates".
5. Candidate family as a residue system (E47, L943-948): "family = 8 strides x 4 periods x 2 directions = 64 candidates"; "a family with K periods is a complete system exactly for the gears at most K".
6. Returning mirror (E48, L958-960): "Ending the walk on a column congruent to home modulo the tail primorial T inherits the tail gears' openness from the origin instead of re-earning it."
7. The trade (E48, L966-970): "candidates spaced 2M apart inside a window of length q^2 - q number at most (q^2 - q) / (2M). Carried gears multiply M; candidates need room; the two divide the same window."
8. Period law (E49 L982-985; E50 L993-996; E51 L1014): first "K about (ln q)^2 / 4", then "the walk's period law is K = (ln q)^2", then "K_n = max((ln q)^2, 2n + 1) at step n".
9. StepOpen (E46 L935-939; E52 L1024-1028; E53 L1044; E60 L1135-1138): the hypothesis that at a step "some candidate is open to every gear of the machine"; named in turn at the last step, "at ONE step, the first of the tail", "at SOME tail step", and again "at the tail's first step".
10. Tail and handover column (E52 L1020-1021; E53 L1032-1034): tail = "the steps after the first cut"; handover column = "a column of the lower window open to every gear the prefix has settled, and to 2, 3, 5".
11. The cut (E54 L1053-1057; E55 L1069-1072): "the visited gears exceed twice their number"; "The cut is where exact pigeonhole stops."
12. Settle by exclusion (E56, L1076-1078): "Keeping an unvisited gear's phase across a move 12 g k needs h | k ... so keeping a whole unvisited set U needs prod(U) | k".
13. Struck-class pair on a candidate line (E57, L1089-1091): on the line c + s k "the gear h strikes at k = -c a and k = -(c + 2) a, with a the inverse of s modulo h, so the two teeth sit a fixed distance -2a apart".
14. Keeping set H (E59, L1117-1119): "the whole keeping set H at its last step" of a prefix run without the lookahead term ("32 columns at q = 691").
15. The construction as a fixed procedure (E60, L1136-1138): "prefix (proved, the first cut) -> handover column -> one step of 2K candidates -> twin."
16. `Handover` (E61, L1147): "the walk's data at the handover (column, stride, period bound, top gear)".
17. One-flip locator (E63 L1186-1188; E64 L1206-1207; E65 L1214-1219): "from home, among the columns -1 + 12 g k d for eight gears g, k = 1..K and both directions, one is open to every gear of the machine"; kernel `oneFlip`, `OneFlipOpen`.
18. Teeth law on the one-flip family, entry 66 form (L1252-1258, later declared wrong at L1308): "k == 7 u (mod h) or k == 5 u (mod h), u = (72 g)^{-1} mod h".
19. Teeth law on the true family (E67, L1309-1312, L1325-1330): landing is a member, pair "(12 g k d - 1, 12 g k d + 1), column m = 2 g k d"; "a gear dividing the stride 12 g never strikes at all"; "every other gear h strikes at exactly two periods, k = v and k = -v modulo h, where v is the inverse of 12 g modulo h"; "the teeth are a SYMMETRIC pair about k = 0, and k = 0 is home."
20. Family with mirror {2,3,5} from the window's start (E67, L1358-1363): "the columns 2 g k d with the mirror {2, 3, 5}, periods from the window's start", start "k = q / 60".
21. Killer census by field ids (E68a, L1371-1380): "every composite member named by its field" (higher1:g, products:j, lower:g).
22. Primorial mirror (E68b, L1388-1389): "Mirror = every gear up to B".
23. The chain (E68c, L1401-1405): "A landing t = 2 B# k that is a twin pair lies in the window of every machine with sqrt(t) <= q < t - 1"; overlap condition "t(next) + 1 < (t - 1)^2".
24. Carry wall (E69, L1429-1435): "A landing at 2 M k inside (q, q^2] forces 2 M <= q^2, and every gear is at least 2, so the carried gears number at most log2(q^2)."
25. The certificate (E70, L1478-1494): chain with "each link as large as the chain condition allows - the largest twin centre below the square of the one before".
26. Multiplicative chain (E71, L1519-1536): flip about "the mirror whose product IS t / 2", candidates "t * j, j = 2, 3, 4, ..."; open statement "for every twin centre t, some j <= t - 3 has t * j a twin centre."
27. Enriching chain, greedy form (E72, L1565-1593): "at each step multiply by the smallest gear the landing does not yet carry, times whatever small factor is needed to land on a twin centre again."
28. Working multipliers (E73, L1618-1626): "every working j, not just the first".
29. Lucas certificate and Pratt tools (E74, L1652-1670): "a witness a of order p - 1 modulo p, checked by one square-and-multiply chain and one check per prime factor of p - 1"; generator gen_pratt.py.
30. Certificate-friendly chain (E75, L1708-1714): search "among the many admissible landings for one whose t - 2 breaks up under trial division into small factors and a certifiable cofactor".
32. The bridge (E77, L1770-1777): "if fewer good numbers lie below q than below q^2, then a good number lies inside (q, q^2] - for any decidable property."
33. The four stops, the single lever, the four requirements (E78, L1799-1834): stops = silence costs the primorial; composition intersects; the trade; pigeonhole ends at the free-regime cut. Lever: "the machine's only lever on a gear is divisibility."
34. Structured landings (E78, L1816-1818): "landings of the form 2^a 3^b - maximal algebraic structure, two gears carried".
35. Naming open by divisibility and by congruence (E79, L1857-1867).
36. Run bound, paired Jacobsthal j2 (E80, L1881-1885): "the longest run of columns in which none escapes every gear of a primorial".
37. Class statement (E81, L1922-1925): "Every mechanism the machine has names a column by a residue class."
38. Alignment at infinity, `WindowStatement` (E82, L1957-1978): "for every machine q, some column in (q, q^2] is open to the gears up to q."
39. Number systems with an infinite or top element (E83 L1995-2015; E84 L2032-2044; E85 L2066-2086): extended reals, profinite integers, hyperintegers, projective line, ordinals, surreals, wheel algebras.
40. One against two (E86, L2110): "a gear strikes ONE class of a single number, and TWO classes of a pair."
41. Free configuration against rigid configuration (E87, L2138-2141, L2158-2164): free = "each gear's classes are chosen independently of the rest"; rigid = "the one the integers actually take".
42. D(q) (E88, L2222-2223, L2241-2242): "the distance from q to the first twin above it".
43. Exact cover search (E89, L2263-2266): "can two classes per gear, chosen freely, cover every column of (q, q^2]?"
44. Poison machines (E89, L2282-2284): "q just below a multiple of a primorial, where the numbers k P# - j for small j carry small factors".
45. The machine's worst stretches (E89, L2293-2296): "a longest run of struck columns - the paired Jacobsthal length of that gear set, in the machine's units".
46. Failure condition at a cut (E90, L2324-2335): "a failure needs the gears in (P, q] to strike EVERY survivor"; required property "a strong positive correlation between where the big gears strike and where the small gears leave gaps".
47. The reduction to higher:g (E91, L2385-2388): "a block is exactly the union over g of the kills of higher:g (composites whose smallest gear is g) covering every column."
48. Pair interaction and lone killer (E92, L2440-2446, L2470-2473): both-struck columns against "the product of each gear's own measured kill rate on those survivors"; a square is a lone killer "exactly when g^2 - 2 is composite".
49. Triple and quadruple baselines (E93 L2492-2499; E94 L2535-2539): "the pairwise-consistent baseline, built from the three measured pair overlaps (Kirkwood's superposition)"; "the triple-consistent baseline (fourth-order superposition ...)".
1. The five many-body interactions (E95, L2587-2616): "A body is a gear; an interaction among gears is a relation between where their teeth fall". Listed: member coprimality; stacking bounded by size; joint strikes are one class; truncation ("a joint class appears in it a whole number of times, one more or one fewer than its share"); the cofactor recursion.
2. Adversarial residue vector (E95 L2628-2630; E96 L2642-2649): "For each gear h it fixes ONE number: the offset of the window's start from the gear's first tooth"; "the vector has one free entry per gear, the shift, with the tooth pair rigid".
3. Killing condition (E96, L2651-2652): "every offset t in the window's length is congruent to c_h or to c_h + inv(3) modulo some gear h."
5. Exact shift search (E96, L2670-2673): "moves only the shift, with the pair rigid".
6. Pure powers as members (E97, L2700-2715): a higher power "sits in three of the explorer's fields at once - `higher:g` ... `lower:g` ... and `products:k`".
7. The owner's five-step argument (E98, L2736-2757), ending "no finite set of gears above 3 kills every twin slot."
8. The stretch and the stretch rule (E99, L2776-2787): "the new stretch (p^2, q^2] is the only place the new gear could matter"; "a gear to come can do exactly one thing in the stretch it opens: close the column of its own square."
9. The conjecture in stretch form (E99, L2811-2814): "for every consecutive pair of gears p < q, the gears up to p leave an open column in (p^2, q^2] other than the square's."
10. Square-residue adversary (E100, L2822-2825): "the start column is (r^2 + 5) inv(6) modulo h ... The adversary at a stretch therefore chooses a SQUARE residue per gear, one of (h-1)/2 values, not one of h."
11. p's own vector and the killer set K_p (E100 L2848-2851; E101 L2898-2903): "it is (p mod h) for h up to p, one point of the space, fixed by p"; "p is a killer exactly when its own class lies in K_p."
12. Prime-compatible killer (E101, L2883-2885): a killer vector with no zero residue below p.
13. The rule set 1 to 6 and the location law (E102, L2939-2959): "a gear h strikes the member p^2 + a only if -a is a square modulo h".
14. The seventh rule (E102, L2978-2980): "a relation among the residues of one prime, p, against its own gears, holding for every p, strong enough to exclude the killer classes of its stretch."
15. Dead stretch, dead run, chain of handovers (E103, L2993-3031).
16. Rough member form and plugs (E104, L3038-3070): a member above p^2 and below p^3 that no gear up to p strikes "is a prime, the square of a prime above p, or the product of two primes above p"; plugs = "the products of two primes above the base".
17. The four killer concepts and the plan (E105, L3085-3088): "killer residue vectors, two-prime products, multiplicative interleave, truncation strays"; research/proof/killer_attack_plan.md.
18. Plug law (E105, L3090-3097): in (p_2^2, p_3^2] a member the gears up to p_1 leave open and p_2 strikes "is p_2 k with k a prime at least p_3".
19. Killer lift scan (E105, L3099-3102): "the squares x^2 that start a run of L columns fully struck by the gears up to P".
20. Plug position from the gaps (E106, L3128-3134): offset "p_1 (2 g_1 + g_2) + g_1 (g_1 + g_2)".
21. R(p) (E107, L3173-3175): "columns above p^2 to the first twin".
22. The owner's argument in four lines and the Survival lemma (E108, L3214-3231): "Survival: for every gear p with next gear q, some column strictly inside (p^2, q^2) escapes every gear up to p."
23. Straddling product and its square law (E108, L3241-3248): "(p - a)(p + b) = p^2 + (b - a) p - a b"; reaches offset o "only if (b - a)^2 - 4 o is a quadratic residue modulo p".
24. Program (a) base layer, (b) top layer, (c) the join (E108, L3250-3258).
25. The primorial family and the one fixed pattern (E109, L3264-3273): "the gears 7..p lay ONE fixed pattern on the t-line, and the machine p only selects the range [p^2/30, q^2/30] of it."
26. Exponent map (E110, L3322-3325): "a bound F(q) < C q^2 with C < 1/6 IS the target and more; C >= 1/6 or any exponent in (2, 4.27) implies nothing parity-sensitive."
27. Upper ladder for j_2 (E110, L3326-3334) and the rigid tools: record rule, loaded record rule, position frontier, record frame (L3337-3342).
28. Window form and stretch form (E110, L3362-3367).
29. `SurvivalInf` (E111, L3390-3393): the weak form, "stretches above every bound survive".
30. Counter-machine M_G (E112, L3437-3438): "G = P_+ u (P_- \ W): every prime = +1 mod 6, and every prime = -1 mod 6 EXCEPT the lower members of twin prime pairs."
31. Admissibility test (E112, L3461-3465): "delete the open columns from the line and rerun the argument; if it still goes through, it is wrong".
32. Abstract machine (E113, L3481-3485): "A LINE is a multiplicative set of fold survivors (numbers = +-1 mod 6) containing 1. Its GEARS are its irreducibles ... its COLUMNS are the pairs (6j-1, 6j+1) with both members on the line."
33. The seven angles (E114, L3524-3529): "free-phase cover / run bound, rigid record tools, mechanics alone, analytic, chain, the pins' arithmetic, bilinear switching".
34. Two layers of a stretch, plug run, K(p) (E115, L3540-3549): B = q^(2/3); base layer "gears 5..B"; top layer "gears in (B, p]"; "A dead stretch is a plug run"; "K(p) = the longest plug run."
35. Single-gear killer (E117, L3621-3624).
36. Kill distance d(p) (E117 L3633-3636; E119 L3755-3757): "the least number of gears whose rigid pairs must be re-phased away from the real phase to strike every column of the stretch"; "the Hamming distance, in gears, from the window at p^2 to the nearest window of the same pattern that is fully struck."
37. F_shift(p) (E119, L3721-3723): "the longest run [0, L) that SOME assignment of shifts to the rigid tooth pairs of the gears 5..p strikes completely".
38. Record certificate (E121, L3782-3787): ILP shift vector turned "into a window position x by CRT".
39. Square class S_g (E122, L3832-3834): "S_g = {-(a^2 - 1) 6^-1 mod g}".
40. Twin ladder, rung, centre coordinates, canonical path (E126, L3898-3906): "its own stretch is the columns 6c^2 + j, |j| <= 2c-1, centred on P(P+2) = (P+1)^2 - 1".
41. Rung tree and DepthHyp (E128, L3930-3936): "children of a twin centre s are the twin centres strictly between (s-1)^2 and (s+1)^2"; "the tree has a node at every depth".
42. Leaf (E129, L3950-3953): "a twin-free interval of length 4 sqrt N on a square".
43. Conditional map: cube ladder, chain form, AlmostAll (E130 L3958-3966; E131 L3971-3975; E132 L3980-3982).
44. Product forest (E133, L3987-3989): "windows ((s-1)(t-1), (s+1)(t+1)) for twin centres s <= t".
45. Regions between consecutive prime squares (E134, L4000-4003).
46. Parity-twisted companion sets (E135, L4007-4009): "both members even Omega and composite; both odd Omega and composite".
47. The exact ledger and the dichotomy (E136, L4017-4021): "r = |R_61| - T_61 + X_61".
48. Free covering route, CoveringHyp (E137, L4027-4032).
49. Field proof draft (E138, L4038-4043): lemma chain "the square-root rule, the widening rule (later gears never reach back), the exact shapes of the five fields, the no-permanent-covering rule with its reach, and the one lemma to establish - the window is never painted over".

## Laws, each with its status

- b1. Standing facts, status "(proved)" (L13): the landing "is -1 modulo the gcd of the mirrors: residue
  -1 is carried exactly for the gears dividing every mirror. To land in the window the gcd must be at
  most q^2 / 2." (L15-16); "a step about a mirror holding the gear moves its phase by 0, any other step
  by the mirror size mod the gear, with the step's sign" (L18-19).
- b2. The reach theorem (entry 21), status "Kernel proofs/MirrorWalkReach.lean (round 55, built, 0
  sorries, standard axioms)" (L341). gcdL_dvd_combo, gcdL_is_combo, multiple_reachable: "The reachable
  columns are exactly -1 + 2 G Z" (L342-345); landing_open_of_dvd_combo: "the landing is open to every
  gear dividing D" (L346); struck_reachable: "for a gear g coprime to 2G, some reachable column is struck
  by g: the walk guarantees nothing about g" (L347-348); gcd_le_of_in_window: "a landing inside (q, q^2]
  forces 2G <= q^2 + 1" (L349). "Closed statement: a mirror walk guarantees openness by construction to
  exactly the gears of its gcd, and inside the window that gcd is at most (q^2 + 1)/2, one primorial's
  worth." (L350-351).
- b3. The free-regime keeping move (entry 37), status kernel "proofs/MirrorWalkSettleFree.lean (round 57):
  strikes_iff_offA, resA_card_le, keeping_move_free: with the visited gears all larger than twice their
  number, a keeping move among 2n + 1 consecutive candidates exists, exactly." (L790-792).
- b4. The twin mex (entry 17), status kernel: "open_mexS and mex_form prove that x + mexS is open to every
  gear of G, and is the least such, in the free regime (every gear larger than twice the gear count);
  mexS_le bounds it by 2 |G|" (L271-273); the single prime's mex cited as "(R4.d.ii, kernel mex_form)"
  (L268).
- b5. The settle step: "provable: within three flips, the kernel's settle lemma; measured k = 1 or 2 at
  every step" (L286-287). The kernel file is not named here.
- b7. The last flip preserves gear 5 (entry 42): "The last flip's mirror {2, 3, 5} has move 60k, and 5
  divides 60, so the flip PRESERVES the phases of 2, 3 and 5: it cannot settle gear 5." (L862-863). By
  argument.
- b8. The affordability limit (entry 3): "Exact limit: a step about {base, g} can place another gear g' at
  a chosen phase only if 2 P g g' fits in the window, i.e. g g' at most q^2 / (2P), which is at least q."
  (L61-62). Stated as exact; by argument.
- b9. Beyond the square: "Beyond q^2 a column open to every gear up to q need not be prime (two factors
  above q), so the machine certifies nothing there" (L799-800). By argument.
- b10. The sub-machine's primorial: "the primorial of the gears up to sqrt q passes q^2 once sqrt q >= 11
  (recorded 2026-09-14)" (L151-152). Cited as recorded.
- b11. Base-only rules: "every rule whose D depends only on the base: its count over machines is a count
  of ranges" (L186-187). By argument. Measured, with range and exceptions as written:
- b13. Entry 2 (machines 11 to 600): "Descending: a walk exists at 68 of 105 machines"; "Ascending: none at
  any machine" (L41-45).
- b14. Entry 3: "Landing inside the window at 1 of 299 for C up, C alt, D up; 0 for D alt. Twin 0." (L57).
- b15. Entry 4 (665 machines, 11 to 5000): D1 "twin 15 of 665", D2 "95 of 665", D3 "6", D6 "13", D4
  "landing in the window at 426 of 665 ..., twin at 119 of those 426", D5 "73 of 665" (L74-81).
- b16. Entry 5 (665 machines): S(j) "twin 116 to 119 of about 420 in the window"; W "193 of 665"; A(m): "m =
  2: 119 of 426, m = 3: 75 of 665, m = 4: 213 of 622, m = 5: 67, m = 6: 167 of 655"; "107 of 576, 145 of
  618"; "198 of 631"; "168 of 663" (L88-92).
- b17. Entry 6: "twin at 22 of 562 landings in the window with {2,3,q}, none in the window with the larger
  mirrors" (L105-106).
- b18. Entry 7 (665 machines): "125 of 488", "168 of 663", "134 of 626", "215 of 596", "95 of 550", "63 of
  618", "142 of 601", "33 of 432" (L124-127).
- b19. Entry 8: "146 of 641", "64 of 221", "106 of 639", "91 of 664", "104 of 665", "64 of 554", "times 1 or
  2 by q mod 6: 306 of 662" (L132-136).
- b20. Entry 9 (639 machines, 121 to 5000): "{3, q} 55 of 639; {2,3,q} 61; {base, q} 31; {3, p} 54; ... 76;
  ... 76" (L144-146).
- b21. First gaps: "5#: 1, 7#: 1, 11#: 2, 13#: 3, 17#: 4, 19#: 12, 23#: 2, 29#: 8, 31#: 11, 37#: 2" (L157); "at every primorial to 37# that t is inside the reach of the smallest machine of the range" (L158); "lands on a twin at every machine to about 10^14 with ten stored integers" (L159-160); extended "1, 1,
  2, 3, 4, 12, 2, 8, 11, 2, 37, 12, 72, 14, 7, 130 for 5# to 61#" (L167).
- b22. Entry 11: eleven rules for t at 16 primorials; "No rule gives a twin at more than 3 of 16" (L172-173).
- b23. Entry 12 (665 machines): "10 of 660", "82 of 655", "64 of 663", "g_min squared 0 of 663", "P_max +
  P_prev 4 of 644; P_max - P_prev 116 of 665; P_max + P_prev + P_prev2 148 of 641" (L179-183).
- b24. Entry 13 (299 machines): "In the window at all 299 machines. Landing with no visited gear on a
  tooth, hence a twin: K = 3: 116; K = 5: 175; K = 9: 197; K = 15, 25, 60: 220 of 299."; "The 79 failures:
  the gear left on a tooth is 11 at 50 machines, 7 at 21, 5 at 6, 13 at 1, 3 at 1" (L197-200).
- b26. Entry 15: "561 machines, a twin in the window at all 561, no failure" (L226-227); addendum: "745
  machines, a twin in the window at all 745, no failure" (L241-242); "(860 machines over entries 14 and
  15)" (L233-234).
- b27. Entry 16: chain "(-1, 1) ... lands (5, 7) ... lands (11, 13) ... lands (41, 43) ... lands (251, 253),
  253 = 11 * 23. Three twins, then the chain breaks" (L252-255); family O + kP: "machine 7: 7 landings,
  twins at k = 1, 2, 4, 6; machine 13: 5 landings, twins at 1, 2, 3; machine 43: 8 landings, twins at 2,
  4, 5, 6, 8" (L256-258).
- b28. Entry 17, measured: "the twin mex gives the first twin above q exactly at every machine 11 to 5000
  (the 163 apparent misses are the machines where q itself heads a twin, which the mex, starting at j =
  1, skips); mex at most 28, median 5" (L273-276).
- b29. Entry 18: "Twins at the steps for 5, 7, 11, 17, 19 (by the unsettled gears' chance), struck at 13,
  23, 29." (L296-297).
- b30. Entries 19, 20: "Best: 7 twins, every variant with the 'keep' k rule and the newest-gear machine"
  (L309); "Twin-member machine: 4 twins at best" (L316); "Window of the old machine: 0 twins"; "Window of
  the new gear, base at most q^2/2: 8 twins, with or without the repair flip"; "Base at most q^2: 5
  twins" (L328-334).
- b31. Entry 22 (299 machines): "origin (17,19), flip B*g three periods up: 296 of 299; (41,43) with B*g
  twice up: 286; ... 265; home with B*g twice up: 222. Two flips add nothing above 296." (L367-369); "from
  17# on the landing 17 + 6 P_s is divisible by 17, the origin gear, at every primorial. (41,43) + 4 P_s:
  twins at 7# and 11# only, divisible by 41 from 41#." (L374-375). Addendum, machine-varying mirrors:
  "best 128 of 299 ...; then 105, 103, 96, 87. All in the base-open band." (L382-384).
- b33. Entry 24: first run "stalled at a streak of 6 (to q = 29)" (L408); second run "the streak reached
  420, every machine from 31 to 2999, total 424 of 426" with landing "11 + 2B (g4 + g1): ... 227 (base
  6), 1451 (base 30), 14291 (base 210), all twins, and 166331 at base 2310, not a twin" (L413-419); third
  form "best streak 21 sampled machines from q = 31, to q = 4363, total 24 of 98" (L426-427); fourth run
  "no change" (L433).
- b34. Entry 25: "landing 17 + 6 P_s, streak 229 machines from 31 to q = 4603, total 232 of 288" (L465).
- b35. Entry 26: descent island "streak 282 (every sampled machine 31 to 5981), total 287 of 288 ...
- b36. Entry 27: "the constant 11 + 2B(g_4 + g_1) again (streak 229 to q = 4603, total 233) ...; unchanged
  to generation 199. The residue-selection rules ... appear in no winner" (L533-537).
- b37. Entry 28: "the constant 11 + 2B(g_1 + g_4) at streak 229, mean gears on a tooth 0.59. The multi-gear
  settled mirrors appear in no winner." (L559-561).
- b38. Entry 29: mode 'varying' "best streak 54 (to q = 521), total 55 of 288 ... 269 (machines 31..113),
  419 (127..283), 569 (293..523), three twins; then 713 = 23 * 31" (L566-570); mode 'teeth' "the descent
  at t = 2, landing 4 P_s - 1: mean gears on a tooth 0.635, total 181 of 288 ..., streak 0" (L575-577).
- b39. Entry 30 (88 machines balanced over four base ranges): "best mean log2(1 + distance) 0.4155, twins 55
  of 88, streak 0" (L604-605); distinct-landings run "0.8912, twins 32 of 88, streak 4" (L615); long run
  "from 0.8912 to 0.8896 with the twin count falling from 32 to 27 of 88" (L622-623).
- b40. Entry 32 (1600 rules, 105 machines): "the base as the mirror from the top twin gear pair, entering
  period, up: 28 of 105 ...; base with the divisors of q + 1 from home: 28 of 105; the base from home: 21
  of 105; base with sqout (fits at 37 machines): 21 of 37; base with col7 (fits at 50): 21 of 50"; "5 to
  7 of 105"; "Downward flips and the top-three-gears mirror never land inside the window." (L649-654).
- b42. Entry 33 (210 machines to 3947): "Machines with a step lacking a d-keeping move: depth 1: 195 of 210
  (landings twins at 149); depth 2: 46 (twins 200); depth 3: 28 (twins 207 ...)" (L715-717).
- b43. Entry 34: "K = 15, flex rule: 27 of 210 (twins 207). K = 30, flex: 27 of 170 (twins 167). K = 60 and
  120 without the flex scoring ...: 152 of 170 (twins 130, 132) ... Previous gear carried in the mirror
  {base, g, g_prev}, K = 15: 148 of 170 (twins 133)" (L727-731); addendum: "with the lookahead enabled, K
  = 60 and K = 120 give exactly the same 27 machines and the same failing steps as K = 15" (L735-736).
- b44. Entry 35 (machines to 3000, K = 15): "Of the 80 steps lacking a keeping move, 77 have at most three
  of the thirty candidates inside the range [0, q^2 - 2] ..., and only 3 have more than three candidates
  all struck" (L745-749).
- b45. Entry 36, K = 15 (170 machines to 3000): "machines with a step lacking a keeping move fall from 27
  to 8 of 170 ... Landings in the window 169 of 170, twins 163." (L760-763). K = 40: "4 of 93, all toy
  machines (11, 13, 17, 23)" (L770). "In all, every machine from 29 to 2000 (294 machines): the settle
  walk with mirror {2, 3, g}, full memory and forty periods each way never lacks a keeping move at any
  step, and its landing is a twin every time." (L782-784). Exceptions: 0 from 29 to 2000.
- b46. Entry 38 (74 machines, 11 to 400): "e = 1: 13 twins, all inside the window; e = 2: 16, none inside
  the window; e = 3: 10; e = 4: 6" (L798-799).
- b47. Entry 39 (machines 401 to 997, 90; 3327 tail steps): "of 79.5 candidates in range: open to the small
  gears visited so far 55.2; open to the big gears 55.1; open to both, the keeping moves, 40.9; open to
  the small gears but struck by a big one 14.3. Tail steps with no keeping move: 0." (L807-809). Machines
  1009 to 1249 (36; 1938 tail steps): "42.7 keeping moves of 80 on average, never zero; but the MINIMUM
  over the tail steps is always at the last step, gear 5 ...: 3 keeping moves of 80 at q = 1019, 1039,
  1061, 1087; 4 at 1171; 5 to 8 elsewhere" (L814-817).
- b48. Entry 40 (proxy, 200 columns per q, K = 40; mean twins among eighty candidates, min, samples with
  none, K needed): "q = 500: mean 8.36, min 3, none 0 of 200; K needed 29"; "1000: 6.42, 1, 0; 31"; "2000: 5.28, 0, 1; 47"; "5000: 4.29, 0, 1; 43"; "10000: 3.71, 0, 7; 91"; "20000: 3.09, 0, 3; 54"; "50000: 2.60, 0, 11; 103"; "100000: 2.12, 0, 11; 71"; "300000: 1.98, 0, 33; 155"; "1000000: 1.55, 0,
  40; 133" (L831-834). "about 80 / (ln q)^2 twins among the candidates: 8.4 at q = 500 against the
  measured 8.36, 1.6 at 10^6 against 1.55" (L836-837).
- b49. Entry 41 (machines 907 to 1297, 57): "the first k with L +- 60k a twin has max 12 and mean 3.7; twins
  among the first eighty candidates: min 3, mean 8.56; the column before the last flip sits at 28.6% of
  the window on average" (L849-852).
- b50. Entry 42 (machines 900 to 1300, 57): "that column is open to gear 5 at all 57, and is already a twin
  at all 57" (L864-865); "Measured margin: 3 to 14 such candidates at machines near 1000, mean 8.6; first
  success within 12 periods at every machine 907 to 1297 and within 7 at the sampled machines 2003 to
  4889" (L873-875).
- b51. Entry 43 (machines 300 to 900, 92): "Stop at gear 7, lookahead over 5: twin landings 92 of 92, no
  failure; candidates at the last step open to every gear from 5 up: min 5, mean 9.37. Stop at gear 11,
  lookahead over 7 and 5: twin landings 33 of 92, though the margin is still min 4, mean 7.40" (L879-882).
Kernel (all stated "0 sorries" where the document says so):
1. `MirrorWalkInWindow`, `mirror_times_candidates` (L966-968; cited as round 56 at L1743).
2. `in_range_move`, `window_move`, `base_fits`, `stays_in_range` (round 56) and `keeping_move_free` (round 57) (L1239-1240).
3. proofs/MirrorWalkTheorem.lean round 59: `Handover`, `construction_twin`, `window_statement_of_stepOpen` (L1146-1151).
4. proofs/OneFlipLocator.lean round 60: `oneFlip`, `OneFlipOpen`, `oneflip_twin`, `window_statement_of_oneflip` (L1211-1224).
5. OneFlipLocator.lean round 61 (entry 66 form, replaced): `strike_iff_scaled`, `oneflip_teeth`, `oneflip_members` (L1260-1262).
6. OneFlipLocator.lean round 62: "`oneFlip` corrected to 2 g k d, `oneFlip_members`, `strike_iff_scaled`, `oneflip_teeth`, `mirror_gear_never_strikes`" (L1331-1333); measured "0 mismatches against division at q = 1000 and 5000, all gears, k = 1..80" (L1322-1323).
7. proofs/MirrorWalkChain.lean round 63: `chain_covers`, `window_statement_of_chain` (L1401-1405).
8. proofs/MirrorWalkCarry.lean round 64: `two_pow_card_le`, `carried_le_log`, `mirror_in_window_carries_le`, `uncarried_card` (L1431-1435).
9. proofs/MirrorWalkCertificate.lean round 65: `window_statement_below`, "every machine q with 11 <= q <= 128845108 has a twin prime pair inside its window (q, q^2]" (L1496-1500); `chain_covers_upto`, `window_statement_upto` (L1502-1504).
10. `mult_chain_window`, MirrorWalkChain.lean round 66 (L1529-1532).
11. `landing_gear_never_strikes`, `mult_carried_monotone`, round 67 (L1567-1571).
12. proofs/PrattTools.lean round 69: `cast_pow_eq_one_iff`, `sq_of`, `sq_mul_of`, `ne_one_of_mod` (L1657-1661); proofs/PrattCertificates.lean (L1668-1670).
13. `window_statement_below` extended: "11 <= q <= 16601062113221680" (L1676-1678); then six links, "11 <= q <= 275595263287044304869593048464768" (L1695-1702; "round 70" at L1763).
14. `keeping_move_free_sharp`, proofs/MirrorWalkSettleFree.lean round 71, "PROVED by decision procedure" (L1722-1726).
15. `small_gear_uncarried`, `free_regime_unreachable`, MirrorWalkCarry.lean round 71 (L1728-1733).
16. `gcdL_dvd_combo`, round 55 (cited L1742, L1806).
17. proofs/WindowFromCount.lean round 72: `exists_in_window_of_count`, `chen_window_of_count`, `chenPair_of_twin` (L1770-1777).
18. `silence_costs_primorial`, `primorial_le_of_silence`, MirrorWalkCarry.lean round 73 (L1800-1803).
19. proofs/LandingForms.lean round 74: `perfect_power_landing` ("the only landing that is a perfect power is 4, the pair (3, 5)"), `three_dvd_two_pow_add_one`, `not_prime_of_pow` (L1847-1855).
20. `openness_periodic`, MirrorWalkCarry.lean (L1864-1866; "round 74" at L1924).
21. proofs/JacobsthalWindow.lean round 75: `window_of_column_gap`, `window_statement_of_gap_law` (L1887-1892).
22. proofs/ClassIndistinguishable.lean round 76: `class_has_closed_column`, `no_class_of_twins` (L1928-1933).
23. proofs/AlignmentLimit.lean round 77: `open_columns_for_any_gears`, `no_column_open_to_all_gears`, definition `WindowStatement` (L1962-1976); `aligned_neighbour_factor` (L2012-2015); round 78 `gears_above_every_bound` (L2046-2048); round 79 `zero_not_invertible` (L2082-2084); round 80 `window_has_prime` (L2103-2105).
24. `top_gear_cofactor`, proofs/FailureConditions.lean round 84 (L2353-2356).
25. proofs/FieldBlocking.lean round 85: `square_is_upper_member` (L2397-2399), `lower_on_survivor_is_power` (L2402-2404); round 86 `square_lone_killer_iff` (L2470-2472).
26. Cited without being the subject: `mexS_le`, `mexT_le` ("the THREE-residue twin-candidate walk") (L2114-2116, L2186-2188); "no kernel lemma carries that exact single-tooth form". Stated by argument in the text (no kernel name given at the place stated):
27. Family misses L's own class mod h for every h > K (E47, L944-948); measured mod 5 at 76 of 76 machines 400 to 900.
28. Extra strides: "The factor A cancels" (E54, L1048-1054).
29. Best cut over all orders "is the largest n with the n-th largest gear above 2n" (E55, L1061-1064).
30. Exclusion bound "12 g prod(U) <= q^2" (E56, L1076-1078).
31. Tooth pair "fixed by h and the stride alone, the same for every column" (E57, L1089-1091).
32. Multiplicative chain condition: "t j + 1 < (t - 1)^2 whenever j <= t - 3" (E71, L1525-1527).
33. Total kill impossible: uncovered density "the product of (1 - 2/h) over the gears, which is positive" (E87, L2132-2134).
34. multiples field takes "its share 2/g of that set up to at most 2R strays" (E91, L2390-2395).
35. Project ladder, cited: "j2(p_n#) << p_n^(4.266+eps) by the fundamental lemma" (E80, L1894-1896). Measured (range and exceptions as stated):
36. Free-regime reach, K = n: q = 1000 "117 of 166 (70.5%)", 10^4 "940 of 1227 (76.6%)", 10^5 "7778 of 9590 (81.1%)", 10^6 "66148 of 78496 (84.3%)" (L903-906).
38. Every tail step has an open candidate "at all 79 machines" 200 to 700 (L1020-1023).
39. Tail first step is step 0 "at all 108 machines" 200 to 900 and at all 42 machines 901 to 1200: "150 machines in all, no exception" (L1130-1142).
40. Mirror {2,3,5}: "Every machine from 11 to 20011 has an open column"; "the fewest is 1 (at q = 11)" (L1346-1347).
41. Primorial-mirror landings B = 5 to 127: "All 28 consecutive pairs satisfy the chain condition, so these 29 landings cover every machine from 8 to 4.8 x 10^49" (L1407-1413).
42. Multiplicative step: "Over every twin centre from 12 to 20000 (340 landings) the smallest such j is 2 to 96, mean 15.2" (L1538-1540); sampled by size to 1e8 (L1542-1548).
43. Working multipliers, "all 80 twin centres from 12 to 3000": "No landing has none." (L1620-1628).
44. D(q) over "Every machine to 10^7 (664,575 of them)": "largest distance: 1722 at q = 9923987"; "largest against (ln q)^2: 7.79 at q = 850349" (L2222-2227).
45. Exact search: "no free configuration covers" at q = 11, 13, 17, 19, 23 (L2268-2273).
46. Rigid longest runs, gears 5..P: P = 7, 11, 13, 17, 19, 23 give 4, 6, 10, 17, 24, 33 columns (L2298-2304).
Kernel (stated "0 sorries"):
1. proofs/ManyBody.lean round 89: `no_gear_both_members`, `no_three_large_on_member`, `joint_strike_class` (L2590-2602); round 90: `teeth_separation`, "three times it is -1 modulo h" (L2645-2647).
2. proofs/FieldBlocking.lean round 91: `power_member_side` (L2710-2713).
3. proofs/AlignmentLimit.lean round 92: `open_run_lt_gear`, `open_run_after_alignment` (L2743-2749).
4. proofs/StretchRule.lean: round 93 `new_gear_only_square` (L2778-2781); round 97 `open_at_multiple_of_product` (L2997-2999); round 98 `rough_member_form` (L3038-3040); round 99 `plug_law` (L3090-3093); round 101 `kill_needs_run` (L3167-3169).
5. proofs/KillPositions.lean round 96: `strike_after_square_isSquare`, `square_neighbour_killers` ("only gears congruent to 1 or 7 modulo 8"), `next_lower_killers` ("only gears congruent to 1 modulo 4") (L2950-2957).
6. proofs/OwnerArgument.lean: round 102 `twins_unbounded_of_survival`, `product_kill_square_law` (L3220-3248); round 103 `survival_of_family` (L3267-3269); round 104 `SurvivalInf`, `survivalInf_iff_twins_unbounded`, `twin_of_surviving_stretch` (L3390-3395).
7. proofs/CounterMachine.lean round 106: `Line.SurvivalInf`, `Line.exists_gear_dvd`, `Line.gear_of_rough`, `Line.twin_of_surviving`, `real`, `real_gear_iff`, `real_column`, `real_survivalInf_iff`, `counter`, `counter_gear_iff`, `counter_never_survives`, `counter_not_survivalInf` (L3479-3503).
8. proofs/RigidShift.lean round 112: `window_realises_shift`, `shifted_pattern_is_window` (L3767-3773).
9. Twin ladder kernel (L3912-3919): TwinLadder.lean (`stretch_normal_form`, `members_of_column`, `twin_gear_strikes_centre_only`); LadderBase.lean (`open_in_every_block`, `card_open_ge`); TwinLadderTheorem.lean (`TwinCentre`, `Rung`, `LadderHyp`, `rung_gt`, `twinCentre_unbounded`, `twins_unbounded_of_ladder`, "NearTwinHyp -> LadderHyp"); LadderCertificate.lean + LadderPratt.lean (`canonical_ladder_six_rungs`, `twins_unbounded_of_ladder_above`, "the ladder hypothesis needed only for twin centres >= 10^47").
10. LadderDepth.lean `DepthHyp`; UniversalClearance.lean (L3934-3939); `two_strike_classes`, `parent_unique`, `leaf_is_sieve_data` (L3948-3951); "two composite-forcing identity families (kernel, TwinLadder.lean)" (L3939).
11. `RungPow`, `ChainHyp` (L3959-3962); proofs/LadderAlmostAll.lean "AlmostAll c delta eta -> ChainHyp -> twins unbounded" (L3970-3973); proofs/LadderShortInterval.lean (L3979-3981).
12. proofs/LadderProduct.lean: "LadderHyp -> ProductHyp -> twins unbounded with SixHyp -> ProductHyp" (L3990-3991).
13. proofs/LadderDichotomy.lean (L4019-4021).
14. proofs/LadderCovering.lean: "CoveringHyp -> window statement -> twins unbounded" (L4031-4032).
15. Cited from the record: kernel `loaded_record_rule`, "an iff" (L3338-3339); the record rule "kernel-checked at 17" (L3337-3338). Stated by argument or cited as proved elsewhere:
16. Truncation "is the ONLY source of deviation between coincidence and share" (E95, L2606-2609), a "named mechanism".
17. F_shift(p) = F({5..p}) "by the Chinese remainder theorem" (E119, L3725-3728); kernel-backed "at its mechanism" (L3774).
18. Adjacent-stretch phase shift, "Exact": "-(q - p)(q + p) 6^-1 mod g" (E125, L3881-3883).
19. Fold-mechanic Lemma 2.1 (E112, L3450-3451): "step 8 holds on a section of M_G iff the removed set keeps a twin lower inside it; 0 mismatches over 7,309 sections to 10^7."
20. Cited (E110): "F(M) - 1 <= A072753, equal at {5,7} only and strictly below from {5,7,11} on" (L3335-3336); "h_2(P(z)) >= (1.349 + o(1)) z log z"; the layered Erdos-Rankin bound, "so any h_2 = O(z (log z)^a) forces a >= 3" (L3343-3345); position frontier "R_min >= 3L at 8375 cells, the mirror law at 88 of 88" (L3340).
21. Plug-law size condition "p_3^2 < p_2^3 holds for every consecutive pair from 5 on" (L3093).
22. Bilinear switching "an exact identity E = 2D + Q, not an inequality" (period_scale.md 3.10, cited L3528-3529). Exact computations:
23. Rigid shift search, q = 11 to 37: "no residue vector kills" at all eight (L2675-2683).
24. Square-residue stretch search (L2828-2842): "some residue vector covers the stretch?" no at (5,7), (11,13), (13,17), (19,23), (23,29), (31,37); YES at (17,19), (29,31), (37,41), (41,43), (43,47), (47,53), (53,59), (59,61). Killer fractions (L2854-2859): 376 of 85,085 at 17; 0 at 19, 23, 31; 1,708,372 of 1,078,282,205 at 29; "p's own vector kills? no" in all five.
25. Prime-compatible killers: 0 at 17..19; 48,896 at 29..31 (L2888-2889).
26. Kill distance by ILP, "Every stretch 7 <= p <= 109, exact" (L3665-3695); "UNKILLABLE STRETCHES. At p = 7, 11, 13, 19, 23 and 31" (L3698-3700).
27. Single-gear killers, every p <= 3,000: "exactly two stretches have one - p = 17 ... and p = 41 ... and none from 43 to 3,000" (L3624-3626).
28. Rigid record ladder, struck runs: "1, 4, 6, 10, 17, 24, 33, 42, 57, 87, 90, 102, 117, 144, 160, 179 at p = 5..61; F(67) >= 209" (L3895-3896). F({5..53}) = 144 "NEW, certified" (L3803, L3807-3810); F({5..59}) = 160, "HiGHS proved 162 uncoverable ... and 161 uncoverable", certified in the addendum (L3845-3848, L3866-3869); F({5..61}) = 179, "180 and 181 proved uncoverable" (L3894-3895).
29. Square-class ILP against unrestricted, "every p from 7 to 83: the two answers agree at every p" (L3835-3837). Measured:
30. Stretches: "all 666 consecutive-gear stretches below q = 5000. None is twin-free." (L2805-2806); "2260 consecutive-gear stretches ... none is twin-free" to 20000 (L2864-2865).
31. Sampled killer fraction at twin-gear stretches, 200,000 vectors each (L2905-2915).
32. Location law on machines: "every actual killer lies in its eligible class" above 29^2, 101^2, 1009^2 (L2961-2966).
33. Killer lift scan, x up to 2,000,000 (L3104-3109).
34. Plug shares over 2260 triples: 0.124 / 0.166 / 0.155 / 0.197 (L3136-3142).
35. R(p), "every prime to 200,000" (L3173-3190).
36. Run at the square against random positions, p = 1009 to 19997 (L3282-3290).
37. Two-layer census, 2,259 stretches: top layer plugs 0.645 (L3552-3553); independence law over 4,266,465 base-open columns, "every bucket within 1.5 sigma" and "within 1.0 sigma" (L3596-3601).
38. Pure powers in the window at q = 1009 and 5003 (L2719-2721).
39. Record windows in the square class: "4/12, 10/13, 4/14, 11/15, 8/16 gears (overall 0.529)" (L3876-3877).
40. Adjacent stretches to p = 20,000: detrended "r = -0.020 for p > 2,000" (L3885-3889).
41. Twin ladder rung "holds at all 8,168 twin lowers to 10^6" (L3900-3901).
42. Rung tree: "1, 2, 5, 182 and 2,619,059 nodes at depths 0 to 4" (L3931).
43. Region census: "among 3,398 regions between consecutive prime squares to 10^9 none is empty" (L4000-4001).
44. Index law to 10^7: "maximum 0.6885 (ln s)^2, geometric tail" (L4011-4012).

## Regularities whose mechanism is open

- c1. The flex walk with two repair flips lands on a twin at every machine tested: "299 of 299" (L215),
  "at all 561, no failure" (L227), "at all 745, no failure" (L242). The document: "it is open to
  always keep the invariant" (L219-220);
- c2. The settle walk with mirror {2, 3, g}, K = 40: "every machine from 29 to 2000 (294 machines) ...
  never lacks a keeping move at any step, and its landing is a twin every time" (L782-784). The kernel
  covers the free-regime steps only; "the tail with the small gears is uncovered" (L793).
- c3. Tail steps with no keeping move: 0 of 3327 (machines 401 to 997) and "never zero" over 1938 tail
  steps (machines 1009 to 1249) (L807-809, L814-815). "Everything before it has margin" (L819); no
  mechanism given for the margin.
- c4. The gear-7 step's margin: "3 to 14 such candidates at machines near 1000, mean 8.6; first success
  within 12 periods at every machine 907 to 1297 and within 7 at the sampled machines 2003 to 4889"
  (L873-875); "min 5, mean 9.37" at machines 300 to 900 (L880-881); "Measured margin 4 to 14" (L888). Filed as "the twin statement on a progression of modulus 84 inside the window" (L890-891).
- c5. The walk's column before the last flip "sits at 28.6% of the window on average" and "tends to sit
  low in the window, where twins are denser" (L851-854). mechanism: open for why the walk's column
  sits low.
- c6. The band: every blind offset rule of entries 4, 5, 7, 8, 12, the machine-varying grammar (L382-384),
  the distance-fitness evolution (L619, L630-631) and the fitting field sets (L655-656) lands on a twin
  "at a quarter to a third of the machines where it is in the window" (L93-94). The document names the
  band "the share of twins among the columns open to the base low in the window" (L94-95); that share is
  not computed or derived in the range read.
- c7. The per-range constants hold for the first three to five primorial ranges: 17 + 6 P_s gives "197,
  1277, 13877 ..., the first three twins" (L371-372); 11 + 2B(g4 + g1) gives "227 (base 6), 1451 (base
  30), 14291 (base 210), all twins" (L418); 2B(g_1 + 4) - 1 gives "107, 659, 6299, 78539, 1261259, twins
  at the five bases 6 to 30030 (t = g_1 + 4 = 9, 11, 15, 17, 21 are gaps of those primorials' stripes)"
  (L489-491). Read as "coincidences" (L378), "Five ranges by chance" (L491), "happens to hit the first
  gap's neighbourhood for five primorials" (L496-497).
- c8. Two different rules land on the same number: "166331 at base 2310, not a twin (the same number as
  entry 23's second rule, since g4 + g1 = g2 + g3 = 36 there)" (L418-420). The arithmetic is given; the
  constant 11 + 2B(g_4 + g_1) is then found again by entries 26 (L493, L509), 27 (L534) and 28 (L555,
  L560).
- c9. The first gap t: "at every primorial to 37# that t is inside the reach of the smallest machine of
  the range" (L158); to 61# "the gap grows slowly; the reach ... grows as the primorial" (L168-169). "no
  rule found" (L163); "No rule gives a twin at more than 3 of 16" (L172-173).
- c10. Entry 13's count stops rising with the periods: "K = 15, 25, 60: 220 of 299" (L198). No remark in
  entry 13. Later, for the flex walk: "K = 60 and K = 120 give exactly the same 27 machines and the same
  failing steps as K = 15" (L735-737), which entry 35 reads as the affordability wall (L749-752).
- c11. Entry 13's failures by gear: "11 at 50 machines, 7 at 21, 5 at 6, 13 at 1, 3 at 1" (L199-200). The
  reason written is "the smallest gears above the base, visited last, where the joint constraint is
  tightest" (L200); nothing is said about the order 11, 7, 5.
- c12. The settle step: "measured k = 1 or 2 at every step" against "provable: within three flips"
  (L286-287).
- c13. The twin mex above q: "mex at most 28, median 5" at every machine 11 to 5000 (L275-276).
- c14. The owner's family O + kP: twins at 4 of 7, 3 of 5 and 5 of 8 landings at machines 7, 13, 43
  (L256-258). No remark beyond "k = 1 is the struck one" (L258).
- c15. Entry 39's two shares are nearly equal: "open to the small gears visited so far 55.2; open to the
  big gears 55.1" of 79.5 candidates (L807-808). No remark on the equality.
- c16. Entry 40: the mean twins among the eighty candidates follows "about 80 / (ln q)^2" (8.4 against
  8.36 at q = 500; 1.6 against 1.55 at 10^6; L835-837), and "any K growing like (ln q)^2 suffices in the
  measurement" (L844). The K needed is 29, 31, 47, 43, 91, 54, 103, 71, 155, 133 over q = 500 to 10^6
  (L831-834), described as "grows slowly" (L837).
- c17. The memory table: the streak "reaches the full run only when the memory holds every gear visited, or
  at least the last 144" (L684-686). The totals in the same table do not rise steadily with w (22, 25,
  58, 73, 67, 125, 83, 73, 160, 185, 199, 209; L681-683); no remark on that.
- c18. The same machines 61 to 89 appear among the failures of two different walks: backtracking finds no
  walk "at 11, 13, 17, 23, 61 to 89, 421, 431, ..." (L42); the flex walk lacks a keeping move at "q =
  11, 13, 17, 23, 61, 67, 73, 79, 83, 89, 127, 431" (L736-737). The document does not connect the two
  lists; entry 35 explains the second as few candidates in range (L745-752).
- c19. "g_min squared 0 of 663 (measured; reason: open established ...)" (L180-181); in the same entry: "The
  zero for g_min squared is no phenomenon ... those six happen to be struck" (L184-186).
1. Covered fraction "rises towards 1 like ln q / (ln q + 2)" (L902-907): measured 70.5 / 76.6 / 81.1 / 84.3% against "law" 77.5 / 82.2 / 85.2 / 87.4%; the law is stated, not derived, in this range.
2. Last stride: "Some choice of stride gives StepOpen at all 90 machines; each fixed stride works at 87 to 90 of 90; and the smallest working period over the choices is at most 4 at every machine" (L932-934).
3. Scaled family: "open candidates min 2 to 3 and mean 9.3 to 10.4 at every q, no draw with none" (L980-981); "the margin is flat in q" (L983).
4. K = (ln q)^2: no step lacking a keeping move at 145 + 85 machines (L993-994, L1004-1005).
5. Every tail step carries an open candidate at 79 of 79 machines (L1020-1023).
6. Handover margin "flat in q at about five open candidates" (L1041); 2 of 40 draws with none at q = 5000 (L1038).
7. The walk "can finish at the tail's very first step, every time" - 150 machines, no exception (L1131-1142); the text attributes it to the lookahead ("the lookahead removes the remaining risk", L1134).
8. One-flip margin "follows the number of candidates, not their arrangement" (L1199-1203); "The first open candidate is always at a small period (k = 10 to 19 at these sizes)" (L1204-1205).
9. Mirror {2,3,5}: "the first open period sits 0 to 27 past the window's start, mean 4.7" (L1346-1347); to two million the offset is "measured at 0 to 34 over that whole range" (L1349-1359).
10. Killer census: "the kills are almost all products:2 and products:3, and the smallest gear is nearly always a single power (higher1, not higher) of a gear just above the mirror" (L1382-1383).
11. Chain slack: "at B = 11 the period could have been 38 instead of 2, at B = 17 31796 instead of 4, at B = 23 1.2 x 10^8 instead of 2" (L1413-1415).
12. Certificate links: "Each was found within a few hundred columns of the square - the deepest search was 49508 columns at the last link" (L1493-1494).
13. Multiplicative chain: smallest j "30 or less in 89% of cases. The largest j used is 0.66% of the allowance" (L1539-1540); "The multiplier grows slowly (mean 12 to 92 across five decades)" (L1550).
14. Greedy chain: "The extra factor m stayed under 700 at every step" over 21 steps (L1605-1607).
15. Working multipliers: "the share of the allowance settles near 5 or 6 percent" (L1630-1631); "Between 58 and 100 percent of the working multipliers share a gear with the landing" (L1633; the text says this is "what the carrying rule predicts").
16. Longest struck run in the window "tracks (ln q)^2 rather than any power of q": ratio 1.60, 3.41, 3.95, 5.04, 4.34 at q = 101 to 2003 (L1903-1912).
17. Rigid against free: "the machine's own teeth leave about twice as much room as the best arrangement greedy finds" (L2153-2154); "about half as efficient at killing twins as an independently chosen one, at every size tested" (L2179-2180).
18. Annealed adversary "still never reaches zero, at any size, even though the sum of 2/h exceeds 1 everywhere" (L2215-2217).
19. Record D(q): "The worst distances grow like (ln q)^2 with a constant below 8" (L2230); power fit "D about 0.17 (ln q)^3.4" (L2252).
20. Exact search: for q up to 19 (and 23 in the table) no free configuration covers, "a fact about two classes per prime and the window's length, verified exhaustively" (L2276-2279).
21. Share of survivors struck by large gears: ratio to independence 0.81, 1.11, 1.03, 1.01 at q = 5003, "the same pattern at q = 1009 and 2003" (L2341-2347); "the top-cut ratio is flat at 0.8 from 1009 to 5003" (L2365-2366). The text gives `top_gear_cofactor` as the reason for the direction and says "The count it implies is not tight enough to forbid failure on its own" (L2357-2358).
22. higher:g on survivors: "Below sqrt q the field takes its share to three decimal places" (L2422-2423).
23. "For g above q^(2/3) every kill's cofactor is 1 or a prime (sampled, no exception)" (L2424-2425; attributed to `top_gear_cofactor`).
24. Pairs: with a gear below sqrt q "overlap exactly as independence says, to four decimal places" (L2457-2458); two large gears overlap "11 percent LESS than independence" (0.882 at q = 1009, 0.889 at q = 2003; L2451, L2455), "flat from q = 1009 to 2003" (L2465). The pattern "g2 p' - g1 p = 2 in primes" is named (L2463-2464); the 11 percent figure itself is not derived.
25. Lone-killer squares: "45 of 158 squares at q = 1009 and 75 of 290 at q = 2003" (L2473).
26. Triples: all-small 1.000; "two large gears: 1.02 to 1.03, a slight EXCESS of overlap" (L2515-2516).
27. Quadruples: "four large fields strike a common survivor column about once per machine" (L2565-2567).
1. Rigid shift search: "The fewest uncovered columns any vector reaches GROWS with the machine - 6, 3, 7, 6, 8, 14, 14, 21" (L2686-2688).
2. No stretch is twin-free: 666 below 5000, 2260 to 20000; "The fewest twins in a stretch is 2"; "among the stretches with p above 10000 the fewest is 147, at p = 10427"; smallest ratio "0.0185, at p = 19139" (L2805-2809, L2864-2869).
3. "p's own vector is never among them" (L2861-2862); "the machine's own vector is never a killer" (L3702).
4. "From p = 37 on, every stretch tested has a killer in the residue space" (L2844).
6. Location law: "about half the gears are eligible (4 of 8, 11 to 15 of 24, 77 to 87 of 167)" (L2962-2963).
7. "the CONSECUTIVE product falls short of the non-consecutive ones by a further quarter: 0.124 against 0.155 to 0.166" (L3147-3148); named by the text as "the bias in the residues of consecutive primes (Lemke Oliver and Soundararajan, 2016)" (L3152-3153).
8. R(p): "The records R(p) sit between 2 and 5 times (ln p)^2 across the whole range" (L3188); "The largest share of a stretch ever covered from its square is 0.32, at p = 19" (L3186).
9. "The run at the square is an ordinary run of the pattern" (L3292-3294).
10. Rigid record below the free one: "87 against 117 at {5..37}" (L3335-3336).
12. Independence of the layers "to within sampling error over four million columns" (L3602-3603).
13. Kill distance: "d = 0.33 to 0.67 of the twin count, 0.50 on average over the 20 killable stretches, with no drift from 37 to 109" (L3703-3705); a mechanism sentence is given, "about two twins per moved gear" (L3708-3711). Gears moved "always including the top gear or one near it in about half the cases" (L3705-3706).
14. Unkillable stretches at p = 7, 11, 13, 19, 23, 31 "by the pair shape and the lengths alone" (L3698-3700); entry 122 adds "(stretch longer than the record, entry 121)" (L3836-3837).
15. "F / (p ln p) rises from 0.3 at p = 13 to 0.69 at 53" (L3814); "the record grows by 15 to 27 per gear from 43 on" (L3858).
16. Twin ladder: rung holds at all 8,168 twin lowers; "the nearest twin at 6|j| < 20 (ln P)^2 and at least three twins per rung from P = 41" (L3900-3902); rough offsets "hold the rung's twin at index 4 on average (the lane's 1/delta^2 law), never beyond 23 to 10^5" (L3903-3904).
17. At fixed depth 61: "index 0.064 (ln s)^2 on average, max 0.598 (ln s)^2" (L3921-3922); to 10^7 "maximum 0.6885 (ln s)^2, geometric tail, cube envelope intact" (L4011-4012).
18. Rung-tree child counts "matching the generic 1.32 s/(ln s)^2 to 0.1% at depth 3 (mean 14,390 against 14,378)" (L3932-3933).
19. Canonical path "reaches a 417-digit twin lower in nine rungs", offsets "1, 4, 6, 77, 44, -829, 3605, 28145, -6965" (L3904-3906); tenth rung "j = -321,634" (L3947).
20. Product forest "has exactly three roots to 10^6" (L3989).
21. "The sub-Poisson spread of rung counts (0.82) is an interval property (control windows 0.79), falling with the window exponent (0.93 at x^0.3 to 0.74 at x^0.7)" (L3999-4000).
22. Region census: none empty of 3,398; "the gap-2 regions - the twin stretches - have the smallest counts and ratios" (L4000-4002).
23. A072753 "about 1.4 q ln q" is "below the q^2/6 columns of the window of q at every known q" (L4027-4029).
24. Adjacent stretches share "0 to 5 of them (2 at 1,207 of 2,259 stretches)" gears (L3883-3884).
25. Double plugs by one gear at both teeth ("509 x 12239 and 509 x 12241, 263 x 23687 and 263 x 23689 at p = 2477"); the text assigns them to "the self-feeding correspondence of research/proof/self_feeding.md, known" (L3592-3594).

## Construction arguments

- g1. What a mirror walk carries (L14-16): "A walk from home on mirrors M_1, M_2, ... lands at -1 + 2
  (integer combination of the M_i), so the landing is -1 modulo the gcd of the mirrors: residue -1 is
  carried exactly for the gears dividing every mirror. To land in the window the gcd must be at most q^2
  / 2." Completed in the kernel (entry 21). Where it stops: "the guarantee it can give ends at the base"
  (L356).
- g2. How a step moves a phase (L17-19): "a step about a mirror holding the gear moves its phase by 0, any
  other step by the mirror size mod the gear, with the step's sign". Stated as proved.
- g3. Greedy cannot keep the invariant (L32-35): "the small gears leave few open phases and each step
  offers only 2K columns"; "the constraint tightens by one gear per step while the choices stay at 2K".
- g4. Backtracking (L43-49): "no branch survives the small gears once they are all visited"; "Visiting the
  small gears first leaves too few open phases for the later steps' 2K columns."
- g5. Affordability (L58-64): "centring one gear costs k up to that gear, so the move is up to 2 P g g'
  where g' is the previous gear; with both gears large that exceeds q^2"; "the large gears can be held
  (zero slip inside their own mirror) but not steered".
- g6. A blind walk is a choice of D (L69-72, L82-83): "Every walk from home lands at -1 + 2D, open by
  construction exactly to the gears dividing D ... Every rule is open to the gears dividing D and blind
  to the rest."
- g7. Handing forward (L107-108): "the flip keeps only the phases of the gears in its mirror; the origin's
  openness to the other gears is not carried, and the accumulated moves outrun the windows."
- g8. The sub-machine's primorial cannot fit (L151-154): "Axis differences that are multiples of the
  sub-machine's primorial cannot fit: the primorial of the gears up to sqrt q passes q^2 once sqrt q >=
  11 ..., so a pair of flips can carry at most the largest primorial P_max at most q^2 / 2, and the
  landing is 2 t P_max - 1 with t free."
- g9. Base-only rules count ranges (L184-187): "D depends on the base alone, so the rule has one landing
  per primorial range ... its count over machines is a count of ranges." Used again at L370-377 and L393.
- g10. The flex walk's landing is a twin (L217-220): "Every landing is open to every gear by the walk's own
  check, hence a twin by the landing lemma".
- g11. The owner's chain (L249-251, L260-261): "a gear striking the origin cannot be carried: from (5, 7)
  the gear 5 carries its own zero"; "'One potential kill' holds only when exactly one gear lies above
  the base; from machine 13 on there are three or more, and the landing at k = 1 is decided by their
  teeth jointly."
- g12. The twin mex (L278-281): "the mex's value is the record of the gears' teeth on the stretch, not a
  formula. The free regime, where the mex is provably below the bound, needs every gear above the base
  to exceed twice their count, which never holds inside a window for the full gear set". Stops there.
- g13. Settle and grow (L298-300): "each settle step is provable and cheap; what cannot be done is to keep
  every settled gear settled without holding it in the base, and the base is bounded by the window
  (newest-gear machine) or the unsettled gears outnumber the settled (twin-member machine)."
- g14. The gcd wall in the 'keep' chain (L313-315): "The settled gears outside the base (11 to 23) are not
  carried by the flip on 210 and the window allows one flip: the gcd wall." Entry 20 (L332-337): "the
  two flips available inside the window cannot satisfy six gears' two teeth each"; "the base bound
  trades flips for carried gears one for one".
- g15. The reach theorem's consequence (L350-357): "a mirror walk guarantees openness by construction to
  exactly the gears of its gcd, and inside the window that gcd is at most (q^2 + 1)/2, one primorial's
  worth. Chains of windows change nothing: every landing of every chain lies in -1 + 2 G Z for the gcd
  of all mirrors used". Kernel. The exact line where it stops: "Any provable walk needs a mechanism
  other than mirrors to control the residues above the base, or a proof of the window statement itself."
  (L356-357).
- g17. Residue selection of one gear (L529-530, L537-538): "choosing the flip's own gear free settles that
  gear only, and the other gears take the landing at the usual share".
- g18. Residues as the fitness target (L578-581): "asking for residues rather than twins changes nothing,
  because a landing with few gears on a tooth is a landing that is a twin at most machines of its range,
  and the base-only landings are the only ones that hold a low count across a whole range."
- g20. Whole field sets (L645-648): "Every set larger than a few gears overshoots the window at one period
  ...: their single flips never land inside. Only the base, the divisor sets of q +- 1, the top three
  gears, and small intersections fit."
- g21. "a bounded memory succeeds only as far as the unchecked gears
  happen to miss."
- g22. Carrying in the mirror (L696-697): "Carrying enlarges the mirror and leaves fewer periods inside
  the window, which costs more than the checks it saves: the affordability limit (entry 3) seen from the
  memory side." Again L730-731: "the mirror grows by a factor g_prev and few periods stay inside the
  range."
- g23. The flex rule of entry 14 (scoring by the next step's options) is depth 2 with a
  preference, which is why it lacks a keeping move at 27 machines against 46 here."
- g24. The failing steps (L749-752): "at the large gears the mirror 2Pg is a sizeable fraction of q^2 and
  one or two candidates fit; when those happen to be struck there is no keeping move. Where several
  candidates fit, one keeps at nearly every step." Continued, not stopped: "shrink the mirror at every
  step to {2, 3, g} (P = 6) ... so that q/(12 g) or more candidates fit at every step" (L753-754); "the
  small mirror removes the affordability failures as expected" (L764); "The candidate count per step now
  runs from about q/12 at the top gear to q^2 / 60 at gear 5." (L766-767).
- g25. The free regime (L790-793): "with the visited gears all larger than twice their number, a keeping
  move among 2n + 1 consecutive candidates exists, exactly. Covers the descending walk's early steps". Kernel. The exact line where it stops: "the tail with the small gears is uncovered".
- g26. Beyond the square (L799-801): "Beyond q^2 a column open to every gear up to q need not be prime
  (two factors above q), so the machine certifies nothing there".
- g27. "the last step's margin is a handful and will shrink as q grows
  unless the periods grow with it".
- g28. Room against proof (L837-841): "The K needed grows slowly ... and stays far below what the window
  affords (K up to q^2 / 120). So the last step is never short of room; it is short of a proof that the
  progression L + 60k holds a twin below q^2".
- g29. The last flip cannot settle gear 5 (L862-869): "The last flip's mirror {2, 3, 5} has move 60k, and
  5 divides 60, so the flip PRESERVES the phases of 2, 3 and 5: it cannot settle gear 5. Gear 5 must
  already be open at the column before it."; "at the gear-7 step the score prefers candidates whose next
  step (gear 5) has keeping moves, and since the gear-5 move preserves 5, a candidate with any such
  option must itself be open to 5; being open to every gear from 7 up as well, it is a twin.
- g31. The
  exact line where the range's construction stops: "The requirement is the twin statement on a
  progression of modulus 84 inside the window." (L890-891). LANE 11 COMPLETE
1. Tail collapse (L907-911): the tail "always ends at the gears 5, 7, 11, ..., and those are exactly the gears whose teeth are dense on any candidate line. A single flip carrying the whole tail would need the mirror to hold the primorial of about q/4, astronomically past q^2 (affordability), so the tail cannot be collapsed into one step either."
2. Carried base (L917-921): "the base must satisfy 4 B q <= q^2, i.e. B <= q / 4, so the largest carried primorial is 30 at q = 503 and 210 at q = 997".
3. Family and its own class (L944-949): "the stride 12 g k is 2 g k mod 5, so k = 1..4 gives the four nonzero multiples and never returns to 0 mod 5".
4. Returning mirror (L960-962): "the landing must lie in the window, so 2T <= q^2: the inherited tail reaches only gear 13 ... and gear 17 ... beyond".
5. The trade (L966-970): "Every variant of the last eight entries has spent the window on one side or the other, and the product is fixed."
6. Extra strides (L1048-1057): "The factor A cancels: it multiplies candidates and strikes alike."
7. Visiting order (L1061-1068): "a gear left unvisited is not in the memory, so it does not raise the minimum; it only delays its own settling, and every gear must be settled before the landing."
8. Exclusion (L1076-1082): "12 g prod(U) <= q^2 ... The rest cannot be kept at all."
9. Fixed-shape pairs (L1089-1096): "a survivor exists unless the pairs cover every candidate."
10. One step's arithmetic (L1106-1109): "their residues mod 5, 7, 11 run through at most K values of a single progression in each modulus".
11. Prefix does not carry (L1160-1162): "the candidates are new columns and those gears strike 22.5 of 75.8 - the prefix's work does not carry to the next line, as the trade lemma says it cannot."
12. Bigger mirror is worse (L1285-1290, inside the voided entry 66): "it carries more gear phases ... but its stride spaces the candidates further apart".
13. Symmetric teeth (L1325-1331): "the mirror's own gears are open along the whole family, and every other gear places its two teeth as mirror images about home."
14. Fixed landing serving many machines (L1397-1399, L1417-1421): "once 2 B# exceeds q, the window starts at k = 1 and the first open period no longer depends on the machine at all"; "The mirror switches off every gear up to B by construction".
15. Carry wall (L1429-1430, L1464-1468): "Each gear carried divides the periods by that gear and removes exactly one gear from the dodge list."
16. Multiplicative chain (L1519-1527): "by the teeth law no gear dividing t / 2 can strike any of them"; "the bands overlap by construction".
17. Enriching (L1587-1590): "a gear h that does not divide t forbids the two classes j = +-t^{-1} mod h, and the smaller h is, the larger a share of the multipliers it takes."
18. What the machine cannot do (L1722-1745).
19. Four stops and one lever (L1799-1825): "A gear either divides the landing and is silent forever, or is live and strikes two classes."
20. Naming (L1857-1871): "Both levers are bounded by the primorial against a quadratic window, so both reach only the gears up to about 2 log2 q."
21. Classes (L1922-1938): "possible because 6M is invertible modulo p".
22. Alignment (L1957-1978): "the quantifiers do not commute".
24. One against two (L2099-2125): "Euclid IS the alignment argument."
26. Poison machines (L2289-2291): "the neighbourhood of a primorial multiple is where small gears are AT zero, which is the opposite of dangerous."
27. Failure at a cut (L2324-2335, L2351-2359, L2370-2372): "a large gear h has about q^2 / (6h) strikes to place and the survivor set is spread evenly over its h classes, so its best class beats its average class by a vanishing margin as q grows."
28. Field by field (L2385-2432).
29. Large-pair avoidance (L2461-2468): "the coincidence is a solution of g2 p' - g1 p = 2 in primes."
1. Five interactions (L2587-2626): "A block would need a sixth kind of interaction: a relation between the residues of ONE integer ... There is no such relation. The residues of an integer below the joint period are free".
2. "the truncation strays of every tuple ... would have to cancel a positive number that none of them sees."
3. The owner's five steps (L2736-2761): "after every common multiple the machine returns to the home configuration and the next smallest-gear-less-one steps are open."
4. A gear to come (L2776-2787): "The 'gears to come' cannot kill a slot near N; the slot is decided by the gears up to sqrt N, all of which are present when the window reaches N. Nothing later touches it."
5. One realisable vector (L2848-2851): "p is the only prime with that gear set. So the residue vector at the stretch is not chosen".
6. A prime's own vector (L2883-2885, L2898-2903): "a killer vector that uses a zero residue below p can never be a prime's"; "Nothing links them except size".
7. The six rules (L2939-2959).
8. Dead runs (L2997-3021): "no run of struck columns can span a full period"; "length is not what protects the stretch; POSITION is."
9. Later gears kill only in pairs (L3038-3070): "across the stretches above p^2 the gears above p never kill singly."
10. Plug law and lifts (L3090-3097, L3111-3117): "position permits".
11. Plug position (L3128-3134): "the plug is not free: it sits where the two gaps put it."
12. Dead stretch as a run from the square (L3167-3171).
13. The owner's four lines (L3214-3248).
14. One fixed pattern (L3264-3276): "positions fixed by h alone, the same for every machine."
15. Free against rigid (L3350-3360).
16. Core/tail split at the stretch (L3408-3417): "only the tail gears' ACTUAL positions matter, and those are the question."
17. Counter-machine and the admissibility test (L3437-3469): "The column (t, t + 2) of a twin lower t is not a column of M_G at all."
18. Independence in the kernel (L3505-3520): "The difference between the two lines is a single fact, `real_column`".
19. Plug runs (L3566-3571): "every top gear above 1309 has its two teeth at least (g - 1)/3 > 436 columns apart (teeth_separation), so it can plug at most once inside the run".
20. Single gears and the distance (L3626-3631, L3650-3655): "the cheap gears are the expensive ones, and the distance grows with the twins."
21. Every shift vector is a window (L3725-3731): "The re-phasing adversary ... never leaves the machine: every rigid killer it finds is a real position of the real pattern, at some other window."
22. Record against stretch (L3814-3821).
23. Adjacent phases (L3881-3884): "adjacent stretches see identical phases at exactly the gears >= 5 dividing (q - p)(q + p)".
24. Conservation law (L3940-3942): "each gear strikes exactly two of every g consecutive offsets".
25. Inheritance (L3996-3998): "a rung inherits from its parent only which offset classes are struck (phase lock, universal clearance), never how many".
26. Parity (L4009-4011): "the only fact that separates the twins is that the members of a twin centre are prime (they strike only the centre)."
27. Free covering (L4029-4031): "Whenever that holds, the actual gears cannot strike every column of the window and the unstruck column is a twin by the square-root rule".
28. Field proof draft (L4038-4043): "the widening rule (later gears never reach back)"; "the one lemma to establish - the window is never painted over".

## The owner's words

- d1. The charter: "Owner, 2026-09-15: the mirror action is the only provable way to bring residues along
  the number line; construct an algorithm that picks up all the required residues along a walk to
  guarantee an open flip in the window; define algorithms around these principles until one finds a twin
  in the window without secret knowledge about the opening." (L3-6).
- d2. "the owner's slip, the difference of two mirror sizes (times periods)" (L70-71).
- d3. Entry 16, "The owner's chain: origin twin, base flip, machine grown by a member" with "Convention
  (owner): a flip 'on P' has its axis at P/2 from the origin centre, landing O + P" (L245-248), and the
  phrase in quotation marks "'One potential kill'" (L260).
- d4. Entry 17, "The twins' version of the single-prime closed form (owner's suggestion, 2026-09-15)"
  (L265).
- d5. Entry 18, "Settle the next gear, then grow (owner's rule, 2026-09-15)" (L283).
- d6. Entry 19, "(owner: iterate walks of this kind; 2026-09-15)" (L302).
- d7. Entry 22, "(owner: not all combinations tried; 2026-09-15)" (L359).
- d8. Entry 24, "Evolutionary search over walk algorithms (owner, 2026-09-15)" (L398).
- d9. Entry 25, "Evolution seeded with the hand-built walks (owner, 2026-09-15)" (L448).
- d10. Entry 26, "Islands: the hand-built families evolved independently (owner, 2026-09-15)" (L472).
- d11. Entry 27: "Owner's clarification: the bar was on hunting landings by division; residue checks that
  choose a gear are allowed as long as the step does not test which landings are twins; a fitness term
  should favour genomes that reach the same output without residue checks." (L517-519).
- d12. Entry 30, "Eighth form: fitness by distance to the nearest twin (owner, 2026-09-15)" (L593).
- d13. Entry 32, "Single flips on whole field sets and their combinations (owner, 2026-09-15)" (L637).
- d14. Entry 36: "The method that got here (owner): read each failure on its own; the failures were the
  affordability wall, and shrinking the mirror removed them." (L785-786).
- d15. Entry 38, "The softer target (q, q#] (owner, 2026-09-16)" (L795).
The document reports the owner's input in paraphrase, not in direct quotation. Each item below quotes the document's sentence.
5. L1957-1960: "The owner's observation: home is open because at 0 every gear sits at residue 0, and the two neighbours are the one place no gear can reach - a gear striking them would divide 1. Carried to the limit: the primorial of all gears would put every gear at 0 at once, so its neighbours would be open to everything, hence a twin."
7. L2023-2027: "The owner's thought experiment: zero was accepted as a number and the negatives are the concept on its far side, so by the same standard admit a top number and a mirror side beyond it; then the neighbours of that top number would be open to every gear, with no new gears above it, and a twin would exist there. And the owner's own observation: that would also stop the positive integers, so the mirror-side member would not be a prime at all, and the conjecture would come out false."
8. L2062-2064: "The owner's point: zero also needed allowances - division by zero is undefined - and was adopted anyway; so infinity could be adopted as a number, with signed elements beyond it, and n/0 would become defined rather than undefined."
11. L2158-2164: "(Correction of framing, on the owner's note: the comparison is not structure against arithmetic. The machine's structure IS the arithmetic of the actual residues, looked at a different way - the same object, manipulated differently. ...)"
14. L2439-2440: "The owner's framing: the fields are the many-body property split into distinct parts, so the next part is pairs."
The document reports the owner in paraphrase. Each item quotes the document's sentence.
4. L2732-2757: "The owner's argument that no gear set kills forever", five steps, each marked TRUE.
7. L2935-2936: "The owner's redirection: not counts, structure - what set of rules could kill the machine's ability to continue, and are those rules achievable."
9. L3035-3036: "Asked how the gears up to subsequent primes would kill adjacent stretches, given that their kill zones are predictable and interleave with the lower gears' slip and congruence."
10. L3212-3218: "The owner's argument as the spine of the proof", four lines: "1. the machine always generates twin gaps; 2. sometimes a gap is blocked; 3. no mechanic of the machine blocks the gaps permanently; 4. therefore the machine generates twins without end."
11. L3318: "The owner is right that most of the ground under the survival lemma was covered earlier."
12. L3369-3370: "The owner's thesis that the mechanism is everything therefore has an exact statement: the survival lemma is provable, if at all, only from the rigid configuration".
13. L3433-3434: "the record's own test of the owner's claim, made on 2026-09-11 and not cited in the rounds since".
14. L3536-3537: "Branch opened from the owner's interleave claim (the kill zones of the primes are predictable and interleave with the lower gears)".
15. L3566: "That is the owner's 'each kills once' made exact for a plug run".
16. L4030: "the owner's window statement from a covering bound alone".
17. L4038-4039: "At the owner's direction the argument 'the machine always produces twin slots and no larger machine can kill them' is written as a lemma chain (research/proof/field_proof_draft.md)".

## Open leads

Limited to lines 1-892; lines 893-4043 were not read, so "not picked up" means not picked up before L892.
- f1. "a proof that the invariant 'every visited gear off its teeth' can always be kept, or that two
  repair flips always close a defect" (L234-235). Not produced in the range. The repair flips are not
  part of the construction as it stands at L884-886.
- f2. "Any provable walk needs a mechanism other than mirrors to control the residues above the base, or
  a proof of the window statement itself." (L356-357); again "What could: a mechanism other than mirrors
  that constrains the residues of the gears above the base, or a proof of the window statement by other
  means." (L445-446). No such mechanism is proposed in the range.
- f3. The one integer per primorial: "for every primorial P, some t at most about 2 P_prev / p (the reach
  at the smallest machine) has 2 t P - 1 and 2 t P + 1 both prime" (L161-162); "no rule found" (L163). After entry 11's eleven rules, nothing takes it up as a statement.
- f4. The tail of the settle walk: "the tail with the small gears is uncovered (recursive_walk.md, piece
  2)" (L793). Entry 39 measures the tail; no proof. Entry 41: "a prefix that settles every gear but 5
  (three quarters of it proved, the rest measured clean and with wide margins)" (L855-857).
- f5. The final step's requirement: "among the eighty columns L +- 84k, one is open to every gear from 5
  to q" (L887-888). Open at the end of the range.
- f6. K against q: "K must grow with q (no fixed K works ...), and any K growing like (ln q)^2 suffices in
  the measurement." (L843-844). The construction restated afterwards still reads "K = 40" (L870, L884);
  a K that grows with q is not built or run in the range.
- f7. Stopping at gear 11 with lookahead over 7 and 5: "the scoring only looks one gear ahead, so it does
  not enforce 7 and 5 together; the candidates exist, the rule does not pick them" (L882-883). A rule
  that enforces two gears ahead is not tried in the range.
- f8. The residue failures of entry 36 at K = 15: "at 1471, 1861, 2819, 2843 one step has more than three
  candidates in range and all are struck (a residue failure)" (L762-763). The K = 40 verification covers
  "every machine from 29 to 2000" (L782-783); 2819 and 2843 lie above it and are not reported at K = 40.
- f9. Machines above 2000 for the final construction: full verification stops at 2000 (L782-784); beyond
  it only "within 7 at the sampled machines 2003 to 4889" (L875), with no table.
- f10. Entry 31's evolution: "The run continues to see whether evolution finds a smaller memory with the
  same streak." (L674-675); then "the evolution itself was killed twice by the system's memory watchdog"
  (L678). The question is answered by the direct measurement (L681-686), not by the evolution.
- f11. The search in entry 2 ran "within the budget" of 200000 nodes and on machines 11 to 600 only
  (L39-43); not re-run with a larger budget.
- f12. Lookahead was measured "to depth 3" only (L716-721).
- f13. "The first defect appears at every stage of the walk, most often in the last fifth." (L201). Not
  taken further for the scoring walk of entry 13.
- f14. "It is the stack locator of 2026-09-15 and the repair walk of 2026-09-13 in closed form: the same
  object" (L276-277). Named; not developed in the range.
- f15. "the kernel's settle lemma" (L287): the kernel file is not named in the range.
- f18. "the affordability limit is a fact to build with" (L65): picked up (L696-697, L733, L750-754,
  L764). Listed here only to record that it was picked up.
- f19. As written: entry 32 precedes entry 31 (L637, L658); entry 30 says "the landing t + 2 P' takes
  fifteen values" and "Six twin entries of fifteen" while eleven values are written out, six twins and
  five not (L607-610); "the level-1 landing E_1" (L143) is used in entry 9 without a definition in the
  range; "three quarters of it proved" (L856) is stated without a count in the range.
- f20. The runs marked "running", "launched" or "continuing" (L410, L423, L461, L481, L497, L531, L552,
  L573, L602, L620) each have a result paragraph later in the range (L412, L425, L463, L483, L499, L533,
  L554, L575, L604, L622). The "Next" lines of entries 34 and 35 (L733, L739-740, L753-754) and "measured
  next" / "follows" of entries 36 and 39 (L774, L812-813) are each picked up by the next paragraph or
  entry.
1. L1139: "Extension to machines 901 to 1600 running." Only 901 to 1200 (42 machines) is reported (L1141-1142); 1201 to 1600 is not reported in this stretch.
2. L1112-1113: "the tail's covering question is entered where the prefix leaves it." The settle walk is then set aside at entry 63.
3. L1245-1248: "the next line of attack is ... the gears that strike the family: which gears can strike how many of the (ln q)^3 columns, and whether their striking classes can be shown to miss one." Entries 66 to 68 take up the teeth law and killer census; the "shown to miss one" part is not reached.
4. L1300-1304 (in the voided entry 66): "The question that decides the open statement is whether the map h -> u_h can be shown to leave a k uncovered". Entry 67 restates the teeth as k = +-v but does not return to this question.
5. L1711-1714: the certificate-friendly chain, "the way to keep the certificate climbing". Not run (L1718-1719).
6. Attempted in entries 79 to 81; ends at L1940-1944.
7. L2155-2156: "Both fractions fall slowly with q, which is what a proof would have to control."
8. L2180-2181: "That gap between the rigid configuration and the free one is where a proof would have to live."
9. L2192-2197: window's first column off by one in run_gap_window.py, adversarial_window.py, chen_window.py: "Not rewritten retroactively; recorded here."
10. L2218-2220: "Whether an exact search would find a cover at q = 29 ... is open and would be the next step". Entry 89 runs it to q = 23; at q = 29 (L2274): "still running in the background ... left to finish on its own". No result reported in this stretch.
11. L2377-2378: "What is not on record is a proof that it is impossible at every q".
12. L2424-2425: cofactor "1 or a prime (sampled, no exception)" for g above q^(2/3); sampled only.
13. L2518-2520: the pure three-body term for three large gears "sits on counts of 42 and 31 where the statistical noise is itself about 15 percent"; L2554-2557: quadruple rows "below measurability".
1. L2688-2690: "the exact frontier of the rigid search stands at 37 until the search is compiled."
2. L2928-2931: "nothing on record turns that into an exclusion. The 17..19 exclusion shows the shape such an argument would have".
3. L2978-2984: the seventh rule, "not among the six".
4. L3250-3258: program (a), (b), (c). Entry 109 says the steps were "run on the primorial family"; no result is reported for "(b) ... the residues d^2 - 4 o that occur for the differences d the stretch admits" or for "(c) ... a structural question about square residues modulo p and modulo the base gears".
5. L3373-3375: "one exact h_2(p_n#) beyond p_n = 73". (The other half, an exact rigid record at and beyond 59, is met in entries 123 and 126.)
6. L3467-3469, L3519-3520: "The pin at p = 29 ... the record found no general form of it." Entry 117 takes up "structure at the pins of single gears" and ends at L3657-3661.
7. L3761-3763: "the square's window is short enough to be killable in principle; and it is not killed".
8. L3827-3828: "No relation between the two sets is on record, and entries 105 and 109 measured none."
9. L3896: "F(67) >= 209", no exact value.
10. L3900-3901: "holds at all 8,168 twin lowers to 10^6 (run to 10^6 pending; to 200,000 done)"; L3920 then says "Measured: the rung at every twin lower to 10^6".
11. L3922-3923: "the depth-sqrt(s) supply is conditional on F(x) < 2x^2/3 (open)".
12. L3924-3926: "The open node in both vocabularies: every twin centre s has a twin among its first C (ln s)^2 61-rough offsets ...; weakest: a twin pair between P^2 and (P+2)^2."
13. L4003: "A formalist lane is putting RegionHyp -> LadderHyp -> WindowHyp into the kernel." No completion reported in this range.
14. L4017-4019: the covering attempt "locates the gap as an integer statement about the gears above s/3 (... 256 against 100 at s = 10,008)".
15. L4020-4021: the dichotomy's two hypotheses, "consecutive twin centres are never both leaves" and "no twin centre has exactly one rung"; their status is not stated here.
16. L4032-4034: "This is the one route on the tree whose obstruction is not parity."
17. L4043: "Next: an exact statement for two rows (E2)." The file ends here.
18. From stretch 1, still not reported by the end of the file: the free exact cover search at q = 29 (L2274) and the tail-step extension 1201 to 1600 (L1139).
19. Figures that differ between entries with no note: kill distance at p = 11 is "2" in entry 117 (L3640) and "none" in entry 118 (L3671); at p = 37 it is "5" (L3647) and "4" (L3678), while L3667 says "the search of entry 117 confirmed where it finished". Stretch 17..19 has "12" columns at L2832 and L2995, "11" at L3642 and L3673. The window of q = 23 has 87 columns at L2273 and 84 at L2680. Entry 118 cites "entry 105's threshold" for killability from p = 37 (L3701) and "killable from p = 17 (entry 105)" (L3714); the tables are in entry 100.
