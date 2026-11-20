# research/proof/exhaust_1.md

## Objects

1. **The exhaust** (L3-6): "the exhaust is the only object of the three with no measurement and no branch document; every number ever quoted about a tier above the wheels is a top-machine number read at a raised split."
2. **The cuts** (L195-205, L266, L272-274): `cut_0 = q`, `cut_1 = q#`, "`cut_2` is the product of the primes in `(q, q#]`", "`cut_3 = ` the product of the primes in `(30, 215,656,441]`" at `q = 5`; in general `cut_{k+1} = prod { p : cut_{k-1} < p <= cut_k }`.
3. **`CutMono` (O-X1)** (L14-15, L262-264): "carried as a hypothesis in the kernel with the note \"the attack is to find the right elementary form\""; the hypothesis `CutMono q k` that the cut sequence does not fall (`cut_1 <= cut_2?` column, L195).
4. **Tier 3 at base `q`** (L27-28, L122-123): "tier 3 at `q = 5` - gears above 30"; at `q = 7` "the primes in `(210, cut_2]` with `cut_2` about `3.7 x 10^79`".
5. **Tier-3 wheel** (L108-116): "a tier's first gears; the full tier is not enumerable and is not needed, because every wheel law is stated in `(q', m)`". Wheels used: `31, 37, 41, 43` (q = 5), `211, 223, 227` (q = 7), `2311, 2333` (q = 11), control tier 2 `7, 11, 13`.
6. **The loaded exhaust on a range** (L120-122): "tier 3 at base `q` restricted to the gears that act on `[1, N]`, i.e. the primes in `(q#, Q]` with `Q` the largest gear used (`Q = ` the largest prime below `sqrt(N)`)."
7. **The three gear zones of a range** (L39-40, L291-294): "repeating, non-repeating, silent"; repeating `g^2 <= N`, non-repeating `sqrt N < g <= N/2`, silent `g > N/2`; "the zones are defined by the **range** `[1, N]`, not by the tier."
8. **Home strike and echo** (L319-320): "its home strike at `n = g` (present iff `g <= N`); every other strike of `g` is an echo of a strictly smaller gear".
9. **Neither-home-nor-echo strike** (L47-48): "The first strike that is neither needs two gears above `Q` on one number".
10. **The shield** (L136, L155-156): "singleton at `-1` (the shield)"; "one gear's open residues form two arcs, `g - 3` and the singleton `{-1}`".
11. **The step-2 chain on the single cycle** (L163-164): "the **single** cycle `0, 2, 4, ..., W - 1, 1, 3, ..., W - 2` - the period `W` is odd, so doubling is a full cycle."
12. **Admissible number (L57's zone rule)** (L182-183): "for `n <= Q^2`, `n` is admissible iff `n = s P` with `s` `q#`-smooth and `P` either 1 or a prime above `Q`."
13. **Smooth zone and `F_smooth`** (L349-350): "the record of the smooth zone `[1, Q]` (the largest gap of the finite `q#`-smooth pair list, L47's form)".
14. **Quiet zone and `F_quiet`** (L351): "the record of the quiet zone `(Q, Q^2]`"; its dyadic strata, bottom stratum `(Q, 2Q]` (L409, L417-418).
15. **Family `(1, 1)`** (L42-43, L405-406): "that tier's family `(1, 1)`, the twin primes above its top gear"; "does not depend on the split at all".
16. **The smooth-pair list** (L370-384): pairs `n, n+2` both `q#`-smooth below `Q`; the `q = 5` list "saturates".
17. **The window `(Q, Q^2]`, below the cut `[1, Q]` with `Q = q#`, above the window `(Q^2, Q^3]`** (L428, L433, L450).
18. **The exhaust's depth** (L474-476): "the number of its gears that can sit on one number - is at most `floor(log_{p_1} x)`".
19. **The exhaust's share** (L480-481): "The fraction of the machine's open pairs above `Q` that are not twin primes - the fraction the exhaust still has to kill".
20. **The crossover height `Q*(C)`** (L629-632): "`Q*(C)` such that for `Q > Q*(C)` the largest gap of the `C`-smooth pair list below `Q` exceeds the record of `(Q, Q^2]`."

## Laws, each with its status

1. **X9 self-similarity, measured** (L493-498; table L134-146): every wheel law L1, L2, L3, L4, L5, L6, L7, L9, L10 (ceilings and counts), L15 "holds verbatim for a tier-3 wheel with its own `(q', m)`". Status: measured, "4 wheels ..., full periods, 18,095,756 residues, 15 law checks each, **0 exceptions**"; "Proof: each law's proof in `top_machine_1.md` mentions only `q'` and `m`."
3. **X11 zone laws at a raised split** (L517-521; L173-189): L46, L57, L58, L4 (no gap 4), L10's two ceilings "all hold with `C = q#`". Status: measured, "4 machines, `q = 5, 7`, `N = 10^6, 10^7`; 21,669,556 cells for L57; **0 exceptions.**"
4. **Lemma A (dyadic product bound)** (L234-242): `prod { p prime : a < p <= b } > a^t * 2^{t(t-1)/2}` when `2^t a <= b`. Status: proved in the document from Bertrand's postulate.
5. **Lemma B (the step)** (L244-256): `a >= 5`, `b >= 4a` implies `prod { p : a < p <= b } > b`; with `a >= 16` or `b >= 8a`, `> 4b`. Status: proved in the document.
6. **X12 `CutMono` from `q = 5`** (L258-274, L523-526): "For every prime `q >= 5` and every `k >= 1`, `cut_{k+1} > 4 cut_k`." Status: proof written in the document ("Written for transcription", L232); "Ready for transcription" (L605); kernel already has `cutMono_one` for `cut_0 <= cut_1` (L263). Stated consequence: "the theorems `stack_eq_primesLE`, `exhaust_gear_gt_cut`, `exhaust_silent` and `stack_open_iff_twin` become unconditional at `q >= 5`" (L286-287).
8. **Sharp threshold of the elementary lemma** (L220-230): "Over `a = 2..3000`: for `a >= 5` the largest failing `b` never reaches `4a`; the maximum ratio is exactly 2.0000, attained only at `a = 5` (`b = 10`)." Status: measured.
9. **Cut values** (L195-209): `cut_2 = 215,656,441` at `q = 5`; "`cut_3` at `q = 5` has 93,651,247 digits"; `pi(cut_2) = 11,896,487`. Status: computed (segmented sieve; `theta` to double precision, L103).
10. **X14 three gear zones, exact closed counts** (L534-538; table L294-299): incidence count `= sum_{g <= sqrt N} floor(N/g) + sum_{sqrt N < g <= N/2} floor(N/g) + (pi(N) - pi(N/2))`. Status: "4 ranges, identity exact."
11. **X15 redundancy lemma, range form** (L315-332, L540-544): "any integer `g` with `g^2 > N` strikes on `[1, N]` only its own number and echoes of strictly smaller gears; no primality of `g` is used". Status: proved in the document; "7,357,725 strikes at `N = 10^5, 10^6, 10^7`, **0 exceptions**"; "Ready for the Formalist as a range companion to `exhaust_home_or_echo`" (kernel form, L334).
12. **X16 silent gears in pair coordinates** (L546-550): "A gear `g > N/2` touches exactly the two pair positions `g` and `g - 2` of `[1, N]`". Status: proof given; "5,019 silent gears at `N = 10^4, 10^5`, **0 exceptions.**"
13. **Echo share above `sqrt(N)`** (L301-308): 80.84%, 85.16%, 88.05%, 89.99% at `N = 10^4..10^7`. Status: measured.
14. **X17 two home strikes per open pair on the window** (L443-448, L552-556). Status: "Proof: X5 plus the fact that both members are primes above `Q`"; "57,344 incidences at `q = 5, 7`; 2.000 strikes per open pair; **0 neither**."
15. **No exhaust strike on `[1, q#]`** (L428-430). Status: by construction ("nextprime(q#) ... exceeds the whole range").
16. **X18 first non-redundant height and depth** (L472-478, L558-562): first is `p_1^2`; "a number carrying `j` exhaust gears is at least `p_1^j`". Status: evidence "`q = 5`: 961 = `31^2` ...; `q = 7`: 44,521 = `211^2` ...; **0 earlier**."
17. **X19 the exhaust's share above the window** (L480-485, L564-567; table L463-470): 0 on `(Q, Q^2]`, then 36.9%, 62.8%, 75.0%, 82.0%, 86.6% at `q = 5`; 31.0%, 54.0%, 66.1% at `q = 7`. Status: "Exact counts to `10^8` at both bases."
18. **X20 record migrates into the smooth zone** (L386-393, L569-573): "`F_range = max(F_smooth, F_quiet)` exactly at all 9, **0 exceptions**". Status: measured, 9 machines. As written, two pair counts for the `q = 5` list: "by `Q = 10^7` there are only 413 pairs" (L381-382) and "saturates at 423 pairs below `10^13` with largest member 354,365,440" (L572).
19. Status: "L59 with 0 exceptions at 4 machines; L63's bound with ratios 7.18, 9.43, 7.67, 13.00."
21. **X23 W1 transfers** (L585-590): gap-3 and gap-5 counts equal at every tier-3 wheel ("12,986 against 12,986 at `q = 5`, 1,292 against 1,292 at `q = 7`, 2 against 2 at `q = 11`"), unequal on control `{7, 11, 13}` ("32 against 34"). Status: measured; "A wheel-level fact with mechanism: open".
22. **X24 family `(1, 1)` does not depend on the split** (L592-597): twin count of `(Q, 2Q]` identical at `q = 5` and `q = 7` ("25 at `Q = 997`, 64 at `Q = 3,137`"). Status: measured.

## Regularities whose mechanism is open

1. **W1 / X23**: counts of gap 3 and gap 5 equal when all gears exceed 7, unequal when 7 is a gear; 3 new confirming instances, 1 control failing. "A wheel-level fact with mechanism: open, now with three more confirming instances and the same single cause." (L589-590); "W1, the wheels' one unexplained gap-census fact ... three new instances, no new mechanism." (L654-655)
2. **Threshold `b > 2a`**: over `a = 2..3000` the maximum ratio of largest failing `b` to `a` "is exactly 2.0000, attained only at `a = 5`"; "`b > 2a` appears to be the true threshold" (L228-230). Open; Lemma B uses `b >= 4a`.
3. **Echo share climbs** 80.8%, 85.2%, 88.1%, 90.0% across four decades (L344-345): "the higher the range, the more of the exhaust's action is duplication." Measured; mechanism: open.
4. **The share curve X19** (L463-470): values 36.9%, 62.8%, 75.0%, 82.0%, 86.6% (q = 5) and 31.0%, 54.0%, 66.1% (q = 7); zero on the window has a mechanism (depth 1), the values above have none stated.

## Construction arguments

1. **Self-similarity (T1 / X9)** (L26-30): "X1 says every top-machine law is stated in `(smallest gear, gear count, range)` only, so tier 3 is the top machine at a raised split ... with zero exceptions, because the proofs never mention where the tier sits." Measured to hold (L148-149).
2. **The cut sequence must climb (T2 / X12)** (L32-35): "The cut sequence climbs because a cut is a product of **many** primes above the previous cut, and Bertrand puts a prime in every dyadic interval." Carried to a complete written proof (L258-274). Did not stop.
3. **The degeneracy at `q = 2, 3` (X13)** (L280-283): "with `cut_1 < 4 cut_0` there is at most one dyadic interval inside `(cut_0, cut_1]`, so Bertrand guarantees only one prime, and a single prime `p <= b` never exceeds `b`. That is literally the observed `q = 3` failure: `(3, 6]` contains only 5, and `cut_2 = 5 < 6 = cut_1`." Did not stop.
4. **A gear above `sqrt(N)` cannot strike non-redundantly twice (T3 / X15)** (L37-40, L328-332): "On `[1, N]` a gear above `sqrt(N)` cannot strike twice with a cofactor above 1, so its only non-echo action is its own number"; proof "`g m <= N < g^2` gives `m < g`; the least prime factor `r` of `m` satisfies `r <= m < g`". Did not stop.
5. **Silent gears (X16)** (L331, L546-548): "`g | n` in `[1, N]` forces `n = g`, and `g | n + 2` forces `n + 2 = g`." Did not stop.
6. **The shield makes the one exception in the run count (X10)** (L155-160, L507-511): "one gear's open residues form two arcs, `g - 3` and the singleton `{-1}`; a window of length `L >= 2` fits only in the long arc, so each gear contributes `g - 2 - L`, but a window of length 1 fits in the singleton too ... In the step-2 order the two teeth `0` and `g - 2` are adjacent ..., so the open residues form a **single** arc of length `g - 2` and there is no exception". Did not stop.
7. **The step-2 chain is one cycle** (L163-164): "the period `W` is odd, so doubling is a full cycle." Did not stop (instrument correction).
8. **No exhaust strike below the cut** (L428-430): "The exhaust's smallest gear is `nextprime(q#)`, which exceeds the whole range, so **the exhaust makes no strike at all on `[1, q#]`**". Did not stop.
10. **First non-redundant height and depth (T5 / X18)** (L46-49, L472-478): "The first strike that is neither needs two gears above `Q` on one number, so it is at `nextprime(Q)^2` and not before"; "a number carrying `j` gears above `Q` needs `n >= p_1^j`".
11. **The exhaust's own record (T4 / X21)** (L417-424): "By L59 the bottom stratum `(Q, 2Q]` of a tier's quiet zone contains only primes and numbers smooth to the tier's lower cut, so its open pairs are the tier's family `(1, 1)` - **twin primes above `Q`** - together with pairs having a smooth member. The tier's own record on its quiet zone is therefore bounded below by the prime gaps of `(Q, 2Q]` that contain no smooth number ..., and an **upper** bound on it is a lower bound on the density of twin primes in a short interval above `Q`."
12. **The split sets where the record lives (X20)** (L368-369, L389-391): "\"smooth\" means `q#`-smooth, so raising the split makes the smooth condition much weaker and the smooth-pair list much denser, and its gaps much smaller"; "The smooth-zone record is eventually `Q - 2 - s`, linear in `Q` with slope 1 ... so the smooth zone wins at every base, but only above a crossover height".
13. **The U-profile belongs to the split (X22)** (L581-583): "the bottom stratum is family-starved only while the smooth list is thin; at the raised split it carries 1,052 open pairs with a smooth member against 123, so it is no longer the sparse stratum."
14. **The family `(1, 1)` cannot be touched by the split (X24)** (L405-406, L595-597): "the family `(1, 1)` of a tier is the twin primes above its top gear and does not depend on the split at all"; "raising the split adds families and changes none, and the family that carries the record's obstruction is the one that never changes."

## The owner's words

1. Parent node: "the owner's stack of machines" (L3).
2. Deliverable (L8-11): "Deliverable, in the owner's words: make the exhaust an investigated object - the tiers measured as objects, `CutMono` given its exact elementary form and a written proof, the zones and the redundancy lemma stated in the stack's coordinate, the exhaust's own record stated, and a census of what the exhaust actually does below and above the window."

## Open leads

1. *This is the one item in the exhaust where the missing instrument is a known theorem rather than the conjecture.*" Also L680-681: "it hands back one item (O-X6)".
2. X10 and X13 are the two items most likely to be genuinely new and the two cheapest to check." (L625-628)
3. **X12 transcription**: "Ready for transcription; mathlib's `Nat.exists_prime_lt_and_le_two_mul` is the only import needed beyond arithmetic." (L605-606); "The kernel hypothesis can be discharged." (L646-647). Not shown done here.
4. **X15 formalisation**: "it is ready for the Formalist" (L339); "Ready for the Formalist as a range companion to `exhaust_home_or_echo`" (L544). Not shown done here.
5. **X10 as a register correction**: "a correction to the wheels' own law register" (L650-651). The register edit is not shown here.
6. **`b > 2a`** "appears to be the true threshold" (L230). Open.
7. **The `q = 7` tier-3 crossover**: "it has not done so by `N = 10^8`, where the two are 40 against 55 - the crossover is just above." (L366-367). Not measured.
8. **W1 / X23**: "no new mechanism" (L655).
9. **The depth ladder**: "every layer above is a depth-`j` statement at height `p_1^j`" (L477-478); "The exhaust cap X5 is the depth-1 case of a ladder of statements." (L562). No depth-2 statement is written.
10. **O-X3 (no in-use theory)** "stands" (L620).
11. Share curve at `q = 7` beyond `10^3 Q^2`: cells "-" (L469-470).
