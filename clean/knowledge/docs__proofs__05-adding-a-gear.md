# docs/proofs/05-adding-a-gear.md

## Objects

1. `M`, `P`, `O_M`, gap, `F(M)`, `F_2(M)` (l.16-19): "its openings form a `P`-periodic, unbounded
   subset `O_M` of the naturals; a **gap** of `M` is the difference of two consecutive openings,
   `F(M)` the largest gap and `F_2(M)` the largest sum of two consecutive gaps."
2. The new gear and `M'` (l.19-20): "A new gear `g` (a prime `>= 5`, not in `M`, so `gcd(P, g) =
   1`) is added: `M' := M + g`."
3. `c`, the teeth `T`, `d` (l.20-21): "`c := 6^{-1} mod g`, so the teeth of `g` are `T := {c, -c} =
   {u_g, -u_g}` (file 02), and `d := 2c`."
4. The letters `a`, `b` (l.21-23): "`a := 2u_g` and `b := g - 2u_g`; `a + b = g`, `a < b`, and
   `{a, b}` are the least positive residues of `+-d`."
5. Copies (l.31-32): "The period of `M'` is `Pg`, made of `g` **copies** of the period of `M`: copy
   `j` (`0 <= j < g`) is the block of columns `x + jP`, `0 <= x < P`."
6. Deletion phase (l.33-35): "`r_j := -c - jP (mod g)`"; "the `g` copies realise every **deletion
   phase** `r in Z_g` exactly once".
7. `next_M(x)`, `next_{M'}(x)` (l.38-39): "the least opening of `M` above `x`" and "the least
   opening of `M'` above `x`".
8. Merged J-run (l.49-51): "a **merged J-run** (Lean: `MergedWindow`; a run of gaps, not the
   certified window): a sum of `J >= 2` consecutive gaps of `M` whose `J - 1` interior openings are
   all struck by `g`."
9. Struck run and its spacings (l.53-55): "`x_0 < x_1 < ... < x_k` ... consecutive openings of `M`,
   all struck by `g` (in one copy ...), with spacings `w_i = x_i - x_{i-1}`."
10. Padded, up, down, illegal; legal word (l.70-74): "Call a gap **padded** if its value is `= 0
    (mod g)`, **up** if `= +2c`, **down** if `= -2c`, and **illegal** otherwise"; "A word is
    **legal** if some starting tooth makes the reading consistent."
11. `Q_J(M)` (l.81-82): "the largest sum of `J` consecutive gaps of `M` whose `J - 2` interior gaps
    are all `>= a`."
12. The chain depth `D_g` (l.210-211): "the chain depth `D_g` that the grammar leaves free is
    measured" (named, not defined in this file).

## Laws, each with its status

1. (A) Copies and phases (l.31-36): "The map `j -> r_j` is a bijection of `Z_g` ... Each opening of
   `M` is struck in exactly two copies (one per tooth)." Status: Kernel `AnchorChain.copy_phase`,
   `AnchorChain.phase_bijective`, `AnchorChain.teeth_eq_phase` (l.160-161); "The "exactly two
   copies" count (step 3) ... written one-line corollaries of the kernel facts" (l.174-175). Check:
   ""exactly two copies" at m11..m23" (l.178).
2. (B) Hit law (l.38-40): "`next_{M'}(x) = next_M(x)` iff `next_M(x)` is not a tooth of `g`". Status: Kernel `AnchorChain.hop_zero` "(B, the direction "not a tooth implies equality")"
   (l.161-162). Check: "hit law and chain law on the full period of every machine `{5..23}`"
   (l.177).
3. (C) Chain law (l.42-45): "two openings `x < y` of `M` are both struck by `g` in some copy iff `y
- x = 0, +d` or `-d (mod g)`, and a finite set of openings is struck entirely in some copy iff
   all its pairwise differences are `0` or `+-d (mod g)`." Status: Kernel `AnchorChain.chain_law`
   "(C, both directions)" (l.162); the set form, step 6, is a "written one-line" corollary
   (l.174-175).
4. (D) Merge law (l.47-51): "Every gap of `M'` is therefore a gap of `M` or a **merged J-run**". Status: Kernel `MergeLaw.MergedWindow`, `MergeLaw.sub_mod_eq`, `MergeLaw.windowSum_telescope`
   (l.163-165), "including the bookkeeping of (D) for two concrete machines" (l.166-167). Check:
   "the merged gap histogram reproduced against direct construction at four extensions and `F = 18,
   25, 34, 43, 58, 88` at the six steps 13->17 .. 31->37" (l.178-180).
5. T1 alphabet (l.57-59): "`a + b = g` and `3a = g -+ 1`". Status: Kernel `TwoTeeth.teeth_letters`
   (l.169).
6. T2 residue necessity (l.60-61): "Every `w_i` is `= 0`, `a` or `b (mod g)`, and a positive gap in
   one of these classes is at least `a`." Status: Kernel `MergeLaw.interior_gap_mod` (T2),
   `MergeLaw.floor_of_mod` "(the floor `>= 2u`)" (l.164).
7. T3 alternation (l.62-66): "the nonzero classes among `w_1, ..., w_k` strictly alternate `a, b,
   a, ...` ..., and two consecutive nonzero-class spacings sum to at least `a + b = g`." Status:
   Kernel `AnchorChain.no_two_up`, `AnchorChain.no_two_down` "(T3, algebraic half)" (l.162-163); `TwoTeeth.spacing_from_lo`, `TwoTeeth.spacing_from_hi`, `TwoTeeth.next_kill_of_lo`,
   `TwoTeeth.next_kill_of_hi` (T3) (l.169-170).
8. T4 spacing (l.67): "Any two distinct struck columns of `g` differ by at least `a = 2u_g`."
   Status: Kernel `TwoTeeth.kills_gap_ge`, `TwoTeeth.kill_spacing_min` (l.170-171).
9. T5 fuel cap (l.68): "`x_k - x_0 >= k a`; equivalently `k <= (x_k - x_0)/a`." Status: Kernel
   `TwoTeeth.fuel_span_cap`, `TwoTeeth.fuel_le` (l.171).
10. (F) Legal words (l.70-78): "a word is legal iff no two consecutive nonzero letters are equal;
    equivalently ... iff all its prefix sums lie in an interval of length 1. And a list of residues
    `x_1, ..., x_m` lies in `{r + c, r - c}` for some `r` iff its consecutive differences form a
    legal word ("killable iff legal")." Status: Kernel `WordLegal.Alt`, `WordLegal.Legal`,
    `WordLegal.NoRepeat`, `WordLegal.legal_iff_noRepeat`, `WordLegal.alt_iff_prefixSum`,
    `WordLegal.killable_iff`, `WordLegal.two_mul_ne_zero`, `WordLegal.val_injective` (l.172-174).
11. Corollary (R39) (l.80-82): "Every gap of `M'` is at most `max(F_2(M), max_{J >= 3} Q_J(M))`". Status: Kernel `MergeLaw.newgap_le`, `MergeLaw.newgap_le_max`, `MergeLaw.newgap_le_step`,
    `MergeLaw.D_of_qualmax`; `Spectrum.merged_eq`, `Spectrum.windowSum`, `Spectrum.SpectrumBound`,
    `Spectrum.Qualifying`, `Spectrum.QualBound` (l.165-168).
12. `F(M) < F_2(M)` (l.154-155): "a single gap is at most `F(M) < F_2(M)`" - used inside the
    corollary's written proof. The Status section opens "Kernel (all machine-free unless noted)" (l.160).

## Regularities whose mechanism is open

none stated as a regularity. (One quantity is left to measurement with no values given: "the chain
depth `D_g` that the grammar leaves free is measured", l.210-211.)

## Construction arguments

1. Copies and phases (l.5-8, l.88-93): "When a new gear is added, the old machine's cycle repeats
   as many times as the new gear has positions, and in each repeat the new gear's strikes fall on
   the old openings in a different place: every possible placement exactly once, and each old
   opening is struck in exactly two of the repeats."; "`P` is invertible mod `g`, so `j -> -c - jP`
   is a bijection of `Z_g`"; "they differ because `c != -c` (`2c = 0` would give `6c = 0 != 1`)".
2. Hit law (l.97-100): "`next_{M'}(x)` is an opening of `M` above `x` that is not a tooth of `g`. If `next_M(x)` is not a tooth, it is such an opening and the least of them, so the two agree. If
   `next_M(x)` is a tooth, then ... `next_{M'}(x) > next_M(x)`."
3. Chain law (l.9-11, l.104-111): "Two old openings can both be struck in one repeat only if their
   distance leaves one of three particular remainders on division by the new gear"; "`x_0 + d`,
   `x_0 - d` cannot both occur since their difference `2d` is not in `{0, +-d}` (`2d = 0`, `d = 0`,
   `3d = 0` are all impossible: `3d = 6c = 1 != 0` ...)".
4. Merge law (l.8-9, l.115-117): "A gap of the new machine is made by merging neighbouring gaps of
   the old machine whenever all the openings between them are struck."; "Openings of `M'` are
   openings of `M`. An opening of `M` strictly between `y` and `z` is not an opening of `M'` (they
   are consecutive), so it is struck by `g`."
5. Alternation (l.11-12, l.127-131): "inside a run of struck openings the distances alternate
   between two letters in a strict rhythm, each letter at least a third of the gear"; "After a
   class-`b` spacing the tooth is `-u_g`, from which the next nonzero-class spacing must be of
   class `a`; and conversely."
6. Spacing and fuel cap (l.132-134): "two distinct struck columns differ by a positive amount in
   class `0`, `a` or `b` (step 8), hence by at least `a`"; "`x_k - x_0 = w_1 + ... + w_k >= k a`".
7. Legal words (l.138-151): "an `up` leaves the tooth at `+c`, so the next nonzero letter must be
   `down`, and vice versa: no two consecutive nonzero letters agree"; "the letter word is exactly
   the reading of the tooth sequence `t_i`, hence legal".
8. The corollary (l.153-156): "By (D) a gap of `M'` is a sum of `J >= 1` consecutive gaps of `M`
   with all interior openings struck ... For `J >= 3` each interior gap has both endpoints struck,
   so by T2 it is `>= a`, and the sum is at most `Q_J(M)`."
9. Why both T2 and T3 (l.180-181): "literal-only merge condition undershoots at 31->37,
   non-alternating condition overshoots at 23->29".
10. Two classes against one (l.193-195): "strict alternation, which has no one-class counterpart at
    all (there every removed point is `= 0` mod the new prime)".
---
LANE 03 COMPLETE

## Open leads

1. l.202-204: "The spacing and alternation package is recorded as "not found in two classes" rather
   than exhaustively searched: `docs/novel/two-teeth-kill-spacing.md` section 6 still says prior
   art not checked for T1-T5 beyond that adjacency."
2. l.210-211: "Nothing measured enters the theorems; the chain depth `D_g` that the grammar leaves
   free is measured."
3. l.161-162: the kernel's hit law is "the direction "not a tooth implies equality""; the other
   direction is step 4 of the written proof (l.99-100).
4. l.162-163: the kernel's T3 at `AnchorChain` is the "algebraic half".
5. l.166-167: the kernel's bookkeeping of (D) is "for two concrete machines".
6. l.174-175: "The "exactly two copies" count (step 3) and step 6 are written one-line corollaries
   of the kernel facts."
7. l.209-210: "the budget inequality is not touched".
