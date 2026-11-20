# docs/proofs/03-always-open-columns.md

## Objects

1. `M`, `P`, `O`, `N` (l.15-17): "Let `M` be a finite set of gears, `P = prod_{q in M} q` its
   period (odd), and `O subset Z_P` its set of openings (residues struck by no gear); `N := |O| =
   prod (q - 2)` is odd."
2. Gaps, record, gap count (l.17-18): "The **gaps** of `M` are the distances between consecutive
   openings; the **record** `F(M)` is the largest gap; `W(g)` is the number of gaps of length `g`
   in one period."
3. Column 0 (l.25, l.44): "`0` is an opening of every machine"; "The members of column `0` are
   `-1` and `1`".
4. The antipode (l.27-28): "The columns `(P-1)/2` and `(P+1)/2` are both openings of `M`; the gap
   between them has length 1."
5. The mirror (l.30, l.21): "`k in O` iff `-k in O`"; "the mirror `k -> -k` exchanges the two
   members of a column up to sign".
6. The symmetry group (l.33-37): rotations `k -> k + b`, reflections `k -> b - k`, affine
   bijections `k -> ck + b` preserving `O`.
7. The wrap gap and the gap list (l.91-92): "`0 = o_0 < o_1 < ... < o_{N-1} < P` and put `o_N :=
   P`. Gap `t` ... is `L(t) := o_{t+1} - o_t`; gap `N-1` is the wrap gap."
8. The index involution and the self-mirror gap (l.96-101): "`m(t) := N - 1 - t` is an involution
   on gap indices preserving length"; fixed point "`t* = (N-1)/2`", "the gap is symmetric about
   `P/2`".
9. The endpoint lever (l.134-135, l.152-153): "a configuration counted at most once, and not
   carried by the self-mirror gap, does not occur".

## Laws, each with its status

1. (a) Column 0 (l.25): "`0` is an opening of every machine." Status: one-line proof at l.44; the
   Status section names no kernel theorem for (a).
2. (b) The antipode (l.27-28). Status: Kernel `Mirror.antipode_open` (steps 1-2),
   `Mirror.antipode_exposed11`, `Mirror.antipode_exposed29` (l.110).
3. (c) The mirror (l.30-31): "`k in O` iff `-k in O`. Column `0` is the only fixed point". Status:
   Kernel `Mirror.mirror_gear` (step 4), `Mirror.mirror_exposed11`, `Mirror.mirror_exposed29`
   (l.109); `Mirror.periods_odd` (l.111).
4. (d) The symmetry group (l.33-37): "exactly the identity and the mirror"; affine maps "exactly
   those with `b = 0` and `c = +-1 (mod q)` for every gear `q` -- `2^{|M|}` maps -- and among them
   only `c = +-1 (mod P)` ... send adjacent columns to adjacent columns". Status: "Steps 6-9 (the
   symmetry group) ... are written proofs only" (l.115-117). Check: "all `92,400` affine maps at
   m11 and all `2,880` units at m13; all `2P` rotations and reflections at m11 and m13"
   (l.119-120).
5. (e) Gap counts are even (l.39-40): "For every `g >= 2`, `W(g)` is even. In particular the record
   gap `F(M)` occurs at least twice per period, never exactly once." Status: Kernel
   `Mirror.self_mirror_unique` (step 12, uniqueness), `Mirror.even_card_involution` (step 13, the
   pairing), `Mirror.window_count_even`, `Mirror.adjacent_equal_even`, `Mirror.none_of_at_most_one`
   "(the counting half in the abstract form ...)"; "machine-level instantiation only at m11
   (`MirrorM11`)"; step 11 "written proofs only" (l.111-117). Check: "`W_j` parities against
   full-period censuses m11..m29 for every `j <= 12`" (l.120-121).
6. `F(M) >= 2` (l.104-105): "`F(M) >= 2` for any nonempty `M` (a gear strikes some column, so not
   every gap is 1)" - inside step 13 of the written proof.

## Construction arguments

1. Column 0 (l.44): "The members of column `0` are `-1` and `1`; no prime divides them."
2. The antipode (l.48-51): "For a gear `q` of `M`, `q | P`, so `q | 3P`; if `q` divided `3P + 2` or
   `3P + 4` it would divide `2` or `4`, impossible for `q >= 5`."
3. The mirror (l.57-61): "`(6(P-k) - 1) + (6k + 1) = 6P = q(6c)` ... A gear strikes a column iff it
   divides one of the two members, a condition symmetric in the two, so `q` strikes `P - k` iff it
   strikes `k`."
4. No rotation (l.66-69): "Since `0 in O`, every multiple `jb` lies in `O`. If some gear `q` does
   not divide `b`, then `b` is invertible mod `q` and some multiple `jb` is `= u_q (mod q)`, a
   struck column".
5. Affine maps (l.73-87): "as `k mod q'` runs over `Z_{q'}` so does `ck + b mod q'`, and `q' - 2 >=
   3` residues are not teeth"; "any such `c` maps each gear's tooth pair `{+-u_q}` to itself, hence
   preserves `O`"; "`f(k+1) - f(k) = c`, so `f` sends adjacent columns to adjacent columns iff `c =
   +-1 (mod P)`".
6. Even gap counts (l.8-10, l.93-105): "Because of the mirror, every gap size between openings
   shows up an even number of times in a cycle, except the size-one gap at the halfway point. So
   the longest gap, the record, can never appear just once."; "`m` restricts to a fixed-point-free
   involution of the finite set `{t : L(t) = g}`, which therefore has even cardinality".

## Open leads

2. l.115-117: "machine-level instantiation only at m11 (`MirrorM11`). Steps 6-9 (the symmetry
   group) and step 11 (identification of the index involution with the mirror) are written proofs
   only."
3. (a) has no kernel name in the Status section (l.109-117).
4. l.154: "column 0 as the anchor of the pair `(d_0, d_0)` in file 19" - a forward reference to a
   file outside this lane.
