import LineSK112GearMirror

/-!
# Line S, K113: deepFree splits into the line statement and the reach half

`deepFree n` (K105) holds iff (a) twin columns exist in the class 0 mod 3^j for every j (`deepLine`, a statement on
the line with no tree in it) and (b') at unboundedly many levels k the tree of the leg column m_k holds a twin column
of level >= k whenever one exists (`reachHalf n`). (a) does not depend on the base, so deepFree at one base turns
deepFree at any other base into its reach half alone.
-/

namespace LineS

/-- (a): for every j a twin column in the class 0 mod 3^j. -/
def deepLine : Prop := ∀ j : ℕ, ∃ y : ℤ, sinkCol y ∧ (3 : ℤ) ^ j ∣ y

/-- (b'): at unboundedly many levels the tree of the leg column holds a twin column of that level, if one exists. -/
def reachHalf (n : ℤ) : Prop :=
  ∀ K : ℕ, ∃ k : ℕ, K ≤ k ∧ ∃ m, Tc^[k] (6 * n) = 6 * m ∧
    ((∃ y, sinkCol y ∧ (3 : ℤ) ^ k ∣ y) → ∃ y, sinkCol y ∧ (3 : ℤ) ^ k ∣ y ∧ creach m y)

theorem deep_line {n : ℤ} (h : deepFree n) : deepLine := by
  intro j
  obtain ⟨k, hk, m, hm, y, hy, hr, hd⟩ := h j
  exact ⟨y, hy, dvd_trans (pow_dvd_pow (3 : ℤ) hk) hd⟩

theorem deep_half {n : ℤ} (h : deepFree n) : reachHalf n := by
  intro K
  obtain ⟨k, hk, m, hm, y, hy, hr, hd⟩ := h K
  exact ⟨k, hk, m, hm, fun _ => ⟨y, hy, hd, hr⟩⟩

theorem half_deep {n : ℤ} (ha : deepLine) (hb : reachHalf n) : deepFree n := by
  intro K
  obtain ⟨k, hk, m, hm, hi⟩ := hb K
  obtain ⟨y, hy, hd, hr⟩ := hi (ha k)
  exact ⟨k, hk, m, hm, y, hy, hr, hd⟩

theorem deep_iff (n : ℤ) : deepFree n ↔ deepLine ∧ reachHalf n :=
  ⟨fun h => ⟨deep_line h, deep_half h⟩, fun h => half_deep h.1 h.2⟩

theorem deep_transfer {n n' : ℤ} (h : deepFree n) : deepFree n' ↔ reachHalf n' :=
  ⟨deep_half, half_deep (deep_line h)⟩

/-- The covering form of (b') at one level: the tree covers below c, and some twin column of level >= k lies below
c whenever one exists (t_k < B_k(n)). -/
theorem cover_half {m c : ℤ} {k : ℕ} (hc : coverTo m c)
    (hs : ∀ y, sinkCol y → (3 : ℤ) ^ k ∣ y → ∃ y', sinkCol y' ∧ (3 : ℤ) ^ k ∣ y' ∧ |y'| < c) :
    (∃ y, sinkCol y ∧ (3 : ℤ) ^ k ∣ y) → ∃ y, sinkCol y ∧ (3 : ℤ) ^ k ∣ y ∧ creach m y := by
  rintro ⟨y, hy, hd⟩
  obtain ⟨y', hy', hd', hs'⟩ := hs y hy hd
  exact ⟨y', hy', hd', hc y' hs'⟩

/-- (a) alone gives the twin statement: the tree is not needed for it. -/
theorem line_twin (ha : deepLine) : twinUnb := by
  intro N
  obtain ⟨y, hy, hd⟩ := ha N.toNat
  have hs : (3 : ℤ) ^ N.toNat ≤ |y| := deep_size hy.1 hd
  have a := nat_lt_three_pow N.toNat
  have c : N ≤ (N.toNat : ℤ) := Int.self_le_toNat N
  exact ⟨y, hy, by linarith⟩

/-- bandOpen at unboundedly many levels (K110) gives (a). -/
theorem band_line (h : ∀ K : ℕ, ∃ v : ℕ, K ≤ v ∧ bandOpen v) : deepLine := by
  intro j
  obtain ⟨v, hj, hb⟩ := h j
  obtain ⟨y, hy, -, hd, -, -⟩ := (band_open_iff v).mp hb
  exact ⟨y, hy, dvd_trans (pow_dvd_pow (3 : ℤ) hj) hd⟩

/-- Under bandOpen at unboundedly many levels, deepFree at any base is its reach half alone. -/
theorem band_deep (h : ∀ K : ℕ, ∃ v : ℕ, K ≤ v ∧ bandOpen v) (n : ℤ) : deepFree n ↔ reachHalf n :=
  ⟨deep_half, half_deep (band_line h)⟩

end LineS
