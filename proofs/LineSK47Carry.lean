import LineSK46Sign

/-!
# Line S, K47: the carry above the cut

* `openc c N`: no row `5 ≤ r ≤ c` divides `N`. `Fc c N`: the open-sign, `liou N` if open at `c`, else `0`.
* `openc_mul`, `Fc_mul`: the open-sign is multiplicative on nonzero numbers (G4).
* `openc_carry`, `Fc_flip`, `Fc_carry`: a row `p > c` keeps a number open at `c`, flips its sign, and keeps the
  sign of a pair.
* `open_fail`: a row `5 ≤ p ≤ c` closes `p * N`.
* `one_tooth`, `two_teeth`: in the gap-`2p` machine row `p` divides both members or neither; any other odd row divides
  at most one.
-/

namespace LineS

def openc (c N : ℕ) : Prop := ∀ r : ℕ, r.Prime → 5 ≤ r → r ≤ c → ¬ r ∣ N

open Classical in
noncomputable def Fc (c N : ℕ) : ℤ := if openc c N then liou N else 0

theorem openc_mul {c a b : ℕ} : openc c (a * b) ↔ openc c a ∧ openc c b := by
  constructor
  · intro h
    exact ⟨fun r hr h5 hc hd => h r hr h5 hc (Dvd.dvd.mul_right hd b),
      fun r hr h5 hc hd => h r hr h5 hc (Dvd.dvd.mul_left hd a)⟩
  · rintro ⟨ha, hb⟩ r hr h5 hc hd
    rcases (Nat.Prime.dvd_mul hr).1 hd with h | h
    · exact ha r hr h5 hc h
    · exact hb r hr h5 hc h

theorem Fc_mul {c a b : ℕ} (ha : a ≠ 0) (hb : b ≠ 0) : Fc c (a * b) = Fc c a * Fc c b := by
  unfold Fc
  by_cases h1 : openc c a <;> by_cases h2 : openc c b <;>
    simp [openc_mul, h1, h2, liou_mul ha hb]

theorem openc_carry {c p N : ℕ} (hp : p.Prime) (hpc : c < p) : openc c (p * N) ↔ openc c N := by
  rw [openc_mul]
  constructor
  · exact fun h => h.2
  · intro h
    refine ⟨fun r hr _ hc hd => ?_, h⟩
    have : r = p := (Nat.prime_dvd_prime_iff_eq hr hp).1 hd
    omega

theorem open_fail {c p N : ℕ} (hp : p.Prime) (h5 : 5 ≤ p) (hpc : p ≤ c) : ¬ openc c (p * N) :=
  fun h => h p hp h5 hpc (Dvd.intro N rfl)

theorem Fc_flip {c p N : ℕ} (hp : p.Prime) (hpc : c < p) (hN : N ≠ 0) : Fc c (p * N) = - Fc c N := by
  unfold Fc
  by_cases h : openc c N
  · simp [(openc_carry hp hpc).2 h, h, liou_flip hp hN]
  · simp [show ¬ openc c (p * N) from fun h' => h ((openc_carry hp hpc).1 h'), h]

theorem Fc_carry {c p a b : ℕ} (hp : p.Prime) (hpc : c < p) (ha : a ≠ 0) (hb : b ≠ 0) :
    Fc c (p * a) * Fc c (p * b) = Fc c a * Fc c b := by
  rw [Fc_flip hp hpc ha, Fc_flip hp hpc hb]; ring

theorem one_tooth {p a : ℕ} : p ∣ a ↔ p ∣ a + 2 * p := by
  constructor
  · intro h; exact Nat.dvd_add h (Dvd.intro_left 2 rfl)
  · intro h; exact (Nat.dvd_add_left (Dvd.intro_left 2 rfl)).1 h

theorem two_teeth {r p a : ℕ} (hr : r.Prime) (hp : p.Prime) (hrp : r ≠ p) (hr2 : r ≠ 2)
    (h1 : r ∣ a) (h2 : r ∣ a + 2 * p) : False := by
  have h : r ∣ 2 * p := (Nat.dvd_add_right h1).1 h2
  rcases (Nat.Prime.dvd_mul hr).1 h with h | h
  · exact hr2 ((Nat.prime_dvd_prime_iff_eq hr Nat.prime_two).1 h)
  · exact hrp ((Nat.prime_dvd_prime_iff_eq hr hp).1 h)

end LineS
