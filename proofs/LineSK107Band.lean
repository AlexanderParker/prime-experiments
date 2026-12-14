import LineSK106Cover

/-!
# Line S, K107: the cube band of the certificate

The floor of level `k` is `F_k = 6 * 3^k - 1`. K85 `regime_prime`: a divisor of a leg of level `k` below `F_k^2` is
prime. Here the band is widened to `F_k^3`: a divisor of a leg of level `k` below `F_k^3` that is not prime is the
product of two primes, each dividing the same leg (so each is `±1 mod 3^(k+1)` by `leg_class` and `≥ F_k` by
`prime_floor`). This is the two-factor form behind the cube-root certificate on the shared centre (session 148).
-/

namespace LineS

theorem regime_two {m n : ℤ} {k : ℕ} (hm : m ∣ Tc^[k] (6 * n) - 1 ∨ m ∣ Tc^[k] (6 * n) + 1)
    (h1 : 1 < |m|) (h3 : |m| < (6 * 3 ^ k - 1) ^ 3) (hnp : ¬ Prime m) :
    ∃ p c : ℤ, m = p * c ∧ Prime p ∧ Prime c ∧
      (p ∣ Tc^[k] (6 * n) - 1 ∨ p ∣ Tc^[k] (6 * n) + 1) ∧
      (c ∣ Tc^[k] (6 * n) - 1 ∨ c ∣ Tc^[k] (6 * n) + 1) := by
  have eN : ((m.natAbs : ℕ) : ℤ) = |m| := Int.natCast_natAbs m
  have hN1 : m.natAbs ≠ 1 := by
    intro h; rw [h] at eN; push_cast at eN; linarith
  have hp : (Nat.minFac m.natAbs).Prime := Nat.minFac_prime hN1
  have : Fact (Nat.minFac m.natAbs).Prime := ⟨hp⟩
  have hpm : ((Nat.minFac m.natAbs : ℕ) : ℤ) ∣ m := Int.natCast_dvd.mpr (Nat.minFac_dvd _)
  obtain ⟨c, hc⟩ := hpm
  set q : ℕ := Nat.minFac m.natAbs with hqdef
  have hqm : (q : ℤ) ∣ m := Dvd.intro c hc.symm
  have hcm : c ∣ m := Dvd.intro_left (q : ℤ) hc.symm
  have hqleg : (q : ℤ) ∣ Tc^[k] (6 * n) - 1 ∨ (q : ℤ) ∣ Tc^[k] (6 * n) + 1 :=
    hm.imp (hqm.trans ·) (hqm.trans ·)
  have hcleg : c ∣ Tc^[k] (6 * n) - 1 ∨ c ∣ Tc^[k] (6 * n) + 1 :=
    hm.imp (hcm.trans ·) (hcm.trans ·)
  have hF : (6 * 3 ^ k - 1 : ℤ) ≤ q := prime_floor q n k hqleg
  have h3k : (0 : ℤ) + 1 ≤ 3 ^ k := Int.add_one_le_iff.mpr (by positivity)
  have hF0 : (0 : ℤ) < 6 * 3 ^ k - 1 := by linarith
  have hqi : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hp
  have habs : |m| = (q : ℤ) * |c| := by
    rw [hc, abs_mul, abs_of_nonneg (by positivity : (0 : ℤ) ≤ (q : ℤ))]
  have hc1 : 1 < |c| := by
    by_contra hle
    push_neg at hle
    have hc0 : c ≠ 0 := by
      rintro rfl; rw [mul_zero] at hc; rw [hc] at h1; simp at h1
    have hpos : 0 < |c| := abs_pos.mpr hc0
    have hc1' : |c| = 1 := le_antisymm hle (by omega)
    rcases abs_eq (zero_le_one) |>.mp hc1' with h | h
    · exact hnp (by rw [hc, h, mul_one]; exact hqi)
    · exact hnp (by rw [hc, h, mul_neg_one]; exact hqi.neg)
  have hcF : |c| < (6 * 3 ^ k - 1) ^ 2 := by
    have hmul : (6 * 3 ^ k - 1 : ℤ) * |c| ≤ (q : ℤ) * |c| :=
      mul_le_mul_of_nonneg_right hF (abs_nonneg c)
    have hlt : (6 * 3 ^ k - 1 : ℤ) * |c| < (6 * 3 ^ k - 1) * (6 * 3 ^ k - 1) ^ 2 := by
      calc (6 * 3 ^ k - 1 : ℤ) * |c| ≤ (q : ℤ) * |c| := hmul
        _ = |m| := habs.symm
        _ < (6 * 3 ^ k - 1) ^ 3 := h3
        _ = (6 * 3 ^ k - 1) * (6 * 3 ^ k - 1) ^ 2 := by ring
    exact lt_of_mul_lt_mul_left hlt hF0.le
  have hcp : Prime c := regime_prime hcleg hc1 hcF
  exact ⟨(q : ℤ), c, hc, hqi, hcp, hqleg, hcleg⟩

end LineS
