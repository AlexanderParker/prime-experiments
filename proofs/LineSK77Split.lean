import LineSK76Carry

/-!
# Line S, K77: the split of a leg into row times cofactor, and the cross alignment as a shared step target

Column `x` holds the signed value `1 - 6x`; `cplus x t = x + t - 6xt` composes columns
(`(1 - 6x)(1 - 6t) = 1 - 6 cplus x t`, K55). The minus leg of a level is the column `m`, the plus leg the column `-m`
(`Y = 6m`). A row `x` with cofactor column `t` of a leg with column `c`: `cplus x t = c`.

* `cofactor_unique`: the cofactor column is fixed by the row (`1 - 6x ≠ 0` always).
* `row_exchange`: two rows `x1, x2` of one leg with `t1 = cplus x2 s` have `t2 = cplus x1 s`.
* `cross_sum`: a row of the minus leg and a row of the plus leg: `(1 - 6x)(1 - 6t) + (1 - 6x')(1 - 6t') = 2`.
* `cross_target`, `same_target`: a step target `z` of a row `x` (a prime `1 - 6z` of its mirror slot) is a step target
  of a row `x'` of the other leg iff `1 - 6z ∣ 12(t + t') - 2`, of the same leg iff `1 - 6z ∣ 12(t' - t)`.
* `mirror_prime_steps`: for `x ≠ 0`, the mirror slot `1 + 6x` is prime iff the only one-step targets of `x` are `0` and
  `-x`.
-/

namespace LineS

theorem cofactor_unique {x t t' : ℤ} (h : cplus x t = cplus x t') : t = t' := by
  unfold cplus at h
  have e : (t - t') * (1 - 6 * x) = 0 := by linear_combination h
  rcases mul_eq_zero.mp e with h0 | h0
  · linarith
  · omega

theorem row_exchange {x1 x2 t1 t2 s m : ℤ} (h1 : cplus x1 t1 = m) (h2 : cplus x2 t2 = m)
    (hs : t1 = cplus x2 s) : t2 = cplus x1 s := by
  apply cofactor_unique (x := x2)
  rw [h2, ← h1, hs]
  unfold cplus
  ring

theorem cross_sum {m x t x' t' : ℤ} (h : cplus x t = m) (h' : cplus x' t' = -m) :
    (1 - 6 * x) * (1 - 6 * t) + (1 - 6 * x') * (1 - 6 * t') = 2 := by
  rw [cplus_spec, cplus_spec, h, h']
  ring

theorem cross_target {Y x t x' t' z : ℤ} (hu : -(Y - 1) = (1 - 6 * x) * (1 - 6 * t))
    (hu' : Y + 1 = (1 - 6 * x') * (1 - 6 * t')) (hw : ∃ k, cwalk [k] x z)
    (hc : IsCoprime (1 - 6 * z) (1 - 6 * t')) :
    (∃ k, cwalk [k] x' z) ↔ (1 - 6 * z) ∣ 12 * (t + t') - 2 := by
  have hd : (1 - 6 * z) ∣ (1 - 6 * x) - 2 := by
    rw [show (1 - 6 * x) - 2 = -(1 + 6 * x) by ring, dvd_neg]
    exact (step_iff_dvd x z).mp hw
  rw [step_iff_dvd, ← row_align_cross hu hd hu' hc, show (1 - 6 * x') - 2 = -(1 + 6 * x') by ring, dvd_neg]

theorem same_target {Y x t x' t' z : ℤ} (hu : -(Y - 1) = (1 - 6 * x) * (1 - 6 * t))
    (hu' : -(Y - 1) = (1 - 6 * x') * (1 - 6 * t')) (hw : ∃ k, cwalk [k] x z)
    (hc : IsCoprime (1 - 6 * z) (1 - 6 * t')) :
    (∃ k, cwalk [k] x' z) ↔ (1 - 6 * z) ∣ 12 * (t' - t) := by
  have hd : (1 - 6 * z) ∣ (1 - 6 * x) - 2 := by
    rw [show (1 - 6 * x) - 2 = -(1 + 6 * x) by ring, dvd_neg]
    exact (step_iff_dvd x z).mp hw
  rw [step_iff_dvd, ← row_align_same hu hd hu' hc, show (1 - 6 * x') - 2 = -(1 + 6 * x') by ring, dvd_neg]

theorem mirror_prime_steps (x : ℤ) (hx : x ≠ 0) :
    Prime (1 + 6 * x) ↔ ∀ z, (∃ k, cwalk [k] x z) → z = 0 ∨ z = -x := by
  constructor
  · intro hp z hw
    have hd := (step_iff_dvd x z).mp hw
    have hpn := Int.prime_iff_natAbs_prime.mp hp
    rcases hpn.eq_one_or_self_of_dvd _ (Int.natAbs_dvd_natAbs.mpr hd) with h | h <;> omega
  · intro H
    rw [Int.prime_iff_natAbs_prime]
    by_contra hnp
    have h1 : (1 + 6 * x).natAbs ≠ 1 := by omega
    obtain ⟨p, hp⟩ : ∃ p, p = Nat.minFac (1 + 6 * x).natAbs := ⟨_, rfl⟩
    have hpf : p.Prime := hp ▸ Nat.minFac_prime h1
    have hdvd : p ∣ (1 + 6 * x).natAbs := hp ▸ Nat.minFac_dvd _
    have hne : p ≠ (1 + 6 * x).natAbs := fun e => hnp (e ▸ hpf)
    have hp2 : p ≠ 2 := by
      intro e
      rw [e] at hdvd
      omega
    have hp3 : p ≠ 3 := by
      intro e
      rw [e] at hdvd
      omega
    have hp6 : p % 6 = 1 ∨ p % 6 = 5 := by
      have two := hpf.two_le
      have a2 : ¬ 2 ∣ p := fun h => by rcases hpf.eq_one_or_self_of_dvd 2 h with e | e <;> omega
      have a3 : ¬ 3 ∣ p := fun h => by rcases hpf.eq_one_or_self_of_dvd 3 h with e | e <;> omega
      omega
    have hpN : (p : ℤ) ∣ 1 + 6 * x := Int.ofNat_dvd_left.mpr hdvd
    have two := hpf.two_le
    rcases hp6 with h6 | h6
    · have hz : (1 : ℤ) - 6 * ((1 - (p : ℤ)) / 6) = p := by omega
      have st : ∃ k, cwalk [k] x ((1 - (p : ℤ)) / 6) := (step_iff_dvd _ _).mpr (by rw [hz]; exact hpN)
      rcases H _ st with e | e
      · rw [e] at hz
        omega
      · rw [e] at hz
        apply hne
        omega
    · have hz : (1 : ℤ) - 6 * ((1 + (p : ℤ)) / 6) = -p := by omega
      have st : ∃ k, cwalk [k] x ((1 + (p : ℤ)) / 6) :=
        (step_iff_dvd _ _).mpr (by rw [hz, neg_dvd]; exact hpN)
      rcases H _ st with e | e
      · rw [e] at hz
        omega
      · rw [e] at hz
        apply hne
        omega

end LineS
