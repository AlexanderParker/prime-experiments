import Mathlib.NumberTheory.Bertrand
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum.Prime

/-!
# The primorial flip in two teeth: F1, FL and the chain over scales

`Ps s` is the product of the primes `5 ≤ p ≤ s`. Around a centre `(6 * Ps s * t)^2` every row of `Ps s`
is a home row (F1). A twin pair in the home period around `(6 * Ps s)^2` gives a twin pair in every
window `(q, q * q]` with `6 * Ps s + 1 ≤ q ≤ 36 * Ps s ^ 2 - 3 * Ps s + 1` (FL). If every prime
`s ≥ 7` has such a twin pair, every window `(q, q * q]` with `q ≥ 211` holds a twin pair (chain).
-/

namespace PrimorialFlip

/-- The product of the primes `5 ≤ p ≤ n`. -/
def Ps : ℕ → ℕ
  | 0 => 1
  | n + 1 => if 5 ≤ n + 1 ∧ (n + 1).Prime then Ps n * (n + 1) else Ps n

theorem Ps_succ_of_prime {n : ℕ} (h5 : 5 ≤ n + 1) (hp : (n + 1).Prime) :
    Ps (n + 1) = Ps n * (n + 1) := by
  show (if 5 ≤ n + 1 ∧ (n + 1).Prime then Ps n * (n + 1) else Ps n) = Ps n * (n + 1)
  exact ite_eq_left_iff.mpr (fun hc => absurd ⟨h5, hp⟩ hc)

theorem Ps_succ_of_not {n : ℕ} (h : ¬ (5 ≤ n + 1 ∧ (n + 1).Prime)) : Ps (n + 1) = Ps n := by
  show (if 5 ≤ n + 1 ∧ (n + 1).Prime then Ps n * (n + 1) else Ps n) = Ps n
  exact ite_eq_right_iff.mpr (fun hc => absurd hc h)

theorem Ps_pos : ∀ n, 0 < Ps n
  | 0 => by show 0 < 1; norm_num
  | n + 1 => by
    by_cases hc : 5 ≤ n + 1 ∧ (n + 1).Prime
    · rw [Ps_succ_of_prime hc.1 hc.2]
      exact Nat.mul_pos (Ps_pos n) (by omega)
    · rw [Ps_succ_of_not hc]
      exact Ps_pos n

theorem dvd_Ps {k : ℕ} (hk : k.Prime) (h5 : 5 ≤ k) : ∀ n, k ≤ n → k ∣ Ps n
  | 0 => fun h => by omega
  | n + 1 => fun hkn => by
    by_cases hc : 5 ≤ n + 1 ∧ (n + 1).Prime
    · rw [Ps_succ_of_prime hc.1 hc.2]
      rcases Nat.lt_or_ge k (n + 1) with hlt | hge
      · exact Dvd.dvd.mul_right (dvd_Ps hk h5 n (by omega)) _
      · have he : k = n + 1 := le_antisymm hkn hge
        rw [he]
        exact Dvd.intro_left _ rfl
    · rw [Ps_succ_of_not hc]
      have hkn' : k ≤ n := by
        by_contra hk'
        have he : k = n + 1 := by omega
        exact hc ⟨by omega, he ▸ hk⟩
      exact dvd_Ps hk h5 n hkn'

theorem Ps_eq_of_no_prime (a : ℕ) :
    ∀ b, a ≤ b → (∀ n, a < n → n ≤ b → ¬ n.Prime) → Ps b = Ps a := by
  intro b
  induction b with
  | zero =>
    intro hab _
    have ha : a = 0 := by omega
    rw [ha]
  | succ b ih =>
    intro hab h
    rcases Nat.eq_or_lt_of_le hab with he | hlt
    · rw [he]
    · rw [Ps_succ_of_not (fun hc => h (b + 1) hlt le_rfl hc.2)]
      exact ih (by omega) (fun n h1 h2 => h n h1 (by omega))

theorem Ps_four : Ps 4 = 1 := rfl

theorem Ps_seven : Ps 7 = 35 := by
  have h5 : Ps 5 = 5 := by
    rw [Ps_succ_of_prime (n := 4) (by norm_num) (by norm_num), Ps_four]
  have h6 : Ps 6 = 5 := by
    rw [Ps_succ_of_not (n := 5) (by norm_num), h5]
  rw [Ps_succ_of_prime (n := 6) (by norm_num) (by norm_num), h6]

/-- F1: a row `k` of `Ps` (any `k ∣ P`) strikes the member `(6 P t)^2 + 6 i + e` exactly when it
divides `6 i + e`, for every centre `t`. -/
theorem F1 (P k : ℕ) (hk : k ∣ P) (t i e : ℤ) :
    (k : ℤ) ∣ (6 * P * t) ^ 2 + (6 * i + e) ↔ (k : ℤ) ∣ 6 * i + e := by
  have hkP : (k : ℤ) ∣ (P : ℤ) := Int.natCast_dvd_natCast.mpr hk
  have hd : (k : ℤ) ∣ (6 * P * t) ^ 2 :=
    Dvd.dvd.pow (Dvd.dvd.mul_right (Dvd.dvd.mul_left hkP 6) t) two_ne_zero
  constructor
  · intro h
    have := dvd_sub h hd
    simpa using this
  · intro h
    exact dvd_add hd h

/-- The home period around `(6 P)^2` holds a twin pair: `y + 1 = 36 P^2 + 6 i` with
`|6 i| ≤ 3 (P - 1)` (columns `6 P^2 + i`, `|i| ≤ (P - 1)/2`). -/
def HomeTwin (P : ℕ) : Prop :=
  ∃ y, y.Prime ∧ (y + 2).Prime ∧ 36 * P * P + 3 ≤ y + 1 + 3 * P ∧ y + 1 + 3 ≤ 36 * P * P + 3 * P

/-- FL: a twin pair of the home period around `(6 P)^2` lies in `(q, q * q]` for every
`q` with `6 P + 1 ≤ q` and `q + 3 P ≤ 36 P^2 + 1`. -/
theorem FL (P q y : ℕ) (hlo : 36 * P * P + 3 ≤ y + 1 + 3 * P)
    (hhi : y + 1 + 3 ≤ 36 * P * P + 3 * P) (hq1 : 6 * P + 1 ≤ q)
    (hq2 : q + 3 * P ≤ 36 * P * P + 1) : q < y ∧ y + 2 ≤ q * q := by
  constructor
  · omega
  · have hsq : (6 * P + 1) * (6 * P + 1) ≤ q * q := Nat.mul_le_mul hq1 hq1
    nlinarith

/-- The next prime after a prime `s` exists and is at most `2 s` (Bertrand). -/
theorem exists_next_prime (s : ℕ) (hs : s.Prime) :
    ∃ s', s'.Prime ∧ s < s' ∧ (∀ p, p.Prime → s < p → s' ≤ p) ∧ s' ≤ 2 * s := by
  classical
  obtain ⟨b, hb, hb1, hb2⟩ := Nat.exists_prime_lt_and_le_two_mul s hs.ne_zero
  have ex : ∃ p, p.Prime ∧ s < p := ⟨b, hb, hb1⟩
  refine ⟨Nat.find ex, (Nat.find_spec ex).1, (Nat.find_spec ex).2, ?_, ?_⟩
  · intro p hp hlt
    exact Nat.find_min' ex ⟨hp, hlt⟩
  · exact le_trans (Nat.find_min' ex ⟨hb, hb1⟩) hb2

/-- The chain over scales: a twin pair in the home period around `(6 Ps s)^2` for every prime
`s ≥ 7` gives a twin pair in every window `(q, q * q]` with `q ≥ 211`. -/
theorem window_of_home_twins (H : ∀ s, s.Prime → 7 ≤ s → HomeTwin (Ps s)) (q : ℕ)
    (hq : 211 ≤ q) : ∃ y, y.Prime ∧ (y + 2).Prime ∧ q < y ∧ y + 2 ≤ q * q := by
  classical
  -- the largest m ≤ q with 6 Ps m + 1 ≤ q
  have h7 : 6 * Ps 7 + 1 ≤ q := by rw [Ps_seven]; omega
  have hm7 : 7 ≤ Nat.findGreatest (fun n => 6 * Ps n + 1 ≤ q) q :=
    Nat.le_findGreatest (by omega) h7
  have hmq : Nat.findGreatest (fun n => 6 * Ps n + 1 ≤ q) q ≤ q := Nat.findGreatest_le q
  have hPm : 6 * Ps (Nat.findGreatest (fun n => 6 * Ps n + 1 ≤ q) q) + 1 ≤ q :=
    Nat.findGreatest_spec (P := fun n => 6 * Ps n + 1 ≤ q) (m := 7) (by omega) h7
  set m := Nat.findGreatest (fun n => 6 * Ps n + 1 ≤ q) q with hm
  -- s: the largest prime ≤ m
  have hs : (Nat.findGreatest Nat.Prime m).Prime :=
    Nat.findGreatest_spec (P := Nat.Prime) (m := 7) hm7 (by norm_num)
  have hs7 : 7 ≤ Nat.findGreatest Nat.Prime m := Nat.le_findGreatest hm7 (by norm_num)
  have hsm : Nat.findGreatest Nat.Prime m ≤ m := Nat.findGreatest_le m
  set s := Nat.findGreatest Nat.Prime m with hsdef
  have hgap : ∀ n, s < n → n ≤ m → ¬ n.Prime := fun n h1 h2 =>
    Nat.findGreatest_is_greatest h1 h2
  have hPms : Ps m = Ps s := Ps_eq_of_no_prime s m hsm hgap
  obtain ⟨s', hs', hss', hmin, hs'2⟩ := exists_next_prime s hs
  have hms' : m < s' := by
    by_contra hc
    exact hgap s' hss' (by omega) hs'
  -- Ps s' = Ps s * s'
  have hPs' : Ps s' = Ps s * s' := by
    obtain ⟨r, hr⟩ : ∃ r, s' = r + 1 := ⟨s' - 1, by omega⟩
    rw [hr, Ps_succ_of_prime (by omega) (hr ▸ hs')]
    rw [Ps_eq_of_no_prime s r (by omega)
      (fun n h1 h2 hn => by
        have := hmin n hn h1
        omega)]
  have hs'P : s' ≤ Ps s' := Nat.le_of_dvd (Ps_pos _) (dvd_Ps hs' (by omega) s' le_rfl)
  have hqlt : q < 6 * Ps s' + 1 := by
    by_cases hs'q : s' ≤ q
    · exact not_le.mp (Nat.findGreatest_is_greatest (P := fun n => 6 * Ps n + 1 ≤ q) (n := q)
        (by rw [← hm]; exact hms') hs'q)
    · omega
  have hsP : s ≤ Ps s := Nat.le_of_dvd (Ps_pos _) (dvd_Ps hs (by omega) s le_rfl)
  have hP1 : 1 ≤ Ps s := Ps_pos s
  obtain ⟨y, hy, hy2, hlo, hhi⟩ := H s hs hs7
  have hq1 : 6 * Ps s + 1 ≤ q := by rw [← hPms]; exact hPm
  have hq2 : q + 3 * Ps s ≤ 36 * Ps s * Ps s + 1 := by
    rw [hPs'] at hqlt
    have h1 : Ps s * s' ≤ Ps s * (2 * s) := Nat.mul_le_mul_left _ hs'2
    have h2 : Ps s * s ≤ Ps s * Ps s := Nat.mul_le_mul_left _ hsP
    nlinarith
  obtain ⟨h1, h2⟩ := FL (Ps s) q y hlo hhi hq1 hq2
  exact ⟨y, hy, hy2, h1, h2⟩

end PrimorialFlip
