import LineSK91Floor
import Mathlib.NumberTheory.LSeries.PrimesInAP

/-!
# Line S, K92: the blocker of a set of centers

A gear `q` (prime, `q ≥ 5`) strikes the center `M` when it divides `M - 1` or `M + 1` and `q^2 ≤ M + 1`. A set `C` of
centers is blocked from `N` on by the gear list `G` when every center of `C` above `N` is struck by a gear of `G`.

* B1. `line_escape`: for every finite list of moduli `≥ 2`, every depth `j` and bound `N`, a center `6 * 3^j * w > N`
  with the member `M - s` prime and no listed modulus dividing either member (Dirichlet, Mathlib
  `Nat.forall_exists_prime_gt_and_zmodEq`); `line_unblocked`: no finite gear list blocks the line at any depth.
* B2. `tower_levels`: the moduli of a list `G` divide the legs of one tower at no more than `|G|` levels
  (`row_once`, K90); `tower_unblocked`: no finite gear list blocks a tower.
* B3. `ray_period`, `ray_period_mul`, `ray_class`, `period_exists`, `ray_zero_free`, `ray_unblocked`,
  `ray_blocked_iff`: a finite gear list blocks the ray of `w` from some center on iff it divides a member at every
  scale; the condition depends on `w` modulo each gear, and `w ≡ 0` modulo every gear is never struck.
* B4. `blocker_outside`: if the line at depth `j` is blocked from `N` on, then above every bound there is a center
  with `M - 1` prime whose striking gear lies outside any given finite list and divides `M + 1`.
-/

namespace LineS

def strikes (q : ℕ) (M : ℤ) : Prop :=
  q.Prime ∧ 5 ≤ q ∧ (q : ℤ) ^ 2 ≤ M + 1 ∧ ((q : ℤ) ∣ M - 1 ∨ (q : ℤ) ∣ M + 1)

def blockedBy (C : ℤ → Prop) (G : List ℕ) (N : ℤ) : Prop :=
  ∀ M, C M → N < M → ∃ q ∈ G, strikes q M

def blockedFrom (C : ℤ → Prop) (N : ℤ) : Prop :=
  ∀ M, C M → N < M → ∃ q, strikes q M

def lineAt (j : ℕ) (M : ℤ) : Prop := ∃ w : ℤ, 1 ≤ w ∧ M = 6 * 3 ^ j * w

def rayOf (w : ℤ) (M : ℤ) : Prop := ∃ j : ℕ, M = 6 * 3 ^ j * w

def towerOf (n : ℤ) (M : ℤ) : Prop := ∃ k : ℕ, 1 ≤ k ∧ M = Tc^[k] (6 * n)

theorem int_escape {q M c : ℤ} (hq : 1 < |q|) (hc : c = 1 ∨ c = -1) (h : q ∣ M) : ¬ q ∣ M + c := by
  intro h2
  have h3 : q ∣ c := by
    have := dvd_sub h2 h
    rwa [show M + c - M = c by ring] at this
  have h4 : q ∣ 1 := by
    rcases hc with rfl | rfl
    · exact h3
    · exact dvd_neg.mp h3
  rcases Int.isUnit_iff.mp (isUnit_of_dvd_one h4) with rfl | rfl <;> norm_num at hq

theorem nat_escape {q : ℕ} (hq : 2 ≤ q) {M : ℤ} (h : (q : ℤ) ∣ M) :
    ¬ (q : ℤ) ∣ M - 1 ∧ ¬ (q : ℤ) ∣ M + 1 := by
  have hq' : 1 < |(q : ℤ)| := by
    rw [abs_of_nonneg (by positivity)]
    exact_mod_cast hq
  refine ⟨?_, int_escape hq' (Or.inl rfl) h⟩
  have := int_escape hq' (Or.inr rfl) h
  rwa [← sub_eq_add_neg] at this

theorem line_escape (G : List ℕ) (hG : ∀ q ∈ G, 2 ≤ q) (j : ℕ) (N : ℤ) {s : ℤ} (hs : s = 1 ∨ s = -1) :
    ∃ w : ℤ, 1 ≤ w ∧ N < 6 * 3 ^ j * w ∧ Prime (6 * 3 ^ j * w - s) ∧
      ∀ q ∈ G, ¬ (q : ℤ) ∣ 6 * 3 ^ j * w - 1 ∧ ¬ (q : ℤ) ∣ 6 * 3 ^ j * w + 1 := by
  have hP : G.prod ≠ 0 := by
    intro h0
    have := hG 0 (List.prod_eq_zero_iff.mp h0)
    omega
  obtain ⟨Q, hQ⟩ : ∃ Q : ℕ, Q = 6 * 3 ^ j * G.prod := ⟨_, rfl⟩
  have hQ0 : Q ≠ 0 := by rw [hQ]; exact mul_ne_zero (by positivity) hP
  have hcop : IsCoprime (-s) (Q : ℤ) := by
    rcases hs with rfl | rfl
    · exact isCoprime_one_left.neg_left
    · rw [neg_neg]; exact isCoprime_one_left
  obtain ⟨p, hpN, hp, hmod⟩ := Nat.forall_exists_prime_gt_and_zmodEq (N.toNat + Q) hQ0 hcop
  have hd : (Q : ℤ) ∣ (p : ℤ) + s := by
    have := hmod.symm.dvd
    rwa [sub_neg_eq_add] at this
  obtain ⟨t, ht⟩ := hd
  have hQz : (Q : ℤ) = 6 * 3 ^ j * (G.prod : ℤ) := by rw [hQ]; push_cast; ring
  have hM : 6 * 3 ^ j * ((G.prod : ℤ) * t) = p + s := by rw [ht, hQz]; ring
  have hp1 : ((N.toNat + Q : ℕ) : ℤ) < p := by exact_mod_cast hpN
  push_cast at hp1
  have hN := Int.self_le_toNat N
  have hQ1 : (1 : ℤ) ≤ Q := by have := Nat.pos_of_ne_zero hQ0; omega
  have hP1 : (1 : ℤ) ≤ (G.prod : ℤ) := by have := Nat.pos_of_ne_zero hP; omega
  have ht1 : 1 ≤ t := by
    by_contra hc
    rw [not_le] at hc
    have : (Q : ℤ) * t ≤ 0 := by nlinarith
    rcases hs with rfl | rfl <;> omega
  refine ⟨(G.prod : ℤ) * t, by nlinarith, ?_, ?_, ?_⟩
  · rw [hM]; rcases hs with rfl | rfl <;> omega
  · rw [hM, add_sub_cancel_right]; exact Nat.prime_iff_prime_int.mp hp
  · intro q hq
    apply nat_escape (hG q hq)
    exact Dvd.dvd.mul_left (Dvd.dvd.mul_right (Int.natCast_dvd_natCast.mpr (List.dvd_prod hq)) t) _

theorem line_unblocked (G : List ℕ) (hG : ∀ q ∈ G, 2 ≤ q) (j : ℕ) (N : ℤ) : ¬ blockedBy (lineAt j) G N := by
  intro hb
  obtain ⟨w, hw, hN, -, hfree⟩ := line_escape G hG j N (Or.inl rfl)
  obtain ⟨q, hq, -, -, -, hd⟩ := hb _ ⟨w, hw, rfl⟩ hN
  rcases hd with hd | hd
  · exact (hfree q hq).1 hd
  · exact (hfree q hq).2 hd

theorem blocker_outside (G : List ℕ) (hG : ∀ q ∈ G, 2 ≤ q) (j : ℕ) {N : ℤ} (hb : blockedFrom (lineAt j) N)
    (N' : ℤ) : ∃ M, lineAt j M ∧ N' < M ∧ Prime (M - 1) ∧ ∃ q, strikes q M ∧ q ∉ G ∧ (q : ℤ) ∣ M + 1 := by
  obtain ⟨w, hw, hN, hpr, hfree⟩ := line_escape G hG j (max N N') (Or.inl rfl)
  obtain ⟨q, hs⟩ := hb _ ⟨w, hw, rfl⟩ (lt_of_le_of_lt (le_max_left _ _) hN)
  refine ⟨_, ⟨w, hw, rfl⟩, lt_of_le_of_lt (le_max_right _ _) hN, hpr, q, hs, ?_, ?_⟩
  · intro hq
    obtain ⟨-, -, -, hd⟩ := hs
    rcases hd with hd | hd
    · exact (hfree q hq).1 hd
    · exact (hfree q hq).2 hd
  · obtain ⟨hqp, hq5, hsq, hd⟩ := hs
    rcases hd with hd | hd
    · exfalso
      have h1 : q ∣ (6 * 3 ^ j * w - 1).natAbs := by
        have := Int.natAbs_dvd_natAbs.mpr hd
        simpa using this
      have h2 := (Nat.prime_dvd_prime_iff_eq hqp (Int.prime_iff_natAbs_prime.mp hpr)).mp h1
      have hpos : (0 : ℤ) < 6 * 3 ^ j * w - 1 := by
        have : (0 : ℤ) < 3 ^ j := by positivity
        nlinarith
      have h3 : (q : ℤ) = 6 * 3 ^ j * w - 1 := by
        rw [h2, Int.natCast_natAbs, abs_of_pos hpos]
      have h5 : (5 : ℤ) ≤ q := by exact_mod_cast hq5
      nlinarith
    · exact hd

theorem list_mem_le_sum {L : List ℕ} {a : ℕ} (h : a ∈ L) : a ≤ L.sum := by
  induction L with
  | nil => simp at h
  | cons b L ih =>
    rw [List.sum_cons]
    rcases List.mem_cons.mp h with rfl | h
    · omega
    · have := ih h; omega

theorem tower_levels (n : ℤ) (G : List ℤ) (hG : ∀ q ∈ G, 1 < |q|) :
    ∃ L : List ℕ, L.length ≤ G.length ∧
      ∀ q ∈ G, ∀ k : ℕ, (q ∣ Tc^[k] (6 * n) - 1 ∨ q ∣ Tc^[k] (6 * n) + 1) → k ∈ L := by
  induction G with
  | nil => exact ⟨[], le_refl _, by simp⟩
  | cons q G ih =>
    obtain ⟨L, hL, hmem⟩ := ih (fun r hr => hG r (List.mem_cons_of_mem q hr))
    have hq := hG q List.mem_cons_self
    have conv : ∀ k : ℕ, (q ∣ Tc^[k] (6 * n) - 1 ∨ q ∣ Tc^[k] (6 * n) + 1) →
        ∃ s : ℤ, (s = 1 ∨ s = -1) ∧ q ∣ Tc^[k] (6 * n) + s := by
      intro k h
      rcases h with h | h
      · exact ⟨-1, Or.inr rfl, by rwa [← sub_eq_add_neg]⟩
      · exact ⟨1, Or.inl rfl, h⟩
    by_cases hk : ∃ k : ℕ, q ∣ Tc^[k] (6 * n) - 1 ∨ q ∣ Tc^[k] (6 * n) + 1
    · obtain ⟨k0, hk0⟩ := hk
      obtain ⟨s0, hs0, hd0⟩ := conv k0 hk0
      refine ⟨k0 :: L, by simp; omega, ?_⟩
      intro r hr k hkr
      rcases List.mem_cons.mp hr with rfl | hr
      · obtain ⟨s, hs, hd⟩ := conv k hkr
        rw [(row_once n hq hs hs0 hd hd0).1]
        exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (hmem r hr k hkr)
    · refine ⟨L, by simp; omega, ?_⟩
      intro r hr k hkr
      rcases List.mem_cons.mp hr with rfl | hr
      · exact absurd ⟨k, hkr⟩ hk
      · exact hmem r hr k hkr

theorem tower_unblocked {n : ℤ} (hn : 1 ≤ n) (G : List ℕ) (hG : ∀ q ∈ G, 2 ≤ q) (N : ℤ) :
    ¬ blockedBy (towerOf n) G N := by
  intro hb
  obtain ⟨L, -, hmem⟩ := tower_levels n (G.map (fun q : ℕ => (q : ℤ))) (by
    intro r hr
    obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hr
    rw [abs_of_nonneg (by positivity)]
    exact_mod_cast hG q hq)
  obtain ⟨k, hk⟩ : ∃ k : ℕ, k = L.sum + 1 + N.toNat := ⟨_, rfl⟩
  have hgrow := tc_grow (show (2 : ℤ) < 6 * n by omega) k
  have hN := Int.self_le_toNat N
  have hbig : N < Tc^[k] (6 * n) := by
    have : (k : ℤ) = L.sum + 1 + N.toNat := by rw [hk]; push_cast; ring
    omega
  obtain ⟨q, hq, -, -, -, hd⟩ := hb _ ⟨k, by omega, rfl⟩ hbig
  have := list_mem_le_sum (hmem _ (List.mem_map.mpr ⟨q, hq, rfl⟩) k hd)
  omega

theorem ray_period {q : ℤ} {L : ℕ} (hL : q ∣ 3 ^ L - 1) (w c : ℤ) (j : ℕ) :
    q ∣ 6 * 3 ^ (j + L) * w + c ↔ q ∣ 6 * 3 ^ j * w + c := by
  have hd : q ∣ (6 * 3 ^ (j + L) * w + c) - (6 * 3 ^ j * w + c) := by
    rw [show (6 * 3 ^ (j + L) * w + c) - (6 * 3 ^ j * w + c) = 6 * 3 ^ j * w * (3 ^ L - 1) by rw [pow_add]; ring]
    exact dvd_mul_of_dvd_right hL _
  constructor
  · intro h
    have := dvd_sub h hd
    rwa [show 6 * 3 ^ (j + L) * w + c - (6 * 3 ^ (j + L) * w + c - (6 * 3 ^ j * w + c)) = 6 * 3 ^ j * w + c by ring]
      at this
  · intro h
    have := dvd_add h hd
    rwa [show 6 * 3 ^ j * w + c + (6 * 3 ^ (j + L) * w + c - (6 * 3 ^ j * w + c)) = 6 * 3 ^ (j + L) * w + c by ring]
      at this

theorem ray_period_mul {q : ℤ} {L : ℕ} (hL : q ∣ 3 ^ L - 1) (w c : ℤ) (j : ℕ) (k : ℕ) :
    q ∣ 6 * 3 ^ (j + L * k) * w + c ↔ q ∣ 6 * 3 ^ j * w + c := by
  induction k with
  | zero => simp
  | succ k ih => rw [show j + L * (k + 1) = (j + L * k) + L by ring, ray_period hL, ih]

theorem ray_class {q w w' : ℤ} (h : q ∣ w - w') (c : ℤ) (j : ℕ) :
    q ∣ 6 * 3 ^ j * w + c ↔ q ∣ 6 * 3 ^ j * w' + c := by
  have hd : q ∣ (6 * 3 ^ j * w + c) - (6 * 3 ^ j * w' + c) := by
    rw [show (6 * 3 ^ j * w + c) - (6 * 3 ^ j * w' + c) = 6 * 3 ^ j * (w - w') by ring]
    exact dvd_mul_of_dvd_right h _
  constructor
  · intro h1
    have := dvd_sub h1 hd
    rwa [show 6 * 3 ^ j * w + c - (6 * 3 ^ j * w + c - (6 * 3 ^ j * w' + c)) = 6 * 3 ^ j * w' + c by ring] at this
  · intro h1
    have := dvd_add h1 hd
    rwa [show 6 * 3 ^ j * w' + c + (6 * 3 ^ j * w + c - (6 * 3 ^ j * w' + c)) = 6 * 3 ^ j * w + c by ring] at this

theorem period_exists (G : List ℕ) (hG : ∀ q ∈ G, q.Prime ∧ 5 ≤ q) :
    ∃ L : ℕ, 1 ≤ L ∧ ∀ q ∈ G, (q : ℤ) ∣ 3 ^ L - 1 := by
  induction G with
  | nil => exact ⟨1, le_refl _, by simp⟩
  | cons q G ih =>
    obtain ⟨L, hL1, hL⟩ := ih (fun r hr => hG r (List.mem_cons_of_mem q hr))
    obtain ⟨hqp, hq5⟩ := hG q List.mem_cons_self
    have hcop : IsCoprime (3 : ℤ) (q : ℤ) := by
      have h := Nat.isCoprime_iff_coprime.mpr ((Nat.coprime_primes Nat.prime_three hqp).mpr (by omega))
      exact_mod_cast h
    have hf := Int.prime_dvd_pow_sub_one hqp hcop
    refine ⟨(q - 1) * L, ?_, ?_⟩
    · have := Nat.mul_le_mul (show 1 ≤ q - 1 by omega) hL1
      simpa using this
    · intro r hr
      rcases List.mem_cons.mp hr with rfl | hr
      · have h2 := sub_dvd_pow_sub_pow ((3 : ℤ) ^ (r - 1)) 1 L
        rw [one_pow, ← pow_mul] at h2
        exact hf.trans h2
      · have h2 := sub_dvd_pow_sub_pow ((3 : ℤ) ^ L) 1 (q - 1)
        rw [one_pow, ← pow_mul, mul_comm L] at h2
        exact (hL r hr).trans h2

theorem ray_zero_free (G : List ℕ) (hG : ∀ q ∈ G, 2 ≤ q) {w : ℤ} (hw : ∀ q ∈ G, (q : ℤ) ∣ w) (j : ℕ) :
    ∀ q ∈ G, ¬ (q : ℤ) ∣ 6 * 3 ^ j * w - 1 ∧ ¬ (q : ℤ) ∣ 6 * 3 ^ j * w + 1 :=
  fun q hq => nat_escape (hG q hq) (Dvd.dvd.mul_left (hw q hq) _)

theorem ray_center_big {w : ℤ} (hw : 1 ≤ w) (j : ℕ) : (j : ℤ) < 6 * 3 ^ j * w := by
  have := nat_lt_three_pow j
  have : (0 : ℤ) < 3 ^ j := by positivity
  nlinarith

theorem ray_unblocked (G : List ℕ) (hG : ∀ q ∈ G, 2 ≤ q) {w : ℤ} (hw1 : 1 ≤ w) (hw : ∀ q ∈ G, (q : ℤ) ∣ w)
    (N : ℤ) : ¬ blockedBy (rayOf w) G N := by
  intro hb
  have hN := Int.self_le_toNat N
  have hbig := ray_center_big hw1 N.toNat
  obtain ⟨q, hq, -, -, -, hd⟩ := hb _ ⟨N.toNat, rfl⟩ (by omega)
  have hf := ray_zero_free G hG hw N.toNat q hq
  rcases hd with hd | hd
  · exact hf.1 hd
  · exact hf.2 hd

theorem ray_blocked_iff (G : List ℕ) (hG : ∀ q ∈ G, q.Prime ∧ 5 ≤ q) {w : ℤ} (hw1 : 1 ≤ w) :
    (∃ N, blockedBy (rayOf w) G N) ↔
      ∀ j : ℕ, ∃ q ∈ G, (q : ℤ) ∣ 6 * 3 ^ j * w - 1 ∨ (q : ℤ) ∣ 6 * 3 ^ j * w + 1 := by
  constructor
  · rintro ⟨N, hb⟩ j
    obtain ⟨L, hL1, hL⟩ := period_exists G hG
    have hN := Int.self_le_toNat N
    have hbig := ray_center_big hw1 (j + L * N.toNat)
    have hLk : N.toNat ≤ j + L * N.toNat := by nlinarith
    obtain ⟨q, hq, -, -, -, hd⟩ := hb _ ⟨j + L * N.toNat, rfl⟩ (by push_cast at hbig ⊢; omega)
    refine ⟨q, hq, ?_⟩
    simp only [sub_eq_add_neg] at hd ⊢
    rcases hd with hd | hd
    · exact Or.inl ((ray_period_mul (hL q hq) w _ j _).mp hd)
    · exact Or.inr ((ray_period_mul (hL q hq) w _ j _).mp hd)
  · intro h
    refine ⟨((G.map (fun q : ℕ => q ^ 2)).sum : ℤ), ?_⟩
    rintro M ⟨j, rfl⟩ hM
    obtain ⟨q, hq, hd⟩ := h j
    have hs := list_mem_le_sum (List.mem_map.mpr ⟨q, hq, rfl⟩ : q ^ 2 ∈ G.map (fun q : ℕ => q ^ 2))
    have hs' : (q : ℤ) ^ 2 ≤ (((G.map (fun q : ℕ => q ^ 2)).sum : ℕ) : ℤ) := by exact_mod_cast hs
    exact ⟨q, hq, (hG q hq).1, (hG q hq).2, by linarith, hd⟩

end LineS
