import LineSK89Deep

/-!
# Line S, K90: one base, and what the Chinese remainder step gives toward it

`twinCol j y`: `y ≠ 0`, `3^j ∣ y`, both members `1 ∓ 6y` prime and below `F_j^2`.

* H1. `row_once`: a number `r` with `|r| > 1` divides at most one leg of one base over all levels (from
  `legs_disjoint`, K74). So a twin column serves a base at most twice, once through each member.
* H2. `rows_crt`: for any finite list of scales and columns with distinct `y` and prime left members of the right
  depth, one base carries every member on a level-`j` leg (`deep_member`, `row_class`, `crt_free`, joined along the
  list). `finite_rows`: one base has `certRow n j` at every scale of a finite list of distinct twin columns.
* H3. `window_col`, `col_big`, `window_list`, `cert_win`: `window_finite`: `windowFree` holds exactly when for every
  bound `J` and every `r` some base has `certRow` at `r` distinct levels `≥ J`. `cert_finite`: `certFree n` holds exactly
  when for every `J` and `r` the base `n` itself has `certRow` at `r` distinct levels `≥ J`. The two differ only in the
  order of "for every r" and "there is a base".
* H4. `row_square`: a row through a prime member `p` is `p ∣ T^j(6n)^2 - 1`; with `row_class` (K79) it depends only on
  `n mod p`.
-/

namespace LineS

def twinCol (j : ℕ) (y : ℤ) : Prop :=
  y ≠ 0 ∧ (3 : ℤ) ^ j ∣ y ∧ |1 - 6 * y| < (6 * 3 ^ j - 1) ^ 2 ∧ |1 + 6 * y| < (6 * 3 ^ j - 1) ^ 2 ∧
    Prime (1 - 6 * y) ∧ Prime (1 + 6 * y)

theorem row_once (n : ℤ) {r s s' : ℤ} {j k : ℕ} (hr : 1 < |r|) (hs : s = 1 ∨ s = -1) (hs' : s' = 1 ∨ s' = -1)
    (h1 : r ∣ Tc^[j] (6 * n) + s) (h2 : r ∣ Tc^[k] (6 * n) + s') : j = k ∧ s = s' := by
  rcases legs_disjoint n hs hs' h1 h2 with h | h
  · rcases Int.isUnit_iff.mp h with h | h <;> rw [h] at hr <;> norm_num at hr
  · exact h

theorem row_square {p : ℤ} (hp : Prime p) (n : ℤ) (j : ℕ) :
    (p ∣ Tc^[j] (6 * n) - 1 ∨ p ∣ Tc^[j] (6 * n) + 1) ↔ p ∣ (Tc^[j] (6 * n)) ^ 2 - 1 := by
  rw [show (Tc^[j] (6 * n)) ^ 2 - 1 = (Tc^[j] (6 * n) - 1) * (Tc^[j] (6 * n) + 1) by ring]
  exact ⟨fun h => h.elim (fun h => dvd_mul_of_dvd_left h _) (fun h => dvd_mul_of_dvd_right h _),
    fun h => hp.dvd_or_dvd h⟩

theorem rows_crt (L : List (ℕ × ℤ)) (hnd : (L.map Prod.snd).Nodup)
    (h : ∀ c ∈ L, Prime (1 - 6 * c.2) ∧ (3 : ℤ) ^ c.1 ∣ c.2) :
    ∃ n : ℤ, ∀ c ∈ L, (1 - 6 * c.2) ∣ Tc^[c.1] (6 * n) + 1 := by
  induction L with
  | nil => exact ⟨0, fun c hc => by simp at hc⟩
  | cons c L ih =>
    rw [List.map_cons, List.nodup_cons] at hnd
    obtain ⟨n0, hn0⟩ := ih hnd.2 (fun c' hc' => h c' (List.mem_cons_of_mem _ hc'))
    obtain ⟨hp, h3⟩ := h c (List.mem_cons.mpr (Or.inl rfl))
    have e1 : (1 : ℤ) + 6 * -c.2 = 1 - 6 * c.2 := by ring
    have hp' : Prime (1 + 6 * -c.2) := by rw [e1]; exact hp
    obtain ⟨n1, hn1⟩ := deep_member hp' (dvd_neg.mpr h3)
    rw [e1] at hn1
    have hcop : IsCoprime (1 - 6 * c.2) ((L.map (fun c' : ℕ × ℤ => 1 - 6 * c'.2)).prod) := by
      rw [Irreducible.coprime_iff_not_dvd hp.irreducible]
      intro hd
      obtain ⟨a, ha, hda⟩ := (Prime.dvd_prod_iff hp).mp hd
      obtain ⟨c', hc', rfl⟩ := List.mem_map.mp ha
      have hp2 := (h c' (List.mem_cons_of_mem _ hc')).1
      have e := (Nat.prime_dvd_prime_iff_eq (Int.prime_iff_natAbs_prime.mp hp)
        (Int.prime_iff_natAbs_prime.mp hp2)).mp (Int.natAbs_dvd_natAbs.mpr hda)
      rcases Int.natAbs_eq_natAbs_iff.mp e with e | e
      · exact hnd.1 (List.mem_map.mpr ⟨c', hc', by linarith⟩)
      · omega
    obtain ⟨m, c1, c2⟩ := crt_free hcop n1 n0
    refine ⟨m, fun c' hc' => ?_⟩
    rcases List.mem_cons.mp hc' with he | hc'
    · rw [he]
      have t := (row_class c1 c.1 (-1)).mpr (by rw [sub_neg_eq_add]; exact hn1)
      rwa [sub_neg_eq_add] at t
    · have hd : (1 - 6 * c'.2) ∣ m - n0 :=
        (List.dvd_prod (List.mem_map.mpr ⟨c', hc', rfl⟩)).trans c2
      have t := (row_class hd c'.1 (-1)).mpr (by rw [sub_neg_eq_add]; exact hn0 c' hc')
      rwa [sub_neg_eq_add] at t

theorem finite_rows (L : List (ℕ × ℤ)) (hnd : (L.map Prod.snd).Nodup) (h : ∀ c ∈ L, twinCol c.1 c.2) :
    ∃ n : ℤ, ∀ c ∈ L, certRow n c.1 := by
  obtain ⟨n, hn⟩ := rows_crt L hnd (fun c hc => by
    have hc' := h c hc
    unfold twinCol at hc'
    obtain ⟨-, h3, -, -, p1, -⟩ := hc'
    exact ⟨p1, h3⟩)
  refine ⟨n, fun c hc => ?_⟩
  have hc' := h c hc
  unfold twinCol at hc'
  obtain ⟨hy0, h3, b1, b2, -, p2⟩ := hc'
  obtain ⟨n', hn'⟩ := deep_member p2 h3
  exact ⟨c.2, hy0, b1, b2, Or.inr (hn c hc), n', Or.inr hn'⟩

theorem window_col (h : windowFree) (J : ℕ) : ∃ j : ℕ, J ≤ j ∧ 1 ≤ j ∧ ∃ y : ℤ, twinCol j y := by
  obtain ⟨j, hj, hj1, y, hy, h3, s1, s2, hO⟩ := h J
  have hp := (regime_twin_iff hy h3 s1 s2).mpr ((bridge hy h3 s1 s2).mp hO)
  exact ⟨j, hj, hj1, y, by unfold twinCol; exact ⟨hy, h3, s1, s2, hp.1, hp.2⟩⟩

theorem col_big {j : ℕ} {y : ℤ} (h : twinCol j y) : (j : ℤ) < |y| := by
  unfold twinCol at h
  obtain ⟨hy, h3, -⟩ := h
  have a1 : (3 : ℤ) ^ j ≤ |y| := Int.le_of_dvd (abs_pos.mpr hy) ((dvd_abs _ _).mpr h3)
  have := nat_lt_three_pow j
  linarith

theorem window_list (h : windowFree) (r : ℕ) : ∀ J : ℕ, ∃ L : List (ℕ × ℤ), L.length = r ∧
    (L.map Prod.snd).Nodup ∧ (L.map Prod.fst).Nodup ∧ ∀ c ∈ L, J ≤ c.1 ∧ 1 ≤ c.1 ∧ twinCol c.1 c.2 := by
  induction r with
  | zero => intro J; exact ⟨[], rfl, List.nodup_nil, List.nodup_nil, fun c hc => by simp at hc⟩
  | succ r ih =>
    intro J
    obtain ⟨j0, hj0, hj1, y0, hc0⟩ := window_col h J
    obtain ⟨L, hl, hn2, hn1, hL⟩ := ih (j0 + 1 + y0.natAbs)
    refine ⟨(j0, y0) :: L, by simp [hl], ?_, ?_, ?_⟩
    · rw [List.map_cons, List.nodup_cons]
      refine ⟨fun hm => ?_, hn2⟩
      obtain ⟨c, hc, hcy⟩ := List.mem_map.mp hm
      have hcy' : c.2 = y0 := hcy
      obtain ⟨hJ, -, hcol⟩ := hL c hc
      have hb := col_big hcol
      rw [hcy'] at hb
      have hJ' : ((j0 + 1 + y0.natAbs : ℕ) : ℤ) ≤ (c.1 : ℤ) := by exact_mod_cast hJ
      simp only [Nat.cast_add, Nat.cast_one, Int.natCast_natAbs] at hJ'
      have : (0 : ℤ) ≤ j0 := Nat.cast_nonneg j0
      linarith
    · rw [List.map_cons, List.nodup_cons]
      refine ⟨fun hm => ?_, hn1⟩
      obtain ⟨c, hc, hcj⟩ := List.mem_map.mp hm
      have hcj' : c.1 = j0 := hcj
      have := (hL c hc).1
      omega
    · intro c hc
      rcases List.mem_cons.mp hc with he | hc
      · rw [he]; exact ⟨hj0, hj1, hc0⟩
      · obtain ⟨hJ, h1, hcol⟩ := hL c hc
        exact ⟨by omega, h1, hcol⟩

theorem cert_win {n : ℤ} {j J : ℕ} (hc : certRow n j) (hJ : J ≤ j) (hj1 : 1 ≤ j) :
    ∃ j : ℕ, J ≤ j ∧ 1 ≤ j ∧ ∃ y : ℤ, y ≠ 0 ∧ (3 : ℤ) ^ j ∣ y ∧
      |1 - 6 * y| < (6 * 3 ^ j - 1) ^ 2 ∧ |1 + 6 * y| < (6 * 3 ^ j - 1) ^ 2 ∧ colOpen (6 * 3 ^ j - 1) y := by
  obtain ⟨y, hy, s1, s2, h1, n', h2⟩ := hc
  have h3 := leg_column h1
  exact ⟨j, hJ, hj1, y, hy, h3, s1, s2, (bridge hy h3 s1 s2).mpr ⟨⟨n, h1⟩, ⟨n', h2⟩⟩⟩

theorem window_finite : windowFree ↔ ∀ J r : ℕ, ∃ n : ℤ, ∃ L : List ℕ, L.length = r ∧ L.Nodup ∧
    ∀ j ∈ L, J ≤ j ∧ 1 ≤ j ∧ certRow n j := by
  constructor
  · intro h J r
    obtain ⟨L, hl, hn2, hn1, hL⟩ := window_list h r J
    obtain ⟨n, hn⟩ := finite_rows L hn2 (fun c hc => (hL c hc).2.2)
    refine ⟨n, L.map Prod.fst, by rw [List.length_map, hl], hn1, fun j hj => ?_⟩
    obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hj
    exact ⟨(hL c hc).1, (hL c hc).2.1, hn c hc⟩
  · intro h J
    obtain ⟨n, L, hl, -, hL⟩ := h J 1
    obtain ⟨j, hj⟩ := List.exists_mem_of_ne_nil L (by rintro rfl; simp at hl)
    obtain ⟨hJ, hj1, hc⟩ := hL j hj
    exact cert_win hc hJ hj1

theorem cert_finite (n : ℤ) : certFree n ↔ ∀ J r : ℕ, ∃ L : List ℕ, L.length = r ∧ L.Nodup ∧
    ∀ j ∈ L, J ≤ j ∧ 1 ≤ j ∧ certRow n j := by
  constructor
  · intro h J r
    induction r generalizing J with
    | zero => exact ⟨[], rfl, List.nodup_nil, fun j hj => by simp at hj⟩
    | succ r ih =>
      obtain ⟨k, hk, hk1, hc⟩ := h J
      obtain ⟨L, hl, hnd, hL⟩ := ih (k + 1)
      refine ⟨k :: L, by simp [hl], List.nodup_cons.mpr ⟨fun hm => ?_, hnd⟩, fun j hj => ?_⟩
      · have := (hL k hm).1
        omega
      · rcases List.mem_cons.mp hj with he | hj
        · rw [he]; exact ⟨hk, hk1, hc⟩
        · obtain ⟨a, b, c⟩ := hL j hj
          exact ⟨by omega, b, c⟩
  · intro h K
    obtain ⟨L, hl, -, hL⟩ := h K 1
    obtain ⟨j, hj⟩ := List.exists_mem_of_ne_nil L (by rintro rfl; simp at hl)
    exact ⟨j, hL j hj⟩

end LineS
