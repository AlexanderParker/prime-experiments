import LineSK45Cut

/-!
# Line S, K46: the sign of a column

* `omega_mul`: Omega is additive on nonzero products.
* `liou_mul`, `liou_flip`: the member sign is multiplicative; a row flips it.
* `carry`: multiplying both members by one row leaves the column sign unchanged.
* `no_double`: a row above 2 never divides both members of a column.
* `omega_le_two`: a number whose prime factors all exceed `c` and which is below `c^3` has Omega at most 2.
* `det_comb`: passing to a row's comb keeps the determinant of the pair of linear forms.
-/

namespace LineS

/-- The member sign (-1)^Omega(N). -/
def liou (N : ℕ) : ℤ := (-1) ^ N.primeFactorsList.length

theorem omega_mul {a b : ℕ} (ha : a ≠ 0) (hb : b ≠ 0) :
    (a * b).primeFactorsList.length = a.primeFactorsList.length + b.primeFactorsList.length := by
  rw [(Nat.perm_primeFactorsList_mul ha hb).length_eq, List.length_append]

theorem liou_mul {a b : ℕ} (ha : a ≠ 0) (hb : b ≠ 0) : liou (a * b) = liou a * liou b := by
  unfold liou; rw [omega_mul ha hb, pow_add]

theorem liou_flip {p N : ℕ} (hp : p.Prime) (hN : N ≠ 0) : liou (p * N) = - liou N := by
  rw [liou_mul hp.ne_zero hN]
  unfold liou; rw [Nat.primeFactorsList_prime hp]; simp

theorem carry {p a b : ℕ} (hp : p.Prime) (ha : a ≠ 0) (hb : b ≠ 0) :
    liou (p * a) * liou (p * b) = liou a * liou b := by
  rw [liou_flip hp ha, liou_flip hp hb]; ring

theorem no_double {p a : ℕ} (hp : p.Prime) (h2 : p ≠ 2) (h1 : p ∣ a) (h3 : p ∣ a + 2) : False := by
  have h : p ∣ 2 := (Nat.dvd_add_right h1).1 h3
  have hle : p ≤ 2 := Nat.le_of_dvd (by norm_num) h
  have := hp.two_le
  omega

theorem pow_le_prod (c : ℕ) : ∀ l : List ℕ, (∀ x ∈ l, c < x) → c ^ l.length ≤ l.prod
  | [], _ => by simp
  | x :: l, h => by
    have hx : c < x := h x (List.mem_cons_self ..)
    have hl := pow_le_prod c l (fun y hy => h y (List.mem_cons_of_mem _ hy))
    rw [List.length_cons, List.prod_cons, pow_succ, mul_comm (c ^ l.length) c]
    exact Nat.mul_le_mul hx.le hl

theorem omega_le_two {c N : ℕ} (hc : ∀ p ∈ N.primeFactorsList, c < p) (hN : N < c ^ 3) :
    N.primeFactorsList.length ≤ 2 := by
  by_contra h
  have hc0 : 0 < c := by
    rcases Nat.eq_zero_or_pos c with rfl | h0
    · simp at hN
    · exact h0
  have hN0 : N ≠ 0 := by rintro rfl; simp at h
  have h1 := pow_le_prod c _ hc
  rw [Nat.prod_primeFactorsList hN0] at h1
  have h2 : c ^ 3 ≤ c ^ N.primeFactorsList.length := Nat.pow_le_pow_right hc0 (by omega)
  omega

theorem det_comb (a1 b1 a2 b2 p n0 e : ℤ) (h : a1 * n0 + b1 = p * e) :
    a1 * (a2 * n0 + b2) - (a2 * p) * e = a1 * b2 - a2 * b1 := by
  linear_combination a2 * h

end LineS
