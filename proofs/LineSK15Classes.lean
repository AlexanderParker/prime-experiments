import LineSK4ThmFZ
import LineSK7Identities

/-!
# Line S, K15: the class reduction (F3) and the row 5 alone

A machine split into low rows and free rows, `low ++ free`.  A class is a phase vector `f` of the low rows;
its fixed columns are the columns of `V` the low rows leave open at `f` (their number is `X low f V`);
`exactC` is the probability that the free rows strike every fixed column.

* `class_average`: `P(X = 0)` on `low ++ free` is the mean over the classes of `exactC`.
* `exactC_eq_c`: `exactC = c free (openSet low f V)`.
* `Ex_pow_X`: `E z^X = G(z)`, `G` the generating function of the law of `X` on `0..L`, for `|V| ≤ L`.
* `F3_reduction`: if every class has `exactC ≤ (1 - δ)^(X_low)` (`D_f ≤ 0`) and the low machine obeys GF at
  the one tilt `z = 1 - δ`, `E_low (1 - δ)^(X_low) ≤ (1 - d_low + d_low (1 - δ))^L`, then
  `P(X = 0) ≤ (1 - d_low δ)^L`.  `F3_period`: the same for the count `N(V)` over one period;
  `F3_twin`: two teeth, `d = ∏ (1 - 2/p)` splits as `d_low δ`.
* `exists_class_above`: if `N(V) > P (1 - d)^L` and the low machine obeys GF at `1 - δ`, some class has
  `exactC > (1 - δ)^(X_low)`.
* `row_five_base`: the row 5 alone in two teeth, `E z^X ≤ (1 - 3/5 + (3/5) z)^L` at every `z ≥ 0` and every
  `L` (window `0 .. L - 1`).  Mechanism: the pattern open, struck, open, open, struck repeats with the
  period 5, so `X = 3 m + c_f(r)` for `L = 5 m + r`; `z^3 ≤ ((2 + 3z)/5)^5` and the five remainders
  `R_r(z) ≤ ((2 + 3z)/5)^r`, each difference `(1 - z)^2` times a polynomial with nonnegative coefficients.
-/

open Finset

namespace LineS

section general

variable {β α : Type} [DecidableEq α]

/-- The exact covering of the class `f`: the free rows strike every column the low rows leave open. -/
noncomputable def exactC (low free : List (Row β α)) (V : Finset α) (f : List β) : ℝ :=
  Ex free (fun g => if X (low ++ free) (f ++ g) V = 0 then 1 else 0)

/-- The class average. -/
theorem class_average (low free : List (Row β α)) (V : Finset α) :
    Ex (low ++ free) (fun l => if X (low ++ free) l V = 0 then 1 else 0)
      = Ex low (fun f => exactC low free V f) := by
  rw [Ex_append]
  rfl

theorem exactC_eq_c (low free : List (Row β α)) (V : Finset α) (f : List β) (hf : f.length = low.length) :
    exactC low free V f = c free (openSet low f V) := by
  unfold exactC c
  apply Ex_congr
  intro g _
  unfold X
  rw [openSet_append low free f g V hf]
  simp only [Finset.card_eq_zero]

/-- `E z^X` is the generating function of the law of `X`. -/
theorem Ex_pow_X (rs : List (Row β α)) (V : Finset α) (L : ℕ) (hL : V.card ≤ L) (z : ℝ) :
    Ex rs (fun l => z ^ (X rs l V))
      = Gf (fun k => Ex rs (fun l => if X rs l V = k then 1 else 0)) L z := by
  unfold Gf
  have hpt : ∀ l, z ^ (X rs l V)
      = ∑ k ∈ range (L + 1), (if X rs l V = k then (1:ℝ) else 0) * z ^ k := by
    intro l
    have hX : X rs l V ≤ L := le_trans (Finset.card_le_card (openSet_subset rs l V)) hL
    simp only [ite_mul, one_mul, zero_mul]
    rw [Finset.sum_ite_eq]
    rw [if_pos (Finset.mem_range.mpr (by omega))]
  rw [Ex_congr rs _ _ (fun l _ => hpt l), Ex_sum]
  apply Finset.sum_congr rfl
  intro k _
  rw [show (fun l => (if X rs l V = k then (1:ℝ) else 0) * z ^ k)
      = (fun l => z ^ k * (if X rs l V = k then (1:ℝ) else 0)) from funext (fun l => mul_comm _ _), Ex_smul]
  ring

/-- F3: `D_f ≤ 0` at every class and GF of the low machine at `z = 1 - δ` give the twin lemma. -/
theorem F3_reduction (low free : List (Row β α)) (V : Finset α) (δ dl : ℝ) (L : ℕ)
    (hD : ∀ f, f.length = low.length → c free (openSet low f V) ≤ (1 - δ) ^ (X low f V))
    (hGF : Ex low (fun f => (1 - δ) ^ (X low f V)) ≤ (1 - dl + dl * (1 - δ)) ^ L) :
    Ex (low ++ free) (fun l => if X (low ++ free) l V = 0 then 1 else 0) ≤ (1 - dl * δ) ^ L := by
  rw [class_average]
  calc Ex low (fun f => exactC low free V f) ≤ Ex low (fun f => (1 - δ) ^ (X low f V)) := by
        apply Ex_mono
        intro f hf
        rw [exactC_eq_c low free V f hf]
        exact hD f hf
    _ ≤ (1 - dl + dl * (1 - δ)) ^ L := hGF
    _ = (1 - dl * δ) ^ L := by ring

/-- F3, the contrapositive: a machine above the twin lemma at `L`, with GF of the low machine at
`1 - δ`, has a class above the independent covering. -/
theorem exists_class_above (low free : List (Row β α)) (V : Finset α) (δ dl : ℝ) (L : ℕ)
    (hGF : Ex low (fun f => (1 - δ) ^ (X low f V)) ≤ (1 - dl + dl * (1 - δ)) ^ L)
    (habove : (1 - dl * δ) ^ L < Ex (low ++ free) (fun l => if X (low ++ free) l V = 0 then 1 else 0)) :
    ∃ f, f.length = low.length ∧ (1 - δ) ^ (X low f V) < c free (openSet low f V) := by
  by_contra hno
  push_neg at hno
  have := F3_reduction low free V δ dl L hno hGF
  linarith

end general

/-- F3 over one period of the machine of the moduli `low ++ high`. -/
theorem F3_period (rowOf : ℕ → Row ℕ ℤ) (hΦ : ∀ p, (rowOf p).Φ = range p) (low high : List ℕ)
    (hpos : ∀ p ∈ low ++ high, 0 < p) (hcop : (low ++ high).Pairwise Nat.Coprime) (V : Finset ℤ)
    (δ dl : ℝ) (L : ℕ)
    (hD : ∀ f, f.length = low.length →
      c (high.map rowOf) (openSet (low.map rowOf) f V) ≤ (1 - δ) ^ (X (low.map rowOf) f V))
    (hGF : Ex (low.map rowOf) (fun f => (1 - δ) ^ (X (low.map rowOf) f V)) ≤ (1 - dl + dl * (1 - δ)) ^ L) :
    (Nwin rowOf (low ++ high) V : ℝ) / (low ++ high).prod ≤ (1 - dl * δ) ^ L := by
  rw [Nwin_div rowOf hΦ (low ++ high) hpos hcop V, List.map_append]
  exact F3_reduction (low.map rowOf) (high.map rowOf) V δ dl L
    (fun f hf => hD f (by simpa using hf)) hGF

/-- The product of the twin shares. -/
noncomputable def dTw (ps : List ℕ) : ℝ := (ps.map (fun p : ℕ => 1 - 2 / (p : ℝ))).prod

theorem dTw_append (low high : List ℕ) : dTw (low ++ high) = dTw low * dTw high := by
  unfold dTw
  rw [List.map_append, List.prod_append]

/-- F3 in two teeth: `δ = ∏_high (1 - 2/p)`, `d_low = ∏_low (1 - 2/p)`, `d = d_low δ`. -/
theorem F3_twin (low high : List ℕ) (hprime : ∀ p ∈ low ++ high, p.Prime) (hnd : (low ++ high).Nodup)
    (V : Finset ℤ) (L : ℕ)
    (hD : ∀ f, f.length = low.length →
      c (high.map twinRow) (openSet (low.map twinRow) f V) ≤ (1 - dTw high) ^ (X (low.map twinRow) f V))
    (hGF : Ex (low.map twinRow) (fun f => (1 - dTw high) ^ (X (low.map twinRow) f V))
      ≤ (1 - dTw low + dTw low * (1 - dTw high)) ^ L) :
    (Nwin twinRow (low ++ high) V : ℝ) / (low ++ high).prod ≤ (1 - dTw (low ++ high)) ^ L := by
  rw [dTw_append]
  exact F3_period twinRow (fun p => rfl) low high (fun p hp => (hprime p hp).pos)
    (coprime_of_primes _ hprime hnd) V (dTw high) (dTw low) L hD hGF

/-! ## The row 5 alone -/

/-- The opening of the row 5 at the residue `u`: struck at `u = 1, 4 mod 5`. -/
def o5 (u : ℕ) : ℕ := if u % 5 = 1 ∨ u % 5 = 4 then 0 else 1

def S5 (f L : ℕ) : ℕ := ∑ i ∈ range L, o5 (f + i)

theorem twin5_hit_iff (f i : ℕ) :
    (twinRow 5).hit f (i : ℤ) = true ↔ ((f + i) % 5 = 1 ∨ (f + i) % 5 = 4) := by
  simp only [twinRow, decide_eq_true_eq]
  omega

theorem Ico_zero_succ (L : ℕ) :
    Finset.Ico (0 : ℤ) ((L + 1 : ℕ) : ℤ) = insert (L : ℤ) (Finset.Ico 0 (L : ℤ)) := by
  ext x
  simp only [Finset.mem_Ico, Finset.mem_insert]
  push_cast
  omega

theorem X5_eq (f : ℕ) : ∀ L : ℕ, X [twinRow 5] [f] (Finset.Ico (0 : ℤ) (L : ℤ)) = S5 f L
  | 0 => by simp [X, openSet, S5]
  | L + 1 => by
      rw [Ico_zero_succ]
      unfold S5
      rw [Finset.sum_range_succ]
      rw [show ∑ x ∈ range L, o5 (f + x) = S5 f L from rfl, ← X5_eq f L]
      unfold X openSet
      rw [Finset.filter_insert]
      have hopn : opn [twinRow 5] [f] (L : ℤ) = !((twinRow 5).hit f (L : ℤ)) := by
        simp [opn]
      by_cases h : (f + L) % 5 = 1 ∨ (f + L) % 5 = 4
      · have hh : (twinRow 5).hit f (L : ℤ) = true := (twin5_hit_iff f L).mpr h
        rw [if_neg (by rw [hopn, hh]; simp)]
        unfold o5
        rw [if_pos h, add_zero]
      · have hh : (twinRow 5).hit f (L : ℤ) = false := by
          by_contra hc
          exact h ((twin5_hit_iff f L).mp (by simpa using hc))
        rw [if_pos (by rw [hopn, hh]; simp), Finset.card_insert_of_notMem]
        · unfold o5
          rw [if_neg h]
        · intro hm
          have := (Finset.mem_filter.mp hm).1
          simp at this

theorem sum5 (n : ℕ) : ∑ i ∈ range 5, o5 (n + i) = 3 := by
  have h : ∀ i, o5 (n + i) = o5 (n % 5 + i) := by
    intro i
    unfold o5
    have : (n + i) % 5 = (n % 5 + i) % 5 := by omega
    rw [this]
  simp only [h]
  have hm : n % 5 < 5 := Nat.mod_lt _ (by norm_num)
  generalize n % 5 = m at hm
  interval_cases m <;> simp [Finset.sum_range_succ, o5]

theorem S5_add5 (f L : ℕ) : S5 f (L + 5) = S5 f L + 3 := by
  unfold S5
  rw [Finset.sum_range_add]
  congr 1
  rw [← sum5 (f + L)]
  apply Finset.sum_congr rfl
  intro i _
  rw [add_assoc]

theorem S5_mul (f r : ℕ) : ∀ m : ℕ, S5 f (5 * m + r) = 3 * m + S5 f r
  | 0 => by simp
  | m + 1 => by
      rw [show 5 * (m + 1) + r = (5 * m + r) + 5 by ring, S5_add5, S5_mul f r m]
      ring

theorem Ex_row5 (F : List ℕ → ℝ) : Ex [twinRow 5] F = (∑ f ∈ range 5, F [f]) / 5 := by
  simp [Ex, twinRow]

theorem pow3_le (z : ℝ) (hz : 0 ≤ z) : z ^ 3 ≤ ((2 + 3 * z) / 5) ^ 5 := by
  nlinarith [mul_nonneg (sq_nonneg (1 - z))
    (by positivity : (0:ℝ) ≤ 243 * z ^ 3 + 1296 * z ^ 2 + 304 * z + 32)]

theorem rem5_le (z : ℝ) (hz : 0 ≤ z) (r : ℕ) (hr : r < 5) :
    (∑ f ∈ range 5, z ^ (S5 f r)) / 5 ≤ ((2 + 3 * z) / 5) ^ r := by
  interval_cases r
  · simp [S5]
  · simp [S5, Finset.sum_range_succ, o5]
    nlinarith
  · simp [S5, Finset.sum_range_succ, o5]
    nlinarith [sq_nonneg (1 - z)]
  · simp [S5, Finset.sum_range_succ, o5]
    nlinarith [mul_nonneg (sq_nonneg (1 - z)) (by positivity : (0:ℝ) ≤ 27 * z + 8)]
  · simp [S5, Finset.sum_range_succ, o5]
    nlinarith [mul_nonneg (sq_nonneg (1 - z)) (by positivity : (0:ℝ) ≤ 81 * z ^ 2 + 128 * z + 16)]

/-- The row 5 alone in two teeth obeys GF at every `L` and every `z ≥ 0`. -/
theorem row_five_base (L : ℕ) (z : ℝ) (hz : 0 ≤ z) :
    Ex [twinRow 5] (fun l => z ^ (X [twinRow 5] l (Finset.Ico (0 : ℤ) (L : ℤ))))
      ≤ (1 - 3 / 5 + 3 / 5 * z) ^ L := by
  rw [Ex_row5]
  simp only [X5_eq]
  have hw : (1 - 3 / 5 + 3 / 5 * z) = (2 + 3 * z) / 5 := by ring
  rw [hw]
  set w := (2 + 3 * z) / 5 with hwdef
  have hw0 : 0 ≤ w := by positivity
  obtain ⟨m, r, hr, rfl⟩ : ∃ m r, r < 5 ∧ L = 5 * m + r := ⟨L / 5, L % 5, Nat.mod_lt _ (by norm_num), by omega⟩
  simp only [S5_mul, pow_add, pow_mul]
  rw [← Finset.mul_sum]
  have h1 : (z ^ 3) ^ m ≤ (w ^ 5) ^ m := pow_le_pow_left₀ (by positivity) (pow3_le z hz) m
  have h2 := rem5_le z hz r hr
  have h3 : 0 ≤ (∑ f ∈ range 5, z ^ (S5 f r)) / 5 :=
    div_nonneg (Finset.sum_nonneg (fun f _ => pow_nonneg hz _)) (by norm_num)
  calc (z ^ 3) ^ m * (∑ f ∈ range 5, z ^ (S5 f r)) / 5
      = (z ^ 3) ^ m * ((∑ f ∈ range 5, z ^ (S5 f r)) / 5) := by ring
    _ ≤ (w ^ 5) ^ m * w ^ r := mul_le_mul h1 h2 h3 (by positivity)

end LineS
