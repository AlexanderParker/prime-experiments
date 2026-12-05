/-!
# Line S, K13: the integer check of OS on a machine, by kernel evaluation

One tooth, the machine of the primes `ps`, period `P = ∏ ps`; the column `x` is open iff no row divides
`x`; `c_k` the number of starts `s` of the period whose window `s .. s + L - 1` has `k` openings; `A` the
openings of a period.  OS at `L` in integers: for every `k`,
`A Σ_(j ≥ k) (L - j) c_j - (P - A) Σ_(j ≥ k+1) j c_j ≥ 0` (this is `P^2 T_k`).
The theorems below are checked by `decide +kernel` (kernel evaluation, no compiled code).
-/

namespace LineS

def isOpenC (ps : List Nat) (x : Nat) : Bool := ps.all (fun p => x % p != 0)

def cntW (ps : List Nat) (s L : Nat) : Nat :=
  ((List.range L).filter (fun i => isOpenC ps (s + i))).length

def bump : List Nat → Nat → List Nat
  | [], _ => []
  | c :: cs, 0 => (c + 1) :: cs
  | c :: cs, k + 1 => c :: bump cs k

def histC (ps : List Nat) (P L : Nat) : List Nat :=
  (List.range P).foldl (fun h s => bump h (cntW ps s L)) (List.replicate (L + 1) 0)

def osAt (ps : List Nat) (L : Nat) : Bool :=
  let P := ps.foldl (· * ·) 1
  let A : Int := ((List.range P).filter (isOpenC ps)).length
  let c := histC ps P L
  (List.range (L + 1)).all (fun k =>
    let s1 : Int := (List.range (L + 1)).foldl
      (fun acc j => if k ≤ j then acc + ((L : Int) - j) * (c.getD j 0 : Int) else acc) 0
    let s2 : Int := (List.range (L + 1)).foldl
      (fun acc j => if k + 1 ≤ j then acc + (j : Int) * (c.getD j 0 : Int) else acc) 0
    decide (0 ≤ A * s1 - ((P : Int) - A) * s2))

def osUpTo (ps : List Nat) (Lmax : Nat) : Bool := (List.range (Lmax + 1)).all (fun L => osAt ps L)

theorem os_2_3_5 : osUpTo [2, 3, 5] 30 = true := by decide +kernel

theorem os_2_7 : osUpTo [2, 3, 5, 7] 58 = true := by decide +kernel

end LineS
