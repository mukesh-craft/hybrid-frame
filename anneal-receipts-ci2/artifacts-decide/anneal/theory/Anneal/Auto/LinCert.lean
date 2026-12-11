-- Copyright 2026 The Fuchsia Authors
--
-- Licensed under a BSD-style license <LICENSE-BSD>, Apache License, Version 2.0
-- <LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0>, or the MIT
-- license <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your option.
-- This file may not be copied, modified, or distributed except according to
-- those terms.

module
prelude
public import Init.Core
public import Init.NotationExtra
public import Init.SimpLemmas
public import Init.Data.Nat.Basic
public import Init.Data.Nat.Div.Basic
public import Init.Data.Int.Basic
public import Init.Data.BitVec.BasicAux
public import Init.Data.List.Basic
public import Anneal.InitLemmas
public import Anneal.LinearArith
public import Anneal.Framework.StepWp

public section

/-!
# Reflective Linear-Arithmetic Farkas Certifier (`Anneal.Auto.LinCert`)

Pass-1-portable (`prelude` + `foundation-lock.json` `Init.*` only, zero
`Quot.sound`, zero `Classical.choice`, zero `Lean.ofReduceBool`, zero
`._unsafe_rec`, zero banned tactics) Farkas linear-inequality certificate
checker sealed behind zero-`Prop`-argument
`Anneal.Framework.StepWp.BoolCertCut`.

1. **Sparse Integer Linear Normal Forms (`ILinExpr`, `ILinPoly`):** Evaluates
   integer linear combinations over variable environments `Nat → Int` and
   normalizes expressions into strictly sorted, zero-pruned sparse polynomials.
2. **Sealed Farkas Contradiction (`farkasCheck`, `farkas_contradiction`):**
   Given a list of `(weight, expr)` pairs with `0 ≤ expr.eval env` for every
   entry (`AllGeZero env ps`), if `farkasSumPoly ps` cancels every variable
   term and leaves a strictly negative constant, `farkas_contradiction` derives
   `False` via `BoolCertCut.seal farkasCheck ps rfl`.
3. **Constructive `Nat` / `Int` / `BitVec` Bridges:** Converts `Nat`, `Int`,
   `BitVec.toNat`, and saturating-subtraction inequalities into `0 ≤ e`
   hypotheses and refutation goals without `omega` or `Quot.sound`.

### Relationship to `Anneal.LinearArith`

`Anneal.LinearArith` already provides a Pass-1 `{propext}`-only checker with
multi-step Chvatal-Gomory cutting planes (`CutStep`), and `LinCert` reuses its
`IntBalance` primitives for zero-axiom `Int` ring proofs. `LinCert` stays
separate in this change for three concrete technical reasons:

1. **No `magCap128` (`2^128`) ceiling:** `Anneal.LinearArith.stepCut` caps
   every coefficient, multiplier, and negated RHS at `magCap128 = 2^128`
   (verified by `concl_over_cap_rejected` and `comb_coeff_overflow_rejected` in
   `Anneal.LinearArith`), rejecting `u128` / `2^128`-scale obligations whenever
   negation or scaling reaches `2^128 + 1`. `LinCert` operates over unbounded
   `Int`, handling `2^128` bounds directly without overflow rejection.
2. **Mixed `Nat`/`Int`/`BitVec.toNat` + saturating `Nat.sub` embedding:**
   `Anneal.LinearArith` separates pure `NatCutGoal` (`List Nat`) and
   `IntCutGoal` (`List Int`) grammars without saturating `Nat.sub` bridges,
   whereas `LinCert` embeds mixed `Nat`, `Int`, `BitVec.toNat`, and
   saturating-subtraction inequalities into a single `Nat → Int` environment.
3. **Zero-`Prop`-argument `BoolCertCut` sealing:** `farkas_contradiction` seals
   the reflective check behind `Anneal.Framework.StepWp.BoolCertCut`.

By design, `LinCert` omits Chvatal-Gomory cuts (so parity cuts such as
`2 * x = 2 * y + 1` escalate to `omega` under `(ceiling := quotsound)`).
Follow-up consolidation can lift `Anneal.LinearArith`'s `magCap128` restriction
or add a `BoolCertCut`-sealed unbounded entry point, retarget `lin_cert` to
emit `CutStep` certificates for cutting-plane goals, and retain `LinCert`'s
mixed `Nat`/`Int` refutation bridges.
-/

namespace Anneal.Auto.LinCert

open Anneal.InitLemmas
open Anneal.Framework.StepWp

/-! ## 1. Foundation-Only `Int` Ring Helpers (Zero Axioms) -/

private theorem int_add_comm (a b : Int) : a + b = b + a :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_add
      (Anneal.LinearArith.intBalance_self a)
      (Anneal.LinearArith.intBalance_self b))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_add
        (Anneal.LinearArith.intBalance_self b)
        (Anneal.LinearArith.intBalance_self a))
      (by
        rw [Nat.add_comm (Anneal.LinearArith.intPos b),
          Nat.add_comm (Anneal.LinearArith.intNeg b)]))

private theorem int_add_assoc (a b c : Int) : (a + b) + c = a + (b + c) :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_add
      (Anneal.LinearArith.intBalance_add
        (Anneal.LinearArith.intBalance_self a)
        (Anneal.LinearArith.intBalance_self b))
      (Anneal.LinearArith.intBalance_self c))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_add
        (Anneal.LinearArith.intBalance_self a)
        (Anneal.LinearArith.intBalance_add
          (Anneal.LinearArith.intBalance_self b)
          (Anneal.LinearArith.intBalance_self c)))
      (by
        rw [← Nat.add_assoc (Anneal.LinearArith.intPos a),
          Nat.add_assoc (Anneal.LinearArith.intNeg a)]))

theorem int_add_right_comm (a b c : Int) : a + b + c = a + c + b := by
  rw [int_add_assoc, int_add_comm b c, ← int_add_assoc]

private theorem int_zero_add (a : Int) : (0 : Int) + a = a :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_add
      (Anneal.LinearArith.intBalance_ofNat 0)
      (Anneal.LinearArith.intBalance_self a))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_self a)
      (by rw [Nat.zero_add, Nat.zero_add]))

private theorem int_add_zero (a : Int) : a + (0 : Int) = a := by
  rw [int_add_comm, int_zero_add]

private theorem int_zero_mul (a : Int) : (0 : Int) * a = 0 :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_mul
      (Anneal.LinearArith.intBalance_ofNat 0)
      (Anneal.LinearArith.intBalance_self a))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_ofNat 0)
      (by simp only [Nat.zero_mul, Nat.add_zero]))

private theorem int_mul_zero (a : Int) : a * (0 : Int) = 0 :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_mul
      (Anneal.LinearArith.intBalance_self a)
      (Anneal.LinearArith.intBalance_ofNat 0))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_ofNat 0)
      (by simp only [Nat.mul_zero, Nat.add_zero]))

/-- Commutativity of integer multiplication (zero-axiom, foundation-only). -/
theorem int_mul_comm (a b : Int) : a * b = b * a :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_mul
      (Anneal.LinearArith.intBalance_self a)
      (Anneal.LinearArith.intBalance_self b))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_mul
        (Anneal.LinearArith.intBalance_self b)
        (Anneal.LinearArith.intBalance_self a))
      (by
        rw [Nat.mul_comm (Anneal.LinearArith.intPos b) (Anneal.LinearArith.intPos a),
          Nat.mul_comm (Anneal.LinearArith.intNeg b) (Anneal.LinearArith.intNeg a),
          Nat.mul_comm (Anneal.LinearArith.intPos b) (Anneal.LinearArith.intNeg a),
          Nat.mul_comm (Anneal.LinearArith.intNeg b) (Anneal.LinearArith.intPos a),
          Nat.add_comm (Anneal.LinearArith.intNeg a * Anneal.LinearArith.intPos b)
            (Anneal.LinearArith.intPos a * Anneal.LinearArith.intNeg b)]))

private theorem int_one_mul (a : Int) : (1 : Int) * a = a :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_mul
      (Anneal.LinearArith.intBalance_ofNat 1)
      (Anneal.LinearArith.intBalance_self a))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_self a)
      (by simp only [Nat.one_mul, Nat.zero_mul, Nat.add_zero]))

private theorem int_neg_mul (a b : Int) : Int.neg a * b = Int.neg (a * b) :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_mul
      (Anneal.LinearArith.intBalance_neg (Anneal.LinearArith.intBalance_self a))
      (Anneal.LinearArith.intBalance_self b))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_neg
        (Anneal.LinearArith.intBalance_mul
          (Anneal.LinearArith.intBalance_self a)
          (Anneal.LinearArith.intBalance_self b)))
      (by
        rw [Nat.add_comm (Anneal.LinearArith.intPos a * Anneal.LinearArith.intNeg b),
          Nat.add_comm (Anneal.LinearArith.intPos a * Anneal.LinearArith.intPos b)]))

private theorem int_add_mul (a b c : Int) : (a + b) * c = a * c + b * c :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_mul
      (Anneal.LinearArith.intBalance_add
        (Anneal.LinearArith.intBalance_self a)
        (Anneal.LinearArith.intBalance_self b))
      (Anneal.LinearArith.intBalance_self c))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_add
        (Anneal.LinearArith.intBalance_mul
          (Anneal.LinearArith.intBalance_self a)
          (Anneal.LinearArith.intBalance_self c))
        (Anneal.LinearArith.intBalance_mul
          (Anneal.LinearArith.intBalance_self b)
          (Anneal.LinearArith.intBalance_self c)))
      (by
        rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.add_mul,
          Anneal.LinearArith.add_four_rearrange
            (Anneal.LinearArith.intPos a * Anneal.LinearArith.intPos c)
            (Anneal.LinearArith.intNeg a * Anneal.LinearArith.intNeg c),
          Anneal.LinearArith.add_four_rearrange
            (Anneal.LinearArith.intPos a * Anneal.LinearArith.intNeg c)
            (Anneal.LinearArith.intPos b * Anneal.LinearArith.intNeg c)]))

private theorem int_mul_add (a b c : Int) : a * (b + c) = a * b + a * c :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_mul
      (Anneal.LinearArith.intBalance_self a)
      (Anneal.LinearArith.intBalance_add
        (Anneal.LinearArith.intBalance_self b)
        (Anneal.LinearArith.intBalance_self c)))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_add
        (Anneal.LinearArith.intBalance_mul
          (Anneal.LinearArith.intBalance_self a)
          (Anneal.LinearArith.intBalance_self b))
        (Anneal.LinearArith.intBalance_mul
          (Anneal.LinearArith.intBalance_self a)
          (Anneal.LinearArith.intBalance_self c)))
      (by
        rw [Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_add,
          Anneal.LinearArith.add_four_rearrange
            (Anneal.LinearArith.intPos a * Anneal.LinearArith.intPos b)
            (Anneal.LinearArith.intNeg a * Anneal.LinearArith.intNeg b),
          Anneal.LinearArith.add_four_rearrange
            (Anneal.LinearArith.intPos a * Anneal.LinearArith.intNeg b)
            (Anneal.LinearArith.intPos a * Anneal.LinearArith.intNeg c)]))

private theorem int_mul_assoc (a b c : Int) : (a * b) * c = a * (b * c) :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_mul
      (Anneal.LinearArith.intBalance_mul
        (Anneal.LinearArith.intBalance_self a)
        (Anneal.LinearArith.intBalance_self b))
      (Anneal.LinearArith.intBalance_self c))
    (Anneal.LinearArith.intBalance_of_add_eq
      (Anneal.LinearArith.intBalance_mul
        (Anneal.LinearArith.intBalance_self a)
        (Anneal.LinearArith.intBalance_mul
          (Anneal.LinearArith.intBalance_self b)
          (Anneal.LinearArith.intBalance_self c)))
      (by
        rw [Nat.add_mul, Nat.add_mul, Nat.add_mul, Nat.add_mul,
          Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_add,
          Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc,
          Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc]
        have hP :
            Anneal.LinearArith.intPos a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intPos c) +
            Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intPos c) +
            (Anneal.LinearArith.intPos a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intNeg c) +
             Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intNeg c)) =
            Anneal.LinearArith.intPos a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intPos c) +
            Anneal.LinearArith.intPos a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intNeg c) +
            (Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intNeg c) +
             Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intPos c)) := by
          rw [Anneal.LinearArith.add_four_rearrange,
            Nat.add_comm
              (Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intPos c))
              (Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intNeg c))]
        have hN :
            Anneal.LinearArith.intPos a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intNeg c) +
            Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intNeg c) +
            (Anneal.LinearArith.intPos a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intPos c) +
             Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intPos c)) =
            Anneal.LinearArith.intPos a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intNeg c) +
            Anneal.LinearArith.intPos a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intPos c) +
            (Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intPos c) +
             Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intNeg c)) := by
          rw [Anneal.LinearArith.add_four_rearrange,
            Nat.add_comm
              (Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intNeg b * Anneal.LinearArith.intNeg c))
              (Anneal.LinearArith.intNeg a * (Anneal.LinearArith.intPos b * Anneal.LinearArith.intPos c))]
        rw [hP, hN]))

theorem int_sub_eq_add_neg (a b : Int) : a - b = a + Int.neg b :=
  rfl

private theorem int_sub_zero (a : Int) : a - (0 : Int) = a := by
  change a + Int.neg (0 : Int) = a
  change a + (0 : Int) = a
  exact int_add_zero a

private theorem int_neg_add (a b : Int) : Int.neg (a + b) = Int.neg a + Int.neg b :=
  Anneal.LinearArith.intBalance_eq_of_eq
    (Anneal.LinearArith.intBalance_neg
      (Anneal.LinearArith.intBalance_add
        (Anneal.LinearArith.intBalance_self a)
        (Anneal.LinearArith.intBalance_self b)))
    (Anneal.LinearArith.intBalance_add
      (Anneal.LinearArith.intBalance_neg (Anneal.LinearArith.intBalance_self a))
      (Anneal.LinearArith.intBalance_neg (Anneal.LinearArith.intBalance_self b)))

/-! ## 2. Sparse Integer Linear Expressions & Polynomials -/

/-- Deep-embedded integer linear expression over variable indices `Nat`. -/
inductive ILinExpr where
  | const (c : Int)
  | var (idx : Nat)
  | add (a b : ILinExpr)
  | sub (a b : ILinExpr)
  | neg (a : ILinExpr)
  | scaleNat (k : Nat) (a : ILinExpr)
  | scaleInt (k : Int) (a : ILinExpr)

/-- Evaluate an `ILinExpr` in variable environment `env : Nat → Int`.
Marked `noncomputable` so Lean emits zero `._unsafe_rec` helpers while
preserving kernel `rfl` reduction. -/
@[expose] noncomputable def ILinExpr.eval (env : Nat → Int) : ILinExpr → Int
  | .const c => c
  | .var i => env i
  | .add a b => a.eval env + b.eval env
  | .sub a b => a.eval env - b.eval env
  | .neg a => Int.neg (a.eval env)
  | .scaleNat k a => Int.ofNat k * a.eval env
  | .scaleInt k a => k * a.eval env

/-- Canonical sparse linear polynomial `const + Σ coeff_i * x_i`. -/
structure ILinPoly where
  const : Int
  terms : List (Nat × Int)

/-- Evaluate an `ILinPoly` in variable environment `env : Nat → Int`. -/
@[expose] def ILinPoly.eval (env : Nat → Int) (p : ILinPoly) : Int :=
  p.const + p.terms.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0

/-- Decidable zero test on `Int` without `BEq`/`DecidableEq` overhead. -/
@[expose] def intIsZero : Int → Bool
  | .ofNat 0 => true
  | .ofNat (_ + 1) => false
  | .negSucc _ => false

theorem int_eq_zero_of_isZero {x : Int} (h : intIsZero x = true) : x = 0 := by
  cases x with
  | ofNat n =>
    cases n with
    | zero => rfl
    | succ _ => nomatch h
  | negSucc _ => nomatch h

/-- Insert `(i, c)` into a sorted sparse term list, combining equal keys and
dropping zero coefficients. Marked `noncomputable` to emit zero
`._unsafe_rec` helpers while preserving kernel `rfl` reduction. -/
@[expose] noncomputable def addTerm (i : Nat) (c : Int) :
    List (Nat × Int) → List (Nat × Int)
  | [] => if intIsZero c then [] else [(i, c)]
  | (j, d) :: rest =>
    if Nat.blt i j then
      if intIsZero c then (j, d) :: rest else (i, c) :: (j, d) :: rest
    else if Nat.beq i j then
      let s := c + d
      if intIsZero s then rest else (j, s) :: rest
    else
      (j, d) :: addTerm i c rest

/-- Merge two sparse term lists by repeated `addTerm`. -/
@[expose] noncomputable def mergeTerms :
    List (Nat × Int) → List (Nat × Int) → List (Nat × Int)
  | [], ys => ys
  | (i, c) :: xs, ys => addTerm i c (mergeTerms xs ys)

/-- Scale every term coefficient by `k`, pruning zeroes. -/
@[expose] noncomputable def scaleTerms (k : Int) :
    List (Nat × Int) → List (Nat × Int)
  | [] => []
  | (i, c) :: xs =>
    let kc := k * c
    if intIsZero kc then scaleTerms k xs else (i, kc) :: scaleTerms k xs

/-- Add two sparse linear polynomials. -/
@[expose] noncomputable def ILinPoly.add (a b : ILinPoly) : ILinPoly :=
  ⟨a.const + b.const, mergeTerms a.terms b.terms⟩

/-- Scale a sparse linear polynomial by an integer `k`. -/
@[expose] noncomputable def ILinPoly.scaleInt (k : Int) (p : ILinPoly) :
    ILinPoly :=
  if intIsZero k then ⟨0, []⟩ else ⟨k * p.const, scaleTerms k p.terms⟩

/-- Normalize an `ILinExpr` to its canonical `ILinPoly`. -/
@[expose] noncomputable def ILinExpr.toPoly : ILinExpr → ILinPoly
  | .const c => ⟨c, []⟩
  | .var i => ⟨0, [(i, 1)]⟩
  | .add a b => a.toPoly.add b.toPoly
  | .sub a b => a.toPoly.add (b.toPoly.scaleInt (Int.neg 1))
  | .neg a => a.toPoly.scaleInt (Int.neg 1)
  | .scaleNat k a => a.toPoly.scaleInt (Int.ofNat k)
  | .scaleInt k a => a.toPoly.scaleInt k

theorem foldr_addTerm (env : Nat → Int) (i : Nat) (c : Int) :
    ∀ ts : List (Nat × Int),
      (addTerm i c ts).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
        c * env i + ts.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0
  | [] => by
    change (if intIsZero c then [] else [(i, c)]).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
      c * env i + 0
    cases hc : intIsZero c with
    | true =>
      have h0 : c = 0 := int_eq_zero_of_isZero hc
      subst h0
      change (0 : Int) = 0 * env i + 0
      rw [int_zero_mul, int_zero_add]
    | false => rfl
  | (j, d) :: rest => by
    change (if Nat.blt i j then
        if intIsZero c then (j, d) :: rest else (i, c) :: (j, d) :: rest
      else if Nat.beq i j then
        let s := c + d
        if intIsZero s then rest else (j, s) :: rest
      else
        (j, d) :: addTerm i c rest).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
      c * env i + ((j, d) :: rest).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0
    cases hLt : Nat.blt i j with
    | true =>
      dsimp only
      cases hc : intIsZero c with
      | true =>
        have h0 : c = 0 := int_eq_zero_of_isZero hc
        subst h0
        change d * env j + rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
          0 * env i + (d * env j + rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
        rw [int_zero_mul, int_zero_add]
      | false =>
        change c * env i + (d * env j + rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0) =
          c * env i + (d * env j + rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
        rfl
    | false =>
      dsimp only
      cases hEqB : Nat.beq i j with
      | true =>
        have hEq : i = j := Nat.eq_of_beq_eq_true hEqB
        subst hEq
        cases hS : intIsZero (c + d) with
        | true =>
          have hs0 : c + d = 0 := int_eq_zero_of_isZero hS
          change rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
            c * env i + (d * env i + rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
          rw [← int_add_assoc, ← int_add_mul, hs0, int_zero_mul, int_zero_add]
        | false =>
          change (c + d) * env i + rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
            c * env i + (d * env i + rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
          rw [int_add_mul, int_add_assoc]
      | false =>
        change d * env j + (addTerm i c rest).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
          c * env i + (d * env j + rest.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
        rw [foldr_addTerm env i c rest, ← int_add_assoc,
          int_add_comm (d * env j) (c * env i), int_add_assoc]

theorem foldr_mergeTerms (env : Nat → Int) :
    ∀ xs ys : List (Nat × Int),
      (mergeTerms xs ys).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
        xs.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 +
          ys.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0
  | [], ys => by
    change ys.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
      0 + ys.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0
    rw [int_zero_add]
  | (i, c) :: xs, ys => by
    unfold mergeTerms
    rw [foldr_addTerm, foldr_mergeTerms env xs ys]
    change c * env i + (xs.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 +
        ys.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0) =
      (c * env i + xs.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0) +
        ys.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0
    rw [int_add_assoc]

theorem foldr_scaleTerms (env : Nat → Int) (k : Int) :
    ∀ xs : List (Nat × Int),
      (scaleTerms k xs).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
        k * xs.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0
  | [] => by
    change (0 : Int) = k * 0
    rw [int_mul_zero]
  | (i, c) :: xs => by
    unfold scaleTerms
    dsimp only
    cases hEq : intIsZero (k * c) with
    | true =>
      have hk : k * c = 0 := int_eq_zero_of_isZero hEq
      change (scaleTerms k xs).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
        k * (c * env i + xs.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
      rw [foldr_scaleTerms env k xs, int_mul_add, ← int_mul_assoc, hk,
        int_zero_mul, int_zero_add]
    | false =>
      change (k * c) * env i + (scaleTerms k xs).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
        k * (c * env i + xs.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
      rw [foldr_scaleTerms env k xs, int_mul_add, int_mul_assoc]

theorem iLinPoly_eval_add (env : Nat → Int) (a b : ILinPoly) :
    (a.add b).eval env = a.eval env + b.eval env := by
  unfold ILinPoly.add ILinPoly.eval
  dsimp only
  rw [foldr_mergeTerms]
  rw [int_add_assoc, ← int_add_assoc b.const, int_add_comm b.const,
    int_add_assoc, ← int_add_assoc]

theorem iLinPoly_eval_scaleInt (env : Nat → Int) (k : Int) (p : ILinPoly) :
    (p.scaleInt k).eval env = k * p.eval env := by
  unfold ILinPoly.scaleInt ILinPoly.eval
  cases h : intIsZero k with
  | true =>
    have hk : k = 0 := int_eq_zero_of_isZero h
    subst hk
    change (0 : Int) + 0 = 0 * (p.const + p.terms.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
    rw [int_add_zero, int_zero_mul]
  | false =>
    change k * p.const + (scaleTerms k p.terms).foldr (fun kv acc => kv.2 * env kv.1 + acc) 0 =
      k * (p.const + p.terms.foldr (fun kv acc => kv.2 * env kv.1 + acc) 0)
    rw [foldr_scaleTerms, int_mul_add]

theorem iLinExpr_toPoly_eval (env : Nat → Int) :
    ∀ e : ILinExpr, e.toPoly.eval env = e.eval env
  | .const c => by
    change c + 0 = c
    rw [int_add_zero]
  | .var i => by
    change 0 + (1 * env i + 0) = env i
    rw [int_zero_add, int_add_zero, int_one_mul]
  | .add a b => by
    unfold ILinExpr.toPoly ILinExpr.eval
    rw [iLinPoly_eval_add, iLinExpr_toPoly_eval env a, iLinExpr_toPoly_eval env b]
  | .sub a b => by
    unfold ILinExpr.toPoly ILinExpr.eval
    rw [iLinPoly_eval_add, iLinPoly_eval_scaleInt,
      iLinExpr_toPoly_eval env a, iLinExpr_toPoly_eval env b,
      int_neg_mul, int_one_mul, int_sub_eq_add_neg]
  | .neg a => by
    unfold ILinExpr.toPoly ILinExpr.eval
    rw [iLinPoly_eval_scaleInt, iLinExpr_toPoly_eval env a,
      int_neg_mul, int_one_mul]
  | .scaleNat _ a => by
    unfold ILinExpr.toPoly ILinExpr.eval
    rw [iLinPoly_eval_scaleInt, iLinExpr_toPoly_eval env a]
  | .scaleInt _ a => by
    unfold ILinExpr.toPoly ILinExpr.eval
    rw [iLinPoly_eval_scaleInt, iLinExpr_toPoly_eval env a]

/-! ## 3. Sealed Farkas Certificate Checker (`BoolCertCut`) -/

/-- Weighted polynomial sum `Σ w_i * e_i.toPoly` for a Farkas certificate. -/
@[expose] noncomputable def farkasSumPoly : List (Nat × ILinExpr) → ILinPoly
  | [] => ⟨0, []⟩
  | (w, e) :: rest =>
    (e.toPoly.scaleInt (Int.ofNat w)).add (farkasSumPoly rest)

/-- Semantic evaluation `Σ w_i * e_i.eval env` matching `farkasSumPoly`. -/
@[expose] noncomputable def farkasSumEval (env : Nat → Int) :
    List (Nat × ILinExpr) → Int
  | [] => 0
  | (w, e) :: rest => Int.ofNat w * e.eval env + farkasSumEval env rest

theorem farkasSumPoly_eval (env : Nat → Int) :
    ∀ ps : List (Nat × ILinExpr), (farkasSumPoly ps).eval env = farkasSumEval env ps
  | [] => rfl
  | (w, e) :: rest => by
    unfold farkasSumPoly farkasSumEval
    rw [iLinPoly_eval_add, iLinPoly_eval_scaleInt, iLinExpr_toPoly_eval,
      farkasSumPoly_eval env rest]

/-- Strict negativity test on `Int`. -/
@[expose] def intIsNeg : Int → Bool
  | .negSucc _ => true
  | .ofNat _ => false

private theorem false_of_nonneg_of_neg {x : Int}
    (h1 : 0 ≤ x) (h2 : intIsNeg x = true) : False := by
  cases x with
  | ofNat _ => nomatch h2
  | negSucc _ => exact nomatch h1

/-- Reflective Farkas checker: returns `true` iff every variable cancels and
the resulting constant term is strictly negative. -/
@[expose] noncomputable def farkasCheck (ps : List (Nat × ILinExpr)) : Bool :=
  let p := farkasSumPoly ps
  p.terms.isEmpty && intIsNeg p.const

/-- Witness list certifying `0 ≤ e.eval env` for every `(w, e)` in a Farkas
combination. -/
inductive AllGeZero (env : Nat → Int) : List (Nat × ILinExpr) → Prop where
  | nil : AllGeZero env []
  | cons {w : Nat} {e : ILinExpr} {rest : List (Nat × ILinExpr)}
      (hGe : 0 ≤ e.eval env) (hRest : AllGeZero env rest) :
      AllGeZero env ((w, e) :: rest)

private theorem int_add_nonneg_basic {a b : Int}
    (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a + b := by
  change Int.NonNeg (a + b - 0)
  rw [int_sub_zero]
  change Int.NonNeg (a - 0) at ha
  rw [int_sub_zero] at ha
  change Int.NonNeg (b - 0) at hb
  rw [int_sub_zero] at hb
  cases ha with
  | mk na =>
    cases hb with
    | mk nb => exact Int.NonNeg.mk (na + nb)

private theorem int_mul_ofNat_nonneg_basic (w : Nat) {b : Int}
    (hb : 0 ≤ b) : 0 ≤ Int.ofNat w * b := by
  change Int.NonNeg (Int.ofNat w * b - 0)
  rw [int_sub_zero]
  change Int.NonNeg (b - 0) at hb
  rw [int_sub_zero] at hb
  cases hb with
  | mk nb => exact Int.NonNeg.mk (w * nb)

private theorem farkasSumEval_nonneg (env : Nat → Int) :
    ∀ {ps : List (Nat × ILinExpr)}, AllGeZero env ps → 0 ≤ farkasSumEval env ps
  | [], .nil => Int.NonNeg.mk 0
  | (w, _e) :: _, .cons hGe hRest => by
    unfold farkasSumEval
    exact int_add_nonneg_basic
      (int_mul_ofNat_nonneg_basic w hGe)
      (farkasSumEval_nonneg env hRest)

/-- Soundness of `farkasCheck`: a sealed `BoolCertCut farkasCheck ps`
certificate together with `AllGeZero env ps` derives `False`. -/
theorem farkas_contradiction {env : Nat → Int} {ps : List (Nat × ILinExpr)}
    (hAll : AllGeZero env ps) (hCert : BoolCertCut farkasCheck ps) : False := by
  have hRaw := BoolCertCut.unseal hCert
  unfold farkasCheck at hRaw
  dsimp only at hRaw
  have hSumNonneg := farkasSumEval_nonneg env hAll
  rw [← farkasSumPoly_eval env ps] at hSumNonneg
  cases hp : farkasSumPoly ps with
  | mk c ts =>
    rw [hp] at hSumNonneg hRaw
    cases ts with
    | cons _ _ => nomatch hRaw
    | nil =>
      dsimp only [List.isEmpty, Bool.true_and] at hRaw
      change 0 ≤ c + 0 at hSumNonneg
      rw [int_add_zero] at hSumNonneg
      exact false_of_nonneg_of_neg hSumNonneg hRaw

/-! ## 4. Constructive `Nat` / `Int` / `BitVec` Refutation & Hypothesis Bridges -/

/-- Lift `a ≤ b` on `Int` to `0 ≤ b - a`. -/
theorem int_nonneg_of_le_basic {a b : Int} (h : a ≤ b) : 0 ≤ b - a := by
  change Int.NonNeg (b - a - 0)
  rw [int_sub_zero]
  exact h

/-- Lift `a < b` on `Int` to `0 ≤ b - a - 1`. -/
theorem int_nonneg_of_lt_basic {a b : Int} (h : a < b) : 0 ≤ b - a - 1 := by
  have h1 : 0 ≤ b - (a + 1) := int_nonneg_of_le_basic h
  have hEq : b - (a + 1) = b - a - 1 := by
    rw [int_sub_eq_add_neg, int_neg_add, ← int_add_assoc,
      ← int_sub_eq_add_neg, ← int_sub_eq_add_neg]
  rw [hEq] at h1
  exact h1

/-- Lift `0 ≤ Int.ofNat a` directly. -/
theorem int_nonneg_of_nat_zero_le (a : Nat) : (0 : Int) ≤ Int.ofNat a :=
  int_ofNat_zero_le a

/-- Lift `a ≤ b` on `Nat` to `0 ≤ Int.ofNat b - Int.ofNat a`. -/
theorem int_nonneg_of_nat_le {a b : Nat} (h : a ≤ b) :
    0 ≤ Int.ofNat b - Int.ofNat a :=
  int_nonneg_of_le_basic ((int_ofNat_le_iff a b).mpr h)

/-- Lift `a < b` on `Nat` to `0 ≤ Int.ofNat b - Int.ofNat a - 1`. -/
theorem int_nonneg_of_nat_lt {a b : Nat} (h : a < b) :
    0 ≤ Int.ofNat b - Int.ofNat a - 1 := by
  have h1 : Int.ofNat (a + 1) ≤ Int.ofNat b := (int_ofNat_le_iff (a + 1) b).mpr h
  have h2 : 0 ≤ Int.ofNat b - (Int.ofNat a + 1) := int_nonneg_of_le_basic h1
  have h3 : Int.ofNat b - (Int.ofNat a + 1) = Int.ofNat b - Int.ofNat a - 1 := by
    rw [int_sub_eq_add_neg, int_neg_add, ← int_add_assoc,
      ← int_sub_eq_add_neg, ← int_sub_eq_add_neg]
  rw [h3] at h2
  exact h2

/-- Lift `a < k` on `Nat` to `0 ≤ (Int.ofNat k - 1) - Int.ofNat a`. -/
theorem int_nonneg_of_nat_lt_const {a k : Nat} (h : a < k) :
    0 ≤ (Int.ofNat k - 1) - Int.ofNat a := by
  have ht := int_nonneg_of_nat_lt h
  rw [int_sub_eq_add_neg, int_sub_eq_add_neg, int_add_right_comm] at ht
  exact ht

/-- Lift `a = b` on `Nat` to `0 ≤ Int.ofNat b - Int.ofNat a`. -/
theorem int_nonneg_of_nat_eq_le {a b : Nat} (h : a = b) :
    0 ≤ Int.ofNat b - Int.ofNat a :=
  int_nonneg_of_nat_le (Nat.le_of_eq h)

/-- Lift `a = b` on `Nat` to `0 ≤ Int.ofNat a - Int.ofNat b`. -/
theorem int_nonneg_of_nat_eq_ge {a b : Nat} (h : a = b) :
    0 ≤ Int.ofNat a - Int.ofNat b :=
  int_nonneg_of_nat_le (Nat.le_of_eq h.symm)

/-- Lift `a = b` on `Int` to `0 ≤ b - a`. -/
theorem int_nonneg_of_int_eq_le {a b : Int} (h : a = b) :
    0 ≤ b - a := by
  subst h
  exact int_nonneg_of_le_basic (int_le_refl a)

/-- Lift `a = b` on `Int` to `0 ≤ a - b`. -/
theorem int_nonneg_of_int_eq_ge {a b : Int} (h : a = b) :
    0 ≤ a - b := by
  subst h
  exact int_nonneg_of_le_basic (int_le_refl a)

/-- Lift `BitVec.isLt` (`x.toNat < 2^w`) to an integer nonnegativity fact. -/
theorem int_nonneg_of_bv_lt {w : Nat} (x : BitVec w) :
    0 ≤ Int.ofNat (Nat.pow 2 w) - Int.ofNat x.toNat - 1 :=
  int_nonneg_of_nat_lt x.isLt

/-- Unconditional lower bound for saturating `Nat` subtraction lifted to `Int`:
`0 ≤ Int.ofNat (a - b) - (Int.ofNat a - Int.ofNat b)`. -/
theorem int_nonneg_of_nat_sub_ge (a b : Nat) :
    0 ≤ Int.ofNat (a - b) - (Int.ofNat a - Int.ofNat b) := by
  cases Nat.lt_or_ge a b with
  | inl hLt =>
    rw [Nat.sub_eq_zero_of_le (Nat.le_of_lt hLt), int_ofNat_sub_of_lt hLt]
    change Int.NonNeg ((Int.ofNat 0 - Int.negSucc (b - a - 1)) - 0)
    rw [int_sub_zero]
    exact Int.NonNeg.mk (0 + Nat.succ (b - a - 1))
  | inr hGe =>
    rw [int_ofNat_sub_of_le hGe]
    exact int_nonneg_of_le_basic (int_le_refl (Int.ofNat (a - b)))

/-- Refutation principle for `a ≤ b` on `Nat` via Farkas contradiction on
`0 ≤ Int.ofNat a - Int.ofNat b - 1`. -/
theorem nat_le_of_not_lt_farkas {a b : Nat}
    (hCont : (0 ≤ Int.ofNat a - Int.ofNat b - 1) → False) : a ≤ b := by
  cases h : Nat.ble a b with
  | true => exact Nat.ble_eq.mp h
  | false =>
    have hGt : b < a := Nat.lt_of_not_le (fun hle => by
      have hb : Nat.ble a b = true := Nat.ble_eq.mpr hle
      rw [hb] at h
      nomatch h)
    exact False.elim (hCont (int_nonneg_of_nat_lt hGt))

/-- Refutation principle for `a < b` on `Nat` via Farkas contradiction on
`0 ≤ Int.ofNat a - Int.ofNat b`. -/
theorem nat_lt_of_not_le_farkas {a b : Nat}
    (hCont : (0 ≤ Int.ofNat a - Int.ofNat b) → False) : a < b := by
  cases h : Nat.blt a b with
  | true => exact Nat.blt_eq.mp h
  | false =>
    have hLe : b ≤ a := Nat.ge_of_not_lt (fun hlt => by
      have hb : Nat.blt a b = true := Nat.blt_eq.mpr hlt
      rw [hb] at h
      nomatch h)
    exact False.elim (hCont (int_nonneg_of_nat_le hLe))

/-- Refutation principle for `a = b` on `Nat` via two Farkas contradictions. -/
theorem nat_eq_of_farkas {a b : Nat}
    (hLe : (0 ≤ Int.ofNat a - Int.ofNat b - 1) → False)
    (hGe : (0 ≤ Int.ofNat b - Int.ofNat a - 1) → False) : a = b :=
  Nat.le_antisymm (nat_le_of_not_lt_farkas hLe) (nat_le_of_not_lt_farkas hGe)

/-- Refutation principle for `a ≤ b` on `Int` via Farkas contradiction on
`0 ≤ a - b - 1`. -/
theorem int_le_of_not_lt_farkas {a b : Int}
    (hCont : (0 ≤ a - b - 1) → False) : a ≤ b := by
  exact Anneal.LinearArith.int_le_of_not_succ_le a b (fun hSucc => by
    have h1 : 0 ≤ a - (b + 1) := int_nonneg_of_le_basic hSucc
    have h2 : a - (b + 1) = a - b - 1 := by
      rw [int_sub_eq_add_neg, int_neg_add, ← int_add_assoc,
        ← int_sub_eq_add_neg, ← int_sub_eq_add_neg]
    rw [h2] at h1
    exact hCont h1)

/-- Refutation principle for `a < b` on `Int` via Farkas contradiction on
`0 ≤ a - b`. -/
theorem int_lt_of_not_le_farkas {a b : Int}
    (hCont : (0 ≤ a - b) → False) : a < b := by
  change a + 1 ≤ b
  exact int_le_of_not_lt_farkas (fun hNeg => by
    have hEq : a + 1 - b - 1 = a - b := by
      have h1 : (a + 1) - b - 1 = a + (1 + (Int.neg b + Int.neg 1)) := by
        rw [int_sub_eq_add_neg, int_sub_eq_add_neg, int_add_assoc, int_add_assoc]
      have h2 : (1 : Int) + (Int.neg b + Int.neg 1) = Int.neg b := by
        rw [int_add_comm (Int.neg b) (Int.neg 1), ← int_add_assoc]
        exact int_zero_add (Int.neg b)
      rw [h1, h2, ← int_sub_eq_add_neg]
    rw [hEq] at hNeg
    exact hCont hNeg)

/-- Refutation principle for `a = b` on `Int` via two Farkas contradictions. -/
theorem int_eq_of_farkas {a b : Int}
    (hLe : (0 ≤ a - b - 1) → False)
    (hGe : (0 ≤ b - a - 1) → False) : a = b := by
  have hab : a ≤ b := int_le_of_not_lt_farkas hLe
  have hba : b ≤ a := int_le_of_not_lt_farkas hGe
  have ha := Anneal.LinearArith.intBalance_self a
  have hb := Anneal.LinearArith.intBalance_self b
  have hNatLe := (Anneal.LinearArith.intBalance_le ha hb).mp hab
  have hNatGe := (Anneal.LinearArith.intBalance_le hb ha).mp hba
  have hNatEq := Nat.le_antisymm hNatLe hNatGe
  exact Anneal.LinearArith.intBalance_eq_of_eq ha
    (Anneal.LinearArith.intBalance_of_add_eq hb hNatEq.symm)

/-- Refutation principle for `¬ (a < b)` on `Int`. -/
theorem int_not_lt_of_farkas {a b : Int}
    (hCont : (0 ≤ b - a - 1) → False) : ¬ (a < b) :=
  fun hLt => hCont (int_nonneg_of_lt_basic hLt)

/-- Refutation principle for `¬ (a ≤ b)` on `Int`. -/
theorem int_not_le_of_farkas {a b : Int}
    (hCont : (0 ≤ b - a) → False) : ¬ (a ≤ b) :=
  fun hLe => hCont (int_nonneg_of_le_basic hLe)

/-- Refutation principle for `¬ (a < b)` on `Nat`. -/
theorem nat_not_lt_of_farkas {a b : Nat}
    (hCont : (0 ≤ Int.ofNat b - Int.ofNat a - 1) → False) : ¬ (a < b) :=
  fun hLt => hCont (int_nonneg_of_nat_lt hLt)

/-- Refutation principle for `¬ (a ≤ b)` on `Nat`. -/
theorem nat_not_le_of_farkas {a b : Nat}
    (hCont : (0 ≤ Int.ofNat b - Int.ofNat a) → False) : ¬ (a ≤ b) :=
  fun hLe => hCont (int_nonneg_of_nat_le hLe)

/-- Transport a nonnegativity proof `0 ≤ x` across a proved equality
`x = e.eval env`. -/
theorem nonneg_eval_of_eq {env : Nat → Int} {e : ILinExpr} {x : Int}
    (h : 0 ≤ x) (hEq : x = e.eval env) : 0 ≤ e.eval env := by
  rw [← hEq]
  exact h

/-- Reassociate `a - b - 1` as `a + Int.neg 1 - b`. -/
theorem int_sub_sub_one_eq_add_neg (a b : Int) :
    a - b - 1 = a + Int.neg 1 - b := by
  rw [int_sub_eq_add_neg, int_sub_eq_add_neg, int_sub_eq_add_neg,
    int_add_right_comm]

/-! ## 5. Constant `div` / `mod` Divisibility & Alignment Helpers (`DivLemma`, Zero Axioms) -/

/-- `Nat.mod (a + b * c) c = Nat.mod a c` (foundation-only alias avoiding
`Init.Data.Nat.Lemmas`). -/
@[simp] theorem nat_add_mul_mod_self_right (a b c : Nat) :
    Nat.mod (a + b * c) c = Nat.mod a c := by
  rw [Nat.mul_comm b c]
  exact Nat.add_mul_mod_self_left a c b

/-- `Nat.mod (a + c * b) c = Nat.mod a c`. -/
@[simp] theorem nat_add_mul_mod_self_left (a b c : Nat) :
    Nat.mod (a + c * b) c = Nat.mod a c :=
  Nat.add_mul_mod_self_left a c b

/-- `Nat.mod (c * b + a) c = Nat.mod a c`. -/
@[simp] theorem nat_mul_add_mod_self_left (a b c : Nat) :
    Nat.mod (c * b + a) c = Nat.mod a c :=
  Nat.mul_add_mod_self_left c b a

/-- `Nat.mod (b * c + a) c = Nat.mod a c`. -/
@[simp] theorem nat_mul_add_mod_self_right (a b c : Nat) :
    Nat.mod (b * c + a) c = Nat.mod a c := by
  rw [Nat.mul_comm b c]
  exact Nat.mul_add_mod_self_left c b a

/-- If `Nat.mod a c = r`, then `Nat.mod (a + b * c) c = r`. -/
theorem nat_add_mul_mod_eq_of_mod_eq {a b c r : Nat} (h : Nat.mod a c = r) :
    Nat.mod (a + b * c) c = r := by
  rw [nat_add_mul_mod_self_right, h]

/-- If `Nat.mod a c = r`, then `Nat.mod (a + c * b) c = r`. -/
theorem nat_add_mul_mod_eq_of_mod_eq_left {a b c r : Nat} (h : Nat.mod a c = r) :
    Nat.mod (a + c * b) c = r := by
  rw [nat_add_mul_mod_self_left, h]

/-- If `Nat.mod a c = r`, then `Nat.mod (c * b + a) c = r`. -/
theorem nat_mul_add_mod_eq_of_mod_eq_left {a b c r : Nat} (h : Nat.mod a c = r) :
    Nat.mod (c * b + a) c = r := by
  rw [nat_mul_add_mod_self_left, h]

/-- If `Nat.mod a c = r`, then `Nat.mod (b * c + a) c = r`. -/
theorem nat_mul_add_mod_eq_of_mod_eq_right {a b c r : Nat} (h : Nat.mod a c = r) :
    Nat.mod (b * c + a) c = r := by
  rw [nat_mul_add_mod_self_right, h]

/-- `Nat.mod (a * b) b = 0`. -/
@[simp] theorem nat_mul_mod_left (a b : Nat) : Nat.mod (a * b) b = 0 :=
  Nat.mul_mod_left a b

/-- `Nat.mod (a * b) a = 0`. -/
@[simp] theorem nat_mul_mod_right (a b : Nat) : Nat.mod (a * b) a = 0 :=
  Nat.mul_mod_right a b

/-- Sum of two `c`-aligned naturals remains `c`-aligned:
`Nat.mod a c = 0 → Nat.mod b c = 0 → Nat.mod (a + b) c = 0`. -/
theorem nat_add_mod_eq_zero_of_mod_eq_zero {a b c : Nat}
    (ha : Nat.mod a c = 0) (hb : Nat.mod b c = 0) :
    Nat.mod (a + b) c = 0 := by
  rw [← Anneal.InitLemmas.nat_add_mod_mod a b c, hb, Nat.add_zero, ha]

/-- `Nat.div (a + b * c) c = Nat.div a c + b` when `0 < c`. -/
theorem nat_add_mul_div_right (a b : Nat) {c : Nat} (hc : 0 < c) :
    Nat.div (a + b * c) c = Nat.div a c + b := by
  rw [Nat.mul_comm b c]
  exact Nat.add_mul_div_left a b hc

/-- `Nat.div (b * c + a) c = b + Nat.div a c` when `0 < c`. -/
theorem nat_mul_add_div_right (a b : Nat) {c : Nat} (hc : 0 < c) :
    Nat.div (b * c + a) c = b + Nat.div a c := by
  rw [Nat.add_comm (b * c) a, nat_add_mul_div_right a b hc, Nat.add_comm]

/-- If `a < b`, then `Nat.mod a b = a`. -/
theorem nat_mod_eq_of_lt_bound {a b : Nat} (h : a < b) : Nat.mod a b = a :=
  Nat.mod_eq_of_lt h

/-- If `0 < b` and `b ≤ c`, then `Nat.mod a b < c`. -/
theorem nat_mod_lt_of_le_bound {a b c : Nat} (hb : 0 < b) (hbc : b ≤ c) :
    Nat.mod a b < c :=
  Nat.lt_of_lt_of_le (Nat.mod_lt a hb) hbc

end Anneal.Auto.LinCert
end
