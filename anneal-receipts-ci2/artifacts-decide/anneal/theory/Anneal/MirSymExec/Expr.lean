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
public import Init.Control.Except
public import Trusted
public import Trusted.MirAst
public import Trusted.MirModel
public import Trusted.MirSemantics
public import Anneal.Framework.StepWp
public import Anneal.MirWp
public import Anneal.MirTotal.Ops
public import Anneal.MirTotal.StepCore
public import Anneal.PureLift.BvLin
public import Anneal.MirSymExec.TyEq

public section

namespace Anneal.MirSymExec

open Trusted.MirAst Trusted.MirSemantics Anneal.Framework.StepWp Anneal.MirWp
open Anneal.MirTotal Anneal.PureLift.BvLin

/-!
# Symbolic scalar expressions (`SymScalar`), `BvLin` bridge, `SymBool`, and `SymVal`. (`Anneal.MirSymExec.Expr`)
-/

namespace Internal
theorem nat_mod_eq_of_lt {a b : Nat} (h : a < b) : Nat.mod a b = a :=
  Nat.mod_eq_of_lt h
end Internal
open Internal


private theorem nat_mod_lt (a : Nat) {b : Nat} (hb : 0 < b) : Nat.mod a b < b :=
  Nat.mod_lt a hb

private theorem nat_mul_mod_right (a b : Nat) : Nat.mod (a * b) a = 0 :=
  Nat.mul_mod_right a b

private theorem nat_shiftRight_zero (n : Nat) : Nat.shiftRight n 0 = n := rfl

private theorem nat_mod_mod_pos (a : Nat) {b : Nat} (hb : 0 < b) :
    Nat.mod (Nat.mod a b) b = Nat.mod a b :=
  Nat.mod_eq_of_lt (Nat.mod_lt a hb)

/-- `LawfulBEq`-free `Int` boolean equality, keeping the `["propext"]`
ceiling. -/
theorem int_beq_iff_eq {a b : Int} : (a == b) = true ↔ a = b :=
  ⟨fun h => of_decide_eq_true h, fun h => decide_eq_true h⟩

/-- `LawfulBEq`-free reflexivity of `Int` boolean equality. -/
theorem int_beq_self_eq_true (a : Int) : (a == a) = true :=
  decide_eq_true rfl

/-- `LawfulBEq`-free irreflexivity of `Int` boolean disequality. -/
theorem int_bne_self_eq_false (a : Int) : (a != a) = false :=
  congrArg Bool.not (int_beq_self_eq_true a)

namespace Internal
theorem sym_ite_bool_true {α : Type} (t e : α) :
    (if true = true then t else e) = t :=
  ite_prop_true (rfl : true = true)

theorem sym_ite_bool_false {α : Type} (t e : α) :
    (if false = true then t else e) = e :=
  ite_prop_false (by decide)
end Internal
open Internal


private theorem nat_two_pow_pos : ∀ w : Nat, 0 < Nat.pow 2 w
  | 0 => by decide
  | w + 1 => Nat.mul_pos (nat_two_pow_pos w) (by decide)

private theorem intWidthModulus_eq_pow (w : IntWidth) :
    intWidthModulus w = Nat.pow 2 w.bitWidth := by
  cases w <;> rfl

/-! ## Part II: Symbolic Expressions & `BvLin` Integration -/

/-- Variable valuation mapping symbolic variable IDs to MIR values. -/
abbrev SymEnv := Nat → Val

/-- Symbolic scalar expression parameterized by variable ID, `IntWidth`, and
signedness. -/
inductive SymScalar where
  | lit (sv : ScalarVal)
  | var (id : Nat) (width : IntWidth) (signed : Bool)
  | unOp (op : UnOp) (arg : SymScalar)
  | binOp (op : BinOp) (lhs rhs : SymScalar)
  | shift (op : BinOp) (lhs rhs : SymScalar)
  | cast (dstW : IntWidth) (dstS : Bool) (src : SymScalar)

/-- Static integer width of a `SymScalar`. -/
@[expose] noncomputable def SymScalar.width : SymScalar → IntWidth
  | .lit sv => sv.width
  | .var _ w _ => w
  | .unOp _ arg => arg.width
  | .binOp _ lhs _ => lhs.width
  | .shift _ lhs _ => lhs.width
  | .cast dstW _ _ => dstW

/-- Static signedness of a `SymScalar`. -/
@[expose] noncomputable def SymScalar.signed : SymScalar → Bool
  | .lit sv => sv.signed
  | .var _ _ s => s
  | .unOp _ arg => arg.signed
  | .binOp _ lhs _ => lhs.signed
  | .shift _ lhs _ => lhs.signed
  | .cast _ dstS _ => dstS

/-- Decidable static well-formedness invariant on `SymScalar`. -/
@[expose] noncomputable def SymScalar.wf : SymScalar → Bool
  | .lit sv => bv128BeqComp (truncateBitsComp sv.width sv.bits) sv.bits
  | .var _ _ _ => true
  | .unOp .not a => a.wf
  | .unOp .neg a => a.signed && a.wf
  | .unOp .ptrMetadata _ => false
  | .binOp op l r =>
    l.wf && r.wf &&
      intWidthBeqComp l.width r.width &&
      boolBeqComp l.signed r.signed &&
      (match op with
       | .add | .sub | .mul | .bitAnd | .bitOr | .bitXor => true
       | _ => false)
  | .shift op l r =>
    l.wf && r.wf && (match op with | .shl | .shr => true | _ => false)
  | .cast _ _ src => src.wf

/-- Kernel-reducible evaluation of a `SymScalar` under `env`.
Uses `MirTotal.Ops` mirrors so concrete runs reduce by `rfl`/`decide`. -/
@[expose] noncomputable def SymScalar.eval (env : SymEnv) : SymScalar → ScalarVal
  | .lit sv => ⟨sv.width, sv.signed, truncateBitsComp sv.width sv.bits⟩
  | .var id w s =>
    match env id with
    | .scalar sv => ⟨w, s, truncateBitsComp w sv.bits⟩
    | _ => ⟨w, s, BitVec.ofNat 128 0⟩
  | .unOp op arg =>
    let av := arg.eval env
    match evalUnOpComp op (.scalar av) with
    | .ok (.scalar sv) => sv
    | _ => ⟨arg.width, arg.signed, BitVec.ofNat 128 0⟩
  | .binOp op l r =>
    let lv := l.eval env
    let rv := r.eval env
    match evalBinOpComp op (.scalar lv) (.scalar rv) with
    | .ok (.scalar sv) => sv
    | _ => ⟨l.width, l.signed, BitVec.ofNat 128 0⟩
  | .shift op l r =>
    let lv := l.eval env
    let rv := r.eval env
    match evalBinOpComp op (.scalar lv) (.scalar rv) with
    | .ok (.scalar sv) => sv
    | _ => ⟨l.width, l.signed, BitVec.ofNat 128 0⟩
  | .cast dstW dstS src =>
    let sv := src.eval env
    match evalIntToIntCastComp (.scalar sv) (.int dstW dstS) with
    | .ok (.scalar sv') => sv'
    | _ => ⟨dstW, dstS, BitVec.ofNat 128 0⟩

private theorem scalarWf_of_truncateBitsComp (w : IntWidth) (s : Bool)
    (bits : BitVec 128) :
    ScalarVal.wf ⟨w, s, truncateBitsComp w bits⟩ = true := by
  rw [truncateBitsComp_eq]
  exact scalarWf_truncateBits w s bits

private theorem bool_ite_true {α : Type} {c : Bool} (hc : c = true) (t e : α) :
    (if c = true then t else e) = t := by
  cases c <;> first | rfl | cases hc

private theorem ite_false_eq {α : Type} {c : Bool} (hc : c = false) (t e : α) :
    (if c = true then t else e) = e := by
  cases c <;> first | rfl | cases hc

private theorem bool_and_false (b : Bool) : (b && false) = false := by
  cases b <;> rfl

private theorem bool_and3_mid_false (a b : Bool) : (a && false && b) = false := by
  cases a <;> rfl

private theorem evalArithOp_wrap_total (op : BinOp) (w : IntWidth) (s : Bool)
    (l r : Int)
    (hWrap : (match op with | .add | .sub | .mul => true | _ => false) = true) :
    ∃ (sv : ScalarVal) (lossy : Bool),
      evalArithOp op w s l r = .ok (.scalar sv) ∧
      truncateScalar w s
        (match op with | .add => l + r | .sub => l - r | _ => l * r) =
          .ok (sv, lossy) ∧
      sv.width = w ∧ sv.signed = s ∧ ScalarVal.wf sv = true := by
  have hUnc : op.isUnchecked = false := by
    cases op <;> first | rfl | cases hWrap
  have hOvf : op.isOverflowing = false := by
    cases op <;> first | rfl | cases hWrap
  unfold evalArithOp
  rw [hUnc, hOvf]
  cases op with
  | div | rem | addUnchecked | subUnchecked | mulUnchecked
  | addWithOverflow | subWithOverflow | mulWithOverflow
  | shl | shr | shlUnchecked | shrUnchecked | bitAnd | bitOr | bitXor
  | eq | lt | le | ne | ge | gt | cmp | offset => cases hWrap
  | add =>
    let ⟨sv, lossy, hTr, hW, hS, hWf⟩ := truncateScalar_ok w s (l + r)
    refine ⟨sv, lossy, ?_, hTr, hW, hS, hWf⟩
    dsimp only
    rw [hTr]
    dsimp only
    rw [ite_false_eq (bool_and3_mid_false _ _), ite_false_eq (bool_and_false _)]
    rfl
  | sub =>
    let ⟨sv, lossy, hTr, hW, hS, hWf⟩ := truncateScalar_ok w s (l - r)
    refine ⟨sv, lossy, ?_, hTr, hW, hS, hWf⟩
    dsimp only
    rw [hTr]
    dsimp only
    rw [ite_false_eq (bool_and3_mid_false _ _), ite_false_eq (bool_and_false _)]
    rfl
  | mul =>
    let ⟨sv, lossy, hTr, hW, hS, hWf⟩ := truncateScalar_ok w s (l * r)
    refine ⟨sv, lossy, ?_, hTr, hW, hS, hWf⟩
    dsimp only
    rw [hTr]
    dsimp only
    rw [ite_false_eq (bool_and3_mid_false _ _), ite_false_eq (bool_and_false _)]
    rfl

namespace Internal
theorem evalBinOpComp_scalar_total (op : BinOp)
    (l r : ScalarVal) (hw : l.width = r.width) (hs : l.signed = r.signed)
    (hOp : (match op with
      | .add | .sub | .mul | .bitAnd | .bitOr | .bitXor => true
      | _ => false) = true) :
    ∃ sv : ScalarVal,
      evalBinOpComp op (.scalar l) (.scalar r) = .ok (.scalar sv) ∧
      sv.width = l.width ∧ sv.signed = l.signed ∧ ScalarVal.wf sv = true := by
  rw [evalBinOpComp_eq]
  dsimp only [evalBinOp]
  have hNotShift : op.isShift = false := by
    cases op <;> first | rfl | (cases hOp)
  have hMatch :
      (!(IntWidth.beq l.width r.width && (l.signed == r.signed))) = false := by
    rw [hw, hs]
    cases r.width <;> cases r.signed <;> rfl
  rw [hNotShift, hMatch]
  cases op with
  | bitAnd =>
    refine ⟨_, rfl, rfl, rfl, scalarWf_truncateBits l.width l.signed _⟩
  | bitOr =>
    refine ⟨_, rfl, rfl, rfl, scalarWf_truncateBits l.width l.signed _⟩
  | bitXor =>
    refine ⟨_, rfl, rfl, rfl, scalarWf_truncateBits l.width l.signed _⟩
  | add =>
    let ⟨sv, _, hEq, _, hW, hS, hWf⟩ :=
      evalArithOp_wrap_total .add l.width l.signed (decodeScalar l) (decodeScalar r) rfl
    exact ⟨sv, hEq, hW, hS, hWf⟩
  | sub =>
    let ⟨sv, _, hEq, _, hW, hS, hWf⟩ :=
      evalArithOp_wrap_total .sub l.width l.signed (decodeScalar l) (decodeScalar r) rfl
    exact ⟨sv, hEq, hW, hS, hWf⟩
  | mul =>
    let ⟨sv, _, hEq, _, hW, hS, hWf⟩ :=
      evalArithOp_wrap_total .mul l.width l.signed (decodeScalar l) (decodeScalar r) rfl
    exact ⟨sv, hEq, hW, hS, hWf⟩
  | div | rem | addUnchecked | subUnchecked | mulUnchecked
  | addWithOverflow | subWithOverflow | mulWithOverflow
  | shl | shr | shlUnchecked | shrUnchecked
  | eq | lt | le | ne | ge | gt | cmp | offset =>
    cases hOp

theorem evalShiftComp_scalar_total (op : BinOp) (l r : ScalarVal)
    (hOp : (match op with | .shl | .shr => true | _ => false) = true) :
    ∃ sv : ScalarVal,
      evalBinOpComp op (.scalar l) (.scalar r) = .ok (.scalar sv) ∧
      sv.width = l.width ∧ sv.signed = l.signed ∧ ScalarVal.wf sv = true := by
  rw [evalBinOpComp_eq]
  have hShift : op.isShift = true := by
    cases op <;> first | rfl | (cases hOp)
  dsimp only [evalBinOp]
  rw [hShift]
  dsimp only [evalShiftOp]
  cases op with
  | shl =>
    let amount := intEmod (decodeScalar r) (Int.ofNat l.width.bitWidth)
    let ⟨sv, _, hTr, hW, hS, hWf⟩ :=
      truncateScalar_ok l.width l.signed (intShiftLeft (decodeScalar l) amount.toNat)
    refine ⟨sv, ?_, hW, hS, hWf⟩
    rw [hTr]
    cases (amount != decodeScalar r) <;> rfl
  | shr =>
    let amount := intEmod (decodeScalar r) (Int.ofNat l.width.bitWidth)
    let ⟨sv, _, hTr, hW, hS, hWf⟩ :=
      truncateScalar_ok l.width l.signed (intShiftRight (decodeScalar l) amount.toNat)
    refine ⟨sv, ?_, hW, hS, hWf⟩
    rw [hTr]
    cases (amount != decodeScalar r) <;> rfl
  | add | sub | mul | div | rem | addUnchecked | subUnchecked | mulUnchecked
  | addWithOverflow | subWithOverflow | mulWithOverflow
  | shlUnchecked | shrUnchecked | bitAnd | bitOr | bitXor
  | eq | lt | le | ne | ge | gt | cmp | offset =>
    cases hOp

theorem evalUnOpComp_scalar_total (op : UnOp) (sv : ScalarVal)
    (hOk : op = .not ∨ (op = .neg ∧ sv.signed = true)) :
    ∃ sv' : ScalarVal,
      evalUnOpComp op (.scalar sv) = .ok (.scalar sv') ∧
      sv'.width = sv.width ∧ sv'.signed = sv.signed ∧ ScalarVal.wf sv' = true := by
  rw [evalUnOpComp_eq]
  cases op with
  | not =>
    dsimp only [evalUnOp]
    let ⟨sv', _, hTr, hW, hS, hWf⟩ :=
      truncateScalar_ok sv.width sv.signed (intNot (decodeScalar sv))
    refine ⟨sv', ?_, hW, hS, hWf⟩
    rw [hTr]
  | neg =>
    have hSig : sv.signed = true := by
      cases hOk with
      | inl h => cases h
      | inr h => exact h.2
    dsimp only [evalUnOp]
    rw [hSig]
    let ⟨sv', _, hTr, hW, hS, hWf⟩ :=
      truncateScalar_ok sv.width true (Neg.neg (decodeScalar sv))
    refine ⟨sv', ?_, hW, hS, hWf⟩
    rw [hTr]
    rfl
  | ptrMetadata =>
    cases hOk with
    | inl h => cases h
    | inr h => cases h.1
end Internal
open Internal


/-- Soundness of `SymScalar.eval`: well-formed expressions preserve width,
signedness, and `ScalarVal.wf` under every `SymEnv`. -/
theorem symScalar_eval_meta (env : SymEnv) :
    ∀ (s : SymScalar), s.wf = true →
      (s.eval env).width = s.width ∧
      (s.eval env).signed = s.signed ∧
      ScalarVal.wf (s.eval env) = true
  | .lit sv, _ =>
    ⟨rfl, rfl, scalarWf_of_truncateBitsComp sv.width sv.signed sv.bits⟩
  | .var id w sg, _ => by
    dsimp only [SymScalar.eval, SymScalar.width, SymScalar.signed]
    cases env id with
    | scalar sv => exact ⟨rfl, rfl, scalarWf_of_truncateBitsComp w sg sv.bits⟩
    | ptr _ | slicePtr _ _ | bool _ | char _ | ordering _ | unit | enumVal _ _
    | tuple _ | array _ | bytes _ | rangeTo _ | rangeFrom _ | optionVal _
    | range _ _ | boxPtr _ _ | vec _ _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
      exact ⟨rfl, rfl, by cases w <;> rfl⟩
  | .unOp op arg, hWf => by
    cases op with
    | ptrMetadata => cases hWf
    | not =>
      have hA := symScalar_eval_meta env arg hWf
      let ⟨sv', hEq, hW, hS, hWf'⟩ :=
        evalUnOpComp_scalar_total .not (arg.eval env) (Or.inl rfl)
      dsimp only [SymScalar.eval, SymScalar.width, SymScalar.signed]
      rw [hEq]
      exact ⟨hW.trans hA.1, hS.trans hA.2.1, hWf'⟩
    | neg =>
      have hAnd := (Bool.and_eq_true _ _).mp hWf
      have hA := symScalar_eval_meta env arg hAnd.2
      have hSig : (arg.eval env).signed = true := hA.2.1.trans hAnd.1
      let ⟨sv', hEq, hW, hS, hWf'⟩ :=
        evalUnOpComp_scalar_total .neg (arg.eval env) (Or.inr ⟨rfl, hSig⟩)
      dsimp only [SymScalar.eval, SymScalar.width, SymScalar.signed]
      rw [hEq]
      exact ⟨hW.trans hA.1, hS.trans hA.2.1, hWf'⟩
  | .binOp op l r, hWf => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    have h2 := (Bool.and_eq_true _ _).mp h1.1
    have h3 := (Bool.and_eq_true _ _).mp h2.1
    have h4 := (Bool.and_eq_true _ _).mp h3.1
    have hL := symScalar_eval_meta env l h4.1
    have hR := symScalar_eval_meta env r h4.2
    have hW : l.width = r.width := by
      rw [intWidthBeqComp_eq] at h3
      exact IntWidth.beq_iff.mp h3.2
    have hS : l.signed = r.signed := by
      rw [boolBeqComp_eq] at h2
      exact beq_iff_eq.mp h2.2
    let ⟨sv', hEq, hWv, hSv, hWfv⟩ :=
      evalBinOpComp_scalar_total op (l.eval env) (r.eval env)
        (hL.1.trans (hW.trans hR.1.symm))
        (hL.2.1.trans (hS.trans hR.2.1.symm)) h1.2
    dsimp only [SymScalar.eval, SymScalar.width, SymScalar.signed]
    rw [hEq]
    exact ⟨hWv.trans hL.1, hSv.trans hL.2.1, hWfv⟩
  | .shift op l r, hWf => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    have h2 := (Bool.and_eq_true _ _).mp h1.1
    have hL := symScalar_eval_meta env l h2.1
    let ⟨sv', hEq, hWv, hSv, hWfv⟩ :=
      evalShiftComp_scalar_total op (l.eval env) (r.eval env) h1.2
    dsimp only [SymScalar.eval, SymScalar.width, SymScalar.signed]
    rw [hEq]
    exact ⟨hWv.trans hL.1, hSv.trans hL.2.1, hWfv⟩
  | .cast dstW dstS src, _ => by
    dsimp only [SymScalar.eval, SymScalar.width, SymScalar.signed]
    rw [evalIntToIntCastComp_eq]
    dsimp only [evalIntToIntCast, intLikeBits]
    cases (src.eval env).signed <;>
      exact ⟨rfl, rfl, scalarWf_truncateBits dstW dstS _⟩

/-- Every well-formed `SymScalar` `.lit sv` evaluates to `sv`. -/
theorem symScalar_lit_eval {sv : ScalarVal} {env : SymEnv}
    (hWf : (SymScalar.lit sv).wf = true) :
    (SymScalar.lit sv).eval env = sv := by
  dsimp only [SymScalar.wf] at hWf
  have hTrunc : truncateBitsComp sv.width sv.bits = sv.bits := by
    rw [truncateBitsComp_eq, bv128BeqComp_eq_beq] at hWf
    rw [truncateBitsComp_eq]
    exact beq_iff_eq.mp hWf
  dsimp only [SymScalar.eval]
  cases sv with
  | mk w s b =>
    dsimp only at hTrunc
    rw [hTrunc]

/-- Any `env id` satisfying `checkVal (env id) (.int w s) = true` matches
`.scalar ((SymScalar.var id w s).eval env)`. -/
theorem symScalar_var_eval {env : SymEnv} {id : Nat} {w : IntWidth} {s : Bool}
    (h : checkVal (env id) (.int w s) = true) :
    Val.scalar ((SymScalar.var id w s).eval env) = env id := by
  let ⟨bits, hEq, hTrunc⟩ := checkVal_int_iff.mp h
  dsimp only [SymScalar.eval]
  rw [hEq]
  dsimp only
  rw [truncateBitsComp_eq, hTrunc]

/-! ### `BvLin` Bridge Across All Widths and Signedness Modes -/

private theorem bvPow2_eq_two_pow_local : ∀ w : Nat, bvPow2 w = Nat.pow 2 w
  | 0 => rfl
  | w + 1 => by
    have hSucc : Nat.pow 2 (w + 1) = Nat.pow 2 w * 2 := Nat.pow_succ 2 w
    change 2 * bvPow2 w = Nat.pow 2 (w + 1)
    rw [bvPow2_eq_two_pow_local w, hSucc, Nat.mul_comm]

private theorem bvOfInt_eq_mirBvOfInt (w : Nat) :
    ∀ (x : Int), Anneal.PureLift.BvLin.bvOfInt w x = Trusted.MirSemantics.bvOfInt w x
  | .ofNat n => by
    apply bv_eq_of_toNat_eq
    unfold Anneal.PureLift.BvLin.bvOfInt Trusted.MirSemantics.bvOfInt intEmod
    dsimp only [Int.natAbs, Int.toNat]
    rw [bv_toNat_ofNat, bv_toNat_ofNat,
      nat_mod_eq_of_lt (nat_mod_lt n (nat_two_pow_pos w))]
  | .negSucc n => by
    apply bv_eq_of_toNat_eq
    rw [Anneal.PureLift.BvLin.bvOfInt_toNat_eq_intModPow2]
    unfold Trusted.MirSemantics.bvOfInt intEmod
    dsimp only [Int.natAbs]
    let m := Nat.pow 2 w
    have hm : 0 < m := nat_two_pow_pos w
    have hModLt : Nat.mod n m < m := nat_mod_lt n hm
    have hSuccLe : Nat.succ (Nat.mod n m) ≤ m := hModLt
    have hSub :
        Int.subNatNat m (Nat.succ (Nat.mod n m)) =
          Int.ofNat (m - Nat.succ (Nat.mod n m)) := by
      unfold Int.subNatNat
      rw [Nat.sub_eq_zero_of_le hSuccLe]
    rw [hSub]
    dsimp only [Int.toNat]
    have hSubLt : m - Nat.succ (Nat.mod n m) < m :=
      Nat.sub_lt hm (Nat.succ_pos _)
    rw [bv_toNat_ofNat, nat_mod_eq_of_lt hSubLt]
    unfold intModPow2
    rw [bvPow2_eq_two_pow_local]
    dsimp only
    change cond (Nat.beq (Nat.mod (n + 1) m) 0) 0 (m - Nat.mod (n + 1) m) = _
    have hN1Mod : Nat.mod (n + 1) m = Nat.mod (Nat.succ (Nat.mod n m)) m := by
      have hDm : m * Nat.div n m + Nat.mod n m = n := Nat.div_add_mod n m
      have hEq : n + 1 = m * Nat.div n m + Nat.succ (Nat.mod n m) :=
        (congrArg (fun t => t + 1) hDm.symm).trans (Nat.add_assoc _ _ _)
      have hMulMod := Nat.mul_add_mod_self_left m (Nat.div n m)
        (Nat.succ (Nat.mod n m))
      rw [hEq]
      exact hMulMod
    cases Nat.lt_or_ge (Nat.succ (Nat.mod n m)) m with
    | inl hLt =>
      have hModEq : Nat.mod (n + 1) m = Nat.succ (Nat.mod n m) :=
        hN1Mod.trans (Nat.mod_eq_of_lt hLt)
      have hNz : Nat.beq (Nat.mod (n + 1) m) 0 = false := by
        rw [hModEq]
        rfl
      rw [hNz, hModEq]
      rfl
    | inr hGe =>
      have hEqM : Nat.succ (Nat.mod n m) = m := Nat.le_antisymm hSuccLe hGe
      have hModZero : Nat.mod (n + 1) m = 0 := by
        rw [hN1Mod, hEqM]
        exact Nat.mod_self m
      have hZ : Nat.beq (Nat.mod (n + 1) m) 0 = true := by
        rw [hModZero]
        rfl
      rw [hZ, hEqM, Nat.sub_self]
      rfl

private theorem intWidth_pow128_factor (w : IntWidth) :
    ∃ k : Nat, Nat.pow 2 128 = Nat.pow 2 w.bitWidth * k := by
  cases w with
  | i8 => exact ⟨Nat.pow 2 120, by decide⟩
  | i16 => exact ⟨Nat.pow 2 112, by decide⟩
  | i32 => exact ⟨Nat.pow 2 96, by decide⟩
  | i64 | isize => exact ⟨Nat.pow 2 64, by decide⟩
  | i128 => exact ⟨1, by decide⟩

private theorem nat_mod_mod_of_mul {n a b : Nat} :
    Nat.mod (Nat.mod n (a * b)) a = Nat.mod n a := by
  have hDm : (a * b) * Nat.div n (a * b) + Nat.mod n (a * b) = n :=
    Nat.div_add_mod n (a * b)
  have hEq : n = a * (b * Nat.div n (a * b)) + Nat.mod n (a * b) := by
    rw [← Nat.mul_assoc, hDm]
  have h1 : Nat.mod (a * (b * Nat.div n (a * b)) + Nat.mod n (a * b)) a =
      Nat.mod (Nat.mod n (a * b)) a := Nat.mul_add_mod_self_left a _ _
  rw [← hEq] at h1
  exact h1.symm

private theorem bitVec_ofNat_pow128_zero (w : IntWidth) :
    BitVec.ofNat w.bitWidth (Nat.pow 2 128) = bvZero w.bitWidth := by
  apply bv_eq_of_toNat_eq
  let ⟨k, hK⟩ := intWidth_pow128_factor w
  rw [bv_toNat_ofNat, hK, nat_mul_mod_right]
  rfl

private theorem toNat_truncateBits_bvOfInt (w : IntWidth) (x : Int) :
    BitVec.ofNat w.bitWidth
      (truncateBits w (Trusted.MirSemantics.bvOfInt 128 x)).toNat =
      Anneal.PureLift.BvLin.bvOfInt w.bitWidth x := by
  rw [toNat_truncateBits, intWidthModulus_eq_pow, ← bvOfInt_eq_mirBvOfInt 128 x]
  change BitVec.ofNat w.bitWidth
    (Nat.mod (Anneal.PureLift.BvLin.bvOfInt 128 x).toNat (Nat.pow 2 w.bitWidth)) = _
  rw [bv_ofNat_mod]
  let ⟨k, hK⟩ := intWidth_pow128_factor w
  cases x with
  | ofNat n =>
    unfold Anneal.PureLift.BvLin.bvOfInt
    rw [bv_toNat_ofNat, hK]
    dsimp only
    apply bv_eq_of_toNat_eq
    rw [bv_toNat_ofNat, bv_toNat_ofNat, nat_mod_mod_of_mul]
  | negSucc n =>
    rw [Anneal.PureLift.BvLin.bvOfInt_toNat_eq_intModPow2]
    unfold intModPow2
    rw [bvPow2_eq_two_pow_local]
    dsimp only
    let r128 := Nat.mod (n + 1) (Nat.pow 2 128)
    let rW := Nat.mod (n + 1) (Nat.pow 2 w.bitWidth)
    have hR : Nat.mod r128 (Nat.pow 2 w.bitWidth) = rW := by
      dsimp only [r128, rW]
      rw [hK]
      exact nat_mod_mod_of_mul
    change BitVec.ofNat w.bitWidth
        (cond (Nat.beq r128 0) 0 (Nat.pow 2 128 - r128)) =
      bvNeg (BitVec.ofNat w.bitWidth (n + 1))
    cases hZ : Nat.beq r128 0 with
    | true =>
      have hr0 : r128 = 0 := Nat.eq_of_beq_eq_true hZ
      have hrw0 : rW = 0 := by rw [← hR, hr0]; rfl
      have hNeg0 : BitVec.ofNat w.bitWidth (n + 1) = bvZero w.bitWidth := by
        apply bv_eq_of_toNat_eq
        rw [bv_toNat_ofNat]
        exact hrw0
      rw [hNeg0]
      dsimp only [cond]
      have hNegZ : bvNeg (bvZero w.bitWidth) = bvZero w.bitWidth :=
        (bv_neg_unique (bv_add_zero (bvZero w.bitWidth))).symm
      rw [hNegZ]
      rfl
    | false =>
      dsimp only [cond]
      have hLe : r128 ≤ Nat.pow 2 128 :=
        Nat.le_of_lt (Nat.mod_lt (n + 1) (Nat.two_pow_pos 128))
      have hSum : (Nat.pow 2 128 - r128) + r128 = Nat.pow 2 128 :=
        Nat.sub_add_cancel hLe
      have hAdd0 :
          BitVec.ofNat w.bitWidth (n + 1) +
            BitVec.ofNat w.bitWidth (Nat.pow 2 128 - r128) =
            bvZero w.bitWidth := by
        rw [← bv_ofNat_mod w.bitWidth (n + 1)]
        change BitVec.ofNat w.bitWidth rW +
            BitVec.ofNat w.bitWidth (Nat.pow 2 128 - r128) =
          bvZero w.bitWidth
        rw [← hR]
        rw [bv_ofNat_mod, ← bv_ofNat_add, Nat.add_comm r128 _, hSum]
        exact bitVec_ofNat_pow128_zero w
      exact bv_neg_unique hAdd0

private theorem bvOfInt_bvToInt_128 (w : IntWidth) (y : BitVec 128) :
    Anneal.PureLift.BvLin.bvOfInt w.bitWidth (bvToInt y) = BitVec.ofNat w.bitWidth y.toNat := by
  unfold bvToInt
  cases Nat.lt_or_ge (2 * y.toNat) (Nat.pow 2 128) with
  | inl hLt =>
    rw [ite_prop_true hLt]
    rfl
  | inr hGe =>
    rw [ite_prop_false (Nat.not_lt_of_ge hGe), bvOfInt_sub]
    change Anneal.PureLift.BvLin.bvOfInt w.bitWidth (Int.ofNat y.toNat) -
        BitVec.ofNat w.bitWidth (Nat.pow 2 128) =
      BitVec.ofNat w.bitWidth y.toNat
    rw [bitVec_ofNat_pow128_zero w, bv_sub_eq_add_neg]
    have hNegZ : bvNeg (bvZero w.bitWidth) = bvZero w.bitWidth := by
      apply (bv_neg_unique (bv_add_zero (bvZero w.bitWidth))).symm
    rw [hNegZ, bv_add_zero]
    rfl

/-- Modular `BvLin` projection of `decodeScalar sv` at `sv.width.bitWidth`
agrees with `sv.bits` across both signed and unsigned scalars. -/
theorem bvOfInt_decodeScalar (sv : ScalarVal) :
    Anneal.PureLift.BvLin.bvOfInt sv.width.bitWidth (decodeScalar sv) =
      BitVec.ofNat sv.width.bitWidth sv.bits.toNat := by
  unfold decodeScalar
  have hTruncToNat :
      BitVec.ofNat sv.width.bitWidth (truncateBits sv.width sv.bits).toNat =
        BitVec.ofNat sv.width.bitWidth sv.bits.toNat := by
    rw [toNat_truncateBits, intWidthModulus_eq_pow]
    exact bv_ofNat_mod sv.width.bitWidth sv.bits.toNat
  cases sv.signed with
  | false =>
    exact hTruncToNat
  | true =>
    dsimp only [signExtendBits, bvSignExtend]
    rw [ite_prop_true (rfl : true = true)]
    let low := bvExtractLsb (sv.width.bitWidth - 1) 0 (truncateBits sv.width sv.bits)
    rw [← bvOfInt_eq_mirBvOfInt 128 (bvToInt low),
      bvOfInt_bvToInt_128 sv.width _]
    have hPowMod : Nat.mod (Nat.pow 2 128) (Nat.pow 2 sv.width.bitWidth) = 0 := by
      let ⟨k, hK⟩ := intWidth_pow128_factor sv.width
      rw [hK]
      exact nat_mul_mod_right (Nat.pow 2 sv.width.bitWidth) k
    have hLow : BitVec.ofNat sv.width.bitWidth low.toNat =
        BitVec.ofNat sv.width.bitWidth sv.bits.toNat := by
      apply bv_eq_of_toNat_eq
      dsimp only [low, bvExtractLsb, bvExtractLsb']
      have hSubAdd : sv.width.bitWidth - 1 - 0 + 1 = sv.width.bitWidth := by
        cases sv.width <;> decide
      rw [bv_toNat_ofNat, bv_toNat_ofNat, hSubAdd, nat_shiftRight_zero,
        toNat_truncateBits, intWidthModulus_eq_pow, bv_toNat_ofNat]
      rw [nat_mod_mod_pos (sv.bits.toNat.mod (Nat.pow 2 sv.width.bitWidth))
        (nat_two_pow_pos sv.width.bitWidth)]
      exact nat_mod_mod_pos sv.bits.toNat (nat_two_pow_pos sv.width.bitWidth)
    rw [Anneal.PureLift.BvLin.bvOfInt_toNat_eq_intModPow2]
    unfold intModPow2
    rw [bvPow2_eq_two_pow_local]
    dsimp only
    cases hBt : bvToInt low with
    | ofNat n =>
      dsimp only
      let ⟨k, hK⟩ := intWidth_pow128_factor sv.width
      have h1 : BitVec.ofNat sv.width.bitWidth (Nat.mod n (Nat.pow 2 128)) =
          BitVec.ofNat sv.width.bitWidth n := by
        rw [hK]
        apply bv_eq_of_toNat_eq
        rw [bv_toNat_ofNat, bv_toNat_ofNat, nat_mod_mod_of_mul]
      rw [h1]
      have hRev : Anneal.PureLift.BvLin.bvOfInt sv.width.bitWidth (bvToInt low) =
          BitVec.ofNat sv.width.bitWidth n := by
        rw [hBt]
        rfl
      rw [← hRev]
      have hLowBt : Anneal.PureLift.BvLin.bvOfInt sv.width.bitWidth (bvToInt low) =
          BitVec.ofNat sv.width.bitWidth low.toNat := by
        unfold bvToInt
        have hW : sv.width.bitWidth - 1 - 0 + 1 = sv.width.bitWidth := by
          cases sv.width <;> decide
        cases Nat.lt_or_ge (2 * low.toNat)
            (Nat.pow 2 (sv.width.bitWidth - 1 - 0 + 1)) with
        | inl hLt =>
          rw [ite_prop_true hLt]
          rfl
        | inr hGe =>
          have hPowW : Nat.pow 2 (sv.width.bitWidth - 1 - 0 + 1) =
              Nat.pow 2 sv.width.bitWidth :=
            congrArg (Nat.pow 2) hW
          rw [ite_prop_false (Nat.not_lt_of_ge hGe), hPowW, bvOfInt_sub]
          change _ - BitVec.ofNat sv.width.bitWidth (Nat.pow 2 sv.width.bitWidth) = _
          have hZero : BitVec.ofNat sv.width.bitWidth (Nat.pow 2 sv.width.bitWidth) =
              bvZero sv.width.bitWidth := by
            apply bv_eq_of_toNat_eq
            change Nat.mod (Nat.pow 2 sv.width.bitWidth)
              (Nat.pow 2 sv.width.bitWidth) = 0
            exact Nat.mod_self _
          rw [hZero, bv_sub_eq_add_neg]
          have hNegZ : bvNeg (bvZero sv.width.bitWidth) =
              bvZero sv.width.bitWidth :=
            (bv_neg_unique (bv_add_zero (bvZero sv.width.bitWidth))).symm
          rw [hNegZ, bv_add_zero]
          rfl
      exact hLowBt.trans hLow
    | negSucc n =>
      dsimp only
      let ⟨k, hK⟩ := intWidth_pow128_factor sv.width
      let r128 := Nat.mod (n + 1) (Nat.pow 2 128)
      let rW := Nat.mod (n + 1) (Nat.pow 2 sv.width.bitWidth)
      have hR : Nat.mod r128 (Nat.pow 2 sv.width.bitWidth) = rW := by
        dsimp only [r128, rW]
        rw [hK]
        exact nat_mod_mod_of_mul
      have hCond : BitVec.ofNat sv.width.bitWidth
            (cond (Nat.beq r128 0) 0 (Nat.pow 2 128 - r128)) =
          bvNeg (BitVec.ofNat sv.width.bitWidth (n + 1)) := by
        cases hz : Nat.beq r128 0 with
        | true =>
          have hr0 := Nat.eq_of_beq_eq_true hz
          have hrw0 : rW = 0 := by rw [← hR, hr0]; rfl
          have hZ : BitVec.ofNat sv.width.bitWidth (n + 1) =
              bvZero sv.width.bitWidth := by
            apply bv_eq_of_toNat_eq
            rw [bv_toNat_ofNat]
            exact hrw0
          rw [hZ]
          have hNegZ : bvNeg (bvZero sv.width.bitWidth) =
              bvZero sv.width.bitWidth :=
            (bv_neg_unique (bv_add_zero (bvZero sv.width.bitWidth))).symm
          rw [hNegZ]
          rfl
        | false =>
          dsimp only [cond]
          have hLe : r128 ≤ Nat.pow 2 128 :=
            Nat.le_of_lt (Nat.mod_lt (n + 1) (Nat.two_pow_pos 128))
          have hSum : (Nat.pow 2 128 - r128) + r128 = Nat.pow 2 128 :=
            Nat.sub_add_cancel hLe
          refine bv_neg_unique ?_
          rw [← bv_ofNat_mod sv.width.bitWidth (n + 1)]
          change BitVec.ofNat sv.width.bitWidth rW +
              BitVec.ofNat sv.width.bitWidth (Nat.pow 2 128 - r128) =
            bvZero sv.width.bitWidth
          rw [← hR, bv_ofNat_mod, ← bv_ofNat_add, Nat.add_comm r128 _, hSum]
          exact bitVec_ofNat_pow128_zero sv.width
      rw [hCond]
      have hRev : Anneal.PureLift.BvLin.bvOfInt sv.width.bitWidth (bvToInt low) =
          bvNeg (BitVec.ofNat sv.width.bitWidth (n + 1)) := by
        rw [hBt]
        rfl
      rw [← hRev]
      have hLowBt : Anneal.PureLift.BvLin.bvOfInt sv.width.bitWidth (bvToInt low) =
          BitVec.ofNat sv.width.bitWidth low.toNat := by
        unfold bvToInt
        have hW : sv.width.bitWidth - 1 - 0 + 1 = sv.width.bitWidth := by
          cases sv.width <;> decide
        cases Nat.lt_or_ge (2 * low.toNat)
            (Nat.pow 2 (sv.width.bitWidth - 1 - 0 + 1)) with
        | inl hLt =>
          rw [ite_prop_true hLt]
          rfl
        | inr hGe =>
          have hPowW : Nat.pow 2 (sv.width.bitWidth - 1 - 0 + 1) =
              Nat.pow 2 sv.width.bitWidth :=
            congrArg (Nat.pow 2) hW
          rw [ite_prop_false (Nat.not_lt_of_ge hGe), hPowW, bvOfInt_sub]
          change _ - BitVec.ofNat sv.width.bitWidth (Nat.pow 2 sv.width.bitWidth) = _
          have hZero : BitVec.ofNat sv.width.bitWidth (Nat.pow 2 sv.width.bitWidth) =
              bvZero sv.width.bitWidth := by
            apply bv_eq_of_toNat_eq
            change Nat.mod (Nat.pow 2 sv.width.bitWidth)
              (Nat.pow 2 sv.width.bitWidth) = 0
            exact Nat.mod_self _
          rw [hZero, bv_sub_eq_add_neg]
          have hNegZ : bvNeg (bvZero sv.width.bitWidth) =
              bvZero sv.width.bitWidth :=
            (bv_neg_unique (bv_add_zero (bvZero sv.width.bitWidth))).symm
          rw [hNegZ, bv_add_zero]
          rfl
      exact hLowBt.trans hLow

/-- Compile a linear `SymScalar` subexpression at width `w` into `LinExpr`. -/
@[expose] noncomputable def SymScalar.toBvLin? (w : IntWidth) : SymScalar → Option LinExpr
  | .lit sv =>
    if intWidthBeqComp sv.width w &&
        bv128BeqComp (truncateBitsComp w sv.bits) sv.bits then
      some (.constNat sv.bits.toNat)
    else none
  | .var id w' _ =>
    if intWidthBeqComp w' w then some (.bvVar id) else none
  | .unOp .neg a =>
    match a.toBvLin? w with
    | some ea => if intWidthBeqComp a.width w then some (.neg ea) else none
    | none => none
  | .binOp .add l r =>
    match l.toBvLin? w, r.toBvLin? w with
    | some el, some er =>
      if intWidthBeqComp l.width w && intWidthBeqComp r.width w then
        some (.add el er)
      else none
    | _, _ => none
  | .binOp .sub l r =>
    match l.toBvLin? w, r.toBvLin? w with
    | some el, some er =>
      if intWidthBeqComp l.width w && intWidthBeqComp r.width w then
        some (.sub el er)
      else none
    | _, _ => none
  | .binOp .mul (.lit k) r =>
    match r.toBvLin? w with
    | some er =>
      if intWidthBeqComp k.width w && intWidthBeqComp r.width w && !k.signed then
        some (.scale (Int.ofNat (truncateBitsComp w k.bits).toNat) er)
      else none
    | none => none
  | .binOp .mul (.var id wl sl) (.lit k) =>
    match (SymScalar.var id wl sl).toBvLin? w with
    | some el =>
      if intWidthBeqComp wl w && intWidthBeqComp k.width w && !k.signed then
        some (.scale (Int.ofNat (truncateBitsComp w k.bits).toNat) el)
      else none
    | none => none
  | _ => none

/-- Construct a `BvLinEnv` of width `w.bitWidth` from `env : SymEnv`. -/
@[expose] noncomputable def toBvLinEnv (w : IntWidth) (env : SymEnv) :
    BvLinEnv (bitWidthComp w) where
  bvAtom id :=
    BitVec.ofNat (bitWidthComp w)
      (match env id with | .scalar sv => sv.bits.toNat | _ => 0)
  natAtom _ := 0

private theorem bitWidthComp_eq_bitWidth (w : IntWidth) :
    bitWidthComp w = w.bitWidth :=
  bitWidthComp_eq w

private theorem bitVec_ofNat_toNat_neg {m n : Nat} (h : m = n)
    (x : BitVec m) :
    bvNeg (BitVec.ofNat n x.toNat) = BitVec.ofNat n (bvNeg x).toNat := by
  cases h; rw [bv_ofNat_toNat, bv_ofNat_toNat]

private theorem bitVec_ofNat_toNat_add {m n : Nat} (h : m = n)
    (x y : BitVec m) :
    BitVec.ofNat n x.toNat + BitVec.ofNat n y.toNat =
      BitVec.ofNat n (x + y).toNat := by
  cases h; rw [bv_ofNat_toNat, bv_ofNat_toNat, bv_ofNat_toNat]

private theorem bitVec_ofNat_toNat_sub {m n : Nat} (h : m = n)
    (x y : BitVec m) :
    BitVec.ofNat n x.toNat - BitVec.ofNat n y.toNat =
      BitVec.ofNat n (x - y).toNat := by
  cases h; rw [bv_ofNat_toNat, bv_ofNat_toNat, bv_ofNat_toNat]

private theorem bitVec_ofNat_toNat_scale {m n : Nat} (h : m = n)
    (c : Int) (x : BitVec m) :
    bvScale c (BitVec.ofNat n x.toNat) =
      BitVec.ofNat n (bvScale c x).toNat := by
  cases h; rw [bv_ofNat_toNat, bv_ofNat_toNat]

private theorem mirBvOfInt_bvToInt_128 (x : Int) :
    Trusted.MirSemantics.bvOfInt 128
        (bvToInt (Trusted.MirSemantics.bvOfInt 128 x)) =
      Trusted.MirSemantics.bvOfInt 128 x := by
  have h := bvOfInt_bvToInt_128 .i128
    (Anneal.PureLift.BvLin.bvOfInt 128 x)
  change Anneal.PureLift.BvLin.bvOfInt 128
      (bvToInt (Anneal.PureLift.BvLin.bvOfInt 128 x)) =
    BitVec.ofNat 128 (Anneal.PureLift.BvLin.bvOfInt 128 x).toNat at h
  rw [← bvOfInt_eq_mirBvOfInt 128 x, ← bvOfInt_eq_mirBvOfInt 128 _, h, bv_ofNat_toNat]

private theorem truncateScalar_bits (w : IntWidth) (s : Bool) (x : Int)
    {sv : ScalarVal} {lossy : Bool}
    (hTr : truncateScalar w s x = .ok (sv, lossy)) :
    sv.bits = truncateBits w (Trusted.MirSemantics.bvOfInt 128 x) := by
  unfold truncateScalar at hTr
  cases s with
  | false => cases hTr; rfl
  | true =>
    dsimp only at hTr
    rw [bvToInt_in_i128_range] at hTr
    cases hTr
    dsimp only
    rw [mirBvOfInt_bvToInt_128]

private theorem decodeScalar_symLit_unsigned (k : ScalarVal) (w : IntWidth)
    (hKs : k.signed = false) (hWk : k.width = w) (env : SymEnv) :
    decodeScalar ((SymScalar.lit k).eval env) =
      Int.ofNat (truncateBitsComp w k.bits).toNat := by
  cases k with
  | mk kw ks kb =>
    dsimp only at hKs hWk
    subst hKs; subst hWk
    dsimp only [SymScalar.eval, decodeScalar]
    rw [truncateBitsComp_eq, truncateBits_idem]
    rfl

private theorem int_mul_ofNat_comm :
    ∀ (x : Int) (n : Nat), x * Int.ofNat n = Int.ofNat n * x
  | .ofNat m, n => congrArg Int.ofNat (Nat.mul_comm m n)
  | .negSucc m, n => by
    change Int.negOfNat (Nat.succ m * n) = Int.negOfNat (n * Nat.succ m)
    rw [Nat.mul_comm]

private theorem evalBinOpComp_wrap_arith (op : BinOp)
    (hArith : (match op with | .add | .sub | .mul => true | _ => false) = true)
    (l r : ScalarVal) (hw : l.width = r.width) (hs : l.signed = r.signed) :
    ∃ sv : ScalarVal,
      evalBinOpComp op (.scalar l) (.scalar r) = .ok (.scalar sv) ∧
      sv.width = l.width ∧
      sv.bits = truncateBits l.width (Trusted.MirSemantics.bvOfInt 128
        (match op with
         | .add => decodeScalar l + decodeScalar r
         | .sub => decodeScalar l - decodeScalar r
         | _ => decodeScalar l * decodeScalar r)) := by
  rw [evalBinOpComp_eq]
  dsimp only [evalBinOp]
  have hNotShift : op.isShift = false := by
    cases op <;> first | rfl | cases hArith
  have hMatch :
      (!(IntWidth.beq l.width r.width && (l.signed == r.signed))) = false := by
    rw [hw, hs]
    cases r.width <;> cases r.signed <;> rfl
  rw [hNotShift, hMatch]
  cases op with
  | div | rem | addUnchecked | subUnchecked | mulUnchecked
  | addWithOverflow | subWithOverflow | mulWithOverflow
  | shl | shr | shlUnchecked | shrUnchecked | bitAnd | bitOr | bitXor
  | eq | lt | le | ne | ge | gt | cmp | offset => cases hArith
  | add =>
    let ⟨sv, _, hEq, hTr, hW, _, _⟩ :=
      evalArithOp_wrap_total .add l.width l.signed (decodeScalar l)
        (decodeScalar r) rfl
    exact ⟨sv, hEq, hW, truncateScalar_bits l.width l.signed _ hTr⟩
  | sub =>
    let ⟨sv, _, hEq, hTr, hW, _, _⟩ :=
      evalArithOp_wrap_total .sub l.width l.signed (decodeScalar l)
        (decodeScalar r) rfl
    exact ⟨sv, hEq, hW, truncateScalar_bits l.width l.signed _ hTr⟩
  | mul =>
    let ⟨sv, _, hEq, hTr, hW, _, _⟩ :=
      evalArithOp_wrap_total .mul l.width l.signed (decodeScalar l)
        (decodeScalar r) rfl
    exact ⟨sv, hEq, hW, truncateScalar_bits l.width l.signed _ hTr⟩

/-- Soundness of `SymScalar.toBvLin?`: evaluated modular bits match
`LinExpr.evalBv`. -/
theorem symScalar_toBvLin?_sound (w : IntWidth) (env : SymEnv) :
    ∀ (s : SymScalar) (e : LinExpr),
      s.wf = true → s.toBvLin? w = some e →
      BitVec.ofNat w.bitWidth (s.eval env).bits.toNat =
        BitVec.ofNat w.bitWidth (e.evalBv (toBvLinEnv w env)).toNat
  | .lit sv, e, _, h => by
    dsimp only [SymScalar.toBvLin?] at h
    cases hc : intWidthBeqComp sv.width w &&
        bv128BeqComp (truncateBitsComp w sv.bits) sv.bits with
    | false => rw [hc] at h; cases h
    | true =>
      rw [hc] at h
      cases h
      have hAnd := (Bool.and_eq_true _ _).mp hc
      have hW : sv.width = w := by
        rw [intWidthBeqComp_eq] at hAnd
        exact IntWidth.beq_iff.mp hAnd.1
      dsimp only [SymScalar.eval, LinExpr.evalBv]
      rw [hW, truncateBitsComp_eq, toNat_truncateBits, intWidthModulus_eq_pow,
        bv_ofNat_mod, bitWidthComp_eq_bitWidth, bv_toNat_ofNat]
      exact (bv_ofNat_mod w.bitWidth sv.bits.toNat).symm
  | .var id w' sg, e, _, h => by
    dsimp only [SymScalar.toBvLin?] at h
    cases hc : intWidthBeqComp w' w with
    | false => rw [hc] at h; cases h
    | true =>
      rw [hc] at h
      cases h
      have hW : w' = w := by
        rw [intWidthBeqComp_eq] at hc
        exact IntWidth.beq_iff.mp hc
      dsimp only [SymScalar.eval, LinExpr.evalBv, toBvLinEnv]
      rw [bitWidthComp_eq_bitWidth, bv_toNat_ofNat, bv_ofNat_mod]
      cases env id with
      | scalar sv =>
        dsimp only
        rw [hW, truncateBitsComp_eq, toNat_truncateBits, intWidthModulus_eq_pow,
          bv_ofNat_mod]
      | ptr _ | slicePtr _ _ | bool _ | char _ | ordering _ | unit | enumVal _ _
      | tuple _ | array _ | bytes _ | rangeTo _ | rangeFrom _ | optionVal _
      | range _ _ | boxPtr _ _ | vec _ _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
        cases w <;> rfl
  | .unOp .neg a, e, hWf, h => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    dsimp only [SymScalar.toBvLin?] at h
    cases ha : a.toBvLin? w with
    | none => rw [ha] at h; cases h
    | some ea =>
      rw [ha] at h
      cases hcw : intWidthBeqComp a.width w with
      | false => rw [hcw] at h; cases h
      | true =>
        rw [hcw] at h
        cases h
        have hWa : a.width = w := by
          rw [intWidthBeqComp_eq] at hcw
          exact IntWidth.beq_iff.mp hcw
        have hA := symScalar_eval_meta env a h1.2
        have hEvalA := symScalar_toBvLin?_sound w env a ea h1.2 ha
        have hSig : (a.eval env).signed = true := hA.2.1.trans h1.1
        let ⟨sv', hEq, _, _, _⟩ :=
          evalUnOpComp_scalar_total .neg (a.eval env) (Or.inr ⟨rfl, hSig⟩)
        dsimp only [SymScalar.eval]
        rw [hEq]
        rw [evalUnOpComp_eq] at hEq
        dsimp only [evalUnOp] at hEq
        rw [hSig] at hEq
        cases hTr : truncateScalar (a.eval env).width true
            (Neg.neg (decodeScalar (a.eval env))) with
        | error k => rw [hTr] at hEq; cases hEq
        | ok p =>
          rw [hTr] at hEq
          cases hEq
          cases p with
          | mk sv'' lossy =>
            have hSv := truncateScalar_bits (a.eval env).width true _ hTr
            have hW1 : (a.eval env).width = w := hA.1.trans hWa
            change BitVec.ofNat w.bitWidth sv''.bits.toNat = _
            rw [hSv, hW1, toNat_truncateBits_bvOfInt]
            change Anneal.PureLift.BvLin.bvOfInt w.bitWidth
                (Int.neg (decodeScalar (a.eval env))) = _
            rw [Anneal.PureLift.BvLin.bvOfInt_neg]
            have hDec := bvOfInt_decodeScalar (a.eval env)
            rw [hW1] at hDec
            rw [hDec, hEvalA]
            dsimp only [LinExpr.evalBv]
            exact bitVec_ofNat_toNat_neg (bitWidthComp_eq_bitWidth w) _
  | .binOp .add l r, e, hWf, h => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    have h2 := (Bool.and_eq_true _ _).mp h1.1
    have h3 := (Bool.and_eq_true _ _).mp h2.1
    have h4 := (Bool.and_eq_true _ _).mp h3.1
    dsimp only [SymScalar.toBvLin?] at h
    cases hl : l.toBvLin? w with
    | none => rw [hl] at h; cases h
    | some el =>
      cases hr : r.toBvLin? w with
      | none => rw [hl, hr] at h; cases h
      | some er =>
        rw [hl, hr] at h
        dsimp only at h
        cases hcw : intWidthBeqComp l.width w && intWidthBeqComp r.width w with
        | false => rw [hcw] at h; cases h
        | true =>
          rw [hcw] at h
          cases h
          have hC := (Bool.and_eq_true _ _).mp hcw
          have hWl : l.width = w := by
            rw [intWidthBeqComp_eq, intWidthBeqComp_eq] at hC
            exact IntWidth.beq_iff.mp hC.1
          have hWr : r.width = w := by
            rw [intWidthBeqComp_eq, intWidthBeqComp_eq] at hC
            exact IntWidth.beq_iff.mp hC.2
          have hL := symScalar_eval_meta env l h4.1
          have hR := symScalar_eval_meta env r h4.2
          have hWL : (l.eval env).width = w := hL.1.trans hWl
          have hWR : (r.eval env).width = w := hR.1.trans hWr
          have hW : (l.eval env).width = (r.eval env).width := hWL.trans hWR.symm
          have hS : (l.eval env).signed = (r.eval env).signed := by
            rw [boolBeqComp_eq] at h2
            exact hL.2.1.trans ((beq_iff_eq.mp h2.2).trans hR.2.1.symm)
          have hEvalL := symScalar_toBvLin?_sound w env l el h4.1 hl
          have hEvalR := symScalar_toBvLin?_sound w env r er h4.2 hr
          let ⟨sv, hEq, _, hSv⟩ :=
            evalBinOpComp_wrap_arith .add rfl (l.eval env) (r.eval env) hW hS
          change BitVec.ofNat w.bitWidth
              (match evalBinOpComp BinOp.add (.scalar (l.eval env))
                  (.scalar (r.eval env)) with
               | .ok (.scalar sv) => sv
               | _ => ⟨l.width, l.signed, BitVec.ofNat 128 0⟩).bits.toNat = _
          rw [hEq]
          dsimp only
          rw [hSv, hWL, toNat_truncateBits_bvOfInt, Anneal.PureLift.BvLin.bvOfInt_add]
          have hDL := bvOfInt_decodeScalar (l.eval env)
          have hDR := bvOfInt_decodeScalar (r.eval env)
          rw [hWL] at hDL
          rw [hWR] at hDR
          rw [hDL, hDR, hEvalL, hEvalR]
          dsimp only [LinExpr.evalBv]
          exact bitVec_ofNat_toNat_add (bitWidthComp_eq_bitWidth w) _ _
  | .binOp .sub l r, e, hWf, h => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    have h2 := (Bool.and_eq_true _ _).mp h1.1
    have h3 := (Bool.and_eq_true _ _).mp h2.1
    have h4 := (Bool.and_eq_true _ _).mp h3.1
    dsimp only [SymScalar.toBvLin?] at h
    cases hl : l.toBvLin? w with
    | none => rw [hl] at h; cases h
    | some el =>
      cases hr : r.toBvLin? w with
      | none => rw [hl, hr] at h; cases h
      | some er =>
        rw [hl, hr] at h
        dsimp only at h
        cases hcw : intWidthBeqComp l.width w && intWidthBeqComp r.width w with
        | false => rw [hcw] at h; cases h
        | true =>
          rw [hcw] at h
          cases h
          have hC := (Bool.and_eq_true _ _).mp hcw
          have hWl : l.width = w := by
            rw [intWidthBeqComp_eq, intWidthBeqComp_eq] at hC
            exact IntWidth.beq_iff.mp hC.1
          have hWr : r.width = w := by
            rw [intWidthBeqComp_eq, intWidthBeqComp_eq] at hC
            exact IntWidth.beq_iff.mp hC.2
          have hL := symScalar_eval_meta env l h4.1
          have hR := symScalar_eval_meta env r h4.2
          have hWL : (l.eval env).width = w := hL.1.trans hWl
          have hWR : (r.eval env).width = w := hR.1.trans hWr
          have hW : (l.eval env).width = (r.eval env).width := hWL.trans hWR.symm
          have hS : (l.eval env).signed = (r.eval env).signed := by
            rw [boolBeqComp_eq] at h2
            exact hL.2.1.trans ((beq_iff_eq.mp h2.2).trans hR.2.1.symm)
          have hEvalL := symScalar_toBvLin?_sound w env l el h4.1 hl
          have hEvalR := symScalar_toBvLin?_sound w env r er h4.2 hr
          let ⟨sv, hEq, _, hSv⟩ :=
            evalBinOpComp_wrap_arith .sub rfl (l.eval env) (r.eval env) hW hS
          change BitVec.ofNat w.bitWidth
              (match evalBinOpComp BinOp.sub (.scalar (l.eval env))
                  (.scalar (r.eval env)) with
               | .ok (.scalar sv) => sv
               | _ => ⟨l.width, l.signed, BitVec.ofNat 128 0⟩).bits.toNat = _
          rw [hEq]
          dsimp only
          rw [hSv, hWL, toNat_truncateBits_bvOfInt, Anneal.PureLift.BvLin.bvOfInt_sub]
          have hDL := bvOfInt_decodeScalar (l.eval env)
          have hDR := bvOfInt_decodeScalar (r.eval env)
          rw [hWL] at hDL
          rw [hWR] at hDR
          rw [hDL, hDR, hEvalL, hEvalR]
          dsimp only [LinExpr.evalBv]
          exact bitVec_ofNat_toNat_sub (bitWidthComp_eq_bitWidth w) _ _
  | .binOp .mul (.lit k) r, e, hWf, h => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    have h2 := (Bool.and_eq_true _ _).mp h1.1
    have h3 := (Bool.and_eq_true _ _).mp h2.1
    have h4 := (Bool.and_eq_true _ _).mp h3.1
    dsimp only [SymScalar.toBvLin?] at h
    cases hr : r.toBvLin? w with
    | none => rw [hr] at h; cases h
    | some er =>
      rw [hr] at h
      cases hcw : intWidthBeqComp k.width w && intWidthBeqComp r.width w &&
          !k.signed with
      | false => rw [hcw] at h; cases h
      | true =>
        rw [hcw] at h
        cases h
        have hC1 := (Bool.and_eq_true _ _).mp hcw
        have hC2 := (Bool.and_eq_true _ _).mp hC1.1
        have hWk : k.width = w := by
          rw [intWidthBeqComp_eq, intWidthBeqComp_eq] at hC2
          exact IntWidth.beq_iff.mp hC2.1
        have hWr : r.width = w := by
          rw [intWidthBeqComp_eq, intWidthBeqComp_eq] at hC2
          exact IntWidth.beq_iff.mp hC2.2
        have hKs : k.signed = false := by
          cases hks : k.signed with
          | false => rfl
          | true => rw [hks] at hC1; cases hC1.2
        have hL := symScalar_eval_meta env (.lit k) h4.1
        have hR := symScalar_eval_meta env r h4.2
        have hWL : ((SymScalar.lit k).eval env).width = w := hL.1.trans hWk
        have hWR : (r.eval env).width = w := hR.1.trans hWr
        have hW : ((SymScalar.lit k).eval env).width = (r.eval env).width :=
          hWL.trans hWR.symm
        have hS : ((SymScalar.lit k).eval env).signed = (r.eval env).signed := by
          rw [boolBeqComp_eq] at h2
          exact hL.2.1.trans ((beq_iff_eq.mp h2.2).trans hR.2.1.symm)
        have hEvalR := symScalar_toBvLin?_sound w env r er h4.2 hr
        let ⟨sv, hEq, _, hSv⟩ :=
          evalBinOpComp_wrap_arith .mul rfl ((SymScalar.lit k).eval env)
            (r.eval env) hW hS
        change BitVec.ofNat w.bitWidth
            (match evalBinOpComp BinOp.mul
                (.scalar ((SymScalar.lit k).eval env))
                (.scalar (r.eval env)) with
             | .ok (.scalar sv) => sv
             | _ => ⟨k.width, k.signed, BitVec.ofNat 128 0⟩).bits.toNat = _
        rw [hEq]
        dsimp only
        rw [hSv, hWL, toNat_truncateBits_bvOfInt, Anneal.PureLift.BvLin.bvOfInt_mul]
        have hDR := bvOfInt_decodeScalar (r.eval env)
        rw [hWR] at hDR
        rw [hDR, hEvalR, decodeScalar_symLit_unsigned k w hKs hWk env]
        dsimp only [LinExpr.evalBv]
        exact bitVec_ofNat_toNat_scale (bitWidthComp_eq_bitWidth w) _ _
  | .binOp .mul (.var id wl sl) (.lit k), e, hWf, h => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    have h2 := (Bool.and_eq_true _ _).mp h1.1
    have h3 := (Bool.and_eq_true _ _).mp h2.1
    have h4 := (Bool.and_eq_true _ _).mp h3.1
    change (match (SymScalar.var id wl sl).toBvLin? w with
      | some el =>
        if intWidthBeqComp wl w && intWidthBeqComp k.width w && !k.signed then
          some (.scale (Int.ofNat (truncateBitsComp w k.bits).toNat) el)
        else none
      | none => none) = some e at h
    cases hl : (SymScalar.var id wl sl).toBvLin? w with
    | none => rw [hl] at h; cases h
    | some el =>
      rw [hl] at h
      cases hcw : intWidthBeqComp wl w && intWidthBeqComp k.width w &&
          !k.signed with
      | false => rw [hcw] at h; cases h
      | true =>
        rw [hcw] at h
        cases h
        have hC1 := (Bool.and_eq_true _ _).mp hcw
        have hC2 := (Bool.and_eq_true _ _).mp hC1.1
        have hWl : wl = w := by
          rw [intWidthBeqComp_eq, intWidthBeqComp_eq] at hC2
          exact IntWidth.beq_iff.mp hC2.1
        have hWk : k.width = w := by
          rw [intWidthBeqComp_eq, intWidthBeqComp_eq] at hC2
          exact IntWidth.beq_iff.mp hC2.2
        have hKs : k.signed = false := by
          cases hks : k.signed with
          | false => rfl
          | true => rw [hks] at hC1; cases hC1.2
        have hL := symScalar_eval_meta env (.var id wl sl) h4.1
        have hR := symScalar_eval_meta env (.lit k) h4.2
        have hWL : ((SymScalar.var id wl sl).eval env).width = w := hL.1.trans hWl
        have hWR : ((SymScalar.lit k).eval env).width = w := hR.1.trans hWk
        have hW : ((SymScalar.var id wl sl).eval env).width =
            ((SymScalar.lit k).eval env).width := hWL.trans hWR.symm
        have hS : ((SymScalar.var id wl sl).eval env).signed =
            ((SymScalar.lit k).eval env).signed := by
          rw [boolBeqComp_eq] at h2
          exact hL.2.1.trans ((beq_iff_eq.mp h2.2).trans hR.2.1.symm)
        have hEvalL := symScalar_toBvLin?_sound w env (.var id wl sl) el h4.1 hl
        let ⟨sv, hEq, _, hSv⟩ :=
          evalBinOpComp_wrap_arith .mul rfl ((SymScalar.var id wl sl).eval env)
            ((SymScalar.lit k).eval env) hW hS
        change BitVec.ofNat w.bitWidth
            (match evalBinOpComp BinOp.mul
                (.scalar ((SymScalar.var id wl sl).eval env))
                (.scalar ((SymScalar.lit k).eval env)) with
             | .ok (.scalar sv) => sv
             | _ => ⟨wl, sl, BitVec.ofNat 128 0⟩).bits.toNat = _
        rw [hEq]
        dsimp only
        have hDecK := decodeScalar_symLit_unsigned k w hKs hWk env
        rw [hSv, hWL, hDecK, int_mul_ofNat_comm,
          toNat_truncateBits_bvOfInt, Anneal.PureLift.BvLin.bvOfInt_mul]
        have hDL := bvOfInt_decodeScalar ((SymScalar.var id wl sl).eval env)
        rw [hWL] at hDL
        rw [hDL, hEvalL]
        dsimp only [LinExpr.evalBv]
        exact bitVec_ofNat_toNat_scale (bitWidthComp_eq_bitWidth w) _ _
  | .binOp .mul (.unOp op a) (.lit k), e, hWf, h => by
    cases h
  | .binOp .mul (.binOp op la ra) (.lit k), e, hWf, h => by
    cases h
  | .binOp .mul (.shift op la ra) (.lit k), e, hWf, h => by
    cases h
  | .binOp .mul (.cast dw ds sa) (.lit k), e, hWf, h => by
    cases h
  | .unOp .not _, _, _, h => by cases h
  | .unOp .ptrMetadata _, _, _, h => by cases h
  | .binOp .mul (.var _ _ _) (.var _ _ _), _, _, h => by cases h
  | .binOp .mul (.var _ _ _) (.unOp _ _), _, _, h => by cases h
  | .binOp .mul (.var _ _ _) (.binOp _ _ _), _, _, h => by cases h
  | .binOp .mul (.var _ _ _) (.shift _ _ _), _, _, h => by cases h
  | .binOp .mul (.var _ _ _) (.cast _ _ _), _, _, h => by cases h
  | .binOp .mul (.unOp _ _) (.var _ _ _), _, _, h => by cases h
  | .binOp .mul (.unOp _ _) (.unOp _ _), _, _, h => by cases h
  | .binOp .mul (.unOp _ _) (.binOp _ _ _), _, _, h => by cases h
  | .binOp .mul (.unOp _ _) (.shift _ _ _), _, _, h => by cases h
  | .binOp .mul (.unOp _ _) (.cast _ _ _), _, _, h => by cases h
  | .binOp .mul (.binOp _ _ _) (.var _ _ _), _, _, h => by cases h
  | .binOp .mul (.binOp _ _ _) (.unOp _ _), _, _, h => by cases h
  | .binOp .mul (.binOp _ _ _) (.binOp _ _ _), _, _, h => by cases h
  | .binOp .mul (.binOp _ _ _) (.shift _ _ _), _, _, h => by cases h
  | .binOp .mul (.binOp _ _ _) (.cast _ _ _), _, _, h => by cases h
  | .binOp .mul (.shift _ _ _) (.var _ _ _), _, _, h => by cases h
  | .binOp .mul (.shift _ _ _) (.unOp _ _), _, _, h => by cases h
  | .binOp .mul (.shift _ _ _) (.binOp _ _ _), _, _, h => by cases h
  | .binOp .mul (.shift _ _ _) (.shift _ _ _), _, _, h => by cases h
  | .binOp .mul (.shift _ _ _) (.cast _ _ _), _, _, h => by cases h
  | .binOp .mul (.cast _ _ _) (.var _ _ _), _, _, h => by cases h
  | .binOp .mul (.cast _ _ _) (.unOp _ _), _, _, h => by cases h
  | .binOp .mul (.cast _ _ _) (.binOp _ _ _), _, _, h => by cases h
  | .binOp .mul (.cast _ _ _) (.shift _ _ _), _, _, h => by cases h
  | .binOp .mul (.cast _ _ _) (.cast _ _ _), _, _, h => by cases h
  | .binOp .bitAnd _ _, _, _, h | .binOp .bitOr _ _, _, _, h
  | .binOp .bitXor _ _, _, _, h | .binOp .div _ _, _, _, h
  | .binOp .rem _ _, _, _, h | .binOp .addUnchecked _ _, _, _, h
  | .binOp .subUnchecked _ _, _, _, h | .binOp .mulUnchecked _ _, _, _, h
  | .binOp .addWithOverflow _ _, _, _, h
  | .binOp .subWithOverflow _ _, _, _, h
  | .binOp .mulWithOverflow _ _, _, _, h
  | .binOp .shl _ _, _, _, h | .binOp .shr _ _, _, _, h
  | .binOp .shlUnchecked _ _, _, _, h | .binOp .shrUnchecked _ _, _, _, h
  | .binOp .eq _ _, _, _, h | .binOp .ne _ _, _, _, h
  | .binOp .lt _ _, _, _, h | .binOp .le _ _, _, _, h
  | .binOp .gt _ _, _, _, h | .binOp .ge _ _, _, _, h
  | .binOp .cmp _ _, _, _, h | .binOp .offset _ _, _, _, h
  | .shift _ _ _, _, _, h | .cast _ _ _, _, _, h => by cases h

/-- Reflective `BvLin` equality checker for two symbolic scalars at
width `w`. -/
@[expose] noncomputable def symBvLinEq (w : IntWidth) (a b : SymScalar) : Bool :=
  match a.toBvLin? w, b.toBvLin? w with
  | some ea, some eb => bvLinCheckEqMod (bitWidthComp w, ea, eb)
  | _, _ => false

/-- Reflective `BvLin` disequality checker for two symbolic scalars at width
`w`. -/
@[expose] noncomputable def symBvLinNe (w : IntWidth) (a b : SymScalar) : Bool :=
  match a.toBvLin? w, b.toBvLin? w with
  | some ea, some eb => bvLinCheckNeMod (bitWidthComp w, ea, eb)
  | _, _ => false

/-- Reflective `BvLin` constant-offset checker (`a - b ≡ delta (mod 2^w)`). -/
@[expose] noncomputable def symBvLinDiffConst (w : IntWidth) (a b : SymScalar)
    (delta : Nat) : Bool :=
  match a.toBvLin? w, b.toBvLin? w with
  | some ea, some eb => bvLinCheckDiffConstMod (bitWidthComp w, ea, eb, delta)
  | _, _ => false

namespace Internal
theorem scalarVal_bits_eq_of_bvOfNat_eq {w : IntWidth}
    {a b : ScalarVal} (hWa : a.width = w) (hWb : b.width = w)
    (hSa : a.signed = b.signed) (hWfa : ScalarVal.wf a = true)
    (hWfb : ScalarVal.wf b = true)
    (hBv : BitVec.ofNat w.bitWidth a.bits.toNat =
      BitVec.ofNat w.bitWidth b.bits.toNat) :
    a = b := by
  have hTa : a.bits.toNat < Nat.pow 2 w.bitWidth := by
    have hWf : truncateBits a.width a.bits = a.bits := by
      unfold ScalarVal.wf at hWfa
      exact beq_iff_eq.mp hWfa
    rw [← hWf, hWa, toNat_truncateBits, intWidthModulus_eq_pow]
    exact nat_mod_lt _ (nat_two_pow_pos w.bitWidth)
  have hTb : b.bits.toNat < Nat.pow 2 w.bitWidth := by
    have hWf : truncateBits b.width b.bits = b.bits := by
      unfold ScalarVal.wf at hWfb
      exact beq_iff_eq.mp hWfb
    rw [← hWf, hWb, toNat_truncateBits, intWidthModulus_eq_pow]
    exact nat_mod_lt _ (nat_two_pow_pos w.bitWidth)
  have hNat : a.bits.toNat = b.bits.toNat := by
    have h1 := congrArg BitVec.toNat hBv
    rw [bv_toNat_ofNat, bv_toNat_ofNat, nat_mod_eq_of_lt hTa,
      nat_mod_eq_of_lt hTb] at h1
    exact h1
  have hBits : a.bits = b.bits := bv_eq_of_toNat_eq hNat
  cases a with
  | mk wa sa ba =>
    cases b with
    | mk wb sb bb =>
      dsimp only at hWa hWb hSa hBits
      subst hWa; subst hWb; subst hSa; subst hBits
      rfl
end Internal
open Internal


/-- Soundness of `symBvLinEq`: equal modular normal forms imply identical
evaluated `ScalarVal`s across all `SymEnv`. -/
theorem symBvLinEq_sound {w : IntWidth} {a b : SymScalar}
    (ha : a.wf = true) (hb : b.wf = true)
    (hWa : a.width = w) (hWb : b.width = w) (hS : a.signed = b.signed)
    (hCheck : symBvLinEq w a b = true) (env : SymEnv) :
    a.eval env = b.eval env := by
  unfold symBvLinEq at hCheck
  cases hla : a.toBvLin? w with
  | none => rw [hla] at hCheck; cases hCheck
  | some ea =>
    cases hlb : b.toBvLin? w with
    | none => rw [hla, hlb] at hCheck; cases hCheck
    | some eb =>
      rw [hla, hlb] at hCheck
      have hBv := bvLin_eq_mod_of_boolCertCut (toBvLinEnv w env) ea eb
        (BoolCertCut.seal bvLinCheckEqMod (bitWidthComp w, ea, eb) hCheck)
      have hMa := symScalar_eval_meta env a ha
      have hMb := symScalar_eval_meta env b hb
      have hEa := symScalar_toBvLin?_sound w env a ea ha hla
      have hEb := symScalar_toBvLin?_sound w env b eb hb hlb
      have hBvW : BitVec.ofNat w.bitWidth (a.eval env).bits.toNat =
          BitVec.ofNat w.bitWidth (b.eval env).bits.toNat := by
        rw [hEa, hEb, ← bitWidthComp_eq_bitWidth w, hBv]
      exact scalarVal_bits_eq_of_bvOfNat_eq (hMa.1.trans hWa) (hMb.1.trans hWb)
        (hMa.2.1.trans (hS.trans hMb.2.1.symm)) hMa.2.2 hMb.2.2 hBvW

/-- Soundness of `symBvLinNe`: nonzero modular constant differences imply
distinct evaluated `ScalarVal`s across all `SymEnv`. -/
theorem symBvLinNe_sound {w : IntWidth} {a b : SymScalar}
    (ha : a.wf = true) (hb : b.wf = true)
    (hCheck : symBvLinNe w a b = true) (env : SymEnv) :
    a.eval env ≠ b.eval env := by
  unfold symBvLinNe at hCheck
  cases hla : a.toBvLin? w with
  | none => rw [hla] at hCheck; cases hCheck
  | some ea =>
    cases hlb : b.toBvLin? w with
    | none => rw [hla, hlb] at hCheck; cases hCheck
    | some eb =>
      rw [hla, hlb] at hCheck
      have hNe := bvLin_ne_mod_of_boolCertCut (toBvLinEnv w env) ea eb
        (BoolCertCut.seal bvLinCheckNeMod (bitWidthComp w, ea, eb) hCheck)
      have hEa := symScalar_toBvLin?_sound w env a ea ha hla
      have hEb := symScalar_toBvLin?_sound w env b eb hb hlb
      intro hEq
      rw [hEq] at hEa
      have hBvEq : BitVec.ofNat w.bitWidth (ea.evalBv (toBvLinEnv w env)).toNat =
          BitVec.ofNat w.bitWidth (eb.evalBv (toBvLinEnv w env)).toNat :=
        hEa.symm.trans hEb
      rw [← bitWidthComp_eq_bitWidth w, bv_ofNat_toNat, bv_ofNat_toNat] at hBvEq
      exact hNe hBvEq

/-- Soundness of `symBvLinDiffConst`: modular difference `a - b ≡ delta`. -/
theorem symBvLinDiffConst_sound {w : IntWidth} {a b : SymScalar}
    {delta : Nat} (ha : a.wf = true) (hb : b.wf = true)
    (hCheck : symBvLinDiffConst w a b delta = true) (env : SymEnv) :
    BitVec.ofNat w.bitWidth (a.eval env).bits.toNat =
      BitVec.ofNat w.bitWidth (b.eval env).bits.toNat +
        BitVec.ofNat w.bitWidth delta := by
  unfold symBvLinDiffConst at hCheck
  cases hla : a.toBvLin? w with
  | none => rw [hla] at hCheck; cases hCheck
  | some ea =>
    cases hlb : b.toBvLin? w with
    | none => rw [hla, hlb] at hCheck; cases hCheck
    | some eb =>
      rw [hla, hlb] at hCheck
      have hDiff := bvLin_diffConst_mod_of_boolCertCut (toBvLinEnv w env) ea eb
        delta (BoolCertCut.seal bvLinCheckDiffConstMod
          (bitWidthComp w, ea, eb, delta) hCheck)
      have hEa := symScalar_toBvLin?_sound w env a ea ha hla
      have hEb := symScalar_toBvLin?_sound w env b eb hb hlb
      rw [hEa, hEb, ← bitWidthComp_eq_bitWidth w, bv_ofNat_toNat, bv_ofNat_toNat]
      exact hDiff

/-! ### Symbolic Booleans and Values -/

/-- Symbolic boolean expression over `SymScalar` comparisons and boolean
connectives. -/
inductive SymBool where
  | lit (b : Bool)
  | var (id : Nat)
  | not (a : SymBool)
  | bin (op : BinOp) (lhs rhs : SymBool)
  | cmp (op : BinOp) (lhs rhs : SymScalar)

/-- Decidable static well-formedness of `SymBool`. -/
@[expose] noncomputable def SymBool.wf : SymBool → Bool
  | .lit _ => true
  | .var _ => true
  | .not a => a.wf
  | .bin op l r =>
    l.wf && r.wf &&
      (match op with
       | .eq | .ne | .lt | .le | .gt | .ge | .bitAnd | .bitOr | .bitXor => true
       | _ => false)
  | .cmp op l r =>
    l.wf && r.wf &&
      intWidthBeqComp l.width r.width &&
      boolBeqComp l.signed r.signed &&
      (match op with
       | .eq | .ne | .lt | .le | .gt | .ge => true
       | _ => false)

/-- Computable evaluation of `SymBool` under `env : SymEnv`. -/
@[expose] noncomputable def SymBool.eval (env : SymEnv) : SymBool → Bool
  | .lit b => b
  | .var id => match env id with | .bool b => b | _ => false
  | .not a => !(a.eval env)
  | .bin op l r =>
    match evalBinOpComp op (.bool (l.eval env)) (.bool (r.eval env)) with
    | .ok (.bool b) => b
    | _ => false
  | .cmp op l r =>
    match evalBinOpComp op (.scalar (l.eval env)) (.scalar (r.eval env)) with
    | .ok (.bool b) => b
    | _ => false

namespace Internal
theorem evalBinOpComp_bool_total (op : BinOp) (l r : Bool)
    (hOp : (match op with
      | .eq | .ne | .lt | .le | .gt | .ge | .bitAnd | .bitOr | .bitXor => true
      | _ => false) = true) :
    ∃ b : Bool, evalBinOpComp op (.bool l) (.bool r) = .ok (.bool b) := by
  rw [evalBinOpComp_eq]
  cases op with
  | eq => exact ⟨l == r, rfl⟩
  | ne => exact ⟨l != r, rfl⟩
  | lt => exact ⟨!l && r, rfl⟩
  | le => exact ⟨!l || r, rfl⟩
  | gt => exact ⟨l && !r, rfl⟩
  | ge => exact ⟨l || !r, rfl⟩
  | bitAnd => exact ⟨l && r, rfl⟩
  | bitOr => exact ⟨l || r, rfl⟩
  | bitXor => exact ⟨bne l r, rfl⟩
  | add | sub | mul | div | rem | addUnchecked | subUnchecked | mulUnchecked
  | addWithOverflow | subWithOverflow | mulWithOverflow
  | shl | shr | shlUnchecked | shrUnchecked | cmp | offset =>
    cases hOp

theorem evalBinOpComp_cmp_total (op : BinOp) (l r : ScalarVal)
    (hW : l.width = r.width) (hS : l.signed = r.signed)
    (hOp : (match op with
      | .eq | .ne | .lt | .le | .gt | .ge => true
      | _ => false) = true) :
    ∃ b : Bool, evalBinOpComp op (.scalar l) (.scalar r) = .ok (.bool b) := by
  rw [evalBinOpComp_eq]
  dsimp only [evalBinOp]
  have hNotShift : op.isShift = false := by
    cases op <;> first | rfl | (cases hOp)
  have hMatch :
      (!(IntWidth.beq l.width r.width && (l.signed == r.signed))) = false := by
    rw [hW, hS]
    cases r.width <;> cases r.signed <;> rfl
  rw [hNotShift, hMatch]
  cases op with
  | eq => exact ⟨_, rfl⟩
  | ne => exact ⟨_, rfl⟩
  | lt => exact ⟨_, rfl⟩
  | le => exact ⟨_, rfl⟩
  | gt => exact ⟨_, rfl⟩
  | ge => exact ⟨_, rfl⟩
  | add | sub | mul | div | rem | addUnchecked | subUnchecked | mulUnchecked
  | addWithOverflow | subWithOverflow | mulWithOverflow
  | shl | shr | shlUnchecked | shrUnchecked
  | bitAnd | bitOr | bitXor | cmp | offset =>
    cases hOp

theorem evalBinOp_cmp_eq_ne (op : BinOp) (hOp : op = .eq ∨ op = .ne)
    (l r : ScalarVal) (hw : l.width = r.width) (hs : l.signed = r.signed) :
    evalBinOp op (.scalar l) (.scalar r) =
      .ok (.bool (match op with
                  | .eq => decodeScalar l == decodeScalar r
                  | _ => decodeScalar l != decodeScalar r)) := by
  dsimp only [evalBinOp]
  have hNotShift : op.isShift = false := by
    cases hOp with | inl h => subst h; rfl | inr h => subst h; rfl
  have hMatch :
      (!(IntWidth.beq l.width r.width && (l.signed == r.signed))) = false := by
    rw [hw, hs]; cases r.width <;> cases r.signed <;> rfl
  rw [hNotShift, hMatch]
  cases hOp with | inl h => subst h; rfl | inr h => subst h; rfl
end Internal
open Internal


/-- Helper normalizing boolean `evalBinOpComp` results into `SymBool`. -/
@[expose] noncomputable def symBoolOfBinOpResult (op : BinOp) (bl br : Bool) :
    Except FaultKind Val → SymBool
  | .ok (.bool b) => .lit b
  | _ => .bin op (.lit bl) (.lit br)

/-- Binary boolean simplification step for `SymBool.simplify`. -/
@[expose] noncomputable def symBoolSimplifyBin (op : BinOp) (sl sr : SymBool) : SymBool :=
  match op, sl, sr with
  | .bitAnd, .lit false, _ | .bitAnd, _, .lit false => .lit false
  | .bitAnd, .lit true, x | .bitAnd, x, .lit true => x
  | .bitOr, .lit true, _ | .bitOr, _, .lit true => .lit true
  | .bitOr, .lit false, x | .bitOr, x, .lit false => x
  | _, .lit bl, .lit br =>
    symBoolOfBinOpResult op bl br (evalBinOpComp op (.bool bl) (.bool br))
  | _, _, _ => .bin op sl sr

private theorem symBoolOfBinOpResult_wf (op : BinOp) (bl br : Bool)
    (r : Except FaultKind Val)
    (hBase : (SymBool.bin op (.lit bl) (.lit br)).wf = true) :
    (symBoolOfBinOpResult op bl br r).wf = true := by
  cases r with
  | error _ => exact hBase
  | ok v => cases v <;> first | rfl | exact hBase

/-- Algebraic and `BvLin`-backed simplification of `SymBool`. -/
@[expose] noncomputable def SymBool.simplify : SymBool → SymBool
  | .lit b => .lit b
  | .var id => .var id
  | .not a =>
    match a.simplify with
    | .lit b => .lit (!b)
    | .not x => x
    | s => .not s
  | .bin op l r => symBoolSimplifyBin op l.simplify r.simplify
  | .cmp op l r =>
    if intWidthBeqComp l.width r.width && boolBeqComp l.signed r.signed &&
        l.wf && r.wf then
      match op with
      | .eq =>
        if symBvLinEq l.width l r then .lit true
        else if symBvLinNe l.width l r then .lit false
        else .cmp .eq l r
      | .ne =>
        if symBvLinNe l.width l r then .lit true
        else if symBvLinEq l.width l r then .lit false
        else .cmp .ne l r
      | _ => .cmp op l r
    else .cmp op l r

private theorem symBool_simplify_bin_wf (op : BinOp)
    (sl sr : SymBool) (hsl : sl.wf = true) (hsr : sr.wf = true)
    (hOp : (match op with
      | .eq | .ne | .lt | .le | .gt | .ge | .bitAnd | .bitOr | .bitXor => true
      | _ => false) = true) :
    (symBoolSimplifyBin op sl sr).wf = true := by
  have hBase : (SymBool.bin op sl sr).wf = true :=
    (Bool.and_eq_true _ _).mpr ⟨(Bool.and_eq_true _ _).mpr ⟨hsl, hsr⟩, hOp⟩
  dsimp only [symBoolSimplifyBin]
  cases op with
  | add | sub | mul | div | rem | addUnchecked | subUnchecked | mulUnchecked
  | addWithOverflow | subWithOverflow | mulWithOverflow | shl | shr
  | shlUnchecked | shrUnchecked | cmp | offset =>
    cases hOp
  | eq | ne | lt | le | gt | ge =>
    cases sl with
    | lit bl =>
      cases sr with
      | lit br =>
        dsimp only
        exact symBoolOfBinOpResult_wf _ bl br _ hBase
      | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase
    | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase
  | bitAnd =>
    cases sl with
    | lit bl =>
      cases bl with
      | false => rfl
      | true =>
        cases sr with
        | lit br => cases br <;> rfl
        | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hsr
    | var _ | not _ | bin _ _ _ | cmp _ _ _ =>
      cases sr with
      | lit br => cases br <;> first | rfl | exact hsl
      | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase
  | bitOr =>
    cases sl with
    | lit bl =>
      cases bl with
      | true => rfl
      | false =>
        cases sr with
        | lit br => cases br <;> rfl
        | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hsr
    | var _ | not _ | bin _ _ _ | cmp _ _ _ =>
      cases sr with
      | lit br => cases br <;> first | rfl | exact hsl
      | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase
  | bitXor =>
    cases sl with
    | lit bl =>
      cases sr with
      | lit br =>
        dsimp only
        exact symBoolOfBinOpResult_wf .bitXor bl br _ hBase
      | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase
    | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase

theorem symBool_simplify_wf :
    ∀ (b : SymBool), b.wf = true → b.simplify.wf = true
  | .lit _, h => h
  | .var _, h => h
  | .not a, hWf => by
    have ha := symBool_simplify_wf a hWf
    dsimp only [SymBool.simplify]
    cases hs : a.simplify with
    | lit b => rfl
    | not x => rw [hs] at ha; exact ha
    | var _ | bin _ _ _ | cmp _ _ _ => rw [hs] at ha; exact ha
  | .bin op l r, hWf => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    have h2 := (Bool.and_eq_true _ _).mp h1.1
    exact symBool_simplify_bin_wf op l.simplify r.simplify
      (symBool_simplify_wf l h2.1) (symBool_simplify_wf r h2.2) h1.2
  | .cmp op l r, hWf => by
    dsimp only [SymBool.simplify]
    cases hOk : intWidthBeqComp l.width r.width &&
        boolBeqComp l.signed r.signed && l.wf && r.wf with
    | false => exact hWf
    | true =>
      cases op with
      | eq =>
        cases symBvLinEq l.width l r with
        | true => rfl
        | false =>
          cases symBvLinNe l.width l r <;> first | rfl | exact hWf
      | ne =>
        cases symBvLinNe l.width l r with
        | true => rfl
        | false =>
          cases symBvLinEq l.width l r <;> first | rfl | exact hWf
      | lt | le | gt | ge | add | sub | mul | div | rem
      | addUnchecked | subUnchecked | mulUnchecked
      | addWithOverflow | subWithOverflow | mulWithOverflow
      | shl | shr | shlUnchecked | shrUnchecked
      | bitAnd | bitOr | bitXor | cmp | offset => exact hWf

private theorem eval_symBool_bin (env : SymEnv) (op : BinOp) (l r : SymBool) :
    (SymBool.bin op l r).eval env =
      match evalBinOpComp op (.bool (l.eval env)) (.bool (r.eval env)) with
      | .ok (.bool b) => b
      | _ => false := by
  dsimp only [SymBool.eval]
  rw [evalBinOpComp_eq]
  rfl

private theorem eval_symBool_bin_lits (env : SymEnv) (op : BinOp)
    (bl br : Bool) :
    (SymBool.bin op (.lit bl) (.lit br)).eval env =
      match evalBinOpComp op (.bool bl) (.bool br) with
      | .ok (.bool b) => b
      | _ => false :=
  eval_symBool_bin env op (.lit bl) (.lit br)

private theorem symBoolOfBinOpResult_eval (env : SymEnv) (op : BinOp)
    (bl br : Bool) (r : Except FaultKind Val)
    (hR : evalBinOpComp op (.bool bl) (.bool br) = r) :
    (symBoolOfBinOpResult op bl br r).eval env =
      (SymBool.bin op (.lit bl) (.lit br)).eval env := by
  cases r with
  | error _ => rfl
  | ok v =>
    cases v with
    | bool b =>
      dsimp only [symBoolOfBinOpResult]
      rw [eval_symBool_bin_lits, hR]
      rfl
    | ptr _ | slicePtr _ _ | scalar _ | char _ | ordering _ | unit | enumVal _ _
    | tuple _ | array _ | bytes _ | rangeTo _ | rangeFrom _ | optionVal _
    | range _ _ | boxPtr _ _ | vec _ _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
      rfl

private theorem symBool_simplify_bin_eval (env : SymEnv) (op : BinOp)
    (l r sl sr : SymBool) (hl : sl.eval env = l.eval env)
    (hr : sr.eval env = r.eval env)
    (hOp : (match op with
      | .eq | .ne | .lt | .le | .gt | .ge | .bitAnd | .bitOr | .bitXor => true
      | _ => false) = true) :
    (symBoolSimplifyBin op sl sr).eval env = (SymBool.bin op l r).eval env := by
  have hBase : (SymBool.bin op sl sr).eval env = (SymBool.bin op l r).eval env := by
    dsimp only [SymBool.eval]
    rw [hl, hr]
  dsimp only [symBoolSimplifyBin]
  cases op with
  | add | sub | mul | div | rem | addUnchecked | subUnchecked | mulUnchecked
  | addWithOverflow | subWithOverflow | mulWithOverflow | shl | shr
  | shlUnchecked | shrUnchecked | cmp | offset =>
    cases hOp
  | bitAnd =>
    cases sl with
    | lit bl =>
      cases bl with
      | false =>
        dsimp only [SymBool.eval] at hl
        dsimp only [SymBool.eval]
        rw [← hl, evalBinOpComp_eq]
        rfl
      | true =>
        cases sr with
        | lit br =>
          cases br <;>
            (dsimp only [SymBool.eval] at hl hr; dsimp only [SymBool.eval];
             rw [← hl, ← hr, evalBinOpComp_eq]; rfl)
        | var _ | not _ | bin _ _ _ | cmp _ _ _ =>
          rw [hr, eval_symBool_bin]
          dsimp only [SymBool.eval] at hl
          rw [← hl]
          cases r.eval env <;> rfl
    | var _ | not _ | bin _ _ _ | cmp _ _ _ =>
      cases sr with
      | lit br =>
        cases br with
        | false =>
          dsimp only [SymBool.eval] at hr
          dsimp only [SymBool.eval]
          rw [← hr, evalBinOpComp_eq]
          cases l.eval env <;> rfl
        | true =>
          rw [hl, eval_symBool_bin]
          dsimp only [SymBool.eval] at hr
          rw [← hr]
          cases l.eval env <;> rfl
      | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase
  | bitOr =>
    cases sl with
    | lit bl =>
      cases bl with
      | true =>
        dsimp only [SymBool.eval] at hl
        dsimp only [SymBool.eval]
        rw [← hl, evalBinOpComp_eq]
        rfl
      | false =>
        cases sr with
        | lit br =>
          cases br <;>
            (dsimp only [SymBool.eval] at hl hr; dsimp only [SymBool.eval];
             rw [← hl, ← hr, evalBinOpComp_eq]; rfl)
        | var _ | not _ | bin _ _ _ | cmp _ _ _ =>
          rw [hr, eval_symBool_bin]
          dsimp only [SymBool.eval] at hl
          rw [← hl]
          cases r.eval env <;> rfl
    | var _ | not _ | bin _ _ _ | cmp _ _ _ =>
      cases sr with
      | lit br =>
        cases br with
        | true =>
          dsimp only [SymBool.eval] at hr
          dsimp only [SymBool.eval]
          rw [← hr, evalBinOpComp_eq]
          cases l.eval env <;> rfl
        | false =>
          rw [hl, eval_symBool_bin]
          dsimp only [SymBool.eval] at hr
          rw [← hr]
          cases l.eval env <;> rfl
      | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase
  | eq | ne | lt | le | gt | ge | bitXor =>
    cases sl with
    | lit bl =>
      cases sr with
      | lit br =>
        dsimp only
        rw [← hBase]
        exact symBoolOfBinOpResult_eval env _ bl br _ rfl
      | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase
    | var _ | not _ | bin _ _ _ | cmp _ _ _ => exact hBase

theorem symBool_simplify_eval (env : SymEnv) :
    ∀ (b : SymBool), b.wf = true → b.simplify.eval env = b.eval env
  | .lit _, _ => rfl
  | .var _, _ => rfl
  | .not a, hWf => by
    have ih := symBool_simplify_eval env a hWf
    dsimp only [SymBool.simplify]
    cases hs : a.simplify with
    | lit b =>
      dsimp only [SymBool.eval]
      rw [← ih, hs]
      rfl
    | not x =>
      dsimp only [SymBool.eval]
      rw [← ih, hs]
      dsimp only [SymBool.eval]
      cases x.eval env <;> rfl
    | var _ | bin _ _ _ | cmp _ _ _ =>
      dsimp only [SymBool.eval]
      rw [← ih, hs]
      rfl
  | .bin op l r, hWf => by
    have h1 := (Bool.and_eq_true _ _).mp hWf
    have h2 := (Bool.and_eq_true _ _).mp h1.1
    exact symBool_simplify_bin_eval env op l r l.simplify r.simplify
      (symBool_simplify_eval env l h2.1) (symBool_simplify_eval env r h2.2) h1.2
  | .cmp op l r, _ => by
    dsimp only [SymBool.simplify]
    cases hOk : intWidthBeqComp l.width r.width &&
        boolBeqComp l.signed r.signed && l.wf && r.wf with
    | false => rfl
    | true =>
      have ha1 := (Bool.and_eq_true _ _).mp hOk
      have ha2 := (Bool.and_eq_true _ _).mp ha1.1
      have ha3 := (Bool.and_eq_true _ _).mp ha2.1
      have hW : l.width = r.width := by
        rw [intWidthBeqComp_eq] at ha3
        exact IntWidth.beq_iff.mp ha3.1
      have hS : l.signed = r.signed := by
        rw [boolBeqComp_eq] at ha3
        exact beq_iff_eq.mp ha3.2
      have hMl := symScalar_eval_meta env l ha2.2
      have hMr := symScalar_eval_meta env r ha1.2
      have hWlr : (l.eval env).width = (r.eval env).width :=
        hMl.1.trans (hW.trans hMr.1.symm)
      have hSlr : (l.eval env).signed = (r.eval env).signed :=
        hMl.2.1.trans (hS.trans hMr.2.1.symm)
      have hMatch :
          (!(IntWidth.beq (l.eval env).width (r.eval env).width &&
            ((l.eval env).signed == (r.eval env).signed))) = false := by
        rw [hWlr, hSlr]
        cases (r.eval env).width <;> cases (r.eval env).signed <;> rfl
      cases op with
      | eq =>
        dsimp only
        cases hEqB : symBvLinEq l.width l r with
        | true =>
          have hEq := symBvLinEq_sound ha2.2 ha1.2 rfl hW.symm hS hEqB env
          dsimp only [SymBool.eval]
          rw [evalBinOpComp_eq,
            evalBinOp_cmp_eq_ne .eq (Or.inl rfl) (l.eval env) (r.eval env) hWlr hSlr]
          dsimp only
          rw [hEq]
          exact (int_beq_self_eq_true (decodeScalar (r.eval env))).symm
        | false =>
          cases hNeB : symBvLinNe l.width l r with
          | false => rfl
          | true =>
            have hNe := symBvLinNe_sound ha2.2 ha1.2 hNeB env
            dsimp only [SymBool.eval]
            rw [evalBinOpComp_eq,
              evalBinOp_cmp_eq_ne .eq (Or.inl rfl) (l.eval env) (r.eval env) hWlr hSlr]
            dsimp only
            cases hDec : decodeScalar (l.eval env) == decodeScalar (r.eval env) with
            | false => rfl
            | true =>
              have hDecEq : decodeScalar (l.eval env) = decodeScalar (r.eval env) :=
                int_beq_iff_eq.mp hDec
              have hBvDec : BitVec.ofNat l.width.bitWidth (l.eval env).bits.toNat =
                  BitVec.ofNat l.width.bitWidth (r.eval env).bits.toNat := by
                have hDl := bvOfInt_decodeScalar (l.eval env)
                have hDr := bvOfInt_decodeScalar (r.eval env)
                rw [hMl.1] at hDl
                rw [hMr.1, ← hW] at hDr
                rw [← hDl, ← hDr, hDecEq]
              exact False.elim (hNe (scalarVal_bits_eq_of_bvOfNat_eq hMl.1
                (hMr.1.trans hW.symm) hSlr hMl.2.2 hMr.2.2 hBvDec))
      | ne =>
        dsimp only
        cases hNeB : symBvLinNe l.width l r with
        | true =>
          have hNe := symBvLinNe_sound ha2.2 ha1.2 hNeB env
          dsimp only [SymBool.eval]
          rw [evalBinOpComp_eq,
            evalBinOp_cmp_eq_ne .ne (Or.inr rfl) (l.eval env) (r.eval env) hWlr hSlr]
          dsimp only
          cases hDec : decodeScalar (l.eval env) != decodeScalar (r.eval env) with
          | true => rfl
          | false =>
            have hDecEq : decodeScalar (l.eval env) = decodeScalar (r.eval env) := by
              cases hb : decodeScalar (l.eval env) == decodeScalar (r.eval env) with
              | true => exact int_beq_iff_eq.mp hb
              | false =>
                have hN : (decodeScalar (l.eval env) !=
                    decodeScalar (r.eval env)) = true := by
                  change (!(decodeScalar (l.eval env) ==
                    decodeScalar (r.eval env))) = true
                  rw [hb]
                  rfl
                rw [hN] at hDec
                cases hDec
            have hBvDec : BitVec.ofNat l.width.bitWidth (l.eval env).bits.toNat =
                BitVec.ofNat l.width.bitWidth (r.eval env).bits.toNat := by
              have hDl := bvOfInt_decodeScalar (l.eval env)
              have hDr := bvOfInt_decodeScalar (r.eval env)
              rw [hMl.1] at hDl
              rw [hMr.1, ← hW] at hDr
              rw [← hDl, ← hDr, hDecEq]
            exact False.elim (hNe (scalarVal_bits_eq_of_bvOfNat_eq hMl.1
              (hMr.1.trans hW.symm) hSlr hMl.2.2 hMr.2.2 hBvDec))
        | false =>
          cases hEqB : symBvLinEq l.width l r with
          | false => rfl
          | true =>
            have hEq := symBvLinEq_sound ha2.2 ha1.2 rfl hW.symm hS hEqB env
            dsimp only [SymBool.eval]
            rw [evalBinOpComp_eq,
              evalBinOp_cmp_eq_ne .ne (Or.inr rfl) (l.eval env) (r.eval env) hWlr hSlr]
            dsimp only
            rw [hEq]
            exact (int_bne_self_eq_false (decodeScalar (r.eval env))).symm
      | lt | le | gt | ge | add | sub | mul | div | rem
      | addUnchecked | subUnchecked | mulUnchecked
      | addWithOverflow | subWithOverflow | mulWithOverflow
      | shl | shr | shlUnchecked | shrUnchecked
      | bitAnd | bitOr | bitXor | cmp | offset => rfl

/-- Symbolic MIR value: concrete `Val`, symbolic `SymScalar`, symbolic
`SymBool`, or symbolic pair (such as overflow-checked arithmetic pairs). -/
inductive SymVal where
  | conc (v : Val)
  | scalar (s : SymScalar)
  | bool (b : SymBool)
  | pair (fst snd : SymVal)

/-- Computes the MIR type of a well-formed `SymVal`, or `none` if ill-formed. -/
@[expose] noncomputable def SymVal.ty? : SymVal → Option MirTy
  | .conc v => valTy?Comp v
  | .scalar s => if s.wf then some (.int s.width s.signed) else none
  | .bool b => if b.wf then some .bool else none
  | .pair (.scalar s) (.bool b) =>
    if s.wf && b.wf then some (.tuple [.int s.width s.signed, .bool]) else none
  | .pair _ _ => none

/-- Decidable well-formedness of `SymVal` (equivalent to `ty?.isSome`). -/
@[expose] noncomputable def SymVal.wf (v : SymVal) : Bool := v.ty?.isSome

/-- Computable evaluation of `SymVal` under `env : SymEnv`. -/
@[expose] noncomputable def SymVal.eval (env : SymEnv) : SymVal → Val
  | .conc v => v
  | .scalar s => .scalar (s.eval env)
  | .bool b => .bool (b.eval env)
  | .pair a b => .tuple [a.eval env, b.eval env]

/-- Soundness of `SymVal.ty?`: well-typed symbolic values evaluate to values
with the exact same `Val.ty?`. -/
theorem symVal_eval_ty? (env : SymEnv) :
    ∀ (v : SymVal) (ty : MirTy), v.ty? = some ty → (v.eval env).ty? = some ty
  | .conc x, ty, h => by
    dsimp only [SymVal.ty?] at h
    rw [valTy?Comp_eq] at h
    exact h
  | .scalar s, ty, h => by
    dsimp only [SymVal.ty?] at h
    cases hWf : s.wf with
    | false => rw [hWf] at h; cases h
    | true =>
      rw [bool_ite_true hWf] at h
      cases h
      have hM := symScalar_eval_meta env s hWf
      dsimp only [SymVal.eval, Val.ty?]
      rw [hM.2.2, hM.1, hM.2.1, ite_prop_true (rfl : true = true)]
  | .bool b, ty, h => by
    dsimp only [SymVal.ty?] at h
    cases hWf : b.wf with
    | false => rw [hWf] at h; cases h
    | true => rw [bool_ite_true hWf] at h; cases h; rfl
  | .pair a b, ty, h => by
    cases a with
    | conc _ | bool _ | pair _ _ => cases h
    | scalar s =>
      cases b with
      | conc _ | scalar _ | pair _ _ => cases h
      | bool bb =>
        dsimp only [SymVal.ty?] at h
        cases hWf : s.wf && bb.wf with
        | false => rw [hWf] at h; cases h
        | true =>
          rw [bool_ite_true hWf] at h
          cases h
          have hAnd := (Bool.and_eq_true _ _).mp hWf
          have hM := symScalar_eval_meta env s hAnd.1
          dsimp only [SymVal.eval, Val.ty?]
          rw [hM.2.2, hM.1, hM.2.1, ite_prop_true (rfl : true = true)]

/-- Static symbolic type check against `dstTy` (`none` if type depth exceeds
`16`). -/
@[expose] noncomputable def symValCheckTy (v : SymVal) (dstTy : MirTy) : Bool :=
  match v.ty? with
  | some vTy =>
    match mirTyEqExact 16 vTy dstTy with
    | some b => b
    | none => false
  | none => false

/-- Any `SymVal` passing `symValCheckTy` evaluates to a `Val` passing
`checkVal _ dstTy = true` for every `env`. -/
theorem checkVal_of_symValCheckTy {v : SymVal} {dstTy : MirTy}
    (h : symValCheckTy v dstTy = true) (env : SymEnv) :
    checkVal (v.eval env) dstTy = true := by
  unfold symValCheckTy at h
  cases hTy : v.ty? with
  | none => rw [hTy] at h; cases h
  | some vTy =>
    rw [hTy] at h
    dsimp only at h
    cases hEq : mirTyEqExact 16 vTy dstTy with
    | none => rw [hEq] at h; cases h
    | some b =>
      rw [hEq] at h
      dsimp only at h
      cases b with
      | false => cases h
      | true =>
        unfold checkVal
        rw [symVal_eval_ty? env v vTy hTy]
        exact (mirTyEqExact_eq 16 vTy dstTy true hEq).symm

/-- Extract a well-formed `SymScalar` when `v` represents a scalar. -/
@[expose] noncomputable def SymVal.asScalar? : SymVal → Option SymScalar
  | .scalar s => if s.wf then some s else none
  | .conc (.scalar sv) =>
    if bv128BeqComp (truncateBitsComp sv.width sv.bits) sv.bits then
      some (.lit sv)
    else none
  | _ => none

/-- Soundness of `SymVal.asScalar?`. -/
theorem symVal_asScalar?_sound {v : SymVal} {s : SymScalar}
    (h : v.asScalar? = some s) (env : SymEnv) :
    s.wf = true ∧ v.eval env = .scalar (s.eval env) := by
  cases v with
  | bool _ | pair _ _ => cases h
  | scalar s0 =>
    dsimp only [SymVal.asScalar?] at h
    cases hWf : s0.wf with
    | false => rw [hWf] at h; cases h
    | true => rw [hWf] at h; cases h; exact ⟨hWf, rfl⟩
  | conc c =>
    cases c with
    | ptr _ | slicePtr _ _ | bool _ | char _ | ordering _ | unit | enumVal _ _
    | tuple _ | array _ | bytes _ | rangeTo _ | rangeFrom _ | optionVal _
    | range _ _ | boxPtr _ _ | vec _ _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
      cases h
    | scalar sv =>
      dsimp only [SymVal.asScalar?] at h
      cases hWf : bv128BeqComp (truncateBitsComp sv.width sv.bits) sv.bits with
      | false => rw [hWf] at h; cases h
      | true =>
        rw [hWf] at h
        cases h
        have hLitWf : (SymScalar.lit sv).wf = true := hWf
        exact ⟨hLitWf, (congrArg Val.scalar (symScalar_lit_eval hLitWf)).symm⟩

/-- Extract a well-formed `SymBool` when `v` represents a boolean. -/
@[expose] noncomputable def SymVal.asBool? : SymVal → Option SymBool
  | .bool b => if b.wf then some b else none
  | .conc (.bool b) => some (.lit b)
  | _ => none

/-- Soundness of `SymVal.asBool?`. -/
theorem symVal_asBool?_sound {v : SymVal} {b : SymBool}
    (h : v.asBool? = some b) (env : SymEnv) :
    b.wf = true ∧ v.eval env = .bool (b.eval env) := by
  cases v with
  | scalar _ | pair _ _ => cases h
  | bool b0 =>
    dsimp only [SymVal.asBool?] at h
    cases hWf : b0.wf with
    | false => rw [hWf] at h; cases h
    | true => rw [hWf] at h; cases h; exact ⟨hWf, rfl⟩
  | conc c =>
    cases c with
    | ptr _ | slicePtr _ _ | scalar _ | char _ | ordering _ | unit | enumVal _ _
    | tuple _ | array _ | bytes _ | rangeTo _ | rangeFrom _ | optionVal _
    | range _ _ | boxPtr _ _ | vec _ _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
      cases h
    | bool b0 =>
      dsimp only [SymVal.asBool?] at h
      cases h
      exact ⟨rfl, rfl⟩

end Anneal.MirSymExec

end
