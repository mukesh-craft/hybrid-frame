-- Copyright 2026 The Fuchsia Authors
--
-- Licensed under a BSD-style license <LICENSE-BSD>, Apache License, Version 2.0
-- <LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0>, or the MIT
-- license <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your option.
-- This file may not be copied, modified, or distributed except according to
-- those terms.

module
prelude
public import Init.NotationExtra
public import Init.Data.BitVec.BasicAux
public import Init.Data.Int.Basic
public import Init.Data.Nat.Div.Basic
public import Init.Data.Nat.Bitwise.Basic
public import Init.Control.Except
public import Trusted
public import Trusted.MirAst
public import Trusted.MirSemantics
public import Anneal.NatBitwise
public import Anneal.MirWp.Core

public section

namespace Anneal.MirWp

open Trusted.MirAst Trusted.MirSemantics

/-! ## Width-Parametric `IntWidth`, `BitVec`, and `truncateScalar` Adequacy -/

/-- Extensionality of `BitVec n` via `.toNat`. -/
theorem bitVec_eq_of_toNat_eq {n : Nat} {a b : BitVec n}
    (h : a.toNat = b.toNat) : a = b := by
  cases a with
  | ofFin fa =>
    cases b with
    | ofFin fb =>
      exact congrArg BitVec.ofFin (Fin.eq_of_val_eq h)

/-- Unsigned modulus $2^{\text{bitWidth}}$ for proof-side wrapping and range
lemmas. Defined directly in `theory/` rather than `Trusted.MirAst` so the
trusted specification stays free of proof-only arithmetic helpers. -/
@[expose] def intWidthModulus : IntWidth → Nat
  | .i8 => Nat.pow 2 8
  | .i16 => Nat.pow 2 16
  | .i32 => Nat.pow 2 32
  | .i64 | .isize => Nat.pow 2 64
  | .i128 => Nat.pow 2 128

/-- Every `IntWidth` has a strictly positive unsigned modulus $2^{\text{bits}}$.
-/
theorem intWidth_modulus_pos (w : IntWidth) : 0 < intWidthModulus w := by
  cases w <;> decide

/-- Exact arithmetic characterization of `truncateBits` across all six
`IntWidth` variants (`.i8`, `.i16`, `.i32`, `.i64`, `.i128`, `.isize`). -/
theorem toNat_truncateBits (w : IntWidth) (x : BitVec 128) :
    (truncateBits w x).toNat = Nat.mod x.toNat (intWidthModulus w) := by
  cases w
  · exact Nat.mod_eq_of_lt
      (Nat.lt_of_lt_of_le (bvExtractLsb 7 0 x).isLt (by decide))
  · exact Nat.mod_eq_of_lt
      (Nat.lt_of_lt_of_le (bvExtractLsb 15 0 x).isLt (by decide))
  · exact Nat.mod_eq_of_lt
      (Nat.lt_of_lt_of_le (bvExtractLsb 31 0 x).isLt (by decide))
  · exact Nat.mod_eq_of_lt
      (Nat.lt_of_lt_of_le (bvExtractLsb 63 0 x).isLt (by decide))
  · exact Nat.mod_eq_of_lt (bvExtractLsb 127 0 x).isLt
  · exact Nat.mod_eq_of_lt
      (Nat.lt_of_lt_of_le (bvExtractLsb 63 0 x).isLt (by decide))

/-- Width-parametric idempotence of `truncateBits` across all `IntWidth`s. -/
theorem truncateBits_idem (w : IntWidth) (x : BitVec 128) :
    truncateBits w (truncateBits w x) = truncateBits w x := by
  apply bitVec_eq_of_toNat_eq
  rw [toNat_truncateBits, toNat_truncateBits]
  exact Nat.mod_eq_of_lt (Nat.mod_lt x.toNat (intWidth_modulus_pos w))

/-- `.i64` specialization of `truncateBits_idem` for 64-bit scalar proofs. -/
theorem truncateBits_i64_idem (x : BitVec 128) :
    truncateBits .i64 (truncateBits .i64 x) = truncateBits .i64 x :=
  truncateBits_idem .i64 x

/-- Any `BitVec 128` bounded by `intWidthModulus w` is fixed by
`truncateBits w`. -/
theorem truncateBits_of_toNat_lt {w : IntWidth} {x : BitVec 128}
    (h : x.toNat < intWidthModulus w) :
    truncateBits w x = x := by
  apply bitVec_eq_of_toNat_eq
  rw [toNat_truncateBits]
  exact Nat.mod_eq_of_lt h

/-- Every scalar payload produced by `truncateBits w` satisfies `ScalarVal.wf`.
-/
theorem scalarWf_truncateBits (w : IntWidth) (s : Bool) (x : BitVec 128) :
    ScalarVal.wf ⟨w, s, truncateBits w x⟩ = true := by
  unfold ScalarVal.wf
  dsimp only
  rw [truncateBits_idem]
  exact beq_self_eq_true (truncateBits w x)

/-- Simplify a propositional `if-then-else` when the condition holds. -/
theorem ite_prop_true {α : Type} {P : Prop} {inst : Decidable P}
    {t e : α} (h : P) : (@ite α P inst t e) = t := by
  cases inst with
  | isTrue _ => rfl
  | isFalse hn => exact False.elim (hn h)

/-- Simplify a propositional `if-then-else` when the condition is refuted. -/
theorem ite_prop_false {α : Type} {P : Prop} {inst : Decidable P}
    {t e : α} (h : ¬ P) : (@ite α P inst t e) = e := by
  cases inst with
  | isTrue hp => exact False.elim (h hp)
  | isFalse _ => rfl

/-- Simplify a boolean `if-then-else` when the condition is `true`. -/
theorem ite_bool_true {α : Type} {b : Bool} {t e : α}
    (hb : b = true) : (if b then t else e) = t := by
  subst hb
  rfl

/-- Simplify a boolean `if-then-else` when the condition is `false`. -/
theorem ite_bool_false {α : Type} {b : Bool} {t e : α}
    (hb : b = false) : (if b then t else e) = e := by
  subst hb
  rfl

/-- Every 128-bit bitvector decodes via `bvToInt` strictly within the signed
`i128` range `[-2^127, 2^127)`, refuting the `.unsupported` range guard in
`truncateScalar`. -/
theorem bvToInt_in_i128_range (x : BitVec 128) :
    (decide (bvToInt x < Neg.neg (HPow.hPow (2 : Int) 127)) ||
      decide (bvToInt x ≥ HPow.hPow (2 : Int) 127)) = false := by
  unfold bvToInt
  have hPow128 : Nat.pow 2 128 = 2 * Nat.pow 2 127 := by decide
  have hHalf128 : Nat.pow 2 128 = Nat.pow 2 127 + Nat.pow 2 127 := by decide
  have hInt127 : HPow.hPow (2 : Int) 127 = Int.ofNat (Nat.pow 2 127) := by
    decide
  have hNeg127 : Neg.neg (Int.ofNat (Nat.pow 2 127)) =
      Int.negSucc (Nat.pow 2 127 - 1) := by decide
  rw [hInt127, hNeg127]
  cases Nat.lt_or_ge (2 * x.toNat) (Nat.pow 2 128) with
  | inl hCmp =>
    rw [ite_prop_true hCmp]
    have hLt2 : 2 * x.toNat < 2 * Nat.pow 2 127 := by
      rw [← hPow128]
      exact hCmp
    have hLt : x.toNat < Nat.pow 2 127 := by
      cases Nat.lt_or_ge x.toNat (Nat.pow 2 127) with
      | inl h => exact h
      | inr hGe =>
        have hGe2 : 2 * Nat.pow 2 127 ≤ 2 * x.toNat :=
          Nat.mul_le_mul_left 2 hGe
        exact False.elim (Nat.not_le_of_gt hLt2 hGe2)
    have hNotNeg :
        ¬ (Int.ofNat x.toNat < Int.negSucc (Nat.pow 2 127 - 1)) :=
      fun h => nomatch h
    have hNotGe : ¬ (Int.ofNat x.toNat ≥ Int.ofNat (Nat.pow 2 127)) := by
      intro hGeI
      have hPos127 : Nat.pow 2 127 = Nat.succ (Nat.pow 2 127 - 1) := by decide
      rw [hPos127] at hGeI
      change Int.NonNeg
        (Int.subNatNat x.toNat (Nat.succ (Nat.pow 2 127 - 1))) at hGeI
      rw [← hPos127] at hGeI
      unfold Int.subNatNat at hGeI
      cases hSub : Nat.pow 2 127 - x.toNat with
      | zero => exact Nat.not_le_of_gt hLt (Nat.le_of_sub_eq_zero hSub)
      | succ k => rw [hSub] at hGeI; nomatch hGeI
    rw [decide_eq_false hNotNeg, decide_eq_false hNotGe]
    rfl
  | inr hCmp =>
    rw [ite_prop_false (Nat.not_lt_of_ge hCmp)]
    have hGe2 : 2 * Nat.pow 2 127 ≤ 2 * x.toNat := by
      rw [← hPow128]
      exact hCmp
    have hGe : Nat.pow 2 127 ≤ x.toNat := by
      cases Nat.lt_or_ge x.toNat (Nat.pow 2 127) with
      | inr h => exact h
      | inl hLt =>
        have hLt2 : 2 * x.toNat < 2 * Nat.pow 2 127 := by
          have h1 : x.toNat + x.toNat < Nat.pow 2 127 + Nat.pow 2 127 :=
            Nat.add_lt_add hLt hLt
          have hMulL : 2 * x.toNat = x.toNat + x.toNat :=
            Nat.succ_mul 1 x.toNat ▸ congrArg (fun z => z + x.toNat)
              (Nat.one_mul x.toNat)
          have hMulR : 2 * Nat.pow 2 127 =
              Nat.pow 2 127 + Nat.pow 2 127 :=
            Nat.succ_mul 1 (Nat.pow 2 127) ▸
              congrArg (fun z => z + Nat.pow 2 127)
                (Nat.one_mul (Nat.pow 2 127))
          rw [hMulL, hMulR]
          exact h1
        exact False.elim (Nat.not_lt_of_ge hGe2 hLt2)
    have hSubDef :
        Int.ofNat x.toNat - Int.ofNat (Nat.pow 2 128) =
        Int.subNatNat x.toNat (Nat.pow 2 128) := by
      have h1 : Neg.neg (Int.ofNat (Nat.pow 2 128)) =
          Int.negSucc (Nat.pow 2 128 - 1) := by decide
      have h2 : Nat.succ (Nat.pow 2 128 - 1) = Nat.pow 2 128 := by decide
      change Int.add (Int.ofNat x.toNat)
        (Neg.neg (Int.ofNat (Nat.pow 2 128))) = _
      rw [h1]
      change Int.subNatNat x.toNat (Nat.succ (Nat.pow 2 128 - 1)) = _
      rw [h2]
    rw [hSubDef]
    unfold Int.subNatNat
    cases hDiff : Nat.pow 2 128 - x.toNat with
    | zero =>
      exact False.elim (Nat.not_le_of_gt x.isLt (Nat.le_of_sub_eq_zero hDiff))
    | succ k =>
      dsimp only
      have hKLt : k < Nat.pow 2 127 := by
        have hSum : x.toNat + (k + 1) = Nat.pow 2 127 + Nat.pow 2 127 := by
          have hAdd := Nat.add_sub_of_le (Nat.le_of_lt x.isLt)
          have hHalfPow :
              HPow.hPow (2 : Nat) 128 = Nat.pow 2 127 + Nat.pow 2 127 := by
            decide
          change x.toNat + (Nat.pow 2 128 - x.toNat) =
            HPow.hPow (2 : Nat) 128 at hAdd
          rw [hDiff, hHalfPow] at hAdd
          exact hAdd
        have hLeAdd : Nat.pow 2 127 + (k + 1) ≤
            Nat.pow 2 127 + Nat.pow 2 127 := by
          rw [← hSum]
          exact Nat.add_le_add_right hGe (k + 1)
        exact Nat.le_of_add_le_add_left hLeAdd
      have hNotGe : ¬ (Int.negSucc k ≥ Int.ofNat (Nat.pow 2 127)) := by
        intro hGeI
        have hPos127 : Nat.pow 2 127 = Nat.succ (Nat.pow 2 127 - 1) := by
          decide
        rw [hPos127] at hGeI
        nomatch hGeI
      have hNotLt :
          ¬ (Int.negSucc k < Int.negSucc (Nat.pow 2 127 - 1)) := by
        intro hLtI
        cases k with
        | zero =>
          have hZ : Int.negSucc 0 + 1 = Int.ofNat 0 := by decide
          change Int.NonNeg
            (Int.negSucc (Nat.pow 2 127 - 1) - (Int.negSucc 0 + 1)) at hLtI
          rw [hZ] at hLtI
          nomatch hLtI
        | succ k' =>
          have hSucc127 : Nat.succ (Nat.pow 2 127 - 1) = Nat.pow 2 127 := by
            decide
          change Int.NonNeg
            (Int.subNatNat (Nat.succ k')
              (Nat.succ (Nat.pow 2 127 - 1))) at hLtI
          rw [hSucc127] at hLtI
          unfold Int.subNatNat at hLtI
          cases hRem : Nat.pow 2 127 - Nat.succ k' with
          | zero =>
            exact Nat.not_le_of_gt hKLt (Nat.le_of_sub_eq_zero hRem)
          | succ r =>
            rw [hRem] at hLtI
            nomatch hLtI
      rw [decide_eq_false hNotLt, decide_eq_false hNotGe]
      rfl

/-- Totality and `ScalarVal.wf` preservation of `truncateScalar` across all six
`IntWidth` variants, both signedness modes, and all integers `value : Int`. -/
theorem truncateScalar_ok (w : IntWidth) (s : Bool) (value : Int) :
    ∃ (sv : ScalarVal) (lossy : Bool),
      truncateScalar w s value = .ok (sv, lossy) ∧
      sv.width = w ∧ sv.signed = s ∧ sv.wf = true := by
  unfold truncateScalar
  cases s with
  | false =>
    exact ⟨⟨w, false, truncateBits w (bvOfInt 128 value)⟩,
      truncateBits w (bvOfInt 128 value) != bvOfInt 128 value,
      rfl, rfl, rfl, scalarWf_truncateBits w false (bvOfInt 128 value)⟩
  | true =>
    dsimp only
    rw [bvToInt_in_i128_range (bvOfInt 128 value)]
    let wrapped := bvToInt (bvOfInt 128 value)
    let raw := bvOfInt 128 wrapped
    let trunc := truncateBits w raw
    exact ⟨⟨w, true, trunc⟩, signExtendBits w trunc != wrapped,
      rfl, rfl, rfl, scalarWf_truncateBits w true raw⟩

/-! ### 64-Bit Bitvector and Bitwise Arithmetic Normalization -/

private theorem nat_mod_mod_mul_left (n a b : Nat) :
    Nat.mod (Nat.mod n (a * b)) a = Nat.mod n a := by
  have hDiv : Nat.mod n (a * b) + a * (b * Nat.div n (a * b)) = n := by
    rw [← Nat.mul_assoc]
    exact Nat.mod_add_div n (a * b)
  exact (Nat.add_mul_mod_self_left (Nat.mod n (a * b)) a
    (b * Nat.div n (a * b))).symm.trans (congrArg (fun k => Nat.mod k a) hDiv)

/-- Bitwise combination of two `n`-bit naturals stays below `2 ^ n`. -/
theorem nat_bitwise_lt_two_pow (f : Bool → Bool → Bool) :
    ∀ (n a b : Nat), a < Nat.pow 2 n → b < Nat.pow 2 n →
      Nat.bitwise f a b < Nat.pow 2 n :=
  Anneal.NatBitwise.lt_two_pow f

/-- Zero-extending a 64-bit bitvector to 128 bits preserves `.toNat`. -/
theorem bvZeroExtend_128_toNat (w : BitVec 64) :
    (bvZeroExtend 128 w).toNat = w.toNat :=
  Nat.mod_eq_of_lt (Nat.lt_trans w.isLt (by decide))

/-- Truncating `BitVec.ofNat 128 n` to `.i64` agrees with zero-extending
`BitVec.ofNat 64 n`. -/
theorem truncateBits_i64_ofNat (n : Nat) :
    truncateBits .i64 (BitVec.ofNat 128 n) =
      bvZeroExtend 128 (BitVec.ofNat 64 n) := by
  apply bitVec_eq_of_toNat_eq
  rw [toNat_truncateBits, bvZeroExtend_128_toNat]
  have hPow : Nat.pow 2 128 = Nat.pow 2 64 * Nat.pow 2 64 := by decide
  change Nat.mod (Nat.mod n (Nat.pow 2 128)) (Nat.pow 2 64) =
    Nat.mod n (Nat.pow 2 64)
  rw [hPow]
  exact nat_mod_mod_mul_left n (Nat.pow 2 64) (Nat.pow 2 64)

/-- Zero-extending a 64-bit bitvector to 128 bits is fixed by `truncateBits
.i64`. -/
theorem truncateBits_i64_bvZeroExtend (w : BitVec 64) :
    truncateBits .i64 (bvZeroExtend 128 w) = bvZeroExtend 128 w :=
  truncateBits_of_toNat_lt (by
    rw [bvZeroExtend_128_toNat]
    exact w.isLt)

/-- Truncating `BitVec.ofNat 128 n` to `.i64` is the identity when
`n < 2 ^ 64`. -/
theorem truncateBits_i64_ofNat_lt {n : Nat} (h : n < Nat.pow 2 64) :
    truncateBits .i64 (BitVec.ofNat 128 n) = BitVec.ofNat 128 n := by
  apply truncateBits_of_toNat_lt
  change Nat.mod n (Nat.pow 2 128) < Nat.pow 2 IntWidth.i64.bitWidth
  exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) h

/-- Computable closed-form result value of 64-bit unsigned bitwise AND. -/
@[expose] def u64BitAndVal (x y : BitVec 64) : Val :=
  .scalar ⟨.i64, false, BitVec.ofNat 128 (Nat.land x.toNat y.toNat)⟩

/-- Computable closed-form result value of 64-bit unsigned bitwise OR. -/
@[expose] def u64BitOrVal (x y : BitVec 64) : Val :=
  .scalar ⟨.i64, false, BitVec.ofNat 128 (Nat.lor x.toNat y.toNat)⟩

/-- Computable closed-form result value of 64-bit unsigned left shift by `k`. -/
@[expose] def u64ShlVal (x : BitVec 64) (k : Nat) : Val :=
  .scalar ⟨.i64, false,
    BitVec.ofNat 128 (BitVec.ofNat 64 (Nat.shiftLeft x.toNat k)).toNat⟩

/-- Computable closed-form result value of 64-bit unsigned logical right shift
by `k`. -/
@[expose] def u64ShrVal (x : BitVec 64) (k : Nat) : Val :=
  .scalar ⟨.i64, false, BitVec.ofNat 128 (Nat.shiftRight x.toNat k)⟩

/-- Definitional unfolding of `u64BitAndVal x y`. -/
theorem u64BitAndVal_eq (x y : BitVec 64) :
    u64BitAndVal x y =
      .scalar ⟨.i64, false, BitVec.ofNat 128 (Nat.land x.toNat y.toNat)⟩ :=
  rfl

/-- Definitional unfolding of `u64BitOrVal x y`. -/
theorem u64BitOrVal_eq (x y : BitVec 64) :
    u64BitOrVal x y =
      .scalar ⟨.i64, false, BitVec.ofNat 128 (Nat.lor x.toNat y.toNat)⟩ :=
  rfl

/-- Equivalence of `u64ShlVal x k` with `bvZeroExtend 128`. -/
theorem u64ShlVal_eq (x : BitVec 64) (k : Nat) :
    u64ShlVal x k =
      .scalar ⟨.i64, false,
        bvZeroExtend 128 (BitVec.ofNat 64 (Nat.shiftLeft x.toNat k))⟩ :=
  rfl

/-- Definitional unfolding of `u64ShrVal x k`. -/
theorem u64ShrVal_eq (x : BitVec 64) (k : Nat) :
    u64ShrVal x k =
      .scalar ⟨.i64, false, BitVec.ofNat 128 (Nat.shiftRight x.toNat k)⟩ :=
  rfl

/-- `Trusted.MirSemantics` 64-bit bitwise AND reduces to `u64BitAndVal`. -/
theorem u64BitAnd_sem_eq (x y : BitVec 64) :
    (.scalar ⟨.i64, false,
      truncateBits .i64 (bvAnd (truncateBits .i64 (bvZeroExtend 128 x))
        (truncateBits .i64 (bvZeroExtend 128 y)))⟩ : Val) =
      u64BitAndVal x y := by
  unfold u64BitAndVal bvAnd
  rw [truncateBits_i64_bvZeroExtend x, truncateBits_i64_bvZeroExtend y,
      bvZeroExtend_128_toNat x, bvZeroExtend_128_toNat y]
  exact congrArg (fun b => Val.scalar ⟨.i64, false, b⟩)
    (truncateBits_i64_ofNat_lt
      (Anneal.NatBitwise.land_lt_two_pow x.isLt y.isLt))

/-- `Trusted.MirSemantics` 64-bit bitwise OR reduces to `u64BitOrVal`. -/
theorem u64BitOr_sem_eq (x y : BitVec 64) :
    (.scalar ⟨.i64, false,
      truncateBits .i64 (bvOr (truncateBits .i64 (bvZeroExtend 128 x))
        (truncateBits .i64 (bvZeroExtend 128 y)))⟩ : Val) =
      u64BitOrVal x y := by
  unfold u64BitOrVal bvOr
  rw [truncateBits_i64_bvZeroExtend x, truncateBits_i64_bvZeroExtend y,
      bvZeroExtend_128_toNat x, bvZeroExtend_128_toNat y]
  exact congrArg (fun b => Val.scalar ⟨.i64, false, b⟩)
    (truncateBits_i64_ofNat_lt
      (Anneal.NatBitwise.lor_lt_two_pow x.isLt y.isLt))

/-- `Trusted.MirSemantics` 64-bit left shift reduces to `u64ShlVal`. -/
theorem u64Shl_sem_eq (x : BitVec 64) (k : Nat) :
    (.scalar ⟨.i64, false,
      truncateBits .i64 (bvOfInt 128
        (.ofNat (Nat.shiftLeft
          (truncateBits .i64 (bvZeroExtend 128 x)).toNat k)))⟩ : Val) =
      u64ShlVal x k := by
  rw [u64ShlVal_eq]
  unfold bvOfInt intEmod
  rw [truncateBits_i64_bvZeroExtend x, bvZeroExtend_128_toNat x]
  dsimp only [Int.natAbs, Int.toNat]
  rw [truncateBits_i64_ofNat]
  have hMod :
      BitVec.ofNat 64
        (Nat.mod (Nat.shiftLeft x.toNat k) (Nat.pow 2 128)) =
      BitVec.ofNat 64 (Nat.shiftLeft x.toNat k) := by
    apply bitVec_eq_of_toNat_eq
    have hPow : Nat.pow 2 128 = Nat.pow 2 64 * Nat.pow 2 64 := by decide
    change Nat.mod (Nat.mod (Nat.shiftLeft x.toNat k) (Nat.pow 2 128))
        (Nat.pow 2 64) =
      Nat.mod (Nat.shiftLeft x.toNat k) (Nat.pow 2 64)
    rw [hPow]
    exact nat_mod_mod_mul_left _ (Nat.pow 2 64) (Nat.pow 2 64)
  rw [hMod]

/-- `Trusted.MirSemantics` 64-bit logical right shift reduces to `u64ShrVal`. -/
theorem u64Shr_sem_eq (x : BitVec 64) (k : Nat) :
    (.scalar ⟨.i64, false,
      truncateBits .i64 (bvOfInt 128
        (.ofNat (Nat.shiftRight
          (truncateBits .i64 (bvZeroExtend 128 x)).toNat k)))⟩ : Val) =
      u64ShrVal x k := by
  unfold u64ShrVal bvOfInt intEmod
  rw [truncateBits_i64_bvZeroExtend x, bvZeroExtend_128_toNat x]
  dsimp only [Int.natAbs, Int.toNat]
  have hLt : Nat.shiftRight x.toNat k < Nat.pow 2 64 :=
    Nat.lt_of_le_of_lt (Nat.shiftRight_le _ _) x.isLt
  have hMod :
      Nat.mod (Nat.shiftRight x.toNat k) (Nat.pow 2 128) =
      Nat.shiftRight x.toNat k :=
    Nat.mod_eq_of_lt (Nat.lt_trans hLt (by decide))
  rw [hMod]
  exact congrArg (fun b => Val.scalar ⟨.i64, false, b⟩)
    (truncateBits_i64_ofNat_lt hLt)

/-! ## Abstract-Modulus Signed Cast, Scalar Decode, and Width-Parametric `evalBinOp` Lemmas -/

/-- Half-modulus $2^{\text{bitWidth} - 1}$ for signed scalar range reasoning. -/
@[expose] def intWidthHalfModulus : IntWidth → Nat
  | .i8 => Nat.pow 2 7
  | .i16 => Nat.pow 2 15
  | .i32 => Nat.pow 2 31
  | .i64 | .isize => Nat.pow 2 63
  | .i128 => Nat.pow 2 127

/-- Every `IntWidth` has a strictly positive half-modulus `2^(bits-1)`. -/
theorem intWidthHalfModulus_pos (w : IntWidth) : 0 < intWidthHalfModulus w := by
  cases w <;> decide

/-- `intWidthModulus w = 2 * intWidthHalfModulus w`. -/
theorem intWidthModulus_eq_two_mul_half (w : IntWidth) :
    intWidthModulus w = 2 * intWidthHalfModulus w := by
  cases w <;> decide

/-- `intWidthModulus w = intWidthHalfModulus w + intWidthHalfModulus w`. -/
theorem intWidthModulus_eq_half_add_half (w : IntWidth) :
    intWidthModulus w = intWidthHalfModulus w + intWidthHalfModulus w := by
  cases w <;> decide

/-- `intWidthHalfModulus w < intWidthModulus w`. -/
theorem intWidthHalfModulus_lt_modulus (w : IntWidth) :
    intWidthHalfModulus w < intWidthModulus w := by
  cases w <;> decide

/-- `intWidthModulus w ≤ 2^128`. -/
theorem intWidthModulus_le_pow_128 (w : IntWidth) :
    intWidthModulus w ≤ Nat.pow 2 128 := by
  cases w <;> decide

/-- `intWidthHalfModulus w ≤ 2^127`. -/
theorem intWidthHalfModulus_le_pow_127 (w : IntWidth) :
    intWidthHalfModulus w ≤ Nat.pow 2 127 := by
  cases w <;> decide

/-- `intWidthModulus w` divides `2^128`. -/
theorem intWidthModulus_dvd_pow_128 (w : IntWidth) :
    Nat.mod (Nat.pow 2 128) (intWidthModulus w) = 0 := by
  cases w <;> decide

private theorem int_subNatNat_of_le (N k : Nat) (h : k ≤ N) :
    Int.subNatNat N k = Int.ofNat (N - k) := by
  unfold Int.subNatNat
  rw [Nat.sub_eq_zero_of_le h]

private theorem int_subNatNat_of_lt (a N : Nat) (h : a < N) :
    Int.subNatNat a N = Int.negSucc (N - a - 1) := by
  unfold Int.subNatNat
  have hPos : 0 < N - a := Nat.sub_pos_of_lt h
  cases hSub : N - a with
  | zero => rw [hSub] at hPos; nomatch hPos
  | succ r => rfl

private theorem int_ofNat_sub_eq_subNatNat (a b : Nat) :
    Int.ofNat a - Int.ofNat b = Int.subNatNat a b := by
  cases b with
  | zero =>
    unfold Int.subNatNat
    rw [Nat.zero_sub a, Nat.sub_zero]
    change Int.ofNat (a + 0) = Int.ofNat a
    rw [Nat.add_zero]
  | succ _ => rfl

private theorem int_ofNat_sub_of_le {a b : Nat} (h : b ≤ a) :
    Int.ofNat a - Int.ofNat b = Int.ofNat (a - b) :=
  (int_ofNat_sub_eq_subNatNat a b).trans (int_subNatNat_of_le a b h)

private theorem int_ofNat_sub_of_lt {a b : Nat} (h : a < b) :
    Int.ofNat a - Int.ofNat b = Int.negSucc (b - a - 1) :=
  (int_ofNat_sub_eq_subNatNat a b).trans (int_subNatNat_of_lt a b h)

/-- Abstract-modulus `intEmod` on non-negative integers. -/
theorem intEmod_ofNat (a N : Nat) :
    intEmod (Int.ofNat a) (Int.ofNat N) = Int.ofNat (Nat.mod a N) := rfl

/-- Abstract-modulus `intEmod (Int.negSucc m) (Int.ofNat N)` for `0 < N`,
parameterized over an abstract `N` so the kernel never unfolds `2^128`. -/
theorem intEmod_negSucc_of_pos (m N : Nat) (hN : 0 < N) :
    intEmod (Int.negSucc m) (Int.ofNat N) =
      Int.ofNat (N - (Nat.mod m N + 1)) := by
  dsimp only [intEmod, Int.natAbs]
  have hLe : Nat.mod m N + 1 ≤ N := Nat.succ_le_of_lt (Nat.mod_lt m hN)
  exact int_subNatNat_of_le N (Nat.mod m N + 1) hLe

private theorem nat_mod_eq_of_lt {a b : Nat} (h : a < b) : Nat.mod a b = a :=
  Nat.mod_eq_of_lt h

private theorem nat_mod_self (a : Nat) : Nat.mod a a = 0 :=
  Nat.mod_self a

private theorem nat_mul_mod_right (a b : Nat) : Nat.mod (a * b) a = 0 :=
  Nat.mul_mod_right a b

private theorem nat_add_mul_mod_self_left (a b c : Nat) :
    Nat.mod (a + b * c) b = Nat.mod a b :=
  Nat.add_mul_mod_self_left a b c

private theorem nat_add_mod_left_eq (a b m : Nat) :
    Nat.mod (Nat.mod a m + b) m = Nat.mod (a + b) m := by
  have hDecomp : a = m * Nat.div a m + Nat.mod a m := (Nat.div_add_mod a m).symm
  have hRearr : a + b = (Nat.mod a m + b) + m * Nat.div a m := by
    have h1 := congrArg (fun z => z + b) hDecomp
    rw [Nat.add_assoc, Nat.add_comm (m * Nat.div a m) (Nat.mod a m + b)] at h1
    exact h1
  rw [hRearr, nat_add_mul_mod_self_left]

private theorem bitVec128_ofNat_toNat_id (v : BitVec 128) :
    BitVec.ofNat 128 v.toNat = v := by
  apply bitVec_eq_of_toNat_eq
  exact nat_mod_eq_of_lt v.isLt

/-- Abstract-modulus `intEmod (Int.negSucc m) (Int.ofNat N)` when `m < N`. -/
theorem intEmod_negSucc_of_lt (m N : Nat) (h : m < N) :
    intEmod (Int.negSucc m) (Int.ofNat N) = Int.ofNat (N - (m + 1)) := by
  have hN : 0 < N := Nat.lt_of_le_of_lt (Nat.zero_le m) h
  rw [intEmod_negSucc_of_pos m N hN, nat_mod_eq_of_lt h]

/-- `BitVec.toNat` of `bvOfInt n (Int.ofNat a)`. -/
theorem bvOfInt_ofNat_toNat (n a : Nat) :
    (bvOfInt n (Int.ofNat a)).toNat = Nat.mod a (Nat.pow 2 n) := by
  dsimp only [bvOfInt]
  rw [intEmod_ofNat]
  change Nat.mod (Nat.mod a (Nat.pow 2 n)) (Nat.pow 2 n) = Nat.mod a (Nat.pow 2 n)
  exact nat_mod_eq_of_lt (Nat.mod_lt a (Nat.pow_pos (Nat.zero_lt_succ 1)))

/-- Abstract-modulus `BitVec.toNat` of `bvOfInt n (Int.negSucc m)`, avoiding
structural unfolding of `2^n` on symbolic `m`. -/
theorem bvOfInt_negSucc_toNat (n m : Nat) :
    (bvOfInt n (Int.negSucc m)).toNat =
      Nat.pow 2 n - (Nat.mod m (Nat.pow 2 n) + 1) := by
  have hPos : 0 < Nat.pow 2 n := Nat.pow_pos (Nat.zero_lt_succ 1)
  dsimp only [bvOfInt]
  rw [intEmod_negSucc_of_pos m (Nat.pow 2 n) hPos]
  change Nat.mod (Nat.pow 2 n - (Nat.mod m (Nat.pow 2 n) + 1)) (Nat.pow 2 n) =
    Nat.pow 2 n - (Nat.mod m (Nat.pow 2 n) + 1)
  exact nat_mod_eq_of_lt (Nat.sub_lt hPos (Nat.zero_lt_succ _))

/-- `BitVec.toNat` of `bvOfInt n (Int.negSucc m)` when `m < 2^n`. -/
theorem bvOfInt_negSucc_toNat_of_lt (n m : Nat) (h : m < Nat.pow 2 n) :
    (bvOfInt n (Int.negSucc m)).toNat = Nat.pow 2 n - (m + 1) := by
  rw [bvOfInt_negSucc_toNat n m, nat_mod_eq_of_lt h]

private theorem nat_sub_mod_of_dvd {N M k : Nat}
    (hM : 0 < M) (hDvd : Nat.mod N M = 0) (_hPos : 0 < k) (hKLt : k ≤ N) :
    Nat.mod (N - k) M =
      if Nat.beq (Nat.mod k M) 0 then 0 else M - Nat.mod k M := by
  have hNDecomp : N = M * Nat.div N M := by
    have h : M * Nat.div N M + Nat.mod N M = N := Nat.div_add_mod N M
    rw [hDvd, Nat.add_zero] at h
    exact h.symm
  have hKDecomp : M * Nat.div k M + Nat.mod k M = k := Nat.div_add_mod k M
  cases hZ : Nat.beq (Nat.mod k M) 0 with
  | true =>
    have hR0 : Nat.mod k M = 0 := Nat.eq_of_beq_eq_true hZ
    rw [hR0, Nat.add_zero] at hKDecomp
    have hSub : N - k = M * (Nat.div N M - Nat.div k M) := by
      have hMul : M * (Nat.div N M - Nat.div k M) = M * Nat.div N M - M * Nat.div k M :=
        Nat.mul_sub_left_distrib M (Nat.div N M) (Nat.div k M)
      rw [hMul, ← hNDecomp, hKDecomp]
    rw [hSub, nat_mul_mod_right]
    rfl
  | false =>
    have hRPos : 0 < Nat.mod k M := by
      cases hr : Nat.mod k M with
      | zero => rw [hr] at hZ; nomatch hZ
      | succ _ => exact Nat.zero_lt_succ _
    have hRLt : Nat.mod k M < M := Nat.mod_lt k hM
    have hQlt : Nat.div k M < Nat.div N M := by
      cases Nat.lt_or_ge (Nat.div k M) (Nat.div N M) with
      | inl h => exact h
      | inr hGe =>
        have h1 : N < k := by
          rw [hNDecomp, ← hKDecomp]
          exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left M hGe)
            (Nat.lt_add_of_pos_right hRPos)
        exact False.elim (Nat.not_le_of_gt h1 hKLt)
    have hQSuccLe : Nat.div k M + 1 ≤ Nat.div N M := hQlt
    have hSub : N - k = (M - Nat.mod k M) + M * (Nat.div N M - (Nat.div k M + 1)) := by
      have hAdd :
          ((M - Nat.mod k M) + M * (Nat.div N M - (Nat.div k M + 1))) + k = N := by
        have hRearr :
            ((M - Nat.mod k M) + M * (Nat.div N M - (Nat.div k M + 1))) +
              (M * Nat.div k M + Nat.mod k M) =
            ((M - Nat.mod k M) + Nat.mod k M) +
              (M * (Nat.div N M - (Nat.div k M + 1)) + M * Nat.div k M) := by
          rw [Nat.add_assoc (M - Nat.mod k M) _ (M * Nat.div k M + Nat.mod k M),
              Nat.add_comm (M * Nat.div k M) (Nat.mod k M),
              ← Nat.add_assoc (M * (Nat.div N M - (Nat.div k M + 1))) (Nat.mod k M) (M * Nat.div k M),
              Nat.add_comm (M * (Nat.div N M - (Nat.div k M + 1))) (Nat.mod k M),
              Nat.add_assoc (Nat.mod k M) _ (M * Nat.div k M),
              ← Nat.add_assoc (M - Nat.mod k M) (Nat.mod k M) _]
        have hStep1 :
            ((M - Nat.mod k M) + M * (Nat.div N M - (Nat.div k M + 1))) + k =
            ((M - Nat.mod k M) + M * (Nat.div N M - (Nat.div k M + 1))) +
              (M * Nat.div k M + Nat.mod k M) :=
          congrArg (fun z => ((M - Nat.mod k M) + M * (Nat.div N M - (Nat.div k M + 1))) + z)
            hKDecomp.symm
        rw [hStep1, hRearr, Nat.sub_add_cancel (Nat.le_of_lt hRLt),
            ← Nat.mul_add M (Nat.div N M - (Nat.div k M + 1)) (Nat.div k M)]
        have h1 : M + M * ((Nat.div N M - (Nat.div k M + 1)) + Nat.div k M) =
            M * (1 + ((Nat.div N M - (Nat.div k M + 1)) + Nat.div k M)) := by
          rw [Nat.mul_add M 1 _, Nat.mul_one]
        rw [h1]
        have h2 : 1 + ((Nat.div N M - (Nat.div k M + 1)) + Nat.div k M) = Nat.div N M := by
          rw [Nat.add_comm 1 _, Nat.add_assoc _ (Nat.div k M) 1,
              Nat.sub_add_cancel hQSuccLe]
        rw [h2, ← hNDecomp]
      have hStep := congrArg (fun z => z - k) hAdd.symm
      rw [Nat.add_sub_cancel] at hStep
      exact hStep
    rw [hSub, nat_add_mul_mod_self_left, nat_mod_eq_of_lt (Nat.sub_lt hM hRPos)]
    rfl

/-- Abstract-modulus modular reduction of `(bvOfInt n (Int.negSucc m)).toNat`
modulo any divisor `M` of `2^n` (e.g. `intWidthModulus w` dividing `2^128`). -/
theorem bvOfInt_negSucc_mod_of_dvd {n M : Nat} (m : Nat)
    (hM : 0 < M) (hDvd : Nat.mod (Nat.pow 2 n) M = 0) :
    Nat.mod (bvOfInt n (Int.negSucc m)).toNat M = M - (Nat.mod m M + 1) := by
  have hPosN : 0 < Nat.pow 2 n := Nat.pow_pos (Nat.zero_lt_succ 1)
  rw [bvOfInt_negSucc_toNat n m]
  let k := Nat.mod m (Nat.pow 2 n) + 1
  have hkLe : k ≤ Nat.pow 2 n := Nat.succ_le_of_lt (Nat.mod_lt m hPosN)
  have hkPos : 0 < k := Nat.zero_lt_succ _
  rw [nat_sub_mod_of_dvd hM hDvd hkPos hkLe]
  have hModK : Nat.mod k M = Nat.mod (Nat.mod m M + 1) M := by
    have hM1 : Nat.mod (Nat.mod m (Nat.pow 2 n)) M = Nat.mod m M := by
      have hNDecomp : Nat.pow 2 n = M * Nat.div (Nat.pow 2 n) M := by
        have h : M * Nat.div (Nat.pow 2 n) M + Nat.mod (Nat.pow 2 n) M = Nat.pow 2 n :=
          Nat.div_add_mod (Nat.pow 2 n) M
        rw [hDvd, Nat.add_zero] at h
        exact h.symm
      rw [hNDecomp]
      exact nat_mod_mod_mul_left m M (Nat.div (Nat.pow 2 n) M)
    dsimp only [k]
    rw [← nat_add_mod_left_eq (Nat.mod m (Nat.pow 2 n)) 1 M, hM1]
  rw [hModK]
  have hR1Le : Nat.mod m M + 1 ≤ M := Nat.succ_le_of_lt (Nat.mod_lt m hM)
  cases Nat.eq_or_lt_of_le hR1Le with
  | inl hEqM =>
    rw [hEqM, nat_mod_self, Nat.sub_self]
    rfl
  | inr hLtM =>
    rw [nat_mod_eq_of_lt hLtM]
    have hNeZ : Nat.beq (Nat.mod m M + 1) 0 = false := rfl
    rw [hNeZ]
    rfl

/-- Exact `.toNat` of `truncateBits w (bvOfInt 128 (Int.ofNat a))` across all
six `IntWidth`s. -/
theorem truncateBits_bvOfInt_ofNat_toNat (w : IntWidth) (a : Nat) :
    (truncateBits w (bvOfInt 128 (Int.ofNat a))).toNat =
      Nat.mod a (intWidthModulus w) := by
  rw [toNat_truncateBits, bvOfInt_ofNat_toNat]
  have hDvd := intWidthModulus_dvd_pow_128 w
  have hN : Nat.pow 2 128 = intWidthModulus w * Nat.div (Nat.pow 2 128) (intWidthModulus w) := by
    have h : intWidthModulus w * Nat.div (Nat.pow 2 128) (intWidthModulus w) +
        Nat.mod (Nat.pow 2 128) (intWidthModulus w) = Nat.pow 2 128 :=
      Nat.div_add_mod (Nat.pow 2 128) (intWidthModulus w)
    rw [hDvd, Nat.add_zero] at h
    exact h.symm
  rw [hN]
  exact nat_mod_mod_mul_left a (intWidthModulus w) _

/-- Exact `.toNat` of `truncateBits w (bvOfInt 128 (Int.negSucc m))` across all
six `IntWidth`s without unfolding `2^128` structurally. -/
theorem truncateBits_bvOfInt_negSucc_toNat (w : IntWidth) (m : Nat) :
    (truncateBits w (bvOfInt 128 (Int.negSucc m))).toNat =
      intWidthModulus w - (Nat.mod m (intWidthModulus w) + 1) := by
  rw [toNat_truncateBits]
  exact bvOfInt_negSucc_mod_of_dvd m (intWidth_modulus_pos w) (intWidthModulus_dvd_pow_128 w)

/-- Round-trip `bvOfInt 128 (bvToInt x) = x` for every `x : BitVec 128`. -/
theorem bvOfInt_bvToInt_128 (x : BitVec 128) :
    bvOfInt 128 (bvToInt x) = x := by
  apply bitVec_eq_of_toNat_eq
  unfold bvToInt
  cases Nat.lt_or_ge (2 * x.toNat) (Nat.pow 2 128) with
  | inl hLt =>
    rw [ite_prop_true hLt, bvOfInt_ofNat_toNat, nat_mod_eq_of_lt x.isLt]
  | inr hGe =>
    rw [ite_prop_false (Nat.not_lt_of_ge hGe), int_ofNat_sub_of_lt x.isLt]
    have hDiffPos : 0 < Nat.pow 2 128 - x.toNat := Nat.sub_pos_of_lt x.isLt
    have hDiffLt : Nat.pow 2 128 - x.toNat - 1 < Nat.pow 2 128 :=
      Nat.lt_of_le_of_lt (Nat.sub_le _ 1)
        (Nat.sub_lt (Nat.pow_pos (Nat.zero_lt_succ 1)) (by
          cases hx : x.toNat with
          | zero =>
            rw [hx] at hGe
            have h0 : 2 * 0 = 0 := rfl
            rw [h0] at hGe
            have hPos : 0 < Nat.pow 2 128 := Nat.pow_pos (Nat.zero_lt_succ 1)
            exact False.elim (Nat.not_le_of_gt hPos hGe)
          | succ _ => exact Nat.zero_lt_succ _))
    rw [bvOfInt_negSucc_toNat_of_lt 128 _ hDiffLt, Nat.sub_add_cancel hDiffPos]
    have hAdd : (Nat.pow 2 128 - x.toNat) + x.toNat = Nat.pow 2 128 :=
      Nat.sub_add_cancel (Nat.le_of_lt x.isLt)
    have hStep := congrArg (fun z => z - (Nat.pow 2 128 - x.toNat)) hAdd.symm
    rw [Nat.add_comm (Nat.pow 2 128 - x.toNat) x.toNat, Nat.add_sub_cancel] at hStep
    exact hStep

private theorem bvToInt_bvOfInt_128_of_lt_half {a : Nat}
    (h : a < Nat.pow 2 127) :
    bvToInt (bvOfInt 128 (Int.ofNat a)) = Int.ofNat a := by
  have h128 : a < Nat.pow 2 128 := Nat.lt_trans h (by decide)
  have hToNat : (bvOfInt 128 (Int.ofNat a)).toNat = a := by
    rw [bvOfInt_ofNat_toNat, nat_mod_eq_of_lt h128]
  unfold bvToInt
  rw [hToNat]
  have h2 : 2 * a < Nat.pow 2 128 := by
    have hEq : Nat.pow 2 128 = 2 * Nat.pow 2 127 := by decide
    rw [hEq]
    exact Nat.mul_lt_mul_of_pos_left h (Nat.zero_lt_succ 1)
  rw [ite_prop_true h2]

private theorem bvToInt_bvOfInt_128_negSucc_of_lt_half {m : Nat}
    (h : m < Nat.pow 2 127) :
    bvToInt (bvOfInt 128 (Int.negSucc m)) = Int.negSucc m := by
  have h128 : m < Nat.pow 2 128 := Nat.lt_trans h (by decide)
  have hToNat : (bvOfInt 128 (Int.negSucc m)).toNat = Nat.pow 2 128 - (m + 1) :=
    bvOfInt_negSucc_toNat_of_lt 128 m h128
  unfold bvToInt
  rw [hToNat]
  have hPow : Nat.pow 2 128 = Nat.pow 2 127 + Nat.pow 2 127 := by decide
  have hGeHalf : Nat.pow 2 127 ≤ Nat.pow 2 128 - (m + 1) := by
    have hLe : m + 1 ≤ Nat.pow 2 127 := Nat.succ_le_of_lt h
    have h1 : Nat.pow 2 127 + (m + 1) ≤ Nat.pow 2 128 := by
      rw [hPow]
      exact Nat.add_le_add_left hLe (Nat.pow 2 127)
    have h2 := Nat.sub_le_sub_right h1 (m + 1)
    rw [Nat.add_sub_cancel] at h2
    exact h2
  have hGe2 : Nat.pow 2 128 ≤ 2 * (Nat.pow 2 128 - (m + 1)) := by
    have hEq2 : Nat.pow 2 128 = 2 * Nat.pow 2 127 := by decide
    rw [hEq2]
    exact Nat.mul_le_mul_left 2 hGeHalf
  rw [ite_prop_false (Nat.not_lt_of_ge hGe2)]
  have hLt128 : Nat.pow 2 128 - (m + 1) < Nat.pow 2 128 :=
    Nat.sub_lt (Nat.pow_pos (Nat.zero_lt_succ 1)) (Nat.zero_lt_succ m)
  rw [int_ofNat_sub_of_lt hLt128]
  have hSubSelf : Nat.pow 2 128 - (Nat.pow 2 128 - (m + 1)) = m + 1 := by
    have hAdd : (Nat.pow 2 128 - (m + 1)) + (m + 1) = Nat.pow 2 128 :=
      Nat.sub_add_cancel (Nat.succ_le_of_lt h128)
    have hStep := congrArg (fun z => z - (Nat.pow 2 128 - (m + 1))) hAdd.symm
    rw [Nat.add_comm (Nat.pow 2 128 - (m + 1)) (m + 1), Nat.add_sub_cancel] at hStep
    exact hStep
  rw [hSubSelf]
  rfl

/-- Signed decoding (`signExtendBits`) when the low `w.bitWidth` bits lie in
`[0, 2^(w-1))`. -/
theorem signExtendBits_eq_of_lt_half (w : IntWidth) (b : BitVec 128)
    (h : Nat.mod b.toNat (intWidthModulus w) < intWidthHalfModulus w) :
    signExtendBits w b = Int.ofNat (Nat.mod b.toNat (intWidthModulus w)) := by
  have hStep : ∀ (k : Nat) (hk : k = w.bitWidth) (hM : intWidthModulus w = Nat.pow 2 k)
      (hH : intWidthHalfModulus w = Nat.pow 2 (k - 1))
      (h2 : Nat.pow 2 k = 2 * Nat.pow 2 (k - 1)),
      let low : BitVec k := BitVec.ofNat k (Nat.shiftRight b.toNat 0)
      bvToInt (bvSignExtend 128 low) = Int.ofNat (Nat.mod b.toNat (intWidthModulus w)) := by
    intro k _ hM hH h2
    have hLowToNat : (BitVec.ofNat k (Nat.shiftRight b.toNat 0)).toNat =
        Nat.mod b.toNat (intWidthModulus w) := by
      rw [hM]; rfl
    have hCmp : 2 * (BitVec.ofNat k (Nat.shiftRight b.toNat 0)).toNat < Nat.pow 2 k := by
      rw [hLowToNat, h2, ← hH]
      exact Nat.mul_lt_mul_of_pos_left h (Nat.zero_lt_succ 1)
    dsimp only [bvSignExtend]
    unfold bvToInt
    rw [ite_prop_true hCmp, hLowToNat]
    have hLt127 : Nat.mod b.toNat (intWidthModulus w) < Nat.pow 2 127 :=
      Nat.lt_of_lt_of_le h (intWidthHalfModulus_le_pow_127 w)
    exact bvToInt_bvOfInt_128_of_lt_half hLt127
  dsimp only [signExtendBits, bvExtractLsb, bvExtractLsb']
  cases w with
  | i8 => exact hStep 8 rfl rfl rfl (by decide)
  | i16 => exact hStep 16 rfl rfl rfl (by decide)
  | i32 => exact hStep 32 rfl rfl rfl (by decide)
  | i64 => exact hStep 64 rfl rfl rfl (by decide)
  | i128 => exact hStep 128 rfl rfl rfl (by decide)
  | isize => exact hStep 64 rfl rfl rfl (by decide)

/-- Signed decoding (`signExtendBits`) when the low `w.bitWidth` bits lie in
`[2^(w-1), 2^w)`, avoiding structural `2^128` unfolding. -/
theorem signExtendBits_eq_of_ge_half (w : IntWidth) (b : BitVec 128)
    (h : intWidthHalfModulus w ≤ Nat.mod b.toNat (intWidthModulus w)) :
    signExtendBits w b =
      Int.negSucc (intWidthModulus w - Nat.mod b.toNat (intWidthModulus w) - 1) := by
  have hModLt : Nat.mod b.toNat (intWidthModulus w) < intWidthModulus w :=
    Nat.mod_lt _ (intWidth_modulus_pos w)
  have hStep : ∀ (k : Nat) (hk : k = w.bitWidth) (hM : intWidthModulus w = Nat.pow 2 k)
      (hH : intWidthHalfModulus w = Nat.pow 2 (k - 1))
      (h2 : Nat.pow 2 k = 2 * Nat.pow 2 (k - 1)),
      let low : BitVec k := BitVec.ofNat k (Nat.shiftRight b.toNat 0)
      bvToInt (bvSignExtend 128 low) =
        Int.negSucc (intWidthModulus w - Nat.mod b.toNat (intWidthModulus w) - 1) := by
    intro k _ hM hH h2
    have hLowToNat : (BitVec.ofNat k (Nat.shiftRight b.toNat 0)).toNat =
        Nat.mod b.toNat (intWidthModulus w) := by
      rw [hM]; rfl
    have hCmp : Nat.pow 2 k ≤ 2 * (BitVec.ofNat k (Nat.shiftRight b.toNat 0)).toNat := by
      rw [hLowToNat, h2, ← hH]
      exact Nat.mul_le_mul_left 2 h
    dsimp only [bvSignExtend]
    have hInner :
        bvToInt (BitVec.ofNat k (Nat.shiftRight b.toNat 0)) =
          Int.negSucc (intWidthModulus w - Nat.mod b.toNat (intWidthModulus w) - 1) := by
      unfold bvToInt
      rw [ite_prop_false (Nat.not_lt_of_ge hCmp), hLowToNat, ← hM,
          int_ofNat_sub_of_lt hModLt]
    rw [hInner]
    have hDiffLeHalf : intWidthModulus w - Nat.mod b.toNat (intWidthModulus w) ≤
        intWidthHalfModulus w := by
      have h1 := Nat.sub_le_sub_left h (intWidthModulus w)
      have h2' : intWidthModulus w - intWidthHalfModulus w = intWidthHalfModulus w := by
        rw [intWidthModulus_eq_half_add_half w, Nat.add_sub_cancel]
      rw [h2'] at h1
      exact h1
    have hDiffPos : 0 < intWidthModulus w - Nat.mod b.toNat (intWidthModulus w) :=
      Nat.sub_pos_of_lt hModLt
    have hMLtHalf : intWidthModulus w - Nat.mod b.toNat (intWidthModulus w) - 1 <
        intWidthHalfModulus w :=
      Nat.lt_of_lt_of_le (Nat.sub_lt hDiffPos (Nat.zero_lt_succ 0)) hDiffLeHalf
    have hMLt127 : intWidthModulus w - Nat.mod b.toNat (intWidthModulus w) - 1 <
        Nat.pow 2 127 :=
      Nat.lt_of_lt_of_le hMLtHalf (intWidthHalfModulus_le_pow_127 w)
    exact bvToInt_bvOfInt_128_negSucc_of_lt_half hMLt127
  dsimp only [signExtendBits, bvExtractLsb, bvExtractLsb']
  cases w with
  | i8 => exact hStep 8 rfl rfl rfl (by decide)
  | i16 => exact hStep 16 rfl rfl rfl (by decide)
  | i32 => exact hStep 32 rfl rfl rfl (by decide)
  | i64 => exact hStep 64 rfl rfl rfl (by decide)
  | i128 => exact hStep 128 rfl rfl rfl (by decide)
  | isize => exact hStep 64 rfl rfl rfl (by decide)

/-- Width-parametric `decodeScalar` for unsigned scalars. -/
theorem decodeScalar_unsigned (w : IntWidth) (b : BitVec 128) :
    decodeScalar ⟨w, false, b⟩ = Int.ofNat (Nat.mod b.toNat (intWidthModulus w)) := by
  dsimp only [decodeScalar]
  rw [ite_bool_false rfl, toNat_truncateBits]

/-- Width-parametric `decodeScalar` for in-range unsigned scalars. -/
theorem decodeScalar_unsigned_of_lt {w : IntWidth} {b : BitVec 128}
    (h : b.toNat < intWidthModulus w) :
    decodeScalar ⟨w, false, b⟩ = Int.ofNat b.toNat := by
  rw [decodeScalar_unsigned, nat_mod_eq_of_lt h]

/-- Width-parametric `decodeScalar` for non-negative signed scalars. -/
theorem decodeScalar_signed_of_lt_half {w : IntWidth} {b : BitVec 128}
    (h : b.toNat < intWidthHalfModulus w) :
    decodeScalar ⟨w, true, b⟩ = Int.ofNat b.toNat := by
  have hLt : b.toNat < intWidthModulus w :=
    Nat.lt_trans h (intWidthHalfModulus_lt_modulus w)
  dsimp only [decodeScalar]
  rw [ite_bool_true rfl, truncateBits_of_toNat_lt hLt,
      signExtendBits_eq_of_lt_half w b (by rw [nat_mod_eq_of_lt hLt]; exact h),
      nat_mod_eq_of_lt hLt]

/-- Width-parametric `decodeScalar` for negative signed scalars. -/
theorem decodeScalar_signed_of_ge_half {w : IntWidth} {b : BitVec 128}
    (hGe : intWidthHalfModulus w ≤ b.toNat) (hLt : b.toNat < intWidthModulus w) :
    decodeScalar ⟨w, true, b⟩ = Int.negSucc (intWidthModulus w - b.toNat - 1) := by
  dsimp only [decodeScalar]
  rw [ite_bool_true rfl, truncateBits_of_toNat_lt hLt,
      signExtendBits_eq_of_ge_half w b (by rw [nat_mod_eq_of_lt hLt]; exact hGe),
      nat_mod_eq_of_lt hLt]

/-- Pre-eliminated unsigned `truncateScalar` equation avoiding the dependent
`Decidable` motive error in the dead signed branch. -/
theorem truncateScalar_unsigned_eq (w : IntWidth) (value : Int) :
    truncateScalar w false value =
      .ok (⟨w, false, truncateBits w (bvOfInt 128 value)⟩,
        truncateBits w (bvOfInt 128 value) != bvOfInt 128 value) := rfl

/-- Pre-eliminated signed `truncateScalar` equation eliminating the unreachable
`[-2^127, 2^127)` range guard via `bvToInt_in_i128_range`. -/
theorem truncateScalar_signed_eq (w : IntWidth) (value : Int) :
    truncateScalar w true value =
      .ok (⟨w, true, truncateBits w (bvOfInt 128 value)⟩,
        signExtendBits w (truncateBits w (bvOfInt 128 value)) !=
          bvToInt (bvOfInt 128 value)) := by
  unfold truncateScalar
  dsimp only
  rw [bvToInt_in_i128_range (bvOfInt 128 value), bvOfInt_bvToInt_128]
  rfl

/-- Unsigned-source `evalIntToIntCast` equation across all widths and target
signedness modes. -/
theorem evalIntToIntCast_unsigned (wSrc wDst : IntWidth) (sDst : Bool)
    (b : BitVec 128) :
    evalIntToIntCast (.scalar ⟨wSrc, false, b⟩) (.int wDst sDst) =
      .ok (.scalar ⟨wDst, sDst,
        BitVec.ofNat 128
          (Nat.mod (Nat.mod b.toNat (intWidthModulus wSrc))
            (intWidthModulus wDst))⟩) := by
  dsimp only [evalIntToIntCast, intLikeBits]
  rw [ite_bool_false rfl]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨wDst, sDst, bv⟩)
  apply bitVec_eq_of_toNat_eq
  rw [toNat_truncateBits, toNat_truncateBits]
  have hModLt128 : Nat.mod b.toNat (intWidthModulus wSrc) < Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le (Nat.mod_lt _ (intWidth_modulus_pos wSrc))
      (intWidthModulus_le_pow_128 wSrc)
  have hModDst128 :
      Nat.mod (Nat.mod b.toNat (intWidthModulus wSrc)) (intWidthModulus wDst) <
        Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le (Nat.mod_lt _ (intWidth_modulus_pos wDst))
      (intWidthModulus_le_pow_128 wDst)
  change Nat.mod (Nat.mod (Nat.mod b.toNat (intWidthModulus wSrc)) (Nat.pow 2 128))
      (intWidthModulus wDst) =
    Nat.mod (Nat.mod (Nat.mod b.toNat (intWidthModulus wSrc)) (intWidthModulus wDst))
      (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt hModLt128, nat_mod_eq_of_lt hModDst128]

/-- Non-negative signed-source `evalIntToIntCast` equation across all widths
and target signedness modes. -/
theorem evalIntToIntCast_signed_of_nonneg (wSrc wDst : IntWidth) (sDst : Bool)
    {b : BitVec 128} (h : b.toNat < intWidthHalfModulus wSrc) :
    evalIntToIntCast (.scalar ⟨wSrc, true, b⟩) (.int wDst sDst) =
      .ok (.scalar ⟨wDst, sDst, truncateBits wDst b⟩) := by
  dsimp only [evalIntToIntCast, intLikeBits]
  rw [ite_bool_true rfl, decodeScalar_signed_of_lt_half h]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨wDst, sDst, bv⟩)
  apply bitVec_eq_of_toNat_eq
  rw [toNat_truncateBits, toNat_truncateBits, bvOfInt_ofNat_toNat]
  have h128 : b.toNat < Nat.pow 2 128 := b.isLt
  change Nat.mod (Nat.mod (Nat.mod b.toNat (Nat.pow 2 128)) (Nat.pow 2 128))
      (intWidthModulus wDst) =
    Nat.mod b.toNat (intWidthModulus wDst)
  rw [nat_mod_eq_of_lt h128, nat_mod_eq_of_lt h128]

/-- Negative signed-source `evalIntToIntCast` equation across all widths and
target signedness modes (e.g. negative `isize as usize`, `i8 as u64`,
`i128 as u128`), parameterized via abstract-modulus lemmas so Lean's kernel
never hits deep recursion on `Int.subNatNat (2^128) k`. -/
theorem evalIntToIntCast_signed_of_neg (wSrc wDst : IntWidth) (sDst : Bool)
    {b : BitVec 128}
    (hGe : intWidthHalfModulus wSrc ≤ b.toNat)
    (hLt : b.toNat < intWidthModulus wSrc) :
    evalIntToIntCast (.scalar ⟨wSrc, true, b⟩) (.int wDst sDst) =
      .ok (.scalar ⟨wDst, sDst,
        BitVec.ofNat 128
          (intWidthModulus wDst -
            (Nat.mod (intWidthModulus wSrc - b.toNat - 1)
              (intWidthModulus wDst) + 1))⟩) := by
  dsimp only [evalIntToIntCast, intLikeBits]
  rw [ite_bool_true rfl, decodeScalar_signed_of_ge_half hGe hLt]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨wDst, sDst, bv⟩)
  apply bitVec_eq_of_toNat_eq
  rw [bitVec128_ofNat_toNat_id (bvOfInt 128 (Int.negSucc (intWidthModulus wSrc - b.toNat - 1))),
      truncateBits_bvOfInt_negSucc_toNat]
  have hResLt :
      intWidthModulus wDst -
        (Nat.mod (intWidthModulus wSrc - b.toNat - 1) (intWidthModulus wDst) + 1) <
      Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le
      (Nat.sub_lt (intWidth_modulus_pos wDst) (Nat.zero_lt_succ _))
      (intWidthModulus_le_pow_128 wDst)
  change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt hResLt]

/-- Same-width signed cast (`isize as usize`, `i64 as u64`, `i128 as u128`)
preserves the underlying truncated bit-pattern verbatim with no sign case-split
needed at the call site. -/
theorem evalIntToIntCast_signed_same_width {wSrc wDst : IntWidth} (sDst : Bool)
    {b : BitVec 128}
    (hMod : intWidthModulus wSrc = intWidthModulus wDst)
    (hLt : b.toNat < intWidthModulus wSrc) :
    evalIntToIntCast (.scalar ⟨wSrc, true, b⟩) (.int wDst sDst) =
      .ok (.scalar ⟨wDst, sDst, b⟩) := by
  cases Nat.lt_or_ge b.toNat (intWidthHalfModulus wSrc) with
  | inl hNonneg =>
    rw [evalIntToIntCast_signed_of_nonneg wSrc wDst sDst hNonneg,
        truncateBits_of_toNat_lt (by rw [← hMod]; exact hLt)]
  | inr hNeg =>
    rw [evalIntToIntCast_signed_of_neg wSrc wDst sDst hNeg hLt, ← hMod]
    apply congrArg Except.ok
    apply congrArg (fun bv => Val.scalar ⟨wDst, sDst, bv⟩)
    apply bitVec_eq_of_toNat_eq
    have hDiffPos : 0 < intWidthModulus wSrc - b.toNat := Nat.sub_pos_of_lt hLt
    have hDiffPredLt : intWidthModulus wSrc - b.toNat - 1 < intWidthModulus wSrc :=
      Nat.lt_of_lt_of_le (Nat.sub_lt hDiffPos (Nat.zero_lt_succ 0))
        (Nat.sub_le (intWidthModulus wSrc) b.toNat)
    rw [nat_mod_eq_of_lt hDiffPredLt, Nat.sub_add_cancel hDiffPos]
    have hSubSelf : intWidthModulus wSrc - (intWidthModulus wSrc - b.toNat) = b.toNat := by
      have hAdd := Nat.sub_add_cancel (Nat.le_of_lt hLt)
      have hStep := congrArg (fun z => z - (intWidthModulus wSrc - b.toNat)) hAdd.symm
      rw [Nat.add_comm (intWidthModulus wSrc - b.toNat) b.toNat, Nat.add_sub_cancel] at hStep
      exact hStep
    rw [hSubSelf]
    change Nat.mod b.toNat (Nat.pow 2 128) = b.toNat
    exact nat_mod_eq_of_lt b.isLt

/-- `bool` to integer `evalIntToIntCast` equation across all widths and
signedness modes. -/
theorem evalIntToIntCast_bool (b : Bool) (wDst : IntWidth) (sDst : Bool) :
    evalIntToIntCast (.bool b) (.int wDst sDst) =
      .ok (.scalar ⟨wDst, sDst, BitVec.ofNat 128 (if b then 1 else 0)⟩) := by
  dsimp only [evalIntToIntCast, intLikeBits]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨wDst, sDst, bv⟩)
  apply truncateBits_of_toNat_lt
  cases b with
  | false => exact intWidth_modulus_pos wDst
  | true =>
    change Nat.mod 1 (Nat.pow 2 128) < intWidthModulus wDst
    cases wDst <;> decide

private theorem same_scalar_guard_false (w : IntWidth) (s : Bool) :
    (!(IntWidth.beq w w && (s == s))) = false := by
  have hw : IntWidth.beq w w = true := by cases w <;> rfl
  have hs : (s == s) = true := by cases s <;> rfl
  rw [hw, hs]
  rfl

/-- Width- and signedness-parametric `evalBinOp .bitAnd` closed form. -/
theorem evalBinOp_bitAnd_eq (w : IntWidth) (s : Bool) (b₁ b₂ : BitVec 128)
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .bitAnd (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.scalar ⟨w, s, truncateBits w (BitVec.ofNat 128 (Nat.land b₁.toNat b₂.toNat))⟩) := by
  dsimp only [evalBinOp, bvAnd]
  rw [ite_bool_false (b := BinOp.bitAnd.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w s),
      truncateBits_of_toNat_lt h₁, truncateBits_of_toNat_lt h₂]

/-- Width- and signedness-parametric `evalBinOp .bitOr` closed form. -/
theorem evalBinOp_bitOr_eq (w : IntWidth) (s : Bool) (b₁ b₂ : BitVec 128)
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .bitOr (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.scalar ⟨w, s, truncateBits w (BitVec.ofNat 128 (Nat.lor b₁.toNat b₂.toNat))⟩) := by
  dsimp only [evalBinOp, bvOr]
  rw [ite_bool_false (b := BinOp.bitOr.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w s),
      truncateBits_of_toNat_lt h₁, truncateBits_of_toNat_lt h₂]

/-- Width- and signedness-parametric `evalBinOp .bitXor` closed form. -/
theorem evalBinOp_bitXor_eq (w : IntWidth) (s : Bool) (b₁ b₂ : BitVec 128)
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .bitXor (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.scalar ⟨w, s, truncateBits w (BitVec.ofNat 128 (Nat.xor b₁.toNat b₂.toNat))⟩) := by
  dsimp only [evalBinOp, bvXor]
  rw [ite_bool_false (b := BinOp.bitXor.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w s),
      truncateBits_of_toNat_lt h₁, truncateBits_of_toNat_lt h₂]

/-- Width-parametric unsigned wrapping `.shl` closed form for any shift-amount
operand that decodes to its own `toNat`, whatever its signedness (eliminating
the `zetaHave` / `let` trap in `evalShiftOp`). -/
theorem evalBinOp_shl_unsigned_of_decode_eq (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) :
    evalBinOp .shl (.scalar ⟨w, false, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128
          (Nat.mod (Nat.shiftLeft b₁.toNat (Nat.mod b₂.toNat w.bitWidth))
            (intWidthModulus w))⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_true (b := BinOp.shl.isShift) rfl,
      decodeScalar_unsigned_of_lt h₁, h₂]
  dsimp only [evalShiftOp, intShiftLeft]
  rw [intEmod_ofNat]
  change (match truncateScalar w false
      (Int.ofNat (Nat.shiftLeft b₁.toNat (Nat.mod b₂.toNat w.bitWidth))) with
    | Except.error k => Except.error k
    | Except.ok (res, _) =>
      if (Int.ofNat (Nat.mod b₂.toNat w.bitWidth) != Int.ofNat b₂.toNat) && false then
        Except.error FaultKind.undefined
      else Except.ok (Val.scalar res)) = _
  rw [truncateScalar_unsigned_eq]
  dsimp only
  rw [ite_bool_false (Bool.and_false _)]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨w, false, bv⟩)
  apply bitVec_eq_of_toNat_eq
  rw [truncateBits_bvOfInt_ofNat_toNat]
  have hResLt :
      Nat.mod (Nat.shiftLeft b₁.toNat (Nat.mod b₂.toNat w.bitWidth)) (intWidthModulus w) <
        Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le (Nat.mod_lt _ (intWidth_modulus_pos w))
      (intWidthModulus_le_pow_128 w)
  change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt hResLt]

/-- Width-parametric unsigned wrapping `.shl` closed form (eliminating the
`zetaHave` / `let` trap in `evalShiftOp`). -/
theorem evalBinOp_shl_unsigned_eq (w rw_ : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus rw_) :
    evalBinOp .shl (.scalar ⟨w, false, b₁⟩) (.scalar ⟨rw_, false, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128
          (Nat.mod (Nat.shiftLeft b₁.toNat (Nat.mod b₂.toNat w.bitWidth))
            (intWidthModulus w))⟩) :=
  evalBinOp_shl_unsigned_of_decode_eq w rw_ false h₁ (decodeScalar_unsigned_of_lt h₂)

/-- Width-parametric unsigned wrapping `.shl` closed form for a non-negative
signed shift amount, such as the `i32` that an untyped Rust literal in
`x << 4` defaults to. -/
theorem evalBinOp_shl_unsigned_signed_rhs_eq (w rw_ : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthHalfModulus rw_) :
    evalBinOp .shl (.scalar ⟨w, false, b₁⟩) (.scalar ⟨rw_, true, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128
          (Nat.mod (Nat.shiftLeft b₁.toNat (Nat.mod b₂.toNat w.bitWidth))
            (intWidthModulus w))⟩) :=
  evalBinOp_shl_unsigned_of_decode_eq w rw_ true h₁ (decodeScalar_signed_of_lt_half h₂)

/-- Width-parametric unsigned `.shr` closed form for any shift-amount operand
that decodes to its own `toNat`, whatever its signedness (eliminating the
`zetaHave` / `let` trap in `evalShiftOp`). -/
theorem evalBinOp_shr_unsigned_of_decode_eq (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) :
    evalBinOp .shr (.scalar ⟨w, false, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128
          (Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth))⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_true (b := BinOp.shr.isShift) rfl,
      decodeScalar_unsigned_of_lt h₁, h₂]
  dsimp only [evalShiftOp, intShiftRight]
  rw [intEmod_ofNat]
  change (match truncateScalar w false
      (Int.ofNat (Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth))) with
    | Except.error k => Except.error k
    | Except.ok (res, _) =>
      if (Int.ofNat (Nat.mod b₂.toNat w.bitWidth) != Int.ofNat b₂.toNat) && false then
        Except.error FaultKind.undefined
      else Except.ok (Val.scalar res)) = _
  rw [truncateScalar_unsigned_eq]
  dsimp only
  rw [ite_bool_false (Bool.and_false _)]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨w, false, bv⟩)
  apply bitVec_eq_of_toNat_eq
  rw [truncateBits_bvOfInt_ofNat_toNat]
  have hLt : Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth) < intWidthModulus w :=
    Nat.lt_of_le_of_lt (Nat.shiftRight_le _ _) h₁
  have h128 : Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth) < Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le hLt (intWidthModulus_le_pow_128 w)
  rw [nat_mod_eq_of_lt hLt]
  change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt h128]

/-- Width-parametric unsigned wrapping `.shr` closed form (eliminating the
`zetaHave` / `let` trap in `evalShiftOp`). -/
theorem evalBinOp_shr_unsigned_eq (w rw_ : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus rw_) :
    evalBinOp .shr (.scalar ⟨w, false, b₁⟩) (.scalar ⟨rw_, false, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128
          (Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth))⟩) :=
  evalBinOp_shr_unsigned_of_decode_eq w rw_ false h₁ (decodeScalar_unsigned_of_lt h₂)

/-- Width-parametric unsigned `.shr` closed form for a non-negative signed
shift amount, such as the `i32` that an untyped Rust literal in `b >> 4`
defaults to. -/
theorem evalBinOp_shr_unsigned_signed_rhs_eq (w rw_ : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthHalfModulus rw_) :
    evalBinOp .shr (.scalar ⟨w, false, b₁⟩) (.scalar ⟨rw_, true, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128
          (Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth))⟩) :=
  evalBinOp_shr_unsigned_of_decode_eq w rw_ true h₁ (decodeScalar_signed_of_lt_half h₂)

/-- Width-parametric unsigned wrapping `.add` closed form across all six widths
(including `u128` and `usize`). -/
theorem evalBinOp_add_unsigned_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .add (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128 (Nat.mod (b₁.toNat + b₂.toNat) (intWidthModulus w))⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_false (b := BinOp.add.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w false),
      decodeScalar_unsigned_of_lt h₁, decodeScalar_unsigned_of_lt h₂]
  dsimp only [evalArithOp]
  have hSum : Int.ofNat b₁.toNat + Int.ofNat b₂.toNat = Int.ofNat (b₁.toNat + b₂.toNat) := rfl
  rw [ite_bool_false (b := (false && _)) rfl,
      ite_bool_false (b := (false && false && _)) rfl,
      hSum, truncateScalar_unsigned_eq]
  dsimp only
  rw [ite_bool_false (b := (_ && BinOp.add.isUnchecked)) (Bool.and_false _),
      ite_bool_false (b := BinOp.add.isOverflowing) rfl]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨w, false, bv⟩)
  apply bitVec_eq_of_toNat_eq
  rw [truncateBits_bvOfInt_ofNat_toNat]
  have h128 : Nat.mod (b₁.toNat + b₂.toNat) (intWidthModulus w) < Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le (Nat.mod_lt _ (intWidth_modulus_pos w))
      (intWidthModulus_le_pow_128 w)
  change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt h128]

/-- Width-parametric scalar comparison closed forms (`eq`, `ne`, `lt`, `le`,
`gt`, `ge`) across all widths and signedness modes. -/
theorem evalBinOp_cmp_eq (w : IntWidth) (s : Bool) (b₁ b₂ : BitVec 128) :
    evalBinOp .eq (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.bool (decodeScalar ⟨w, s, b₁⟩ == decodeScalar ⟨w, s, b₂⟩)) ∧
    evalBinOp .ne (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.bool (decodeScalar ⟨w, s, b₁⟩ != decodeScalar ⟨w, s, b₂⟩)) ∧
    evalBinOp .lt (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.bool (decide (decodeScalar ⟨w, s, b₁⟩ < decodeScalar ⟨w, s, b₂⟩))) ∧
    evalBinOp .le (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.bool (decide (decodeScalar ⟨w, s, b₁⟩ ≤ decodeScalar ⟨w, s, b₂⟩))) ∧
    evalBinOp .gt (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.bool (decide (decodeScalar ⟨w, s, b₁⟩ > decodeScalar ⟨w, s, b₂⟩))) ∧
    evalBinOp .ge (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.bool (decide (decodeScalar ⟨w, s, b₁⟩ ≥ decodeScalar ⟨w, s, b₂⟩))) := by
  have hG := same_scalar_guard_false w s
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.eq.isShift) rfl, ite_bool_false hG]
  · dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.ne.isShift) rfl, ite_bool_false hG]
  · dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.lt.isShift) rfl, ite_bool_false hG]
  · dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.le.isShift) rfl, ite_bool_false hG]
  · dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.gt.isShift) rfl, ite_bool_false hG]
  · dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.ge.isShift) rfl, ite_bool_false hG]

/-! ## Width- and Signedness-Parametric Arithmetic and Shift Equations

`evalBinOp_{add,sub,mul,shl,shr}_eq` state each operation once for every width
and signedness in terms of `decodeScalar`, so a proof can rewrite with the
`decodeScalar_*` lemmas above instead of unfolding `evalArithOp`,
`evalShiftOp`, or `truncateScalar`. The `_unsigned` forms give closed `Nat`
results; the `Unchecked` forms discharge the overflow fault from a bound. -/

/-- Width- and signedness-parametric wrapping `.add` in terms of the decoded
operands. -/
theorem evalBinOp_add_eq (w : IntWidth) (s : Bool) (b₁ b₂ : BitVec 128) :
    evalBinOp .add (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.scalar ⟨w, s, truncateBits w (bvOfInt 128
        (decodeScalar ⟨w, s, b₁⟩ + decodeScalar ⟨w, s, b₂⟩))⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_false (b := BinOp.add.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w s)]
  dsimp only [evalArithOp]
  cases s with
  | false =>
    rw [ite_bool_false (b := (false && _)) rfl,
        ite_bool_false (b := (false && false && _)) rfl,
        truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.add.isUnchecked)) (Bool.and_false _),
        ite_bool_false (b := BinOp.add.isOverflowing) rfl]
  | true =>
    rw [ite_bool_false (b := (false && _)) rfl,
        ite_bool_false (b := (true && false && _)) rfl,
        truncateScalar_signed_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.add.isUnchecked)) (Bool.and_false _),
        ite_bool_false (b := BinOp.add.isOverflowing) rfl]

/-- Width- and signedness-parametric wrapping `.sub` in terms of the decoded
operands. -/
theorem evalBinOp_sub_eq (w : IntWidth) (s : Bool) (b₁ b₂ : BitVec 128) :
    evalBinOp .sub (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.scalar ⟨w, s, truncateBits w (bvOfInt 128
        (decodeScalar ⟨w, s, b₁⟩ - decodeScalar ⟨w, s, b₂⟩))⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_false (b := BinOp.sub.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w s)]
  dsimp only [evalArithOp]
  cases s with
  | false =>
    rw [ite_bool_false (b := (false && _)) rfl,
        ite_bool_false (b := (false && false && _)) rfl,
        truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.sub.isUnchecked)) (Bool.and_false _),
        ite_bool_false (b := BinOp.sub.isOverflowing) rfl]
  | true =>
    rw [ite_bool_false (b := (false && _)) rfl,
        ite_bool_false (b := (true && false && _)) rfl,
        truncateScalar_signed_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.sub.isUnchecked)) (Bool.and_false _),
        ite_bool_false (b := BinOp.sub.isOverflowing) rfl]

/-- Width- and signedness-parametric wrapping `.mul` in terms of the decoded
operands. -/
theorem evalBinOp_mul_eq (w : IntWidth) (s : Bool) (b₁ b₂ : BitVec 128) :
    evalBinOp .mul (.scalar ⟨w, s, b₁⟩) (.scalar ⟨w, s, b₂⟩) =
      .ok (.scalar ⟨w, s, truncateBits w (bvOfInt 128
        (decodeScalar ⟨w, s, b₁⟩ * decodeScalar ⟨w, s, b₂⟩))⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_false (b := BinOp.mul.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w s)]
  dsimp only [evalArithOp]
  cases s with
  | false =>
    rw [ite_bool_false (b := (false && _)) rfl,
        ite_bool_false (b := (false && false && _)) rfl,
        truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.mul.isUnchecked)) (Bool.and_false _),
        ite_bool_false (b := BinOp.mul.isOverflowing) rfl]
  | true =>
    rw [ite_bool_false (b := (false && _)) rfl,
        ite_bool_false (b := (true && false && _)) rfl,
        truncateScalar_signed_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.mul.isUnchecked)) (Bool.and_false _),
        ite_bool_false (b := BinOp.mul.isOverflowing) rfl]

/-- Width- and signedness-parametric `.shl` in terms of the decoded
operands; the shift amount is reduced modulo the bit width. -/
theorem evalBinOp_shl_eq (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) (b₂ : BitVec 128) :
    evalBinOp .shl (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, s, truncateBits w (bvOfInt 128
        (intShiftLeft (decodeScalar ⟨w, s, b₁⟩)
          (intEmod (decodeScalar ⟨rw_, rs, b₂⟩)
            (Int.ofNat w.bitWidth)).toNat))⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_true (b := BinOp.shl.isShift) rfl]
  dsimp only [evalShiftOp]
  cases s with
  | false =>
    rw [truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.shl.isUnchecked)) (Bool.and_false _)]
  | true =>
    rw [truncateScalar_signed_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.shl.isUnchecked)) (Bool.and_false _)]

/-- Width- and signedness-parametric `.shr` in terms of the decoded
operands; the shift amount is reduced modulo the bit width. -/
theorem evalBinOp_shr_eq (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) (b₂ : BitVec 128) :
    evalBinOp .shr (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, s, truncateBits w (bvOfInt 128
        (intShiftRight (decodeScalar ⟨w, s, b₁⟩)
          (intEmod (decodeScalar ⟨rw_, rs, b₂⟩)
            (Int.ofNat w.bitWidth)).toNat))⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_true (b := BinOp.shr.isShift) rfl]
  dsimp only [evalShiftOp]
  cases s with
  | false =>
    rw [truncateScalar_unsigned_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.shr.isUnchecked)) (Bool.and_false _)]
  | true =>
    rw [truncateScalar_signed_eq]
    dsimp only
    rw [ite_bool_false (b := (_ && BinOp.shr.isUnchecked)) (Bool.and_false _)]

/-- Width-parametric unsigned wrapping `.mul` closed form across all six
widths (including `u128` and `usize`). -/
theorem evalBinOp_mul_unsigned_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .mul (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128
          (Nat.mod (b₁.toNat * b₂.toNat) (intWidthModulus w))⟩) := by
  rw [evalBinOp_mul_eq, decodeScalar_unsigned_of_lt h₁,
    decodeScalar_unsigned_of_lt h₂]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨w, false, bv⟩)
  apply bitVec_eq_of_toNat_eq
  rw [show Int.ofNat b₁.toNat * Int.ofNat b₂.toNat =
      Int.ofNat (b₁.toNat * b₂.toNat) from rfl,
    truncateBits_bvOfInt_ofNat_toNat]
  have h128 :
      Nat.mod (b₁.toNat * b₂.toNat) (intWidthModulus w) < Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le (Nat.mod_lt _ (intWidth_modulus_pos w))
      (intWidthModulus_le_pow_128 w)
  change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt h128]

/-- Width-parametric unsigned wrapping `.sub` closed form across all six
widths: `b₁ - b₂` wraps to `(b₁ + (M - b₂)) mod M` with `M` the modulus. -/
theorem evalBinOp_sub_unsigned_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .sub (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.scalar ⟨w, false,
        BitVec.ofNat 128 (Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat))
          (intWidthModulus w))⟩) := by
  rw [evalBinOp_sub_eq, decodeScalar_unsigned_of_lt h₁,
    decodeScalar_unsigned_of_lt h₂]
  apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨w, false, bv⟩)
  apply bitVec_eq_of_toNat_eq
  have hM := intWidth_modulus_pos w
  have h128 : Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat))
      (intWidthModulus w) < Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le (Nat.mod_lt _ hM) (intWidthModulus_le_pow_128 w)
  change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt h128]
  have hb₂M : b₂.toNat ≤ intWidthModulus w := Nat.le_of_lt h₂
  cases Nat.lt_or_ge b₁.toNat b₂.toNat with
  | inr hle =>
    have e₁ : b₁.toNat + (intWidthModulus w - b₂.toNat) =
        b₁.toNat - b₂.toNat + b₂.toNat + (intWidthModulus w - b₂.toNat) := by
      rw [Nat.sub_add_cancel hle]
    have e₂ : b₁.toNat - b₂.toNat + b₂.toNat + (intWidthModulus w - b₂.toNat) =
        b₁.toNat - b₂.toNat + intWidthModulus w := by
      rw [Nat.add_assoc, Nat.add_comm b₂.toNat, Nat.sub_add_cancel hb₂M]
    rw [int_ofNat_sub_of_le hle, truncateBits_bvOfInt_ofNat_toNat, e₁.trans e₂]
    exact (Nat.add_mod_right _ _).symm
  | inl hlt =>
    rw [int_ofNat_sub_of_lt hlt, truncateBits_bvOfInt_negSucc_toNat]
    have hd : b₂.toNat - b₁.toNat - 1 < intWidthModulus w :=
      Nat.lt_of_le_of_lt (Nat.le_trans (Nat.sub_le _ _) (Nat.sub_le _ _)) h₂
    rw [nat_mod_eq_of_lt hd, Nat.sub_add_cancel (Nat.sub_pos_of_lt hlt)]
    have hSum : b₂.toNat - b₁.toNat +
        (b₁.toNat + (intWidthModulus w - b₂.toNat)) = intWidthModulus w := by
      rw [← Nat.add_assoc, Nat.sub_add_cancel (Nat.le_of_lt hlt), Nat.add_comm,
        Nat.sub_add_cancel hb₂M]
    have hLtM :
        b₁.toNat + (intWidthModulus w - b₂.toNat) < intWidthModulus w := by
      have h := Nat.lt_add_of_pos_left
        (n := b₁.toNat + (intWidthModulus w - b₂.toNat)) (Nat.sub_pos_of_lt hlt)
      rw [hSum] at h
      exact h
    rw [nat_mod_eq_of_lt hLtM]
    exact (Nat.sub_eq_of_eq_add (by rw [Nat.add_comm]; exact hSum.symm))

private theorem int_ofNat_not_lt_zero (n : Nat) : ¬ (Int.ofNat n < 0) :=
  fun h => nomatch h

private theorem int_ofNat_not_ge_pow128 {n : Nat} (h : n < Nat.pow 2 128) :
    ¬ (Int.ofNat n ≥ HPow.hPow (2 : Int) 128) := by
  intro hGe
  have hPow : HPow.hPow (2 : Int) 128 =
      Int.ofNat (Nat.succ (Nat.pow 2 128 - 1)) := by decide
  rw [hPow] at hGe
  change Int.NonNeg
    (Int.subNatNat n (Nat.succ (Nat.pow 2 128 - 1))) at hGe
  have hS : Nat.succ (Nat.pow 2 128 - 1) = Nat.pow 2 128 := by decide
  rw [hS] at hGe
  unfold Int.subNatNat at hGe
  cases hSub : Nat.pow 2 128 - n with
  | zero => exact Nat.not_le_of_gt h (Nat.le_of_sub_eq_zero hSub)
  | succ k => rw [hSub] at hGe; nomatch hGe

/-- A natural number below the unsigned modulus round-trips through
`truncateScalar` without overflow or loss. -/
private theorem unsigned_in_range {w : IntWidth} {n : Nat}
    (h : n < intWidthModulus w) :
    truncateBits w (bvOfInt 128 (Int.ofNat n)) = BitVec.ofNat 128 n ∧
      ((decide (Int.ofNat n < 0) ||
          decide (Int.ofNat n ≥ HPow.hPow (2 : Int) 128)) ||
        (truncateBits w (bvOfInt 128 (Int.ofNat n)) !=
          bvOfInt 128 (Int.ofNat n))) = false := by
  have h128 : n < Nat.pow 2 128 :=
    Nat.lt_of_lt_of_le h (intWidthModulus_le_pow_128 w)
  have hBv : bvOfInt 128 (Int.ofNat n) = BitVec.ofNat 128 n := by
    apply bitVec_eq_of_toNat_eq
    rw [bvOfInt_ofNat_toNat]
    change Nat.mod n (Nat.pow 2 128) = Nat.mod n (Nat.pow 2 128)
    rfl
  have hTr : truncateBits w (bvOfInt 128 (Int.ofNat n)) =
      bvOfInt 128 (Int.ofNat n) := by
    apply truncateBits_of_toNat_lt
    rw [bvOfInt_ofNat_toNat, nat_mod_eq_of_lt h128]
    exact h
  refine ⟨hTr.trans hBv, ?_⟩
  rw [hTr, decide_eq_false (int_ofNat_not_lt_zero n),
    decide_eq_false (int_ofNat_not_ge_pow128 h128), bne_self_eq_false]
  rfl

/-- Unsigned `.addUnchecked` without overflow, across all six widths. -/
theorem evalBinOp_addUnchecked_unsigned_of_lt (w : IntWidth)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : b₂.toNat < intWidthModulus w)
    (h : b₁.toNat + b₂.toNat < intWidthModulus w) :
    evalBinOp .addUnchecked (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 (b₁.toNat + b₂.toNat)⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_false (b := BinOp.addUnchecked.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w false),
      decodeScalar_unsigned_of_lt h₁, decodeScalar_unsigned_of_lt h₂]
  dsimp only [evalArithOp]
  let ⟨hEq, hOk⟩ := unsigned_in_range h
  rw [ite_bool_false (b := (false && _)) rfl,
      ite_bool_false (b := (false && false && _)) rfl,
      show Int.ofNat b₁.toNat + Int.ofNat b₂.toNat =
        Int.ofNat (b₁.toNat + b₂.toNat) from rfl,
      truncateScalar_unsigned_eq]
  dsimp only
  rw [ite_bool_false (b := false) rfl, hOk,
      ite_bool_false (b := (false && _)) rfl,
      ite_bool_false (b := BinOp.addUnchecked.isOverflowing) rfl, hEq]

/-- Unsigned `.mulUnchecked` without overflow, across all six widths. -/
theorem evalBinOp_mulUnchecked_unsigned_of_lt (w : IntWidth)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : b₂.toNat < intWidthModulus w)
    (h : b₁.toNat * b₂.toNat < intWidthModulus w) :
    evalBinOp .mulUnchecked (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 (b₁.toNat * b₂.toNat)⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_false (b := BinOp.mulUnchecked.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w false),
      decodeScalar_unsigned_of_lt h₁, decodeScalar_unsigned_of_lt h₂]
  dsimp only [evalArithOp]
  let ⟨hEq, hOk⟩ := unsigned_in_range h
  rw [ite_bool_false (b := (false && _)) rfl,
      ite_bool_false (b := (false && false && _)) rfl,
      show Int.ofNat b₁.toNat * Int.ofNat b₂.toNat =
        Int.ofNat (b₁.toNat * b₂.toNat) from rfl,
      truncateScalar_unsigned_eq]
  dsimp only
  rw [ite_bool_false (b := false) rfl, hOk,
      ite_bool_false (b := (false && _)) rfl,
      ite_bool_false (b := BinOp.mulUnchecked.isOverflowing) rfl, hEq]

/-- Unsigned `.subUnchecked` without underflow, across all six widths. -/
theorem evalBinOp_subUnchecked_unsigned_of_le (w : IntWidth)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : b₂.toNat < intWidthModulus w)
    (h : b₂.toNat ≤ b₁.toNat) :
    evalBinOp .subUnchecked (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 (b₁.toNat - b₂.toNat)⟩) := by
  dsimp only [evalBinOp]
  rw [ite_bool_false (b := BinOp.subUnchecked.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w false),
      decodeScalar_unsigned_of_lt h₁, decodeScalar_unsigned_of_lt h₂]
  dsimp only [evalArithOp]
  let ⟨hEq, hOk⟩ := unsigned_in_range
    (Nat.lt_of_le_of_lt (Nat.sub_le b₁.toNat b₂.toNat) h₁)
  rw [ite_bool_false (b := (false && _)) rfl,
      ite_bool_false (b := (false && false && _)) rfl,
      int_ofNat_sub_of_le h,
      truncateScalar_unsigned_eq]
  dsimp only
  rw [ite_bool_false (b := false) rfl, hOk,
      ite_bool_false (b := (false && _)) rfl,
      ite_bool_false (b := BinOp.subUnchecked.isOverflowing) rfl, hEq]

/-! ## Overflow-Checked Arithmetic, Signed Shifts, Unchecked Shifts, Signed
Arithmetic & Comparisons, and `CoreCallOp.numDivCeil` Closed Forms -/

private theorem nat_mod_lt (a : Nat) {b : Nat} (h : 0 < b) : Nat.mod a b < b := Nat.mod_lt a h
private theorem nat_add_mod_right (a b : Nat) : Nat.mod (a + b) b = Nat.mod a b := Nat.add_mod_right a b
private theorem nat_zero_mod (b : Nat) : Nat.mod 0 b = 0 := Nat.zero_mod b
private theorem nat_lt_of_add_lt_add_right {a b c : Nat} (h : a + c < b + c) : a < b := by
  induction c with
  | zero => rw [Nat.add_zero, Nat.add_zero] at h; exact h
  | succ c ih => rw [Nat.add_succ, Nat.add_succ] at h; exact ih (Nat.lt_of_succ_lt_succ h)
private theorem nat_sub_sub_self_local {a b : Nat} (h : b ≤ a) : a - (a - b) = b := by
  have hStep := congrArg (fun z => z - (a - b)) (Nat.sub_add_cancel h).symm
  rw [Nat.add_comm (a - b) b, Nat.add_sub_cancel] at hStep; exact hStep
private theorem int_ofNat_le_iff (a b : Nat) : (Int.ofNat a ≤ Int.ofNat b) ↔ a ≤ b := by
  refine ⟨fun hLe => ?_, fun hLe => by change Int.NonNeg _; rw [int_ofNat_sub_of_le hLe]; exact Int.NonNeg.mk _⟩
  have hN : Int.NonNeg (Int.ofNat b - Int.ofNat a) := hLe
  cases Nat.lt_or_ge b a with | inr hGe => exact hGe | inl hLt => rw [int_ofNat_sub_of_lt hLt] at hN; nomatch hN
private theorem int_ofNat_lt_iff (a b : Nat) : (Int.ofNat a < Int.ofNat b) ↔ a < b := int_ofNat_le_iff (Nat.succ a) b
private theorem int_negSucc_le_ofNat (m n : Nat) : Int.negSucc m ≤ Int.ofNat n := Int.NonNeg.mk (n + Nat.succ m)
private theorem int_negSucc_lt_ofNat (m n : Nat) : Int.negSucc m < Int.ofNat n := by
  change Int.NonNeg (Int.ofNat n - (Int.negSucc m + 1)); cases m <;> exact Int.NonNeg.mk _
private theorem int_not_ofNat_le_negSucc (n m : Nat) : ¬ (Int.ofNat n ≤ Int.negSucc m) := by intro h; cases n <;> nomatch h
private theorem int_not_ofNat_lt_negSucc (n m : Nat) : ¬ (Int.ofNat n < Int.negSucc m) := fun h => nomatch h
private theorem int_negSucc_le_negSucc_iff (m n : Nat) : (Int.negSucc m ≤ Int.negSucc n) ↔ n ≤ m := by
  refine ⟨fun h => ?_, fun h => by change Int.NonNeg (Int.subNatNat _ _); rw [int_subNatNat_of_le _ _ (Nat.succ_le_succ h)]; exact Int.NonNeg.mk _⟩
  change Int.NonNeg (Int.subNatNat (Nat.succ m) (Nat.succ n)) at h
  cases Nat.lt_or_ge m n with | inr hGe => exact hGe | inl hLt => rw [int_subNatNat_of_lt _ _ (Nat.succ_lt_succ hLt)] at h; nomatch h
private theorem int_negSucc_lt_negSucc_iff (m n : Nat) : (Int.negSucc m < Int.negSucc n) ↔ n < m := by
  cases m with
  | zero => constructor <;> (intro h; nomatch h)
  | succ m' => change (Int.negSucc m' ≤ Int.negSucc n) ↔ n < m' + 1; exact (int_negSucc_le_negSucc_iff m' n).trans ⟨Nat.lt_succ_of_le, Nat.le_of_lt_succ⟩
private theorem int_neg_ofNat_pos {n : Nat} (h : 0 < n) : Neg.neg (Int.ofNat n) = Int.negSucc (n - 1) := by
  cases n with | zero => exact False.elim (Nat.lt_irrefl 0 h) | succ _ => rfl
private theorem bne_true_of_ne {α : Type} [BEq α] [LawfulBEq α] {a b : α} (h : a ≠ b) : (a != b) = true := by
  change (!(a == b)) = true; cases hEq : (a == b) with | false => rfl | true => exact False.elim (h (eq_of_beq hEq))
private theorem int_bne_self_false (x : Int) : (x != x) = false := by change (!decide (x = x)) = false; rw [decide_eq_true rfl]; rfl
private theorem int_bne_true_of_ne {x y : Int} (h : x ≠ y) : (x != y) = true := by change (!decide (x = y)) = true; rw [decide_eq_false h]; rfl
private theorem decide_eq_of_iff {P Q : Prop} [Decidable P] [Decidable Q] (h : P ↔ Q) : decide P = decide Q := by
  cases hQ : decide Q with | true => exact decide_eq_true (h.2 (of_decide_eq_true hQ)) | false => exact decide_eq_false (fun hp => of_decide_eq_false hQ (h.1 hp))
private theorem signExtendBits_lt_half (w : IntWidth) (b : BitVec 128) : signExtendBits w b < Int.ofNat (intWidthHalfModulus w) := by
  cases Nat.lt_or_ge (Nat.mod b.toNat (intWidthModulus w)) (intWidthHalfModulus w) with
  | inl hLt => rw [signExtendBits_eq_of_lt_half w b hLt]; exact (int_ofNat_lt_iff _ _).2 hLt
  | inr hGe => rw [signExtendBits_eq_of_ge_half w b hGe]; exact int_negSucc_lt_ofNat _ _
private theorem signExtendBits_ge_neg_half (w : IntWidth) (b : BitVec 128) : Neg.neg (Int.ofNat (intWidthHalfModulus w)) ≤ signExtendBits w b := by
  rw [int_neg_ofNat_pos (intWidthHalfModulus_pos w)]
  cases Nat.lt_or_ge (Nat.mod b.toNat (intWidthModulus w)) (intWidthHalfModulus w) with
  | inl hLt => rw [signExtendBits_eq_of_lt_half w b hLt]; exact int_negSucc_le_ofNat _ _
  | inr hGe =>
    rw [signExtendBits_eq_of_ge_half w b hGe]; apply (int_negSucc_le_negSucc_iff _ _).2
    have h1 := Nat.sub_le_sub_left hGe (intWidthModulus w)
    have h2 : intWidthModulus w - intWidthHalfModulus w = intWidthHalfModulus w := by rw [intWidthModulus_eq_half_add_half w, Nat.add_sub_cancel]
    rw [h2] at h1; exact Nat.sub_le_sub_right h1 1

/-- Exact unsigned overflow-flag characterization across all six widths:
`hostOverflow || lossy` holds iff `result < 0` or `result ≥ intWidthModulus w`.
-/
theorem unsigned_overflow_flag_eq (w : IntWidth) (result : Int) :
    ((decide (result < 0) || decide (result ≥ HPow.hPow (2 : Int) 128)) ||
      (truncateBits w (bvOfInt 128 result) != bvOfInt 128 result)) =
      decide (result < 0 ∨ result ≥ Int.ofNat (intWidthModulus w)) := by
  cases result with
  | negSucc m => have hLt0 : Int.negSucc m < 0 := int_negSucc_lt_ofNat m 0; rw [decide_eq_true hLt0, Bool.true_or, Bool.true_or, decide_eq_true (Or.inl hLt0)]
  | ofNat n =>
    cases Nat.lt_or_ge n (intWidthModulus w) with
    | inl hLt =>
      rw [(unsigned_in_range hLt).2]; apply (decide_eq_false _).symm; intro hOr
      cases hOr with | inl h0 => exact int_ofNat_not_lt_zero n h0 | inr hGe => exact Nat.not_le_of_gt hLt ((int_ofNat_le_iff _ _).1 hGe)
    | inr hGe =>
      rw [decide_eq_true (Or.inr ((int_ofNat_le_iff _ _).2 hGe))]
      cases Nat.lt_or_ge n (Nat.pow 2 128) with
      | inr hGe128 => rw [show HPow.hPow (2 : Int) 128 = Int.ofNat (Nat.pow 2 128) from by decide, decide_eq_true ((int_ofNat_le_iff _ _).2 hGe128), Bool.or_true, Bool.true_or]
      | inl hLt128 =>
        have hNe : truncateBits w (bvOfInt 128 (Int.ofNat n)) ≠ bvOfInt 128 (Int.ofNat n) := by
          intro hEq; have hToNat := congrArg BitVec.toNat hEq
          rw [truncateBits_bvOfInt_ofNat_toNat, bvOfInt_ofNat_toNat, nat_mod_eq_of_lt hLt128] at hToNat
          have hModLt := nat_mod_lt n (intWidth_modulus_pos w); rw [hToNat] at hModLt; exact Nat.not_le_of_gt hModLt hGe
        rw [bne_true_of_ne hNe, Bool.or_true]

private theorem signed_overflow_congr (w : IntWidth) {x y : Int} (h : x = y) :
    decide (x < Neg.neg (Int.ofNat (intWidthHalfModulus w)) ∨ x ≥ Int.ofNat (intWidthHalfModulus w)) =
      decide (y < Neg.neg (Int.ofNat (intWidthHalfModulus w)) ∨ y ≥ Int.ofNat (intWidthHalfModulus w)) := by rw [h]
private theorem signed_ofNat_overflow_decide (w : IntWidth) (n : Nat) :
    decide (Int.ofNat n < Neg.neg (Int.ofNat (intWidthHalfModulus w)) ∨
      Int.ofNat n ≥ Int.ofNat (intWidthHalfModulus w)) = decide (intWidthHalfModulus w ≤ n) := by
  rw [int_neg_ofNat_pos (intWidthHalfModulus_pos w)]
  cases Nat.lt_or_ge n (intWidthHalfModulus w) with
  | inl hLt =>
    rw [decide_eq_false (Nat.not_le_of_gt hLt)]; apply decide_eq_false; intro hOr
    cases hOr with | inl h0 => exact int_not_ofNat_lt_negSucc n _ h0 | inr hG => exact Nat.not_le_of_gt hLt ((int_ofNat_le_iff _ _).1 hG)
  | inr hGe => rw [decide_eq_true hGe, decide_eq_true (Or.inr ((int_ofNat_le_iff _ _).2 hGe))]
private theorem signed_negSucc_overflow_decide (w : IntWidth) (m : Nat) :
    decide (Int.negSucc m < Neg.neg (Int.ofNat (intWidthHalfModulus w)) ∨
      Int.negSucc m ≥ Int.ofNat (intWidthHalfModulus w)) = decide (intWidthHalfModulus w ≤ m) := by
  have hHalfPos := intWidthHalfModulus_pos w; rw [int_neg_ofNat_pos hHalfPos]
  cases Nat.lt_or_ge m (intWidthHalfModulus w) with
  | inl hLt =>
    rw [decide_eq_false (Nat.not_le_of_gt hLt)]; apply decide_eq_false; intro hOr
    cases hOr with
    | inl hN => exact Nat.not_le_of_gt ((int_negSucc_lt_negSucc_iff _ _).1 hN) (Nat.le_sub_one_of_lt hLt)
    | inr hG => exact int_not_ofNat_le_negSucc _ m hG
  | inr hGe =>
    have hLtN : Int.negSucc m < Int.negSucc (intWidthHalfModulus w - 1) :=
      (int_negSucc_lt_negSucc_iff _ _).2 (Nat.lt_of_lt_of_le (Nat.sub_lt hHalfPos (Nat.zero_lt_succ 0)) hGe)
    rw [decide_eq_true hGe, decide_eq_true (Or.inl hLtN)]
private theorem signed_subNatNat_in_range (w : IntWidth) {a b : Nat}
    (ha : a < intWidthHalfModulus w) (hb : b ≤ intWidthHalfModulus w) :
    decide (Int.subNatNat a b < Neg.neg (Int.ofNat (intWidthHalfModulus w)) ∨
      Int.subNatNat a b ≥ Int.ofNat (intWidthHalfModulus w)) = false := by
  cases Nat.lt_or_ge a b with
  | inr hGe => rw [int_subNatNat_of_le a b hGe, signed_ofNat_overflow_decide]; exact decide_eq_false (Nat.not_le_of_gt (Nat.lt_of_le_of_lt (Nat.sub_le _ _) ha))
  | inl hLt =>
    rw [int_subNatNat_of_lt a b hLt, signed_negSucc_overflow_decide]
    exact decide_eq_false (Nat.not_le_of_gt (Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.sub_pos_of_lt hLt) (Nat.zero_lt_succ 0)) (Nat.le_trans (Nat.sub_le b a) hb)))
private theorem signed_negOfNat_overflow_decide (w : IntWidth) (p : Nat) :
    decide (Int.negOfNat p < Neg.neg (Int.ofNat (intWidthHalfModulus w)) ∨
      Int.negOfNat p ≥ Int.ofNat (intWidthHalfModulus w)) = decide (intWidthHalfModulus w < p) := by
  cases p with
  | zero =>
    rw [signed_overflow_congr w (show Int.negOfNat 0 = Int.ofNat 0 from rfl), signed_ofNat_overflow_decide,
        decide_eq_false (Nat.not_le_of_gt (intWidthHalfModulus_pos w)), decide_eq_false (Nat.not_lt_zero _)]
  | succ p' =>
    rw [signed_overflow_congr w (show Int.negOfNat (p' + 1) = Int.negSucc p' from rfl), signed_negSucc_overflow_decide]
    exact decide_eq_of_iff ⟨Nat.lt_succ_of_le, Nat.le_of_lt_succ⟩

/-- Exact signed overflow-flag characterization across all six widths:
`hostOverflow || lossy` holds iff `result < -2^(bits-1)` or
`result ≥ 2^(bits-1)`. -/
theorem signed_overflow_flag_eq (w : IntWidth) (result : Int) :
    ((decide (result < Neg.neg (HPow.hPow (2 : Int) 127)) ||
        decide (result ≥ HPow.hPow (2 : Int) 127)) ||
      (signExtendBits w (truncateBits w (bvOfInt 128 result)) != bvToInt (bvOfInt 128 result))) =
      decide (result < Neg.neg (Int.ofNat (intWidthHalfModulus w)) ∨
        result ≥ Int.ofNat (intWidthHalfModulus w)) := by
  have hNeg127 : Neg.neg (HPow.hPow (2 : Int) 127) = Int.negSucc (Nat.pow 2 127 - 1) := by decide
  have hPow127 : HPow.hPow (2 : Int) 127 = Int.ofNat (Nat.pow 2 127) := by decide
  rw [hNeg127, hPow127]
  cases result with
  | ofNat n =>
    rw [signed_ofNat_overflow_decide]
    cases Nat.lt_or_ge n (intWidthHalfModulus w) with
    | inl hLt =>
      have hLt127 := Nat.lt_of_lt_of_le hLt (intWidthHalfModulus_le_pow_127 w)
      have hLtM := Nat.lt_trans hLt (intWidthHalfModulus_lt_modulus w)
      have hMod : Nat.mod (truncateBits w (bvOfInt 128 (Int.ofNat n))).toNat (intWidthModulus w) = n := by
        rw [truncateBits_bvOfInt_ofNat_toNat, nat_mod_eq_of_lt hLtM, nat_mod_eq_of_lt hLtM]
      rw [decide_eq_false (int_not_ofNat_lt_negSucc n _), decide_eq_false (fun h => Nat.not_le_of_gt hLt127 ((int_ofNat_le_iff _ _).1 h)),
          signExtendBits_eq_of_lt_half w _ (by rw [hMod]; exact hLt), hMod,
          bvToInt_bvOfInt_128_of_lt_half hLt127, int_bne_self_false, decide_eq_false (Nat.not_le_of_gt hLt)]; rfl
    | inr hGe =>
      rw [decide_eq_true hGe]
      cases Nat.lt_or_ge n (Nat.pow 2 127) with
      | inr hGe127 => rw [decide_eq_true ((int_ofNat_le_iff _ _).2 hGe127), Bool.or_true, Bool.true_or]
      | inl hLt127 =>
        rw [bvToInt_bvOfInt_128_of_lt_half hLt127]
        have hNe : signExtendBits w (truncateBits w (bvOfInt 128 (Int.ofNat n))) ≠ Int.ofNat n := fun hEq =>
          Nat.not_le_of_gt ((int_ofNat_lt_iff _ _).1 (hEq ▸ signExtendBits_lt_half w (truncateBits w (bvOfInt 128 (Int.ofNat n))))) hGe
        rw [int_bne_true_of_ne hNe, Bool.or_true]
  | negSucc m =>
    rw [signed_negSucc_overflow_decide]; have hHalfPos := intWidthHalfModulus_pos w
    cases Nat.lt_or_ge m (intWidthHalfModulus w) with
    | inl hLt =>
      have hLt127 := Nat.lt_of_lt_of_le hLt (intWidthHalfModulus_le_pow_127 w)
      have hLtM := Nat.lt_trans hLt (intWidthHalfModulus_lt_modulus w)
      have hSubGeHalf : intWidthHalfModulus w ≤ intWidthModulus w - (m + 1) := by
        have h1 : intWidthHalfModulus w + (m + 1) ≤ intWidthModulus w := by rw [intWidthModulus_eq_half_add_half w]; exact Nat.add_le_add_left hLt _
        have h2 := Nat.sub_le_sub_right h1 (m + 1); rw [Nat.add_sub_cancel] at h2; exact h2
      have hMod : Nat.mod (truncateBits w (bvOfInt 128 (Int.negSucc m))).toNat (intWidthModulus w) = intWidthModulus w - (m + 1) := by
        rw [truncateBits_bvOfInt_negSucc_toNat, nat_mod_eq_of_lt hLtM, nat_mod_eq_of_lt (Nat.sub_lt (intWidth_modulus_pos w) (Nat.zero_lt_succ m))]
      have hDec : signExtendBits w (truncateBits w (bvOfInt 128 (Int.negSucc m))) = Int.negSucc m := by
        rw [signExtendBits_eq_of_ge_half w _ (by rw [hMod]; exact hSubGeHalf), hMod, nat_sub_sub_self_local hLtM]; rfl
      rw [decide_eq_false (fun h => Nat.not_le_of_gt ((int_negSucc_lt_negSucc_iff _ _).1 h) (Nat.le_sub_one_of_lt hLt127)),
          decide_eq_false (int_not_ofNat_le_negSucc _ m), hDec, bvToInt_bvOfInt_128_negSucc_of_lt_half hLt127,
          int_bne_self_false, decide_eq_false (Nat.not_le_of_gt hLt)]; rfl
    | inr hGe =>
      rw [decide_eq_true hGe]
      cases Nat.lt_or_ge m (Nat.pow 2 127) with
      | inr hGe127 =>
        have hLt127 : Int.negSucc m < Int.negSucc (Nat.pow 2 127 - 1) :=
          (int_negSucc_lt_negSucc_iff _ _).2 (Nat.lt_of_lt_of_le (Nat.sub_lt (by decide) (Nat.zero_lt_succ 0)) hGe127)
        rw [decide_eq_true hLt127, Bool.true_or, Bool.true_or]
      | inl hLt127 =>
        rw [bvToInt_bvOfInt_128_negSucc_of_lt_half hLt127]
        have hNe : signExtendBits w (truncateBits w (bvOfInt 128 (Int.negSucc m))) ≠ Int.negSucc m := by
          intro hEq; have hGeS := signExtendBits_ge_neg_half w (truncateBits w (bvOfInt 128 (Int.negSucc m)))
          rw [int_neg_ofNat_pos hHalfPos, hEq] at hGeS
          exact Nat.not_lt_of_ge hGe (Nat.lt_of_le_of_lt ((int_negSucc_le_negSucc_iff _ _).1 hGeS) (Nat.sub_lt hHalfPos (Nat.zero_lt_succ 0)))
        rw [int_bne_true_of_ne hNe, Bool.or_true]

private theorem bv128_truncate_ofNat_mod (w : IntWidth) (n : Nat) :
    truncateBits w (bvOfInt 128 (Int.ofNat n)) = BitVec.ofNat 128 (Nat.mod n (intWidthModulus w)) := by
  apply bitVec_eq_of_toNat_eq; rw [truncateBits_bvOfInt_ofNat_toNat]; change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt (Nat.lt_of_lt_of_le (nat_mod_lt n (intWidth_modulus_pos w)) (intWidthModulus_le_pow_128 w))]
private theorem unsigned_nat_overflow_decide (w : IntWidth) (n : Nat) :
    decide (Int.ofNat n < 0 ∨ Int.ofNat n ≥ Int.ofNat (intWidthModulus w)) = decide (intWidthModulus w ≤ n) := by
  cases Nat.lt_or_ge n (intWidthModulus w) with
  | inl hLt =>
    rw [decide_eq_false (Nat.not_le_of_gt hLt)]; apply decide_eq_false; intro hOr
    cases hOr with | inl h0 => exact int_ofNat_not_lt_zero n h0 | inr hGe => exact Nat.not_le_of_gt hLt ((int_ofNat_le_iff _ _).1 hGe)
  | inr hGe => rw [decide_eq_true hGe, decide_eq_true (Or.inr ((int_ofNat_le_iff _ _).2 hGe))]
private theorem evalBinOp_withOverflow_body_unsigned (w : IntWidth) (res : Int) :
    (match truncateScalar w false res with
      | Except.error k => Except.error k
      | Except.ok (val, lossy) =>
        if ((decide (res < 0) || decide (res ≥ HPow.hPow (2 : Int) 128)) || lossy) && false then Except.error FaultKind.undefined
        else if true then Except.ok (Val.tuple [.scalar val, .bool ((decide (res < 0) || decide (res ≥ HPow.hPow (2 : Int) 128)) || lossy)])
        else Except.ok (Val.scalar val)) =
    Except.ok (Val.tuple [.scalar ⟨w, false, truncateBits w (bvOfInt 128 res)⟩,
      .bool (decide (res < 0 ∨ res ≥ Int.ofNat (intWidthModulus w)))]) := by
  rw [truncateScalar_unsigned_eq]; dsimp only; rw [ite_bool_false (Bool.and_false _), ite_bool_true rfl, unsigned_overflow_flag_eq]
private theorem evalBinOp_withOverflow_body_signed (w : IntWidth) (res : Int) :
    (match truncateScalar w true res with
      | Except.error k => Except.error k
      | Except.ok (val, lossy) =>
        if ((decide (res < Neg.neg (HPow.hPow (2 : Int) 127)) || decide (res ≥ HPow.hPow (2 : Int) 127)) || lossy) && false then Except.error FaultKind.undefined
        else if true then Except.ok (Val.tuple [.scalar val, .bool ((decide (res < Neg.neg (HPow.hPow (2 : Int) 127)) || decide (res ≥ HPow.hPow (2 : Int) 127)) || lossy)])
        else Except.ok (Val.scalar val)) =
    Except.ok (Val.tuple [.scalar ⟨w, true, truncateBits w (bvOfInt 128 res)⟩,
      .bool (decide (res < Neg.neg (Int.ofNat (intWidthHalfModulus w)) ∨ res ≥ Int.ofNat (intWidthHalfModulus w)))]) := by
  rw [truncateScalar_signed_eq]; dsimp only; rw [ite_bool_false (Bool.and_false _), ite_bool_true rfl, signed_overflow_flag_eq]

/-- Unsigned `.addWithOverflow` closed form across all six integer widths. -/
theorem evalBinOp_addWithOverflow_unsigned_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .addWithOverflow (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.tuple [.scalar ⟨w, false, BitVec.ofNat 128 (Nat.mod (b₁.toNat + b₂.toNat) (intWidthModulus w))⟩,
        .bool (decide (intWidthModulus w ≤ b₁.toNat + b₂.toNat))]) := by
  dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.addWithOverflow.isShift) rfl, ite_bool_false (same_scalar_guard_false w false),
      decodeScalar_unsigned_of_lt h₁, decodeScalar_unsigned_of_lt h₂]; dsimp only [evalArithOp]
  rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (false && false && _)) rfl,
      show Int.ofNat b₁.toNat + Int.ofNat b₂.toNat = Int.ofNat (b₁.toNat + b₂.toNat) from rfl]
  refine (evalBinOp_withOverflow_body_unsigned w _).trans ?_; rw [bv128_truncate_ofNat_mod, unsigned_nat_overflow_decide]

/-- Unsigned `.subWithOverflow` closed form across all six integer widths. -/
theorem evalBinOp_subWithOverflow_unsigned_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .subWithOverflow (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.tuple [.scalar ⟨w, false, BitVec.ofNat 128 (Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat)) (intWidthModulus w))⟩,
        .bool (decide (b₁.toNat < b₂.toNat))]) := by
  dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.subWithOverflow.isShift) rfl, ite_bool_false (same_scalar_guard_false w false),
      decodeScalar_unsigned_of_lt h₁, decodeScalar_unsigned_of_lt h₂]; dsimp only [evalArithOp]
  rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (false && false && _)) rfl]
  refine (evalBinOp_withOverflow_body_unsigned w _).trans ?_
  have hSubVal : truncateBits w (bvOfInt 128 (Int.ofNat b₁.toNat - Int.ofNat b₂.toNat)) =
      BitVec.ofNat 128 (Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat)) (intWidthModulus w)) := by
    have hEq := evalBinOp_sub_unsigned_eq w h₁ h₂
    rw [evalBinOp_sub_eq, decodeScalar_unsigned_of_lt h₁, decodeScalar_unsigned_of_lt h₂] at hEq
    injection hEq with hV; injection hV with hS; injection hS with _ _ hB
  rw [hSubVal]
  cases Nat.lt_or_ge b₁.toNat b₂.toNat with
  | inl hLt =>
    have hNeg : Int.negSucc (b₂.toNat - b₁.toNat - 1) < 0 := int_negSucc_lt_ofNat _ 0
    rw [int_ofNat_sub_of_lt hLt, decide_eq_true hLt, decide_eq_true (Or.inl hNeg)]
  | inr hGe =>
    rw [int_ofNat_sub_of_le hGe, unsigned_nat_overflow_decide,
        decide_eq_false (Nat.not_le_of_gt (Nat.lt_of_le_of_lt (Nat.sub_le _ _) h₁)), decide_eq_false (Nat.not_lt_of_ge hGe)]

/-- Unsigned `.mulWithOverflow` closed form across all six integer widths. -/
theorem evalBinOp_mulWithOverflow_unsigned_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .mulWithOverflow (.scalar ⟨w, false, b₁⟩) (.scalar ⟨w, false, b₂⟩) =
      .ok (.tuple [.scalar ⟨w, false, BitVec.ofNat 128 (Nat.mod (b₁.toNat * b₂.toNat) (intWidthModulus w))⟩,
        .bool (decide (intWidthModulus w ≤ b₁.toNat * b₂.toNat))]) := by
  dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.mulWithOverflow.isShift) rfl, ite_bool_false (same_scalar_guard_false w false),
      decodeScalar_unsigned_of_lt h₁, decodeScalar_unsigned_of_lt h₂]; dsimp only [evalArithOp]
  rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (false && false && _)) rfl,
      show Int.ofNat b₁.toNat * Int.ofNat b₂.toNat = Int.ofNat (b₁.toNat * b₂.toNat) from rfl]
  refine (evalBinOp_withOverflow_body_unsigned w _).trans ?_; rw [bv128_truncate_ofNat_mod, unsigned_nat_overflow_decide]

/-! ### Two's-Complement Residue Homomorphism for Signed Wrapping & Shifts -/

private def intResidue (M : Nat) : Int → Nat
  | .ofNat a => Nat.mod a M
  | .negSucc m => M - (Nat.mod m M + 1)
private theorem truncateBits_bvOfInt_toNat (w : IntWidth) (x : Int) :
    (truncateBits w (bvOfInt 128 x)).toNat = intResidue (intWidthModulus w) x := by
  cases x with | ofNat a => exact truncateBits_bvOfInt_ofNat_toNat w a | negSucc m => exact truncateBits_bvOfInt_negSucc_toNat w m
private theorem intResidue_decodeScalar_signed {w : IntWidth} {b : BitVec 128} (hLt : b.toNat < intWidthModulus w) :
    intResidue (intWidthModulus w) (decodeScalar ⟨w, true, b⟩) = b.toNat := by
  cases Nat.lt_or_ge b.toNat (intWidthHalfModulus w) with
  | inl hHalf => rw [decodeScalar_signed_of_lt_half hHalf]; exact nat_mod_eq_of_lt hLt
  | inr hHalf =>
    rw [decodeScalar_signed_of_ge_half hHalf hLt]; dsimp only [intResidue]
    have hDiffPos := Nat.sub_pos_of_lt hLt
    rw [nat_mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.sub_lt hDiffPos (Nat.zero_lt_succ 0)) (Nat.sub_le _ _)),
        Nat.sub_add_cancel hDiffPos]; exact nat_sub_sub_self_local (Nat.le_of_lt hLt)
private theorem nat_add_mod_right_eq (a b m : Nat) : Nat.mod (a + Nat.mod b m) m = Nat.mod (a + b) m := by
  rw [Nat.add_comm a (Nat.mod b m), nat_add_mod_left_eq, Nat.add_comm b a]
private theorem nat_mul_mod_left_eq (a b m : Nat) : Nat.mod (Nat.mod a m * b) m = Nat.mod (a * b) m := by
  have h1 : a * b = Nat.mod a m * b + m * (Nat.div a m * b) := by
    have hD := congrArg (fun z => z * b) (Nat.div_add_mod a m).symm
    rw [Nat.add_mul, Nat.mul_assoc, Nat.add_comm] at hD; exact hD
  rw [h1, nat_add_mul_mod_self_left]
private theorem nat_mul_mod_right_eq (a b m : Nat) : Nat.mod (a * Nat.mod b m) m = Nat.mod (a * b) m := by
  rw [Nat.mul_comm a (Nat.mod b m), nat_mul_mod_left_eq, Nat.mul_comm b a]
private theorem intResidue_negSucc_eq_of_congr_zero {M m r : Nat}
    (hM : 0 < M) (hr : r < M) (hCong : Nat.mod (r + (m + 1)) M = 0) : intResidue M (Int.negSucc m) = r := by
  dsimp only [intResidue]
  have hSum : Nat.mod (r + (Nat.mod m M + 1)) M = 0 := by
    have hStep : Nat.mod (r + (Nat.mod m M + 1)) M = Nat.mod (Nat.mod m M + (r + 1)) M := by
      rw [Nat.add_comm (Nat.mod m M) 1, ← Nat.add_assoc, Nat.add_comm r 1, Nat.add_comm (1 + r) (Nat.mod m M), Nat.add_comm 1 r]
    rw [hStep, nat_add_mod_left_eq, Nat.add_comm m (r + 1), Nat.add_assoc r 1 m, Nat.add_comm 1 m]; exact hCong
  have hRLe : Nat.mod m M + 1 ≤ M := Nat.succ_le_of_lt (nat_mod_lt m hM)
  cases r with
  | zero => rw [Nat.zero_add] at hSum; cases Nat.eq_or_lt_of_le hRLe with | inl hEq => rw [hEq, Nat.sub_self] | inr hLt => rw [nat_mod_eq_of_lt hLt] at hSum; nomatch hSum
  | succ r' =>
    have hGeM : M ≤ Nat.succ r' + (Nat.mod m M + 1) := by
      cases Nat.lt_or_ge (Nat.succ r' + (Nat.mod m M + 1)) M with | inr hG => exact hG | inl hL => rw [nat_mod_eq_of_lt hL] at hSum; nomatch hSum
    have hSubLt : Nat.succ r' + (Nat.mod m M + 1) - M < M := by
      have h1 := Nat.sub_lt_sub_right hGeM (Nat.lt_of_lt_of_le (Nat.add_lt_add_right hr _) (Nat.add_le_add_left hRLe M)); rw [Nat.add_sub_cancel] at h1; exact h1
    have hSub0 : Nat.succ r' + (Nat.mod m M + 1) - M = 0 := by
      have hEq := congrArg (fun z => Nat.mod z M) (Nat.sub_add_cancel hGeM); rw [nat_add_mod_right, hSum, nat_mod_eq_of_lt hSubLt] at hEq; exact hEq
    exact Nat.sub_eq_of_eq_add (Nat.le_antisymm (Nat.le_of_sub_eq_zero hSub0) hGeM).symm
private theorem intResidue_add_neg_zero {M : Nat} (hM : 0 < M) (m : Nat) :
    Nat.mod (intResidue M (Int.negSucc m) + (m + 1)) M = 0 := by
  dsimp only [intResidue]; have hLe : Nat.mod m M + 1 ≤ M := Nat.succ_le_of_lt (nat_mod_lt m hM)
  rw [← nat_add_mod_right_eq, show Nat.mod (m + 1) M = Nat.mod (Nat.mod m M + 1) M from (nat_add_mod_left_eq m 1 M).symm,
      nat_add_mod_right_eq, Nat.sub_add_cancel hLe, nat_mod_self]
private theorem intResidue_add_ofNat_negSucc {M : Nat} (hM : 0 < M) (a n : Nat) :
    intResidue M (Int.subNatNat a (n + 1)) = Nat.mod (intResidue M (Int.ofNat a) + intResidue M (Int.negSucc n)) M := by
  have hNeg := intResidue_add_neg_zero hM n
  cases Nat.lt_or_ge a (n + 1) with
  | inr hGe =>
    rw [int_subNatNat_of_le a (n + 1) hGe]; dsimp only [intResidue]
    have hEq1 : Nat.mod (a - (n + 1) + (n + 1)) M = Nat.mod a M := by rw [Nat.sub_add_cancel hGe]
    have hEq2 : Nat.mod (Nat.mod a M + intResidue M (Int.negSucc n)) M = Nat.mod (a - (n + 1)) M := by
      rw [← hEq1, nat_add_mod_left_eq, Nat.add_assoc, ← nat_add_mod_right_eq, Nat.add_comm (n + 1), hNeg, Nat.add_zero]
    exact hEq2.symm
  | inl hLt =>
    rw [int_subNatNat_of_lt a (n + 1) hLt]; apply intResidue_negSucc_eq_of_congr_zero hM (nat_mod_lt _ hM)
    have hAddSub : a + ((n + 1 - a - 1) + 1) = n + 1 := by rw [Nat.sub_add_cancel (Nat.sub_pos_of_lt hLt), Nat.add_sub_of_le (Nat.le_of_lt hLt)]
    rw [nat_add_mod_left_eq, Nat.add_assoc, Nat.add_comm (intResidue M (Int.negSucc n)), ← Nat.add_assoc (intResidue M (Int.ofNat a)),
        show intResidue M (Int.ofNat a) = Nat.mod a M from rfl, ← nat_add_mod_left_eq (Nat.mod a M + (n + 1 - a - 1 + 1)),
        nat_add_mod_left_eq a, hAddSub, nat_add_mod_left_eq, Nat.add_comm]; exact hNeg
private theorem intResidue_add {M : Nat} (hM : 0 < M) (x y : Int) :
    intResidue M (x + y) = Nat.mod (intResidue M x + intResidue M y) M := by
  cases x with
  | ofNat a => cases y with
    | ofNat b => change Nat.mod (a + b) M = Nat.mod (Nat.mod a M + Nat.mod b M) M; rw [nat_add_mod_left_eq, nat_add_mod_right_eq]
    | negSucc n => exact intResidue_add_ofNat_negSucc hM a n
  | negSucc m => cases y with
    | ofNat b => rw [Nat.add_comm (intResidue M (Int.negSucc m))]; exact intResidue_add_ofNat_negSucc hM b m
    | negSucc n =>
      change intResidue M (Int.negSucc (m + n + 1)) = _; apply intResidue_negSucc_eq_of_congr_zero hM (nat_mod_lt _ hM); rw [nat_add_mod_left_eq]
      have hmn : m + n + 1 + 1 = (m + 1) + (n + 1) := by
        rw [Nat.add_assoc m n 1, Nat.add_comm n 1, ← Nat.add_assoc m 1 n, Nat.add_assoc (m + 1) n 1, Nat.add_comm n 1, Nat.add_comm 1 n]
      have hRearr : intResidue M (Int.negSucc m) + intResidue M (Int.negSucc n) + (m + n + 1 + 1) =
          (intResidue M (Int.negSucc m) + (m + 1)) + (intResidue M (Int.negSucc n) + (n + 1)) := by
        rw [hmn, Nat.add_assoc (intResidue M (Int.negSucc m)), ← Nat.add_assoc (intResidue M (Int.negSucc n)) (m + 1) (n + 1),
            Nat.add_comm (intResidue M (Int.negSucc n)) (m + 1), Nat.add_assoc (m + 1) (intResidue M (Int.negSucc n)) (n + 1),
            ← Nat.add_assoc (intResidue M (Int.negSucc m)) (m + 1)]
      rw [hRearr, ← nat_add_mod_left_eq, ← nat_add_mod_right_eq, intResidue_add_neg_zero hM m, intResidue_add_neg_zero hM n]; rfl
private theorem intResidue_neg {M : Nat} (hM : 0 < M) (x : Int) :
    intResidue M (Neg.neg x) = Nat.mod (M - intResidue M x) M := by
  cases x with
  | ofNat a => cases a with
    | zero => change Nat.mod 0 M = Nat.mod (M - Nat.mod 0 M) M; rw [nat_zero_mod, Nat.sub_zero, nat_mod_self]
    | succ a' =>
      change M - (Nat.mod a' M + 1) = Nat.mod (M - Nat.mod (a' + 1) M) M
      have hLe : Nat.mod a' M + 1 ≤ M := Nat.succ_le_of_lt (nat_mod_lt a' hM)
      cases Nat.eq_or_lt_of_le hLe with
      | inl hEq => rw [hEq, Nat.sub_self, show Nat.mod (a' + 1) M = 0 from by rw [← nat_add_mod_left_eq, hEq, nat_mod_self], Nat.sub_zero, nat_mod_self]
      | inr hLt => rw [show Nat.mod (a' + 1) M = Nat.mod a' M + 1 from by rw [← nat_add_mod_left_eq, nat_mod_eq_of_lt hLt], nat_mod_eq_of_lt (Nat.sub_lt hM (Nat.zero_lt_succ _))]
  | negSucc m =>
    change Nat.mod (m + 1) M = Nat.mod (M - (M - (Nat.mod m M + 1))) M
    have hLe : Nat.mod m M + 1 ≤ M := Nat.succ_le_of_lt (nat_mod_lt m hM)
    rw [nat_sub_sub_self_local hLe, nat_add_mod_left_eq]
private theorem intResidue_sub {M : Nat} (hM : 0 < M) (x y : Int) :
    intResidue M (x - y) = Nat.mod (intResidue M x + (M - intResidue M y)) M := by
  change intResidue M (x + Neg.neg y) = _; rw [intResidue_add hM x (Neg.neg y), intResidue_neg hM y, nat_add_mod_right_eq]
private theorem intResidue_mul_ofNat_negSucc {M : Nat} (hM : 0 < M) (a n : Nat) :
    intResidue M (Int.negOfNat (a * (n + 1))) = Nat.mod (intResidue M (Int.ofNat a) * intResidue M (Int.negSucc n)) M := by
  cases a with
  | zero => rw [Nat.zero_mul]; change Nat.mod 0 M = Nat.mod (Nat.mod 0 M * intResidue M (Int.negSucc n)) M; rw [nat_zero_mod, Nat.zero_mul, nat_zero_mod]
  | succ a' =>
    have hPos : 0 < (a' + 1) * (n + 1) := Nat.mul_pos (Nat.zero_lt_succ a') (Nat.zero_lt_succ n)
    have hNegOf : Int.negOfNat ((a' + 1) * (n + 1)) = Int.negSucc ((a' + 1) * (n + 1) - 1) := by
      cases hP : (a' + 1) * (n + 1) with | zero => rw [hP] at hPos; nomatch hPos | succ _ => rfl
    rw [hNegOf]; apply intResidue_negSucc_eq_of_congr_zero hM (nat_mod_lt _ hM)
    rw [Nat.sub_add_cancel hPos, nat_add_mod_left_eq, show intResidue M (Int.ofNat (a' + 1)) = Nat.mod (a' + 1) M from rfl,
        ← nat_add_mod_left_eq (Nat.mod (a' + 1) M * intResidue M (Int.negSucc n)), nat_mul_mod_left_eq, nat_add_mod_left_eq,
        ← Nat.mul_add, ← nat_mul_mod_right_eq, intResidue_add_neg_zero hM n, Nat.mul_zero, nat_zero_mod]
private theorem intResidue_mul {M : Nat} (hM : 0 < M) (x y : Int) :
    intResidue M (x * y) = Nat.mod (intResidue M x * intResidue M y) M := by
  cases x with
  | ofNat a => cases y with
    | ofNat b => change Nat.mod (a * b) M = Nat.mod (Nat.mod a M * Nat.mod b M) M; rw [nat_mul_mod_left_eq, nat_mul_mod_right_eq]
    | negSucc n => exact intResidue_mul_ofNat_negSucc hM a n
  | negSucc m => cases y with
    | ofNat b => change intResidue M (Int.negOfNat ((m + 1) * b)) = _; rw [Nat.mul_comm (m + 1) b, Nat.mul_comm (intResidue M (Int.negSucc m))]; exact intResidue_mul_ofNat_negSucc hM b m
    | negSucc n =>
      change Nat.mod ((m + 1) * (n + 1)) M = Nat.mod (intResidue M (Int.negSucc m) * intResidue M (Int.negSucc n)) M
      have hEq1 : Nat.mod (intResidue M (Int.negSucc m) * intResidue M (Int.negSucc n) + (m + 1) * intResidue M (Int.negSucc n)) M = 0 := by
        rw [← Nat.add_mul, ← nat_mul_mod_left_eq, intResidue_add_neg_zero hM m, Nat.zero_mul, nat_zero_mod]
      have hEq2 : Nat.mod ((m + 1) * intResidue M (Int.negSucc n) + (m + 1) * (n + 1)) M = 0 := by
        rw [← Nat.mul_add, ← nat_mul_mod_right_eq, intResidue_add_neg_zero hM n, Nat.mul_zero, nat_zero_mod]
      have h1 : Nat.mod (intResidue M (Int.negSucc m) * intResidue M (Int.negSucc n) +
          ((m + 1) * intResidue M (Int.negSucc n) + (m + 1) * (n + 1))) M = Nat.mod (intResidue M (Int.negSucc m) * intResidue M (Int.negSucc n)) M := by
        rw [← nat_add_mod_right_eq, hEq2, Nat.add_zero]
      have h2 : Nat.mod (intResidue M (Int.negSucc m) * intResidue M (Int.negSucc n) +
          ((m + 1) * intResidue M (Int.negSucc n) + (m + 1) * (n + 1))) M = Nat.mod ((m + 1) * (n + 1)) M := by
        rw [← Nat.add_assoc, ← nat_add_mod_left_eq, hEq1, Nat.zero_add]
      exact h2.symm.trans h1
private theorem nat_shiftLeft_eq_mul_pow : ∀ (a k : Nat), Nat.shiftLeft a k = a * Nat.pow 2 k
  | a, 0 => (Nat.mul_one a).symm
  | a, k + 1 => by
    change Nat.shiftLeft (2 * a) k = a * Nat.pow 2 (k + 1)
    have hPow : Nat.pow 2 (k + 1) = Nat.pow 2 k * 2 := Nat.pow_succ 2 k
    rw [nat_shiftLeft_eq_mul_pow (2 * a) k, hPow, Nat.mul_comm 2 a, Nat.mul_assoc, Nat.mul_comm 2 (Nat.pow 2 k), ← Nat.mul_assoc]
private theorem intResidue_intShiftLeft {M : Nat} (hM : 0 < M) (x : Int) (k : Nat) :
    intResidue M (intShiftLeft x k) = Nat.mod (Nat.shiftLeft (intResidue M x) k) M := by
  cases x with
  | ofNat a => dsimp only [intShiftLeft, intResidue]; rw [nat_shiftLeft_eq_mul_pow, nat_shiftLeft_eq_mul_pow, nat_mul_mod_left_eq]
  | negSucc m =>
    dsimp only [intShiftLeft]; apply intResidue_negSucc_eq_of_congr_zero hM (nat_mod_lt _ hM)
    have hPos : 0 < Nat.shiftLeft (m + 1) k := by rw [nat_shiftLeft_eq_mul_pow]; exact Nat.mul_pos (Nat.zero_lt_succ m) (Nat.pow_pos (Nat.zero_lt_succ 1))
    rw [Nat.sub_add_cancel hPos, nat_add_mod_left_eq, nat_shiftLeft_eq_mul_pow, nat_shiftLeft_eq_mul_pow,
        ← Nat.add_mul, ← nat_mul_mod_left_eq, intResidue_add_neg_zero hM m, Nat.zero_mul, nat_zero_mod]
private theorem bv128_eq_of_mod_eq (w : IntWidth) (bv : BitVec 128) (n : Nat)
    (h : bv.toNat = Nat.mod n (intWidthModulus w)) : bv = BitVec.ofNat 128 (Nat.mod n (intWidthModulus w)) := by
  apply bitVec_eq_of_toNat_eq; rw [h]; change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt (Nat.lt_of_lt_of_le (nat_mod_lt n (intWidth_modulus_pos w)) (intWidthModulus_le_pow_128 w))]

/-! ### Signed Wrapping Arithmetic & Comparison Closed Forms -/

/-- Width-parametric signed wrapping `.add` closed form across all six widths.
-/
theorem evalBinOp_add_signed_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .add (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128 (Nat.mod (b₁.toNat + b₂.toNat) (intWidthModulus w))⟩) := by
  rw [evalBinOp_add_eq]; apply congrArg Except.ok; apply congrArg (fun bv => Val.scalar ⟨w, true, bv⟩)
  apply bv128_eq_of_mod_eq
  rw [truncateBits_bvOfInt_toNat, intResidue_add (intWidth_modulus_pos w),
      intResidue_decodeScalar_signed h₁, intResidue_decodeScalar_signed h₂]

/-- Width-parametric signed wrapping `.sub` closed form across all six widths.
-/
theorem evalBinOp_sub_signed_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .sub (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128
        (Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat)) (intWidthModulus w))⟩) := by
  rw [evalBinOp_sub_eq]; apply congrArg Except.ok; apply congrArg (fun bv => Val.scalar ⟨w, true, bv⟩)
  apply bv128_eq_of_mod_eq
  rw [truncateBits_bvOfInt_toNat, intResidue_sub (intWidth_modulus_pos w),
      intResidue_decodeScalar_signed h₁, intResidue_decodeScalar_signed h₂]

/-- Width-parametric signed wrapping `.mul` closed form across all six widths.
-/
theorem evalBinOp_mul_signed_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .mul (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128 (Nat.mod (b₁.toNat * b₂.toNat) (intWidthModulus w))⟩) := by
  rw [evalBinOp_mul_eq]; apply congrArg Except.ok; apply congrArg (fun bv => Val.scalar ⟨w, true, bv⟩)
  apply bv128_eq_of_mod_eq
  rw [truncateBits_bvOfInt_toNat, intResidue_mul (intWidth_modulus_pos w),
      intResidue_decodeScalar_signed h₁, intResidue_decodeScalar_signed h₂]

private theorem nat_eq_sub_of_add_eq {a b c : Nat} (h : a + b = c) : a = c - b := by
  rw [← h, Nat.add_sub_cancel]

private theorem nat_mod_sub_of_ge_lt2 {M x : Nat} (hGe : M ≤ x) (hLt : x < M + M) :
    Nat.mod x M = x - M := by
  have hSubLt : x - M < M := nat_lt_of_add_lt_add_right (by rw [Nat.sub_add_cancel hGe]; exact hLt)
  have hEq := congrArg (fun z => Nat.mod z M) (Nat.sub_add_cancel hGe).symm
  rw [nat_add_mod_right, nat_mod_eq_of_lt hSubLt] at hEq; exact hEq

private theorem signed_neg_mag_le_half {w : IntWidth} {x : Nat}
    (hGe : intWidthHalfModulus w ≤ x) : intWidthModulus w - x ≤ intWidthHalfModulus w := by
  have h1 := Nat.sub_le_sub_left hGe (intWidthHalfModulus w + intWidthHalfModulus w)
  rw [Nat.add_sub_cancel] at h1; rw [intWidthModulus_eq_half_add_half w]; exact h1

private theorem signed_neg_wrap_overflow_decide (w : IntWidth) {r : Nat}
    (hRLt : r < intWidthModulus w) :
    decide (intWidthHalfModulus w ≤ intWidthModulus w - r - 1) =
      decide (r < intWidthHalfModulus w) := by
  cases Nat.lt_or_ge r (intWidthHalfModulus w) with
  | inl hR =>
    have hGeH : intWidthHalfModulus w ≤ intWidthModulus w - r - 1 := by
      have h1 : intWidthHalfModulus w + 1 + r ≤ intWidthModulus w := by
        rw [intWidthModulus_eq_half_add_half w, Nat.add_assoc]; exact Nat.add_le_add_left (Nat.add_comm 1 r ▸ hR) _
      have h2 := Nat.sub_le_sub_right (Nat.sub_le_sub_right h1 r) 1
      rw [Nat.add_sub_cancel, Nat.add_sub_cancel] at h2; exact h2
    rw [decide_eq_true hGeH, decide_eq_true hR]
  | inr hR =>
    have hLtH : intWidthModulus w - r - 1 < intWidthHalfModulus w :=
      Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.sub_pos_of_lt hRLt) (Nat.zero_lt_succ 0)) (signed_neg_mag_le_half hR)
    rw [decide_eq_false (Nat.not_le_of_gt hLtH), decide_eq_false (Nat.not_lt_of_ge hR)]

/-- Pure-`Nat` signed `.addWithOverflow` closed form across all six widths. -/
theorem evalBinOp_addWithOverflow_signed_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .addWithOverflow (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) =
      .ok (.tuple [
        .scalar ⟨w, true, BitVec.ofNat 128 (Nat.mod (b₁.toNat + b₂.toNat) (intWidthModulus w))⟩,
        .bool ((decide (b₁.toNat < intWidthHalfModulus w) == decide (b₂.toNat < intWidthHalfModulus w)) &&
          (decide (Nat.mod (b₁.toNat + b₂.toNat) (intWidthModulus w) < intWidthHalfModulus w) !=
            decide (b₁.toNat < intWidthHalfModulus w)))
      ]) := by
  dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.addWithOverflow.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w true)]
  dsimp only [evalArithOp]; rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (true && false && _)) rfl]
  refine (evalBinOp_withOverflow_body_signed w _).trans ?_
  have hVal : truncateBits w (bvOfInt 128 (decodeScalar ⟨w, true, b₁⟩ + decodeScalar ⟨w, true, b₂⟩)) =
      BitVec.ofNat 128 (Nat.mod (b₁.toNat + b₂.toNat) (intWidthModulus w)) := by
    apply bv128_eq_of_mod_eq
    rw [truncateBits_bvOfInt_toNat, intResidue_add (intWidth_modulus_pos w),
        intResidue_decodeScalar_signed h₁, intResidue_decodeScalar_signed h₂]
  rw [hVal]; apply congrArg Except.ok; apply congrArg Val.tuple
  apply congrArg (fun fl => [Val.scalar _, Val.bool fl])
  cases Nat.lt_or_ge b₁.toNat (intWidthHalfModulus w) with
  | inl h1 =>
    cases Nat.lt_or_ge b₂.toNat (intWidthHalfModulus w) with
    | inl h2 =>
      have hSumLt : b₁.toNat + b₂.toNat < intWidthModulus w := by
        rw [intWidthModulus_eq_half_add_half w]; exact Nat.add_lt_add h1 h2
      rw [decodeScalar_signed_of_lt_half h1, decodeScalar_signed_of_lt_half h2,
          decide_eq_true h1, decide_eq_true h2, nat_mod_eq_of_lt hSumLt,
          signed_overflow_congr w (show Int.ofNat b₁.toNat + Int.ofNat b₂.toNat = Int.ofNat (b₁.toNat + b₂.toNat) from rfl),
          signed_ofNat_overflow_decide]
      cases Nat.lt_or_ge (b₁.toNat + b₂.toNat) (intWidthHalfModulus w) with
      | inl hS => rw [decide_eq_false (Nat.not_le_of_gt hS), decide_eq_true hS]; rfl
      | inr hS => rw [decide_eq_true hS, decide_eq_false (Nat.not_lt_of_ge hS)]; rfl
    | inr h2 =>
      rw [decodeScalar_signed_of_lt_half h1, decodeScalar_signed_of_ge_half h2 h₂,
          decide_eq_true h1, decide_eq_false (Nat.not_lt_of_ge h2),
          signed_overflow_congr w (by
            change Int.subNatNat b₁.toNat (intWidthModulus w - b₂.toNat - 1 + 1) = Int.subNatNat b₁.toNat (intWidthModulus w - b₂.toNat)
            rw [Nat.sub_add_cancel (Nat.sub_pos_of_lt h₂)])]
      exact signed_subNatNat_in_range w h1 (signed_neg_mag_le_half h2)
  | inr h1 =>
    cases Nat.lt_or_ge b₂.toNat (intWidthHalfModulus w) with
    | inl h2 =>
      rw [decodeScalar_signed_of_ge_half h1 h₁, decodeScalar_signed_of_lt_half h2,
          decide_eq_false (Nat.not_lt_of_ge h1), decide_eq_true h2,
          signed_overflow_congr w (by
            change Int.subNatNat b₂.toNat (intWidthModulus w - b₁.toNat - 1 + 1) = Int.subNatNat b₂.toNat (intWidthModulus w - b₁.toNat)
            rw [Nat.sub_add_cancel (Nat.sub_pos_of_lt h₁)])]
      exact signed_subNatNat_in_range w h2 (signed_neg_mag_le_half h1)
    | inr h2 =>
      have hGeM : intWidthModulus w ≤ b₁.toNat + b₂.toNat := by
        rw [intWidthModulus_eq_half_add_half w]; exact Nat.add_le_add h1 h2
      have hMod := nat_mod_sub_of_ge_lt2 hGeM (Nat.add_lt_add h₁ h₂)
      have hP1 := Nat.sub_pos_of_lt h₁; have hP2 := Nat.sub_pos_of_lt h₂
      have hIdx : (intWidthModulus w - b₁.toNat - 1) + (intWidthModulus w - b₂.toNat - 1) + 1 =
          intWidthModulus w - (b₁.toNat + b₂.toNat - intWidthModulus w) - 1 := by
        have hS1 : (intWidthModulus w - b₁.toNat) + (intWidthModulus w - b₂.toNat) =
            intWidthModulus w - (b₁.toNat + b₂.toNat - intWidthModulus w) := by
          have hA : (intWidthModulus w - b₁.toNat) + (intWidthModulus w - b₂.toNat) + (b₁.toNat + b₂.toNat) =
              intWidthModulus w + intWidthModulus w := by
            rw [Nat.add_assoc, ← Nat.add_assoc (intWidthModulus w - b₂.toNat) b₁.toNat b₂.toNat,
                Nat.add_comm (intWidthModulus w - b₂.toNat) b₁.toNat, Nat.add_assoc b₁.toNat,
                Nat.sub_add_cancel (Nat.le_of_lt h₂), ← Nat.add_assoc, Nat.sub_add_cancel (Nat.le_of_lt h₁)]
          have hB := congrArg (fun z => z - intWidthModulus w) hA
          rw [Nat.add_sub_cancel, Nat.add_sub_assoc hGeM] at hB
          exact nat_eq_sub_of_add_eq hB
        have hEq2 : (intWidthModulus w - b₁.toNat - 1) + (intWidthModulus w - b₂.toNat - 1) + 1 + 1 =
            (intWidthModulus w - b₁.toNat) + (intWidthModulus w - b₂.toNat) := by
          rw [Nat.add_assoc, Nat.add_comm 1 1, ← Nat.add_assoc _ 1 1, Nat.add_assoc _ (intWidthModulus w - b₂.toNat - 1) 1,
              Nat.sub_add_cancel hP2, Nat.add_right_comm, Nat.sub_add_cancel hP1]
        exact nat_eq_sub_of_add_eq (hEq2.trans hS1)
      rw [decodeScalar_signed_of_ge_half h1 h₁, decodeScalar_signed_of_ge_half h2 h₂,
          decide_eq_false (Nat.not_lt_of_ge h1), decide_eq_false (Nat.not_lt_of_ge h2), hMod,
          signed_overflow_congr w (show Int.negSucc _ + Int.negSucc _ = Int.negSucc _ from congrArg Int.negSucc hIdx),
          signed_negSucc_overflow_decide]
      have hSubLtM : b₁.toNat + b₂.toNat - intWidthModulus w < intWidthModulus w :=
        nat_lt_of_add_lt_add_right (by rw [Nat.sub_add_cancel hGeM]; exact Nat.add_lt_add h₁ h₂)
      rw [signed_neg_wrap_overflow_decide w hSubLtM]
      cases decide (b₁.toNat + b₂.toNat - intWidthModulus w < intWidthHalfModulus w) <;> rfl

/-- Pure-`Nat` signed `.subWithOverflow` closed form across all six widths. -/
theorem evalBinOp_subWithOverflow_signed_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .subWithOverflow (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) =
      .ok (.tuple [
        .scalar ⟨w, true, BitVec.ofNat 128
          (Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat)) (intWidthModulus w))⟩,
        .bool ((decide (b₁.toNat < intWidthHalfModulus w) != decide (b₂.toNat < intWidthHalfModulus w)) &&
          (decide (Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat)) (intWidthModulus w) < intWidthHalfModulus w) !=
            decide (b₁.toNat < intWidthHalfModulus w)))
      ]) := by
  dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.subWithOverflow.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w true)]
  dsimp only [evalArithOp]; rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (true && false && _)) rfl]
  refine (evalBinOp_withOverflow_body_signed w _).trans ?_
  have hVal : truncateBits w (bvOfInt 128 (decodeScalar ⟨w, true, b₁⟩ - decodeScalar ⟨w, true, b₂⟩)) =
      BitVec.ofNat 128 (Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat)) (intWidthModulus w)) := by
    apply bv128_eq_of_mod_eq
    rw [truncateBits_bvOfInt_toNat, intResidue_sub (intWidth_modulus_pos w),
        intResidue_decodeScalar_signed h₁, intResidue_decodeScalar_signed h₂]
  rw [hVal]; apply congrArg Except.ok; apply congrArg Val.tuple
  apply congrArg (fun fl => [Val.scalar _, Val.bool fl])
  cases Nat.lt_or_ge b₁.toNat (intWidthHalfModulus w) with
  | inl h1 =>
    cases Nat.lt_or_ge b₂.toNat (intWidthHalfModulus w) with
    | inl h2 =>
      rw [decodeScalar_signed_of_lt_half h1, decodeScalar_signed_of_lt_half h2,
          decide_eq_true h1, decide_eq_true h2,
          signed_overflow_congr w (show Int.ofNat b₁.toNat - Int.ofNat b₂.toNat = Int.subNatNat b₁.toNat b₂.toNat from by
            cases b₂.toNat with
            | zero => rw [int_ofNat_sub_of_le (Nat.zero_le _)]; exact (int_subNatNat_of_le _ 0 (Nat.zero_le _)).symm
            | succ _ => rfl)]
      exact signed_subNatNat_in_range w h1 (Nat.le_of_lt h2)
    | inr h2 =>
      have hSumLt : b₁.toNat + (intWidthModulus w - b₂.toNat) < intWidthModulus w :=
        Nat.lt_of_lt_of_le (Nat.add_lt_add_right h1 _)
          (Nat.le_trans (Nat.add_le_add_left (signed_neg_mag_le_half h2) _)
            (Nat.le_of_eq (intWidthModulus_eq_half_add_half w).symm))
      rw [decodeScalar_signed_of_lt_half h1, decodeScalar_signed_of_ge_half h2 h₂,
          decide_eq_true h1, decide_eq_false (Nat.not_lt_of_ge h2), nat_mod_eq_of_lt hSumLt,
          signed_overflow_congr w (by
            change Int.ofNat (b₁.toNat + (intWidthModulus w - b₂.toNat - 1 + 1)) = Int.ofNat (b₁.toNat + (intWidthModulus w - b₂.toNat))
            rw [Nat.sub_add_cancel (Nat.sub_pos_of_lt h₂)]),
          signed_ofNat_overflow_decide]
      cases Nat.lt_or_ge (b₁.toNat + (intWidthModulus w - b₂.toNat)) (intWidthHalfModulus w) with
      | inl hS => rw [decide_eq_false (Nat.not_le_of_gt hS), decide_eq_true hS]; rfl
      | inr hS => rw [decide_eq_true hS, decide_eq_false (Nat.not_lt_of_ge hS)]; rfl
  | inr h1 =>
    cases Nat.lt_or_ge b₂.toNat (intWidthHalfModulus w) with
    | inr h2 =>
      rw [decodeScalar_signed_of_ge_half h1 h₁, decodeScalar_signed_of_ge_half h2 h₂,
          decide_eq_false (Nat.not_lt_of_ge h1), decide_eq_false (Nat.not_lt_of_ge h2),
          signed_overflow_congr w (by
            change Int.subNatNat (intWidthModulus w - b₂.toNat - 1 + 1) (intWidthModulus w - b₁.toNat - 1 + 1) =
              Int.subNatNat (intWidthModulus w - b₂.toNat) (intWidthModulus w - b₁.toNat)
            rw [Nat.sub_add_cancel (Nat.sub_pos_of_lt h₂), Nat.sub_add_cancel (Nat.sub_pos_of_lt h₁)])]
      have hM1 := signed_neg_mag_le_half h1; have hM2 := signed_neg_mag_le_half h2
      cases Nat.lt_or_ge (intWidthModulus w - b₂.toNat) (intWidthModulus w - b₁.toNat) with
      | inr hGe =>
        rw [int_subNatNat_of_le _ _ hGe, signed_ofNat_overflow_decide]
        exact decide_eq_false (Nat.not_le_of_gt (Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.sub_pos_of_lt h₂) (Nat.sub_pos_of_lt h₁)) hM2))
      | inl hLt =>
        rw [int_subNatNat_of_lt _ _ hLt, signed_negSucc_overflow_decide]
        exact decide_eq_false (Nat.not_le_of_gt (Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.sub_pos_of_lt hLt) (Nat.zero_lt_succ 0)) (Nat.le_trans (Nat.sub_le _ _) hM1)))
    | inl h2 =>
      have hB2LtB1 : b₂.toNat < b₁.toNat := Nat.lt_of_lt_of_le h2 h1
      have hMod : Nat.mod (b₁.toNat + (intWidthModulus w - b₂.toNat)) (intWidthModulus w) = b₁.toNat - b₂.toNat := by
        have hSum : b₁.toNat + (intWidthModulus w - b₂.toNat) = (b₁.toNat - b₂.toNat) + intWidthModulus w := by
          apply Nat.add_right_cancel (m := b₂.toNat)
          rw [Nat.add_assoc b₁.toNat, Nat.sub_add_cancel (Nat.le_of_lt h₂),
              Nat.add_right_comm (b₁.toNat - b₂.toNat), Nat.sub_add_cancel (Nat.le_of_lt hB2LtB1)]
        rw [hSum, nat_add_mod_right, nat_mod_eq_of_lt (Nat.lt_of_le_of_lt (Nat.sub_le _ _) h₁)]
      have hSubEq : Int.negSucc (intWidthModulus w - b₁.toNat - 1) - Int.ofNat b₂.toNat =
          Int.negSucc (intWidthModulus w - (b₁.toNat - b₂.toNat) - 1) := by
        cases hB2 : b₂.toNat with
        | zero => rw [Nat.sub_zero]; rfl
        | succ k =>
          change Int.negSucc ((intWidthModulus w - b₁.toNat - 1) + k + 1) =
            Int.negSucc (intWidthModulus w - (b₁.toNat - (k + 1)) - 1)
          apply congrArg Int.negSucc
          have hS : (intWidthModulus w - b₁.toNat) + (k + 1) = intWidthModulus w - (b₁.toNat - (k + 1)) := by
            have hA : (intWidthModulus w - b₁.toNat) + (k + 1) + (b₁.toNat - (k + 1)) = intWidthModulus w := by
              rw [Nat.add_assoc, Nat.add_comm (k + 1), Nat.sub_add_cancel (Nat.le_of_lt (hB2 ▸ hB2LtB1)),
                  Nat.sub_add_cancel (Nat.le_of_lt h₁)]
            exact nat_eq_sub_of_add_eq hA
          have hS2 : (intWidthModulus w - b₁.toNat - 1) + k + 1 + 1 = (intWidthModulus w - b₁.toNat) + (k + 1) := by
            rw [Nat.add_assoc _ k 1, Nat.add_right_comm _ (k + 1) 1, Nat.sub_add_cancel (Nat.sub_pos_of_lt h₁)]
          exact nat_eq_sub_of_add_eq (hS2.trans hS)
      rw [decodeScalar_signed_of_ge_half h1 h₁, decodeScalar_signed_of_lt_half h2,
          decide_eq_false (Nat.not_lt_of_ge h1), decide_eq_true h2, hMod,
          signed_overflow_congr w hSubEq, signed_negSucc_overflow_decide,
          signed_neg_wrap_overflow_decide w (Nat.lt_of_le_of_lt (Nat.sub_le _ _) h₁)]
      cases decide (b₁.toNat - b₂.toNat < intWidthHalfModulus w) <;> rfl

/-- Pure-`Nat` signed `.mulWithOverflow` closed form across all six widths. -/
theorem evalBinOp_mulWithOverflow_signed_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .mulWithOverflow (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) =
      .ok (.tuple [
        .scalar ⟨w, true, BitVec.ofNat 128 (Nat.mod (b₁.toNat * b₂.toNat) (intWidthModulus w))⟩,
        .bool (
          let mag₁ := if b₁.toNat < intWidthHalfModulus w then b₁.toNat else intWidthModulus w - b₁.toNat
          let mag₂ := if b₂.toNat < intWidthHalfModulus w then b₂.toNat else intWidthModulus w - b₂.toNat
          if decide (b₁.toNat < intWidthHalfModulus w) == decide (b₂.toNat < intWidthHalfModulus w)
          then decide (intWidthHalfModulus w ≤ mag₁ * mag₂)
          else decide (intWidthHalfModulus w < mag₁ * mag₂))
      ]) := by
  dsimp only [evalBinOp]; rw [ite_bool_false (b := BinOp.mulWithOverflow.isShift) rfl,
      ite_bool_false (same_scalar_guard_false w true)]
  dsimp only [evalArithOp]; rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (true && false && _)) rfl]
  refine (evalBinOp_withOverflow_body_signed w _).trans ?_
  have hVal : truncateBits w (bvOfInt 128 (decodeScalar ⟨w, true, b₁⟩ * decodeScalar ⟨w, true, b₂⟩)) =
      BitVec.ofNat 128 (Nat.mod (b₁.toNat * b₂.toNat) (intWidthModulus w)) := by
    apply bv128_eq_of_mod_eq
    rw [truncateBits_bvOfInt_toNat, intResidue_mul (intWidth_modulus_pos w),
        intResidue_decodeScalar_signed h₁, intResidue_decodeScalar_signed h₂]
  rw [hVal]; apply congrArg Except.ok; apply congrArg Val.tuple
  apply congrArg (fun fl => [Val.scalar _, Val.bool fl])
  cases Nat.lt_or_ge b₁.toNat (intWidthHalfModulus w) with
  | inl h1 =>
    cases Nat.lt_or_ge b₂.toNat (intWidthHalfModulus w) with
    | inl h2 =>
      rw [decodeScalar_signed_of_lt_half h1, decodeScalar_signed_of_lt_half h2,
          ite_prop_true h1, ite_prop_true h2, decide_eq_true h1, decide_eq_true h2]
      exact signed_ofNat_overflow_decide w (b₁.toNat * b₂.toNat)
    | inr h2 =>
      rw [decodeScalar_signed_of_lt_half h1, decodeScalar_signed_of_ge_half h2 h₂,
          ite_prop_true h1, ite_prop_false (Nat.not_lt_of_ge h2),
          decide_eq_true h1, decide_eq_false (Nat.not_lt_of_ge h2),
          signed_overflow_congr w (by
            change Int.negOfNat (b₁.toNat * (intWidthModulus w - b₂.toNat - 1 + 1)) =
              Int.negOfNat (b₁.toNat * (intWidthModulus w - b₂.toNat))
            rw [Nat.sub_add_cancel (Nat.sub_pos_of_lt h₂)])]
      exact signed_negOfNat_overflow_decide w _
  | inr h1 =>
    cases Nat.lt_or_ge b₂.toNat (intWidthHalfModulus w) with
    | inl h2 =>
      rw [decodeScalar_signed_of_ge_half h1 h₁, decodeScalar_signed_of_lt_half h2,
          ite_prop_false (Nat.not_lt_of_ge h1), ite_prop_true h2,
          decide_eq_false (Nat.not_lt_of_ge h1), decide_eq_true h2,
          signed_overflow_congr w (by
            change Int.negOfNat ((intWidthModulus w - b₁.toNat - 1 + 1) * b₂.toNat) =
              Int.negOfNat ((intWidthModulus w - b₁.toNat) * b₂.toNat)
            rw [Nat.sub_add_cancel (Nat.sub_pos_of_lt h₁)])]
      exact signed_negOfNat_overflow_decide w _
    | inr h2 =>
      rw [decodeScalar_signed_of_ge_half h1 h₁, decodeScalar_signed_of_ge_half h2 h₂,
          ite_prop_false (Nat.not_lt_of_ge h1), ite_prop_false (Nat.not_lt_of_ge h2),
          decide_eq_false (Nat.not_lt_of_ge h1), decide_eq_false (Nat.not_lt_of_ge h2),
          signed_overflow_congr w (by
            change Int.ofNat ((intWidthModulus w - b₁.toNat - 1 + 1) * (intWidthModulus w - b₂.toNat - 1 + 1)) =
              Int.ofNat ((intWidthModulus w - b₁.toNat) * (intWidthModulus w - b₂.toNat))
            rw [Nat.sub_add_cancel (Nat.sub_pos_of_lt h₁), Nat.sub_add_cancel (Nat.sub_pos_of_lt h₂)])]
      exact signed_ofNat_overflow_decide w _

private theorem signed_bias_of_lt_half {w : IntWidth} {x : Nat} (h : x < intWidthHalfModulus w) :
    Nat.mod (x + intWidthHalfModulus w) (intWidthModulus w) = x + intWidthHalfModulus w :=
  nat_mod_eq_of_lt (by rw [intWidthModulus_eq_half_add_half w]; exact Nat.add_lt_add_right h _)
private theorem signed_bias_lt_half_of_ge {w : IntWidth} {x : Nat} (hGe : intWidthHalfModulus w ≤ x) (hLt : x < intWidthModulus w) :
    x - intWidthHalfModulus w < intWidthHalfModulus w :=
  nat_lt_of_add_lt_add_right (by rw [Nat.sub_add_cancel hGe, ← intWidthModulus_eq_half_add_half w]; exact hLt)
private theorem signed_bias_of_ge_half {w : IntWidth} {x : Nat} (hGe : intWidthHalfModulus w ≤ x) (hLt : x < intWidthModulus w) :
    Nat.mod (x + intWidthHalfModulus w) (intWidthModulus w) = x - intWidthHalfModulus w := by
  have hSum : x + intWidthHalfModulus w = (x - intWidthHalfModulus w) + intWidthModulus w := by
    rw [intWidthModulus_eq_half_add_half w, ← Nat.add_assoc, Nat.sub_add_cancel hGe]
  rw [hSum, nat_add_mod_right, nat_mod_eq_of_lt (Nat.lt_trans (signed_bias_lt_half_of_ge hGe hLt) (intWidthHalfModulus_lt_modulus w))]

/-- Order-preserving two's-complement `<` characterization: adding the sign
bit `intWidthHalfModulus w` modulo `intWidthModulus w` maps signed order onto
ordinary `Nat` `<`. -/
theorem decodeScalar_signed_lt_iff {w : IntWidth} {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    (decodeScalar ⟨w, true, b₁⟩ < decodeScalar ⟨w, true, b₂⟩) ↔
      Nat.mod (b₁.toNat + intWidthHalfModulus w) (intWidthModulus w) <
        Nat.mod (b₂.toNat + intWidthHalfModulus w) (intWidthModulus w) := by
  cases Nat.lt_or_ge b₁.toNat (intWidthHalfModulus w) with
  | inl h1 => cases Nat.lt_or_ge b₂.toNat (intWidthHalfModulus w) with
    | inl h2 =>
      rw [decodeScalar_signed_of_lt_half h1, decodeScalar_signed_of_lt_half h2, signed_bias_of_lt_half h1, signed_bias_of_lt_half h2, int_ofNat_lt_iff]
      exact ⟨fun h => Nat.add_lt_add_right h _, nat_lt_of_add_lt_add_right⟩
    | inr h2 =>
      rw [decodeScalar_signed_of_lt_half h1, decodeScalar_signed_of_ge_half h2 h₂, signed_bias_of_lt_half h1, signed_bias_of_ge_half h2 h₂]
      exact ⟨fun h => False.elim (int_not_ofNat_lt_negSucc _ _ h), fun h => False.elim (Nat.not_lt_of_ge (Nat.le_add_left _ _) (Nat.lt_trans h (signed_bias_lt_half_of_ge h2 h₂)))⟩
  | inr h1 => cases Nat.lt_or_ge b₂.toNat (intWidthHalfModulus w) with
    | inl h2 =>
      rw [decodeScalar_signed_of_ge_half h1 h₁, decodeScalar_signed_of_lt_half h2, signed_bias_of_ge_half h1 h₁, signed_bias_of_lt_half h2]
      exact ⟨fun _ => Nat.lt_of_lt_of_le (signed_bias_lt_half_of_ge h1 h₁) (Nat.le_add_left _ _), fun _ => int_negSucc_lt_ofNat _ _⟩
    | inr h2 =>
      rw [decodeScalar_signed_of_ge_half h1 h₁, decodeScalar_signed_of_ge_half h2 h₂, signed_bias_of_ge_half h1 h₁, signed_bias_of_ge_half h2 h₂, int_negSucc_lt_negSucc_iff]
      have hP1 := Nat.sub_pos_of_lt h₁; have hP2 := Nat.sub_pos_of_lt h₂
      refine ⟨fun h => ?_, fun h => ?_⟩
      · have hSubLt : intWidthModulus w - b₂.toNat < intWidthModulus w - b₁.toNat := by rw [← Nat.sub_add_cancel hP2, ← Nat.sub_add_cancel hP1]; exact Nat.succ_lt_succ h
        have hLtB : b₁.toNat < b₂.toNat := by cases Nat.lt_or_ge b₁.toNat b₂.toNat with | inl hL => exact hL | inr hG => exact False.elim (Nat.not_le_of_gt hSubLt (Nat.sub_le_sub_left hG _))
        exact nat_lt_of_add_lt_add_right (by rw [Nat.sub_add_cancel h1, Nat.sub_add_cancel h2]; exact hLtB)
      · have hLtB : b₁.toNat < b₂.toNat := by rw [← Nat.sub_add_cancel h1, ← Nat.sub_add_cancel h2]; exact Nat.add_lt_add_right h _
        have hSubLt : intWidthModulus w - b₂.toNat < intWidthModulus w - b₁.toNat := by
          cases Nat.lt_or_ge (intWidthModulus w - b₂.toNat) (intWidthModulus w - b₁.toNat) with
          | inl hL => exact hL
          | inr hG =>
            have hGt := Nat.lt_of_le_of_lt (Nat.add_le_add_right hG b₁.toNat) (Nat.add_lt_add_left hLtB (intWidthModulus w - b₂.toNat))
            rw [Nat.sub_add_cancel (Nat.le_of_lt h₁), Nat.sub_add_cancel (Nat.le_of_lt h₂)] at hGt; exact False.elim (Nat.lt_irrefl _ hGt)
        rw [← Nat.sub_add_cancel hP2, ← Nat.sub_add_cancel hP1] at hSubLt; exact Nat.lt_of_succ_lt_succ hSubLt
private theorem int_le_iff_not_gt (a b : Int) : (a ≤ b) ↔ ¬ (b < a) := by
  cases a with
  | ofNat x => cases b with
    | ofNat y => rw [int_ofNat_le_iff, int_ofNat_lt_iff]; exact ⟨Nat.not_lt_of_ge, fun h => by cases Nat.lt_or_ge y x with | inl hL => exact False.elim (h hL) | inr hG => exact hG⟩
    | negSucc y => exact ⟨fun h => False.elim (int_not_ofNat_le_negSucc x y h), fun h => False.elim (h (int_negSucc_lt_ofNat y x))⟩
  | negSucc x => cases b with
    | ofNat y => exact ⟨fun _ => int_not_ofNat_lt_negSucc y x, fun _ => int_negSucc_le_ofNat x y⟩
    | negSucc y => rw [int_negSucc_le_negSucc_iff, int_negSucc_lt_negSucc_iff]; exact ⟨Nat.not_lt_of_ge, fun h => by cases Nat.lt_or_ge x y with | inl hL => exact False.elim (h hL) | inr hG => exact hG⟩

/-- Order-preserving two's-complement `≤` characterization on `Nat`. -/
theorem decodeScalar_signed_le_iff {w : IntWidth} {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    (decodeScalar ⟨w, true, b₁⟩ ≤ decodeScalar ⟨w, true, b₂⟩) ↔
      Nat.mod (b₁.toNat + intWidthHalfModulus w) (intWidthModulus w) ≤
        Nat.mod (b₂.toNat + intWidthHalfModulus w) (intWidthModulus w) := by
  rw [int_le_iff_not_gt, decodeScalar_signed_lt_iff h₂ h₁]
  exact ⟨fun h => by cases Nat.lt_or_ge (Nat.mod (b₂.toNat + intWidthHalfModulus w) (intWidthModulus w)) (Nat.mod (b₁.toNat + intWidthHalfModulus w) (intWidthModulus w)) with | inl hL => exact False.elim (h hL) | inr hG => exact hG, Nat.not_lt_of_ge⟩

/-- Width-parametric signed `.lt` closed form across all six widths. -/
theorem evalBinOp_lt_signed_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .lt (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) =
      .ok (.bool (decide (Nat.mod (b₁.toNat + intWidthHalfModulus w) (intWidthModulus w) <
        Nat.mod (b₂.toNat + intWidthHalfModulus w) (intWidthModulus w)))) := by
  rw [(evalBinOp_cmp_eq w true b₁ b₂).2.2.1, decide_eq_of_iff (decodeScalar_signed_lt_iff h₁ h₂)]

/-- Width-parametric signed `.le` closed form across all six widths. -/
theorem evalBinOp_le_signed_eq (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) :
    evalBinOp .le (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) =
      .ok (.bool (decide (Nat.mod (b₁.toNat + intWidthHalfModulus w) (intWidthModulus w) ≤
        Nat.mod (b₂.toNat + intWidthHalfModulus w) (intWidthModulus w)))) := by
  rw [(evalBinOp_cmp_eq w true b₁ b₂).2.2.2.1, decide_eq_of_iff (decodeScalar_signed_le_iff h₁ h₂)]

/-- Signed `.lt` closed form when both operands are non-negative. -/
theorem evalBinOp_lt_signed_of_lt_half (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthHalfModulus w) (h₂ : b₂.toNat < intWidthHalfModulus w) :
    evalBinOp .lt (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) = .ok (.bool (decide (b₁.toNat < b₂.toNat))) := by
  rw [(evalBinOp_cmp_eq w true b₁ b₂).2.2.1, decodeScalar_signed_of_lt_half h₁, decodeScalar_signed_of_lt_half h₂, decide_eq_of_iff (int_ofNat_lt_iff _ _)]

/-- Signed `.le` closed form when both operands are non-negative. -/
theorem evalBinOp_le_signed_of_lt_half (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthHalfModulus w) (h₂ : b₂.toNat < intWidthHalfModulus w) :
    evalBinOp .le (.scalar ⟨w, true, b₁⟩) (.scalar ⟨w, true, b₂⟩) = .ok (.bool (decide (b₁.toNat ≤ b₂.toNat))) := by
  rw [(evalBinOp_cmp_eq w true b₁ b₂).2.2.2.1, decodeScalar_signed_of_lt_half h₁, decodeScalar_signed_of_lt_half h₂, decide_eq_of_iff (int_ofNat_le_iff _ _)]

/-! ### Signed Wrapping Shifts & UB-Guarded `*Unchecked` Shifts -/

/-- Width-parametric signed wrapping `.shl` closed form for any shift-amount
operand that decodes to `Int.ofNat b₂.toNat`. -/
theorem evalBinOp_shl_signed_of_decode_eq (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) :
    evalBinOp .shl (.scalar ⟨w, true, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128
        (Nat.mod (Nat.shiftLeft b₁.toNat (Nat.mod b₂.toNat w.bitWidth)) (intWidthModulus w))⟩) := by
  rw [evalBinOp_shl_eq, h₂, intEmod_ofNat]; apply congrArg Except.ok
  apply congrArg (fun bv => Val.scalar ⟨w, true, bv⟩); apply bv128_eq_of_mod_eq
  dsimp only [Int.toNat]
  rw [truncateBits_bvOfInt_toNat, intResidue_intShiftLeft (intWidth_modulus_pos w),
      intResidue_decodeScalar_signed h₁]

/-- Width-parametric signed wrapping `.shl` closed form with unsigned RHS. -/
theorem evalBinOp_shl_signed_eq (w rw_ : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus rw_) :
    evalBinOp .shl (.scalar ⟨w, true, b₁⟩) (.scalar ⟨rw_, false, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128
        (Nat.mod (Nat.shiftLeft b₁.toNat (Nat.mod b₂.toNat w.bitWidth)) (intWidthModulus w))⟩) :=
  evalBinOp_shl_signed_of_decode_eq w rw_ false h₁ (decodeScalar_unsigned_of_lt h₂)

/-- Signed arithmetic `.shr` closed form on non-negative LHS (`b₁ < 2^(w-1)`).
-/
theorem evalBinOp_shr_signed_of_lt_half (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthHalfModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) :
    evalBinOp .shr (.scalar ⟨w, true, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, true,
        BitVec.ofNat 128 (Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth))⟩) := by
  rw [evalBinOp_shr_eq, decodeScalar_signed_of_lt_half h₁, h₂, intEmod_ofNat]
  apply congrArg Except.ok; apply congrArg (fun bv => Val.scalar ⟨w, true, bv⟩)
  apply bitVec_eq_of_toNat_eq; dsimp only [Int.toNat, intShiftRight]
  have hLt : Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth) < intWidthModulus w :=
    Nat.lt_of_le_of_lt (Nat.shiftRight_le _ _) (Nat.lt_trans h₁ (intWidthHalfModulus_lt_modulus w))
  rw [truncateBits_bvOfInt_ofNat_toNat, nat_mod_eq_of_lt hLt]
  change _ = Nat.mod _ (Nat.pow 2 128)
  rw [nat_mod_eq_of_lt (Nat.lt_of_lt_of_le hLt (intWidthModulus_le_pow_128 w))]

/-- Signed arithmetic `.shr` closed form on negative LHS (`2^(w-1) ≤ b₁ < 2^w`),
sign-extending with leading `1` bits. -/
theorem evalBinOp_shr_signed_of_ge_half (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (hGe : intWidthHalfModulus w ≤ b₁.toNat)
    (hLt : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) :
    evalBinOp .shr (.scalar ⟨w, true, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128 (intWidthModulus w -
        (Nat.shiftRight (intWidthModulus w - b₁.toNat - 1)
          (Nat.mod b₂.toNat w.bitWidth) + 1))⟩) := by
  rw [evalBinOp_shr_eq, decodeScalar_signed_of_ge_half hGe hLt, h₂, intEmod_ofNat]
  apply congrArg Except.ok; apply congrArg (fun bv => Val.scalar ⟨w, true, bv⟩)
  apply bitVec_eq_of_toNat_eq; dsimp only [Int.toNat, intShiftRight]
  have hMagLt : Nat.shiftRight (intWidthModulus w - b₁.toNat - 1)
      (Nat.mod b₂.toNat w.bitWidth) < intWidthModulus w :=
    Nat.lt_of_le_of_lt (Nat.shiftRight_le _ _)
      (Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.sub_pos_of_lt hLt) (Nat.zero_lt_succ 0))
        (Nat.sub_le (intWidthModulus w) b₁.toNat))
  rw [truncateBits_bvOfInt_negSucc_toNat, nat_mod_eq_of_lt hMagLt]
  change _ = Nat.mod _ (Nat.pow 2 128)
  exact (nat_mod_eq_of_lt (Nat.lt_of_lt_of_le
    (Nat.sub_lt (intWidth_modulus_pos w) (Nat.zero_lt_succ _))
    (intWidthModulus_le_pow_128 w))).symm

/-- Unified signed arithmetic `.shr` closed form across both sign halves. -/
theorem evalBinOp_shr_signed_eq (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) :
    evalBinOp .shr (.scalar ⟨w, true, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128
        (if b₁.toNat < intWidthHalfModulus w then
          Nat.shiftRight b₁.toNat (Nat.mod b₂.toNat w.bitWidth)
        else intWidthModulus w - (Nat.shiftRight (intWidthModulus w - b₁.toNat - 1)
          (Nat.mod b₂.toNat w.bitWidth) + 1))⟩) := by
  cases Nat.lt_or_ge b₁.toNat (intWidthHalfModulus w) with
  | inl hLt => rw [ite_prop_true hLt]; exact evalBinOp_shr_signed_of_lt_half w rw_ rs hLt h₂
  | inr hGe => rw [ite_prop_false (Nat.not_lt_of_ge hGe)]; exact evalBinOp_shr_signed_of_ge_half w rw_ rs hGe h₁ h₂

private theorem intWidth_bitWidth_pos (w : IntWidth) : 0 < w.bitWidth := by cases w <;> decide

private theorem evalBinOp_shlUnchecked_eq_shl (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) {b₂ : BitVec 128}
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hAmt : b₂.toNat < w.bitWidth) :
    evalBinOp .shlUnchecked (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      evalBinOp .shl (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) := by
  dsimp only [evalBinOp]; rw [ite_bool_true (b := BinOp.shlUnchecked.isShift) rfl,
      ite_bool_true (b := BinOp.shl.isShift) rfl, h₂]; dsimp only [evalShiftOp]
  rw [intEmod_ofNat, nat_mod_eq_of_lt hAmt, int_bne_self_false]
  cases s with
  | false => rw [truncateScalar_unsigned_eq]; dsimp only; rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (false && _)) rfl]
  | true => rw [truncateScalar_signed_eq]; dsimp only; rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (false && _)) rfl]

private theorem evalBinOp_shrUnchecked_eq_shr (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) {b₂ : BitVec 128}
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hAmt : b₂.toNat < w.bitWidth) :
    evalBinOp .shrUnchecked (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      evalBinOp .shr (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) := by
  dsimp only [evalBinOp]; rw [ite_bool_true (b := BinOp.shrUnchecked.isShift) rfl,
      ite_bool_true (b := BinOp.shr.isShift) rfl, h₂]; dsimp only [evalShiftOp]
  rw [intEmod_ofNat, nat_mod_eq_of_lt hAmt, int_bne_self_false]
  cases s with
  | false => rw [truncateScalar_unsigned_eq]; dsimp only; rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (false && _)) rfl]
  | true => rw [truncateScalar_signed_eq]; dsimp only; rw [ite_bool_false (b := (false && _)) rfl, ite_bool_false (b := (false && _)) rfl]

private theorem evalBinOp_shiftUnchecked_ub_of_ne (op : BinOp)
    (hShift : op.isShift = true) (hUnch : op.isUnchecked = true)
    (w : IntWidth) (s : Bool) (b₁ : BitVec 128) (rw_ : IntWidth) (rs : Bool) (b₂ : BitVec 128)
    (hNe : intEmod (decodeScalar ⟨rw_, rs, b₂⟩) (Int.ofNat w.bitWidth) ≠ decodeScalar ⟨rw_, rs, b₂⟩) :
    evalBinOp op (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) = .error .undefined := by
  dsimp only [evalBinOp]; rw [ite_bool_true hShift]; dsimp only [evalShiftOp]
  cases s with
  | false => rw [truncateScalar_unsigned_eq]; dsimp only; rw [int_bne_true_of_ne hNe, hUnch]; rfl
  | true => rw [truncateScalar_signed_eq]; dsimp only; rw [int_bne_true_of_ne hNe, hUnch]; rfl

private theorem evalBinOp_shiftUnchecked_ub_of_ge_aux (op : BinOp)
    (hShift : op.isShift = true) (hUnch : op.isUnchecked = true)
    (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) {b₂ : BitVec 128}
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat)
    (hGe : w.bitWidth ≤ b₂.toNat) :
    evalBinOp op (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .error .undefined := by
  apply evalBinOp_shiftUnchecked_ub_of_ne op hShift hUnch w s b₁ rw_ rs b₂
  rw [h₂, intEmod_ofNat]; intro hEq; injection hEq with hNat
  have hLt := nat_mod_lt b₂.toNat (intWidth_bitWidth_pos w)
  rw [hNat] at hLt; exact Nat.not_le_of_gt hLt hGe

private theorem evalBinOp_shiftUnchecked_ub_of_neg_aux (op : BinOp)
    (hShift : op.isShift = true) (hUnch : op.isUnchecked = true)
    (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) {b₂ : BitVec 128} {m : Nat}
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.negSucc m) :
    evalBinOp op (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .error .undefined := by
  apply evalBinOp_shiftUnchecked_ub_of_ne op hShift hUnch w s b₁ rw_ rs b₂
  rw [h₂, intEmod_negSucc_of_pos m w.bitWidth (intWidth_bitWidth_pos w)]
  intro hEq; nomatch hEq

/-- Unsigned `.shlUnchecked` closed form when `b₂ < w.bitWidth`. -/
theorem evalBinOp_shlUnchecked_unsigned_of_lt (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hAmt : b₂.toNat < w.bitWidth) :
    evalBinOp .shlUnchecked (.scalar ⟨w, false, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 (Nat.mod (Nat.shiftLeft b₁.toNat b₂.toNat) (intWidthModulus w))⟩) := by
  rw [evalBinOp_shlUnchecked_eq_shl w false b₁ rw_ rs h₂ hAmt,
      evalBinOp_shl_unsigned_of_decode_eq w rw_ rs h₁ h₂, nat_mod_eq_of_lt hAmt]

/-- Signed `.shlUnchecked` closed form when `b₂ < w.bitWidth`. -/
theorem evalBinOp_shlUnchecked_signed_of_lt (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hAmt : b₂.toNat < w.bitWidth) :
    evalBinOp .shlUnchecked (.scalar ⟨w, true, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128 (Nat.mod (Nat.shiftLeft b₁.toNat b₂.toNat) (intWidthModulus w))⟩) := by
  rw [evalBinOp_shlUnchecked_eq_shl w true b₁ rw_ rs h₂ hAmt,
      evalBinOp_shl_signed_of_decode_eq w rw_ rs h₁ h₂, nat_mod_eq_of_lt hAmt]

/-- `.shlUnchecked` faults with `.undefined` when `b₂ ≥ w.bitWidth`. -/
theorem evalBinOp_shlUnchecked_ub_of_ge (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) {b₂ : BitVec 128}
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hGe : w.bitWidth ≤ b₂.toNat) :
    evalBinOp .shlUnchecked (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) = .error .undefined :=
  evalBinOp_shiftUnchecked_ub_of_ge_aux .shlUnchecked rfl rfl w s b₁ rw_ rs h₂ hGe

/-- `.shlUnchecked` faults with `.undefined` on a negative shift amount. -/
theorem evalBinOp_shlUnchecked_ub_of_neg (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) {b₂ : BitVec 128} {m : Nat}
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.negSucc m) :
    evalBinOp .shlUnchecked (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) = .error .undefined :=
  evalBinOp_shiftUnchecked_ub_of_neg_aux .shlUnchecked rfl rfl w s b₁ rw_ rs h₂

/-- Unsigned `.shrUnchecked` closed form when `b₂ < w.bitWidth`. -/
theorem evalBinOp_shrUnchecked_unsigned_of_lt (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hAmt : b₂.toNat < w.bitWidth) :
    evalBinOp .shrUnchecked (.scalar ⟨w, false, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 (Nat.shiftRight b₁.toNat b₂.toNat)⟩) := by
  rw [evalBinOp_shrUnchecked_eq_shr w false b₁ rw_ rs h₂ hAmt,
      evalBinOp_shr_unsigned_of_decode_eq w rw_ rs h₁ h₂, nat_mod_eq_of_lt hAmt]

/-- Signed `.shrUnchecked` closed form on non-negative LHS (`b₂ < w.bitWidth`).
-/
theorem evalBinOp_shrUnchecked_signed_of_lt_half (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (h₁ : b₁.toNat < intWidthHalfModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hAmt : b₂.toNat < w.bitWidth) :
    evalBinOp .shrUnchecked (.scalar ⟨w, true, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128 (Nat.shiftRight b₁.toNat b₂.toNat)⟩) := by
  rw [evalBinOp_shrUnchecked_eq_shr w true b₁ rw_ rs h₂ hAmt,
      evalBinOp_shr_signed_of_lt_half w rw_ rs h₁ h₂, nat_mod_eq_of_lt hAmt]

/-- Signed `.shrUnchecked` closed form on negative LHS (`b₂ < w.bitWidth`). -/
theorem evalBinOp_shrUnchecked_signed_of_ge_half (w rw_ : IntWidth) (rs : Bool)
    {b₁ b₂ : BitVec 128} (hGe : intWidthHalfModulus w ≤ b₁.toNat) (hLt : b₁.toNat < intWidthModulus w)
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hAmt : b₂.toNat < w.bitWidth) :
    evalBinOp .shrUnchecked (.scalar ⟨w, true, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) =
      .ok (.scalar ⟨w, true, BitVec.ofNat 128 (intWidthModulus w -
        (Nat.shiftRight (intWidthModulus w - b₁.toNat - 1) b₂.toNat + 1))⟩) := by
  rw [evalBinOp_shrUnchecked_eq_shr w true b₁ rw_ rs h₂ hAmt,
      evalBinOp_shr_signed_of_ge_half w rw_ rs hGe hLt h₂, nat_mod_eq_of_lt hAmt]

/-- `.shrUnchecked` faults with `.undefined` when `b₂ ≥ w.bitWidth`. -/
theorem evalBinOp_shrUnchecked_ub_of_ge (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) {b₂ : BitVec 128}
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.ofNat b₂.toNat) (hGe : w.bitWidth ≤ b₂.toNat) :
    evalBinOp .shrUnchecked (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) = .error .undefined :=
  evalBinOp_shiftUnchecked_ub_of_ge_aux .shrUnchecked rfl rfl w s b₁ rw_ rs h₂ hGe

/-- `.shrUnchecked` faults with `.undefined` on a negative shift amount. -/
theorem evalBinOp_shrUnchecked_ub_of_neg (w : IntWidth) (s : Bool) (b₁ : BitVec 128)
    (rw_ : IntWidth) (rs : Bool) {b₂ : BitVec 128} {m : Nat}
    (h₂ : decodeScalar ⟨rw_, rs, b₂⟩ = Int.negSucc m) :
    evalBinOp .shrUnchecked (.scalar ⟨w, s, b₁⟩) (.scalar ⟨rw_, rs, b₂⟩) = .error .undefined :=
  evalBinOp_shiftUnchecked_ub_of_neg_aux .shrUnchecked rfl rfl w s b₁ rw_ rs h₂

/-! ### `CoreCallOp.numDivCeil` Closed Forms -/

/-- Equivalence between `CoreContracts`'s remainder-branch ceiling division and
`HDiv.hDiv (l + r - 1) r` (matching `Anneal.ListChunks.divCeil_eq_add_sub_div`
under `rw` without introducing an import edge on `Anneal.ListChunks`). -/
theorem nat_divCeil_rem_eq_add_sub_div {l r : Nat} (hr : 0 < r) :
    (if Nat.blt 0 (Nat.mod l r) then Nat.div l r + 1 else Nat.div l r) = HDiv.hDiv (l + r - 1) r := by
  have hAux : ∀ q, r * q + Nat.mod l r = l →
      (if Nat.blt 0 (Nat.mod l r) then q + 1 else q) = HDiv.hDiv (l + r - 1) r := by
    intro q hDecomp; have hRemLt := nat_mod_lt l hr
    cases hRem : Nat.mod l r with
    | zero =>
      rw [hRem, Nat.add_zero] at hDecomp
      have hSum : l + r - 1 = (r - 1) + q * r := by rw [← hDecomp, Nat.mul_comm r q, Nat.add_sub_assoc hr, Nat.add_comm]
      rw [hSum, Nat.add_mul_div_right (r - 1) q hr, Nat.div_eq_of_lt (Nat.sub_lt hr (Nat.zero_lt_succ 0)), Nat.zero_add]; rfl
    | succ rem' =>
      rw [hRem] at hDecomp hRemLt
      have hSum : l + r - 1 = rem' + (q + 1) * r := by
        rw [← hDecomp, Nat.mul_comm r q, Nat.add_assoc (q * r) (rem' + 1) r, Nat.add_comm (rem' + 1) r,
            ← Nat.add_assoc (q * r) r (rem' + 1), ← Nat.succ_mul, ← Nat.add_assoc (q.succ * r) rem' 1, Nat.add_sub_cancel, Nat.add_comm (q.succ * r) rem']
      rw [hSum, Nat.add_mul_div_right rem' (q + 1) hr, Nat.div_eq_of_lt (Nat.lt_of_succ_lt hRemLt), Nat.zero_add]; rfl
  exact hAux (Nat.div l r) (Nat.div_add_mod l r)
private theorem nat_divCeil_le_self {l r : Nat} (hr : 0 < r) : HDiv.hDiv (l + r - 1) r ≤ l := by
  cases l with
  | zero => rw [Nat.zero_add, Nat.div_eq_of_lt (Nat.sub_lt hr (Nat.zero_lt_succ 0))]; exact Nat.le_refl 0
  | succ m => rw [show m + 1 + r - 1 = m + r from by rw [Nat.add_right_comm, Nat.add_sub_cancel], Nat.add_div_right m hr]; exact Nat.succ_le_succ (Nat.div_le_self m r)
private theorem intWidth_beq_self (w : IntWidth) : IntWidth.beq w w = true := by cases w <;> rfl
private theorem mirTy_beq_int_self (w : IntWidth) (s : Bool) : MirTy.beq (.int w s) (.int w s) = true := by
  dsimp only [MirTy.beq]; rw [intWidth_beq_self w]; cases s <;> rfl
private theorem execCoreContractOpInfallible_numDivCeil_unfold (m : MemoryState) (w : IntWidth) (b₁ b₂ : BitVec 128) :
    execCoreContractOpInfallible m (.numDivCeil w false) [(.int w false, .scalar ⟨w, false, b₁⟩), (.int w false, .scalar ⟨w, false, b₂⟩)] (.int w false) =
      let l := (truncateBits w b₁).toNat; let r := (truncateBits w b₂).toNat
      if Nat.beq r 0 then .error corePanicTrap
      else .ok (.scalar ⟨w, false, truncateBits w (BitVec.ofNat 128 (if Nat.blt 0 (Nat.mod l r) then Nat.div l r + 1 else Nat.div l r))⟩, m) := by
  change (if false || false || false || !IntWidth.beq w w || !IntWidth.beq w w || !MirTy.beq (.int w false) (.int w false) then Except.error FaultKind.unsupported
    else let l := (truncateBits w b₁).toNat; let r := (truncateBits w b₂).toNat
      if Nat.beq r 0 then Except.error corePanicTrap
      else Except.ok (Val.scalar ⟨w, false, truncateBits w (BitVec.ofNat 128 (if Nat.blt 0 (Nat.mod l r) then Nat.div l r + 1 else Nat.div l r))⟩, m)) = _
  rw [intWidth_beq_self w, mirTy_beq_int_self w false]; rfl

/-- Closed form for `execCoreContractOpInfallible` on `CoreCallOp.numDivCeil`
with a non-zero unsigned divisor (`0 < b₂.toNat`). -/
theorem execCoreContractOpInfallible_numDivCeil_ok (m : MemoryState) (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) (hPos : 0 < b₂.toNat) :
    execCoreContractOpInfallible m (.numDivCeil w false) [(.int w false, .scalar ⟨w, false, b₁⟩), (.int w false, .scalar ⟨w, false, b₂⟩)] (.int w false) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 (HDiv.hDiv (b₁.toNat + b₂.toNat - 1) b₂.toNat)⟩, m) := by
  rw [execCoreContractOpInfallible_numDivCeil_unfold]; dsimp only
  rw [toNat_truncateBits, toNat_truncateBits, nat_mod_eq_of_lt h₁, nat_mod_eq_of_lt h₂]
  have hNe0 : Nat.beq b₂.toNat 0 = false := by cases hb : b₂.toNat with | zero => rw [hb] at hPos; exact False.elim (Nat.lt_irrefl 0 hPos) | succ _ => rfl
  rw [hNe0, ite_bool_false rfl, nat_divCeil_rem_eq_add_sub_div hPos]
  have hResLt := Nat.lt_of_le_of_lt (nat_divCeil_le_self hPos) h₁
  rw [truncateBits_of_toNat_lt (by change Nat.mod _ (Nat.pow 2 128) < intWidthModulus w; rw [nat_mod_eq_of_lt (Nat.lt_of_lt_of_le hResLt (intWidthModulus_le_pow_128 w))]; exact hResLt)]

/-- `execCoreContractOpInfallible` on `CoreCallOp.numDivCeil` traps with
`corePanicTrap` when the unsigned divisor is `0`. -/
theorem execCoreContractOpInfallible_numDivCeil_zero (m : MemoryState) (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₂ : b₂.toNat < intWidthModulus w) (hZero : b₂.toNat = 0) :
    execCoreContractOpInfallible m (.numDivCeil w false) [(.int w false, .scalar ⟨w, false, b₁⟩), (.int w false, .scalar ⟨w, false, b₂⟩)] (.int w false) = .error corePanicTrap := by
  rw [execCoreContractOpInfallible_numDivCeil_unfold]; dsimp only; rw [toNat_truncateBits, nat_mod_eq_of_lt h₂, hZero]; rfl

/-- Closed form for `execCoreContractOpOutcome` on `CoreCallOp.numDivCeil` with
a non-zero unsigned divisor. -/
theorem execCoreContractOpOutcome_numDivCeil_ok (m : MemoryState) (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) (hPos : 0 < b₂.toNat) :
    execCoreContractOpOutcome m (.numDivCeil w false) [(.int w false, .scalar ⟨w, false, b₁⟩), (.int w false, .scalar ⟨w, false, b₂⟩)] (.int w false) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 (HDiv.hDiv (b₁.toNat + b₂.toNat - 1) b₂.toNat)⟩) m := by
  change CoreCallOutcome.ofExcept (execCoreContractOpInfallible m (.numDivCeil w false) _ _) = _
  rw [execCoreContractOpInfallible_numDivCeil_ok m w h₁ h₂ hPos]; rfl

/-- `execCoreContractOpOutcome` on `CoreCallOp.numDivCeil` faults with
`corePanicTrap` when the unsigned divisor is `0`. -/
theorem execCoreContractOpOutcome_numDivCeil_zero (m : MemoryState) (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₂ : b₂.toNat < intWidthModulus w) (hZero : b₂.toNat = 0) :
    execCoreContractOpOutcome m (.numDivCeil w false) [(.int w false, .scalar ⟨w, false, b₁⟩), (.int w false, .scalar ⟨w, false, b₂⟩)] (.int w false) = .fault corePanicTrap := by
  change CoreCallOutcome.ofExcept (execCoreContractOpInfallible m (.numDivCeil w false) _ _) = _
  rw [execCoreContractOpInfallible_numDivCeil_zero m w h₂ hZero]; rfl

/-- Closed form for `execCoreCallOpWithMemOutcome` on `CoreCallOp.numDivCeil`
with a non-zero unsigned divisor. -/
theorem evalCoreCallOp_numDivCeil_ok (m : MemoryState) (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₁ : b₁.toNat < intWidthModulus w) (h₂ : b₂.toNat < intWidthModulus w) (hPos : 0 < b₂.toNat) :
    execCoreCallOpWithMemOutcome m (.numDivCeil w false) [(.int w false, .scalar ⟨w, false, b₁⟩), (.int w false, .scalar ⟨w, false, b₂⟩)] (.int w false) =
      .ok (.scalar ⟨w, false, BitVec.ofNat 128 (HDiv.hDiv (b₁.toNat + b₂.toNat - 1) b₂.toNat)⟩) m :=
  execCoreContractOpOutcome_numDivCeil_ok m w h₁ h₂ hPos

/-- `execCoreCallOpWithMemOutcome` on `CoreCallOp.numDivCeil` faults with
`corePanicTrap` when the unsigned divisor is `0`. -/
theorem evalCoreCallOp_numDivCeil_zero (m : MemoryState) (w : IntWidth) {b₁ b₂ : BitVec 128}
    (h₂ : b₂.toNat < intWidthModulus w) (hZero : b₂.toNat = 0) :
    execCoreCallOpWithMemOutcome m (.numDivCeil w false) [(.int w false, .scalar ⟨w, false, b₁⟩), (.int w false, .scalar ⟨w, false, b₂⟩)] (.int w false) = .fault corePanicTrap :=
  execCoreContractOpOutcome_numDivCeil_zero m w h₂ hZero

end Anneal.MirWp

end
