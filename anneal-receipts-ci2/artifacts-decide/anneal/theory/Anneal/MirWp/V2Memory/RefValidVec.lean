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
public import Init.Data.BitVec.BasicAux
public import Init.Data.Int.Basic
public import Init.Data.Nat.Basic
public import Init.Data.Nat.Div.Basic
public import Init.Data.Nat.Bitwise.Basic
public import Init.Data.List.Basic
public import Init.Control.Except
public import Trusted
public import Trusted.MirAst
public import Trusted.MirSemantics
public import Anneal.MirWp.Core
public import Anneal.MirWp.Scalars
public import Anneal.MirWp.Reflection
public import Anneal.MirWp.V2Memory.Core
public import Anneal.MirWp.V2Memory.RefValidCore
public import Anneal.MirWp.V2Memory.Refs

public section

/-!
# Profile v2 heap-buffer and `Vec` to slice-reference validity bridges. (`Anneal.MirWp.V2Memory.RefValidVec`)
-/

namespace Anneal.MirWp

open Trusted.MirAst Trusted.MirSemantics
open V2Memory.Internal

theorem refValidInMem_slice_of_heapBufValidInMem {m : MemoryState}
    {reqMut : Mutability} {elem : MirTy} {p : PtrVal} {cap len : UInt64}
    (hAdm : (!isSizedNoRefV2Ty elem && !isOwnedDataTyV2 elem) = false)
    (hNotInt : isIntMirTy elem = false)
    (hInh : isInhabitedV2Ty elem = true)
    (hHeap : tyHasHeapHandleV2 elem = true → ∀ aid a, p.allocId = some aid →
      findAllocation aid m.allocations = some a → ∃ vs vis',
      heapElemsOfV2 m elem p len.toNat = .ok vs ∧
        recAllValsV2
          (fun vis v =>
            recOwnedValidAtV2 m (Mutability.beq reqMut .mut)
              (m.allocations.length + 2) vis elem v)
          [a.allocId] vs = .ok vis')
    (h : heapBufValidInMem m (Mutability.beq reqMut .mut) elem p cap len =
      .ok ()) :
    refValidInMem m reqMut (.slice elem) (.slicePtr p len) = .ok () := by
  cases hHB : tyHasHeapHandleV2 elem <;> (
  unfold heapBufValidInMem at h
  have ⟨_, h1⟩ := ite_err_eq_ok h
  cases hLay : layoutOfTyV2 elem with
  | none => rw [hLay] at h1; cases h1
  | some lay =>
    rw [hLay] at h1
    dsimp only at h1
    have ⟨hLe, h2⟩ := ite_err_eq_ok h1
    have ⟨hCapB, h3⟩ := ite_err_eq_ok h2
    have hCapLt : cap.toNat * lay.size < isizeMaxBytes := by
      cases hb : Nat.blt (cap.toNat * lay.size) isizeMaxBytes with
      | true => exact lt_of_blt_true hb
      | false => rw [hb] at hCapB; cases hCapB
    unfold refValidInMem
    dsimp only
    rw [ite_bool_false hAdm, hLay]
    dsimp only
    cases elem with
    | int _ _ => cases hNotInt
    | _ =>
      first | dsimp only | refine ?_
      rw [hInh, Bool.not_true, Bool.and_false, ite_bool_false rfl]
      cases hZ : Nat.beq lay.size 0 with
      | true =>
        have hSz : lay.size = 0 := Nat.eq_of_beq_eq_true hZ
        rw [hZ, ite_bool_true rfl] at h3
        cases hZc : zeroCapPtrValidInMem m lay.alignLog2 p with
        | error k => rw [hZc] at h3; cases h3
        | ok u =>
          cases u
          have ⟨o, hR⟩ :=
            sliceRefRawCheck_of_zeroCap (isMut := Mutability.beq reqMut .mut)
              (len := len) (elemSize := lay.size)
              (by rw [hSz, Nat.mul_zero]) hZc
          rw [hR]
          first | dsimp only | refine ?_
          rw [Bool.or_true]
          rfl
      | false =>
        rw [hZ] at hLe
        have hLenCap : len.toNat ≤ cap.toNat := by
          cases hb : Nat.ble len.toNat cap.toNat with
          | true => exact Nat.le_of_ble_eq_true hb
          | false => rw [hb] at hLe; cases hLe
        have hLenLt : len.toNat * lay.size < isizeMaxBytes :=
          Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hLenCap) hCapLt
        rw [hZ, ite_bool_false rfl] at h3
        cases hC : Nat.beq cap.toNat 0 with
        | true =>
          have hCap0 : cap.toNat = 0 := Nat.eq_of_beq_eq_true hC
          have hLen0 : len.toNat = 0 :=
            Nat.eq_zero_of_le_zero (hCap0 ▸ hLenCap)
          rw [hC, ite_bool_true rfl] at h3
          have ⟨o, hR⟩ :=
            sliceRefRawCheck_of_zeroCap (isMut := Mutability.beq reqMut .mut)
              (len := len) (elemSize := lay.size)
              (by rw [hLen0, Nat.zero_mul]) h3
          rw [hR]
          first | dsimp only | refine ?_
          have hL : Nat.beq len.toNat 0 = true := by rw [hLen0]; rfl
          rw [hL, Bool.true_or]
          rfl
        | false =>
          rw [hC, ite_bool_false rfl] at h3
          cases hAid : p.allocId with
          | none => rw [hAid] at h3; cases h3
          | some aid =>
            rw [hAid] at h3
            first | dsimp only at h3 | refine ?_
            cases hFind : findAllocation aid m.allocations with
            | none => rw [hFind] at h3; cases h3
            | some a =>
              rw [hFind] at h3
              first | dsimp only at h3 | refine ?_
              have ⟨hG, h4⟩ := ite_err_eq_ok h3
              have ⟨hM, h5⟩ := ite_err_eq_ok h4
              rw [hNotInt, ite_bool_false rfl] at h5
              have hLive : a.live = true := by
                cases hL : a.live with
                | true => rfl
                | false => rw [hL] at hG; cases hG
              rw [hLive] at hG
              have hInCap :
                  isInBounds a p.offsetBytes.toNat (cap.toNat * lay.size) =
                    true := by
                cases hI : isInBounds a p.offsetBytes.toNat
                    (cap.toNat * lay.size) with
                | true => rfl
                | false => rw [hI] at hG; cases hG
              rw [hInCap] at hG
              have hAl : isAligned a p.offsetBytes.toNat lay.alignLog2 =
                  true := by
                cases hA : isAligned a p.offsetBytes.toNat lay.alignLog2 with
                | true => rfl
                | false => rw [hA] at hG; cases hG
              have hInLen :
                  isInBounds a p.offsetBytes.toNat (len.toNat * lay.size) =
                    true :=
                Nat.ble_eq_true_of_le (Nat.le_trans
                  (Nat.add_le_add_left (Nat.mul_le_mul_right _ hLenCap) _)
                  (Nat.le_of_ble_eq_true hInCap))
              have hMutSlice :
                  (Mutability.beq reqMut .mut &&
                    Nat.blt 0 (len.toNat * lay.size) &&
                    !Mutability.beq a.mutability .mut) = false := by
                cases hReq : Mutability.beq reqMut .mut with
                | false => rfl
                | true =>
                  rw [hReq] at hM
                  cases hAM : Mutability.beq a.mutability .mut with
                  | true => cases Nat.blt 0 (len.toNat * lay.size) <;> rfl
                  | false => rw [hAM] at hM; cases hM
              have hRaw : sliceRefRawCheck m (Mutability.beq reqMut .mut)
                  lay.size lay.alignLog2 p len = .ok (some a) := by
                unfold sliceRefRawCheck
                dsimp only
                have hB : Nat.blt (len.toNat * lay.size) isizeMaxBytes =
                    true := Nat.ble_eq_true_of_le hLenLt
                rw [hB, hAid]
                first | dsimp only | refine ?_
                rw [hFind]
                first | dsimp only | refine ?_
                rw [hLive, hInLen, hAl, hMutSlice]
                rfl
              rw [hRaw]
              first | dsimp only | refine ?_
              cases hL0 : Nat.beq len.toNat 0 with
              | true => rfl
              | false =>
                first | dsimp only | refine ?_
                rw [validateSliceElemsV2_of_sliceElemsValidV2 a.bytes len.toNat
                  p.offsetBytes.toNat h5]
                first | dsimp only | refine ?_
                rw [hHB]
                first
                  | rfl
                  | (have ⟨vs, vis', hvs, hall⟩ := hHeap hHB aid a hAid hFind
                     unfold heapElemsOfV2 at hvs
                     rw [hLay] at hvs
                     first | dsimp only at hvs | refine ?_
                     rw [hAid] at hvs
                     first | dsimp only at hvs | refine ?_
                     rw [hFind] at hvs
                     first | dsimp only at hvs | refine ?_
                     first | dsimp only | refine ?_
                     rw [hvs]
                     first | dsimp only | refine ?_
                     rw [hall]
                     rfl))

/-- A valid `Vec<elem>` of a sized, inhabited, non-integer, heap-free `elem`
is a valid slice reference to its `len` elements, also when their padding is
uninitialized. -/
theorem refValidInMem_slice_of_ownedValidInMem_vec {m : MemoryState}
    {reqMut : Mutability} {elem : MirTy} {p : PtrVal} {cap len : UInt64}
    (hAdm : (!isSizedNoRefV2Ty elem && !isOwnedDataTyV2 elem) = false)
    (hNotInt : isIntMirTy elem = false)
    (hInh : isInhabitedV2Ty elem = true)
    (hClosed : recResolveV2 none elem = some elem)
    (hNoHeap : tyHasHeapHandleV2 elem = false)
    (h : ownedValidInMem m (Mutability.beq reqMut .mut) (.vec elem)
      (.vec p cap len) = .ok ()) :
    refValidInMem m reqMut (.slice elem) (.slicePtr p len) = .ok () := by
  unfold ownedValidInMem recOwnedValidV2 recOwnedValidAtV2 at h
  dsimp only [recOwnedWalkV2] at h
  rw [hClosed] at h
  dsimp only at h
  cases hCap : Nat.blt cap.toNat isizeMaxBytes with
  | false => rw [hCap] at h; cases h
  | true =>
    rw [hCap, Bool.not_true, ite_bool_false rfl] at h
    dsimp only [recEnterBufV2] at h
    have hO : ownedHeapBufValidInMem m (Mutability.beq reqMut .mut) elem p cap
        len = .ok () := by
      cases hO : ownedHeapBufValidInMem m (Mutability.beq reqMut .mut) elem p
          cap len with
      | ok u => cases u; rfl
      | error k =>
        rw [hO] at h
        cases hP : p.allocId <;> (rw [hP] at h; cases h)
    have hB : heapBufValidInMem m (Mutability.beq reqMut .mut) elem p cap
        len = .ok () := by
      unfold ownedHeapBufValidInMem at hO
      cases hHB : heapBufValidInMem m (Mutability.beq reqMut .mut) elem p cap
          len with
      | error k => rw [hHB] at hO; cases hO
      | ok u => cases u; rfl
    exact refValidInMem_slice_of_heapBufValidInMem hAdm hNotInt hInh
      (fun hT => Bool.noConfusion (hNoHeap.symm.trans hT)) hB

end Anneal.MirWp

end
