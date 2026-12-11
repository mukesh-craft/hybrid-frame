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
public import Init.Data.List.Basic
public import Init.Data.BitVec.BasicAux
public import Init.Control.Except
public import Trusted.MirAst
public import Trusted.MirSemantics
public import Anneal.InitLemmas
public import Anneal.MirWp
public import Anneal.MirWp.V2Memory
public import Anneal.MirWp.V2ReturnMem
public import Anneal.MirSymExec.V2.MemLawsBytes
public import Anneal.MirSymExec.V2.MemLawsCodec

public section

/-!
# Memory Load/Store & Aliasing Laws (`Anneal.MirSymExec.V2.MemLaws`)

Pass-1 (`0` `._unsafe_rec`, `0` `sorry`, `{propext}`-only) algebraic laws for
`Trusted.MirSemantics.readBytes`, `writeBytes`, `ptrAddInMem`,
`loadIndirectV2`, `storeIndirectV2`, `readMemPtrV2`, `writeMemPtrV2`, and
caller-scope return memory preservation:

1. **Read-After-Write (Same Location):** `readBytes_writeBytes_same`,
   `loadIndirectV2_storeIndirectV2_same`, plus codec roundtrip theorems for
   integers, booleans, units, and thin pointers.
2. **Disjoint Preservation:** `readBytes_writeBytes_disjoint` (distinct
   allocations OR disjoint byte ranges `[off, off + sz)`), lifted to
   `loadIndirectV2_storeIndirectV2_disjoint` and `ptrAddInMem_storeIndirectV2`.
3. **Caller-Memory Scope Preservation:** `memInCallerScope` is preserved by all
   writes/stores, proving
   `extractReturnMemoryV2 q.callerMem m ls = extractCallerMemory q.callerMem m`
   at return without exposing callee stack allocations.
-/

namespace Anneal.MirSymExec.V2

open Trusted.MirAst Trusted.MirSemantics Anneal.InitLemmas Anneal.MirWp


/-- Generic read-after-write at the same location for any non-reference pointee
type whose encoding has length `lay.size` and decodes back to `val`. -/
theorem readMemPtrV2_writeMemPtrV2_same {m m' : MemoryState}
    {pt : MirTy} {pv : PtrVal} {val : Val}
    {lay : LayoutData} {bs : List AllocByte}
    (hNotRef : isRefTy pt = false)
    (hLay : layoutOfTyV2 pt = some lay)
    (hEnc : encodeValV2 profileV2TargetEndian pt val = .ok bs)
    (hLen : bs.length = lay.size)
    (hDec : decodeValV2 profileV2TargetEndian pt bs = .ok (some val))
    (hWrite : writeMemPtrV2 m pt pv val = .ok m') :
    readMemPtrV2 m' pt pv = .ok val := by
  unfold writeMemPtrV2 at hWrite
  cases hBad : (isUnsizedTy pt || !checkValV2 val pt) with
  | true => rw [ite_bool_true hBad] at hWrite; cases hWrite
  | false =>
    rw [ite_bool_false hBad] at hWrite
    have hUns : isUnsizedTy pt = false := by
      cases hU : isUnsizedTy pt with
      | false => rfl
      | true => rw [hU, Bool.true_or] at hBad; cases hBad
    rw [hLay] at hWrite
    dsimp only at hWrite
    cases hAid : pv.allocId with
    | none =>
      rw [hAid] at hWrite
      dsimp only at hWrite
      cases hBadPtr : (Nat.beq pv.offsetBytes.toNat 0 || Nat.blt 0 lay.size ||
          !Nat.beq (Nat.mod pv.offsetBytes.toNat (Nat.pow 2 lay.alignLog2)) 0) with
      | true => rw [ite_bool_true hBadPtr] at hWrite; cases hWrite
      | false =>
        rw [ite_bool_false hBadPtr] at hWrite
        rw [hEnc] at hWrite
        cases hBs : bs with
        | nil =>
          rw [hBs] at hWrite hDec
          cases hWrite
          unfold readMemPtrV2
          rw [ite_bool_false hUns, hLay]
          dsimp only
          rw [hAid]
          dsimp only
          rw [ite_bool_false hBadPtr, hDec]
        | cons _ _ =>
          rw [hBs] at hWrite; cases hWrite
    | some aid =>
      rw [hAid] at hWrite
      dsimp only at hWrite
      cases hF : findAllocation aid m.allocations with
      | none => rw [hF] at hWrite; cases hWrite
      | some a =>
        rw [hF] at hWrite
        dsimp only at hWrite
        cases hG : (Nat.blt 0 lay.size &&
            (!a.live || !Mutability.beq a.mutability .mut)) with
        | true => rw [ite_bool_true hG] at hWrite; cases hWrite
        | false =>
          rw [ite_bool_false hG] at hWrite
          have hLoad := loadIndirectV2_storeIndirectV2_same hLay hEnc hLen hWrite
          rw [hDec] at hLoad
          unfold readMemPtrV2
          rw [ite_bool_false hUns, hLay]
          dsimp only
          rw [hAid]
          dsimp only
          rw [hLoad]
          dsimp only
          rw [ite_bool_false hNotRef]

/-- Exact read-after-write at the same location for integer derefs. -/
theorem readMemPtrV2_writeMemPtrV2_int_same {m m' : MemoryState}
    {w : IntWidth} {s : Bool} {p : PtrVal} {sv : ScalarVal}
    (hWrite : writeMemPtrV2 m (.int w s) p (.scalar sv) = .ok m') :
    readMemPtrV2 m' (.int w s) p = .ok (.scalar sv) := by
  unfold writeMemPtrV2 at hWrite
  cases hChk : checkValV2 (.scalar sv) (.int w s) with
  | false =>
    have hBadT : (isUnsizedTy (.int w s) || !checkValV2 (.scalar sv) (.int w s)) = true := by
      rw [hChk]; rfl
    rw [ite_bool_true hBadT] at hWrite; cases hWrite
  | true =>
    have hBadF : (isUnsizedTy (.int w s) || !checkValV2 (.scalar sv) (.int w s)) = false := by
      rw [hChk]; rfl
    rw [ite_bool_false hBadF, show layoutOfTyV2 (.int w s) = some (intLayout w) from rfl] at hWrite
    dsimp only at hWrite
    cases hAid : p.allocId with
    | none =>
      rw [hAid] at hWrite
      dsimp only at hWrite
      have hPosSz : Nat.blt 0 (intLayout w).size = true := by cases w <;> rfl
      have hCond : (Nat.beq p.offsetBytes.toNat 0 || Nat.blt 0 (intLayout w).size ||
          !Nat.beq (Nat.mod p.offsetBytes.toNat (Nat.pow 2 (intLayout w).alignLog2)) 0) =
          true := by
        rw [hPosSz, Bool.or_true, Bool.true_or]
      rw [ite_bool_true hCond] at hWrite
      cases hWrite
    | some aid =>
      rw [hAid] at hWrite
      dsimp only at hWrite
      cases hF : findAllocation aid m.allocations with
      | none => rw [hF] at hWrite; cases hWrite
      | some a =>
        rw [hF] at hWrite
        dsimp only at hWrite
        cases hG : (Nat.blt 0 (intLayout w).size &&
            (!a.live || !Mutability.beq a.mutability .mut)) with
        | true => rw [ite_bool_true hG] at hWrite; cases hWrite
        | false =>
          rw [ite_bool_false hG] at hWrite
          let ⟨bs, hEnc, hLen, hDec⟩ := decodeValV2_encodeValV2_int hChk
          have hSz : w.byteSize = (intLayout w).size := by cases w <;> rfl
          have hLoad :=
            loadIndirectV2_storeIndirectV2_same (ty := .int w s) rfl hEnc (hLen.trans hSz) hWrite
          rw [hDec] at hLoad
          unfold readMemPtrV2
          rw [ite_bool_false (show isUnsizedTy (.int w s) = false from rfl),
            show layoutOfTyV2 (.int w s) = some (intLayout w) from rfl]
          dsimp only
          rw [hAid]
          dsimp only
          rw [hLoad]
          dsimp only
          rw [ite_bool_false (show isRefTy (.int w s) = false from rfl)]

/-- Exact read-after-write at the same location for boolean derefs. -/
theorem readMemPtrV2_writeMemPtrV2_bool_same {m m' : MemoryState}
    {p : PtrVal} {b : Bool}
    (hWrite : writeMemPtrV2 m .bool p (.bool b) = .ok m') :
    readMemPtrV2 m' .bool p = .ok (.bool b) := by
  unfold writeMemPtrV2 at hWrite
  have hNotBad : (isUnsizedTy .bool || !checkValV2 (.bool b) .bool) = false := by
    cases b <;> rfl
  rw [ite_bool_false hNotBad, show layoutOfTyV2 .bool = some ⟨1, 0⟩ from rfl] at hWrite
  dsimp only at hWrite
  cases hAid : p.allocId with
  | none =>
    rw [hAid] at hWrite
    dsimp only at hWrite
    have hCond : (Nat.beq p.offsetBytes.toNat 0 || Nat.blt 0 1 ||
        !Nat.beq (Nat.mod p.offsetBytes.toNat (Nat.pow 2 0)) 0) = true := by
      rw [show Nat.blt 0 1 = true from rfl, Bool.or_true, Bool.true_or]
    rw [ite_bool_true hCond] at hWrite
    cases hWrite
  | some aid =>
    rw [hAid] at hWrite
    dsimp only at hWrite
    cases hF : findAllocation aid m.allocations with
    | none => rw [hF] at hWrite; cases hWrite
    | some a =>
      rw [hF] at hWrite
      dsimp only at hWrite
      cases hG : (Nat.blt 0 1 && (!a.live || !Mutability.beq a.mutability .mut)) with
      | true => rw [ite_bool_true hG] at hWrite; cases hWrite
      | false =>
        rw [ite_bool_false hG] at hWrite
        let ⟨bs, hEnc, hLen, hDec⟩ := decodeValV2_encodeValV2_bool b
        have hLoad := loadIndirectV2_storeIndirectV2_same (ty := .bool) rfl hEnc hLen hWrite
        rw [hDec] at hLoad
        unfold readMemPtrV2
        rw [ite_bool_false (show isUnsizedTy .bool = false from rfl),
          show layoutOfTyV2 .bool = some ⟨1, 0⟩ from rfl]
        dsimp only
        rw [hAid]
        dsimp only
        rw [hLoad]
        dsimp only
        rw [ite_bool_false (show isRefTy .bool = false from rfl)]

private theorem readMemPtrV2_eval_unsized
    {m : MemoryState} {rTy : MirTy} {rp : PtrVal}
    (hRU : isUnsizedTy rTy = true) :
    readMemPtrV2 m rTy rp = .error .unsupported := by
  unfold readMemPtrV2
  rw [ite_bool_true hRU]

private theorem readMemPtrV2_eval_none
    {m : MemoryState} {rTy : MirTy} {rp : PtrVal} {rLay : LayoutData}
    (hRU : isUnsizedTy rTy = false)
    (hRLay : layoutOfTyV2 rTy = some rLay)
    (hRAid : rp.allocId = none) :
    readMemPtrV2 m rTy rp =
      if Nat.beq rp.offsetBytes.toNat 0 || Nat.blt 0 rLay.size ||
          !Nat.beq (Nat.mod rp.offsetBytes.toNat (Nat.pow 2 rLay.alignLog2)) 0 then
        .error .undefined
      else
        match decodeValV2 profileV2TargetEndian rTy [] with
        | .error k => .error k
        | .ok none => .error .undefined
        | .ok (some v) => .ok v := by
  unfold readMemPtrV2
  rw [ite_bool_false hRU, hRLay]
  dsimp only
  rw [hRAid]
  dsimp only
  cases (Nat.beq rp.offsetBytes.toNat 0 || Nat.blt 0 rLay.size ||
      !Nat.beq (Nat.mod rp.offsetBytes.toNat (Nat.pow 2 rLay.alignLog2)) 0) with
  | true => rfl
  | false =>
    cases decodeValV2 profileV2TargetEndian rTy [] with
    | error _ => rfl
    | ok optV => cases optV <;> rfl

private theorem readMemPtrV2_eval_some_nonRef
    {m : MemoryState} {rTy : MirTy} {rp : PtrVal} {rLay : LayoutData} {ra : AllocId}
    (hRU : isUnsizedTy rTy = false)
    (hRLay : layoutOfTyV2 rTy = some rLay)
    (hRNotRef : isRefTy rTy = false)
    (hRAid : rp.allocId = some ra) :
    readMemPtrV2 m rTy rp =
      match loadIndirectV2 m rTy ⟨ra, rp.offsetBytes.toNat⟩ with
      | .error k => .error k
      | .ok none => .error .undefined
      | .ok (some v) => .ok v := by
  unfold readMemPtrV2
  rw [ite_bool_false hRU, hRLay]
  dsimp only
  rw [hRAid]
  dsimp only
  cases loadIndirectV2 m rTy ⟨ra, rp.offsetBytes.toNat⟩ with
  | error _ => rfl
  | ok optV =>
    cases optV with
    | none => rfl
    | some v =>
      dsimp only
      rw [ite_bool_false hRNotRef]

private theorem readMemPtrV2_eq_of_loadIndirectV2_eq
    {m1 m2 : MemoryState} {rTy : MirTy} {rp : PtrVal} {rLay : LayoutData}
    (hRLay : layoutOfTyV2 rTy = some rLay)
    (hRNotRef : isRefTy rTy = false)
    (hLoadEq : ∀ ra : AllocId, rp.allocId = some ra →
      loadIndirectV2 m1 rTy ⟨ra, rp.offsetBytes.toNat⟩ =
      loadIndirectV2 m2 rTy ⟨ra, rp.offsetBytes.toNat⟩) :
    readMemPtrV2 m1 rTy rp = readMemPtrV2 m2 rTy rp := by
  cases hRU : isUnsizedTy rTy with
  | true =>
    rw [readMemPtrV2_eval_unsized hRU, readMemPtrV2_eval_unsized hRU]
  | false =>
    cases hRAid : rp.allocId with
    | none =>
      rw [readMemPtrV2_eval_none hRU hRLay hRAid, readMemPtrV2_eval_none hRU hRLay hRAid]
    | some ra =>
      rw [readMemPtrV2_eval_some_nonRef hRU hRLay hRNotRef hRAid,
        readMemPtrV2_eval_some_nonRef hRU hRLay hRNotRef hRAid,
        hLoadEq ra hRAid]

/-- Disjoint read-after-write preservation for `readMemPtrV2` across
`writeMemPtrV2` when writes go to distinct allocations or disjoint spans. -/
theorem readMemPtrV2_writeMemPtrV2_disjoint {m m' : MemoryState}
    {wTy rTy : MirTy} {wp rp : PtrVal} {wVal : Val}
    {rLay : LayoutData} {wBs : List AllocByte}
    (hRLay : layoutOfTyV2 rTy = some rLay)
    (hRNotRef : isRefTy rTy = false)
    (hWEnc : encodeValV2 profileV2TargetEndian wTy wVal = .ok wBs)
    (hDisj :
      match wp.allocId, rp.allocId with
      | none, _ => True
      | some _, none => True
      | some wa, some ra =>
        wa ≠ ra ∨
        wp.offsetBytes.toNat + wBs.length ≤ rp.offsetBytes.toNat ∨
        rp.offsetBytes.toNat + rLay.size ≤ wp.offsetBytes.toNat)
    (hW : writeMemPtrV2 m wTy wp wVal = .ok m') :
    readMemPtrV2 m' rTy rp = readMemPtrV2 m rTy rp := by
  unfold writeMemPtrV2 at hW
  cases hBad : (isUnsizedTy wTy || !checkValV2 wVal wTy) with
  | true => rw [ite_bool_true hBad] at hW; cases hW
  | false =>
    rw [ite_bool_false hBad] at hW
    cases hWLay : layoutOfTyV2 wTy with
    | none => rw [hWLay] at hW; cases hW
    | some wLay =>
      rw [hWLay] at hW
      dsimp only at hW
      cases hWAid : wp.allocId with
      | none =>
        rw [hWAid] at hW
        dsimp only at hW
        cases hBadPtr : (Nat.beq wp.offsetBytes.toNat 0 || Nat.blt 0 wLay.size ||
            !Nat.beq (Nat.mod wp.offsetBytes.toNat (Nat.pow 2 wLay.alignLog2)) 0) with
        | true => rw [ite_bool_true hBadPtr] at hW; cases hW
        | false =>
          rw [ite_bool_false hBadPtr] at hW
          rw [hWEnc] at hW
          cases hWBs : wBs with
          | nil =>
            rw [hWBs] at hW
            cases hW
            rfl
          | cons _ _ =>
            rw [hWBs] at hW
            cases hW
      | some wa =>
        rw [hWAid] at hW
        dsimp only at hW
        cases hWF : findAllocation wa m.allocations with
        | none => rw [hWF] at hW; cases hW
        | some a =>
          rw [hWF] at hW
          dsimp only at hW
          cases hWG : (Nat.blt 0 wLay.size &&
              (!a.live || !Mutability.beq a.mutability .mut)) with
          | true => rw [ite_bool_true hWG] at hW; cases hW
          | false =>
            rw [ite_bool_false hWG] at hW
            exact readMemPtrV2_eq_of_loadIndirectV2_eq hRLay hRNotRef (fun ra hRAid => by
              rw [hWAid, hRAid] at hDisj
              dsimp only at hDisj
              exact loadIndirectV2_storeIndirectV2_disjoint
                (rPlace := ⟨ra, rp.offsetBytes.toNat⟩) hRLay hWEnc hDisj hW)

/-! ## 6. Caller-Memory Scope Preservation & Return Extraction -/

/-- Every allocation currently in `mem` originates from `cm.allocations`. -/
@[expose] def memInCallerScope (cm : CallerMemory)
    (mem : MemoryState) : Prop :=
  ∀ a : Allocation, a ∈ mem.allocations → a.allocId ∈ allocIdsOf cm.allocations

/-- `entryMemoryWithCaller cm` is in `memInCallerScope cm`. -/
theorem memInCallerScope_entry (cm : CallerMemory) :
    memInCallerScope cm (entryMemoryWithCaller cm) :=
  fun _ ha => mem_allocIdsOf ha

/-- `writeBytes` preserves `memInCallerScope cm`. -/
theorem memInCallerScope_writeBytes {cm : CallerMemory} {m m' : MemoryState}
    {p : MemPlace} {al : Nat} {bs : List AllocByte}
    (hScope : memInCallerScope cm m) (hW : writeBytes m p al bs = .ok m') :
    memInCallerScope cm m' :=
  writeBytes_allocIds hW hScope

/-- `storeIndirectV2` preserves `memInCallerScope cm`. -/
theorem memInCallerScope_storeIndirectV2 {cm : CallerMemory}
    {m m' : MemoryState} {ty : MirTy} {p : MemPlace} {v : Val}
    (hScope : memInCallerScope cm m)
    (hS : storeIndirectV2 m ty p v = .ok m') :
    memInCallerScope cm m' :=
  storeIndirectV2_allocIds hS hScope

/-- `writeMemPtrV2` preserves `memInCallerScope cm`. -/
theorem memInCallerScope_writeMemPtrV2 {cm : CallerMemory}
    {m m' : MemoryState} {pt : MirTy} {pv : PtrVal} {v : Val}
    (hScope : memInCallerScope cm m)
    (hW : writeMemPtrV2 m pt pv v = .ok m') :
    memInCallerScope cm m' := by
  unfold writeMemPtrV2 at hW
  cases hBad : (isUnsizedTy pt || !checkValV2 v pt) with
  | true => rw [ite_bool_true hBad] at hW; cases hW
  | false =>
    rw [ite_bool_false hBad] at hW
    cases hLay : layoutOfTyV2 pt with
    | none => rw [hLay] at hW; cases hW
    | some lay =>
      rw [hLay] at hW; dsimp only at hW
      cases hAid : pv.allocId with
      | none =>
        rw [hAid] at hW; dsimp only at hW
        cases hBadPtr : (Nat.beq pv.offsetBytes.toNat 0 || Nat.blt 0 lay.size ||
            !Nat.beq (Nat.mod pv.offsetBytes.toNat (Nat.pow 2 lay.alignLog2)) 0) with
        | true => rw [ite_bool_true hBadPtr] at hW; cases hW
        | false =>
          rw [ite_bool_false hBadPtr] at hW
          cases hEnc : encodeValV2 profileV2TargetEndian pt v with
          | error _ => rw [hEnc] at hW; cases hW
          | ok bs =>
            rw [hEnc] at hW
            cases bs with
            | nil => cases hW; exact hScope
            | cons _ _ => cases hW
      | some aid =>
        rw [hAid] at hW; dsimp only at hW
        cases hF : findAllocation aid m.allocations with
        | none => rw [hF] at hW; cases hW
        | some a =>
          rw [hF] at hW; dsimp only at hW
          cases hG : (Nat.blt 0 lay.size &&
              (!a.live || !Mutability.beq a.mutability .mut)) with
          | true => rw [ite_bool_true hG] at hW; cases hW
          | false =>
            rw [ite_bool_false hG] at hW
            exact memInCallerScope_storeIndirectV2 hScope hW

/-- On any memory satisfying `memInCallerScope q.callerMem mem`,
`extractReturnMemoryV2 q.callerMem mem ls` simplifies cleanly to
`extractCallerMemory q.callerMem mem`. -/
theorem extractReturnMemoryV2_of_callerScope {cm : CallerMemory}
    {mem : MemoryState} (locals : List LocalSlot)
    (hScope : memInCallerScope cm mem) :
    extractReturnMemoryV2 cm mem locals = extractCallerMemory cm mem :=
  extractReturnMemoryV2_of_sub locals hScope

private theorem findAllocation_isSome_of_mem_allocs :
    ∀ {allocs : List Allocation} {aid : AllocId} {a : Allocation},
      a ∈ allocs → a.allocId = aid →
      (findAllocation aid allocs).isSome = true
  | [], _, _, hMem, _ => by cases hMem
  | x :: xs, aid, a, hMem, hId => by
    unfold findAllocation
    cases hEq : Nat.beq x.allocId aid with
    | true => rfl
    | false =>
      cases hMem with
      | head _ => rw [hId, Nat.beq_refl] at hEq; cases hEq
      | tail _ hTl => exact findAllocation_isSome_of_mem_allocs hTl hId

/-- Any allocation found in `mem` satisfying `memInCallerScope cm mem` also
exists in `cm.allocations`. -/
theorem findAllocation_caller_isSome_of_callerScope {cm : CallerMemory}
    {mem : MemoryState} {aid : AllocId} {a : Allocation}
    (hScope : memInCallerScope cm mem)
    (hFind : findAllocation aid mem.allocations = some a) :
    (findAllocation aid cm.allocations).isSome = true := by
  have hMem : a ∈ mem.allocations := findAllocation_mem hFind
  have hId : a.allocId = aid := findAllocation_allocId_eq hFind
  have hInIds : aid ∈ allocIdsOf cm.allocations := by
    rw [← hId]; exact hScope a hMem
  have hFromIds : ∀ {allocs : List Allocation},
      aid ∈ allocIdsOf allocs → (findAllocation aid allocs).isSome = true := by
    intro allocs hIds
    induction allocs with
    | nil => cases hIds
    | cons x xs ih =>
      cases hIds with
      | head _ => exact findAllocation_isSome_of_mem_allocs (.head _) rfl
      | tail _ hTl =>
        unfold findAllocation
        cases Nat.beq x.allocId aid
        · exact ih hTl
        · rfl
  exact hFromIds hInIds

private theorem isRodataAllocId_false_of_callerScope {cm : CallerMemory}
    {mem : MemoryState} (hScope : memInCallerScope cm mem) (aid : AllocId) :
    isRodataAllocId cm mem aid = false := by
  unfold isRodataAllocId
  cases hC : findAllocation aid cm.allocations with
  | some _ => rfl
  | none =>
    cases hM : findAllocation aid mem.allocations with
    | none => rfl
    | some a =>
      have hSome := findAllocation_caller_isSome_of_callerScope hScope hM
      rw [hC] at hSome
      cases hSome

private theorem anyRodataAllocId_false_of_callerScope {cm : CallerMemory}
    {mem : MemoryState} (hScope : memInCallerScope cm mem) :
    ∀ ids : List AllocId, anyRodataAllocId cm mem ids = false
  | [] => rfl
  | aid :: rest => by
    unfold anyRodataAllocId
    rw [isRodataAllocId_false_of_callerScope hScope aid,
      anyRodataAllocId_false_of_callerScope hScope rest]
    rfl

/-- No value can point to a callee-allocated `.rodata` block when `mem`
satisfies `memInCallerScope cm mem`. -/
theorem hasEscapingRodataPtr_of_callerScope {cm : CallerMemory}
    {mem : MemoryState} (hScope : memInCallerScope cm mem)
    (ty : MirTy) (v : Val) :
    hasEscapingRodataPtr cm mem ty v = false :=
  anyRodataAllocId_false_of_callerScope hScope (ptrOrRefAllocIds ty v)

end Anneal.MirSymExec.V2

end
