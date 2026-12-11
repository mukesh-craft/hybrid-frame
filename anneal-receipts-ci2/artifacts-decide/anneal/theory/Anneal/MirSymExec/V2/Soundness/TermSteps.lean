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
public import Init.Control.Except
public import Trusted.MirAst
public import Trusted.MirSemantics
public import Anneal.InitLemmas
public import Anneal.MirWp
public import Anneal.MirWp.V2Memory
public import Anneal.MirWp.V2ReturnMem
public import Anneal.MirWp.V2StepShield
public import Anneal.LoopInvV2
public import Anneal.SccSharding.BinChunkTree
public import Anneal.MirSymExec.V2.BinTreeLocals
public import Anneal.MirSymExec.V2.MemLaws
public import Anneal.MirSymExec.V2.Values
public import Anneal.MirSymExec.V2.Exec
public import Anneal.MirSymExec.V2.SoundnessHelpers
public import Anneal.MirSymExec.V2.SoundnessStmt

public section

/-!
# Single-Step Terminator & Immediate-Write Bridges (`Anneal.MirSymExec.V2.Soundness.TermSteps`)

Pass-1 (`0` `._unsafe_rec`, `0` `_sparseCasesOn`, `0` `AST_REC`,
`{propext}`-only) single-step `evalStepV2` bridges for immediate/partial local
writes, caller-scope `.return_`, boolean/scalar `.switchInt`, passing
`.assert`, and `.sysrootCall`.
-/

namespace Anneal.MirSymExec.V2

open Trusted.MirAst Trusted.MirSemantics Anneal.InitLemmas Anneal.MirWp
open Anneal.LoopInvV2 Anneal.SccSharding

/-- Write a validated value into an unprojected immediate or partially moved
tuple local in Profile v2. -/
theorem writePlaceV2_immOrPartial_ok {bodyLocals : List MirTy}
    {locals locals' : List LocalSlot} {mem : MemoryState} {lid : LocalId}
    {ty : MirTy} {val : Val} {old : LocalSlot}
    (hCheck : checkValV2 val ty = true)
    (hSlot : Trusted.MirSemantics.getElem? locals lid = some old)
    (hKind : (∃ optV, old = .immediate optV) ∨ (∃ fs, old = .partialTuple fs))
    (hSet : Trusted.MirSemantics.setElem? locals lid (.immediate (some val)) =
      some locals') :
    writePlaceV2 bodyLocals locals mem ⟨lid, []⟩ ty val =
      .ok (locals', mem) := by
  unfold writePlaceV2
  rw [resolvePlaceDestV2_local_ok]
  exact writePlaceDestV2_immOrPartial_ok hCheck hSlot hKind hSet

/-- Single-step Profile v2 `.return_` from any memory state satisfying
`memInCallerScope`, discharging `refsStayInCallerMem`, `hasEscapingRodataPtr`,
and `extractReturnMemoryV2` universally for any `MirTy`. -/
theorem evalStepV2_return_callerScope {p : Program} {body : Body}
    {bb : BasicBlock} {defId : DefId} {b i : Nat} {l : List LocalSlot}
    {cm : CallerMemory} {m : MemoryState} {retTy : MirTy} {retVal : Val}
    (hScope : memInCallerScope cm m)
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hBB : Trusted.MirSemantics.getElem? body.basicBlocks b = some bb)
    (hStmt : Trusted.MirSemantics.getElem? bb.statements i = none)
    (hEnd : Nat.beq i bb.statements.length = true)
    (hTerm : bb.terminator = .return_)
    (hCleanup : bb.cleanup = false)
    (hRetTy : Trusted.MirSemantics.getElem? body.locals 0 = some retTy)
    (hRetSlot : Trusted.MirSemantics.getElem? l 0 =
      some (.immediate (some retVal)))
    (hValid : refsValidInMem m retTy retVal = true)
    (hDisj : spansPairwiseDisjoint (valueAccessSpans m retTy retVal) = true)
    (hTracked : refsTrackedByValidV2 retTy = true := by rfl)
    (hNoDyn : tyHasDynV2 retTy = false := by rfl) :
    evalStepV2 p (stateV2 (frameV2 defId b i l) cm m) =
      .done (.returned ⟨retVal, extractCallerMemory cm m⟩) := by
  have hStay := refsStayInCallerMem_of_callerScope_refsValid cm m hScope retTy
    retVal hTracked hValid
  have hNoRo := hasEscapingRodataPtr_of_callerScope hScope retTy retVal
  rw [evalStepV2_term hBody hBB hStmt hEnd (by rw [hTerm]; rfl)]
  exact evalTerminatorV2_return_ok_of_retMem hTerm hCleanup hRetTy hRetSlot
    hNoRo hStay hValid hDisj (extractReturnMemoryV2_of_callerScope l hScope) hNoDyn

/-- Single-step Profile v2 `.return_` from `entryMemoryWithCaller cm`, returning
`cm` directly when `validCallerMemory cm = true`. -/
theorem evalStepV2_return_entry_any {p : Program} {body : Body}
    {bb : BasicBlock} {defId : DefId} {b i : Nat} {l : List LocalSlot}
    {cm : CallerMemory} {retTy : MirTy} {retVal : Val}
    (hCM : validCallerMemory cm = true)
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hBB : Trusted.MirSemantics.getElem? body.basicBlocks b = some bb)
    (hStmt : Trusted.MirSemantics.getElem? bb.statements i = none)
    (hEnd : Nat.beq i bb.statements.length = true)
    (hTerm : bb.terminator = .return_)
    (hCleanup : bb.cleanup = false)
    (hRetTy : Trusted.MirSemantics.getElem? body.locals 0 = some retTy)
    (hRetSlot : Trusted.MirSemantics.getElem? l 0 =
      some (.immediate (some retVal)))
    (hValid : refsValidInMem (entryMemoryWithCaller cm) retTy retVal = true)
    (hDisj : spansPairwiseDisjoint
      (valueAccessSpans (entryMemoryWithCaller cm) retTy retVal) = true)
    (hTracked : refsTrackedByValidV2 retTy = true := by rfl)
    (hNoDyn : tyHasDynV2 retTy = false := by rfl) :
    evalStepV2 p (stateV2 (frameV2 defId b i l) cm (entryMemoryWithCaller cm)) =
      .done (.returned ⟨retVal, cm⟩) := by
  rw [evalStepV2_return_callerScope (memInCallerScope_entry cm) hBody hBB hStmt
      hEnd hTerm hCleanup hRetTy hRetSlot hValid hDisj hTracked hNoDyn,
    extractCallerMemory_entry cm hCM]

/-- One boolean `.switchInt` step for a single-frame state. -/
theorem evalStepV2_switchInt_bool {p : Program} {body : Body} {bb : BasicBlock}
    {defId : DefId} {b i : Nat} {l l1 : List LocalSlot}
    {cm : CallerMemory} {m : MemoryState} {discr : Operand}
    {targets : SwitchTargets} {bv : Bool} {target : BasicBlockId}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hBB : Trusted.MirSemantics.getElem? body.basicBlocks b = some bb)
    (hStmt : Trusted.MirSemantics.getElem? bb.statements i = none)
    (hEnd : Nat.beq i bb.statements.length = true)
    (hTerm : bb.terminator = .switchInt discr targets)
    (hOp : evalPrimitiveOperandV2 body.locals l m discr = .ok (.bool bv, l1, m))
    (hTgt : evalBoolSwitchBranches bv targets.otherwise targets.branches =
      .ok target) :
    evalStepV2 p (stateV2 (frameV2 defId b i l) cm m) =
      .step (stateV2 (frameV2 defId target 0 l1) cm m) := by
  rw [evalStepV2_term hBody hBB hStmt hEnd (by rw [hTerm]; rfl)]
  unfold evalTerminatorV2
  rw [hTerm]
  dsimp only
  rw [hOp]
  dsimp only
  rw [hTgt]
  rfl

/-- One scalar integer `.switchInt` step for a single-frame state. -/
theorem evalStepV2_switchInt_scalar {p : Program} {body : Body}
    {bb : BasicBlock} {defId : DefId} {b i : Nat} {l l1 : List LocalSlot}
    {cm : CallerMemory} {m : MemoryState} {discr : Operand}
    {targets : SwitchTargets} {sv : ScalarVal} {target : BasicBlockId}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hBB : Trusted.MirSemantics.getElem? body.basicBlocks b = some bb)
    (hStmt : Trusted.MirSemantics.getElem? bb.statements i = none)
    (hEnd : Nat.beq i bb.statements.length = true)
    (hTerm : bb.terminator = .switchInt discr targets)
    (hOp : evalPrimitiveOperandV2 body.locals l m discr =
      .ok (.scalar sv, l1, m))
    (hTgt : evalSwitchBranches sv.width sv.bits targets.otherwise
      targets.branches = .ok target) :
    evalStepV2 p (stateV2 (frameV2 defId b i l) cm m) =
      .step (stateV2 (frameV2 defId target 0 l1) cm m) := by
  rw [evalStepV2_term hBody hBB hStmt hEnd (by rw [hTerm]; rfl)]
  unfold evalTerminatorV2
  rw [hTerm]
  dsimp only
  rw [hOp]
  dsimp only
  rw [hTgt]
  rfl

/-- One passing `.assert` step for a single-frame state. -/
theorem evalStepV2_assert_bool_ok {p : Program} {body : Body} {bb : BasicBlock}
    {defId : DefId} {b i : Nat} {l l1 : List LocalSlot}
    {cm : CallerMemory} {m : MemoryState} {cond : Operand} {expected : Bool}
    {msg : AssertKind} {target : BasicBlockId} {unwind : UnwindAction}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hBB : Trusted.MirSemantics.getElem? body.basicBlocks b = some bb)
    (hStmt : Trusted.MirSemantics.getElem? bb.statements i = none)
    (hEnd : Nat.beq i bb.statements.length = true)
    (hTerm : bb.terminator = .assert cond expected msg target unwind)
    (hOp : evalPrimitiveOperandV2 body.locals l m cond =
      .ok (.bool expected, l1, m)) :
    evalStepV2 p (stateV2 (frameV2 defId b i l) cm m) =
      .step (stateV2 (frameV2 defId target 0 l1) cm m) := by
  rw [evalStepV2_term hBody hBB hStmt hEnd (by rw [hTerm]; rfl)]
  unfold evalTerminatorV2
  rw [hTerm]
  dsimp only
  rw [hOp]
  dsimp only
  rw [beq_self_eq_true]
  rfl

/-- One returning `.sysrootCall` step on a single-frame state. -/
theorem evalStepV2_sysrootCall_ok {p : Program} {body : Body}
    {bb : BasicBlock} {defId : DefId} {b i : Nat}
    {l l1 l2 : List LocalSlot} {cm : CallerMemory} {m : MemoryState}
    {op : SysrootNumOp} {args : List Operand} {dstLid : LocalId}
    {target : BasicBlockId} {unwind : UnwindAction} {t1 t2 : MirTy}
    {v1 v2 : Val} {oldSlot : LocalSlot} {resVal : Val}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hBB : Trusted.MirSemantics.getElem? body.basicBlocks b = some bb)
    (hStmt : Trusted.MirSemantics.getElem? bb.statements i = none)
    (hEnd : Nat.beq i bb.statements.length = true)
    (hTerm : bb.terminator =
      .sysrootCall op args ⟨dstLid, []⟩ (some target) unwind)
    (hAdm : callTargetAdmitted body bb (sysrootNumBody op) args ⟨dstLid, []⟩
      (some target) unwind = true)
    (hArgs : evalArgOperandsV2 body.locals l m args =
      .ok ([(t1, v1), (t2, v2)], l1, m))
    (hBin : evalBinOp (sysrootNumBinOp op.kind) v1 v2 = .ok resVal)
    (hCheck : checkValV2 resVal (.int op.width op.signed) = true)
    (hDstSlot : Trusted.MirSemantics.getElem? l1 dstLid = some oldSlot)
    (hKind : (∃ optV, oldSlot = .immediate optV) ∨
      (∃ fs, oldSlot = .partialTuple fs))
    (hSet : Trusted.MirSemantics.setElem? l1 dstLid (.immediate (some resVal)) =
      some l2) :
    evalStepV2 p (stateV2 (frameV2 defId b i l) cm m) =
      .step (stateV2 (frameV2 defId target 0 l2) cm m) := by
  rw [evalStepV2_term hBody hBB hStmt hEnd (by rw [hTerm]; rfl)]
  unfold evalTerminatorV2
  rw [hTerm]
  dsimp only
  rw [hAdm, Bool.not_true, ite_bool_false rfl]
  rw [hArgs]
  dsimp only
  rw [hBin]
  dsimp only
  rw [writePlaceV2_immOrPartial_ok (bodyLocals := body.locals) (mem := m)
    hCheck hDstSlot hKind hSet]
  rfl

end Anneal.MirSymExec.V2

end
