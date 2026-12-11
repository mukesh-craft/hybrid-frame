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
public import Anneal.MirSymExec.V2.Soundness.Tree

public section

/-!
# Entry Concretization & Top-Level Adequacy (`Anneal.MirSymExec.V2.Soundness.Adequacy`)

Pass-1 (`0` `._unsafe_rec`, `0` `_sparseCasesOn`, `0` `AST_REC`,
`{propext}`-only) entry `BinTree` concretization
(`initSymFrameV2_concretizeFrom`, `initSymFrameV2_concretize`), end-to-end
adequacy (`symExecV2_exact_of_tree_forArgs`, `symExecV2_exact_of_tree`), and
universal identity-body verification (`symExecV2_identity_verified`).
-/

namespace Anneal.MirSymExec.V2

open Trusted.MirAst Trusted.MirSemantics Anneal.InitLemmas Anneal.MirWp
open Anneal.LoopInvV2 Anneal.SccSharding

private theorem initSymLocalsLoopV2_concretizeFrom (body : Body) (args : List Val)
    (base : MemoryState) :
    ∀ (tys : List MirTy) (idx : Nat),
      (∀ k, idx ≤ k → k ≤ body.argumentCount → 0 < k →
        ∃ v, Trusted.MirSemantics.getElem? args (k - 1) = some v) →
      listMapOpt (SymSlotV2.concretizeFrom args base)
          (initSymLocalsLoopV2 body idx tys) =
        some (initLocalsLoop body args idx tys)
  | [], _, _ => rfl
  | ty :: rest, idx, hArgs => by
    have ih := initSymLocalsLoopV2_concretizeFrom body args base rest (idx + 1)
      (fun k hLo hHi hPos => hArgs k (Nat.le_of_succ_le hLo) hHi hPos)
    have hCons : ∀ (x : SymSlotV2) (xs : List SymSlotV2),
        listMapOpt (SymSlotV2.concretizeFrom args base) (x :: xs) =
          match SymSlotV2.concretizeFrom args base x with
          | none => none
          | some b =>
            match listMapOpt (SymSlotV2.concretizeFrom args base) xs with
            | none => none
            | some bs => some (b :: bs) := by
      intro x xs
      dsimp only [listMapOpt, List.foldr]
      cases SymSlotV2.concretizeFrom args base x with
      | none => rfl
      | some b =>
        dsimp only
        cases hXs : listMapOpt (SymSlotV2.concretizeFrom args base) xs with
        | none =>
          dsimp only [listMapOpt] at hXs
          rw [hXs]
        | some bs =>
          dsimp only [listMapOpt] at hXs
          rw [hXs]
    dsimp only [initSymLocalsLoopV2, initLocalsLoop]
    cases hZ : Nat.beq idx 0 with
    | true =>
      rw [ite_bool_true rfl, ite_bool_true rfl, hCons, ih]; rfl
    | false =>
      rw [ite_bool_false rfl, ite_bool_false rfl]
      cases hLe : Nat.ble idx body.argumentCount with
      | true =>
        rw [ite_bool_true rfl, ite_bool_true rfl, hCons, ih]
        have hPos : 0 < idx := by
          cases idx with
          | zero => cases hZ
          | succ _ => exact Nat.zero_lt_succ _
        let ⟨v, hGet⟩ := hArgs idx (Nat.le_refl _)
          (Nat.le_of_ble_eq_true hLe) hPos
        have hSl : SymSlotV2.concretizeFrom args base (.val (.arg (idx - 1))) =
            some (.immediate (some v)) := by
          dsimp only [SymSlotV2.concretizeFrom, SymValV2.evalFrom_arg]
          change (match Trusted.MirSemantics.getElem? args (idx - 1) with
            | some v => some (LocalSlot.immediate (some v))
            | none => none) = some (LocalSlot.immediate (some v))
          rw [hGet]
        rw [hSl, hGet]
      | false =>
        rw [ite_bool_false rfl, ite_bool_false rfl]
        cases hSto : hasStorageAnnotation body idx with
        | true =>
          rw [ite_bool_true rfl, ite_bool_true rfl, hCons, ih]; rfl
        | false =>
          rw [ite_bool_false rfl, ite_bool_false rfl, hCons, ih]; rfl

/-- `concretizeLocalsV2` on `(initSymFrameV2 defId body).locals` equals
`initLocalsLoop` whenever `q.args` has at least `body.argumentCount` elements.
-/
theorem initSymFrameV2_concretizeFrom {defId : DefId} {body : Body}
    {args : List Val} {base : MemoryState}
    (hLen : ∀ k, k < body.argumentCount →
      ∃ v, Trusted.MirSemantics.getElem? args k = some v) :
    concretizeLocalsV2From args base (initSymFrameV2 defId body).locals =
      some (initLocalsLoop body args 0 body.locals) := by
  dsimp only [concretizeLocalsV2From, initSymFrameV2]
  rw [binTreeToListMapOpt_ofList]
  exact initSymLocalsLoopV2_concretizeFrom body args base body.locals 0
    (fun k _ hHi hPos => by
      cases k with
      | zero => cases hPos
      | succ k' => exact hLen k' (Nat.lt_of_succ_le hHi))

/-- `concretizeLocalsV2` on `(initSymFrameV2 defId body).locals` equals
`initLocalsLoop` whenever `q.args` has at least `body.argumentCount` elements.
-/
theorem initSymFrameV2_concretize {defId : DefId} {body : Body}
    {args : List Val} {cm : CallerMemory}
    (hLen : ∀ k, k < body.argumentCount →
      ∃ v, Trusted.MirSemantics.getElem? args k = some v) :
    concretizeLocalsV2 args cm (initSymFrameV2 defId body).locals =
      some (initLocalsLoop body args 0 body.locals) :=
  initSymFrameV2_concretizeFrom hLen

/-- Top-level adequacy for `symExecTreeV2` over arbitrary parameter types
(including raw pointers): connects `initStateV2` directly to `WellFormedV2`,
exact `BehaviorV2`, and `SatisfiesPostV2` using `entryMemoryForArgsV2`. -/
theorem symExecV2_exact_of_tree_forArgs {p : Program} {defId : DefId}
    {body : Body} {q : Query} {cuts : SymCutConfigV2} {fuel : Nat}
    {tree : SymTreeV2} {out : TerminalOut}
    {onCutBlock : BasicBlockId → FrameState → MemoryState → Prop}
    {onCutCall :
      DefId → List Val → LocalId → BasicBlockId → FrameState → MemoryState → Prop}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmittedV2 p body = true)
    (hValid : ValidEntryArgsV2 body q)
    (hArgLen : ∀ k, k < body.argumentCount →
      ∃ v, Trusted.MirSemantics.getElem? q.args k = some v)
    (hExec : symExecTreeV2 body cuts fuel (initSymFrameV2 defId body) [] =
      .ok tree)
    (hCutBlock : ∀ bb fr memState, onCutBlock bb fr memState →
      RunsV2 (entryProgForBody p defId) (fun o => o = out)
        (stateV2 fr q.callerMem memState))
    (hCutCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      RunsV2 (entryProgForBody p defId) (fun o => o = out)
        (stateV2 fr q.callerMem memState))
    (hHolds : SymTreeHoldsV2From (entryProgForBody p defId) q
      (entryMemoryForArgsV2 q.callerMem
        ((body.locals.drop 1).take body.argumentCount) q.args)
      (fun o => o = out) onCutBlock onCutCall tree) :
    WellFormedV2 (entryProgForBody p defId) q ∧
      BehaviorV2 (entryProgForBody p defId) q out ∧
      SatisfiesPostV2 (entryProgForBody p defId) q (fun o => o = out) := by
  let ctx : BodyCtx := ⟨p, defId, body⟩
  have hInit := ctx.initStateV2_ok_frameV2_forArgs hBody hAdm hValid
  let base := entryMemoryForArgsV2 q.callerMem
    ((body.locals.drop 1).take body.argumentCount) q.args
  have hConc := initSymFrameV2_concretizeFrom (defId := defId) (base := base) hArgLen
  have hWf := initSymFrameV2_locals_wf defId body
  have hBody' : Trusted.MirSemantics.getElem? (entryProgForBody p defId).bodies defId =
      some body := hBody
  have hScope := memInCallerScope_entryForArgs q.callerMem
    ((body.locals.drop 1).take body.argumentCount) q.args
  have hRuns := symExecTreeV2_sound_from hValid.1 hScope hCutBlock hCutCall hBody'
    rfl hWf hConc hExec hHolds
  let ⟨_, hExecProg⟩ := execProgV2_of_runsV2 hInit hRuns
  let ⟨hWf, hBeh, _, hPost⟩ := spec_and_behaviorV2_of_exec_eq hExecProg
  exact ⟨hWf, hBeh, hPost (fun o => o = out) rfl⟩

/-- Top-level adequacy for `symExecTreeV2`: derives `WellFormedV2`, exact
`BehaviorV2`, and `SatisfiesPostV2` from a verified `SymTreeV2`. -/
theorem symExecV2_exact_of_tree {p : Program} {defId : DefId} {body : Body}
    {q : Query} {cuts : SymCutConfigV2} {fuel : Nat} {tree : SymTreeV2}
    {out : TerminalOut}
    {onCutBlock : BasicBlockId → FrameState → MemoryState → Prop}
    {onCutCall :
      DefId → List Val → LocalId → BasicBlockId → FrameState → MemoryState → Prop}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmittedV2 p body = true)
    (hValid : ValidEntryArgsV2 body q)
    (hNoRaw : tyListHasRawPtrV2
      ((body.locals.drop 1).take body.argumentCount) = false)
    (hArgLen : ∀ k, k < body.argumentCount →
      ∃ v, Trusted.MirSemantics.getElem? q.args k = some v)
    (hExec : symExecTreeV2 body cuts fuel (initSymFrameV2 defId body) [] =
      .ok tree)
    (hCutBlock : ∀ bb fr memState, onCutBlock bb fr memState →
      RunsV2 (entryProgForBody p defId) (fun o => o = out)
        (stateV2 fr q.callerMem memState))
    (hCutCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      RunsV2 (entryProgForBody p defId) (fun o => o = out)
        (stateV2 fr q.callerMem memState))
    (hHolds : SymTreeHoldsV2 (entryProgForBody p defId) q (fun o => o = out)
      onCutBlock onCutCall tree) :
    WellFormedV2 (entryProgForBody p defId) q ∧
      BehaviorV2 (entryProgForBody p defId) q out ∧
      SatisfiesPostV2 (entryProgForBody p defId) q (fun o => o = out) := by
  let ctx : BodyCtx := ⟨p, defId, body⟩
  have hInit := ctx.initStateV2_ok_frameV2 hBody hAdm hValid hNoRaw
  have hConc := initSymFrameV2_concretize (defId := defId) (cm := q.callerMem) hArgLen
  have hWf := initSymFrameV2_locals_wf defId body
  have hBody' : Trusted.MirSemantics.getElem? (entryProgForBody p defId).bodies defId =
      some body := hBody
  have hRuns := symExecTreeV2_sound hValid.1 hCutBlock hCutCall hBody' rfl hWf
    hConc hExec hHolds
  let ⟨_, hExecProg⟩ := execProgV2_of_runsV2 hInit hRuns
  let ⟨hWf, hBeh, _, hPost⟩ := spec_and_behaviorV2_of_exec_eq hExecProg
  exact ⟨hWf, hBeh, hPost (fun o => o = out) rfl⟩

/-- One-call verification theorem for any 1-argument Profile v2 identity body
(`fn f<T>(x: T) -> T { x }`, whether `.use` or `.useRetag`) discharged purely
by `symExecTreeV2` + `refsStayInCallerMem_of_entry_refsValid`. -/
theorem symExecV2_identity_verified {p : Program} {defId : DefId} {body : Body}
    {t : MirTy} {fuel : Nat} {obs : List SymObligationV2}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmittedV2 p body = true)
    (hParams : (body.locals.drop 1).take body.argumentCount = [t])
    (hArgCnt : body.argumentCount = 1)
    (hNoRaw : tyListHasRawPtrV2 [t] = false)
    (hExec : symExecTreeV2 body SymCutConfigV2.empty fuel
      (initSymFrameV2 defId body) [] = .ok (.ret t (.arg 0) obs .entry))
    (hObsForm : obs = [.checkVal (.arg 0) t] ∨
      obs = [.refsValid (.arg 0) t .entry, .checkVal (.arg 0) t]) :
    BodyVerifiedV2 p defId body (fun _ => True) ∧
    (∀ q : Query, ValidEntryArgsV2 body q →
      ∃ v : Val, q.args = [v] ∧
        BehaviorV2 (entryProgForBody p defId) q (.returned ⟨v, q.callerMem⟩) ∧
        SatisfiesPostV2 (entryProgForBody p defId) q
          (fun o => o = .returned ⟨v, q.callerMem⟩)) := by
  have hNoDynT : tyHasDynV2 t = false := symExecTreeV2_ret_noDyn hExec
  have hNoDyn : tyListHasDynV2 [t] = false := by
    unfold tyListHasDynV2
    rw [hNoDynT]
    rfl
  have hCore : ∀ q : Query, ValidEntryArgsV2 body q →
      ∃ v : Val, q.args = [v] ∧
        WellFormedV2 (entryProgForBody p defId) q ∧
        BehaviorV2 (entryProgForBody p defId) q (.returned ⟨v, q.callerMem⟩) ∧
        SatisfiesPostV2 (entryProgForBody p defId) q
          (fun o => o = .returned ⟨v, q.callerMem⟩) := by
    intro q hValid
    have hMatch : checkArgsMatchV2 q.args [t] = true := by
      have h := hValid.2.1; rw [hParams] at h; exact h
    let ⟨v, hArgs, hCheck⟩ := checkArgsMatchV2_singleton_inv hMatch
    have hRV : refsValidInMem (entryMemoryWithCaller q.callerMem) t v = true := by
      have h := hValid.2.2.1
      rw [hParams, hArgs] at h
      change (refsValidInMem (entryMemoryWithCaller q.callerMem) t v && true) = true at h
      exact symBoolAndLeft h
    have hDisj :
        spansPairwiseDisjoint
          (valueAccessSpans (entryMemoryWithCaller q.callerMem) t v) = true := by
      have h := hValid.2.2.2.1
      rw [hParams, hArgs] at h
      change spansPairwiseDisjoint
        (if !(tyHasNestedHeapHandleV2 t || false) then
          refAccessSpans t v ++ []
        else
          (nestedOwnedAccessSpans (entryMemoryWithCaller q.callerMem) t v ++ []) ++
            (refAccessSpans t v ++ [])) = true at h
      change spansPairwiseDisjoint
        (if !tyHasNestedHeapHandleV2 t then
          refAccessSpans t v
        else
          nestedOwnedAccessSpans (entryMemoryWithCaller q.callerMem) t v ++
            refAccessSpans t v) = true
      rw [List.append_nil, List.append_nil] at h
      cases hB : tyHasNestedHeapHandleV2 t with
      | false => rw [hB] at h; exact h
      | true => rw [hB] at h; exact h
    have hNoRaw' : tyListHasRawPtrV2
        ((body.locals.drop 1).take body.argumentCount) = false := by
      rw [hParams]; exact hNoRaw
    have hArgLen : ∀ k, k < body.argumentCount →
        ∃ w, Trusted.MirSemantics.getElem? q.args k = some w := by
      intro k hk
      rw [hArgCnt] at hk
      cases k with
      | zero => rw [hArgs]; exact ⟨v, rfl⟩
      | succ k' => exact False.elim (Nat.not_lt_zero k' (Nat.lt_of_succ_lt_succ hk))
    have hEval0 : (SymValV2.arg 0).evalInMem q.args q.callerMem = some v := by
      rw [SymValV2.evalInMem_arg, hArgs]; rfl
    have hObsHold : symObligationsHoldV2 q.args q.callerMem obs := by
      cases hObsForm with
      | inl h1 => rw [h1]; exact ⟨⟨v, hEval0, hCheck⟩, trivial⟩
      | inr h2 =>
        rw [h2]
        exact ⟨⟨entryMemoryWithCaller q.callerMem, v, rfl, hEval0, hRV⟩,
          ⟨v, hEval0, hCheck⟩, trivial⟩
    have hRes := symExecV2_exact_of_tree
      (onCutBlock := fun _ _ _ => False)
      (onCutCall := fun _ _ _ _ _ _ => False)
      hBody hAdm hValid hNoRaw' hArgLen hExec
      (fun _ _ _ h => False.elim h) (fun _ _ _ _ _ _ h => False.elim h)
      (SymTreeHoldsV2.ret_entry hObsHold hValid.1 hEval0 hRV hDisj rfl)
    exact ⟨v, hArgs, hRes⟩
  exact ⟨⟨hBody, hAdm, fun q hValid _ =>
    let ⟨_, _, hWf, _, _⟩ := hCore q hValid; hWf⟩,
    fun q hValid =>
      let ⟨v, hArgs, _, hBeh, hSat⟩ := hCore q hValid
      ⟨v, hArgs, hBeh, hSat⟩⟩

end Anneal.MirSymExec.V2

end
