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
public import Anneal.MirWp.V2StepShield
public import Anneal.LoopInvV2
public import Anneal.SccSharding.BinChunkTree
public import Anneal.MirSymExec.V2.BinTreeLocals
public import Anneal.MirSymExec.V2.MemLaws
public import Anneal.MirSymExec.V2.Values
public import Anneal.MirSymExec.V2.Exec
public import Anneal.MirSymExec.V2.Soundness

public section

/-!
# Automatic Cutpoint Placement & `LoopInvV2` Composition (`Anneal.MirSymExec.V2.AutoCuts`)

Pass-1 (`0` `._unsafe_rec`, `0` `_sparseCasesOn`, `{propext}`-only) automatic
cutpoint discovery and loop-invariant composition bridges for
`Anneal.MirSymExec.V2`:

1. **`auto_cut_blocks` & `SymCutConfigV2.auto`:** Pure CFG analysis over
   `Trusted.MirAst.Body` using `BinTree` traversal maps and sorted `List Nat`
   cut sets (`O(V log V + E * (log V + H))`, where `H` is cutpoint count):
   - Fuelled iterative DFS back-edge detection finding loop-header cut blocks.
   - Reverse-postorder DAG path counting (`≤ threshold + 2` saturating cap)
     placing join cutpoints whenever cumulative acyclic path multiplicity
     exceeds `threshold` (default `64`).
2. **`Anneal.LoopInvV2` Cut-Handler Combinators:** Composes `symExecTreeV2`
   entry prefixes and `symExecFromCutStepV2` loop-body trees directly with
   `LoopHeadV2`, `wpUntilOkV2`, `wpLoopV2_state_exists`, `wpLoopV2_countdown`,
   `wpLoopV2_list`, and `wellFormed_and_spec_of_wpUntilV2`.
-/

namespace Anneal.MirSymExec.V2

open Trusted.MirAst Trusted.MirSemantics Anneal.InitLemmas Anneal.MirWp
open Anneal.LoopInvV2 Anneal.SccSharding

/-! ## 1. Pure CFG Successor & Sorted-List Helpers -/

/-- Extract normal forward control-flow successor block ids of a MIR
`TerminatorKind` (`0` `_sparseCasesOn`). Unwind/cleanup edges are omitted
because Profile v2 symbolic execution tracks normal non-panicking control
flow. -/
@[expose] def termSuccessors : TerminatorKind → List BasicBlockId
  | .goto target => [target]
  | .switchInt _ targets =>
    targets.otherwise :: targets.branches.map Prod.snd
  | .assert _ _ _ target _ => [target]
  | .call _ _ _ optTgt _ =>
    match optTgt with
    | some tgt => [tgt]
    | none => []
  | .coreCall _ _ _ optTgt _ =>
    match optTgt with
    | some tgt => [tgt]
    | none => []
  | .sysrootCall _ _ _ optTgt _ =>
    match optTgt with
    | some tgt => [tgt]
    | none => []
  | .callNe _ _ _ optTgt _ =>
    match optTgt with
    | some tgt => [tgt]
    | none => []
  | .callVia _ _ _ _ optTgt _ =>
    match optTgt with
    | some tgt => [tgt]
    | none => []
  | .vtableCall _ _ _ _ optTgt _ =>
    match optTgt with
    | some tgt => [tgt]
    | none => []
  | .drop _ target _ => [target]
  | .return_ => []
  | .unreachable => []
  | .unwindResume => []
  | .unsupported => []

/-- Insert `x` into a strictly ascending duplicate-free `List Nat`. -/
@[expose] noncomputable def natInsertSorted (x : Nat) (xs : List Nat) : List Nat :=
  List.rec (motive := fun _ => List Nat) [x]
    (fun y rest ih =>
      if Nat.beq x y then
        y :: rest
      else if Nat.blt x y then
        x :: y :: rest
      else
        y :: ih)
    xs

/-- Union two lists of `Nat` into sorted duplicate-free canonical form. -/
@[expose] noncomputable def natUnionSorted (xs ys : List Nat) : List Nat :=
  ys.foldl (fun acc y => natInsertSorted y acc) xs

@[expose] def optionNatOr (o : Option Nat) (d : Nat) : Nat :=
  match o with
  | some v => v
  | none => d

@[expose] def optionBoolOr (o : Option Bool) (d : Bool) : Bool :=
  match o with
  | some v => v
  | none => d

@[expose] def minNat (a b : Nat) : Nat :=
  if Nat.ble a b then a else b

@[expose] noncomputable def binTreeSetDefault {α : Type} (t : BinTree α)
    (idx : Nat) (v : α) : BinTree α :=
  match binTreeSet? t idx v with
  | some t' => t'
  | none => t

/-! ## 2. Iterative Fuelled DFS & DAG Join Cutpoint Placement (`auto_cut_blocks`) -/

structure DfsCfgState where
  stack : List (BasicBlockId × List BasicBlockId)
  visitedT : BinTree Bool
  onStackT : BinTree Bool
  backTargets : List BasicBlockId
  rpo : List BasicBlockId

@[expose] noncomputable def blockSuccs (blocksT : BinTree BasicBlock)
    (u : BasicBlockId) : List BasicBlockId :=
  match binTreeGet? blocksT u with
  | some bb => termSuccessors bb.terminator
  | none => []

@[expose] noncomputable def dfsCfgLoop (blocksT : BinTree BasicBlock) :
    Nat → DfsCfgState → List BasicBlockId × List BasicBlockId
  | 0, st => (st.backTargets, st.rpo)
  | fuel + 1, st =>
    match st.stack with
    | [] => (st.backTargets, st.rpo)
    | (u, []) :: rest =>
      dfsCfgLoop blocksT fuel
        { st with
          stack := rest
          onStackT := binTreeSetDefault st.onStackT u false
          rpo := u :: st.rpo }
    | (u, v :: vs) :: rest =>
      if optionBoolOr (binTreeGet? st.onStackT v) false then
        dfsCfgLoop blocksT fuel
          { st with
            stack := (u, vs) :: rest
            backTargets := natInsertSorted v st.backTargets }
      else
        match binTreeGet? st.visitedT v with
        | some false =>
          dfsCfgLoop blocksT fuel
            { st with
              stack := (v, blockSuccs blocksT v) :: (u, vs) :: rest
              visitedT := binTreeSetDefault st.visitedT v true
              onStackT := binTreeSetDefault st.onStackT v true }
        | some true | none =>
          dfsCfgLoop blocksT fuel { st with stack := (u, vs) :: rest }

@[expose] noncomputable def buildRpoRanks (rpo : List BasicBlockId) (n : Nat) :
    BinTree Nat :=
  let initT : BinTree Nat := binTreeOfList (List.replicate n 0)
  (rpo.foldl
    (fun (acc : Nat × BinTree Nat) u =>
      (acc.1 + 1, binTreeSetDefault acc.2 u acc.1))
    (0, initT)).2

@[expose] noncomputable def propagateJoinLoop (blocksT : BinTree BasicBlock)
    (rankT : BinTree Nat) (cuts0 : List BasicBlockId)
    (threshold : Nat) :
    List BasicBlockId → BinTree Nat → List BasicBlockId → List BasicBlockId
  | [], _, joinCuts => joinCuts
  | u :: rest, pathsT, joinCuts =>
    let pU := optionNatOr (binTreeGet? pathsT u) 0
    let rU := optionNatOr (binTreeGet? rankT u) 0
    let isPreCut := natElem u cuts0
    let addJoin := !isPreCut && Nat.blt 0 threshold && Nat.blt threshold pU
    let joinCuts1 :=
      if addJoin then natInsertSorted u joinCuts else joinCuts
    let prop :=
      if isPreCut || addJoin then
        if Nat.blt 0 pU then 1 else 0
      else pU
    let cap := threshold + 2
    let paths1 :=
      if Nat.beq prop 0 then pathsT
      else
        (blockSuccs blocksT u).foldl
          (fun pt v =>
            let rV := optionNatOr (binTreeGet? rankT v) 0
            if Nat.blt rU rV then
              let pV := optionNatOr (binTreeGet? pt v) 0
              binTreeSetDefault pt v (minNat cap (pV + prop))
            else pt)
          pathsT
    propagateJoinLoop blocksT rankT cuts0 threshold rest paths1 joinCuts1

/-- Automatically compute modular cutpoint block IDs for `body`:
1. If `includeLoops = true` (default), includes every DFS back-edge target
   (loop headers reached along edges `u → v` with `v` active on the DFS
   stack).
2. If `0 < threshold` (default `64`), walks the reverse-postorder DAG
   (all edges `u → v` with `rank[u] < rank[v]`, saturated at `threshold + 2`)
   and adds every reachable join block whose incoming path multiplicity
   strictly exceeds `threshold`, resetting outgoing flow at cutpoints to `1`.

Returns a canonically sorted, duplicate-free `List BasicBlockId`. -/
@[expose] noncomputable def auto_cut_blocks (body : Body)
    (threshold : Nat := 64) (includeLoops : Bool := true) :
    List BasicBlockId :=
  let n := body.basicBlocks.length
  if Nat.beq n 0 then
    []
  else
    let blocksT := binTreeOfList body.basicBlocks
    let edgeBudget := body.basicBlocks.foldl
      (fun acc bb => acc + (termSuccessors bb.terminator).length) 0
    let falseTree := binTreeOfList (List.replicate n false)
    let initVisited := binTreeSetDefault falseTree 0 true
    let initOnStack := binTreeSetDefault falseTree 0 true
    let initSt : DfsCfgState :=
      { stack := [(0, blockSuccs blocksT 0)]
        visitedT := initVisited
        onStackT := initOnStack
        backTargets := []
        rpo := [] }
    let (loopHeaders, rpo) :=
      dfsCfgLoop blocksT (n * 2 + edgeBudget + 2) initSt
    let cuts0 := if includeLoops then loopHeaders else []
    if Nat.beq threshold 0 then
      cuts0
    else
      let rankT := buildRpoRanks rpo n
      let initPaths := binTreeSetDefault (binTreeOfList (List.replicate n 0)) 0 1
      let joinCuts := propagateJoinLoop blocksT rankT cuts0 threshold rpo initPaths []
      natUnionSorted cuts0 joinCuts

/-- Build a `SymCutConfigV2` whose `cutBlocks` are discovered automatically by
`auto_cut_blocks`, optionally paired with external `cutCalls`. -/
@[expose] noncomputable def SymCutConfigV2.auto (body : Body)
    (threshold : Nat := 64) (includeLoops : Bool := true)
    (cutCalls : List DefId := []) : SymCutConfigV2 :=
  { cutBlocks := auto_cut_blocks body threshold includeLoops
    cutCalls := cutCalls }

/-! ## 3. Composable Cut Handlers & `Anneal.LoopInvV2` Loop Induction Bridges -/

/-- Convenience bridge: prove
`LoopHeadV2 [] (frameV2 defId 0 0 []) bb P (stateV2 fr q.callerMem memState)` at
a symbolic cut block `bb` whenever `fr.defId = defId`, `fr.blockIdx = bb`,
`fr.stmtIdx = 0`, and `P fr.locals q.callerMem memState`. -/
theorem loopHeadV2_of_symCut {defId : DefId} {bb : BasicBlockId}
    {P : List LocalSlot → CallerMemory → MemoryState → Prop}
    {fr : FrameState} {cm : CallerMemory} {memState : MemoryState}
    (hDef : fr.defId = defId) (hBlk : fr.blockIdx = bb) (hSt : fr.stmtIdx = 0)
    (hP : P fr.locals cm memState)
    (hSys : fr.sysrootOp? = none := by rfl)
    (hRetDst : fr.retDst? = none := by rfl)
    (hRetTgt : fr.retTarget? = none := by rfl) :
    LoopHeadV2 [] (frameV2 defId 0 0 []) bb P (stateV2 fr cm memState) := by
  refine ⟨fr.locals, ?_, hP⟩
  cases fr with
  | mk d b i l rd rt rtgt =>
    dsimp only at hDef hBlk hSt hSys hRetDst hRetTgt
    subst hDef; subst hBlk; subst hSt; subst hSys; subst hRetDst; subst hRetTgt
    rfl

/-- Step one symbolic segment from `initSymFrameV2 defId body` up to checkpoint
`stop` via `symExecTreeV2`. -/
theorem symExecV2_entry_wpUntilOkV2 {p : Program} {defId : DefId} {body : Body}
    {q : Query} {cuts : SymCutConfigV2} {fuel : Nat} {tree : SymTreeV2}
    {stop : State → Prop} {post : TerminalOut → Prop}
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
      ∃ stepFuel, wpUntilOkV2 (entryProgForBody p defId) stop post stepFuel
        (stateV2 fr q.callerMem memState))
    (hCutCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      ∃ stepFuel, wpUntilOkV2 (entryProgForBody p defId) stop post stepFuel
        (stateV2 fr q.callerMem memState))
    (hHolds : SymTreeHoldsV2 (entryProgForBody p defId) q post onCutBlock
      onCutCall tree) :
    ∃ s0 f0,
      initStateV2 (entryProgForBody p defId) q = .ok s0 ∧
      wpUntilOkV2 (entryProgForBody p defId) stop post f0 s0 := by
  let ctx : BodyCtx := ⟨p, defId, body⟩
  have hInit := ctx.initStateV2_ok_frameV2 hBody hAdm hValid hNoRaw
  have hConc := initSymFrameV2_concretize (defId := defId) (cm := q.callerMem) hArgLen
  have hWf := initSymFrameV2_locals_wf defId body
  have hBody' : Trusted.MirSemantics.getElem? (entryProgForBody p defId).bodies defId =
      some body := hBody
  let ⟨f0, hWp⟩ := symExecTreeV2WithTrees_wpUntilOkV2 (stop := stop)
    hValid.1 (memInCallerScope_entry q.callerMem) hCutBlock hCutCall hBody' rfl
    hWf hConc hExec hHolds
  exact ⟨_, f0, hInit, hWp⟩

/-- Step one symbolic segment from `initSymFrameV2 defId body` up to checkpoint
`stop` via `symExecTreeV2` over arbitrary parameter types (including raw
pointers, initialized at `entryMemoryForArgsV2`). -/
theorem symExecV2_entry_wpUntilOkV2_forArgs {p : Program} {defId : DefId}
    {body : Body} {q : Query} {cuts : SymCutConfigV2} {fuel : Nat}
    {tree : SymTreeV2} {stop : State → Prop} {post : TerminalOut → Prop}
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
      ∃ stepFuel, wpUntilOkV2 (entryProgForBody p defId) stop post stepFuel
        (stateV2 fr q.callerMem memState))
    (hCutCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      ∃ stepFuel, wpUntilOkV2 (entryProgForBody p defId) stop post stepFuel
        (stateV2 fr q.callerMem memState))
    (hHolds : SymTreeHoldsV2From (entryProgForBody p defId) q
      (entryMemoryForArgsV2 q.callerMem
        ((body.locals.drop 1).take body.argumentCount) q.args)
      post onCutBlock onCutCall tree) :
    ∃ s0 f0,
      initStateV2 (entryProgForBody p defId) q = .ok s0 ∧
      wpUntilOkV2 (entryProgForBody p defId) stop post f0 s0 := by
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
  let ⟨f0, hWp⟩ := symExecTreeV2WithTrees_wpUntilOkV2 (stop := stop)
    hValid.1 hScope hCutBlock hCutCall hBody' rfl hWf hConc hExec hHolds
  exact ⟨_, f0, hInit, hWp⟩

/-- End-to-end `Nat`-variant loop composition combining:
- `symExecTreeV2` entry prefix into `(fun s => Inv s ∨ Exit s)` (or early
  return satisfying `post`),
- arbitrary `symExecFromCutStepV2` loop-iteration proofs discharging `rank`
  descent (`wpLoopV2_state_exists`), and
- `Exit → RunsV2` continuation, concluding `WellFormedV2`, `BehaviorV2`, and
  `SatisfiesPostV2`. -/
theorem runsV2_of_symCutLoop_nat {p : Program} {defId : DefId} {body : Body}
    {q : Query} {cuts : SymCutConfigV2} {entryFuel : Nat}
    {entryTree : SymTreeV2} {Inv Exit : State → Prop}
    {post : TerminalOut → Prop} {rank : State → Nat}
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
    (hExecEntry : symExecTreeV2 body cuts entryFuel
      (initSymFrameV2 defId body) [] = .ok entryTree)
    (hEntryBlock : ∀ bb fr memState, onCutBlock bb fr memState →
      Inv (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hEntryCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      Inv (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hHoldsEntry : SymTreeHoldsV2 (entryProgForBody p defId) q post
      onCutBlock onCutCall entryTree)
    (hStep : ∀ s, Inv s →
      Exit s ∨ (0 < rank s ∧ ∃ fStep,
        wpUntilOkV2 (entryProgForBody p defId)
          (fun s' => (Inv s' ∧ rank s' < rank s) ∨ Exit s') post fStep s))
    (hExit : ∀ s, Exit s → RunsV2 (entryProgForBody p defId) post s) :
    WellFormedV2 (entryProgForBody p defId) q ∧
      SatisfiesPostV2 (entryProgForBody p defId) q post ∧
      ¬ DivergesV2 (entryProgForBody p defId) q ∧
      ∃ out, BehaviorV2 (entryProgForBody p defId) q out ∧ post out := by
  let ⟨s0, f0, hInit, hWpEntry⟩ := symExecV2_entry_wpUntilOkV2
    (stop := fun s => Inv s ∨ Exit s) hBody hAdm hValid hNoRaw hArgLen hExecEntry
    (fun bb fr ms h => ⟨0, wpUntilV2_stop (hEntryBlock bb fr ms h)⟩)
    (fun cal av d t fr ms h => ⟨0, wpUntilV2_stop (hEntryCall cal av d t fr ms h)⟩)
    hHoldsEntry
  have hStopRuns : ∀ s', Inv s' ∨ Exit s' →
      RunsV2 (entryProgForBody p defId) post s' := by
    intro s' hs'
    cases hs' with
    | inl hInv => exact wpLoopV2_state_exists hStep hExit s' hInv
    | inr hEx => exact hExit s' hEx
  let ⟨hSat, hNoDiv, hBeh⟩ :=
    wellFormed_and_spec_of_wpUntilV2 hInit hWpEntry hStopRuns
  exact ⟨hSat.1, hSat, hNoDiv, hBeh⟩

/-- End-to-end exact countdown loop composition (`Inv : Nat → State → Prop`)
combining a `symExecTreeV2` entry prefix, `wpLoopV2_countdown` loop body
steps, and an `Exit → RunsV2` continuation. -/
theorem runsV2_of_symCutLoop_countdown {p : Program} {defId : DefId}
    {body : Body} {q : Query} {cuts : SymCutConfigV2} {entryFuel n0 : Nat}
    {entryTree : SymTreeV2} {Inv : Nat → State → Prop} {Exit : State → Prop}
    {post : TerminalOut → Prop}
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
    (hExecEntry : symExecTreeV2 body cuts entryFuel
      (initSymFrameV2 defId body) [] = .ok entryTree)
    (hEntryBlock : ∀ bb fr memState, onCutBlock bb fr memState →
      Inv n0 (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hEntryCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      Inv n0 (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hHoldsEntry : SymTreeHoldsV2 (entryProgForBody p defId) q post
      onCutBlock onCutCall entryTree)
    (hBase : ∀ s, Inv 0 s → Exit s)
    (hStep : ∀ n s, Inv (n + 1) s →
      ∃ fStep, wpUntilOkV2 (entryProgForBody p defId)
        (fun s' => Inv n s' ∨ Exit s') post fStep s)
    (hExit : ∀ s, Exit s → RunsV2 (entryProgForBody p defId) post s) :
    WellFormedV2 (entryProgForBody p defId) q ∧
      SatisfiesPostV2 (entryProgForBody p defId) q post ∧
      ¬ DivergesV2 (entryProgForBody p defId) q ∧
      ∃ out, BehaviorV2 (entryProgForBody p defId) q out ∧ post out := by
  let ⟨s0, f0, hInit, hWpEntry⟩ := symExecV2_entry_wpUntilOkV2
    (stop := fun s => Inv n0 s ∨ Exit s) hBody hAdm hValid hNoRaw hArgLen
    hExecEntry
    (fun bb fr ms h => ⟨0, wpUntilV2_stop (hEntryBlock bb fr ms h)⟩)
    (fun cal av d t fr ms h => ⟨0, wpUntilV2_stop (hEntryCall cal av d t fr ms h)⟩)
    hHoldsEntry
  have hStopRuns : ∀ s', Inv n0 s' ∨ Exit s' →
      RunsV2 (entryProgForBody p defId) post s' := by
    intro s' hs'
    cases hs' with
    | inl hInv =>
      exact wpUntilV2_to_runsV2 (wpLoopV2_countdown hBase hStep n0 s' hInv) hExit
    | inr hEx => exact hExit s' hEx
  let ⟨hSat, hNoDiv, hBeh⟩ :=
    wellFormed_and_spec_of_wpUntilV2 hInit hWpEntry hStopRuns
  exact ⟨hSat.1, hSat, hNoDiv, hBeh⟩

/-- End-to-end list-traversal loop composition (`Inv : List α → State → Prop`)
combining a `symExecTreeV2` entry prefix, `wpLoopV2_list` loop body steps, and
an `Exit → RunsV2` continuation. -/
theorem runsV2_of_symCutLoop_list {α : Type} {p : Program} {defId : DefId}
    {body : Body} {q : Query} {cuts : SymCutConfigV2} {entryFuel : Nat}
    {entryTree : SymTreeV2} {xs0 : List α} {Inv : List α → State → Prop}
    {Exit : State → Prop} {post : TerminalOut → Prop}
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
    (hExecEntry : symExecTreeV2 body cuts entryFuel
      (initSymFrameV2 defId body) [] = .ok entryTree)
    (hEntryBlock : ∀ bb fr memState, onCutBlock bb fr memState →
      Inv xs0 (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hEntryCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      Inv xs0 (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hHoldsEntry : SymTreeHoldsV2 (entryProgForBody p defId) q post
      onCutBlock onCutCall entryTree)
    (hBase : ∀ s, Inv [] s → Exit s)
    (hStep : ∀ x xs s, Inv (x :: xs) s →
      ∃ fStep, wpUntilOkV2 (entryProgForBody p defId)
        (fun s' => Inv xs s' ∨ Exit s') post fStep s)
    (hExit : ∀ s, Exit s → RunsV2 (entryProgForBody p defId) post s) :
    WellFormedV2 (entryProgForBody p defId) q ∧
      SatisfiesPostV2 (entryProgForBody p defId) q post ∧
      ¬ DivergesV2 (entryProgForBody p defId) q ∧
      ∃ out, BehaviorV2 (entryProgForBody p defId) q out ∧ post out := by
  let ⟨s0, f0, hInit, hWpEntry⟩ := symExecV2_entry_wpUntilOkV2
    (stop := fun s => Inv xs0 s ∨ Exit s) hBody hAdm hValid hNoRaw hArgLen
    hExecEntry
    (fun bb fr ms h => ⟨0, wpUntilV2_stop (hEntryBlock bb fr ms h)⟩)
    (fun cal av d t fr ms h => ⟨0, wpUntilV2_stop (hEntryCall cal av d t fr ms h)⟩)
    hHoldsEntry
  have hStopRuns : ∀ s', Inv xs0 s' ∨ Exit s' →
      RunsV2 (entryProgForBody p defId) post s' := by
    intro s' hs'
    cases hs' with
    | inl hInv =>
      exact wpUntilV2_to_runsV2 (wpLoopV2_list hBase hStep xs0 s' hInv) hExit
    | inr hEx => exact hExit s' hEx
  let ⟨hSat, hNoDiv, hBeh⟩ :=
    wellFormed_and_spec_of_wpUntilV2 hInit hWpEntry hStopRuns
  exact ⟨hSat.1, hSat, hNoDiv, hBeh⟩

/-- Raw-pointer-capable counterpart of `runsV2_of_symCutLoop_nat` initialized at
`entryMemoryForArgsV2` (no `tyListHasRawPtrV2 = false` restriction). -/
theorem runsV2_of_symCutLoop_nat_forArgs {p : Program} {defId : DefId}
    {body : Body} {q : Query} {cuts : SymCutConfigV2} {entryFuel : Nat}
    {entryTree : SymTreeV2} {Inv Exit : State → Prop}
    {post : TerminalOut → Prop} {rank : State → Nat}
    {onCutBlock : BasicBlockId → FrameState → MemoryState → Prop}
    {onCutCall :
      DefId → List Val → LocalId → BasicBlockId → FrameState → MemoryState → Prop}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmittedV2 p body = true)
    (hValid : ValidEntryArgsV2 body q)
    (hArgLen : ∀ k, k < body.argumentCount →
      ∃ v, Trusted.MirSemantics.getElem? q.args k = some v)
    (hExecEntry : symExecTreeV2 body cuts entryFuel
      (initSymFrameV2 defId body) [] = .ok entryTree)
    (hEntryBlock : ∀ bb fr memState, onCutBlock bb fr memState →
      Inv (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hEntryCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      Inv (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hHoldsEntry : SymTreeHoldsV2From (entryProgForBody p defId) q
      (entryMemoryForArgsV2 q.callerMem
        ((body.locals.drop 1).take body.argumentCount) q.args)
      post onCutBlock onCutCall entryTree)
    (hStep : ∀ s, Inv s →
      Exit s ∨ (0 < rank s ∧ ∃ fStep,
        wpUntilOkV2 (entryProgForBody p defId)
          (fun s' => (Inv s' ∧ rank s' < rank s) ∨ Exit s') post fStep s))
    (hExit : ∀ s, Exit s → RunsV2 (entryProgForBody p defId) post s) :
    WellFormedV2 (entryProgForBody p defId) q ∧
      SatisfiesPostV2 (entryProgForBody p defId) q post ∧
      ¬ DivergesV2 (entryProgForBody p defId) q ∧
      ∃ out, BehaviorV2 (entryProgForBody p defId) q out ∧ post out := by
  let ⟨s0, f0, hInit, hWpEntry⟩ := symExecV2_entry_wpUntilOkV2_forArgs
    (stop := fun s => Inv s ∨ Exit s) hBody hAdm hValid hArgLen hExecEntry
    (fun bb fr ms h => ⟨0, wpUntilV2_stop (hEntryBlock bb fr ms h)⟩)
    (fun cal av d t fr ms h => ⟨0, wpUntilV2_stop (hEntryCall cal av d t fr ms h)⟩)
    hHoldsEntry
  have hStopRuns : ∀ s', Inv s' ∨ Exit s' →
      RunsV2 (entryProgForBody p defId) post s' := by
    intro s' hs'
    cases hs' with
    | inl hInv => exact wpLoopV2_state_exists hStep hExit s' hInv
    | inr hEx => exact hExit s' hEx
  let ⟨hSat, hNoDiv, hBeh⟩ :=
    wellFormed_and_spec_of_wpUntilV2 hInit hWpEntry hStopRuns
  exact ⟨hSat.1, hSat, hNoDiv, hBeh⟩

/-- Raw-pointer-capable counterpart of `runsV2_of_symCutLoop_countdown`
initialized at `entryMemoryForArgsV2`. -/
theorem runsV2_of_symCutLoop_countdown_forArgs {p : Program} {defId : DefId}
    {body : Body} {q : Query} {cuts : SymCutConfigV2} {entryFuel n0 : Nat}
    {entryTree : SymTreeV2} {Inv : Nat → State → Prop} {Exit : State → Prop}
    {post : TerminalOut → Prop}
    {onCutBlock : BasicBlockId → FrameState → MemoryState → Prop}
    {onCutCall :
      DefId → List Val → LocalId → BasicBlockId → FrameState → MemoryState → Prop}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmittedV2 p body = true)
    (hValid : ValidEntryArgsV2 body q)
    (hArgLen : ∀ k, k < body.argumentCount →
      ∃ v, Trusted.MirSemantics.getElem? q.args k = some v)
    (hExecEntry : symExecTreeV2 body cuts entryFuel
      (initSymFrameV2 defId body) [] = .ok entryTree)
    (hEntryBlock : ∀ bb fr memState, onCutBlock bb fr memState →
      Inv n0 (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hEntryCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      Inv n0 (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hHoldsEntry : SymTreeHoldsV2From (entryProgForBody p defId) q
      (entryMemoryForArgsV2 q.callerMem
        ((body.locals.drop 1).take body.argumentCount) q.args)
      post onCutBlock onCutCall entryTree)
    (hBase : ∀ s, Inv 0 s → Exit s)
    (hStep : ∀ n s, Inv (n + 1) s →
      ∃ fStep, wpUntilOkV2 (entryProgForBody p defId)
        (fun s' => Inv n s' ∨ Exit s') post fStep s)
    (hExit : ∀ s, Exit s → RunsV2 (entryProgForBody p defId) post s) :
    WellFormedV2 (entryProgForBody p defId) q ∧
      SatisfiesPostV2 (entryProgForBody p defId) q post ∧
      ¬ DivergesV2 (entryProgForBody p defId) q ∧
      ∃ out, BehaviorV2 (entryProgForBody p defId) q out ∧ post out := by
  let ⟨s0, f0, hInit, hWpEntry⟩ := symExecV2_entry_wpUntilOkV2_forArgs
    (stop := fun s => Inv n0 s ∨ Exit s) hBody hAdm hValid hArgLen
    hExecEntry
    (fun bb fr ms h => ⟨0, wpUntilV2_stop (hEntryBlock bb fr ms h)⟩)
    (fun cal av d t fr ms h => ⟨0, wpUntilV2_stop (hEntryCall cal av d t fr ms h)⟩)
    hHoldsEntry
  have hStopRuns : ∀ s', Inv n0 s' ∨ Exit s' →
      RunsV2 (entryProgForBody p defId) post s' := by
    intro s' hs'
    cases hs' with
    | inl hInv =>
      exact wpUntilV2_to_runsV2 (wpLoopV2_countdown hBase hStep n0 s' hInv) hExit
    | inr hEx => exact hExit s' hEx
  let ⟨hSat, hNoDiv, hBeh⟩ :=
    wellFormed_and_spec_of_wpUntilV2 hInit hWpEntry hStopRuns
  exact ⟨hSat.1, hSat, hNoDiv, hBeh⟩

/-- Raw-pointer-capable counterpart of `runsV2_of_symCutLoop_list`,
initialized at `entryMemoryForArgsV2`. -/
theorem runsV2_of_symCutLoop_list_forArgs {α : Type} {p : Program}
    {defId : DefId} {body : Body} {q : Query} {cuts : SymCutConfigV2}
    {entryFuel : Nat} {entryTree : SymTreeV2} {xs0 : List α}
    {Inv : List α → State → Prop} {Exit : State → Prop}
    {post : TerminalOut → Prop}
    {onCutBlock : BasicBlockId → FrameState → MemoryState → Prop}
    {onCutCall :
      DefId → List Val → LocalId → BasicBlockId → FrameState → MemoryState → Prop}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmittedV2 p body = true)
    (hValid : ValidEntryArgsV2 body q)
    (hArgLen : ∀ k, k < body.argumentCount →
      ∃ v, Trusted.MirSemantics.getElem? q.args k = some v)
    (hExecEntry : symExecTreeV2 body cuts entryFuel
      (initSymFrameV2 defId body) [] = .ok entryTree)
    (hEntryBlock : ∀ bb fr memState, onCutBlock bb fr memState →
      Inv xs0 (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hEntryCall : ∀ callee argVals dst tgt fr memState,
      onCutCall callee argVals dst tgt fr memState →
      Inv xs0 (stateV2 fr q.callerMem memState) ∨
      Exit (stateV2 fr q.callerMem memState))
    (hHoldsEntry : SymTreeHoldsV2From (entryProgForBody p defId) q
      (entryMemoryForArgsV2 q.callerMem
        ((body.locals.drop 1).take body.argumentCount) q.args)
      post onCutBlock onCutCall entryTree)
    (hBase : ∀ s, Inv [] s → Exit s)
    (hStep : ∀ x xs s, Inv (x :: xs) s →
      ∃ fStep, wpUntilOkV2 (entryProgForBody p defId)
        (fun s' => Inv xs s' ∨ Exit s') post fStep s)
    (hExit : ∀ s, Exit s → RunsV2 (entryProgForBody p defId) post s) :
    WellFormedV2 (entryProgForBody p defId) q ∧
      SatisfiesPostV2 (entryProgForBody p defId) q post ∧
      ¬ DivergesV2 (entryProgForBody p defId) q ∧
      ∃ out, BehaviorV2 (entryProgForBody p defId) q out ∧ post out := by
  let ⟨s0, f0, hInit, hWpEntry⟩ := symExecV2_entry_wpUntilOkV2_forArgs
    (stop := fun s => Inv xs0 s ∨ Exit s) hBody hAdm hValid hArgLen
    hExecEntry
    (fun bb fr ms h => ⟨0, wpUntilV2_stop (hEntryBlock bb fr ms h)⟩)
    (fun cal av d t fr ms h => ⟨0, wpUntilV2_stop (hEntryCall cal av d t fr ms h)⟩)
    hHoldsEntry
  have hStopRuns : ∀ s', Inv xs0 s' ∨ Exit s' →
      RunsV2 (entryProgForBody p defId) post s' := by
    intro s' hs'
    cases hs' with
    | inl hInv =>
      exact wpUntilV2_to_runsV2 (wpLoopV2_list hBase hStep xs0 s' hInv) hExit
    | inr hEx => exact hExit s' hEx
  let ⟨hSat, hNoDiv, hBeh⟩ :=
    wellFormed_and_spec_of_wpUntilV2 hInit hWpEntry hStopRuns
  exact ⟨hSat.1, hSat, hNoDiv, hBeh⟩

end Anneal.MirSymExec.V2

end
