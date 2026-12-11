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
public import Anneal.MirSymExec.Expr
public import Anneal.MirSymExec.Stmt

public section

namespace Anneal.MirSymExec

open Trusted.MirAst Trusted.MirSemantics Anneal.Framework.StepWp Anneal.MirWp
open Anneal.MirTotal Anneal.PureLift.BvLin
open Internal

/-!
# Single-path and branched symbolic execution (`symRun`, `symRunPaths`) and self-contained canaries. (`Anneal.MirSymExec.Exec`)
-/

/-- Result of one single-path symbolic execution step. -/
inductive SymRes where
  | step (next : SymState)
  | ret (val : SymVal)
  | stuck

/-- Symbolic `evalTerminator` (concrete or branch-empty `switchInt`, `goto`,
and `return_`). -/
@[expose] noncomputable def symTerminator (body : Body) (bb : BasicBlock) (s : SymState) :
    SymRes :=
  match bb.terminator with
  | .goto t => .step { s with block := t, stmt := 0 }
  | .return_ =>
    if bb.cleanup then .stuck
    else
      match compGetElem? s.slots 0 with
      | some (.immediate (some v)) => .ret v
      | _ => .stuck
  | .switchInt d targets =>
    match symPrim body.locals s.slots d with
    | some (.conc (.scalar sv), ls) =>
      match evalSwitchBranchesComp sv.width sv.bits targets.otherwise
          targets.branches with
      | .ok t => .step { block := t, stmt := 0, slots := ls }
      | .error _ => .stuck
    | some (.conc (.bool b), ls) =>
      match evalBoolSwitchBranchesComp b targets.otherwise targets.branches with
      | .ok t => .step { block := t, stmt := 0, slots := ls }
      | .error _ => .stuck
    | some (.conc (.char c), ls) =>
      match evalCharSwitchBranchesComp c targets.otherwise targets.branches with
      | .ok t => .step { block := t, stmt := 0, slots := ls }
      | .error _ => .stuck
    | some (_, ls) =>
      if targets.branches.isEmpty then
        .step { block := targets.otherwise, stmt := 0, slots := ls }
      else .stuck
    | none => .stuck
  | _ => .stuck

theorem symTerminator_step {body : Body} {bb : BasicBlock}
    {s s' : SymState} (h : symTerminator body bb s = .step s') (env : SymEnv) :
    evalTerminator body bb (s.toFrame env) entryMemory ⟨[]⟩ =
      .step (s'.toState env) := by
  dsimp only [symTerminator] at h
  cases hT : bb.terminator with
  | goto t =>
    rw [hT] at h; cases h
    dsimp only [evalTerminator]
    rw [hT]
    rfl
  | return_ =>
    rw [hT] at h
    dsimp only at h
    cases hCl : bb.cleanup with
    | true => rw [hCl] at h; cases h
    | false =>
      rw [hCl] at h
      cases hs : compGetElem? s.slots 0 with
      | none => rw [hs] at h; cases h
      | some sl =>
        cases sl with
        | dead => rw [hs] at h; cases h
        | immediate o => cases o <;> (rw [hs] at h; cases h)
  | unreachable | unwindResume | assert _ _ _ _ _ | call _ _ _ _ _
  | sysrootCall _ _ _ _ _ | callNe _ _ _ _ _ | callVia _ _ _ _ _ _ | vtableCall _ _ _ _ _ _ | drop _ _ _
  | coreCall _ _ _ _ _ | unsupported =>
    rw [hT] at h; cases h
  | switchInt d targets =>
    rw [hT] at h
    dsimp only at h
    cases hd : symPrim body.locals s.slots d with
    | none => rw [hd] at h; cases h
    | some pair =>
      cases pair with
      | mk dv ls =>
        rw [hd] at h
        have hP := symPrim_sound hd env
        cases dv with
        | scalar _ | bool _ | pair _ _ =>
          dsimp only at h
          cases hB : targets.branches.isEmpty with
          | false => rw [hB] at h; cases h
          | true =>
            rw [hB] at h; cases h
            have hNil : targets.branches = [] := by
              cases hBr : targets.branches with
              | nil => rfl
              | cons _ _ => rw [hBr] at hB; cases hB
            dsimp only [evalTerminator, SymState.toFrame]
            rw [hT]
            dsimp only
            rw [hP]
            cases (SymVal.eval env _) <;> dsimp only <;>
              first
                | (rw [hNil]; rfl)
                | (unfold evalSwitchBranches; rw [hNil]; rfl)
                | (unfold evalBoolSwitchBranches; rw [hNil]; rfl)
                | (unfold evalCharSwitchBranches; rw [hNil]; rfl)
        | conc cv =>
          cases cv with
          | scalar sv =>
            dsimp only at h
            cases hSw : evalSwitchBranchesComp sv.width sv.bits
                targets.otherwise targets.branches with
            | error _ => rw [hSw] at h; cases h
            | ok t =>
              rw [hSw] at h; cases h
              rw [evalSwitchBranchesComp_eq] at hSw
              dsimp only [evalTerminator, SymState.toFrame]
              rw [hT]
              dsimp only
              rw [hP]
              dsimp only [SymVal.eval]
              rw [hSw]
              rfl
          | bool b =>
            dsimp only at h
            cases hSw : evalBoolSwitchBranchesComp b targets.otherwise
                targets.branches with
            | error _ => rw [hSw] at h; cases h
            | ok t =>
              rw [hSw] at h; cases h
              rw [evalBoolSwitchBranchesComp_eq] at hSw
              dsimp only [evalTerminator, SymState.toFrame]
              rw [hT]
              dsimp only
              rw [hP]
              dsimp only [SymVal.eval]
              rw [hSw]
              rfl
          | char c =>
            dsimp only at h
            cases hSw : evalCharSwitchBranchesComp c targets.otherwise
                targets.branches with
            | error _ => rw [hSw] at h; cases h
            | ok t =>
              rw [hSw] at h; cases h
              rw [evalCharSwitchBranchesComp_eq] at hSw
              dsimp only [evalTerminator, SymState.toFrame]
              rw [hT]
              dsimp only
              rw [hP]
              dsimp only [SymVal.eval]
              rw [hSw]
              rfl
          | ptr _ | slicePtr _ _ | ordering _ | unit | enumVal _ _ | tuple _
          | array _ | bytes _ | rangeTo _ | rangeFrom _ | optionVal _
          | range _ _ | vec _ _ _ | boxPtr _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
            dsimp only at h
            cases hB : targets.branches.isEmpty with
            | false => rw [hB] at h; cases h
            | true =>
              rw [hB] at h; cases h
              have hNil : targets.branches = [] := by
                cases hBr : targets.branches with
                | nil => rfl
                | cons _ _ => rw [hBr] at hB; cases hB
              dsimp only [evalTerminator, SymState.toFrame]
              rw [hT]
              dsimp only
              rw [hP]
              dsimp only [SymVal.eval]
              rw [hNil]
              rfl

theorem symTerminator_ret {body : Body} {bb : BasicBlock} {s : SymState}
    {v : SymVal} (h : symTerminator body bb s = .ret v) (env : SymEnv) :
    evalTerminator body bb (s.toFrame env) entryMemory ⟨[]⟩ =
      .done (.returned ⟨v.eval env, ⟨[]⟩⟩) := by
  dsimp only [symTerminator] at h
  cases hT : bb.terminator with
  | return_ =>
    rw [hT] at h
    cases hCl : bb.cleanup with
    | true => rw [hCl] at h; cases h
    | false =>
      rw [hCl] at h
      dsimp only at h
      cases hs : compGetElem? s.slots 0 with
      | none => rw [hs] at h; cases h
      | some sl =>
        cases sl with
        | dead => rw [hs] at h; cases h
        | immediate opt =>
          cases opt with
          | none => rw [hs] at h; cases h
          | some v0 =>
            rw [hs] at h; cases h
            dsimp only [evalTerminator, SymState.toFrame]
            rw [hT, hCl, getElem?_symSlots, hs]
            rfl
  | goto _ | unreachable | unwindResume | assert _ _ _ _ _ | call _ _ _ _ _
  | sysrootCall _ _ _ _ _ | callNe _ _ _ _ _ | callVia _ _ _ _ _ _ | vtableCall _ _ _ _ _ _ | drop _ _ _
  | coreCall _ _ _ _ _ | unsupported => rw [hT] at h; cases h
  | switchInt d targets =>
    rw [hT] at h
    dsimp only at h
    cases hd : symPrim body.locals s.slots d with
    | none => rw [hd] at h; cases h
    | some pair =>
      cases pair with
      | mk dv ls =>
        rw [hd] at h
        cases dv with
        | scalar _ | bool _ | pair _ _ =>
          dsimp only at h
          cases hbE : targets.branches.isEmpty with
          | true => rw [hbE, ite_prop_true (rfl : true = true)] at h; cases h
          | false => rw [hbE, ite_prop_false (by decide)] at h; cases h
        | conc cv =>
          cases cv with
          | scalar sv =>
            dsimp only at h
            cases hSw : evalSwitchBranchesComp sv.width sv.bits targets.otherwise
                targets.branches <;> (rw [hSw] at h; cases h)
          | bool b =>
            dsimp only at h
            cases hSw : evalBoolSwitchBranchesComp b targets.otherwise
                targets.branches <;> (rw [hSw] at h; cases h)
          | char c =>
            dsimp only at h
            cases hSw : evalCharSwitchBranchesComp c targets.otherwise
                targets.branches <;> (rw [hSw] at h; cases h)
          | ptr _ | slicePtr _ _ | ordering _ | unit | enumVal _ _ | tuple _
          | array _ | bytes _ | rangeTo _ | rangeFrom _ | optionVal _
          | range _ _ | vec _ _ _ | boxPtr _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
            dsimp only at h
            cases hbE : targets.branches.isEmpty with
            | true => rw [hbE, ite_prop_true (rfl : true = true)] at h; cases h
            | false => rw [hbE, ite_prop_false (by decide)] at h; cases h

/-- Single symbolic MIR step. -/
@[expose] noncomputable def symStep (body : Body) (s : SymState) : SymRes :=
  match compGetElem? body.basicBlocks s.block with
  | none => .stuck
  | some bb =>
    match compGetElem? bb.statements s.stmt with
    | some stmt =>
      match symStatement body s stmt with
      | some s' => .step s'
      | none => .stuck
    | none =>
      if Nat.beq s.stmt bb.statements.length then symTerminator body bb s
      else .stuck

theorem symStep_step {body : Body} {s s' : SymState}
    (h : symStep body s = .step s') (env : SymEnv) :
    evalStep (bodyProg body) 0 (s.toState env) = .step (s'.toState env) := by
  dsimp only [symStep] at h
  cases hb : compGetElem? body.basicBlocks s.block with
  | none => rw [hb] at h; cases h
  | some bb =>
    rw [hb] at h
    dsimp only at h
    cases hSt : compGetElem? bb.statements s.stmt with
    | some stmt =>
      rw [hSt] at h
      dsimp only at h
      cases hSim : symStatement body s stmt with
      | none => rw [hSim] at h; cases h
      | some next =>
        rw [hSim] at h; cases h
        dsimp only [evalStep, bodyProg, SymState.toState, activeFrameBody,
          Trusted.MirSemantics.getElem?]
        rw [← compGetElem?_eq, hb]
        dsimp only
        rw [← compGetElem?_eq, hSt]
        exact symStatement_sound hSim env
    | none =>
      rw [hSt] at h
      dsimp only at h
      cases hLen : Nat.beq s.stmt bb.statements.length with
      | false => rw [hLen] at h; cases h
      | true =>
        rw [hLen] at h
        dsimp only [evalStep, bodyProg, SymState.toState, activeFrameBody,
          Trusted.MirSemantics.getElem?]
        rw [← compGetElem?_eq, hb]
        dsimp only
        rw [← compGetElem?_eq, hSt]
        dsimp only
        rw [hLen, ite_prop_true (rfl : true = true)]
        have hS := symTerminator_step h env
        cases hT : bb.terminator <;> first
          | exact hS
          | (dsimp only [symTerminator] at h; rw [hT] at h; cases h)

theorem symStep_ret {body : Body} {s : SymState} {v : SymVal}
    (h : symStep body s = .ret v) (env : SymEnv) :
    evalStep (bodyProg body) 0 (s.toState env) =
      .done (.returned ⟨v.eval env, ⟨[]⟩⟩) := by
  dsimp only [symStep] at h
  cases hb : compGetElem? body.basicBlocks s.block with
  | none => rw [hb] at h; cases h
  | some bb =>
    rw [hb] at h
    dsimp only at h
    cases hSt : compGetElem? bb.statements s.stmt with
    | some stmt =>
      rw [hSt] at h
      dsimp only at h
      cases hSim : symStatement body s stmt <;> (rw [hSim] at h; cases h)
    | none =>
      rw [hSt] at h
      dsimp only at h
      cases hLen : Nat.beq s.stmt bb.statements.length with
      | false => rw [hLen] at h; cases h
      | true =>
        rw [hLen] at h
        dsimp only [evalStep, bodyProg, SymState.toState, activeFrameBody,
          Trusted.MirSemantics.getElem?]
        rw [← compGetElem?_eq, hb]
        dsimp only
        rw [← compGetElem?_eq, hSt]
        dsimp only
        rw [hLen, ite_prop_true (rfl : true = true)]
        have hS := symTerminator_ret h env
        cases hT : bb.terminator <;> first
          | exact hS
          | (dsimp only [symTerminator] at h; rw [hT] at h; cases h)

/-- Fuel-bounded single-path symbolic runner (`@Nat.rec`, `0` `._unsafe_rec`).
-/
@[expose] noncomputable def symRun (body : Body) (fuel : Nat) (s : SymState) : SymRes :=
  @Nat.rec (fun _ => SymState → SymRes)
    (fun _ => .stuck)
    (fun _ ih st =>
      match symStep body st with
      | .step st' => ih st'
      | .ret v => .ret v
      | .stuck => .stuck)
    fuel s

/-- Symbolic entry locals mirror of `initLocalsLoopComp`. -/
@[expose] noncomputable def symInitLocalsLoop (body : Body) (args : List SymVal)
    (startIdx : Nat) (tys : List MirTy) : List SymSlot :=
  List.foldr
    (fun (ty : MirTy) (ih : Nat → List SymSlot) (idx : Nat) =>
      let slot : SymSlot :=
        if Nat.beq idx 0 then liveSymUninitSlot ty
        else if Nat.ble idx body.argumentCount then
          match compGetElem? args (idx - 1) with
          | some v => .immediate (some v)
          | none => .dead
        else if hasStorageAnnotationComp body idx then .dead
        else liveSymUninitSlot ty
      slot :: ih (idx + 1))
    (fun _ => [])
    tys startIdx

/-- Initial symbolic entry state at block `0`, statement `0`. -/
@[expose] noncomputable def symEntry (body : Body) (args : List SymVal) : SymState :=
  { block := 0, stmt := 0, slots := symInitLocalsLoop body args 0 body.locals }

private theorem getElem?_symVal_map (env : SymEnv) :
    ∀ (args : List SymVal) (idx : Nat),
      Trusted.MirSemantics.getElem? (args.map (SymVal.eval env)) idx =
        (compGetElem? args idx).map (SymVal.eval env)
  | [], _ => by rw [compGetElem?_eq]; rfl
  | _ :: _, 0 => rfl
  | _ :: tl, n + 1 => by
    have ih := getElem?_symVal_map env tl n
    rw [compGetElem?_eq] at ih
    rw [compGetElem?_eq]
    exact ih

private theorem symInitLocalsLoop_eval (body : Body) (args : List SymVal)
    (env : SymEnv) :
    ∀ (tys : List MirTy) (idx : Nat),
      (symInitLocalsLoop body args idx tys).map (SymSlot.eval env) =
        initLocalsLoop body (args.map (SymVal.eval env)) idx tys
  | [], _ => rfl
  | ty :: tl, idx => by
    have ih := symInitLocalsLoop_eval body args env tl (idx + 1)
    change SymSlot.eval env
        (if Nat.beq idx 0 then liveSymUninitSlot ty
         else if Nat.ble idx body.argumentCount then
           match compGetElem? args (idx - 1) with
           | some v => .immediate (some v)
           | none => .dead
         else if hasStorageAnnotationComp body idx then .dead
         else liveSymUninitSlot ty) ::
        (symInitLocalsLoop body args (idx + 1) tl).map (SymSlot.eval env) =
      _ :: initLocalsLoop body (args.map (SymVal.eval env)) (idx + 1) tl
    rw [ih]
    have hSlot :
        SymSlot.eval env
          (if Nat.beq idx 0 then liveSymUninitSlot ty
           else if Nat.ble idx body.argumentCount then
             match compGetElem? args (idx - 1) with
             | some v => .immediate (some v)
             | none => .dead
           else if hasStorageAnnotationComp body idx then .dead
           else liveSymUninitSlot ty) =
        (if Nat.beq idx 0 then liveUninitSlot ty
         else if Nat.ble idx body.argumentCount then
           match Trusted.MirSemantics.getElem? (args.map (SymVal.eval env)) (idx - 1) with
           | some v => .immediate (some v)
           | none => .dead
         else if hasStorageAnnotation body idx then .dead
         else liveUninitSlot ty) := by
      rw [← hasStorageAnnotationComp_eq body idx]
      cases Nat.beq idx 0 with
      | true => exact liveSymUninitSlot_eval env ty
      | false =>
        cases Nat.ble idx body.argumentCount with
        | true =>
          rw [getElem?_symVal_map]
          cases compGetElem? args (idx - 1) <;> rfl
        | false =>
          cases hasStorageAnnotationComp body idx with
          | true => rfl
          | false => exact liveSymUninitSlot_eval env ty
    exact congrArg (fun sl => sl :: initLocalsLoop body (args.map (SymVal.eval env)) (idx + 1) tl) hSlot

/-- Unconditional entry-state alignment between `symEntry` and `initLocalsLoop`.
-/
theorem symEntry_toState (body : Body) (args : List SymVal) (env : SymEnv) :
    (symEntry body args).toState env =
      mkState 0 0 (initLocalsLoop body (args.map (SymVal.eval env)) 0 body.locals) := by
  dsimp only [symEntry, SymState.toState, mkState]
  rw [symInitLocalsLoop_eval]

/-- Lift a single-path `symRun` return into `RunsFrom` (and thus `Executes`,
`SafeFrom`, and `ReturnsFrom`). -/
theorem symRun_runsFrom {body : Body} {out : SymVal} :
    ∀ {fuel : Nat} {s : SymState},
      symRun body fuel s = .ret out →
      ∀ (env : SymEnv), RunsFrom body fuel (s.toState env) (out.eval env)
  | 0, _, h, _ => by cases h
  | fuel + 1, s, h, env => by
    change (match symStep body s with
      | .step st' => symRun body fuel st'
      | .ret v => .ret v
      | .stuck => .stuck) = .ret out at h
    dsimp only [RunsFrom, execState, execOutcomeState, execStepOutcome]
    rw [execStepPred_succ_iff]
    cases hStep : symStep body s with
    | stuck => rw [hStep] at h; cases h
    | ret v =>
      rw [hStep] at h; cases h
      rw [symStep_ret hStep env]
    | step st' =>
      rw [hStep] at h
      rw [symStep_step hStep env]
      exact symRun_runsFrom h env

/-- Lift a single-path `symRun` return into `Executes`. -/
theorem symRun_executes {body : Body} {fuel : Nat} {s : SymState}
    {out : SymVal} (h : symRun body fuel s = .ret out) (env : SymEnv) :
    Executes body (s.toState env) (out.eval env) :=
  run_executes (symRun_runsFrom h env)

/-- Lift a `symRun` from `symEntry` into `Runs`, `Safe`, and `Returns`. -/
theorem symRun_entry {body : Body} {fuel : Nat} {args : List SymVal}
    {out : SymVal} (h : symRun body fuel (symEntry body args) = .ret out)
    (env : SymEnv) :
    Runs body fuel (args.map (SymVal.eval env)) (out.eval env) := by
  have hRuns := symRun_runsFrom h env
  rw [symEntry_toState] at hRuns
  exact hRuns

/-- Derive `Safe`, `Returns`, `SafeFrom`/`ReturnsFrom`/`Behavior` over
`entryProgForBody p defId` directly from `symRun` on `symEntry`. -/
theorem symRun_entry_behavior {p : Program} {defId : DefId} {body : Body}
    {fuel : Nat} {args : List SymVal} {out : SymVal}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (env : SymEnv)
    (hArgs : ValidEntryArgs body (args.map (SymVal.eval env)))
    (hRun : symRun body fuel (symEntry body args) = .ret out)
    (h_nocall : bodyHasAnyCall body = false := by
      first
      | rfl
      | exact bodyHasAnyCall_false_of_basicBlocks
          ‹Trusted.MirAst.Body.basicBlocks _ = _› rfl
      | exact bodyHasAnyCall_false_of_all
          ‹Trusted.MirSemantics.getElem? _ _ = some _› rfl) :
    SafeFrom body (mkState 0 0
        (initLocalsLoop body (args.map (SymVal.eval env)) 0 body.locals)) ∧
      ReturnsFrom body (mkState 0 0
        (initLocalsLoop body (args.map (SymVal.eval env)) 0 body.locals))
        (out.eval env) ∧
      Trusted.MirSemantics.Behavior (entryProgForBody p defId)
        { args := args.map (SymVal.eval env) }
        (.returned ⟨out.eval env, ⟨[]⟩⟩) ∧
      ¬ Diverges (entryProgForBody p defId)
          { args := args.map (SymVal.eval env) } ∧
      SatisfiesPost (entryProgForBody p defId)
        { args := args.map (SymVal.eval env) }
        (fun outcome => outcome = .returned ⟨out.eval env, ⟨[]⟩⟩) := by
  have hRuns := symRun_entry hRun env
  have hSucc := run_initial_success hRuns
  have hExecProg :
      execProg (entryProgForBody p defId) fuel
        { args := args.map (SymVal.eval env) }
        (fun outcome => outcome = .returned ⟨out.eval env, ⟨[]⟩⟩) := by
    unfold execProg
    rw [initState_entryProgForBody hBody hAdm hArgs]
    exact execOutcomeState_entryProg_of_noFault hBody
      (isSingleFrame0_mkState 0 0 _) hRuns h_nocall
  have hAll := spec_and_behavior_of_wp_eq (wpProg_of_execProg hExecProg)
  exact ⟨hSucc.1, hSucc.2, hAll.2.1, hAll.2.2.1, hAll.2.2.2 _ rfl⟩

/-- Truncating a `BitVec k` lifted into `BitVec 128` at an `IntWidth` wide
enough to hold `2^k` is the identity. -/
theorem truncateBitsComp_bitVec_of_lt {k : Nat} {w : IntWidth} (x : BitVec k)
    (hk : Nat.pow 2 k ≤ intWidthModulus w) :
    truncateBitsComp w (BitVec.ofNat 128 x.toNat) = BitVec.ofNat 128 x.toNat := by
  rw [truncateBitsComp_eq]
  refine bv_eq_of_toNat_eq ?_
  rw [toNat_truncateBits, bv_toNat_ofNat]
  have hMod128 : Nat.pow 2 k ≤ Nat.pow 2 128 :=
    Nat.le_trans hk (by cases w <;> decide)
  have hx128 : x.toNat < Nat.pow 2 128 := Nat.lt_of_lt_of_le x.isLt hMod128
  have hxw : x.toNat < intWidthModulus w := Nat.lt_of_lt_of_le x.isLt hk
  rw [nat_mod_eq_of_lt hx128, nat_mod_eq_of_lt hxw]

/-- Discharge `BodyVerified p defId body safetyPre` from a single symbolic
run whose `SymVal` argument template covers every admitted entry argument list
satisfying `safetyPre`. -/
theorem symRun_bodyVerified_pre {p : Program} {defId : DefId} {body : Body}
    {fuel : Nat} {safetyPre : List Val → Prop}
    {argsTemplate : List SymVal} {out : SymVal}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hRun : symRun body fuel (symEntry body argsTemplate) = .ret out)
    (hCover : ∀ args : List Val, ValidEntryArgs body args →
      (body.isUnsafe = true → safetyPre args) →
      ∃ env : SymEnv, argsTemplate.map (SymVal.eval env) = args)
    (h_nocall : bodyHasAnyCall body = false := by
      first
      | rfl
      | exact bodyHasAnyCall_false_of_basicBlocks
          ‹Trusted.MirAst.Body.basicBlocks _ = _› rfl
      | exact bodyHasAnyCall_false_of_all
          ‹Trusted.MirSemantics.getElem? _ _ = some _› rfl) :
    BodyVerified p defId body safetyPre := by
  refine bodyVerified_of_safe hBody hAdm (fun args valid pre => ?_) h_nocall
  let ⟨env, hMap⟩ := hCover args valid pre
  have hSucc := run_initial_success (symRun_entry hRun env)
  rw [hMap] at hSucc
  exact hSucc.1

/-- Discharge `BodyVerified p defId body (fun _ => True)` from a single
symbolic run whose `SymVal` argument template covers every admitted entry
argument list. -/
theorem symRun_bodyVerified {p : Program} {defId : DefId} {body : Body}
    {fuel : Nat} {argsTemplate : List SymVal} {out : SymVal}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hRun : symRun body fuel (symEntry body argsTemplate) = .ret out)
    (hCover : ∀ args : List Val, ValidEntryArgs body args →
      (body.isUnsafe = true → True) →
      ∃ env : SymEnv, argsTemplate.map (SymVal.eval env) = args)
    (h_nocall : bodyHasAnyCall body = false := by
      first
      | rfl
      | exact bodyHasAnyCall_false_of_basicBlocks
          ‹Trusted.MirAst.Body.basicBlocks _ = _› rfl
      | exact bodyHasAnyCall_false_of_all
          ‹Trusted.MirSemantics.getElem? _ _ = some _› rfl) :
    BodyVerified p defId body (fun _ => True) :=
  symRun_bodyVerified_pre hBody hAdm hRun hCover h_nocall

/-! ### Forcing Intermediate States

`symStep` builds its successor lazily: struct updates (`{ s with ... }`),
`Option.map` continuations, and `compSetElem?` results all keep pointing at
the previous state. Neither the elaborator's `whnf` nor `isDefEq` shares work
across those wrappers, so a read of a local at step `n` re-reduces the steps
before it, and an `rfl` check of a `k`-step run grows exponentially in `k`.

`forceSymState s k` case-splits `s` down to its slot constructors in
continuation-passing style and passes `k` the rebuilt state, whose fields are
then the reduced subterms rather than references into earlier states. Each
`force*` function is extensionally the identity (`force*_eq`), so forcing
changes only reduction cost, not meaning. -/

/-- Rebuild `n` from its head constructor before passing it to `k`. -/
@[expose] def forceNatHead {α : Type} (n : Nat) (k : Nat → α) : α :=
  @Nat.casesOn (fun _ => α) n (k 0) (fun m => k (Nat.succ m))

theorem forceNatHead_eq {α : Type} (n : Nat) (k : Nat → α) :
    forceNatHead n k = k n := by
  cases n <;> rfl

/-- Rebuild `o` from its head constructor before passing it to `k`. -/
@[expose] def forceOptionHead {β α : Type} (o : Option β)
    (k : Option β → α) : α :=
  match o with
  | none => k none
  | some x => k (some x)

theorem forceOptionHead_eq {β α : Type} (o : Option β) (k : Option β → α) :
    forceOptionHead o k = k o := by
  cases o <;> rfl

/-- Rebuild the spine of `xs`, forcing each element with `fe`, before passing
it to `k`. -/
@[expose] def forceListWith {β α : Type}
    (fe : β → (β → List β → α) → List β → α) (xs : List β)
    (k : List β → α) : α :=
  List.foldr
    (fun (x : β) (ih : (List β → α) → α) (k : List β → α) =>
      ih fun tl => fe x (fun x' tl' => k (x' :: tl')) tl)
    (fun k => k []) xs k

theorem forceListWith_eq {β α : Type}
    {fe : β → (β → List β → α) → List β → α}
    (hfe : ∀ x c tl, fe x c tl = c x tl) :
    ∀ (xs : List β) (k : List β → α), forceListWith fe xs k = k xs
  | [], _ => rfl
  | x :: xs, k => by
    change forceListWith fe xs
        (fun tl => fe x (fun x' tl' => k (x' :: tl')) tl) = k (x :: xs)
    exact (forceListWith_eq hfe xs _).trans (hfe x _ xs)

/-- Rebuild `v` from its head constructor. -/
@[expose] def forceSymVal {α : Type} (v : SymVal) (k : SymVal → α) : α :=
  match v with
  | .conc c => k (.conc c)
  | .scalar x => k (.scalar x)
  | .bool b => k (.bool b)
  | .pair a b => k (.pair a b)

theorem forceSymVal_eq {α : Type} (v : SymVal) (k : SymVal → α) :
    forceSymVal v k = k v := by
  cases v <;> rfl

/-- Rebuild a slot, including the head of its value, as a list element. -/
@[expose] def forceSymSlot {α : Type} (sl : SymSlot)
    (k : SymSlot → List SymSlot → α) (tl : List SymSlot) : α :=
  match sl with
  | .dead => k .dead tl
  | .immediate none => k (.immediate none) tl
  | .immediate (some v) => forceSymVal v fun v' => k (.immediate (some v')) tl

theorem forceSymSlot_eq {α : Type} (sl : SymSlot)
    (k : SymSlot → List SymSlot → α) (tl : List SymSlot) :
    forceSymSlot sl k tl = k sl tl := by
  cases sl with
  | dead => rfl
  | immediate o =>
    cases o with
    | none => rfl
    | some v => exact forceSymVal_eq v (fun v' => k (.immediate (some v')) tl)

/-- Rebuild a state's block, statement index, and slots. -/
@[expose] def forceSymState {α : Type} (s : SymState) (k : SymState → α) : α :=
  match s with
  | ⟨b, i, ls⟩ =>
    forceNatHead b fun b' => forceNatHead i fun i' =>
      forceListWith forceSymSlot ls fun ls' => k ⟨b', i', ls'⟩

theorem forceSymState_eq {α : Type} (s : SymState) (k : SymState → α) :
    forceSymState s k = k s := by
  cases s with
  | mk b i ls =>
    change forceNatHead b (fun b' => forceNatHead i fun i' =>
      forceListWith forceSymSlot ls fun ls' => k ⟨b', i', ls'⟩) = _
    exact (forceNatHead_eq b _).trans ((forceNatHead_eq i _).trans
      (forceListWith_eq forceSymSlot_eq ls _))

/-! ### Bounded Single-Path Runs

Elaborating `symRun body fuel s = .ret out := rfl` reduces the whole run in
one term without sharing intermediate states, so its cost grows exponentially
in the number of steps. `symRunSteps` instead forces every intermediate state
(`forceSymState`) through the discriminant of a `match`, so `whnf` reduces the
run in one pass and a single `rfl` covers runs of dozens of steps under the
default `maxHeartbeats` (`symExec_parityEven_oneShot_canary`). Because it
stops after at most `k` steps and reports the state it reached, longer runs
can still be checked in `rfl` chunks against explicit checkpoint states and
composed with `symRunSteps_add`.
-/

/-- Run at most `k` single-path symbolic steps (`@Nat.rec`, `0`
`._unsafe_rec`). Returns `.step s'` for the state reached after exactly `k`
steps if the body has neither returned nor become stuck by then. Each
intermediate state is forced (`forceSymState`) in the discriminant of a
`match` (see the section comment above). -/
@[expose] noncomputable def symRunSteps (body : Body) (k : Nat) (s : SymState) :
    SymRes :=
  @Nat.rec (fun _ => SymState → SymRes)
    (fun st => .step st)
    (fun _ ih st =>
      match symStep body st with
      | .step st' =>
        match forceSymState st' some with
        | some st'' => ih st''
        | none => .stuck
      | .ret v => .ret v
      | .stuck => .stuck)
    k s

theorem symRunSteps_zero (body : Body) (s : SymState) :
    symRunSteps body 0 s = .step s := rfl

theorem symRunSteps_succ (body : Body) (k : Nat) (s : SymState) :
    symRunSteps body (k + 1) s =
      match symStep body s with
      | .step s' => symRunSteps body k s'
      | .ret v => .ret v
      | .stuck => .stuck := by
  change (match symStep body s with
    | .step s' =>
      match forceSymState s' some with
      | some s'' => symRunSteps body k s''
      | none => .stuck
    | .ret v => .ret v
    | .stuck => .stuck) = _
  cases symStep body s with
  | step s' =>
    exact congrArg (fun o => match o with
      | some s'' => symRunSteps body k s''
      | none => .stuck) (forceSymState_eq s' some)
  | ret v => rfl
  | stuck => rfl

/-- Running `m + n` steps runs `m` steps, then `n` more from the reached state
unless the first `m` steps already returned or became stuck. -/
theorem symRunSteps_add (body : Body) :
    ∀ (m n : Nat) (s : SymState),
      symRunSteps body (m + n) s =
        match symRunSteps body m s with
        | .step s' => symRunSteps body n s'
        | .ret v => .ret v
        | .stuck => .stuck
  | 0, n, s => by rw [Nat.zero_add]; rfl
  | m + 1, n, s => by
    rw [Nat.succ_add, symRunSteps_succ, symRunSteps_succ]
    cases symStep body s with
    | step s' => exact symRunSteps_add body m n s'
    | ret v => rfl
    | stuck => rfl

/-- A chunked run that returns within `k` steps is a `symRun` with fuel `k`. -/
theorem symRunSteps_ret_symRun {body : Body} {v : SymVal} :
    ∀ {k : Nat} {s : SymState},
      symRunSteps body k s = .ret v → symRun body k s = .ret v
  | 0, _, h => by cases h
  | k + 1, s, h => by
    rw [symRunSteps_succ] at h
    change (match symStep body s with
      | .step st' => symRun body k st'
      | .ret v => .ret v
      | .stuck => .stuck) = .ret v
    cases hStep : symStep body s with
    | step s' => rw [hStep] at h; exact symRunSteps_ret_symRun h
    | ret w => rw [hStep] at h; exact h
    | stuck => rw [hStep] at h; cases h

/-- Prefix a concrete `RunsFrom` continuation with `k` symbolic steps. -/
theorem symRunSteps_step_runsFrom {body : Body} :
    ∀ {k : Nat} {s s' : SymState},
      symRunSteps body k s = .step s' →
      ∀ {n : Nat} {out : Val} (env : SymEnv),
        RunsFrom body n (s'.toState env) out →
        RunsFrom body (k + n) (s.toState env) out
  | 0, s, s', h, n, out, env, hRest => by
    cases h
    rw [Nat.zero_add]
    exact hRest
  | k + 1, s, s', h, n, out, env, hRest => by
    rw [symRunSteps_succ] at h
    rw [Nat.succ_add]
    dsimp only [RunsFrom, execState, execOutcomeState, execStepOutcome]
    rw [execStepPred_succ_iff]
    cases hStep : symStep body s with
    | step st' =>
      rw [hStep] at h
      rw [symStep_step hStep env]
      exact symRunSteps_step_runsFrom h env hRest
    | ret v => rw [hStep] at h; cases h
    | stuck => rw [hStep] at h; cases h

/-- Lift a chunked run that returns within `k` steps into `RunsFrom`. -/
theorem symRunSteps_ret_runsFrom {body : Body} {k : Nat} {s : SymState}
    {out : SymVal} (h : symRunSteps body k s = .ret out) (env : SymEnv) :
    RunsFrom body k (s.toState env) (out.eval env) :=
  symRun_runsFrom (symRunSteps_ret_symRun h) env

/-- `symRun_entry_behavior` for a chunked run from `symEntry`. -/
theorem symRunSteps_entry_behavior {p : Program} {defId : DefId} {body : Body}
    {k : Nat} {args : List SymVal} {out : SymVal}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (env : SymEnv)
    (hArgs : ValidEntryArgs body (args.map (SymVal.eval env)))
    (hRun : symRunSteps body k (symEntry body args) = .ret out)
    (h_nocall : bodyHasAnyCall body = false := by
      first
      | rfl
      | exact bodyHasAnyCall_false_of_basicBlocks
          ‹Trusted.MirAst.Body.basicBlocks _ = _› rfl
      | exact bodyHasAnyCall_false_of_all
          ‹Trusted.MirSemantics.getElem? _ _ = some _› rfl) :
    SafeFrom body (mkState 0 0
        (initLocalsLoop body (args.map (SymVal.eval env)) 0 body.locals)) ∧
      ReturnsFrom body (mkState 0 0
        (initLocalsLoop body (args.map (SymVal.eval env)) 0 body.locals))
        (out.eval env) ∧
      Trusted.MirSemantics.Behavior (entryProgForBody p defId)
        { args := args.map (SymVal.eval env) }
        (.returned ⟨out.eval env, ⟨[]⟩⟩) ∧
      ¬ Diverges (entryProgForBody p defId)
          { args := args.map (SymVal.eval env) } ∧
      SatisfiesPost (entryProgForBody p defId)
        { args := args.map (SymVal.eval env) }
        (fun outcome => outcome = .returned ⟨out.eval env, ⟨[]⟩⟩) :=
  symRun_entry_behavior hBody hAdm env hArgs (symRunSteps_ret_symRun hRun)
    h_nocall

/-! ## Part IV: Branched Symbolic Execution with `BvLin` Dead-Branch Pruning -/

/-- Check whether a `SymBool` condition simplifies to `.lit false` (including
`BvLin` contradiction refutation). -/
@[expose] noncomputable def symPathUnsat (pc : SymBool) : Bool :=
  match pc.simplify with
  | .lit false => true
  | _ => false

theorem symPathUnsat_sound {pc : SymBool} (hWf : pc.wf = true)
    (hUnsat : symPathUnsat pc = true) (env : SymEnv) :
    pc.eval env = false := by
  unfold symPathUnsat at hUnsat
  cases hS : pc.simplify with
  | lit b =>
    cases b with
    | true => rw [hS] at hUnsat; cases hUnsat
    | false =>
      rw [← symBool_simplify_eval env pc hWf, hS]
      rfl
  | var _ | not _ | bin _ _ _ | cmp _ _ _ =>
    rw [hS] at hUnsat; cases hUnsat

/-- Conjoin path condition `pc` with `c` and simplify. -/
@[expose] noncomputable def symAndCond (pc c : SymBool) : SymBool :=
  (SymBool.bin .bitAnd pc c).simplify

theorem symAndCond_wf {pc c : SymBool} (hp : pc.wf = true) (hc : c.wf = true) :
    (symAndCond pc c).wf = true := by
  refine symBool_simplify_wf (.bin .bitAnd pc c) ?_
  dsimp only [SymBool.wf]
  rw [hp, hc]
  rfl

theorem symAndCond_eval (pc c : SymBool) (hp : pc.wf = true) (hc : c.wf = true)
    (env : SymEnv) :
    (symAndCond pc c).eval env = (pc.eval env && c.eval env) := by
  have hWf : (SymBool.bin .bitAnd pc c).wf = true := by
    dsimp only [SymBool.wf]
    rw [hp, hc]
    rfl
  exact symBool_simplify_eval env (.bin .bitAnd pc c) hWf

private theorem evalSwitchBranches_cons_eq (w : IntWidth) (discrBits : BitVec 128)
    (caseBits : BitVec 128) (target otherwise : BasicBlockId)
    (rest : List (BitVec 128 × BasicBlockId))
    (hCase : truncateBits w caseBits = caseBits) :
    evalSwitchBranches w discrBits otherwise ((caseBits, target) :: rest) =
      if truncateBits w discrBits == caseBits then .ok target
      else evalSwitchBranches w discrBits otherwise rest := by
  change (if truncateBits w caseBits != caseBits then Except.error FaultKind.unsupported
      else if truncateBits w discrBits == truncateBits w caseBits then Except.ok target
      else evalSwitchBranches w discrBits otherwise rest) = _
  rw [hCase]
  have hBne : (caseBits != caseBits) = false := bne_self_eq_false caseBits
  rw [hBne]
  rfl

private theorem evalBoolSwitchBranches_cons_eq (discr : Bool)
    (caseBits : BitVec 128) (target otherwise : BasicBlockId)
    (rest : List (BitVec 128 × BasicBlockId)) (caseBool : Bool)
    (hLit : evalConstLit .bool (.scalar caseBits) = .ok (.bool caseBool)) :
    evalBoolSwitchBranches discr otherwise ((caseBits, target) :: rest) =
      if discr == caseBool then .ok target
      else evalBoolSwitchBranches discr otherwise rest := by
  change (match (evalConstLit .bool (.scalar caseBits) : Except FaultKind Val) with
      | Except.ok (Val.bool false) =>
        if !discr then Except.ok target
        else evalBoolSwitchBranches discr otherwise rest
      | Except.ok (Val.bool true) =>
        if discr then Except.ok target
        else evalBoolSwitchBranches discr otherwise rest
      | Except.error k => Except.error k
      | Except.ok _ => Except.error FaultKind.unsupported) = _
  rw [hLit]
  cases caseBool <;> cases discr <;> rfl

/-- Outcome of one branched symbolic step. -/
inductive SymBranchStep where
  | done (pc : SymBool) (val : SymVal)
  | next (branches : List (SymBool × SymState))
  | stuck

/-- Symbolic branch expansion for `.bool` `switchInt` targets. -/
@[expose] noncomputable def symBoolBranches (pc : SymBool) (b : SymBool)
    (slots : List SymSlot) (otherwise : BasicBlockId) :
    List (BitVec 128 × BasicBlockId) → Option (List (SymBool × SymState))
  | [] =>
    if symPathUnsat pc then some []
    else some [(pc, { block := otherwise, stmt := 0, slots := slots })]
  | (caseBits, target) :: rest =>
    match evalConstLitComp .bool (.scalar caseBits) with
    | .ok (.bool caseBool) =>
      let eqCond : SymBool := if caseBool then b else .not b
      let neCond : SymBool := if caseBool then .not b else b
      let pcYes := symAndCond pc eqCond
      let pcNo := symAndCond pc neCond
      match symBoolBranches pcNo b slots otherwise rest with
      | none => none
      | some restBs =>
        if symPathUnsat pcYes then some restBs
        else some ((pcYes, { block := target, stmt := 0, slots := slots }) :: restBs)
    | _ => none

/-- Symbolic branch expansion for `.scalar` `switchInt` targets. -/
@[expose] noncomputable def symScalarBranches (pc : SymBool) (sc : SymScalar)
    (slots : List SymSlot) (otherwise : BasicBlockId) :
    List (BitVec 128 × BasicBlockId) → Option (List (SymBool × SymState))
  | [] =>
    if symPathUnsat pc then some []
    else some [(pc, { block := otherwise, stmt := 0, slots := slots })]
  | (caseBits, target) :: rest =>
    if !bv128BeqComp (truncateBitsComp sc.width caseBits) caseBits then none
    else
      let caseLit : SymScalar := .lit ⟨sc.width, sc.signed, caseBits⟩
      let eqCond : SymBool := .cmp .eq sc caseLit
      let neCond : SymBool := .cmp .ne sc caseLit
      let pcYes := symAndCond pc eqCond
      let pcNo := symAndCond pc neCond
      match symScalarBranches pcNo sc slots otherwise rest with
      | none => none
      | some restBs =>
        if symPathUnsat pcYes then some restBs
        else some ((pcYes, { block := target, stmt := 0, slots := slots }) :: restBs)

private theorem symBoolBranches_wf {b : SymBool} (hb : b.wf = true)
    (slots : List SymSlot) (otherwise : BasicBlockId) :
    ∀ (branches : List (BitVec 128 × BasicBlockId)) (pc : SymBool)
      (out : List (SymBool × SymState)),
      pc.wf = true →
      symBoolBranches pc b slots otherwise branches = some out →
      ∀ p, p ∈ out → p.1.wf = true
  | [], pc, out, hPc, h, p, hp => by
    dsimp only [symBoolBranches] at h
    cases hu : symPathUnsat pc with
    | true => rw [hu] at h; cases h; cases hp
    | false =>
      rw [hu] at h; cases h
      cases hp with
      | head _ => exact hPc
      | tail _ hT => cases hT
  | (caseBits, target) :: rest, pc, out, hPc, h, p, hp => by
    dsimp only [symBoolBranches] at h
    cases hLit : evalConstLitComp .bool (.scalar caseBits) with
    | error _ => rw [hLit] at h; cases h
    | ok v =>
      cases v with
      | ptr _ | slicePtr _ _ | scalar _ | char _ | ordering _ | unit
      | enumVal _ _ | tuple _ | array _ | bytes _ | rangeTo _ | rangeFrom _
      | optionVal _ | range _ _ | boxPtr _ _ | vec _ _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
        rw [hLit] at h; cases h
      | bool caseBool =>
        rw [hLit] at h
        dsimp only at h
        have hEqWf : (if caseBool then b else SymBool.not b).wf = true := by
          cases caseBool <;> exact hb
        have hNeWf : (if caseBool then SymBool.not b else b).wf = true := by
          cases caseBool <;> exact hb
        have hYesWf := symAndCond_wf hPc hEqWf
        have hNoWf := symAndCond_wf hPc hNeWf
        cases hRest : symBoolBranches (symAndCond pc
            (if caseBool then SymBool.not b else b)) b slots otherwise rest with
        | none => rw [hRest] at h; cases h
        | some restBs =>
          rw [hRest] at h
          dsimp only at h
          cases hu : symPathUnsat (symAndCond pc
              (if caseBool then b else SymBool.not b)) with
          | true =>
            rw [hu] at h; cases h
            exact symBoolBranches_wf hb slots otherwise rest _ _ hNoWf hRest p hp
          | false =>
            rw [hu] at h; cases h
            cases hp with
            | head _ => exact hYesWf
            | tail _ hT =>
              exact symBoolBranches_wf hb slots otherwise rest _ _ hNoWf hRest p hT

private theorem symBoolBranches_sound {b : SymBool} (hb : b.wf = true)
    (slots : List SymSlot) (otherwise : BasicBlockId) :
    ∀ (branches : List (BitVec 128 × BasicBlockId)) (pc : SymBool)
      (out : List (SymBool × SymState)) (env : SymEnv),
      pc.wf = true → pc.eval env = true →
      symBoolBranches pc b slots otherwise branches = some out →
      ∃ t : BasicBlockId,
        evalBoolSwitchBranches (b.eval env) otherwise branches = .ok t ∧
        ∃ p, p ∈ out ∧ p.1.eval env = true ∧
          p.2 = { block := t, stmt := 0, slots := slots }
  | [], pc, out, env, hPc, hPcEv, h => by
    dsimp only [symBoolBranches] at h
    cases hu : symPathUnsat pc with
    | true =>
      have hFalse := symPathUnsat_sound hPc hu env
      rw [hFalse] at hPcEv
      cases hPcEv
    | false =>
      rw [hu] at h; cases h
      refine ⟨otherwise, rfl, (pc, { block := otherwise, stmt := 0, slots := slots }), ?_, hPcEv, rfl⟩
      exact List.Mem.head _
  | (caseBits, target) :: rest, pc, out, env, hPc, hPcEv, h => by
    dsimp only [symBoolBranches] at h
    cases hLit : evalConstLitComp .bool (.scalar caseBits) with
    | error _ => rw [hLit] at h; cases h
    | ok v =>
      cases v with
      | ptr _ | slicePtr _ _ | scalar _ | char _ | ordering _ | unit
      | enumVal _ _ | tuple _ | array _ | bytes _ | rangeTo _ | rangeFrom _
      | optionVal _ | range _ _ | boxPtr _ _ | vec _ _ _ | adtVal _ _ | dynPtr _ _ | dynMeta _ =>
        rw [hLit] at h; cases h
      | bool caseBool =>
        rw [hLit] at h
        dsimp only at h
        rw [evalConstLitComp_eq] at hLit
        have hEqWf : (if caseBool then b else SymBool.not b).wf = true := by
          cases caseBool <;> exact hb
        have hNeWf : (if caseBool then SymBool.not b else b).wf = true := by
          cases caseBool <;> exact hb
        have hYesWf := symAndCond_wf hPc hEqWf
        have hNoWf := symAndCond_wf hPc hNeWf
        cases hRest : symBoolBranches (symAndCond pc
            (if caseBool then SymBool.not b else b)) b slots otherwise rest with
        | none => rw [hRest] at h; cases h
        | some restBs =>
          rw [hRest] at h
          dsimp only at h
          cases hMatch : (b.eval env == caseBool) with
          | true =>
            have hYesEv : (symAndCond pc
                (if caseBool then b else SymBool.not b)).eval env = true := by
              rw [symAndCond_eval _ _ hPc hEqWf env, hPcEv]
              cases caseBool <;>
                (first | rw [sym_ite_bool_true] | rw [sym_ite_bool_false]) <;>
                cases hBEv : b.eval env <;>
                (first
                 | rfl
                 | (dsimp only [SymBool.eval]; rw [hBEv]; rfl)
                 | (rw [hBEv] at hMatch; cases hMatch))
            have hNotUnsat : symPathUnsat (symAndCond pc
                (if caseBool then b else SymBool.not b)) = false := by
              cases hu : symPathUnsat (symAndCond pc
                  (if caseBool then b else SymBool.not b)) with
              | false => rfl
              | true =>
                have hF := symPathUnsat_sound hYesWf hu env
                rw [hF] at hYesEv; cases hYesEv
            rw [hNotUnsat] at h; cases h
            refine ⟨target, ?_, (symAndCond pc (if caseBool then b else SymBool.not b),
                { block := target, stmt := 0, slots := slots }), ?_, hYesEv, rfl⟩
            · rw [evalBoolSwitchBranches_cons_eq _ _ _ _ _ caseBool hLit, hMatch]
              rfl
            · exact List.Mem.head _
          | false =>
            have hNoEv : (symAndCond pc
                (if caseBool then SymBool.not b else b)).eval env = true := by
              rw [symAndCond_eval _ _ hPc hNeWf env, hPcEv]
              cases caseBool <;>
                (first | rw [sym_ite_bool_true] | rw [sym_ite_bool_false]) <;>
                cases hBEv : b.eval env <;>
                (first
                 | rfl
                 | (dsimp only [SymBool.eval]; rw [hBEv]; rfl)
                 | (rw [hBEv] at hMatch; cases hMatch))
            let ⟨t, hSw, p, hpMem, hpEv, hpSt⟩ :=
              symBoolBranches_sound hb slots otherwise rest _ restBs env hNoWf hNoEv hRest
            refine ⟨t, ?_, p, ?_, hpEv, hpSt⟩
            · rw [evalBoolSwitchBranches_cons_eq _ _ _ _ _ caseBool hLit, hMatch]
              exact hSw
            · cases hu : symPathUnsat (symAndCond pc
                  (if caseBool then b else SymBool.not b)) with
              | true => rw [hu] at h; cases h; exact hpMem
              | false => rw [hu] at h; cases h; exact List.Mem.tail _ hpMem

private theorem symScalarBranches_wf {sc : SymScalar} (hsc : sc.wf = true)
    (slots : List SymSlot) (otherwise : BasicBlockId) :
    ∀ (branches : List (BitVec 128 × BasicBlockId)) (pc : SymBool)
      (out : List (SymBool × SymState)),
      pc.wf = true →
      symScalarBranches pc sc slots otherwise branches = some out →
      ∀ p, p ∈ out → p.1.wf = true
  | [], pc, out, hPc, h, p, hp => by
    dsimp only [symScalarBranches] at h
    cases hu : symPathUnsat pc with
    | true => rw [hu] at h; cases h; cases hp
    | false =>
      rw [hu] at h; cases h
      cases hp with
      | head _ => exact hPc
      | tail _ hT => cases hT
  | (caseBits, target) :: rest, pc, out, hPc, h, p, hp => by
    dsimp only [symScalarBranches] at h
    cases hCb : bv128BeqComp (truncateBitsComp sc.width caseBits) caseBits with
    | false => rw [hCb] at h; cases h
    | true =>
      rw [hCb] at h
      have hLitWf : (SymScalar.lit ⟨sc.width, sc.signed, caseBits⟩).wf = true := hCb
      have hCondWf : (SymBool.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩)).wf = true := by
        dsimp only [SymBool.wf]
        rw [hsc, hLitWf, intWidthBeqComp_eq, boolBeqComp_eq]
        cases sc.width <;> cases sc.signed <;> rfl
      have hNeCondWf : (SymBool.cmp .ne sc (.lit ⟨sc.width, sc.signed, caseBits⟩)).wf = true := by
        dsimp only [SymBool.wf]
        rw [hsc, hLitWf, intWidthBeqComp_eq, boolBeqComp_eq]
        cases sc.width <;> cases sc.signed <;> rfl
      have hYesWf := symAndCond_wf hPc hCondWf
      have hNoWf := symAndCond_wf hPc hNeCondWf
      cases hRest : symScalarBranches (symAndCond pc
          (.cmp .ne sc (.lit ⟨sc.width, sc.signed, caseBits⟩)))
          sc slots otherwise rest with
      | none => rw [hRest] at h; cases h
      | some restBs =>
        rw [hRest] at h
        dsimp only at h
        cases hu : symPathUnsat (symAndCond pc
            (.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩))) with
        | true =>
          rw [hu] at h; cases h
          exact symScalarBranches_wf hsc slots otherwise rest _ _ hNoWf hRest p hp
        | false =>
          rw [hu] at h; cases h
          cases hp with
          | head _ => exact hYesWf
          | tail _ hT =>
            exact symScalarBranches_wf hsc slots otherwise rest _ _ hNoWf hRest p hT

private theorem scalarVal_decode_eq_iff (w : IntWidth) (s : Bool)
    (l r : ScalarVal) (hlW : l.width = w) (hrW : r.width = w)
    (hlS : l.signed = s) (hrS : r.signed = s)
    (hlWf : ScalarVal.wf l = true) (hrWf : ScalarVal.wf r = true) :
    (decodeScalar l == decodeScalar r) = (truncateBits w l.bits == r.bits) := by
  have hTrR : truncateBits w r.bits = r.bits := by
    rw [← hrW]
    exact beq_iff_eq.mp hrWf
  have hTrL : truncateBits w l.bits = l.bits := by
    rw [← hlW]
    exact beq_iff_eq.mp hlWf
  cases hEqBits : l.bits == r.bits with
  | true =>
    have hB : l.bits = r.bits := beq_iff_eq.mp hEqBits
    have hLR : l = r := by
      cases l; cases r
      dsimp only at hlW hrW hlS hrS hB
      subst hlW; subst hrW; subst hlS; subst hrS; subst hB
      rfl
    rw [hLR, int_beq_self_eq_true, hTrR, beq_self_eq_true]
  | false =>
    rw [hTrL, hEqBits]
    cases hDec : decodeScalar l == decodeScalar r with
    | false => rfl
    | true =>
      have hDecEq := int_beq_iff_eq.mp hDec
      have hDl := bvOfInt_decodeScalar l
      have hDr := bvOfInt_decodeScalar r
      rw [hlW] at hDl
      rw [hrW] at hDr
      have hBvEq : BitVec.ofNat w.bitWidth l.bits.toNat =
          BitVec.ofNat w.bitWidth r.bits.toNat := by
        rw [← hDl, ← hDr, hDecEq]
      have hLReq := scalarVal_bits_eq_of_bvOfNat_eq hlW hrW (hlS.trans hrS.symm)
        hlWf hrWf hBvEq
      have hBitsEq : l.bits = r.bits := congrArg ScalarVal.bits hLReq
      rw [hBitsEq, beq_self_eq_true] at hEqBits
      cases hEqBits

private theorem symScalarBranches_sound {sc : SymScalar} (hsc : sc.wf = true)
    (slots : List SymSlot) (otherwise : BasicBlockId) :
    ∀ (branches : List (BitVec 128 × BasicBlockId)) (pc : SymBool)
      (out : List (SymBool × SymState)) (env : SymEnv),
      pc.wf = true → pc.eval env = true →
      symScalarBranches pc sc slots otherwise branches = some out →
      ∃ t : BasicBlockId,
        evalSwitchBranches (sc.eval env).width (sc.eval env).bits otherwise branches =
          .ok t ∧
        ∃ p, p ∈ out ∧ p.1.eval env = true ∧
          p.2 = { block := t, stmt := 0, slots := slots }
  | [], pc, out, env, hPc, hPcEv, h => by
    dsimp only [symScalarBranches] at h
    cases hu : symPathUnsat pc with
    | true =>
      have hF := symPathUnsat_sound hPc hu env
      rw [hF] at hPcEv; cases hPcEv
    | false =>
      rw [hu] at h; cases h
      refine ⟨otherwise, rfl, (pc, { block := otherwise, stmt := 0, slots := slots }),
        List.Mem.head _, hPcEv, rfl⟩
  | (caseBits, target) :: rest, pc, out, env, hPc, hPcEv, h => by
    dsimp only [symScalarBranches] at h
    cases hCb : bv128BeqComp (truncateBitsComp sc.width caseBits) caseBits with
    | false => rw [hCb] at h; cases h
    | true =>
      rw [hCb] at h
      have hLitWf : (SymScalar.lit ⟨sc.width, sc.signed, caseBits⟩).wf = true := hCb
      have hTrCase : truncateBits sc.width caseBits = caseBits := by
        rw [bv128BeqComp_eq_beq, truncateBitsComp_eq] at hCb
        exact beq_iff_eq.mp hCb
      have hCaseWf : ScalarVal.wf ⟨sc.width, sc.signed, caseBits⟩ = true :=
        beq_iff_eq.mpr hTrCase
      have hM := symScalar_eval_meta env sc hsc
      have hCondWf : (SymBool.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩)).wf = true := by
        dsimp only [SymBool.wf]
        rw [hsc, hLitWf, intWidthBeqComp_eq, boolBeqComp_eq]
        cases sc.width <;> cases sc.signed <;> rfl
      have hNeCondWf : (SymBool.cmp .ne sc (.lit ⟨sc.width, sc.signed, caseBits⟩)).wf = true := by
        dsimp only [SymBool.wf]
        rw [hsc, hLitWf, intWidthBeqComp_eq, boolBeqComp_eq]
        cases sc.width <;> cases sc.signed <;> rfl
      have hYesWf := symAndCond_wf hPc hCondWf
      have hNoWf := symAndCond_wf hPc hNeCondWf
      have hCmpEq :
          (SymBool.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩)).eval env =
            (truncateBits sc.width (sc.eval env).bits == caseBits) := by
        dsimp only [SymBool.eval]
        rw [evalBinOpComp_eq,
          evalBinOp_cmp_eq_ne .eq (Or.inl rfl) (sc.eval env)
            ((SymScalar.lit ⟨sc.width, sc.signed, caseBits⟩).eval env) hM.1 hM.2.1]
        dsimp only
        rw [symScalar_lit_eval hLitWf]
        exact scalarVal_decode_eq_iff sc.width sc.signed _ _ hM.1 rfl
          hM.2.1 rfl hM.2.2 hCaseWf
      have hCmpNe :
          (SymBool.cmp .ne sc (.lit ⟨sc.width, sc.signed, caseBits⟩)).eval env =
            !(truncateBits sc.width (sc.eval env).bits == caseBits) := by
        dsimp only [SymBool.eval]
        rw [evalBinOpComp_eq,
          evalBinOp_cmp_eq_ne .ne (Or.inr rfl) (sc.eval env)
            ((SymScalar.lit ⟨sc.width, sc.signed, caseBits⟩).eval env) hM.1 hM.2.1]
        dsimp only
        rw [symScalar_lit_eval hLitWf]
        change (decodeScalar (sc.eval env) != decodeScalar ⟨sc.width, sc.signed, caseBits⟩) = _
        have hEq := scalarVal_decode_eq_iff sc.width sc.signed _ _ hM.1 rfl
          hM.2.1 rfl hM.2.2 hCaseWf
        exact congrArg not hEq
      cases hRest : symScalarBranches (symAndCond pc
          (.cmp .ne sc (.lit ⟨sc.width, sc.signed, caseBits⟩)))
          sc slots otherwise rest with
      | none => rw [hRest] at h; cases h
      | some restBs =>
        rw [hRest] at h
        dsimp only at h
        cases hArm : truncateBits (sc.eval env).width (sc.eval env).bits == caseBits with
        | true =>
          have hArmSc :
              (truncateBits sc.width (sc.eval env).bits == caseBits) = true := by
            rw [← hM.1]; exact hArm
          have hYesEv : (symAndCond pc
              (.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩))).eval env = true := by
            rw [symAndCond_eval _ _ hPc hCondWf env, hPcEv, hCmpEq, hArmSc]
            rfl
          have hNotUnsat : symPathUnsat (symAndCond pc
              (.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩))) = false := by
            cases hu : symPathUnsat (symAndCond pc
                (.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩))) with
            | false => rfl
            | true =>
              have hF := symPathUnsat_sound hYesWf hu env
              rw [hF] at hYesEv; cases hYesEv
          rw [hNotUnsat] at h; cases h
          have hSwCase : truncateBits (sc.eval env).width caseBits = caseBits := by
            rw [hM.1]; exact hTrCase
          refine ⟨target, ?_, (symAndCond pc (.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩)),
              { block := target, stmt := 0, slots := slots }), List.Mem.head _, hYesEv, rfl⟩
          rw [evalSwitchBranches_cons_eq _ _ _ _ _ _ hSwCase, hArm]
          rfl
        | false =>
          have hArmSc :
              (truncateBits sc.width (sc.eval env).bits == caseBits) = false := by
            rw [← hM.1]; exact hArm
          have hNoEv : (symAndCond pc
              (.cmp .ne sc (.lit ⟨sc.width, sc.signed, caseBits⟩))).eval env = true := by
            rw [symAndCond_eval _ _ hPc hNeCondWf env, hPcEv, hCmpNe, hArmSc]
            rfl
          let ⟨t, hSw, p, hpMem, hpEv, hpSt⟩ :=
            symScalarBranches_sound hsc slots otherwise rest _ restBs env hNoWf hNoEv hRest
          have hSwCase : truncateBits (sc.eval env).width caseBits = caseBits := by
            rw [hM.1]; exact hTrCase
          refine ⟨t, ?_, p, ?_, hpEv, hpSt⟩
          · rw [evalSwitchBranches_cons_eq _ _ _ _ _ _ hSwCase, hArm]
            exact hSw
          · cases hu : symPathUnsat (symAndCond pc
                (.cmp .eq sc (.lit ⟨sc.width, sc.signed, caseBits⟩))) with
            | true => rw [hu] at h; cases h; exact hpMem
            | false => rw [hu] at h; cases h; exact List.Mem.tail _ hpMem

/-- Single-step branched symbolic execution. -/
@[expose] noncomputable def symStepBranched (body : Body) (pc : SymBool) (s : SymState) :
    SymBranchStep :=
  if symPathUnsat pc then .next []
  else
    match compGetElem? body.basicBlocks s.block with
    | none => .stuck
    | some bb =>
      match compGetElem? bb.statements s.stmt with
      | some stmt =>
        match symStatement body s stmt with
        | some s' => .next [(pc, s')]
        | none => .stuck
      | none =>
        if !Nat.beq s.stmt bb.statements.length then .stuck
        else
          match bb.terminator with
          | .switchInt discr targets =>
            match symPrim body.locals s.slots discr with
            | some (.bool b, ls) =>
              if b.wf then
                match symBoolBranches pc b ls targets.otherwise targets.branches with
                | some bs => .next bs
                | none => .stuck
              else .stuck
            | some (.scalar sc, ls) =>
              if sc.wf then
                match symScalarBranches pc sc ls targets.otherwise targets.branches with
                | some bs => .next bs
                | none => .stuck
              else .stuck
            | _ =>
              match symTerminator body bb s with
              | .step s' => .next [(pc, s')]
              | .ret v => .done pc v
              | .stuck => .stuck
          | _ =>
            match symTerminator body bb s with
            | .step s' => .next [(pc, s')]
            | .ret v => .done pc v
            | .stuck => .stuck

theorem symStepBranched_wf {body : Body} {pc : SymBool} {s : SymState}
    {bs : List (SymBool × SymState)} (hPc : pc.wf = true)
    (h : symStepBranched body pc s = .next bs) :
    (∀ p, p ∈ bs → p.1.wf = true) := by
  unfold symStepBranched at h
  cases hu : symPathUnsat pc with
  | true =>
    rw [hu] at h; cases h
    intro p hp; cases hp
  | false =>
    rw [hu, ite_prop_false (by decide)] at h
    cases hb : compGetElem? body.basicBlocks s.block with
    | none => rw [hb] at h; cases h
    | some bb =>
      rw [hb] at h
      dsimp only at h
      cases hSt : compGetElem? bb.statements s.stmt with
      | some stmt =>
        rw [hSt] at h
        dsimp only at h
        cases hSim : symStatement body s stmt with
        | none => rw [hSim] at h; cases h
        | some s' =>
          rw [hSim] at h; cases h
          intro p hp
          cases hp with
          | head _ => exact hPc
          | tail _ hT => cases hT
      | none =>
        rw [hSt] at h
        cases hLen : !Nat.beq s.stmt bb.statements.length with
        | true => rw [hLen, ite_prop_true rfl] at h; cases h
        | false =>
          rw [hLen, ite_prop_false (by decide)] at h
          cases hT : bb.terminator with
          | goto _ | return_ | unreachable | unwindResume
          | assert _ _ _ _ _ | call _ _ _ _ _ | sysrootCall _ _ _ _ _
          | coreCall _ _ _ _ _ | callNe _ _ _ _ _
          | callVia _ _ _ _ _ _ | vtableCall _ _ _ _ _ _ | drop _ _ _
          | unsupported =>
            rw [hT] at h
            cases hTerm : symTerminator body bb s with
            | ret _ | stuck => rw [hTerm] at h; cases h
            | step s' =>
              rw [hTerm] at h; cases h
              intro p hp
              cases hp with
              | head _ => exact hPc
              | tail _ hT2 => cases hT2
          | switchInt discr targets =>
            rw [hT] at h
            dsimp only at h
            cases hPr : symPrim body.locals s.slots discr with
            | none =>
              rw [hPr] at h
              cases hTerm : symTerminator body bb s with
              | ret _ | stuck => rw [hTerm] at h; cases h
              | step s' =>
                rw [hTerm] at h; cases h
                intro p hp
                cases hp with
                | head _ => exact hPc
                | tail _ hT2 => cases hT2
            | some pair =>
              cases pair with
              | mk dv ls =>
                rw [hPr] at h
                cases dv with
                | conc _ | pair _ _ =>
                  cases hTerm : symTerminator body bb s with
                  | ret _ | stuck => rw [hTerm] at h; cases h
                  | step s' =>
                    rw [hTerm] at h; cases h
                    intro p hp
                    cases hp with
                    | head _ => exact hPc
                    | tail _ hT2 => cases hT2
                | bool b =>
                  dsimp only at h
                  cases hWf : b.wf with
                  | false => rw [hWf] at h; cases h
                  | true =>
                    rw [hWf] at h
                    cases hBr : symBoolBranches pc b ls targets.otherwise targets.branches with
                    | none => rw [hBr] at h; cases h
                    | some out =>
                      rw [hBr] at h; cases h
                      exact symBoolBranches_wf hWf ls targets.otherwise
                        targets.branches pc _ hPc hBr
                | scalar sc =>
                  dsimp only at h
                  cases hWf : sc.wf with
                  | false => rw [hWf] at h; cases h
                  | true =>
                    rw [hWf] at h
                    cases hBr : symScalarBranches pc sc ls targets.otherwise targets.branches with
                    | none => rw [hBr] at h; cases h
                    | some out =>
                      rw [hBr] at h; cases h
                      exact symScalarBranches_wf hWf ls targets.otherwise
                        targets.branches pc _ hPc hBr

/-- Whether a Day-1 terminator is a `.call` or `.sysrootCall`, which
`evalStep` dispatches to `evalCallTerminator` rather than `evalTerminator`. -/
private noncomputable def symTermIsCall (t : TerminatorKind) : Bool :=
  match t with
  | .call _ _ _ _ _ | .sysrootCall _ _ _ _ _ => true
  | _ => false

private theorem symStep_sound_general {body : Body} {bb : BasicBlock}
    {s : SymState} {env : SymEnv}
    (hb : compGetElem? body.basicBlocks s.block = some bb)
    (hSt : compGetElem? bb.statements s.stmt = none)
    (hLen : Nat.beq s.stmt bb.statements.length = true)
    (hNC : symTermIsCall bb.terminator = false)
    (res : StepResult State TerminalOut)
    (hTerm : evalTerminator body bb (s.toFrame env) entryMemory ⟨[]⟩ = res) :
    evalStep (bodyProg body) 0 (s.toState env) = res := by
  dsimp only [evalStep, bodyProg, SymState.toState, activeFrameBody,
    Trusted.MirSemantics.getElem?]
  rw [← compGetElem?_eq, hb]
  dsimp only
  rw [← compGetElem?_eq, hSt]
  dsimp only
  rw [hLen, ite_prop_true (rfl : true = true)]
  cases hT : bb.terminator <;> first
    | exact hTerm
    | (rw [hT] at hNC; cases hNC)

theorem symStepBranched_sound {body : Body} {pc : SymBool} {s : SymState}
    (hPc : pc.wf = true) (env : SymEnv) (hPcEv : pc.eval env = true) :
    (∀ pc' out, symStepBranched body pc s = .done pc' out →
      pc'.eval env = true ∧
        evalStep (bodyProg body) 0 (s.toState env) =
          .done (.returned ⟨out.eval env, ⟨[]⟩⟩)) ∧
    (∀ bs, symStepBranched body pc s = .next bs →
      ∃ p, p ∈ bs ∧ p.1.eval env = true ∧
        evalStep (bodyProg body) 0 (s.toState env) = .step (p.2.toState env)) := by
  unfold symStepBranched
  cases hu : symPathUnsat pc with
  | true =>
    have hF := symPathUnsat_sound hPc hu env
    rw [hF] at hPcEv; cases hPcEv
  | false =>
    rw [ite_prop_false (by decide)]
    cases hb : compGetElem? body.basicBlocks s.block with
    | none => exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
    | some bb =>
      dsimp only
      cases hSt : compGetElem? bb.statements s.stmt with
      | some stmt =>
        dsimp only
        cases hSim : symStatement body s stmt with
        | none => exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
        | some s' =>
          refine ⟨(fun _ _ h => by cases h), fun bs h => ?_⟩
          cases h
          refine ⟨(pc, s'), List.Mem.head _, hPcEv, ?_⟩
          dsimp only [evalStep, bodyProg, SymState.toState, activeFrameBody,
            Trusted.MirSemantics.getElem?]
          rw [← compGetElem?_eq, hb]
          dsimp only
          rw [← compGetElem?_eq, hSt]
          exact symStatement_sound hSim env
      | none =>
        dsimp only
        cases hLen : Nat.beq s.stmt bb.statements.length with
        | false =>
          rw [Bool.not_false, ite_prop_true rfl]
          exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
        | true =>
          rw [Bool.not_true, ite_prop_false (by decide)]
          cases hT : bb.terminator with
          | call _ _ _ _ _ | sysrootCall _ _ _ _ _ =>
            dsimp only
            have hStuck : symTerminator body bb s = .stuck := by
              dsimp only [symTerminator]
              rw [hT]
            rw [hStuck]
            exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
          | goto _ | return_ | unreachable | unwindResume
          | assert _ _ _ _ _ | coreCall _ _ _ _ _
          | callNe _ _ _ _ _ | callVia _ _ _ _ _ _ | vtableCall _ _ _ _ _ _ | drop _ _ _ | unsupported =>
            dsimp only
            cases hTerm : symTerminator body bb s with
            | stuck => exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
            | ret v =>
              refine ⟨fun pc' out h => ?_, (fun _ h => by cases h)⟩
              cases h
              exact ⟨hPcEv, symStep_sound_general hb hSt hLen
                (by first | (rw [hT]; rfl) | rw [hT]) _
                (symTerminator_ret hTerm env)⟩
            | step s' =>
              refine ⟨(fun _ _ h => by cases h), fun bs h => ?_⟩
              cases h
              exact ⟨(pc, s'), List.Mem.head _, hPcEv,
                symStep_sound_general hb hSt hLen
                  (by first | (rw [hT]; rfl) | rw [hT]) _ (symTerminator_step hTerm env)⟩
          | switchInt discr targets =>
            dsimp only
            cases hPr : symPrim body.locals s.slots discr with
            | none =>
              dsimp only
              cases hTerm : symTerminator body bb s with
              | stuck => exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
              | ret v =>
                refine ⟨fun pc' out h => ?_, (fun _ h => by cases h)⟩
                cases h
                exact ⟨hPcEv, symStep_sound_general hb hSt hLen
                  (by first | (rw [hT]; rfl) | rw [hT]) _
                  (symTerminator_ret hTerm env)⟩
              | step s' =>
                refine ⟨(fun _ _ h => by cases h), fun bs h => ?_⟩
                cases h
                exact ⟨(pc, s'), List.Mem.head _, hPcEv,
                  symStep_sound_general hb hSt hLen
                    (by first | (rw [hT]; rfl) | rw [hT]) _ (symTerminator_step hTerm env)⟩
            | some pair =>
              cases pair with
              | mk dv ls =>
                cases dv with
                | conc _ | pair _ _ =>
                  dsimp only
                  cases hTerm : symTerminator body bb s with
                  | stuck => exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
                  | ret v =>
                    refine ⟨fun pc' out h => ?_, (fun _ h => by cases h)⟩
                    cases h
                    exact ⟨hPcEv, symStep_sound_general hb hSt hLen
                      (by first | (rw [hT]; rfl) | rw [hT]) _
                      (symTerminator_ret hTerm env)⟩
                  | step s' =>
                    refine ⟨(fun _ _ h => by cases h), fun bs h => ?_⟩
                    cases h
                    exact ⟨(pc, s'), List.Mem.head _, hPcEv,
                      symStep_sound_general hb hSt hLen
                        (by first | (rw [hT]; rfl) | rw [hT]) _ (symTerminator_step hTerm env)⟩
                | bool b =>
                  dsimp only
                  cases hWf : b.wf with
                  | false =>
                    rw [ite_prop_false (by decide)]
                    exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
                  | true =>
                    rw [ite_prop_true rfl]
                    cases hBr : symBoolBranches pc b ls targets.otherwise targets.branches with
                    | none => exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
                    | some out =>
                      refine ⟨(fun _ _ h => by cases h), fun bs h => ?_⟩
                      cases h
                      let ⟨t, hSw, p, hpMem, hpEv, hpSt⟩ :=
                        symBoolBranches_sound hWf ls targets.otherwise
                          targets.branches pc out env hPc hPcEv hBr
                      refine ⟨p, hpMem, hpEv, ?_⟩
                      rw [hpSt]
                      refine symStep_sound_general hb hSt hLen
                        (by first | (rw [hT]; rfl) | rw [hT]) _ ?_
                      dsimp only [evalTerminator, SymState.toFrame]
                      rw [hT]
                      dsimp only
                      rw [symPrim_sound hPr env]
                      dsimp only [SymVal.eval]
                      rw [hSw]
                      rfl
                | scalar sc =>
                  dsimp only
                  cases hWf : sc.wf with
                  | false =>
                    rw [ite_prop_false (by decide)]
                    exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
                  | true =>
                    rw [ite_prop_true rfl]
                    cases hBr : symScalarBranches pc sc ls targets.otherwise targets.branches with
                    | none => exact ⟨(fun _ _ h => by cases h), (fun _ h => by cases h)⟩
                    | some out =>
                      refine ⟨(fun _ _ h => by cases h), fun bs h => ?_⟩
                      cases h
                      let ⟨t, hSw, p, hpMem, hpEv, hpSt⟩ :=
                        symScalarBranches_sound hWf ls targets.otherwise
                          targets.branches pc out env hPc hPcEv hBr
                      refine ⟨p, hpMem, hpEv, ?_⟩
                      rw [hpSt]
                      refine symStep_sound_general hb hSt hLen
                        (by first | (rw [hT]; rfl) | rw [hT]) _ ?_
                      dsimp only [evalTerminator, SymState.toFrame]
                      rw [hT]
                      dsimp only
                      rw [symPrim_sound hPr env]
                      dsimp only [SymVal.eval]
                      rw [hSw]
                      rfl

/-- Worklist `(donePaths, activePaths)` for branched symbolic execution. -/
abbrev SymWorkState := List (SymBool × SymVal) × List (SymBool × SymState)

/-- Advance all active symbolic states by one step. -/
@[expose] noncomputable def symStepAll (body : Body) (doneAcc : List (SymBool × SymVal)) :
    List (SymBool × SymState) → Option SymWorkState
  | [] => some (doneAcc, [])
  | (pc, s) :: rest =>
    match symStepBranched body pc s with
    | .stuck => none
    | .done pc' v =>
      match symStepAll body ((pc', v) :: doneAcc) rest with
      | none => none
      | some (d', a') => some (d', a')
    | .next bs =>
      match symStepAll body doneAcc rest with
      | none => none
      | some (d', a') => some (d', bs ++ a')

/-- Fuel-bounded branched symbolic runner via `@Nat.rec` (`0` `._unsafe_rec`).
-/
@[expose] noncomputable def symRunPathsAux (body : Body) (fuel : Nat) (st : SymWorkState) :
    Option (List (SymBool × SymVal)) :=
  @Nat.rec (fun _ => SymWorkState → Option (List (SymBool × SymVal)))
    (fun cur => if cur.2.isEmpty then some cur.1 else none)
    (fun _ ih cur =>
      if cur.2.isEmpty then some cur.1
      else
        match symStepAll body cur.1 cur.2 with
        | none => none
        | some cur' => ih cur')
    fuel st

/-- Run all feasible symbolic paths of `body` from `(pc, s)` up to `fuel`
steps, failing closed (`none`) if any path gets stuck or runs out of fuel. -/
@[expose] noncomputable def symRunPaths (body : Body) (fuel : Nat) (pc : SymBool)
    (s : SymState) : Option (List (SymBool × SymVal)) :=
  symRunPathsAux body fuel ([], [(pc, s)])

private theorem list_mem_append {α : Type} {x : α} :
    ∀ {xs ys : List α}, x ∈ xs ++ ys ↔ x ∈ xs ∨ x ∈ ys
  | [], _ys =>
    ⟨fun h => Or.inr h, fun h => match h with | Or.inr hy => hy⟩
  | _ :: xs, ys =>
    ⟨fun h =>
      match h with
      | .head _ => Or.inl (List.Mem.head _)
      | .tail _ ht =>
        match (list_mem_append (xs := xs) (ys := ys)).mp ht with
        | Or.inl h1 => Or.inl (List.Mem.tail _ h1)
        | Or.inr h2 => Or.inr h2,
     fun h =>
      match h with
      | Or.inl (.head _) => List.Mem.head _
      | Or.inl (.tail _ ht) =>
        List.Mem.tail _ ((list_mem_append (xs := xs) (ys := ys)).mpr (Or.inl ht))
      | Or.inr hy =>
        List.Mem.tail _ ((list_mem_append (xs := xs) (ys := ys)).mpr (Or.inr hy))⟩

private theorem symStepAll_wf (body : Body) :
    ∀ (active : List (SymBool × SymState)) (doneAcc : List (SymBool × SymVal))
      (res : SymWorkState),
      (∀ p, p ∈ active → p.1.wf = true) →
      symStepAll body doneAcc active = some res →
      ∀ p, p ∈ res.2 → p.1.wf = true
  | [], doneAcc, res, _, h => by
    cases h
    intro p hp; cases hp
  | (pc, s) :: rest, doneAcc, res, hWf, h => by
    dsimp only [symStepAll] at h
    have hPcWf := hWf (pc, s) (List.Mem.head _)
    have hRestWf : ∀ p, p ∈ rest → p.1.wf = true :=
      fun p hp => hWf p (List.Mem.tail _ hp)
    cases hStep : symStepBranched body pc s with
    | stuck => rw [hStep] at h; cases h
    | done pc' v =>
      rw [hStep] at h
      dsimp only at h
      cases hRest : symStepAll body ((pc', v) :: doneAcc) rest with
      | none => rw [hRest] at h; cases h
      | some p =>
        cases p with
        | mk d' a' =>
          rw [hRest] at h; cases h
          exact symStepAll_wf body rest ((pc', v) :: doneAcc) (d', a') hRestWf hRest
    | next bs =>
      rw [hStep] at h
      cases hRest : symStepAll body doneAcc rest with
      | none => rw [hRest] at h; cases h
      | some p =>
        cases p with
        | mk d' a' =>
          rw [hRest] at h; cases h
          intro q hq
          cases list_mem_append.mp hq with
          | inl hb => exact symStepBranched_wf hPcWf hStep q hb
          | inr ha => exact symStepAll_wf body rest doneAcc (d', a') hRestWf hRest q ha

private theorem symStepAll_preserves_done (body : Body) :
    ∀ (active : List (SymBool × SymState)) (doneAcc : List (SymBool × SymVal))
      (res : SymWorkState) (x : SymBool × SymVal),
      symStepAll body doneAcc active = some res →
      x ∈ doneAcc → x ∈ res.1
  | [], doneAcc, res, x, h, hx => by cases h; exact hx
  | (pc, s) :: rest, doneAcc, res, x, h, hx => by
    dsimp only [symStepAll] at h
    cases hStep : symStepBranched body pc s with
    | stuck => rw [hStep] at h; cases h
    | done pc' v =>
      rw [hStep] at h
      dsimp only at h
      cases hRest : symStepAll body ((pc', v) :: doneAcc) rest with
      | none => rw [hRest] at h; cases h
      | some p =>
        cases p with
        | mk d' a' =>
          rw [hRest] at h; cases h
          exact symStepAll_preserves_done body rest ((pc', v) :: doneAcc) (d', a') x
            hRest (List.Mem.tail _ hx)
    | next bs =>
      rw [hStep] at h
      cases hRest : symStepAll body doneAcc rest with
      | none => rw [hRest] at h; cases h
      | some p =>
        cases p with
        | mk d' a' =>
          rw [hRest] at h; cases h
          exact symStepAll_preserves_done body rest doneAcc (d', a') x hRest hx

private theorem symStepAll_sound (body : Body) (env : SymEnv) :
    ∀ (active : List (SymBool × SymState)) (doneAcc : List (SymBool × SymVal))
      (res : SymWorkState) (p : SymBool × SymState),
      (∀ q, q ∈ active → q.1.wf = true) →
      symStepAll body doneAcc active = some res →
      p ∈ active → p.1.eval env = true →
      (∃ out : SymVal, ∃ pc' : SymBool,
        (pc', out) ∈ res.1 ∧ pc'.eval env = true ∧
        evalStep (bodyProg body) 0 (p.2.toState env) =
          .done (.returned ⟨out.eval env, ⟨[]⟩⟩)) ∨
      (∃ q, q ∈ res.2 ∧ q.1.eval env = true ∧
        evalStep (bodyProg body) 0 (p.2.toState env) = .step (q.2.toState env))
  | [], _, _, _, _, _, hp, _ => by cases hp
  | (pc, s) :: rest, doneAcc, res, p, hWf, h, hpMem, hpEv => by
    dsimp only [symStepAll] at h
    have hPcWf := hWf (pc, s) (List.Mem.head _)
    have hRestWf : ∀ q, q ∈ rest → q.1.wf = true :=
      fun q hq => hWf q (List.Mem.tail _ hq)
    cases hStep : symStepBranched body pc s with
    | stuck => rw [hStep] at h; cases h
    | done pc' v =>
      rw [hStep] at h
      dsimp only at h
      cases hRest : symStepAll body ((pc', v) :: doneAcc) rest with
      | none => rw [hRest] at h; cases h
      | some pRes =>
        cases pRes with
        | mk d' a' =>
          rw [hRest] at h; cases h
          cases hpMem with
          | head _ =>
            have ⟨hPc'Ev, hEv⟩ :=
              (symStepBranched_sound hPcWf env hpEv).1 pc' v hStep
            exact Or.inl ⟨v, pc',
              symStepAll_preserves_done body rest ((pc', v) :: doneAcc) (d', a')
                (pc', v) hRest (List.Mem.head _), hPc'Ev, hEv⟩
          | tail _ hpR =>
            exact symStepAll_sound body env rest ((pc', v) :: doneAcc) (d', a') p
              hRestWf hRest hpR hpEv
    | next bs =>
      rw [hStep] at h
      dsimp only at h
      cases hRest : symStepAll body doneAcc rest with
      | none => rw [hRest] at h; cases h
      | some pRes =>
        cases pRes with
        | mk d' a' =>
          rw [hRest] at h; cases h
          cases hpMem with
          | head _ =>
            let ⟨q, hqMem, hqEv, hEv⟩ :=
              (symStepBranched_sound hPcWf env hpEv).2 bs hStep
            exact Or.inr ⟨q, list_mem_append.mpr (Or.inl hqMem), hqEv, hEv⟩
          | tail _ hpR =>
            cases symStepAll_sound body env rest doneAcc (d', a') p
                hRestWf hRest hpR hpEv with
            | inl hl => exact Or.inl hl
            | inr hr =>
              let ⟨q, hqMem, hqEv, hEv⟩ := hr
              exact Or.inr ⟨q, list_mem_append.mpr (Or.inr hqMem), hqEv, hEv⟩

private theorem symRunPathsAux_preserves_done (body : Body) :
    ∀ (fuel : Nat) (st : SymWorkState) (out : List (SymBool × SymVal))
      (x : SymBool × SymVal),
      symRunPathsAux body fuel st = some out →
      x ∈ st.1 → x ∈ out
  | 0, st, out, x, h, hx => by
    change (if st.2.isEmpty then some st.1 else none) = some out at h
    cases he : st.2.isEmpty with
    | false => rw [he] at h; cases h
    | true => rw [he] at h; cases h; exact hx
  | fuel + 1, st, out, x, h, hx => by
    change (if st.2.isEmpty then some st.1
      else match symStepAll body st.1 st.2 with
        | none => none
        | some st' => symRunPathsAux body fuel st') = some out at h
    cases he : st.2.isEmpty with
    | true => rw [he] at h; cases h; exact hx
    | false =>
      rw [he] at h
      cases hStep : symStepAll body st.1 st.2 with
      | none => rw [hStep] at h; cases h
      | some st' =>
        rw [hStep] at h
        exact symRunPathsAux_preserves_done body fuel st' out x h
          (symStepAll_preserves_done body st.2 st.1 st' x hStep hx)

private theorem symRunPathsAux_sound (body : Body) (env : SymEnv) :
    ∀ (fuel : Nat) (st : SymWorkState) (out : List (SymBool × SymVal))
      (p : SymBool × SymState),
      (∀ q, q ∈ st.2 → q.1.wf = true) →
      symRunPathsAux body fuel st = some out →
      p ∈ st.2 → p.1.eval env = true →
      ∃ res, res ∈ out ∧ res.1.eval env = true ∧
        Executes body (p.2.toState env) (res.2.eval env)
  | 0, st, out, p, _, h, hp, _ => by
    change (if st.2.isEmpty then some st.1 else none) = some out at h
    cases he : st.2.isEmpty with
    | false => rw [he] at h; cases h
    | true =>
      cases st with
      | mk d a =>
        cases a with
        | nil => cases hp
        | cons _ _ => cases he
  | fuel + 1, st, out, p, hWf, h, hpMem, hpEv => by
    change (if st.2.isEmpty then some st.1
      else match symStepAll body st.1 st.2 with
        | none => none
        | some st' => symRunPathsAux body fuel st') = some out at h
    cases he : st.2.isEmpty with
    | true =>
      cases st with
      | mk d a =>
        cases a with
        | nil => cases hpMem
        | cons _ _ => cases he
    | false =>
      rw [he] at h
      cases hStep : symStepAll body st.1 st.2 with
      | none => rw [hStep] at h; cases h
      | some st' =>
        rw [hStep] at h
        cases symStepAll_sound body env st.2 st.1 st' p hWf hStep hpMem hpEv with
        | inl hd =>
          let ⟨v, pc', hMem', hEv', hRet⟩ := hd
          exact ⟨(pc', v),
            symRunPathsAux_preserves_done body fuel st' out (pc', v) h hMem',
            hEv', .ret hRet⟩
        | inr hn =>
          let ⟨q, hqMem, hqEv, hStepQ⟩ := hn
          have hWf' := symStepAll_wf body st.2 st.1 st' hWf hStep
          let ⟨res, hResMem, hResEv, hExec⟩ :=
            symRunPathsAux_sound body env fuel st' out q hWf' h hqMem hqEv
          exact ⟨res, hResMem, hResEv, .next hStepQ hExec⟩

/-- Branched symbolic execution adequacy: if `symRunPaths body fuel pc s = some
paths`, then every `env` satisfying `pc` picks a concrete path `(pc', out) ∈
paths` executing `body` cleanly from `s.toState env` to `out.eval env`. -/
theorem symRunPaths_sound {body : Body} {fuel : Nat} {pc : SymBool}
    {s : SymState} {paths : List (SymBool × SymVal)}
    (hPc : pc.wf = true)
    (h : symRunPaths body fuel pc s = some paths)
    (env : SymEnv) (hEv : pc.eval env = true) :
    ∃ res, res ∈ paths ∧ res.1.eval env = true ∧
      Executes body (s.toState env) (res.2.eval env) :=
  symRunPathsAux_sound body env fuel ([], [(pc, s)]) paths (pc, s)
    (fun q hq => by
      cases hq with
      | head _ => exact hPc
      | tail _ hT => cases hT)
    h (List.Mem.head _) hEv

/-- Derive `BodyVerified` from a branched symbolic execution run across all
covered entry arguments. -/
theorem bodyVerified_of_symRunPaths {p : Program} {defId : DefId} {body : Body}
    {fuel : Nat} {argsTemplate : List SymVal}
    {paths : List (SymBool × SymVal)}
    (hBody : Trusted.MirSemantics.getElem? p.bodies defId = some body)
    (hAdm : BodyStaticAdmitted p body = true)
    (hRun : symRunPaths body fuel (.lit true) (symEntry body argsTemplate) =
      some paths)
    (hCover : ∀ args : List Val, ValidEntryArgs body args →
      (body.isUnsafe = true → True) →
      ∃ env : SymEnv, argsTemplate.map (SymVal.eval env) = args)
    (h_nocall : bodyHasAnyCall body = false := by
      first
      | rfl
      | exact bodyHasAnyCall_false_of_basicBlocks
          ‹Trusted.MirAst.Body.basicBlocks _ = _› rfl
      | exact bodyHasAnyCall_false_of_all
          ‹Trusted.MirSemantics.getElem? _ _ = some _› rfl) :
    BodyVerified p defId body (fun _ => True) := by
  refine bodyVerified_of_safe hBody hAdm (fun args valid _ => ?_) h_nocall
  let ⟨env, hMap⟩ := hCover args valid (fun _ => True.intro)
  let ⟨res, _, _, hExec⟩ := symRunPaths_sound rfl hRun env rfl
  rw [symEntry_toState, hMap] at hExec
  exact executes_safe hExec

/-! ## Part V: Self-Contained Kernel-Checked Canaries -/

@[expose] noncomputable def canaryBodyArithBvLin : Body :=
  { identity := "canary::bvlin_arith_branch"
    isUnsafe := false
    argumentCount := 2
    locals := [.int .i64 false, .int .i64 false, .int .i64 false,
               .int .i64 false, .int .i64 false, .bool]
    basicBlocks :=
      [ { statements :=
            [ .assign { localId := 3, projection := [] }
                (.binaryOp .add (.copy { localId := 1, projection := [] })
                  (.constant { ty := .int .i64 false, lit := .scalar 8 })),
              .assign { localId := 4, projection := [] }
                (.binaryOp .add (.copy { localId := 1, projection := [] })
                  (.constant { ty := .int .i64 false, lit := .scalar 16 })),
              .assign { localId := 5, projection := [] }
                (.binaryOp .eq (.copy { localId := 3, projection := [] })
                  (.copy { localId := 4, projection := [] })) ]
          terminator := .switchInt (.move { localId := 5, projection := [] })
            { branches := [(1, 1)], otherwise := 2 }
          cleanup := false },
        { statements := []
          terminator := .unreachable
          cleanup := false },
        { statements :=
            [ .assign { localId := 0, projection := [] }
                (.binaryOp .sub (.copy { localId := 3, projection := [] })
                  (.copy { localId := 2, projection := [] })) ]
          terminator := .return_
          cleanup := false } ] }

/-- Kernel-checked multi-variable `BvLin` symbolic canary (`rfl`, `["propext"]`
only): `x + 8 == x + 16` is statically refuted by `BvLin` in `symStep` so the
`.unreachable` arm is eliminated and `(x + 8) - y` is returned cleanly. -/
theorem symExec_multiVar_bvLin_canary :
    symRun canaryBodyArithBvLin 16
      (symEntry canaryBodyArithBvLin
        [.scalar (.var 0 .i64 false), .scalar (.var 1 .i64 false)]) =
      .ret (.scalar
        (.binOp .sub
          (.binOp .add (.var 0 .i64 false)
            (.lit ⟨.i64, false, BitVec.ofNat 128 8⟩))
          (.var 1 .i64 false))) := rfl

@[expose] noncomputable def canaryBodyBranchCast : Body :=
  { identity := "canary::branch_cast"
    isUnsafe := false
    argumentCount := 2
    locals := [.int .i64 false, .bool, .int .i32 false]
    basicBlocks :=
      [ { statements := []
          terminator := .switchInt (.copy { localId := 1, projection := [] })
            { branches := [(0, 2)], otherwise := 1 }
          cleanup := false },
        { statements :=
            [ .assign { localId := 0, projection := [] }
                (.cast .intToInt (.copy { localId := 2, projection := [] })
                  (.int .i64 false)) ]
          terminator := .return_
          cleanup := false },
        { statements :=
            [ .assign { localId := 0, projection := [] }
                (.use (.constant { ty := .int .i64 false, lit := .scalar 42 })) ]
          terminator := .return_
          cleanup := false } ] }

/-- Kernel-checked branched symbolic execution canary (`rfl`, `["propext"]`
only): exercises symbolic boolean `switchInt` + `u32 as u64` cast across all
paths and lifts directly to `Executes`. -/
theorem symExec_branch_and_cast_canary (flag : Bool) (n : BitVec 32) :
    let args := [.bool flag, .scalar ⟨.i32, false, BitVec.ofNat 128 n.toNat⟩]
    Executes canaryBodyBranchCast
      (mkState 0 0 (initLocalsLoop canaryBodyBranchCast args 0
        canaryBodyBranchCast.locals))
      (if flag then .scalar ⟨.i64, false, BitVec.ofNat 128 n.toNat⟩
       else .scalar ⟨.i64, false, BitVec.ofNat 128 42⟩) := by
  let env : SymEnv := fun i =>
    if Nat.beq i 0 then .bool flag
    else .scalar ⟨.i32, false, BitVec.ofNat 128 n.toNat⟩
  have hMod128 : Nat.mod n.toNat (Nat.pow 2 128) = n.toNat :=
    Nat.mod_eq_of_lt (Nat.lt_trans n.isLt (by decide))
  have hTrunc32 :
      truncateBitsComp .i32 (BitVec.ofNat 128 n.toNat) =
        BitVec.ofNat 128 n.toNat :=
    truncateBitsComp_bitVec_of_lt n (by decide)
  have hTrunc64 :
      truncateBitsComp .i64 (BitVec.ofNat 128 n.toNat) =
        BitVec.ofNat 128 n.toNat :=
    truncateBitsComp_bitVec_of_lt n (by decide)
  have hEq0 : Nat.beq 0 0 = true := rfl
  have hEq1 : Nat.beq 1 0 = false := rfl
  have hArgs :
      ([.bool (.var 0), .scalar (.var 1 .i32 false)] : List SymVal).map
          (SymVal.eval env) =
        [.bool flag, .scalar ⟨.i32, false, BitVec.ofNat 128 n.toNat⟩] := by
    dsimp only [List.map, SymVal.eval, SymBool.eval, SymScalar.eval, env]
    rw [hEq0, hEq1, sym_ite_bool_true, sym_ite_bool_false]
    dsimp only
    rw [hTrunc32]
  have hPaths :
      symRunPaths canaryBodyBranchCast 16 (.lit true)
        (symEntry canaryBodyBranchCast
          [.bool (.var 0), .scalar (.var 1 .i32 false)]) =
        some [(.var 0, .scalar (.cast .i64 false (.var 1 .i32 false))),
              (.not (.var 0), .conc (.scalar ⟨.i64, false, BitVec.ofNat 128 42⟩))] := rfl
  let ⟨res, hMem, hResEv, hExec⟩ := symRunPaths_sound rfl hPaths env rfl
  rw [symEntry_toState, hArgs] at hExec
  cases hMem with
  | head _ =>
    dsimp only [SymBool.eval, env] at hResEv
    cases flag with
    | false => cases hResEv
    | true =>
      dsimp only [SymVal.eval, SymScalar.eval, evalIntToIntCastComp,
        intLikeBitsComp, env] at hExec
      rw [hEq1, sym_ite_bool_false] at hExec
      dsimp only at hExec
      rw [sym_ite_bool_false] at hExec
      dsimp only at hExec
      rw [hTrunc32, hTrunc32] at hExec
      have hToNat : (BitVec.ofNat 128 n.toNat).toNat = n.toNat := by
        rw [bv_toNat_ofNat, hMod128]
      rw [hToNat, hTrunc64] at hExec
      rw [sym_ite_bool_true]
      exact hExec
  | tail _ hTail =>
    cases hTail with
    | head _ =>
      dsimp only [SymBool.eval, env] at hResEv
      cases flag with
      | true => cases hResEv
      | false =>
        rw [sym_ite_bool_false]
        exact hExec
    | tail _ hNil => cases hNil

/-! ### Step-Chunked Canary: `parity_even`

`canaryBodyParityEven` is the MIR that `anneal-rustc-capture` emits for

```rust
#![no_std]
pub fn parity_even(mut b: u8) -> bool {
    b ^= b >> 4;
    b ^= b >> 2;
    b ^= b >> 1;
    (b & 1) == 0
}
```

(edition 2021, no overflow checks), transcribed with the same statements in
the same order. Its 28 statements and `return` take 29 steps. A single
`symRun` over all of them exceeds the default `maxHeartbeats`; four chunks of
at most 8 steps each check quickly. -/

@[expose] noncomputable def canaryBodyParityEven : Body :=
  { identity := "rust-path-v1::parity_even"
    isUnsafe := false
    argumentCount := 1
    locals := [.bool, .int .i8 false, .int .i8 false, .int .i8 false,
               .int .i8 false, .int .i8 false, .int .i8 false, .int .i8 false,
               .int .i8 false, .int .i8 false]
    basicBlocks :=
      [ { statements :=
            [ .storageLive 2,
              .storageLive 3,
              .assign { localId := 3, projection := [] }
                (.use (.copy { localId := 1, projection := [] })),
              .assign { localId := 2, projection := [] }
                (.binaryOp .shr (.move { localId := 3, projection := [] })
                  (.constant { ty := .int .i32 true, lit := .scalar 4 })),
              .storageDead 3,
              .assign { localId := 1, projection := [] }
                (.binaryOp .bitXor (.copy { localId := 1, projection := [] })
                  (.move { localId := 2, projection := [] })),
              .storageDead 2,
              .storageLive 4,
              .storageLive 5,
              .assign { localId := 5, projection := [] }
                (.use (.copy { localId := 1, projection := [] })),
              .assign { localId := 4, projection := [] }
                (.binaryOp .shr (.move { localId := 5, projection := [] })
                  (.constant { ty := .int .i32 true, lit := .scalar 2 })),
              .storageDead 5,
              .assign { localId := 1, projection := [] }
                (.binaryOp .bitXor (.copy { localId := 1, projection := [] })
                  (.move { localId := 4, projection := [] })),
              .storageDead 4,
              .storageLive 6,
              .storageLive 7,
              .assign { localId := 7, projection := [] }
                (.use (.copy { localId := 1, projection := [] })),
              .assign { localId := 6, projection := [] }
                (.binaryOp .shr (.move { localId := 7, projection := [] })
                  (.constant { ty := .int .i32 true, lit := .scalar 1 })),
              .storageDead 7,
              .assign { localId := 1, projection := [] }
                (.binaryOp .bitXor (.copy { localId := 1, projection := [] })
                  (.move { localId := 6, projection := [] })),
              .storageDead 6,
              .storageLive 8,
              .storageLive 9,
              .assign { localId := 9, projection := [] }
                (.use (.copy { localId := 1, projection := [] })),
              .assign { localId := 8, projection := [] }
                (.binaryOp .bitAnd (.move { localId := 9, projection := [] })
                  (.constant { ty := .int .i8 false, lit := .scalar 1 })),
              .storageDead 9,
              .assign { localId := 0, projection := [] }
                (.binaryOp .eq (.move { localId := 8, projection := [] })
                  (.constant { ty := .int .i8 false, lit := .scalar 0 })),
              .storageDead 8 ]
          terminator := .return_
          cleanup := false } ] }

/-- The captured single-body program around `canaryBodyParityEven`. -/
@[expose] noncomputable def canaryProgParityEven : Program :=
  { pointerWidthBits := 64
    mirProfileVersion := 1
    scope := .unit
    entryDefId := 0
    bodies := [canaryBodyParityEven]
    overflowChecks := false
    panicStrategy := .unwind
    hasLocalPanicHandler := false }

/-- Symbolic `b ^ (b >> k)` with the `i32` shift amount rustc emits. -/
@[expose] noncomputable def paritySymFold (b : SymScalar) (k : Nat) :
    SymScalar :=
  .binOp .bitXor b (.shift .shr b (.lit ⟨.i32, true, BitVec.ofNat 128 k⟩))

/-- Checkpoint state between the three `b ^= b >> k` rounds: only `b` (local
`1`) holds a value, and every temporary is dead. -/
@[expose] noncomputable def paritySymState (stmt : Nat) (b : SymScalar) :
    SymState :=
  { block := 0, stmt := stmt,
    slots := [.immediate none, .immediate (some (.scalar b)), .dead, .dead,
              .dead, .dead, .dead, .dead, .dead, .dead] }

/-- The symbolic argument `b`. -/
@[expose] noncomputable def paritySymIn : SymScalar := .var 0 .i8 false

/-- The symbolic return value `(b & 1) == 0` after the three rounds. -/
@[expose] noncomputable def paritySymOut : SymBool :=
  .cmp .eq
    (.binOp .bitAnd
      (paritySymFold (paritySymFold (paritySymFold paritySymIn 4) 2) 1)
      (.lit ⟨.i8, false, BitVec.ofNat 128 1⟩))
    (.lit ⟨.i8, false, BitVec.ofNat 128 0⟩)

theorem parityEven_chunk1 :
    symRunSteps canaryBodyParityEven 7
        (symEntry canaryBodyParityEven [.scalar paritySymIn]) =
      .step (paritySymState 7 (paritySymFold paritySymIn 4)) := rfl

theorem parityEven_chunk2 :
    symRunSteps canaryBodyParityEven 7
        (paritySymState 7 (paritySymFold paritySymIn 4)) =
      .step (paritySymState 14
        (paritySymFold (paritySymFold paritySymIn 4) 2)) := rfl

theorem parityEven_chunk3 :
    symRunSteps canaryBodyParityEven 7
        (paritySymState 14 (paritySymFold (paritySymFold paritySymIn 4) 2)) =
      .step (paritySymState 21
        (paritySymFold (paritySymFold (paritySymFold paritySymIn 4) 2) 1)) :=
  rfl

theorem parityEven_chunk4 :
    symRunSteps canaryBodyParityEven 8
        (paritySymState 21
          (paritySymFold (paritySymFold (paritySymFold paritySymIn 4) 2) 1)) =
      .ret (.bool paritySymOut) := rfl

/-- Kernel-checked step-chunked canary (`["propext"]` only, default
`maxHeartbeats`): the whole captured `parity_even` body returns
`paritySymOut`. -/
theorem symExec_parityEven_canary :
    symRunSteps canaryBodyParityEven 29
        (symEntry canaryBodyParityEven [.scalar paritySymIn]) =
      .ret (.bool paritySymOut) :=
  (symRunSteps_add _ 7 22 _).trans (by
    rw [parityEven_chunk1]
    exact (symRunSteps_add _ 7 15 _).trans (by
      rw [parityEven_chunk2]
      exact (symRunSteps_add _ 7 8 _).trans (by
        rw [parityEven_chunk3]
        exact parityEven_chunk4)))

/-- Regression canary for state forcing in `symRunSteps`: the whole 29-step
`parity_even` run checks in one `rfl` (`["propext"]` only) under the default
`maxHeartbeats`, using about 5000 of them. Without forcing, a single `rfl` of
the first 15 steps already exceeds the default budget. -/
theorem symExec_parityEven_oneShot_canary :
    symRunSteps canaryBodyParityEven 29
        (symEntry canaryBodyParityEven [.scalar paritySymIn]) =
      .ret (.bool paritySymOut) := rfl

/-- Number of set bits among the low `fuel` bits of `n`. -/
@[expose] noncomputable def natPopcount (fuel n : Nat) : Nat :=
  @Nat.rec (fun _ => Nat → Nat) (fun _ => 0)
    (fun _ ih m => Nat.mod m 2 + ih (Nat.div m 2)) fuel n

/-- Whether `f i` holds for every `i` with `lo ≤ i < lo + len`. -/
@[expose] noncomputable def natAllFrom (lo len : Nat) (f : Nat → Bool) : Bool :=
  @Nat.rec (fun _ => Nat → Bool) (fun _ => true)
    (fun _ ih i => f i && ih (i + 1)) len lo

theorem natAllFrom_sound {f : Nat → Bool} :
    ∀ {len lo : Nat}, natAllFrom lo len f = true →
      ∀ {i : Nat}, lo ≤ i → i < lo + len → f i = true
  | 0, lo, _, _, hle, hlt =>
    absurd (Nat.lt_of_le_of_lt hle hlt) (Nat.lt_irrefl lo)
  | len + 1, lo, h, i, hle, hlt => by
    change (f lo && natAllFrom (lo + 1) len f) = true at h
    cases hf : f lo with
    | false => rw [hf] at h; cases h
    | true =>
      rw [hf] at h
      cases Nat.eq_or_lt_of_le hle with
      | inl hEq => rw [← hEq]; exact hf
      | inr hLo =>
        exact natAllFrom_sound h (Nat.succ_le_of_lt hLo)
          (Nat.succ_add lo len ▸ hlt)

/-- Valuation binding the symbolic argument to the `u8` value `n`. -/
@[expose] noncomputable def parityEnv (n : Nat) : SymEnv :=
  fun _ => .scalar ⟨.i8, false, BitVec.ofNat 128 n⟩

/-- Specification: `n` has an even number of set bits in its low byte. -/
@[expose] noncomputable def parityEvenSpec (n : Nat) : Bool :=
  Nat.beq (Nat.mod (natPopcount 8 n) 2) 0

/-- Whether `paritySymOut` meets `parityEvenSpec` at the input `n`. -/
@[expose] noncomputable def parityCheck (n : Nat) : Bool :=
  decide (paritySymOut.eval (parityEnv n) = parityEvenSpec n)

-- Four checks of 64 inputs each: one check over all 256 inputs exceeds the
-- default `maxRecDepth`.
theorem parityCheck_0 : natAllFrom 0 64 parityCheck = true := rfl
theorem parityCheck_64 : natAllFrom 64 64 parityCheck = true := rfl
theorem parityCheck_128 : natAllFrom 128 64 parityCheck = true := rfl
theorem parityCheck_192 : natAllFrom 192 64 parityCheck = true := rfl

/-- `paritySymOut` meets `parityEvenSpec` at every `u8` input (exhaustive). -/
theorem paritySymOut_eval {n : Nat} (hn : n < 256) :
    paritySymOut.eval (parityEnv n) = parityEvenSpec n := by
  have hChk : parityCheck n = true := by
    cases Nat.lt_or_ge n 128 with
    | inl h128 =>
      cases Nat.lt_or_ge n 64 with
      | inl h64 => exact natAllFrom_sound parityCheck_0 (Nat.zero_le n) h64
      | inr h64 => exact natAllFrom_sound parityCheck_64 h64 h128
    | inr h128 =>
      cases Nat.lt_or_ge n 192 with
      | inl h192 => exact natAllFrom_sound parityCheck_128 h128 h192
      | inr h192 => exact natAllFrom_sound parityCheck_192 h192 hn
  exact of_decide_eq_true hChk

/-- End-to-end functional correctness of the captured `parity_even`
(`["propext"]` only): for every `b : u8`, the program returns `true` exactly
when `b` has an even number of set bits. -/
theorem parityEven_behavior (b : BitVec 8) :
    Trusted.MirSemantics.Behavior (entryProgForBody canaryProgParityEven 0)
      { args := [.scalar ⟨.i8, false, BitVec.ofNat 128 b.toNat⟩] }
      (.returned ⟨.bool (parityEvenSpec b.toNat), ⟨[]⟩⟩) := by
  have hLt : b.toNat < 256 := b.isLt
  have hTrunc :
      truncateBitsComp .i8 (BitVec.ofNat 128 b.toNat) =
        BitVec.ofNat 128 b.toNat :=
    truncateBitsComp_bitVec_of_lt b (by decide)
  have hArgs :
      ([.scalar paritySymIn] : List SymVal).map
          (SymVal.eval (parityEnv b.toNat)) =
        [.scalar ⟨.i8, false, BitVec.ofNat 128 b.toNat⟩] := by
    dsimp only [List.map, SymVal.eval, SymScalar.eval, paritySymIn, parityEnv]
    rw [hTrunc]
  have hValid :
      ValidEntryArgs canaryBodyParityEven
        (([.scalar paritySymIn] : List SymVal).map
          (SymVal.eval (parityEnv b.toNat))) := by
    rw [hArgs]
    have hBits :
        (BitVec.ofNat 128 b.toNat).toNat < intWidthModulus .i8 := by
      rw [bv_toNat_ofNat]
      exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) hLt
    exact checkArgsMatch_cons_iff.mpr
      ⟨_, [], rfl, checkVal_scalar_of_toNat_lt hBits, rfl⟩
  have hB := symRunSteps_entry_behavior (p := canaryProgParityEven)
    (defId := 0) rfl rfl (parityEnv b.toNat) hValid symExec_parityEven_canary
  rw [hArgs] at hB
  have hOut : (SymVal.bool paritySymOut).eval (parityEnv b.toNat) =
      .bool (parityEvenSpec b.toNat) :=
    congrArg Val.bool (paritySymOut_eval hLt)
  rw [hOut] at hB
  exact hB.2.2.1

end Anneal.MirSymExec

end
