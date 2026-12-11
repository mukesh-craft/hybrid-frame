-- Copyright 2026 The Fuchsia Authors
--
-- Licensed under a BSD-style license <LICENSE-BSD>, Apache License, Version 2.0
-- <LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0>, or the MIT
-- license <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your option.
-- This file may not be copied, modified, or distributed except according to
-- those terms.

import TrustedBoundary.Types
import TrustedBoundary.Preflight

/-!
# `TrustedBoundary.KernelAudit`

Shared kernel-environment combinators, cached-metadata validation, and
compiler-override/hook scans for `TrustedBoundary`.
-/

open Lean

namespace TrustedBoundary

/-! ## Shared kernel-environment combinators -/

/-- Collect every constant referenced inside `pending` with a pure DAG
traversal. The `seen` set avoids re-traversing shared subterms of kernel
`Expr`s. -/
partial def collectExprConsts (pending : List Expr)
    (seen : Std.HashSet Expr := {}) (acc : NameSet := {}) : NameSet :=
  match pending with
  | [] => acc
  | x :: rest =>
    if seen.contains x then
      collectExprConsts rest seen acc
    else
      let seen := seen.insert x
      match x with
      | .const n _ => collectExprConsts rest seen (acc.insert n)
      | .lit (.natVal _) => collectExprConsts rest seen (acc.insert `Nat)
      | .lit (.strVal _) => collectExprConsts rest seen (acc.insert `String)
      | .app a b | .forallE _ a b _ | .lam _ a b _ =>
        collectExprConsts (a :: b :: rest) seen acc
      | .letE _ t v b _ =>
        collectExprConsts (t :: v :: b :: rest) seen acc
      | .proj s _ b =>
        collectExprConsts (b :: rest) seen (acc.insert s)
      | .mdata _ b =>
        collectExprConsts (b :: rest) seen acc
      | .bvar _ | .fvar _ | .mvar _ | .sort _ =>
        collectExprConsts rest seen acc

/-- Verify that `e` contains no free variables, metavariables, or loose bound
variables, and return the set of all constants referenced inside `e`. -/
def expressionEdges (e : Expr) : IO NameSet := do
  if e.hasFVar || e.hasMVar || e.hasLooseBVars then
    fail "open expression in stored declaration"
  return collectExprConsts [e]

/-- Return dependency edges of `ci`: every constant in its type and value,
inductive/recursor structure (`ctors`, `induct`, `v.all`, rule `ctor`/`rhs`),
and—when `includeDefMutualAll` is `true`—the `ci.all` mutual-block peer names
of definitions, theorems, and opaques. -/
private def declarationEdgesWith (includeDefMutualAll : Bool)
    (ci : ConstantInfo) : IO NameSet := do
  let typeEdges ← expressionEdges ci.type
  let valEdges ← match ci.value? (allowOpaque := true) with
    | some value => expressionEdges value
    | none => pure {}
  let withMutual :=
    if includeDefMutualAll then
      typeEdges ++ valEdges ++ .ofList ci.all
    else
      typeEdges ++ valEdges
  match ci with
  | .inductInfo v => return withMutual ++ .ofList v.all ++ .ofList v.ctors
  | .ctorInfo v => return withMutual.insert v.induct
  | .recInfo v =>
    v.rules.foldlM (init := withMutual ++ .ofList v.all) fun acc rule => do
      return (acc.insert rule.ctor) ++ (← expressionEdges rule.rhs)
  | .axiomInfo _ | .defnInfo _ | .thmInfo _ | .opaqueInfo _ | .quotInfo _ =>
    return withMutual

/-- Return the kernel dependency edges of `ci`: every constant in its type and
value, the other members of its mutual block, and its inductive structure
(constructors of an inductive, the inductive of a constructor, and the
constructors and rule right-hand sides of a recursor). -/
def declarationEdges (ci : ConstantInfo) : IO NameSet :=
  declarationEdgesWith true ci

/-- Return the logical dependency edges of `ci`, matching
`collect_required_deps` in the NDJSON comparator: inductive/recursor mutual
blocks and structure stay intact, while mutual-block peer lists on
definitions, theorems, and opaques (`ci.all`) are omitted unless referenced in
the type or value. -/
def logicalEdges (ci : ConstantInfo) : IO NameSet :=
  declarationEdgesWith false ci

/-- Return the human-readable kind tag for a kernel `ConstantInfo`. -/
def kind : ConstantInfo → String
  | .axiomInfo _ => "axiom"
  | .defnInfo _ => "definition"
  | .thmInfo _ => "theorem"
  | .opaqueInfo _ => "opaque"
  | .quotInfo _ => "quotient"
  | .inductInfo _ => "inductive"
  | .ctorInfo _ => "constructor"
  | .recInfo _ => "recursor"

/-- Look up kernel constant `n` in `env.checked`. -/
def lookupConst (env : Environment) (n : Name)
    (label : String := "dependency declaration") : IO ConstantInfo := do
  let some ci := env.checked.get.find? n
    | fail s!"missing {label} {n}"
  return ci

/-- Return the defining module name for kernel constant `n` in `env`. -/
def origin (env : Environment) (n : Name) : IO Name := do
  let some idx := env.getModuleIdxFor? n
    | fail s!"unknown declaration origin: {n}"
  let some mod := env.header.modules[idx]?
    | fail s!"invalid module index: {n}"
  return mod.module

/-- Return the defining module name and origin classification `ρ` for constant
`n` in `env`, rejecting constants from any module outside `roles`. -/
def constProvenance (env : Environment) (roles : Std.HashMap Name ρ)
    (n : Name) (foreignKind : String := "module") : IO (Name × ρ) := do
  let orig ← origin env n
  let some role := roles.get? orig
    | fail s!"foreign {foreignKind} {orig} for {n}"
  return (orig, role)

/-- Insert `m ↦ role` into `roles`, rejecting overlapping role assignments. -/
def insertRole (roles : Std.HashMap Name ρ) (m : Name) (role : ρ)
    (dupPrefix : String := "overlapping module role for") :
    IO (Std.HashMap Name ρ) := do
  if roles.contains m then fail s!"{dupPrefix} {m}"
  return roles.insert m role

/-- Validate `"moduleTiers"` entries into a deduplicated `TrustTier` map using
`validateModule` to enforce mode-specific module-name admissibility. -/
def parseTierEntries (tierEntries : Array (String × String))
    (validateModule : Name → IO Unit) :
    IO (Std.HashMap Name TrustTier) :=
  tierEntries.foldlM (init := ({} : Std.HashMap Name TrustTier))
    fun acc (mStr, rawTier) => do
      let m := mStr.toName
      if acc.contains m then fail s!"duplicate module tier for {m}"
      validateModule m
      let some tier := TrustTier.parse? rawTier
        | fail s!"invalid trust tier {rawTier} for {m}"
      return acc.insert m tier

/-- Parse `"moduleTiers"` and verify that every entry names a distinct module in
`trusted` with a valid `TrustTier`. -/
def parseModuleTiers (j : Json) (trusted : Array Name) :
    IO (Std.HashMap Name TrustTier) := do
  let tierEntries ← field (α := Array (String × String)) j "moduleTiers"
  parseTierEntries tierEntries fun m => do
    unless trusted.contains m do
      fail s!"trust tier declared for non-Trusted module {m}"

/-- Parse optional `"baseSources"` (`Array (String × String)`) passed to
`"preflight"` for already-staged Pass 1 `Trusted` modules, rejecting any
non-`Trusted`, foundation-colliding, or duplicate entry, and authenticate each
entry's syntax, header, and `-- anneal-trust-tier:` directive directly from
disk via `inspectSource`. -/
def inspectPreflightBaseSources (j : Json)
    (scopedNamespaces scopedPrefixes : NameSet)
    (parserEnv : Environment) (foundationSet : NameSet) :
    IO (Std.HashMap Name TrustTier × NameSet) := do
  match j.getObjVal? "baseSources" with
  | .error _ => return ({}, foundationSet)
  | .ok _ =>
    let entries ← field (α := Array (String × String)) j "baseSources"
    let mut baseTiers : Std.HashMap Name TrustTier := {}
    let mut reservedModules := foundationSet
    for (baseModStr, basePath) in entries do
      let m := baseModStr.toName
      unless isTrustedModuleName m do
        fail s!"non-Trusted base preflight source {m}"
      if foundationSet.contains m then
        fail s!"base preflight source {m} collides with foundation module"
      if baseTiers.contains m then
        fail s!"duplicate base preflight source module {m}"
      let baseInspected ←
        inspectSource scopedNamespaces scopedPrefixes parserEnv m basePath
      match baseInspected.role with
      | .trusted tier =>
        baseTiers := baseTiers.insert m tier
        reservedModules := reservedModules.insert m
      | .theory =>
        fail s!"non-Trusted base preflight source {m}"
    return (baseTiers, reservedModules)

/-- Enforce the logical safety preconditions required before passing any
non-foundation `ConstantInfo` to `Kernel.Environment.replay`: no `unsafe` or
`partial` modifiers, no quotient primitives, and a stored body whenever
`hasValue true`.

The pinned replay never sends `unsafe` or `partial` declarations to the kernel
("We skip unsafe constants, and also partial constants."), so replay alone
would accept them without checking them:
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Replay.lean#L176-L185 -/
def ensureReplayableConstant (unsafeLabel : String) (ctxSuffix : String)
    (ci : ConstantInfo) : IO Unit := do
  if ci.isUnsafe || ci.isPartial then
    fail s!"unsafe/partial {unsafeLabel} {ci.name}{ctxSuffix}"
  if ci matches .quotInfo _ then
    fail s!"unexpected quotient primitive {ci.name}{ctxSuffix}"
  if ci.hasValue true && (ci.value? true).isNone then
    fail s!"missing stored body {ci.name}"

/-- Return `true` when `n` has at least two name components (not a bare root
like `Nat` or `String`). -/
def hasCompoundName : Name → Bool
  | .str .anonymous _ | .num .anonymous _ | .anonymous => false
  | _ => true

/-- Return `true` when `ci` is safe and non-partial, matching the subset of
declarations replayed by `Lean.Kernel.Environment.replay` (`!ci.isUnsafe &&
!ci.isPartial`). -/
def isCEnv (ci : ConstantInfo) : Bool :=
  !ci.isUnsafe && !ci.isPartial

/-- Return `true` when `a` and `b` are `.thmInfo` declarations matching Lean 4's
realized-theorem header-equality condition (`subsumesInfo`: equal `name`,
`type`, `levelParams`, and mutual block `all`). -/
def sameRealizedThmHeader (a b : ConstantInfo) : Bool :=
  match a, b with
  | .thmInfo ta, .thmInfo tb =>
    a.name == b.name && a.type == b.type &&
    a.levelParams == b.levelParams && ta.all == tb.all
  | _, _ => false

/-- Return `true` iff `ns` contains no duplicate `Name` entries. -/
def hasNoDuplicateNames (ns : List Name) : Bool :=
  let rec go (seen : NameSet) : List Name → Bool
    | [] => true
    | n :: rest => if seen.contains n then false else go (seen.insert n) rest
  go {} ns

/-- Return `true` when `unsafeCi` and `parentCi` agree on `type` and
`levelParams` for `p._unsafe_rec` pairing. -/
def sameUnsafeRecHeader (unsafeCi parentCi : ConstantInfo) : Bool :=
  unsafeCi.type == parentCi.type &&
    unsafeCi.levelParams == parentCi.levelParams

/-- Verify that two `ConstantInfo` entries match across kind, safety,
universes, type, stored value, reducibility hints, mutual `all` block, and
constructor/recursor/quotient payload fields. -/
def sameConstantShape (a b : ConstantInfo) : Bool :=
  let kindAndFlags :=
    a.name == b.name && kind a == kind b &&
    a.isUnsafe == b.isUnsafe && a.isPartial == b.isPartial &&
    a.levelParams == b.levelParams && a.type == b.type &&
    a.value? true == b.value? true && a.all == b.all
  if !kindAndFlags then
    false
  else
    match a, b with
    | .defnInfo da, .defnInfo db =>
      da.hints == db.hints
    | .inductInfo ia, .inductInfo ib =>
      ia.numParams == ib.numParams && ia.numIndices == ib.numIndices &&
      ia.ctors == ib.ctors && ia.numNested == ib.numNested &&
      ia.isRec == ib.isRec && ia.isReflexive == ib.isReflexive
    | .ctorInfo ca, .ctorInfo cb =>
      ca.induct == cb.induct && ca.cidx == cb.cidx &&
      ca.numParams == cb.numParams && ca.numFields == cb.numFields
    | .recInfo ra, .recInfo rb =>
      ra.all == rb.all &&
      ra.numParams == rb.numParams && ra.numIndices == rb.numIndices &&
      ra.numMotives == rb.numMotives && ra.numMinors == rb.numMinors &&
      ra.k == rb.k &&
      ra.rules.map (fun r => (r.ctor, r.nfields, r.rhs)) ==
        rb.rules.map (fun r => (r.ctor, r.nfields, r.rhs))
    | .quotInfo qa, .quotInfo qb =>
      match qa.kind, qb.kind with
      | .type, .type | .ctor, .ctor | .lift, .lift | .ind, .ind => true
      | _, _ => false
    | _, _ => true

/-- Strict structural equality for `ConstantInfo` comparing all `Expr` fields
with `Expr.equal` (preserving binder names and `BinderInfo`, unlike `Expr.eqv`
/ `BEq Expr`). Used by `"target-session"` `PrefixEnv` caching and foundation
consistency checks so binder-sensitive lints (`constParamSkipMask`) and
structure-field lookups (`findCtorFieldIdx?`) match isolated `"target-audit"`
exactly. -/
def sameStrictConstantShape (a b : ConstantInfo) : Bool :=
  let sameOptExpr : Option Expr → Option Expr → Bool
    | some e1, some e2 => e1.equal e2
    | none, none => true
    | _, _ => false
  let kindAndFlags :=
    a.name == b.name && kind a == kind b &&
    a.isUnsafe == b.isUnsafe && a.isPartial == b.isPartial &&
    a.levelParams == b.levelParams && a.type.equal b.type &&
    sameOptExpr (a.value? true) (b.value? true) && a.all == b.all
  if !kindAndFlags then
    false
  else
    match a, b with
    | .defnInfo da, .defnInfo db =>
      da.hints == db.hints
    | .inductInfo ia, .inductInfo ib =>
      ia.numParams == ib.numParams && ia.numIndices == ib.numIndices &&
      ia.ctors == ib.ctors && ia.numNested == ib.numNested &&
      ia.isRec == ib.isRec && ia.isReflexive == ib.isReflexive
    | .ctorInfo ca, .ctorInfo cb =>
      ca.induct == cb.induct && ca.cidx == cb.cidx &&
      ca.numParams == cb.numParams && ca.numFields == cb.numFields
    | .recInfo ra, .recInfo rb =>
      ra.all == rb.all &&
      ra.numParams == rb.numParams && ra.numIndices == rb.numIndices &&
      ra.numMotives == rb.numMotives && ra.numMinors == rb.numMinors &&
      ra.k == rb.k &&
      ra.rules.length == rb.rules.length &&
      (ra.rules.zip rb.rules).all fun (r1, r2) =>
        r1.ctor == r2.ctor && r1.nfields == r2.nfields &&
        r1.rhs.equal r2.rhs
    | .quotInfo qa, .quotInfo qb =>
      match qa.kind, qb.kind with
      | .type, .type | .ctor, .ctor | .lift, .lift | .ind, .ind => true
      | _, _ => false
    | _, _ => true

/-- Strict realized-theorem header equality using `Expr.equal` so binder names
and `BinderInfo` match in addition to theorem identity and `all`. -/
def sameStrictRealizedThmHeader (a b : ConstantInfo) : Bool :=
  match a, b with
  | .thmInfo ta, .thmInfo tb =>
    a.name == b.name && a.type.equal b.type &&
    a.levelParams == b.levelParams && ta.all == tb.all
  | _, _ => false

/-- Return the final result-sort universe level of an inductive type
`∀ ..., Sort lvl`, or `none` if the type does not end in a `Sort`. -/
def inductiveResultSortLevel? : Expr → Option Level
  | .forallE _ _ body _ => inductiveResultSortLevel? body
  | .sort lvl => some lvl
  | _ => none

/-- Return `true` iff `env` contains Lean 4.37+'s foundation `getObjTagNat`
primitive (`unsafe opaque getObjTagNat.{u}`) declared in `Init.Prelude`. Fails
closed (`false`) on toolchains lacking the primitive (such as Lean 4.35) and
whenever any other module defines a forged root `getObjTagNat`. -/
def hasFoundationGetObjTagNat (env : Environment) : Bool :=
  match env.find? `getObjTagNat, env.getModuleIdxFor? `getObjTagNat with
  | some (.opaqueInfo oi), some idx =>
    env.header.moduleNames[idx.toNat]? == some `Init.Prelude &&
      oi.isUnsafe && oi.levelParams.length == 1
  | _, _ => false

/-- Build `head (bvar b_0) ... (bvar b_n)` for a list of de Bruijn indices. -/
def mkBVarAppList (head : Expr) (bvars : List Nat) : Expr :=
  bvars.foldl (fun acc idx => .app acc (.bvar idx)) head

/-- Strip `n` nested `.lam` binders, returning the inner body. -/
def stripNLams : Nat → Expr → Option Expr
  | 0, e => some e
  | k + 1, .lam _ _ b _ => stripNLams k b
  | _, _ => none

/-- Check whether `motive` has the exact `T.ctorIdx` `casesOn` motive shape:
`numIndices` index lambdas followed by a scrutinee lambda whose domain is
`indName.{lvls}` applied to the shifted parameter bvars and the motive's index
bvars, returning `Nat`. -/
def isCtorIdxMotive (indName : Name) (lvls : List Level)
    (numParams numIndices : Nat) (motive : Expr) : Bool :=
  let arity := numParams + numIndices
  let paramBvars := (List.range numParams).map fun j => arity + numIndices - j
  let idxBvars := (List.range numIndices).map fun r => numIndices - 1 - r
  let expectedScrutDom :=
    mkBVarAppList (.const indName lvls) (paramBvars ++ idxBvars)
  go numIndices motive expectedScrutDom
where
  go : Nat → Expr → Expr → Bool
    | 0, .lam _ dom (.const `Nat []) _, expectedScrutDom =>
      dom == expectedScrutDom
    | k + 1, .lam _ _ body _, expectedScrutDom =>
      go k body expectedScrutDom
    | _, _, _ => false

/-- Check whether `parentVal` has Lean's canonical `mkCtorIdx` body shape:
`numParams + numIndices + 1` lambdas matching `parentTy`'s `forallE` binders
with codomain `Nat`, whose body is literally
`T.casesOn.{1, lvls} params... motive indices... (bvar 0) minor_0 ... minor_{k-1}`
where each `minor_cidx` wraps `.lit (.natVal cidx)` in `ctor.numFields` lambdas.
This prevents user-authored `T.ctorIdx` definitions from hiding an
`@[implemented_by T.ctorIdx._impl]` runtime-vs-kernel divergence. -/
def isCtorIdxParentBody (env : Environment) (indVal : InductiveVal)
    (parentTy parentVal : Expr) : Bool :=
  let lvls := indVal.levelParams.map .param
  let arity := indVal.numParams + indVal.numIndices
  match stripOuter arity parentTy parentVal with
  | none => false
  | some body =>
    match body.getAppFn with
    | .const fnName fnLvls =>
      let args := body.getAppArgs
      let minorBase := indVal.numParams + 1 + indVal.numIndices + 1
      if fnName != .str indVal.name "casesOn" ||
          fnLvls != (.succ .zero :: lvls) ||
          args.size != minorBase + indVal.ctors.length then false
      else
        let paramsOk := (List.range indVal.numParams).all fun i =>
          args[i]? == some (.bvar (arity - i))
        let motiveOk := match args[indVal.numParams]? with
          | some mot =>
            isCtorIdxMotive indVal.name lvls indVal.numParams indVal.numIndices mot
          | none => false
        let indicesOk := (List.range indVal.numIndices).all fun r =>
          args[indVal.numParams + 1 + r]? == some (.bvar (indVal.numIndices - r))
        let scrutOk :=
          args[indVal.numParams + 1 + indVal.numIndices]? == some (.bvar 0)
        let minorsOk := (List.range indVal.ctors.length).all fun cidx =>
          match indVal.ctors[cidx]?, args[minorBase + cidx]? with
          | some ctorName, some minor =>
            match env.find? ctorName with
            | some (.ctorInfo ctorVal) =>
              ctorVal.induct == indVal.name && ctorVal.cidx == cidx &&
                stripNLams ctorVal.numFields minor == some (.lit (.natVal cidx))
            | _ => false
          | _, _ => false
        paramsOk && motiveOk && indicesOk && scrutOk && minorsOk
    | _ => false
where
  stripOuter : Nat → Expr → Expr → Option Expr
    | 0, .forallE _ pDom (.const `Nat []) pBi, .lam _ vDom body vBi =>
      if pDom == vDom && pBi == vBi then some body else none
    | k + 1, .forallE _ pDom pBody pBi, .lam _ vDom vBody vBi =>
      if pDom == vDom && pBi == vBi then stripOuter k pBody vBody else none
    | _, _, _ => none

/-- Check whether `val` has the exact lambda-and-`getObjTagNat` body generated
by Lean 4.37+ `Lean.mkCtorIdxImpl` for an inductive `indName` with universe
parameters `lvls`, result sort level `indSortLvl`, `arity` parameters and
indices, and parent `T.ctorIdx` type `parentTy`: every lambda binder domain and
`BinderInfo` matches `parentTy`'s corresponding `forallE` binder, the codomain
is `Nat`, and the body is literally
`getObjTagNat.{indSortLvl} (indName.{lvls} bvar_arity ... bvar_1) (bvar 0)`. -/
def isCtorIdxImplBody (indName : Name) (lvls : List Level) (arity : Nat)
    (indSortLvl : Level) (parentTy val : Expr) : Bool :=
  let expectedIndApp :=
    mkBVarAppList (.const indName lvls) ((List.range arity).map fun i => arity - i)
  go arity parentTy val expectedIndApp
where
  go : Nat → Expr → Expr → Expr → Bool
    | 0, .forallE _ pDom (.const `Nat []) pBi, .lam _ vDom body vBi,
        expectedIndApp =>
      pDom == vDom && pBi == vBi &&
        match body with
        | .app (.app (.const `getObjTagNat [tagLvl]) tyArg) (.bvar 0) =>
          tagLvl == indSortLvl && tyArg == expectedIndApp
        | _ => false
    | k + 1, .forallE _ pDom pBody pBi, .lam _ vDom vBody vBi,
        expectedIndApp =>
      pDom == vDom && pBi == vBi && go k pBody vBody expectedIndApp
    | _, _, _, _ => false

/-- Check that `parentTy` has the exact `indVal.numParams + indVal.numIndices`
outer `forallE` binder domains of `indVal.type`, followed by a scrutinee
binder of type `indVal.name.{lvls} bvar_{arity-1} ... bvar_0` and codomain
`Nat`. -/
def isCtorIdxParentType (indVal : InductiveVal) (parentTy : Expr) : Bool :=
  let lvls := indVal.levelParams.map .param
  let arity := indVal.numParams + indVal.numIndices
  let expectedScrutDom :=
    mkBVarAppList (.const indVal.name lvls)
      ((List.range arity).map fun i => arity - 1 - i)
  go arity indVal.type parentTy expectedScrutDom
where
  go : Nat → Expr → Expr → Expr → Bool
    | 0, .sort _, .forallE _ scrutDom (.const `Nat []) _, expectedScrutDom =>
      scrutDom == expectedScrutDom
    | k + 1, .forallE _ iDom iBody _, .forallE _ pDom pBody _, expectedScrutDom =>
      iDom == pDom && go k iBody pBody expectedScrutDom
    | _, _, _, _ => false

/-- Peel `n` leading `forallE` binders and return the remaining body. -/
private def stripNForalls : Nat → Expr → Option Expr
  | 0, e => some e
  | k + 1, .forallE _ _ body _ => stripNForalls k body
  | _, _ => none

/-- Check whether `e` is a canonical `T.casesOn` minor wrapper passed to
`T.rec` for constructor `cidx` (out of `numCtors`) with `numFields` fields:
either the bare `casesOn` minor parameter `bvar (numCtors - 1 - cidx)` (when
`T.rec` introduces no induction hypotheses), or `numFields + nIH` lambdas
applying `bvar (numCtors - 1 - cidx + numFields + nIH)` to the `numFields`
field binders `[numFields + nIH - 1, ..., nIH]`. -/
private def isCanonicalCasesOnMinor (numCtors cidx numFields : Nat)
    (e : Expr) : Bool :=
  let baseBVar := numCtors - 1 - cidx
  if e == .bvar baseBVar then
    true
  else
    let rec peel (depth : Nat) : Expr → Nat × Expr
      | .lam _ _ body _ => peel (depth + 1) body
      | body => (depth, body)
    let (totalLams, body) := peel 0 e
    if totalLams < numFields then
      false
    else
      let expected :=
        mkBVarAppList (.bvar (baseBVar + totalLams))
          ((List.range numFields).map fun j => totalLams - 1 - j)
      body == expected

/-- Verify that `T.casesOn` is Lean's canonical safe `.defnInfo` in module `m`
delegating directly to the kernel-generated `.recInfo` `T.rec` in module `m`
with exact parameter, motive, constructor-aligned minor, index, and scrutinee
wiring. Prevents a crafted `.olean` from replacing `T.casesOn` with a divergent
safe definition while preserving `T.ctorIdx`'s surface syntax. -/
def isCanonicalCasesOn (env : Environment) (m : Name)
    (indVal : InductiveVal) : Bool :=
  let casesName := .str indVal.name "casesOn"
  let recName := .str indVal.name "rec"
  match env.find? casesName, env.getModuleIdxFor? casesName,
      env.find? recName, env.getModuleIdxFor? recName with
  | some casesCi@(.defnInfo casesVal), some casesIdx,
      some (.recInfo recVal), some recIdx =>
    let k := indVal.ctors.length
    let p := indVal.numParams
    let q := indVal.numIndices
    let nmot := recVal.numMotives
    let nmin := recVal.numMinors
    let levelsOk :=
      match casesVal.levelParams with
      | motiveLvl :: rest =>
        rest == indVal.levelParams && !indVal.levelParams.contains motiveLvl &&
          recVal.levelParams == casesVal.levelParams
      | [] => false
    if env.header.moduleNames[casesIdx.toNat]? != some m ||
        env.header.moduleNames[recIdx.toNat]? != some m ||
        casesCi.isUnsafe || casesCi.isPartial ||
        recVal.k || recVal.all != indVal.all ||
        recVal.numParams != p || recVal.numIndices != q ||
        recVal.rules.length != k || nmot == 0 || nmin < k ||
        !levelsOk then
      false
    else
      let expectedMotiveSlot? : Option Nat :=
        match stripNForalls (p + nmot + nmin + q + 1) recVal.type with
        | some retTy =>
          match retTy.getAppFn with
          | .bvar b =>
            let base := nmin + q + 1
            if base <= b && b < base + nmot then
              some (nmot - 1 - (b - base))
            else
              none
          | _ => none
        | none => none
      match expectedMotiveSlot?,
          stripNLams (p + 1 + q + 1 + k) casesVal.value with
      | some motiveSlot, some casesBody =>
        match casesBody.getAppFn with
        | .const fnName fnLvls =>
          let rArgs := casesBody.getAppArgs
          if fnName != recName ||
              fnLvls != casesVal.levelParams.map .param ||
              rArgs.size != p + nmot + nmin + q + 1 then
            false
          else
            let paramsOk := (List.range p).all fun i =>
              rArgs[i]? == some (.bvar (p + q + k + 1 - i))
            let motiveOk :=
              rArgs[p + motiveSlot]? == some (.bvar (q + 1 + k))
            let indicesOk := (List.range q).all fun r =>
              rArgs[p + nmot + nmin + r]? == some (.bvar (q + k - r))
            let scrutOk :=
              rArgs[p + nmot + nmin + q]? == some (.bvar k)
            let minorsOk := (List.range k).all fun cidx =>
              match indVal.ctors[cidx]?, recVal.rules[cidx]? with
              | some ctorName, some rule =>
                match env.find? ctorName with
                | some (.ctorInfo ctorVal) =>
                  if ctorVal.induct != indVal.name ||
                      ctorVal.cidx != cidx ||
                      rule.ctor != ctorName ||
                      rule.nfields != ctorVal.numFields then
                    false
                  else
                    match stripNLams (p + nmot + nmin + rule.nfields) rule.rhs with
                    | some rhsBody =>
                      match rhsBody.getAppFn with
                      | .bvar b =>
                        if rule.nfields <= b && b < rule.nfields + nmin then
                          let minorIdx := rule.nfields + nmin - 1 - b
                          match rArgs[p + nmot + minorIdx]? with
                          | some rMinor =>
                            isCanonicalCasesOnMinor k cidx ctorVal.numFields rMinor
                          | none => false
                        else
                          false
                      | _ => false
                    | none => false
                | _ => false
              | _, _ => false
            paramsOk && motiveOk && indicesOk && scrutOk && minorsOk
        | _ => false
      | _, _ => false
  | _, _, _, _ => false

/-- Return `true` when `ci` is the compiler-generated `T.ctorIdx._impl`
auxiliary paired by Lean 4.37+ (`Lean/Meta/Constructions/CtorIdx.lean`) with a
safe, non-`Prop` multi-constructor inductive `T` in module `m`: foundation
`Init` `getObjTagNat` exists in `env`, `ci` is an `unsafe`, `.opaque`-hint
`.defnInfo` whose parent `T.ctorIdx` is a safe, non-partial, `.regular`-hint
`.defnInfo` in `m` with matching `type` (aligned to `indVal.type` and
`T params... indices... → Nat`), `levelParams`, canonical `T.casesOn`
delegating to kernel `T.rec`, and canonical `T.casesOn` constructor-index body,
and `ci.value` is literally
`fun params... indices... discr => getObjTagNat.{indSortLvl} (T ...) discr`. -/
def isPairedCtorIdxImpl (env : Environment) (m : Name) (ci : ConstantInfo) :
    Bool :=
  if !hasFoundationGetObjTagNat env then false
  else match ci with
  | .defnInfo v =>
    if v.safety != .unsafe || !(v.hints matches .opaque) then false
    else match ci.name with
      | .str parent@(.str indName "ctorIdx") "_impl" =>
        match env.find? indName, env.getModuleIdxFor? indName,
            env.find? parent, env.getModuleIdxFor? parent with
        | some (.inductInfo indVal), some indIdx,
            some parentCi@(.defnInfo parentVal), some pIdx =>
          match inductiveResultSortLevel? indVal.type with
          | some indSortLvl =>
            env.header.moduleNames[indIdx.toNat]? == some m &&
              env.header.moduleNames[pIdx.toNat]? == some m &&
              !indVal.isUnsafe && indVal.numCtors > 1 &&
              indSortLvl.isNeverZero &&
              indVal.levelParams == ci.levelParams &&
              !parentCi.isUnsafe && !parentCi.isPartial &&
              (parentVal.hints matches .regular _) &&
              ci.type == parentCi.type &&
              ci.levelParams == parentCi.levelParams &&
              isCtorIdxParentType indVal parentCi.type &&
              isCanonicalCasesOn env m indVal &&
              isCtorIdxParentBody env indVal parentCi.type parentVal.value &&
              isCtorIdxImplBody indName (indVal.levelParams.map .param)
                (indVal.numParams + indVal.numIndices) indSortLvl
                parentCi.type v.value
          | none => false
        | _, _, _, _ => false
      | _ => false
  | _ => false

/-- Return `true` when `(declName, implName)` is Lean 4.37+'s compiler-generated
`@[implemented_by T.ctorIdx._impl]` entry on `T.ctorIdx` in module `m`, backed
by a verified `isPairedCtorIdxImpl` declaration. -/
def isPairedCtorIdxImplementedBy (env : Environment) (m : Name)
    (declName implName : Name) : Bool :=
  implName == .str declName "_impl" &&
    (match env.getModuleIdxFor? implName with
     | some idx => env.header.moduleNames[idx.toNat]? == some m
     | none => false) &&
    (env.find? implName).any (isPairedCtorIdxImpl env m)

/-- Verify that a companion `.olean` / `.olean.server` constant `compCi` matches
its `.olean.private` counterpart `privCi`: either full structural equality of a
non-`unsafe` constant (`!compCi.isUnsafe && sameConstantShape privCi compCi`)
or, under `isMod = true`, Lean's module-system body erasure of a non-`unsafe`
`.thmInfo` / `.defnInfo` / `.opaqueInfo` to `.axiomInfo ax` with identical
`name`, `levelParams`, and `type` and `ax.isUnsafe == privCi.isPartial`
(`https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/AddDecl.lean#L113-L127`,
which maps `DefinitionSafety.partial`—such as a non-`@[expose]` recursive
definition's `<f>._unsafe_rec` auxiliary—to `AxiomVal.isUnsafe = true`).
When `allowCtorIdxImpl` is `true` (strictly for verified `isPairedCtorIdxImpl`
constants), `privCi.isUnsafe` is permitted and `compCi` must match either
structurally or as an erased `isUnsafe = true` `.axiomInfo` header. -/
def isValidCompanionConstant (isMod : Bool) (privCi compCi : ConstantInfo)
    (allowCtorIdxImpl : Bool := false) : Bool :=
  if allowCtorIdxImpl then
    sameConstantShape privCi compCi ||
      (isMod && match privCi, compCi with
        | .defnInfo _, .axiomInfo ax =>
          ax.isUnsafe &&
            compCi.name == privCi.name &&
            compCi.levelParams == privCi.levelParams &&
            compCi.type == privCi.type
        | _, _ => false)
  else
    !privCi.isUnsafe && (
      (!compCi.isUnsafe && sameConstantShape privCi compCi) ||
      (isMod && match privCi, compCi with
        | .thmInfo _, .axiomInfo ax
        | .defnInfo _, .axiomInfo ax
        | .opaqueInfo _, .axiomInfo ax =>
          ax.isUnsafe == privCi.isPartial &&
            compCi.name == privCi.name &&
            compCi.levelParams == privCi.levelParams &&
            compCi.type == privCi.type
        | _, _ => false))

/-! ## Explicit raw-`UInt64` cached-metadata validation -/

/-- Pointer-identity memoization sets used while validating cached `Name.hash`,
`Level.data`, and `Expr.data` words.

Standard `Std.HashSet` instances hash and compare via the very cached fields
under inspection and could skip a distinct heap node whose structural twin had
valid metadata. Keying strictly on physical pointer identity (`PtrSet`) checks
every distinct deserialized object while keeping shared DAG traversal linear. -/
private unsafe structure CachedMetaMemo where
  names : PtrSet Name := mkPtrSet
  levels : PtrSet Level := mkPtrSet
  exprs : PtrSet Expr := mkPtrSet

/-- Recompute `Name.hash` from validated children and fail closed on any
raw-`UInt64` bit mismatch against the stored computed field.

The formulas mirror pinned Lean `Init/Prelude.lean` (`Name.hash`). We compare
raw `UInt64` words rather than performing a structural pattern-match rebuild
because Lean's compiler can optimize non-recursive match-and-reconstruct
branches into constructor reuse (returning the original heap pointer and
preserving tampered cached words). -/
private unsafe def validateNameCachedHash (ref : IO.Ref CachedMetaMemo)
    (ctx : String) : Name → IO Unit
  | n => do
    -- Use `modifyGet` (never `ref.get` + `ref.set`) so `CachedMetaMemo` keeps
    -- reference count 1 and `PtrSet.insert` mutates in place in O(1).
    if (← ref.modifyGet fun st => (st.names.contains n, st)) then
      return ()
    let expected : UInt64 ← match n with
      | .anonymous => pure (.ofNatLT 1723 (of_decide_eq_true rfl))
      | .str p s =>
        validateNameCachedHash ref ctx p
        pure (mixHash p.hash s.hash)
      | .num p v =>
        validateNameCachedHash ref ctx p
        let vHash : UInt64 :=
          if h : v < UInt64.size then
            UInt64.ofNatLT v h
          else
            UInt64.ofNatLT 17 (of_decide_eq_true rfl)
        pure (mixHash p.hash vHash)
    unless expected == n.hash do
      throw <| IO.userError
        s!"cached metadata mismatch in {ctx}: Name.hash expected {expected}, found {n.hash}"
    ref.modify fun st => { st with names := st.names.insert n }

/-- Recompute `Level.data` from validated children and fail closed on any
raw-`UInt64` mismatch against the stored computed field (`Lean/Level.lean`). -/
private unsafe def validateLevelCachedData (ref : IO.Ref CachedMetaMemo)
    (ctx : String) : Level → IO Unit
  | l => do
    if (← ref.modifyGet fun st => (st.levels.contains l, st)) then
      return ()
    let expected : Level.Data ← match l with
      | .zero => pure (Level.mkData 2221 0 false false)
      | .mvar mvarId =>
        validateNameCachedHash ref ctx mvarId.name
        pure (Level.mkData (mixHash 2237 (hash mvarId)) 0 true false)
      | .param name =>
        validateNameCachedHash ref ctx name
        pure (Level.mkData (mixHash 2239 (hash name)) 0 false true)
      | .succ u =>
        validateLevelCachedData ref ctx u
        pure (Level.mkData (mixHash 2243 u.data.hash) (u.data.depth.toNat + 1)
          u.data.hasMVar u.data.hasParam)
      | .max u v =>
        validateLevelCachedData ref ctx u
        validateLevelCachedData ref ctx v
        pure (Level.mkData (mixHash 2251 (mixHash u.data.hash v.data.hash))
          (Nat.max u.data.depth.toNat v.data.depth.toNat + 1)
          (u.data.hasMVar || v.data.hasMVar)
          (u.data.hasParam || v.data.hasParam))
      | .imax u v =>
        validateLevelCachedData ref ctx u
        validateLevelCachedData ref ctx v
        pure (Level.mkData (mixHash 2267 (mixHash u.data.hash v.data.hash))
          (Nat.max u.data.depth.toNat v.data.depth.toNat + 1)
          (u.data.hasMVar || v.data.hasMVar)
          (u.data.hasParam || v.data.hasParam))
    let expectedBits : UInt64 := expected
    let actualBits : UInt64 := l.data
    unless expectedBits == actualBits do
      throw <| IO.userError
        s!"cached metadata mismatch in {ctx}: Level.data expected {expectedBits}, found {actualBits}"
    ref.modify fun st => { st with levels := st.levels.insert l }

/-- Validate `Name` hashes embedded in `Expr.mdata` key-value metadata. -/
private unsafe def validateMDataCachedNames (ref : IO.Ref CachedMetaMemo)
    (ctx : String) (m : MData) : IO Unit := do
  for (k, v) in m.entries do
    validateNameCachedHash ref ctx k
    if let .ofName n := v then
      validateNameCachedHash ref ctx n

/-- Freshly compute `Expr.data` for each `Expr` constructor from validated
child fields using the active Lean toolchain's own `Expr` computed-field
constructors.

Each helper is `@[noinline]` and receives only unpacked fields (never the
deserialized parent `Expr`), preventing Lean's compiler from reusing the parent
heap object and preserving a tampered cached `Expr.data` word while staying
portable across Lean releases whose `Expr.mkData` hash width/mixing changes. -/
@[noinline] private def freshExprConstData (n : Name) (lvls : List Level) : Expr.Data :=
  (Expr.const n lvls).data

@[noinline] private def freshExprBVarData (idx : Nat) : Expr.Data :=
  (Expr.bvar idx).data

@[noinline] private def freshExprSortData (lvl : Level) : Expr.Data :=
  (Expr.sort lvl).data

@[noinline] private def freshExprFVarData (fvarId : FVarId) : Expr.Data :=
  (Expr.fvar fvarId).data

@[noinline] private def freshExprMVarData (mvarId : MVarId) : Expr.Data :=
  (Expr.mvar mvarId).data

@[noinline] private def freshExprMDataData (m : MData) (body : Expr) : Expr.Data :=
  (Expr.mdata m body).data

@[noinline] private def freshExprProjData (s : Name) (i : Nat) (body : Expr) : Expr.Data :=
  (Expr.proj s i body).data

@[noinline] private def freshExprAppData (f a : Expr) : Expr.Data :=
  (Expr.app f a).data

@[noinline] private def freshExprLamData (n : Name) (t b : Expr) (bi : BinderInfo) : Expr.Data :=
  (Expr.lam n t b bi).data

@[noinline] private def freshExprForallEData (n : Name) (t b : Expr) (bi : BinderInfo) :
    Expr.Data :=
  (Expr.forallE n t b bi).data

@[noinline] private def freshExprLetEData (n : Name) (t v b : Expr) (nondep : Bool) : Expr.Data :=
  (Expr.letE n t v b nondep).data

@[noinline] private def freshExprLitData (l : Literal) : Expr.Data :=
  (Expr.lit l).data

/-- Recompute `Expr.data` from validated children via the toolchain-portable
`@[noinline] freshExpr*Data` helpers and fail closed on any raw-`UInt64`
mismatch against the stored computed field (`Lean/Expr.lean`).

Every cached bit packed by the active Lean toolchain's `Expr.Data` layout
(hash, `approxDepth`, `hasFVar`, `hasExprMVar`, `hasLevelMVar`,
`hasLevelParam`, and `looseBVarRange`) is checked by comparing the exact
64-bit `UInt64` word. -/
private unsafe def validateExprCachedData (ref : IO.Ref CachedMetaMemo)
    (ctx : String) : Expr → IO Unit
  | e => do
    if (← ref.modifyGet fun st => (st.exprs.contains e, st)) then
      return ()
    let expected : Expr.Data ← match e with
      | .const n lvls =>
        validateNameCachedHash ref ctx n
        for lvl in lvls do
          validateLevelCachedData ref ctx lvl
        pure (freshExprConstData n lvls)
      | .bvar idx =>
        pure (freshExprBVarData idx)
      | .sort lvl =>
        validateLevelCachedData ref ctx lvl
        pure (freshExprSortData lvl)
      | .fvar fvarId =>
        validateNameCachedHash ref ctx fvarId.name
        pure (freshExprFVarData fvarId)
      | .mvar mvarId =>
        validateNameCachedHash ref ctx mvarId.name
        pure (freshExprMVarData mvarId)
      | .mdata m body =>
        validateMDataCachedNames ref ctx m
        validateExprCachedData ref ctx body
        pure (freshExprMDataData m body)
      | .proj s i body =>
        validateNameCachedHash ref ctx s
        validateExprCachedData ref ctx body
        pure (freshExprProjData s i body)
      | .app f a =>
        validateExprCachedData ref ctx f
        validateExprCachedData ref ctx a
        pure (freshExprAppData f a)
      | .lam n t b bi =>
        validateNameCachedHash ref ctx n
        validateExprCachedData ref ctx t
        validateExprCachedData ref ctx b
        pure (freshExprLamData n t b bi)
      | .forallE n t b bi =>
        validateNameCachedHash ref ctx n
        validateExprCachedData ref ctx t
        validateExprCachedData ref ctx b
        pure (freshExprForallEData n t b bi)
      | .letE n t v b nondep =>
        validateNameCachedHash ref ctx n
        validateExprCachedData ref ctx t
        validateExprCachedData ref ctx v
        validateExprCachedData ref ctx b
        pure (freshExprLetEData n t v b nondep)
      | .lit l =>
        pure (freshExprLitData l)
    let expectedBits : UInt64 := expected
    let actualBits : UInt64 := e.data
    unless expectedBits == actualBits do
      throw <| IO.userError
        s!"cached metadata mismatch in {ctx}: Expr.data expected {expectedBits}, found {actualBits}"
    ref.modify fun st => { st with exprs := st.exprs.insert e }

/-- Validate every cached `Name.hash`, `Level.data`, and `Expr.data` word
reachable inside a `ConstantInfo` (name, level parameters, type, value,
inductive/constructor metadata, and recursor rules). -/
private unsafe def validateConstantInfoCachedMetadata
    (ref : IO.Ref CachedMetaMemo) (ci : ConstantInfo) : IO Unit := do
  let ctx := s!"declaration {ci.name}"
  validateNameCachedHash ref ctx ci.name
  for lp in ci.levelParams do
    validateNameCachedHash ref ctx lp
  validateExprCachedData ref ctx ci.type
  match ci with
  | .defnInfo v =>
    validateExprCachedData ref ctx v.value
    for a in v.all do validateNameCachedHash ref ctx a
  | .thmInfo v =>
    validateExprCachedData ref ctx v.value
    for a in v.all do validateNameCachedHash ref ctx a
  | .opaqueInfo v =>
    validateExprCachedData ref ctx v.value
    for a in v.all do validateNameCachedHash ref ctx a
  | .inductInfo v =>
    for a in v.all do validateNameCachedHash ref ctx a
    for c in v.ctors do validateNameCachedHash ref ctx c
  | .ctorInfo v =>
    validateNameCachedHash ref ctx v.induct
  | .recInfo v =>
    for a in v.all do validateNameCachedHash ref ctx a
    for r in v.rules do
      validateNameCachedHash ref ctx r.ctor
      validateExprCachedData ref ctx r.rhs
  | .axiomInfo _ | .quotInfo _ => pure ()

private unsafe def validateConstantsCachedMetadataImpl
    (constants : Array ConstantInfo) : IO Unit := do
  let ref ← IO.mkRef ({} : CachedMetaMemo)
  for ci in constants do
    validateConstantInfoCachedMetadata ref ci

/-- Validate every cached `Name.hash`, `Level.data`, and `Expr.data` word across
`constants` using pointer-identity memoization. Fails closed on any single-bit
discrepancy before declarations reach kernel replay. -/
@[implemented_by validateConstantsCachedMetadataImpl]
def validateConstantsCachedMetadata (_constants : Array ConstantInfo) : IO Unit :=
  throw <| IO.userError
    "cached metadata validator requires runtime implementation"

private unsafe def validateNamesCachedHashImpl
    (ctx : String) (names : Array Name) : IO Unit := do
  let ref ← IO.mkRef ({} : CachedMetaMemo)
  for n in names do
    validateNameCachedHash ref ctx n

/-- Validate every cached `Name.hash` word across `names` using
pointer-identity memoization. Used to check deserialized `ConstTrie` keys on
Lean 4.37+. -/
@[implemented_by validateNamesCachedHashImpl]
def validateNamesCachedHash (_ctx : String) (_names : Array Name) : IO Unit :=
  throw <| IO.userError
    "cached name-hash validator requires runtime implementation"

/-- Elaborator-selected check ensuring Lean 4.37+'s deserialized
`ModuleData.constTrie?` and `ModuleData.extraConstTrie?` match the validated
`constNames`/`constants` and `extraConstNames` arrays structurally on every
`.olean` part and carry intact raw `Name.hash`, `Level.data`, and `Expr.data`
cached metadata words on every deserialized trie key and `ConstantInfo` leaf
(and statically asserting the 5-field `ModuleData.mk` layout on Lean 4.35
where `Lean.ConstTrie` does not exist). -/
elab "checkModuleDataTries" m:term:max data:term:max eqCi:term:max
    valConsts:term:max valNames:term:max failFn:term:max : term => do
  let env ← Lean.getEnv
  if env.contains `Lean.ConstTrie then
    let stx ← `(show IO Unit from do
      let md : ModuleData := $data
      let eqCiFn : ConstantInfo → ConstantInfo → Bool := $eqCi
      let valConstsFn : Array ConstantInfo → IO Unit := $valConsts
      let valNamesFn : String → Array Name → IO Unit := $valNames
      let failIt : String → IO Unit := $failFn
      let eqTrie {α : Type} (eqVal : α → α → Bool)
          (a b : ConstTrie α) : Bool := Id.run do
        let mut stack : List (ConstTrie α × ConstTrie α) := [(a, b)]
        while !stack.isEmpty do
          let (t1, t2) :: rest := stack | break
          stack := rest
          match t1, t2 with
          | .leaf k1 v1, .leaf k2 v2 =>
            if k1 != k2 || !eqVal v1 v2 then return false
          | .inner k1 c1, .inner k2 c2 =>
            if k1 != k2 || c1.size != c2.size then return false
            for i in [:c1.size] do
              stack := (c1[i]!, c2[i]!) :: stack
          | .node k1 v1 c1, .node k2 v2 c2 =>
            if k1 != k2 || !eqVal v1 v2 || c1.size != c2.size then return false
            for i in [:c1.size] do
              stack := (c1[i]!, c2[i]!) :: stack
          | _, _ => return false
        return true
      let collectTrie {α : Type} (t : ConstTrie α) : Array Name × Array α := Id.run do
        let mut stack : List (ConstTrie α) := [t]
        let mut keys : Array Name := #[]
        let mut vals : Array α := #[]
        while !stack.isEmpty do
          let cur :: rest := stack | break
          stack := rest
          match cur with
          | .leaf k v =>
            keys := keys.push k
            vals := vals.push v
          | .inner k cs =>
            keys := keys.push k
            for c in cs do
              stack := c :: stack
          | .node k v cs =>
            keys := keys.push k
            vals := vals.push v
            for c in cs do
              stack := c :: stack
        return (keys, vals)
      match md.constTrie? with
      | none =>
        failIt s!"missing ModuleData constTrie in {$m}"
      | some ct =>
        let expected := ConstTrie.ofArrays md.constNames md.constants
        unless eqTrie eqCiFn ct expected do
          failIt s!"mismatched ModuleData constTrie in {$m}"
        let (ctKeys, ctVals) := collectTrie ct
        valNamesFn s!"constTrie {$m}" ctKeys
        valConstsFn ctVals
      match md.extraConstTrie? with
      | none =>
        failIt s!"missing ModuleData extraConstTrie in {$m}"
      | some ect =>
        let expected := ConstTrie.ofNames md.extraConstNames
        unless eqTrie (fun _ _ => true) ect expected do
          failIt s!"mismatched ModuleData extraConstTrie in {$m}"
        let (ectKeys, _) := collectTrie ect
        valNamesFn s!"extraConstTrie {$m}" ectKeys)
    Lean.Elab.Term.elabTerm stx (some (mkApp (mkConst ``IO) (mkConst ``Unit)))
  else
    let stx ← `(show IO Unit from do
      let _ : Bool → Array Import → Array Name → Array ConstantInfo →
          Array Name → Array (Name × Array EnvExtensionEntry) → ModuleData :=
        @ModuleData.mk
      let _ := ($m : Name)
      let _ := ($data : ModuleData)
      let _ := ($eqCi : ConstantInfo → ConstantInfo → Bool)
      let _ := ($valConsts : Array ConstantInfo → IO Unit)
      let _ := ($valNames : String → Array Name → IO Unit)
      let _ := ($failFn : String → IO Unit)
      pure ())
    Lean.Elab.Term.elabTerm stx (some (mkApp (mkConst ``IO) (mkConst ``Unit)))

/-- Verify that any serialized lookup tries (`constTrie?`, `extraConstTrie?`)
carried by `data` on Lean 4.37+ match `data.constNames`/`data.constants` and
`data.extraConstNames` structurally and pass raw cached-metadata validation on
every deserialized trie key and `ConstantInfo` copy, failing closed on any
forged or tampered trie entry. -/
def validateModuleDataTries (m : Name) (data : ModuleData) : IO Unit :=
  checkModuleDataTries m data sameStrictConstantShape
    validateConstantsCachedMetadata validateNamesCachedHash fail

/-- Verify one module's serialized `.olean` `constNames`/`constants` pairs:
exact list equality and zero intra-module duplicate constant names (key parity
and non-anonymity are enforced at import by `verifyCheckedEnvKeys`). -/
def verifyModuleHeaderInventory (m : Name) (data : ModuleData)
    (invLabel : String := "inventory")
    (dupLabel : String := "declaration") : IO Unit := do
  unless data.constNames == data.constants.map ConstantInfo.name do
    fail s!"invalid {invLabel} {m}"
  let mut modSeen : NameSet := {}
  for ci in data.constants do
    if modSeen.contains ci.name then
      fail s!"duplicate {dupLabel} {ci.name}"
    modSeen := modSeen.insert ci.name
  validateModuleDataTries m data

/-- Reject any `extraConstNames` entry `n` that is absent from the module's
constant inventory (`modConsts`) yet present in `env.checked.get`, regardless
of which module owns `n` in `const2ModIdx`. -/
def checkExtraConstNoCheckedCollision (env : Environment)
    (modConsts : NameSet) (n : Name) : IO Unit := do
  if !modConsts.contains n && (env.checked.get.find? n).isSome then
    fail s!"uninventoried kernel compiler helper {n}"

/-- Return `true` when `n` is defined in an imported module whose role in
`roles` satisfies `pred`. -/
def constHasRole (env : Environment) (roles : Std.HashMap Name ρ)
    (pred : ρ → Bool) (n : Name) : Bool :=
  match env.getModuleIdxFor? n with
  | some idx =>
    match env.header.modules[idx]? with
    | some mod =>
      match roles.get? mod.module with
      | some role => pred role
      | none => false
    | none => false
  | none => false

/-- Collect every pattern-matcher name recorded in `Meta.Match.Extension` across
all `.olean` modules loaded in `env` (populated by `finalizeImport` even with
`loadExts := false`). -/
def collectAllMatchers (env : Environment) : NameSet := Id.run do
  let mut matchers : NameSet := {}
  for modIdx in Array.range env.header.moduleData.size do
    for entry in
        Lean.Meta.Match.Extension.extension.getModuleEntries env modIdx do
      matchers := matchers.insert entry.name
  return matchers

/-- Return `true` when `s` is non-empty and consists strictly of `pfx`
followed by one or more ASCII decimal digits (`_auto_<N>`,
`_sparseCasesOn_<N>`). -/
def isDigitsAfterPrefix (pfx s : String) : Bool :=
  match s.dropPrefix? pfx with
  | some rest => !rest.isEmpty && rest.all Char.isDigit
  | none => false

/-- Return `true` when `s` is `_auto_` followed by one or more `_`-separated
non-empty ASCII decimal digit segments (`_auto_<N>`, `_auto_<N>_<M>` from
`mkChild`). -/
def isAutoDigitsSuffix (s : String) : Bool :=
  match s.dropPrefix? "_auto_" with
  | some rest =>
    let parts := rest.copy.splitOn "_"
    !parts.isEmpty && parts.all fun seg => !seg.isEmpty && seg.all Char.isDigit
  | none => false

/-- Return `true` when `n` (ignoring `_root_` and `_private.<mod>.<idx>.`) ends
with Lean's `declareTacticSyntax` auxiliary suffix `_auto_<N>(_M)*` or
structure-field default-tactic suffix `_autoParam`. -/
def isAutoParamAuxName (n : Name) : Bool :=
  match stripRootAndPrivatePrefixes n with
  | .str _ "_autoParam" => true
  | .str _ seg => isAutoDigitsSuffix seg
  | _ => false

/-- Namespaces and exact declarations under `Lean.*` that host pure `Init.*`
compiler-generated proof, logic, arithmetic, or `while`-loop unfolding helpers
(never metaprogramming, I/O, or compiler APIs). -/
def isAllowedRepoLeanHelperName (u : Name) : Bool :=
  u.getRoot == `Lean &&
    ([`Lean.injEq_helper, `Lean.Arrow, `Lean.arrow_congr,
      `Lean.arrow_congr_left, `Lean.arrow_congr_right, `Lean.arrow_true,
      `Lean.arrow_true_congr, `Lean.true_arrow, `Lean.true_arrow_congr,
      `Lean.true_arrow_congr_left, `Lean.true_arrow_congr_right,
      `Lean.false_arrow, `Lean.false_arrow_congr,
      `Lean.instForInLoopUnitOfMonad, `Lean.instGetElemRArrayNatTrue].contains u ||
      [`Lean.Loop, `Lean.Order, `Lean.Grind, `Lean.Omega,
        `Lean.RArray, `Lean.Data.AC, `Lean.Sym].any fun pre =>
        u == pre || pre.isPrefixOf u)

/-- Return `true` when `n` is an `Init.*`-declared, non-`unsafe`, non-`opaque`
pure helper in `isAllowedRepoLeanHelperName` whose type references neither
effectful roots nor any `Lean.*` constant outside `isAllowedRepoLeanHelperName`
(excluding parser descriptors, unexpanders, macro rules, `._autoParam` helpers,
and `IO` order instances). -/
def isAllowedRepoLeanHelper (env : Environment) (n : Name) : Bool :=
  let u := stripRootAndPrivatePrefixes n
  if hasMalformedRootOrPrivate u || !isAllowedRepoLeanHelperName u ||
      isAutoParamAuxName n then
    false
  else
    let fromInit := match env.getModuleIdxFor? n with
      | some idx =>
        match env.header.moduleNames[idx.toNat]? with
        | some mod => mod.getRoot == `Init
        | none => false
      | none => false
    if !fromInit then
      false
    else
      match env.find? n with
      | some ci =>
        !ci.isUnsafe && !(ci matches .opaqueInfo _) &&
          !(collectExprConsts [ci.type]).any fun c =>
            let cu := stripRootAndPrivatePrefixes c
            hasMalformedRootOrPrivate cu ||
              forbiddenPureRootNamespaces.contains cu.getRoot ||
              (cu.getRoot == `Lean && !isAllowedRepoLeanHelperName cu)
      | none => false

/-- Return `true` when `n` is the `Init.GetElem` constant `List.get!Internal`,
which `Lean.Meta.mkStringLitNeProof` (`simp` on distinct `String` literals)
synthesizes inside proof-irrelevant `.thmInfo` proof values:
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Meta/StringLitProof.lean#L55-L62
Admitted strictly inside `.thmInfo` proof values—never in surface syntax,
declaration types, executable `.defnInfo` bodies, `autoParam` tactics, or
`export` aliases. -/
def isAllowedRepoThmProofConst (env : Environment) (n : Name) : Bool :=
  n == ``List.get!Internal &&
    match env.getModuleIdxFor? n with
    | some idx => env.header.moduleNames[idx.toNat]? == some `Init.GetElem
    | none => false

/-- Return `true` when `n` references any `Lean.*` declaration (other than
`isAllowedRepoLeanHelper`), `Init.System.*`, `Init.Meta.*`, `Std.Internal.UV.*`,
`Std.Async.*`, `Std.Http.*`, `Dynlib`, effectful root namespaces, `autoParam`,
`forbiddenPureIdentifiers`, or `isForbiddenRepoPanicRef` (admitting
`isAllowedRepoThmProofConst` strictly when `inThmProofValue` is `true`). -/
def isForbiddenRepoMetaConst (env : Environment) (n : Name)
    (inThmProofValue : Bool := false) : Bool :=
  if isAllowedRepoLeanHelper env n ||
      (inThmProofValue && isAllowedRepoThmProofConst env n) then
    false
  else
    let u := stripRootAndPrivatePrefixes n
    hasMalformedRootOrPrivate u ||
      forbiddenPureIdentifiers.contains u || isForbiddenRepoPanicRef u ||
      u == `autoParam ||
      u == `Init.Meta || (`Init.Meta).isPrefixOf u ||
      isForbiddenPureNamespace u (banLeanRoot := true)

private def mkStrArity? : Name → Option Nat
  | ``Lean.Name.mkStr1 => some 1
  | ``Lean.Name.mkStr2 => some 2
  | ``Lean.Name.mkStr3 => some 3
  | ``Lean.Name.mkStr4 => some 4
  | ``Lean.Name.mkStr5 => some 5
  | ``Lean.Name.mkStr6 => some 6
  | ``Lean.Name.mkStr7 => some 7
  | ``Lean.Name.mkStr8 => some 8
  | _ => none

/-- Decode a pure `Nat` literal encoded either as a raw `.lit (.natVal n)` or as
the `OfNat.ofNat.{0} Nat (nat_lit n) (instOfNatNat (nat_lit n))` term emitted by
`Lean.mkNatLit` / `ToExpr Nat`. -/
private def decodePureAutoNat? : Expr → Option Nat
  | .lit (.natVal n) => some n
  | .app (.app (.app (.const ``OfNat.ofNat [.zero]) (.const ``Nat []))
      (.lit (.natVal n)))
      (.app (.const ``instOfNatNat []) (.lit (.natVal m))) =>
    if n == m then some n else none
  | _ => none

/-- Decode only pure literal `Name` constructor trees emitted by
`ToExpr Name`. -/
private partial def decodePureAutoName? (e : Expr) : Option Name := do
  match e with
  | .const ``Lean.Name.anonymous [] => return .anonymous
  | .app (.app (.const ``Lean.Name.str []) p) (.lit (.strVal s)) =>
    return .str (← decodePureAutoName? p) s
  | .app (.app (.const ``Lean.Name.num []) p) nE =>
    return .num (← decodePureAutoName? p) (← decodePureAutoNat? nE)
  | _ =>
    let .const fn [] := e.getAppFn | none
    let arity ← mkStrArity? fn
    let args := e.getAppArgs
    guard (args.size == arity)
    let mut acc : Name := .anonymous
    for a in args do
      let .lit (.strVal s) := a | none
      acc := .str acc s
    return acc

private partial def decodePureStringList? (e : Expr) : Option (List String) := do
  match e with
  | .app (.const ``List.nil [.zero]) (.const ``String []) => return []
  | .app (.app (.app (.const ``List.cons [.zero]) (.const ``String []))
      (.lit (.strVal s))) tl =>
    return s :: (← decodePureStringList? tl)
  | _ => none

private partial def decodePurePreresolvedList? (e : Expr) :
    Option (List Syntax.Preresolved) := do
  match e with
  | .app (.const ``List.nil [.zero]) (.const ``Lean.Syntax.Preresolved []) =>
    return []
  | .app (.app (.app (.const ``List.cons [.zero])
      (.const ``Lean.Syntax.Preresolved [])) hd) tl =>
    let item ← match hd with
      | .app (.const ``Lean.Syntax.Preresolved.namespace []) nsE =>
        some (Syntax.Preresolved.namespace (← decodePureAutoName? nsE))
      | .app (.app (.const ``Lean.Syntax.Preresolved.decl []) dE) lsE =>
        some (Syntax.Preresolved.decl (← decodePureAutoName? dE)
          (← decodePureStringList? lsE))
      | _ => none
    return item :: (← decodePurePreresolvedList? tl)
  | _ => none

mutual
private partial def decodePureSyntaxArray? (e : Expr) :
    Option (Array Syntax) := do
  match e with
  | .app (.const ``Array.empty [.zero]) (.const ``Lean.Syntax []) =>
    return #[]
  | .app (.app (.app (.const ``Array.push [.zero]) (.const ``Lean.Syntax [])) arrE)
      elemE =>
    let arr ← decodePureSyntaxArray? arrE
    let elem ← decodePureAutoSyntax? elemE
    return arr.push elem
  | _ => none

/-- Decode only pure literal `Syntax` constructor trees emitted by
`Lean.Elab.Term.quoteAutoTactic` (`Syntax.node`, `Syntax.ident`, `mkAtom`,
`SourceInfo.none`, `Array.empty`, `Array.push`, literal `Name`/`String`). -/
private partial def decodePureAutoSyntax? (e : Expr) : Option Syntax := do
  match e with
  | .app (.const ``Lean.mkAtom []) (.lit (.strVal val)) =>
    return Lean.mkAtom val
  | .app (.app (.app (.app (.const ``Lean.Syntax.ident [])
      (.const ``Lean.SourceInfo.none []))
      (.app (.const ``String.toRawSubstring []) (.lit (.strVal raw))))
      valE) prereE =>
    let val ← decodePureAutoName? valE
    let prere ← decodePurePreresolvedList? prereE
    return .ident .none (String.toRawSubstring raw) val prere
  | .app (.app (.app (.const ``Lean.Syntax.node [])
      (.const ``Lean.SourceInfo.none [])) kindE) argsE =>
    let k ← decodePureAutoName? kindE
    let args ← decodePureSyntaxArray? argsE
    return .node .none k args
  | _ => none
end

/-- Extract the shallowest `_private.<Mod>.0` module name from `n`, returning
`none` if `n` does not begin with a well-formed `_private.<Mod>.0` prefix. -/
private def shallowPrivateModule? (n : Name) : Option Name :=
  let rec go : Name → Option Name
    | .anonymous => none
    | .num p 0 =>
      match go p with
      | some m => some m
      | none =>
        if p.getRoot == privateHeader && p != privateHeader then
          some (p.replacePrefix privateHeader .anonymous)
        else
          none
    | .num p _ => go p
    | .str p _ => go p
  go n

private partial def inspectDecodedAutoPreresolved (stx : Syntax) : IO Unit := do
  match stx with
  | .ident _ _ val preresolved =>
    for pr in preresolved do
      let targets := match pr with
        | .namespace ns => [ns]
        | .decl d _ => [d]
      for cand in targets do
        let c0 := stripLeadingRootPrefix cand
        let hasEmbeddedRootOrScope :=
          c0.isAnonymous || c0.hasMacroScopes ||
            c0.components.any (· == rootNamespace)
        let privModForbidden :=
          if isPrivateName c0 then
            match shallowPrivateModule? c0, privatePrefix? c0 with
            | some mod, some (.num _ 0) =>
              let inner := stripLeadingRootPrefix (privateToUserName c0)
              isPrivateName inner || inner.getRoot == privateHeader ||
                hasMalformedRootOrPrivate (stripRootAndPrivatePrefixes c0) ||
                isForbiddenPureImport mod ||
                isForbiddenPureNamespace mod (banLeanRoot := true)
            | _, _ => true
          else
            c0.getRoot == privateHeader
        let u := stripRootAndPrivatePrefixes c0
        if hasEmbeddedRootOrScope || privModForbidden ||
            forbiddenPureIdentifiers.contains u ||
            isForbiddenRepoPanicRef u ||
            u == `autoParam || u == `optParam ||
            isForbiddenPureNamespace u (banLeanRoot := true) then
          fail s!"disallowed reference {val}"
  | .node _ _ args =>
    for a in args do
      inspectDecodedAutoPreresolved a
  | _ => pure ()

/-- Verify that an expression `rootExpr` inside non-`_auto_` constant `cName`
uses `autoParam` strictly in complete 2-argument `(autoParam dom tac)` form
where `tac` is an authenticated `_auto_<N>` / `_autoParam` constant from
`theory/`/`correspondence/` or `.foundation`, and contains zero unguarded
references to `autoParam`, `_auto_<N>`, `Lean.Syntax*`, `Lean.Name*`,
`Lean.Elab*`, `Lean.Macro*`, or `Init.System*`. -/
private partial def checkRepoExprAutoAndMeta (env : Environment)
    (validatedAutos : NameSet) (isFoundationAuto : Name → Bool)
    (modName cName : Name) (rootExpr : Expr)
    (inThmProofValue : Bool := false) : IO Unit := do
  let used := rootExpr.getUsedConstants
  let hasAuto := used.any fun n =>
    isAutoParamConst n || validatedAutos.contains n ||
      (isAutoParamAuxName n && isFoundationAuto n)
  if !hasAuto then
    for n in used do
      if isForbiddenRepoMetaConst env n inThmProofValue then
        fail (s!"disallowed reference {n} in compiled declaration " ++
          s!"{cName} ({modName})")
    if let some (.proj s _ _) := rootExpr.find? (fun
        | .proj s _ _ => isForbiddenRepoMetaConst env s inThmProofValue
        | _ => false) then
      fail (s!"disallowed reference {s} in compiled declaration " ++
        s!"{cName} ({modName})")
    return ()
  let mut seen : Std.HashSet Expr := {}
  let mut stack : List Expr := [rootExpr]
  while !stack.isEmpty do
    let e :: rest := stack | break
    stack := rest
    if seen.contains e then
      continue
    seen := seen.insert e
    match e with
    | .app (.app (.const ``autoParam [_]) dom) (.const tacName []) =>
      unless validatedAutos.contains tacName ||
          (isAutoParamAuxName tacName && isFoundationAuto tacName) do
        fail s!"disallowed autoParam tactic {tacName} in {cName} ({modName})"
      stack := dom :: stack
    | .const n _ =>
      if isAutoParamConst n then
        fail s!"malformed autoParam application in {cName} ({modName})"
      if validatedAutos.contains n ||
          (isAutoParamAuxName n && isFoundationAuto n) then
        fail (s!"disallowed direct reference to autoParam tactic {n} in " ++
          s!"{cName} ({modName})")
      if isForbiddenRepoMetaConst env n inThmProofValue then
        fail s!"disallowed reference {n} in compiled declaration {cName} ({modName})"
    | .app a b | .forallE _ a b _ | .lam _ a b _ =>
      stack := a :: b :: stack
    | .letE _ t v b _ =>
      stack := t :: v :: b :: stack
    | .mdata _ b =>
      stack := b :: stack
    | .proj s _ b =>
      if isForbiddenRepoMetaConst env s inThmProofValue then
        fail s!"disallowed reference {s} in compiled declaration {cName} ({modName})"
      stack := b :: stack
    | .bvar _ | .fvar _ | .mvar _ | .sort _ | .lit _ => pure ()

private partial def hasRepoAutoSyntaxType (e : Expr) : Bool :=
  if !e.getUsedConstants.any (fun n =>
      let u := stripRootAndPrivatePrefixes n
      u == `Lean.Syntax || (`Lean.Syntax).isPrefixOf u ||
        u == `Lean.TSyntax || (`Lean.TSyntax).isPrefixOf u) then
    false
  else
    let rec go : Expr → Bool
      | .app (.app (.const ``autoParam [_]) dom) _ => go dom
      | .const n _ =>
        let u := stripRootAndPrivatePrefixes n
        u == `Lean.Syntax || (`Lean.Syntax).isPrefixOf u ||
          u == `Lean.TSyntax || (`Lean.TSyntax).isPrefixOf u
      | .app a b | .forallE _ a b _ | .lam _ a b _ => go a || go b
      | .letE _ t v b _ => go t || go v || go b
      | .mdata _ b | .proj _ _ b => go b
      | _ => false
    go e

/-- Authenticate every `Lean.Syntax` / `_auto_<N>` constant and every
`autoParam` / `Lean.Syntax` / metaprogramming reference across compiled
`.repo` `.olean` modules in Pass 1 (`audit`) and Pass 2 (`collectCorrEnv`). -/
def validateRepoAutoParamAndMeta (env : Environment) (roles : Std.HashMap Name ρ)
    (isRepoRole isTheoryRole isFoundationRole : ρ → Bool) : IO Unit := do
  let isFoundationAuto (n : Name) : Bool :=
    match env.getModuleIdxFor? n with
    | some idx =>
      match env.header.moduleNames[idx.toNat]? with
      | some mod => (roles.get? mod).any isFoundationRole
      | none => false
    | none => false
  let mut validatedAutos : NameSet := {}
  for m in env.header.modules, data in env.header.moduleData do
    let some modRole := roles.get? m.module | continue
    unless isRepoRole modRole do
      continue
    for ci in data.constants do
      let (orig, origRole) ← constProvenance env roles ci.name
      let effMod := if orig == m.module then m.module else orig
      let effRole := if orig == m.module then modRole else origRole
      if hasRepoAutoSyntaxType ci.type then
        unless isAutoParamAuxName ci.name do
          fail s!"disallowed Lean.Syntax declaration {ci.name} in {m.module}"
        unless isTheoryRole effRole do
          fail (s!"disallowed autoParam helper {ci.name} outside theory " ++
            s!"module {m.module}")
        unless (ci matches .defnInfo _) && isCEnv ci &&
            ci.levelParams.isEmpty &&
            ci.type == .const ``Lean.Syntax [] do
          fail s!"disallowed autoParam tactic shape {ci.name} in {m.module}"
        let some val := ci.value? true
          | fail s!"missing body for autoParam tactic {ci.name} in {m.module}"
        let some stx := decodePureAutoSyntax? val
          | fail (s!"disallowed non-literal autoParam tactic {ci.name} in " ++
              s!"{m.module}")
        inspectSyntax allowedTheorySyntaxKinds stx (requirePrelude := false)
          (currNs := effMod) (openDecls := []) (checkPureRefs := true)
        inspectDecodedAutoPreresolved stx
        validatedAutos := validatedAutos.insert ci.name
  for m in env.header.modules, data in env.header.moduleData do
    let some modRole := roles.get? m.module | continue
    unless isRepoRole modRole do
      continue
    for ci in data.constants do
      if validatedAutos.contains ci.name then
        continue
      checkRepoExprAutoAndMeta env validatedAutos isFoundationAuto m.module
        ci.name ci.type
      if let some val := ci.value? (allowOpaque := true) then
        checkRepoExprAutoAndMeta env validatedAutos isFoundationAuto m.module
          ci.name val (inThmProofValue := ci matches .thmInfo _)
      if let .recInfo rv := ci then
        for rule in rv.rules do
          checkRepoExprAutoAndMeta env validatedAutos isFoundationAuto
            m.module ci.name rule.rhs

/-- Return `true` when `(n, userN)` (with `userN := privateToUserName n`) is
either an imported compound declaration satisfying `isOrigin`, or an admissible
compiler-generated matcher/`splitter`/`SparseCasesOn` parent whose ancestor
chain terminates at an imported compound declaration satisfying `isOrigin`. -/
partial def isUpstreamHelperRoot (env : Environment) (allMatchers : NameSet)
    (isOrigin : Name → Bool) (allowUnimportedProofSparse : Bool)
    (n userN : Name) : Bool :=
  if hasCompoundName userN && isOrigin userN then
    true
  else
    match n, userN with
    | .str rawParent _, .str userParent "splitter" =>
      (allMatchers.contains rawParent || allMatchers.contains userParent) &&
        isUpstreamHelperRoot env allMatchers isOrigin
          allowUnimportedProofSparse rawParent userParent
    | .str rawParent _, .str userParent suffix =>
      let isKnownSparse :=
        (Lean.Meta.getSparseCasesOnInfoCore env n).isSome ||
          (Lean.Meta.getSparseCasesOnInfoCore env userN).isSome
      let isKnownMatcher := allMatchers.contains n || allMatchers.contains userN
      if isKnownSparse || isKnownMatcher then
        isUpstreamHelperRoot env allMatchers isOrigin
          allowUnimportedProofSparse rawParent userParent
      else if allowUnimportedProofSparse &&
          isDigitsAfterPrefix "_sparseCasesOn_" suffix then
        isUpstreamHelperRoot env allMatchers isOrigin
          allowUnimportedProofSparse rawParent userParent
      else
        false
    | _, _ => false

/-- Return `true` when `ci` is a Lean 4 lazily-generated helper attached to an
already-imported compound constant satisfying `isOrigin`, verified through
Lean's kernel and extension metadata (`Lean.isReservedName`,
`Meta.Match.Extension.extension`, and `Meta.getSparseCasesOnInfoCore`).
`allowUnimportedProofSparse` is enabled only for exported `TargetRole::Proof`
constants whose `.olean` is never loaded into `env`. -/
def isRealizedOrCompilerHelper (env : Environment) (allMatchers : NameSet)
    (isOrigin : Name → Bool) (ci : ConstantInfo)
    (allowUnimportedProofSparse : Bool := false) : Bool :=
  let n := ci.name
  let userN := privateToUserName n
  let hasParent :=
    isUpstreamHelperRoot env allMatchers isOrigin allowUnimportedProofSparse
  match ci, n, userN with
  | .thmInfo _, .str rawParent _, .str userParent suffix =>
    ((Lean.isReservedName env n || Lean.isReservedName env userN) &&
      hasParent rawParent userParent) ||
    ((allMatchers.contains rawParent || allMatchers.contains userParent) &&
      (suffix == "splitter" || Lean.Meta.isEqnReservedNameSuffix suffix ||
        Lean.Meta.Match.isCongrEqnReservedNameSuffix suffix) &&
      hasParent rawParent userParent) ||
    (allowUnimportedProofSparse && suffix == "else_eq" &&
      match rawParent, userParent with
      | .str gp _, .str ugp upSuffix =>
        isDigitsAfterPrefix "_sparseCasesOn_" upSuffix && hasParent gp ugp
      | _, _ => false)
  | .defnInfo _, .str rawParent _, .str userParent suffix =>
    isPrivateName n &&
      if suffix == "splitter" then
        (allMatchers.contains rawParent || allMatchers.contains userParent) &&
          hasParent rawParent userParent
      else if (Lean.Meta.getSparseCasesOnInfoCore env n).isSome ||
          (Lean.Meta.getSparseCasesOnInfoCore env userN).isSome then
        hasParent rawParent userParent
      else if allowUnimportedProofSparse &&
          isDigitsAfterPrefix "_sparseCasesOn_" suffix then
        match rawParent, userParent with
        | .str _ _, .str _ "splitter" => hasParent rawParent userParent
        | _, _ => false
      else
        false
  | _, _, _ => false

/-- Return `true` when `suffix` is a lazily-realized helper theorem suffix
generated directly beneath a bundled definition by Lean 4.35 (`eq_<n>`,
`eq_def`, `eq_unfold`, `induct`, `induct_unfolding`, `mutual_induct`,
`mutual_induct_unfolding`, `fun_cases`, `fun_cases_unfolding`, or
`congr_eq_<n>`). Matcher `splitter` constants are private `.defnInfo`s (not
theorems), and `else_eq` is handled separately beneath private
`_sparseCasesOn_<n>`. -/
def isBundledTheoryDefHelperSuffix (suffix : String) : Bool :=
  ["eq_def", "eq_unfold", "induct", "induct_unfolding",
    "mutual_induct", "mutual_induct_unfolding",
    "fun_cases", "fun_cases_unfolding"].contains suffix ||
    isDigitsAfterPrefix "eq_" suffix ||
    isDigitsAfterPrefix "congr_eq_" suffix

/-- Return `true` when `suffix` is a congruence or injectivity helper theorem
suffix (`congr_simp`, `hinj`, `hcongr_<n>`) that Lean 4.35 can generate for a
public bundled definition, constructor, or inductive type. -/
def isBundledTheoryCongrHelperSuffix (suffix : String) : Bool :=
  ["congr_simp", "hinj"].contains suffix ||
    isDigitsAfterPrefix "hcongr_" suffix

/-- Return `true` when `ci` is a helper that Lean generates inside an authored
proof module for a public bundled theory declaration transitively imported by
that module:
- a lazily-realized definition helper theorem (`Anneal.X.f.eq_1`,
  `Anneal.X.f.induct`, `Anneal.X.f.match_1.congr_eq_1`, etc.) directly under an
  imported public bundled `.defnInfo` (`isBundledDef`);
- a lazily-realized congruence/injectivity theorem (`Anneal.X.f.congr_simp`,
  `Anneal.X.T.c.hinj`, `Anneal.X.f.hcongr_1`) directly under an imported public
  bundled definition, constructor, inductive, or recursor
  (`isBundledCongrParent`);
- a private matcher splitter definition
  (`_private.Proof.0.Anneal.X.f.match_1.splitter`) under `isBundledDef`;
- a sparse-case helper definition (`_sparseCasesOn_<n>`) beneath either a
  private matcher `.splitter` (private only) or a `congr_eq_<k>` helper of an
  imported public bundled definition (`fun_cases`), or an `else_eq` theorem
  beneath `_sparseCasesOn_<n>` attached to `isBundledDef`, its private
  `.splitter`, or its `congr_eq_<k>`.
Bundled theory reaches `targetAudit` only through the proof export, never
through the imported environment, so `isRealizedOrCompilerHelper` cannot see
these parents. Every admitted helper is also axiom-checked (with `sorryAx`
forbidden) and kernel-replayed regardless of whether `Proof.verify` references
it. -/
def isBundledTheoryHelper (isBundledDef : Name → Bool)
    (isBundledCongrParent : Name → Bool) (ci : ConstantInfo) : Bool :=
  match ci, stripRootAndPrivatePrefixes ci.name with
  | .thmInfo _, .str parent "else_eq" =>
    match parent with
    | .str gp suffix =>
      isDigitsAfterPrefix "_sparseCasesOn_" suffix &&
        (isBundledDef gp ||
          match gp with
          | .str ggp "splitter" => isPrivateName ci.name && isBundledDef ggp
          | .str ggp congrSuffix =>
            isDigitsAfterPrefix "congr_eq_" congrSuffix && isBundledDef ggp
          | _ => false)
    | _ => false
  | .thmInfo _, .str parent suffix =>
    (isBundledDef parent && isBundledTheoryDefHelperSuffix suffix) ||
      (isBundledCongrParent parent && isBundledTheoryCongrHelperSuffix suffix)
  | .defnInfo _, .str parent "splitter" =>
    isPrivateName ci.name && isBundledDef parent
  | .defnInfo _, .str parent suffix =>
    isDigitsAfterPrefix "_sparseCasesOn_" suffix &&
      match parent with
      | .str gp "splitter" => isPrivateName ci.name && isBundledDef gp
      | .str gp congrSuffix =>
        isDigitsAfterPrefix "congr_eq_" congrSuffix && isBundledDef gp
      | _ => false
  | _, _ => false

/-- Human-readable label for a paired non-logical compiler auxiliary recorded
in `pairedUnsafeRecs` (either a `partial` `p._unsafe_rec` helper or Lean
4.37+'s `unsafe` `T.ctorIdx._impl` helper). -/
def pairedHelperLabel (n : Name) (role : String := "helper") : String :=
  if (Compiler.isUnsafeRecName? n).isSome then s!"paired _unsafe_rec {role}"
  else s!"paired ctorIdx._impl {role}"

/-- Enforce per-constant policy invariants on a constant `ci` defined in Anneal
repository module `m` with `SourceRole` `role` (shared across Pass 1 and
Pass 2):

- Non-`Trusted` modules cannot declare constants in the `Trusted` root
  namespace (`stripRootAndPrivatePrefixes` normalizes `_root_` and `_private`
  prefixes first and `hasMalformedRootOrPrivate` rejects malformed names),
  except lazily-synthesized equation theorems and private matcher splitters
  attached to an already-imported compound `Trusted` constant
  (`isRealizedOrCompilerHelper env allMatchers isTrustedConst ci`).
- No repository module may declare any `kernelAcceleratedNames` constant or any
  constant (including theorems and `private` declarations) whose `userRoot`
  belongs to `reservedKernelRoots`, except lazily-synthesized equation theorems
  and private matcher splitters attached to an already-imported compound
  sysroot/foundation constant
  (`isRealizedOrCompilerHelper env allMatchers isFoundationConst ci`).
- Non-`Trusted` modules cannot declare `opaque` constants.
- No repository module may declare `axiom` or `quot` constants, unpaired
  `unsafe` or `partial` constants, or omit a definition body. When
  `allowPairedPartial` is `true`, a safe `isPartial` `.defnInfo` matching
  `Compiler.isUnsafeRecName?` and a verified Lean 4.37+ `isPairedCtorIdxImpl`
  `unsafe` auxiliary are deferred to the enclosing module's pairing check. -/
def validateRepoConstant (env : Environment) (allMatchers : NameSet)
    (m : Name) (role : SourceRole)
    (isTrustedConst isFoundationConst : Name → Bool)
    (ci : ConstantInfo) (allowPairedPartial : Bool := false) : IO Unit := do
  let isTrusted := role matches .trusted _
  let userName := stripRootAndPrivatePrefixes ci.name
  if hasMalformedRootOrPrivate userName then
    fail s!"invalid constant identifier {ci.name} in {m}"
  let userRoot := userName.getRoot
  if !isTrusted && userRoot == `Trusted &&
      !isRealizedOrCompilerHelper env allMatchers isTrustedConst ci then
    fail (s!"non-Trusted module {m} cannot declare constant {ci.name} " ++
      "in Trusted namespace")
  if kernelAcceleratedNames.contains userName ||
      reservedRepoTargetDeclRoots.contains userRoot ||
      (reservedKernelRoots.contains userRoot &&
        !isRealizedOrCompilerHelper env allMatchers isFoundationConst ci) then
    fail (s!"repository module {m} cannot declare constant {ci.name} " ++
      s!"in reserved kernel namespace {userRoot}")
  if !isTrusted && endsWithLocalSemireducibleName userName then
    fail (s!"theory module {m} cannot declare constant {ci.name}, whose " ++
      "name could shadow one in `localSemireducibleAllowlist`")
  if !isTrusted && (ci matches .opaqueInfo _) then
    fail s!"opaque declaration {ci.name} in {m} is not allowed outside Trusted"
  if ci.isAxiom then
    fail (if isTrusted then
      s!"Trusted axiom {ci.name}"
    else
      s!"strict axiom declaration {ci.name} in {m}")
  let checkReplayable :=
    if allowPairedPartial &&
        ((ci.isPartial && !ci.isUnsafe &&
            (ci matches .defnInfo _) &&
            (Compiler.isUnsafeRecName? ci.name).isSome) ||
          isPairedCtorIdxImpl env m ci) then
      if ci.hasValue true && (ci.value? true).isNone then
        fail s!"missing stored body {ci.name}"
      else
        pure ()
    else if isTrusted then
      ensureReplayableConstant "Trusted declaration" "" ci
    else
      ensureReplayableConstant "declaration" s!" in {m}" ci
  checkReplayable

/-- Enforce `violation?` across every kernel dependency edge of `locals`. -/
def checkDeclarationEdges (env : Environment) (roles : Std.HashMap Name ρ)
    (locals : Std.HashMap Name ConstantInfo)
    (violation? : Name → ρ → Name → Name → ρ → Option String) :
    IO Unit := do
  for (cName, ci) in locals do
    let (_, cRole) ← constProvenance env roles cName
    for dep in ← declarationEdges ci do
      let (depOrigin, depRole) ← constProvenance env roles dep
      if let some msg := violation? cName cRole dep depOrigin depRole then
        fail msg

/-- Enforce `violation?` on every import recorded in the compiled `.olean`
header (`data.imports`) of module `m` with origin `role`, rejecting imports of
modules outside `roles`. -/
def checkHeaderImports (roles : Std.HashMap Name ρ) (m : Name) (role : ρ)
    (data : ModuleData) (violation? : Name → ρ → Name → ρ → Option String) :
    IO Unit := do
  for imp in data.imports do
    let some impRole := roles.get? imp.module
      | fail s!"foreign import {imp.module} in {m}"
    if let some msg := violation? m role imp.module impRole then
      fail msg

/-- Compute the transitive kernel dependency closure of `pending`, run optional
per-constant `onVisit` checks, verify that every reachable axiom belongs to
`axioms`, and return the sorted reached axioms and the set of reached
constants. -/
partial def closure (lookup : Name → IO ConstantInfo)
    (provenance : Name → IO (Name × ρ)) (axioms : Array (String × String))
    (pending : List Name)
    (onVisit : Name → Name → ρ → ConstantInfo → IO Unit :=
      fun _ _ _ _ => pure ())
    (visited : NameSet := {})
    (reachedAxioms : NameSet := {})
    (edgesOf : ConstantInfo → IO NameSet := declarationEdges) :
    IO (Array Name × NameSet) := do
  match pending with
  | [] => return (reachedAxioms.toArray.qsort Name.lt, visited)
  | n :: rest =>
    if visited.contains n then
      closure lookup provenance axioms rest onVisit visited reachedAxioms
        edgesOf
    else
      let visited := visited.insert n
      let (m, role) ← provenance n
      let ci ← lookup n
      onVisit n m role ci
      let reachedAxioms ← if ci.isAxiom then do
        unless axioms.contains (n.toString, m.toString) do
          fail s!"unapproved axiom {n} from {m}"
        pure (reachedAxioms.insert n)
      else
        pure reachedAxioms
      let deps ← edgesOf ci
      closure lookup provenance axioms (deps.toList ++ rest) onVisit visited
        reachedAxioms edgesOf

/-- Reconcile one serialized inventory value with the selected declaration.
Any module exporting a realized `.thmInfo` theorem already exported by another
module must satisfy `sameRealizedThmHeader` (`name`, `type`, `levelParams`, and
`all`), and every differing proof body is retained in `alternateProofs` for
fresh kernel verification via `checkAlternateProofs`. Non-theorem declarations
cannot change kind, safety, universe parameters, type, or value. -/
def inventoryAlternates (stored ci : ConstantInfo) :
    IO (Array ConstantInfo) := do
  unless stored.type == ci.type do
    fail s!"stored declaration type differs from inventory {ci.name}"
  match stored, ci with
  | .thmInfo a, .thmInfo b =>
    unless sameRealizedThmHeader stored ci do
      fail s!"inconsistent theorem metadata {ci.name}"
    if a.value == b.value then
      return #[]
    else
      -- Replay may reuse a selected theorem already in its base or another
      -- module. Retain both values so deduplication never hides an ill-typed
      -- proof body.
      return #[stored, ci]
  | _, _ =>
    unless sameConstantShape stored ci do
      fail s!"stored declaration differs from inventory {ci.name}"
    return #[]

/-- Build a single-pass `O(N)` map from each checked constant name `c` to the
defining module role of `stored` (`env.checked.get.find? c`), which holds the
declaration from the last module in `env.header.modules` whose
`ModuleData.constants` exports `stored` (`subsumesInfo` overwrites forward). -/
def buildStoredRoleMap (env : Environment)
    (roles : Std.HashMap Name ρ) :
    Std.HashMap Name ρ := Id.run do
  let mut acc : Std.HashMap Name ρ := {}
  let count := min env.header.modules.size env.header.moduleData.size
  for i in [:count] do
    let m := env.header.modules[i]!
    let d := env.header.moduleData[i]!
    let role? := roles.get? m.module
    for ci in d.constants do
      if let some stored := env.checked.get.find? ci.name then
        if sameConstantShape stored ci then
          acc := match role? with
            | some role => acc.insert ci.name role
            | none => acc.erase ci.name
  return acc

/-- Reconcile `stored` against an external (`.foundation` or
`.sysrootFoundation`) inventory declaration `ci` across Pass 1 and Pass 2:
enforce `edgeViolation?` on `ci` under `srcRole` and on `stored` under its
actual defining module role (`storedRoles`, falling back to `fallbackRole`),
so realized theorems elaborated in `.repo` modules are checked under their own
repository authority rather than `.foundation`, and byte-identical copies
exported in later modules of another role never suppress checking `ci` under
`srcRole`. -/
def checkExternalAlternates [BEq ρ] (env : Environment)
    (roles storedRoles : Std.HashMap Name ρ)
    (edgeViolation? : Name → ρ → Name → Name → ρ → Option String)
    (srcRole fallbackRole : ρ) (stored ci : ConstantInfo) :
    IO (Option (ConstantInfo × ρ × ConstantInfo)) := do
  let alts ← inventoryAlternates stored ci
  let storedRole := (storedRoles.get? stored.name).getD fallbackRole
  if alts.isEmpty && storedRole == srcRole then
    return none
  for (alt, altRole) in [(stored, storedRole), (ci, srcRole)] do
    for dep in ← declarationEdges alt do
      let (depOrig, depRole) ← constProvenance env roles dep
      if let some msg := edgeViolation? alt.name altRole dep depOrig depRole then
        fail msg
  if alts.isEmpty then
    return none
  return some (stored, storedRole, ci)

/-- Partition external alternate proofs produced by `checkExternalAlternates`
between `vendorAlts` (external copies verified against `replayedVendor`) and
repository `repoAlts` / `altRoots` (verified after `.repo` declarations are
replayed). -/
def recordCorrExternalAlternates (env : Environment)
    (roles storedRoles : Std.HashMap Name CorrOrigin)
    (srcRole fallbackRole : CorrOrigin) (stored ci : ConstantInfo)
    (vendorAlts repoAlts : Array ConstantInfo) (altRoots : List Name) :
    IO (Array ConstantInfo × Array ConstantInfo × List Name) := do
  let some (altStored, storedRole, altCi) ← checkExternalAlternates env roles
      storedRoles CorrOrigin.edgeViolation? srcRole fallbackRole stored ci
    | return (vendorAlts, repoAlts, altRoots)
  let vendorAlts := vendorAlts.push altCi
  if storedRole matches .repo _ then
    let deps ← declarationEdges altStored
    return (vendorAlts, repoAlts.push altStored, deps.toList ++ altRoots)
  else
    return (vendorAlts.push altStored, repoAlts, altRoots)

/-- Validate and record the `.olean` inventory (`constants` and
`extraConstNames`) of one Anneal repository module `mName` (`srcRole`) across
Pass 1 and Pass 2. Supports Lean 4 universal realized-theorem sharing
(`sameRealizedThmHeader` + `alternateProofs`) and 4-part `p._unsafe_rec` pairing
while excluding non-`isCEnv` helpers from replayable `locals`. -/
def collectRepoModuleConstants (env : Environment) (allMatchers : NameSet)
    (roles : Std.HashMap Name ρ)
    (isTrustedConst isFoundationConst : Name → Bool)
    (canShareRealizedFrom : ρ → Bool)
    (edgeViolation? : Name → ρ → Name → Name → ρ → Option String)
    (mName : Name) (srcRole : SourceRole) (mOriginRole : ρ) (data : ModuleData)
    (locals : Std.HashMap Name ConstantInfo)
    (pairedUnsafeRecs : Std.HashMap Name Name)
    (extraNames : NameSet) (alternateProofs : Array ConstantInfo)
    (altRoots : List Name) :
    IO (Std.HashMap Name ConstantInfo × Std.HashMap Name Name × NameSet ×
      Array ConstantInfo × List Name) := do
  let mut locals := locals
  let mut pairedUnsafeRecs := pairedUnsafeRecs
  let mut extraNames := extraNames
  let mut alternateProofs := alternateProofs
  let mut altRoots := altRoots
  verifyModuleHeaderInventory mName data "inventory" "declaration"
  let mut modConsts : Std.HashMap Name ConstantInfo := {}
  let mut pendingUnsafeRecs : Array (ConstantInfo × Name) := #[]
  for ci in data.constants do
    let (orig, origRole) ← constProvenance env roles ci.name
    let stored ← lookupConst env ci.name "stored declaration"
    if orig == mName then
      if locals.contains ci.name || pairedUnsafeRecs.contains ci.name then
        fail s!"duplicate declaration {ci.name}"
      let origAlts ← inventoryAlternates stored ci
      alternateProofs := alternateProofs ++ origAlts
      for p in origAlts do
        altRoots := (← declarationEdges p).toList ++ altRoots
      validateRepoConstant env allMatchers mName srcRole isTrustedConst
        isFoundationConst ci (allowPairedPartial := true)
      modConsts := modConsts.insert ci.name ci
      if ci.isPartial then
        let some parent := Compiler.isUnsafeRecName? ci.name
          | fail s!"unsafe/partial declaration {ci.name} in {mName}"
        pendingUnsafeRecs := pendingUnsafeRecs.push (ci, parent)
      else if isPairedCtorIdxImpl env mName ci then
        let .str parent "_impl" := ci.name
          | fail s!"unsafe/partial declaration {ci.name} in {mName}"
        pairedUnsafeRecs := pairedUnsafeRecs.insert ci.name parent
      else
        locals := locals.insert ci.name ci
    else
      unless canShareRealizedFrom origRole &&
          sameRealizedThmHeader stored ci do
        fail s!"inventory origin mismatch {ci.name}"
      validateRepoConstant env allMatchers mName srcRole isTrustedConst
        isFoundationConst ci
      alternateProofs := alternateProofs ++ (← inventoryAlternates stored ci)
      let deps ← declarationEdges ci
      for dep in deps do
        let (depOrigin, depRole) ← constProvenance env roles dep
        if let some msg :=
            edgeViolation? ci.name mOriginRole dep depOrigin depRole then
          fail msg
        if pairedUnsafeRecs.contains dep then
          fail s!"{pairedHelperLabel dep} {dep} cannot be referenced logically"
      altRoots := deps.toList ++ altRoots
  for (unsafeCi, parent) in pendingUnsafeRecs do
    match modConsts.get? parent with
    | some (parentCi@(.defnInfo _)) =>
      unless isCEnv parentCi && sameUnsafeRecHeader unsafeCi parentCi do
        fail s!"unsafe/partial declaration {unsafeCi.name} in {mName}"
      pairedUnsafeRecs := pairedUnsafeRecs.insert unsafeCi.name parent
    | _ =>
      fail s!"unsafe/partial declaration {unsafeCi.name} in {mName}"
  for (_, ci) in modConsts do
    if !pairedUnsafeRecs.contains ci.name then
      for dep in ← declarationEdges ci do
        if pairedUnsafeRecs.contains dep then
          fail s!"{pairedHelperLabel dep} {dep} cannot be referenced logically"
  for n in data.extraConstNames do
    let (orig, _) ← constProvenance env roles n
    unless orig == mName do
      fail s!"IR helper provenance mismatch {n}"
    if (env.checked.get.find? n).isSome then
      unless locals.contains n || pairedUnsafeRecs.contains n do
        fail s!"uninventoried kernel compiler helper {n}"
    else if srcRole matches .trusted _ then
      extraNames := extraNames.insert n
  return (locals, pairedUnsafeRecs, extraNames, alternateProofs, altRoots)

/-! ## Compiler override and code-generator hook scan

These checks read compiler overrides and code-generator hooks from every
`.olean*` and `.ir*` part that the pinned importer loads for an audited module,
not from an imported `Environment`. At `level := .private`, `finalizeImport`
keeps only `.olean.private` (or a non-`module` `.olean`) as a module's
`moduleData` and server data, so both `getModuleEntries` levels return that
part's entries and say nothing about `.olean` or `.olean.server`.
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L2023-L2040
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L2376-L2388
-/

/-- Compiler overrides and code-generator hooks read from serialized extension
entries, without `loadExts := true`, `addImportedFn`, or `ofOLeanEntry`. -/
structure ProofCompilerOverrides where
  implementedBy : NameSet := {}
  externDecls : NameSet := {}
  csimp : NameSet := {}
  exportDecls : NameSet := {}
  initDecls : NameSet := {}
  builtinInitDecls : NameSet := {}
  cpassDecls : NameSet := {}
  constantFoldDecls : NameSet := {}
  postponedDecls : NameSet := {}

/-- Entries of `ext` serialized in one module part `data`.

The pinned `setImportedEntries` reads module entries the same way: it matches
each `(extName, entries)` pair of `ModuleData.entries` against registered
extension names and stores `entries` unchanged as that extension's `Array α`.
Where `setImportedEntries` keeps only the last pair for a repeated name, this
returns the entries of every pair named `ext.name`.
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L1931-L1949 -/
def partExtEntries {α β σ : Type} [Inhabited σ]
    (ext : PersistentEnvExtension α β σ) (data : ModuleData) : Array α :=
  data.entries.foldl (init := #[]) fun acc (extName, entries) =>
    if extName == ext.name then
      acc ++ unsafe (unsafeCast entries : Array α)
    else
      acc

private def collectPartNames {α β σ : Type} [Inhabited σ]
    (ext : PersistentEnvExtension α β σ) (data : ModuleData)
    (extract : α → Name) (acc : NameSet) : NameSet :=
  (partExtEntries ext data).foldl (fun s entry => s.insert (extract entry)) acc

private def csimpEntryFromDecl :
    ScopedEnvExtension.Entry Compiler.CSimp.Entry → Name
  | .global e | .scoped _ e => e.fromDeclName

/-- Collect the compiler overrides and code-generator/initializer hooks
serialized in part `data` of module `modName` into `init`. A
`postponedCompileDeclsExt` entry without declaration names is reported as
`modName`. -/
def collectPartCompilerOverrides (env : Environment) (data : ModuleData)
    (modName : Name) (init : ProofCompilerOverrides := {}) :
    ProofCompilerOverrides :=
  let foldPostponed (s : NameSet)
      (entry : Compiler.LCNF.PostponedCompileDecls) : NameSet :=
    if entry.declNames.isEmpty then s.insert modName
    else entry.declNames.foldl (fun acc dn => acc.insert dn) s
  let implementedBy :=
    (partExtEntries Compiler.implementedByAttr.ext data).foldl
      (init := init.implementedBy) fun s (declName, implName) =>
        if isPairedCtorIdxImplementedBy env modName declName implName then s
        else s.insert declName
  { implementedBy := implementedBy
    externDecls :=
      collectPartNames externAttr.ext data Prod.fst init.externDecls
    csimp :=
      collectPartNames Compiler.CSimp.ext.ext data csimpEntryFromDecl
        init.csimp
    exportDecls :=
      collectPartNames exportAttr.ext data Prod.fst init.exportDecls
    initDecls :=
      collectPartNames regularInitAttr.ext data Prod.fst init.initDecls
    builtinInitDecls :=
      collectPartNames builtinInitAttr.ext data Prod.fst
        init.builtinInitDecls
    cpassDecls :=
      collectPartNames Compiler.LCNF.passManagerExt data id init.cpassDecls
    constantFoldDecls :=
      collectPartNames Compiler.LCNF.Simp.ConstantFold.folderExt data
        (·.declName) init.constantFoldDecls
    postponedDecls :=
      (partExtEntries Compiler.LCNF.postponedCompileDeclsExt data).foldl
        foldPostponed init.postponedDecls }

/-- Read every `.olean*` and `.ir*` part of module `m` that the pinned
`importModulesCore` loads at `level := .private`, returning the `.olean*`
parts and the `.ir*` parts, each in load order and paired with its region.

- For a module with an entry in `arts`, `loadData` reads
  `oleanParts (inServer := true)` and `loadIR` reads `irParts`, both through
  `readModuleDataParts`.
- Otherwise this repeats the private `readModuleDataPartsOfMod` and
  `readIRPartsOfMod`: it reads `.olean`, then `.olean.server` and
  `.olean.private` when the primary part sets `isModule`, and reads `.ir.sig`
  and `.ir` when `.ir.sig` exists.

https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L2078-L2105
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L2230-L2246

Callers pass only modules that `importModules` has already loaded from the
same files. Names collected from these parts point into the new regions, which
stay mapped until the process exits: a `CompactedRegion` is a plain structure
holding a pointer into the mapped buffer, not a finalized external object, so
dropping it does not unmap anything. Only `CompactedRegion.free` unmaps a
region, and the inspector never calls it on these regions, just as
`importModules` keeps its own regions in `env.header.regions`.
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/CompactedRegion.lean#L19-L26
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/CompactedRegion.lean#L64-L70 -/
def readImportedModuleParts (arts : NameMap ImportArtifacts) (m : Name) :
    IO (Array (ModuleData × CompactedRegion) ×
      Array (ModuleData × CompactedRegion)) := do
  match arts.find? m with
  | some art =>
    return (← readModuleDataParts (art.oleanParts true),
      ← readModuleDataParts art.irParts)
  | none =>
    let mFile ← findOLean m
    unless (← mFile.pathExists) do
      throw <| IO.userError
        s!"object file '{mFile}' of module {m} does not exist"
    let main ← unsafe CompactedRegion.read (α := ModuleData) mFile #[]
    let olean ← if !main.1.isModule then pure #[main] else do
      let sFile := OLeanLevel.server.adjustFileName mFile
      let server ← unsafe CompactedRegion.read (α := ModuleData) sFile #[main.2]
      let pFile := OLeanLevel.private.adjustFileName mFile
      let priv ← unsafe CompactedRegion.read (α := ModuleData) pFile
        #[main.2, server.2]
      pure #[main, server, priv]
    let irSigFile := mFile.withExtension "ir.sig"
    let ir ← if !(← irSigFile.pathExists) then pure #[] else do
      let irSig ← unsafe CompactedRegion.read (α := ModuleData) irSigFile #[]
      let irFile := mFile.withExtension "ir"
      let irData ← unsafe CompactedRegion.read (α := ModuleData) irFile
        #[irSig.2]
      pure #[irSig, irData]
    return (olean, ir)

/-- Collect the compiler overrides and hooks serialized in every part of module
`m` (see `readImportedModuleParts`) into `init`, after rejecting any `.olean*`
part whose `isModule` flag differs from the primary `.olean`'s.

`writeModule` copies one `env.header.isModule` into all three `.olean*` parts,
and the importer chooses a module's parts from the primary flag alone, so a
companion with another flag was not written with its primary. `.ir.sig` is
written as `default` and filled in later by `leanir`, so the check skips
`.ir*` parts.
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L1901-L1917 -/
def collectModuleCompilerOverridesAndParts (env : Environment)
    (arts : NameMap ImportArtifacts)
    (m : Name) (init : ProofCompilerOverrides := {}) :
    IO (ProofCompilerOverrides × Array (ModuleData × CompactedRegion) ×
      Array (ModuleData × CompactedRegion)) := do
  let (olean, ir) ← readImportedModuleParts arts m
  let some (primary, _) := olean[0]?
    | throw <| IO.userError s!"missing primary olean artifact for {m}"
  for (part, _) in olean do
    unless part.isModule == primary.isModule do
      fail s!"mismatched olean companion isModule flag in {m}"
  for (part, _) in ir do
    validateModuleDataTries m part
  let ov := (olean ++ ir).foldl
    (fun acc (data, _) => collectPartCompilerOverrides env data m acc) init
  return (ov, olean, ir)

def collectModuleCompilerOverrides (env : Environment)
    (arts : NameMap ImportArtifacts) (m : Name)
    (init : ProofCompilerOverrides := {}) : IO ProofCompilerOverrides := do
  return (← collectModuleCompilerOverridesAndParts env arts m init).1

/-- Reject forbidden compiler override and codegen-hook entries in `ov`. When
`includeDeclAttrs` is `true` (repository Pass 1/Pass 2 audits),
declaration-level `@[implemented_by]`, `@[extern]`, and `@[csimp]` entries
fail unconditionally; `"target-audit"` passes `false` and checks those three on
logically reached dependencies authored by target source modules. When
`allowInit` is `true` (Pass 2 `.vendorMiri` modules imported with
`loadExts := false`), `[init]` declarations are permitted while all other
compiler overrides and hooks remain rejected. -/
def rejectForbiddenCompilerOverrides (ov : ProofCompilerOverrides)
    (ctxSuffix : String) (includeDeclAttrs : Bool)
    (allowInit : Bool := false) : IO Unit := do
  let declAttrChecks : List (NameSet × String) :=
    if includeDeclAttrs then
      [ (ov.implementedBy, "unchecked compiler implemented_by override on "),
        (ov.externDecls, "unchecked compiler extern override on "),
        (ov.csimp, "authored compiler csimp replacement on ") ]
    else
      []
  let initChecks : List (NameSet × String) :=
    if allowInit then []
    else [ (ov.initDecls, "unchecked compiler init override on ") ]
  let moduleHookChecks : List (NameSet × String) :=
    [ (ov.exportDecls, "unchecked compiler export override on ") ] ++
    initChecks ++
    [ (ov.builtinInitDecls, "unchecked compiler builtin_init override on "),
      (ov.cpassDecls, "unchecked compiler cpass override "),
      (ov.constantFoldDecls, "unchecked compiler constant_fold override on "),
      (ov.postponedDecls, "unchecked postponed compilation entry for ") ]
  for (namesSet, msgPrefix) in declAttrChecks ++ moduleHookChecks do
    for n in namesSet do
      fail s!"{msgPrefix}{n}{ctxSuffix}"

/-- Reject every forbidden compiler override and hook serialized in any part of
module `m`. -/
def checkModuleCompilerOverrides (env : Environment)
    (arts : NameMap ImportArtifacts) (m : Name)
    (includeDeclAttrs : Bool) : IO Unit := do
  rejectForbiddenCompilerOverrides (← collectModuleCompilerOverrides env arts m)
    s!" in {m}" includeDeclAttrs

/-- Validate `Lean.aliasExtension` entries across all serialized `.olean*` and
`.ir*` parts of repository module `m` (`srcRole`) in Pass 1 and Pass 2. -/
def validateRepoAliases (env : Environment)
    (parts : Array (ModuleData × CompactedRegion))
    (roles : Std.HashMap Name ρ)
    (edgeViolation? : Name → ρ → Name → Name → ρ → Option String)
    (m : Name) (srcRole : SourceRole) (modRole : ρ) : IO Unit := do
  let isTrusted := srcRole matches .trusted _
  for (partData, _) in parts do
    for (aliasName, targetName) in
        partExtEntries Lean.aliasExtension partData do
      let aliasUser := stripRootAndPrivatePrefixes aliasName
      if aliasUser.hasMacroScopes || hasMalformedRootOrPrivate aliasUser then
        fail s!"invalid export alias {aliasName} in {m}"
      let aliasRoot := aliasUser.getRoot
      if !isTrusted && aliasRoot == `Trusted then
        fail (s!"non-Trusted module {m} cannot export alias {aliasName} " ++
          "in Trusted namespace")
      if kernelAcceleratedNames.contains aliasUser ||
          reservedKernelRoots.contains aliasRoot ||
          reservedRepoTargetDeclRoots.contains aliasRoot then
        fail (s!"repository module {m} cannot export alias {aliasName} " ++
          s!"in reserved kernel namespace {aliasRoot}")
      if forbiddenPureIdentifiers.contains aliasUser ||
          isForbiddenRepoPanicRef aliasUser ||
          aliasUser == `autoParam || aliasUser == `optParam ||
          isForbiddenPureNamespace aliasUser (banLeanRoot := true) then
        fail s!"disallowed export alias {aliasName} in {m}"
      let (targetOrig, targetRole) ← constProvenance env roles targetName
      if let some msg :=
          edgeViolation? aliasName modRole targetName targetOrig targetRole then
        fail msg
      let targetCi ← lookupConst env targetName "exported target"
      if isForbiddenRepoMetaConst env targetName then
        fail s!"disallowed export target {targetName} in {m}"
      if !isTrusted && (targetCi matches .opaqueInfo _) then
        fail (s!"opaque export target {targetName} in {m} is not allowed " ++
          "outside Trusted")
      let approvedAxiom :=
        (targetName == ``propext && targetOrig == `Init.Core) ||
        ((targetName == ``Classical.choice || targetName == ``Quot.sound) &&
          targetOrig == `Init.Prelude)
      if targetCi.isUnsafe || targetCi.isPartial ||
          (targetCi.isAxiom && !approvedAxiom) then
        fail (s!"disallowed unsafe/partial/axiom export target {targetName} " ++
          s!"in {m}")

/-- Fail closed when module `m`'s compiled `isModule` header flag `actual`
differs from the `"isModule"` expectation `expected` derived from the staged
source header. -/
def validateTargetModuleIsModuleConsistency (m : Name)
    (actual expected : Bool) : IO Unit := do
  if !expected && actual then
    fail s!"module-system artifact unsupported in {m}"
  else if expected && !actual then
    fail s!"non-module artifact mismatch in {m}"

private def oleanHeaderSize : Nat := 88

private def readUInt64LE (bytes : ByteArray) (off : Nat) : Nat :=
  (bytes.get! off).toNat +
  ((bytes.get! (off + 1)).toNat <<< 8) +
  ((bytes.get! (off + 2)).toNat <<< 16) +
  ((bytes.get! (off + 3)).toNat <<< 24) +
  ((bytes.get! (off + 4)).toNat <<< 32) +
  ((bytes.get! (off + 5)).toNat <<< 40) +
  ((bytes.get! (off + 6)).toNat <<< 48) +
  ((bytes.get! (off + 7)).toNat <<< 56)

private def alignUp64K (n : Nat) : Nat :=
  ((n + 65535) / 65536) * 65536

namespace ModuleDataLayoutV435
def numObjs
    (_ : Bool → Array Import → Array Name → Array ConstantInfo → Array Name →
      Array (Name × Array EnvExtensionEntry) → ModuleData) : Nat :=
  5
end ModuleDataLayoutV435

namespace ModuleDataLayoutV437
def numObjs {α β : Type}
    (_ : Bool → Array Import → Array Name → Array ConstantInfo → Array Name →
      Array (Name × Array EnvExtensionEntry) → α → β → ModuleData) : Nat :=
  7
end ModuleDataLayoutV437

open ModuleDataLayoutV435 ModuleDataLayoutV437 in
/-- Object-field count of `Lean.ModuleData` in the active Lean toolchain,
statically checked against `@ModuleData.mk` (`5` in Lean 4.35; `7` in Lean
4.37+ after `constTrie?` and `extraConstTrie?` were added). -/
def expectedModuleDataNumObjs : Nat :=
  numObjs @ModuleData.mk

/-- Minimum byte size of a serialized `Lean.ModuleData` constructor object
(8-byte header + `expectedModuleDataNumObjs` 8-byte pointers + 8-byte padded
scalar section carrying `isModule : Bool`). -/
def expectedModuleDataBytes : Nat :=
  8 + expectedModuleDataNumObjs * 8 + 8

/-- Pure, bounds-checked read of `ModuleData.isModule` from the root object of
a primary `.olean` v2 file without invoking `CompactedRegion.read` or `mmap`. -/
private def parsePrimaryOleanIsModule (m : Name) (bytes : ByteArray)
    (baseAddr : Nat) : IO Bool := do
  if bytes.size < oleanHeaderSize + 8 then
    fail s!"truncated olean root pointer in {m}"
  let rootPtr := readUInt64LE bytes oleanHeaderSize
  if rootPtr < baseAddr then
    fail s!"invalid olean root pointer in {m}"
  let rootOff := rootPtr - baseAddr
  if rootOff % 8 != 0 then
    fail s!"unaligned olean root pointer in {m}"
  if rootOff < oleanHeaderSize + 8 ||
      rootOff + expectedModuleDataBytes > bytes.size then
    fail s!"out-of-bounds olean root object in {m}"
  let numObjs := (bytes.get! (rootOff + 6)).toNat
  let tag := (bytes.get! (rootOff + 7)).toNat
  let scalarOff := rootOff + 8 + numObjs * 8
  if tag != 0 || numObjs != expectedModuleDataNumObjs then
    fail s!"invalid olean ModuleData layout in {m}"
  let flag := bytes.get! scalarOff
  if flag == 0 then
    return false
  else if flag == 1 then
    return true
  else
    fail s!"invalid olean isModule flag in {m}"

/-- Validate `.olean*` / `.ir` artifact part counts for a module `m`:
non-module artifacts accept a single monolithic `.olean`, while Lean 4 `module`
artifacts accept `.olean` plus optional `.olean.server` / `.olean.private`
sidecars (never `.ir` when `allowIr` is `false`). -/
def validateTargetArtifactParts (m : Name) (oleanPartCount : Nat)
    (irEmpty isModuleArtifact : Bool) (allowIr : Bool := false) : IO Unit := do
  let irOk := allowIr || irEmpty
  let partsOk :=
    if isModuleArtifact then
      oleanPartCount >= 1 && oleanPartCount <= 3 && irOk
    else
      oleanPartCount == 1 && irOk
  unless partsOk do
    fail s!"companion artifact parts unsupported in {m}"

/-- Validate a chained sequence of `.olean*` or `.ir.sig`/`.ir` binary region
parts for module `m`: v2 magic, 64 KiB base-address alignment, 64-bit
address-range bounds, 8-byte-aligned in-bounds `ModuleData` root object for
both primary and companion parts, matching 80-byte companion headers, and
64 KiB-aligned companion base-address chaining. Returns the primary part's
`isModule` flag. -/
def validateOleanRegionChain (m : Name) (parts : Array System.FilePath)
    (expectedIsModule? : Option Bool := none) : IO Bool := do
  let mut prefix0 : Option ByteArray := none
  let mut prevEndAligned : Option Nat := none
  let mut primaryIsMod : Option Bool := none
  let mut regions : Array (Nat × ByteArray) := #[]
  for partPath in parts do
    let bytes ← try
      IO.FS.readBinFile partPath
    catch e =>
      throw <| IO.userError
        s!"missing or unreadable artifact part {partPath} for {m}: {e}"
    if bytes.size < oleanHeaderSize then
      fail s!"truncated olean header in {m}"
    let magicOk :=
      bytes.get! 0 == 'o'.toNat.toUInt8 &&
      bytes.get! 1 == 'l'.toNat.toUInt8 &&
      bytes.get! 2 == 'e'.toNat.toUInt8 &&
      bytes.get! 3 == 'a'.toNat.toUInt8 &&
      bytes.get! 4 == 'n'.toNat.toUInt8 &&
      bytes.get! 5 == 2
    unless magicOk do
      fail s!"invalid olean v2 header in {m}"
    let hdrPrefix := bytes.extract 0 80
    let baseAddr := readUInt64LE bytes 80
    if baseAddr % 65536 != 0 then
      fail s!"unaligned olean base address in {m}"
    if baseAddr + bytes.size >= UInt64.size then
      fail s!"olean address range overflow in {m}"
    regions := regions.push (baseAddr, bytes)
    match prefix0, prevEndAligned with
    | none, _ =>
      let isMod ← parsePrimaryOleanIsModule m bytes baseAddr
      if let some expected := expectedIsModule? then
        validateTargetModuleIsModuleConsistency m isMod expected
      primaryIsMod := some isMod
      prefix0 := some hdrPrefix
      prevEndAligned := some (alignUp64K (baseAddr + bytes.size))
    | some expectedPrefix, some expectedBase =>
      unless hdrPrefix == expectedPrefix do
        fail s!"mismatched olean companion header in {m}"
      unless baseAddr == expectedBase do
        fail s!"mismatched olean companion base address in {m}"
      if bytes.size < oleanHeaderSize + 8 then
        fail s!"truncated olean companion root pointer in {m}"
      let rootPtr := readUInt64LE bytes oleanHeaderSize
      let mut resolved : Option (ByteArray × Nat) := none
      for (rBase, rBytes) in regions do
        if rBase <= rootPtr && rootPtr < rBase + rBytes.size then
          resolved := some (rBytes, rootPtr - rBase)
      let some (rBytes, rootOff) := resolved
        | fail s!"out-of-bounds olean companion root object in {m}"
      if rootOff % 8 != 0 then
        fail s!"unaligned olean companion root pointer in {m}"
      if rootOff < oleanHeaderSize + 8 ||
          rootOff + expectedModuleDataBytes > rBytes.size then
        fail s!"out-of-bounds olean companion root object in {m}"
      let numObjs := (rBytes.get! (rootOff + 6)).toNat
      let tag := rBytes.get! (rootOff + 7)
      unless numObjs == expectedModuleDataNumObjs && tag == 0 do
        fail s!"invalid olean companion ModuleData layout in {m}"
      let isModByte := rBytes.get! (rootOff + 8 + expectedModuleDataNumObjs * 8)
      unless isModByte == 0 || isModByte == 1 do
        fail s!"invalid olean companion isModule flag in {m}"
      prevEndAligned := some (alignUp64K (baseAddr + bytes.size))
    | _, _ =>
      fail s!"inconsistent olean companion sequence in {m}"
  let some isMod := primaryIsMod
    | fail s!"missing primary olean artifact for {m}"
  return isMod

/-- Validate `.olean*` binary headers, 64 KiB base-address alignment, 64-bit
address-range bounds, 8-byte root-pointer alignment, companion base-address
chaining, and primary-part `isModule` policy before `importEnv` or
`importCorrEnv` mmaps regions via `CompactedRegion.read`. -/
def validateOleanPartsPreImport (m : Name) (parts : Array System.FilePath)
    (irEmpty : Bool) (allowIr : Bool) (expectedIsModule? : Option Bool) :
    IO Bool := do
  match expectedIsModule? with
  | some expected =>
    validateTargetArtifactParts m parts.size irEmpty expected allowIr
  | none =>
    let irOk := allowIr || irEmpty
    unless parts.size >= 1 && parts.size <= 3 && irOk do
      fail s!"companion artifact parts unsupported in {m}"
  let isMod ← validateOleanRegionChain m parts expectedIsModule?
  validateTargetArtifactParts m parts.size irEmpty isMod allowIr
  return isMod

/-- Validate target `.olean*` binary headers, companion base-address chaining,
and primary-part `isModule` policy before `importEnv` mmaps `.olean.server` or
`.olean.private` companion regions via `CompactedRegion.read`. -/
def validateTargetArtifactPreImport (m : Name) (art : ImportArtifacts)
    (expectedIsModule : Bool) : IO Unit := do
  discard <| validateOleanPartsPreImport m (art.oleanParts true)
    art.irParts.isEmpty (allowIr := false) (some expectedIsModule)

/-- Parse optional `"moduleIsModule"` (`Array (String × Bool)`) expectations
for repository or correspondence modules, rejecting duplicates and unknown
module entries, and requiring full coverage whenever
`"requireAllModuleIsModule"` is `true`. -/
def parseModuleIsModule (j : Json) (allowedModules : Array Name) :
    IO (Std.HashMap Name Bool) := do
  let allowedSet : NameSet := .ofList allowedModules.toList
  let requireAll ←
    match j.getObjVal? "requireAllModuleIsModule" with
    | .error _ => pure false
    | .ok v =>
      match fromJson? (α := Bool) v with
      | .ok b => pure b
      | .error _ => fail "invalid requireAllModuleIsModule"
  match j.getObjVal? "moduleIsModule" with
  | .error _ =>
    if requireAll && !allowedModules.isEmpty then
      fail "missing required moduleIsModule expectations"
    return {}
  | .ok _ =>
    let entries ← field (α := Array (String × Bool)) j "moduleIsModule"
    let mut out : Std.HashMap Name Bool := {}
    for (modStr, isMod) in entries do
      let m := modStr.toName
      if out.contains m then
        fail s!"duplicate moduleIsModule entry for {m}"
      unless allowedSet.contains m do
        fail s!"unexpected moduleIsModule entry for {m}"
      out := out.insert m isMod
    if requireAll then
      for m in allowedModules do
        unless out.contains m do
          fail s!"missing expected isModule for {m}"
    return out

/-- Validate pre-import `.olean*` and foundation `.ir*` headers, alignment,
base-address chaining, and `isModule` expectations for every module present in
`arts` before `importEnv` mmaps any region in Pass 1 `"audit"`. Repository
modules (`mods`) forbid `.ir` parts (`allowIr := false`); sysroot foundation
artifacts permit `.ir` parts after validating their `.ir.sig`/`.ir` region
chain via `validateOleanRegionChain`. -/
def validateRepoArtifactsPreImport (arts : NameMap ImportArtifacts)
    (mods : Array Name) (expectedIsMod : Std.HashMap Name Bool) : IO Unit := do
  let repoSet : NameSet := .ofList mods.toList
  for (m, art) in arts.toList do
    let isRepo := repoSet.contains m
    discard <| validateOleanPartsPreImport m (art.oleanParts true)
      art.irParts.isEmpty (allowIr := !isRepo) (expectedIsMod.get? m)
    if !isRepo && !art.irParts.isEmpty then
      discard <| validateOleanRegionChain m art.irParts

/-- Validate optional `.ir.sig` / `.ir` sibling artifacts beside `mFile` before
`importCorrEnv` mmaps them via `CompactedRegion.read` (at `level := .private`,
Lean's `importModulesCore` mmaps `.ir.sig` + `.ir` whenever `.ir.sig` exists).
Returns `true` when neither `.ir.sig` nor `.ir` is present. -/
def validateIrPartsPreImport (m : Name) (mFile : System.FilePath) : IO Bool := do
  let irSigPath := mFile.withExtension "ir.sig"
  let irPath := mFile.withExtension "ir"
  let hasIrSig ← irSigPath.pathExists
  let hasIr ← irPath.pathExists
  if !hasIrSig && !hasIr then
    return true
  if !hasIrSig && hasIr then
    fail s!"orphaned .ir artifact without .ir.sig in {m}"
  let irParts := if hasIr then #[irSigPath, irPath] else #[irSigPath]
  discard <| validateOleanRegionChain m irParts
  return false

/-- Resolve an 8-byte aligned pointer `ptr` inside pre-validated `.olean*`
regions `(baseAddr, bytes)` without invoking `CompactedRegion.read`. -/
def resolveOleanPtr (m : Name) (regions : Array (Nat × ByteArray)) (ptr : Nat) :
    IO (ByteArray × Nat) := do
  if ptr % 2 != 0 then
    fail s!"unexpected scalar pointer in olean imports of {m}"
  for (base, bytes) in regions do
    if base <= ptr && ptr < base + bytes.size then
      let off := ptr - base
      if off % 8 != 0 then
        fail s!"unaligned olean import object pointer in {m}"
      return (bytes, off)
  fail s!"out-of-bounds olean import pointer in {m}"

/-- Read a Lean `String` object (tag `249`) from pre-validated `.olean*`
regions. -/
def readOleanString (m : Name) (regions : Array (Nat × ByteArray)) (ptr : Nat) :
    IO String := do
  let (b, off) ← resolveOleanPtr m regions ptr
  unless off + 32 <= b.size && b.get! (off + 7) == 249 do
    fail s!"invalid olean string object in {m}"
  let sz := readUInt64LE b (off + 8)
  unless sz >= 1 && sz <= b.size - (off + 32) do
    fail s!"out-of-bounds olean string in {m}"
  let raw := b.extract (off + 32) (off + 32 + sz - 1)
  match String.fromUTF8? raw with
  | some s => return s
  | none => fail s!"invalid UTF-8 in olean import name of {m}"

/-- Read a Lean `Name` object from pre-validated `.olean*` regions with bounded
recursion depth. -/
def readOleanName (m : Name) (regions : Array (Nat × ByteArray)) (ptr : Nat) :
    Nat → IO Name
  | 0 => fail s!"olean import name depth limit exceeded in {m}"
  | fuel + 1 => do
    if ptr % 2 != 0 then
      if ptr / 2 == 0 then
        return .anonymous
      fail s!"invalid scalar olean import name in {m}"
    let (b, off) ← resolveOleanPtr m regions ptr
    unless off + 24 <= b.size do
      fail s!"truncated olean name object in {m}"
    let tag := b.get! (off + 7)
    if tag == 1 then
      let pre ← readOleanName m regions (readUInt64LE b (off + 8)) fuel
      let seg ← readOleanString m regions (readUInt64LE b (off + 16))
      return Name.mkStr pre seg
    else if tag == 2 then
      let pre ← readOleanName m regions (readUInt64LE b (off + 8)) fuel
      let numPtr := readUInt64LE b (off + 16)
      unless numPtr % 2 != 0 do
        fail s!"unsupported boxed numeric olean import name in {m}"
      return Name.mkNum pre (numPtr / 2)
    else
      fail s!"invalid olean name tag in {m}"

/-- Parse `ModuleData.imports` directly from pre-validated `.olean*` part bytes
without calling `CompactedRegion.read`, avoiding duplicate region mappings
before `importCorrEnv`. -/
def parseOleanPartImports (m : Name) (partPaths : Array System.FilePath) :
    IO (Array Name) := do
  let mut regions : Array (Nat × ByteArray) := #[]
  let mut out : Array Name := #[]
  for partPath in partPaths do
    let bytes ← IO.FS.readBinFile partPath
    let baseAddr := readUInt64LE bytes 80
    let rootPtr := readUInt64LE bytes 88
    regions := regions.push (baseAddr, bytes)
    let (rb, roff) ← resolveOleanPtr m regions rootPtr
    unless roff + expectedModuleDataBytes <= rb.size &&
        (rb.get! (roff + 6)).toNat == expectedModuleDataNumObjs &&
        rb.get! (roff + 7) == 0 do
      fail s!"invalid olean ModuleData layout in {m}"
    let (ab, aoff) ← resolveOleanPtr m regions (readUInt64LE rb (roff + 8))
    unless aoff + 24 <= ab.size && ab.get! (aoff + 7) == 246 do
      fail s!"invalid olean imports array in {m}"
    let arrSize := readUInt64LE ab (aoff + 8)
    unless arrSize <= (ab.size - (aoff + 24)) / 8 do
      fail s!"out-of-bounds olean imports array in {m}"
    for i in [:arrSize] do
      let impPtr := readUInt64LE ab (aoff + 24 + 8 * i)
      let (ib, ioff) ← resolveOleanPtr m regions impPtr
      unless ioff + 16 <= ib.size && ib.get! (ioff + 7) == 0 &&
          ib.get! (ioff + 6) == 1 do
        fail s!"invalid olean Import object in {m}"
      let modName ← readOleanName m regions (readUInt64LE ib (ioff + 8)) 64
      out := out.push modName
  return out

/-- Validate pre-import `.olean*` and `.ir.sig`/`.ir` headers, alignment,
base-address chaining, and `isModule` expectations for every root module and
every transitively imported module reachable from `mods` on the search path
(including transitive sysroot dependencies that a caller search-path entry
could shadow) before `importCorrEnv` mmaps any region in Pass 2
`"correspondence-preflight"` or `"correspondence-audit"`. Non-sysroot modules
forbid `.ir`/`.ir.sig` siblings (`allowIr := false`, matching Pass 1); sysroot
modules validate any `.ir.sig` / `.ir` headers via
`validateIrPartsPreImport`. -/
def validateCorrSearchPathPreImport (sysrootStr : String) (mods : Array Name)
    (expectedIsMod : Std.HashMap Name Bool) : IO Unit := do
  let sysrootReal ←
    try
      IO.FS.realPath (System.FilePath.mk sysrootStr)
    catch _ =>
      pure (System.FilePath.mk sysrootStr)
  let sysrootPrefix := sysrootReal.toString ++ "/"
  let mut queue : List Name := mods.toList
  let mut visited : NameSet := {}
  while !queue.isEmpty do
    let m :: rest := queue | break
    queue := rest
    if visited.contains m then
      continue
    visited := visited.insert m
    let mFile? ←
      try
        let p ← findOLean m
        if ← p.pathExists then pure (some p) else pure none
      catch _ =>
        pure none
    if let some mFile := mFile? then
      let primaryIsMod ← validateOleanRegionChain m #[mFile]
      let parts ←
        if primaryIsMod then
          pure #[mFile, OLeanLevel.server.adjustFileName mFile,
            OLeanLevel.private.adjustFileName mFile]
        else
          pure #[mFile]
      let realPath ←
        try IO.FS.realPath mFile catch _ => pure mFile
      let parentReal ←
        match mFile.parent with
        | some p => try IO.FS.realPath p catch _ => pure p
        | none => pure mFile
      let underSysroot :=
        realPath.toString.startsWith sysrootPrefix &&
        (parentReal.toString == sysrootReal.toString ||
          parentReal.toString.startsWith sysrootPrefix)
      let irEmpty ←
        if underSysroot then
          validateIrPartsPreImport m mFile
        else do
          let hasIrSig ← (mFile.withExtension "ir.sig").pathExists
          let hasIr ← (mFile.withExtension "ir").pathExists
          pure !(hasIrSig || hasIr)
      discard <| validateOleanPartsPreImport m parts irEmpty
        (allowIr := underSysroot) (expectedIsMod.get? m)
      let impMods ← parseOleanPartImports m parts
      for impMod in impMods do
        unless visited.contains impMod do
          queue := impMod :: queue

/-- Validate every companion `.olean`/`.olean.server`/`.olean.private` part of
module `m` against its authoritative private `ModuleData` (`privData` and
`privConsts`): exact `imports` parity, header inventory integrity, per-constant
compatibility (`isValidCompanionConstant`), and `extraConstNames` parity plus
checked-environment collision checks. -/
def validateCompanionOleanParts (env : Environment) (m : Name)
    (privData : ModuleData) (privConsts : Std.HashMap Name ConstantInfo)
    (oleanParts : Array (ModuleData × CompactedRegion))
    (invLabel : String := "inventory") (dupLabel : String := "declaration")
    (ctxPrefix : String := "") : IO Unit := do
  let privModConsts : NameSet := .ofList privData.constNames.toList
  let privExtras : NameSet := .ofList privData.extraConstNames.toList
  for (partData, _) in oleanParts do
    unless partData.imports == privData.imports do
      fail s!"mismatched {ctxPrefix}companion imports in {m}"
    verifyModuleHeaderInventory m partData invLabel dupLabel
    for ci in partData.constants do
      if ci.isUnsafe &&
          !(privConsts.get? ci.name).any (fun privCi =>
            isValidCompanionConstant privData.isModule privCi ci
              (allowCtorIdxImpl := isPairedCtorIdxImpl env m privCi)) then
        fail s!"{ctxPrefix}module {m} declares unsafe constant {ci.name}"
      unless privConsts.contains ci.name do
        fail (s!"{ctxPrefix}companion constant {ci.name} missing from " ++
          s!"private inventory of {m}")
      if let some privCi := privConsts.get? ci.name then
        unless isValidCompanionConstant privData.isModule privCi ci
            (allowCtorIdxImpl := isPairedCtorIdxImpl env m privCi) do
          fail (s!"mismatched {ctxPrefix}companion constant {ci.name} " ++
            s!"in {m}")
    for n in partData.extraConstNames do
      unless privExtras.contains n || privConsts.contains n do
        fail (s!"{ctxPrefix}companion extraConstName {n} missing from " ++
          s!"private inventory of {m}")
      checkExtraConstNoCheckedCollision env privModConsts n

/-- Check each alternate under a fresh name, bypassing replay's duplicate
optimization while preserving the declaration's type and universe parameters.
The pinned replay rule says "Ignore duplicate theorems" after comparing their
metadata; it does not check the duplicate proof value:
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Replay.lean#L85-L97
-/
def checkAlternateProofs (replayed : Kernel.Environment)
    (alternateProofs : Array ConstantInfo) : IO Unit := do
  validateConstantsCachedMetadata alternateProofs
  let checkedEnv := Environment.ofKernelEnv replayed
  let mut freshIndex := 0
  for ci in alternateProofs do
    let .thmInfo info := ci | fail "non-theorem alternate inventory body"
    let typeOfType ← kernelResult s!"alternate theorem type check {ci.name}"
      (Kernel.check checkedEnv {} info.type)
    requireKernelEquality s!"alternate theorem proposition comparison {ci.name}"
      s!"alternate theorem is not a proposition {ci.name}"
      (Kernel.isDefEq checkedEnv {} typeOfType (.sort .zero))
    let mut fresh := Name.num `_anneal_checked_alternate freshIndex
    while (replayed.find? fresh).isSome do
      freshIndex := freshIndex + 1
      fresh := Name.num `_anneal_checked_alternate freshIndex
    freshIndex := freshIndex + 1
    discard <| kernelResult s!"alternate pinned theorem proof check {ci.name}"
      (replayed.addDeclCore 0 0 (.thmDecl { info with name := fresh })
        (cancelTk? := none))

/-- Verify pre-replay key alignment (`k == ci.name`), absence of `base`
shadowing, and mutual `.all` / constructor / recursor structural invariants
across `replayMap` before invoking `Kernel.Environment.replay`. -/
def validateReplayMap (base : Kernel.Environment)
    (replayMap : Std.HashMap Name ConstantInfo)
    (errPrefix : String) : IO Unit := do
  let checkAll (ci : ConstantInfo) (all : List Name) (requireSelf : Bool) :
      IO Unit := do
    if all.isEmpty || all.contains .anonymous ||
        !hasNoDuplicateNames all || (requireSelf && !all.contains ci.name) then
      fail s!"{errPrefix}: invalid mutual block `all` on {ci.name}"
  for (k, ci) in replayMap do
    -- Defense in depth: callers check keys via `verifyCheckedEnvKeys` and
    -- `verifyModuleHeaderInventory` and insert under `ci.name`, so only direct
    -- `validateReplayMap` callers can violate key alignment here.
    if k.isAnonymous || ci.name.isAnonymous || k != ci.name then
      fail s!"{errPrefix}: replay map key {k} differs from {ci.name}"
    -- Defense in depth: callers exclude `.foundation`, `.sysrootFoundation`,
    -- and `.vendorMiri` base constants before constructing `replayMap`; kept
    -- self-contained because `Kernel.Environment.replay` skips duplicate
    -- theorems already present in `base`.
    if (base.find? k).isSome then
      fail s!"{errPrefix}: declaration {k} shadows base environment"
    match ci with
    | .inductInfo v =>
      checkAll ci v.all true
      for peer in v.all do
        match replayMap.get? peer with
        | some (.inductInfo pv) =>
          unless pv.all == v.all do
            fail s!"{errPrefix}: asymmetric mutual `all` on {peer}"
        | _ => fail s!"{errPrefix}: missing mutual inductive peer {peer}"
      for ctorName in v.ctors do
        match replayMap.get? ctorName with
        | some (.ctorInfo cv) =>
          unless cv.induct == ci.name do
            fail s!"{errPrefix}: constructor {ctorName} points to {cv.induct}"
        | some _ =>
          fail s!"{errPrefix}: expected constructor {ctorName} for {ci.name}"
        | none =>
          fail s!"{errPrefix}: missing constructor {ctorName} for {ci.name}"
    | .ctorInfo v =>
      if v.induct.isAnonymous then
        fail s!"{errPrefix}: anonymous inductive on constructor {ci.name}"
      match replayMap.get? v.induct with
      | some (.inductInfo iv) =>
        unless iv.ctors.contains ci.name do
          fail s!"{errPrefix}: constructor {ci.name} missing from {v.induct}"
      | _ =>
        fail s!"{errPrefix}: missing inductive {v.induct} for {ci.name}"
    | .recInfo v =>
      checkAll ci v.all false
      for indName in v.all do
        match replayMap.get? indName with
        | some (.inductInfo iv) =>
          unless iv.all == v.all do
            fail s!"{errPrefix}: recursor {ci.name} `all` differs from {indName}"
        | _ =>
          fail s!"{errPrefix}: missing inductive {indName} for recursor {ci.name}"
    | .defnInfo v | .thmInfo v | .opaqueInfo v =>
      checkAll ci v.all true
    | .axiomInfo _ | .quotInfo _ => pure ()

-- Lean 4.34 moved `Lean.Environment.replay` to `Lean.Kernel.Environment.replay`
-- and deprecated the old entry point; keep calling `Environment.replay` with
-- the deprecation linter disabled locally so this inspector builds cleanly with
-- `-DwarningAsError=true` across Lean 4.33 through 4.35.
set_option linter.deprecated false in
/-- Replay `replayMap` onto `base` with a fixed operational error prefix (so
`Lean.Replay`'s stringified `Kernel.Exception` cannot spoof `"policy:"`).
Validates cached `Name.hash`, `Level.data`, `Expr.data` words, key alignment,
mutual `.all` invariants, and post-replay completeness across `replayMap`.
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Replay.lean#L54-L63
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Replay.lean#L135-L136
-/
def replayKernelEnv (base : Kernel.Environment)
    (replayMap : Std.HashMap Name ConstantInfo)
    (errPrefix : String := "kernel replay failed") :
    IO Kernel.Environment := do
  validateReplayMap base replayMap errPrefix
  validateConstantsCachedMetadata (replayMap.fold (init := #[]) fun acc _ ci => acc.push ci)
  let replayed ←
    try pure (← (Environment.ofKernelEnv base).replay replayMap).toKernelEnv
    catch error => throw <| IO.userError s!"{errPrefix}: {error}"
  -- Defense in depth: `Kernel.Environment.replay` silently skips `isUnsafe`
  -- and `isPartial` declarations (throwing on any rejected safe constant); all
  -- current callers filter those out via `ensureReplayableConstant`,
  -- `pairedUnsafeRecs`, and `!ci.isPartial` before calling `replayKernelEnv`.
  for (k, ci) in replayMap do
    let some replayedCi := replayed.find? k
      | fail s!"{errPrefix}: declaration {k} omitted after kernel replay"
    -- FIXME: Interim guard comparing the replayed kernel `ConstantInfo` shape
    -- against the audited `.olean` payload; remove once Pass 1/Pass 2 audit
    -- queries run directly over a unified post-replay environment.
    unless sameConstantShape replayedCi ci do
      fail (s!"{errPrefix}: replayed declaration {k} differs from audited " ++
        "payload")
  return replayed

/-- Replay `replayMap` onto `base.toKernelEnv` and check all `alternateProofs`
under fresh names. -/
def replayOntoBase (base : Environment)
    (replayMap : Std.HashMap Name ConstantInfo)
    (alternateProofs : Array ConstantInfo := #[])
    (errPrefix : String := "kernel replay failed") :
    IO Kernel.Environment := do
  let replayed ← replayKernelEnv base.toKernelEnv replayMap errPrefix
  checkAlternateProofs replayed alternateProofs
  return replayed

/-- Verify that `claimName` is a universe-monomorphic `.defnInfo` definition in
`expectedClaimMod` referencing every constant in the non-empty `reqConsts`
list, and that `proofName` is a universe-monomorphic `.thmInfo` theorem in
`expectedProofMod` whose type is either `Expr.const claimName []` (when
`argName? == none`, with `claimCi.type == .sort .zero`) or
`Expr.app (Expr.const claimName []) (Expr.const argName [])` (when
`argName? == some argName`). -/
def requireClaimProof (env : Environment)
    (locals : Std.HashMap Name ConstantInfo)
    (expectedClaimMod expectedProofMod claimName : Name)
    (argName? : Option Name) (proofName : Name)
    (reqConsts : List Name) : IO Unit := do
  if reqConsts.isEmpty then
    fail s!"claim {claimName} requires a non-empty required-constants list"
  let some claimCi := locals.get? claimName
    | fail s!"missing required claim {claimName}"
  unless claimCi matches .defnInfo _ do
    fail s!"expected {claimName} to be a definition"
  unless claimCi.levelParams.isEmpty do
    fail s!"claim {claimName} must have no universe parameters"
  let claimOrig ← origin env claimName
  unless claimOrig == expectedClaimMod do
    fail (s!"expected {claimName} to be defined in " ++
      s!"{expectedClaimMod}, found {claimOrig}")
  if argName?.isNone then
    unless claimCi.type == .sort .zero do
      fail s!"expected {claimName} to have type Prop"
  let some claimVal := claimCi.value? true
    | fail s!"missing definition body for {claimName}"
  let valConsts ← expressionEdges claimVal
  for req in reqConsts do
    unless valConsts.contains req do
      fail s!"claim {claimName} body must reference {req}"
  let some proofCi := locals.get? proofName
    | fail s!"missing required theorem {proofName}"
  unless proofCi matches .thmInfo _ do
    fail s!"expected {proofName} to be a theorem"
  unless proofCi.levelParams.isEmpty do
    fail s!"theorem {proofName} must have no universe parameters"
  let proofOrig ← origin env proofName
  unless proofOrig == expectedProofMod do
    fail (s!"expected {proofName} to be defined in " ++
      s!"{expectedProofMod}, found {proofOrig}")
  match argName? with
  | none =>
    unless proofCi.type == .const claimName [] do
      fail s!"theorem {proofName} must prove {claimName} directly"
  | some argName =>
    unless proofCi.type == .app (.const claimName []) (.const argName []) do
      fail s!"theorem {proofName} must prove {claimName} {argName} directly"

end TrustedBoundary
