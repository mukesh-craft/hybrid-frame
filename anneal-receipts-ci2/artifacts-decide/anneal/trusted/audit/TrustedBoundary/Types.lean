-- Copyright 2026 The Fuchsia Authors
--
-- Licensed under a BSD-style license <LICENSE-BSD>, Apache License, Version 2.0
-- <LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0>, or the MIT
-- license <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your option.
-- This file may not be copied, modified, or distributed except according to
-- those terms.

import Lean.Elab.Import
import Lean.Elab.Term
import Lean.Parser.Tactic
import Lean.Replay
import Lean.Util.PtrSet
import Lean.Compiler.ImplementedByAttr
import Lean.Compiler.ExternAttr
import Lean.Compiler.ExportAttr
import Lean.Compiler.InitAttr
import Lean.Compiler.CSimpAttr
import Lean.Meta.Match.MatcherInfo
import Lean.Meta.Match.MatchEqs
import Lean.Meta.Constructions.SparseCasesOn
import Lean.Meta.Constructions.SparseCasesOnEq
import Lean.Meta.Tactic.FunInd
import Lean.Meta.CongrTheorems
import Lean.Meta.Injective
import Lean.Meta.MethodSpecs
import Lean.Compiler.Old
import Lean.Compiler.LCNF.Main
import Lean.Compiler.LCNF.Passes
import Lean.Compiler.LCNF.Simp.ConstantFold

/-!
# `TrustedBoundary.Types`

Domain types, per-pass authority lattices, JSON IPC, and environment-loading
helpers for `TrustedBoundary`.
-/

open Lean

namespace TrustedBoundary

/-! ## Domain types and per-pass authority lattices -/

/-- Lists the closed set of subsystem feature identifiers allowed in
`-- anneal-trust-tier: candidate:<feature>`. -/
def validCandidateFeatures : List Name :=
  [`refinement, `step_result, `memory, `mir_ast, `mir_semantics, `rustc_capture]

/-- Represents the module-level trust tier declared by a `Trusted` module via
its `-- anneal-trust-tier:` directive. -/
inductive TrustTier where
  | vetted
  | candidate (feature : Name)
  deriving BEq, DecidableEq

namespace TrustTier

/-- Render a `TrustTier` in its canonical wire format (`"vetted"` or
`"candidate:<feature>"`). -/
def render : TrustTier → String
  | .vetted => "vetted"
  | .candidate feat => s!"candidate:{feat}"

/-- Parse `"vetted"` or `"candidate:<feature>"` when `<feature>` belongs to
`validCandidateFeatures`. -/
def parse? (raw : String) : Option TrustTier :=
  if raw == "vetted" then
    some .vetted
  else if let some rest := raw.dropPrefix? "candidate:" then
    let feat := rest.toString.toName
    if validCandidateFeatures.contains feat then
      some (.candidate feat)
    else
      none
  else
    none

end TrustTier

/-- Classifies a first-party Anneal repository `.lean` module (`trusted/` vs.
`theory/` and `correspondence/`). Every `Trusted` module carries its required
`TrustTier`, while proof/theory modules carry none; illegal combinations (a
`Trusted` module without a tier or a `theory/` module with one) are
unrepresentable. -/
inductive SourceRole where
  | trusted (tier : TrustTier)
  | theory
  deriving BEq, DecidableEq

/-- Partitions every loaded module in Pass 1 (`"audit"`). `library-lock.json`
applies exclusively to `targetAudit`, making `.library`, `.sysrootFoundation`,
and `.vendorMiri` unrepresentable in Pass 1. -/
inductive RepoOrigin where
  | foundation
  | repo (role : SourceRole)
  deriving BEq, DecidableEq

/-- Return `none` when Pass 1 permits a constant `cName` in `src` to reference
`dep` in module `depOrigin` (`dst`), or `some message` when forbidden:

- **Origin rule:** `.trusted _` constants may reference only `.foundation` or
  `.trusted _` constants (never `.theory`).
- **Vetted rule:** `.trusted .vetted` constants may reference only `.foundation`
  or `.trusted .vetted` constants (never `.trusted (.candidate _)`). -/
def RepoOrigin.edgeViolation? (cName : Name) (src : RepoOrigin)
    (dep depOrigin : Name) (dst : RepoOrigin) : Option String :=
  match src, dst with
  | .foundation, .foundation => none
  | .foundation, .repo _ =>
    some s!"authority violation: {cName} references {dep} from {depOrigin}"
  | .repo (.trusted .vetted), .foundation
  | .repo (.trusted .vetted), .repo (.trusted .vetted) => none
  | .repo (.trusted .vetted), .repo (.trusted depTier) =>
    some s!"vetted constant {cName} references {depTier.render} constant {dep}"
  | .repo (.trusted _), .repo .theory =>
    some (s!"Trusted constant {cName} references {dep} from " ++
      s!"non-Trusted module {depOrigin}")
  | .repo (.trusted (.candidate _)), .foundation
  | .repo (.trusted (.candidate _)), .repo (.trusted _) => none
  | .repo .theory, .foundation | .repo .theory, .repo _ => none

/-- Return `none` when the compiled `.olean` header of Pass 1 module `m` in
`src` may import module `imp` in `dst`, or `some message` when forbidden.

Module imports mirror the `RepoOrigin.edgeViolation?` authority boundary:

- `.foundation` modules import only `.foundation` modules.
- `.trusted .vetted` modules import only `.foundation` and `.trusted .vetted`
  modules (never `.trusted (.candidate _)` or `.theory`).
- `.trusted (.candidate _)` modules import `.foundation` and `.trusted _`
  modules, never `.theory`.
- `.theory` modules may import `.foundation` or any `.repo _` module.

`edgeViolation?` separately checks every constant reference across admitted
imports as defense in depth. -/
def RepoOrigin.importViolation? (m : Name) (src : RepoOrigin) (imp : Name)
    (dst : RepoOrigin) : Option String :=
  match src, dst with
  | .foundation, .foundation => none
  | .foundation, .repo _ =>
    some s!"foundation module {m} cannot import {imp}"
  | .repo (.trusted .vetted), .foundation
  | .repo (.trusted .vetted), .repo (.trusted .vetted) => none
  | .repo (.trusted .vetted), .repo (.trusted depTier) =>
    some s!"vetted module {m} cannot import {depTier.render} module {imp}"
  | .repo (.trusted _), .repo .theory =>
    some s!"Trusted module {m} cannot import non-Trusted module {imp}"
  | .repo (.trusted (.candidate _)), .foundation
  | .repo (.trusted (.candidate _)), .repo (.trusted _) => none
  | .repo .theory, .foundation | .repo .theory, .repo _ => none

/-- Partitions every loaded module in Pass 2 (`"correspondence-audit"`). -/
inductive CorrOrigin where
  | foundation
  | sysrootFoundation
  | vendorMiri
  | repo (role : SourceRole)
  deriving BEq, DecidableEq

/-- Return `none` when Pass 2 permits a constant `cName` in `src` to reference
`dep` in module `depOrigin` (`dst`), or `some message` when forbidden:

- External foundation/vendor origins never reference repository declarations,
  and `.foundation` never references `.sysrootFoundation` or `.vendorMiri`.
- `.trusted .vetted` constants remain isolated to `.foundation` and
  `.trusted .vetted` (never `.sysrootFoundation`, `.vendorMiri`, or
  `.trusted (.candidate _)`).
- `.trusted (.candidate _)` constants (such as `Trusted.Correspondence`) may
  reference `.foundation`, `.sysrootFoundation`, `.vendorMiri`, or
  `.trusted _`, never `.theory`. -/
def CorrOrigin.edgeViolation? (cName : Name) (src : CorrOrigin)
    (dep depOrigin : Name) (dst : CorrOrigin) : Option String :=
  match src, dst with
  | .foundation, .foundation => none
  | .foundation, .sysrootFoundation | .foundation, .vendorMiri
  | .foundation, .repo _ =>
    some s!"authority violation: {cName} references {dep} from {depOrigin}"
  | .sysrootFoundation, .foundation | .sysrootFoundation, .sysrootFoundation =>
    none
  | .sysrootFoundation, .vendorMiri | .sysrootFoundation, .repo _ =>
    some s!"authority violation: {cName} references {dep} from {depOrigin}"
  | .vendorMiri, .foundation | .vendorMiri, .sysrootFoundation
  | .vendorMiri, .vendorMiri => none
  | .vendorMiri, .repo _ =>
    some s!"authority violation: {cName} references {dep} from {depOrigin}"
  | .repo (.trusted .vetted), .foundation
  | .repo (.trusted .vetted), .repo (.trusted .vetted) => none
  | .repo (.trusted .vetted), .sysrootFoundation
  | .repo (.trusted .vetted), .vendorMiri =>
    some (s!"vetted constant {cName} references non-foundation " ++
      s!"constant {dep} from {depOrigin}")
  | .repo (.trusted .vetted), .repo (.trusted depTier) =>
    some s!"vetted constant {cName} references {depTier.render} constant {dep}"
  | .repo (.trusted _), .repo .theory =>
    some (s!"Trusted constant {cName} references {dep} from " ++
      s!"non-Trusted module {depOrigin}")
  | .repo (.trusted (.candidate _)), .foundation
  | .repo (.trusted (.candidate _)), .sysrootFoundation
  | .repo (.trusted (.candidate _)), .vendorMiri
  | .repo (.trusted (.candidate _)), .repo (.trusted _) => none
  | .repo .theory, .foundation | .repo .theory, .sysrootFoundation
  | .repo .theory, .vendorMiri | .repo .theory, .repo _ => none

/-- Return `none` when the compiled `.olean` header of Pass 2 module `m` in
`src` may import module `imp` in `dst`, or `some message` when forbidden:

- External origins never import repository modules: `.foundation` imports only
  `.foundation`, `.sysrootFoundation` imports only `.foundation` and
  `.sysrootFoundation`, and `.vendorMiri` imports no `.repo _` module.
- `.trusted .vetted` modules import only `.foundation` and `.trusted .vetted`
  modules (never `.sysrootFoundation`, `.vendorMiri`,
  `.trusted (.candidate _)`, or `.theory`).
- `.trusted (.candidate _)` modules never import `.theory` modules (including
  `theory/` modules such as `Anneal.MirWp` and every `correspondence/` module).

As in `RepoOrigin.importViolation?`, `edgeViolation?` separately checks every
constant reference across an admitted import. -/
def CorrOrigin.importViolation? (m : Name) (src : CorrOrigin) (imp : Name)
    (dst : CorrOrigin) : Option String :=
  match src, dst with
  | .foundation, .foundation => none
  | .foundation, .sysrootFoundation | .foundation, .vendorMiri
  | .foundation, .repo _ =>
    some s!"foundation module {m} cannot import {imp}"
  | .sysrootFoundation, .foundation | .sysrootFoundation, .sysrootFoundation =>
    none
  | .sysrootFoundation, .vendorMiri | .sysrootFoundation, .repo _ =>
    some s!"sysroot module {m} cannot import {imp}"
  | .vendorMiri, .foundation | .vendorMiri, .sysrootFoundation
  | .vendorMiri, .vendorMiri => none
  | .vendorMiri, .repo _ =>
    some s!"vendor Miri module {m} cannot import {imp}"
  | .repo (.trusted .vetted), .foundation
  | .repo (.trusted .vetted), .repo (.trusted .vetted) => none
  | .repo (.trusted .vetted), .sysrootFoundation
  | .repo (.trusted .vetted), .vendorMiri =>
    some s!"vetted module {m} cannot import non-foundation module {imp}"
  | .repo (.trusted .vetted), .repo (.trusted depTier) =>
    some s!"vetted module {m} cannot import {depTier.render} module {imp}"
  | .repo (.trusted _), .repo .theory =>
    some s!"Trusted module {m} cannot import non-Trusted module {imp}"
  | .repo (.trusted (.candidate _)), .foundation
  | .repo (.trusted (.candidate _)), .sysrootFoundation
  | .repo (.trusted (.candidate _)), .vendorMiri
  | .repo (.trusted (.candidate _)), .repo (.trusted _) => none
  | .repo .theory, .foundation | .repo .theory, .sysrootFoundation
  | .repo .theory, .vendorMiri | .repo .theory, .repo _ => none

/-- Represents the authority of an authenticated target source, independent of
its namespace. -/
inductive TargetRole where
  | model | specification | capture | expected | proof
  deriving BEq, DecidableEq

/-- Parse the closed role vocabulary shared with the Rust runner. -/
def TargetRole.parse? : String → Option TargetRole
  | "model" => some .model
  | "specification" => some .specification
  | "capture" => some .capture
  | "expected" => some .expected
  | "proof" => some .proof
  | _ => none

/-- Return `true` when a target source with `role` may depend on a source with
role `dep`. Model and specification meanings cannot depend on unreviewed proof
helpers. Capture is independent of specifications, and Expected may use all
reviewed roles. The Rust runner enforces the same rule on parsed imports. -/
def TargetRole.allows (role dep : TargetRole) : Bool :=
  match role with
  | .model => dep == .model
  | .specification => dep == .model || dep == .specification
  | .capture => dep == .model || dep == .capture
  | .expected => dep != .proof
  | .proof => true

/-- Partitions every loaded module during external target verification
(`"target-audit"`): foundation, checked libraries, and target sources. -/
inductive TargetOrigin where
  | foundation | library | source (role : TargetRole)
  deriving BEq, DecidableEq

/-- Return `none` when Target Pass permits a constant `cName` in `src` to
reference `dep` in `dst`, or `some message` when forbidden. Installed libraries
never reference target sources, and target sources obey `TargetRole.allows`. -/
def TargetOrigin.edgeViolation? (cName : Name) (src : TargetOrigin)
    (dep : Name) (dst : TargetOrigin) : Option String :=
  match src, dst with
  | .foundation, .foundation => none
  | .foundation, .library | .foundation, .source _ =>
    some s!"target authority violation {cName} references {dep}"
  | .library, .source _ =>
    some s!"installed library {cName} references target source {dep}"
  | .library, .foundation | .library, .library => none
  | .source r, .source d =>
    if r.allows d then none
    else some s!"target authority violation {cName} references {dep}"
  | .source _, .foundation | .source _, .library => none

/-- Return `true` when Target Pass permits a constant in `src` to reference
`dst`. -/
def TargetOrigin.allows (src dst : TargetOrigin) : Bool :=
  (src.edgeViolation? .anonymous .anonymous dst).isNone

/-- Per-module admission mode (seam S1), orthogonal to `TargetOrigin` and
`TargetRole`. Phase 1 admits only `.replayed`; `.sealed` fails closed until
sealed-prefix admission lands. -/
inductive ModuleAdmission where
  | replayed
  | sealed
  deriving BEq, DecidableEq

/-- Parse the closed admission vocabulary shared with the Rust runner. -/
def ModuleAdmission.parse? : String → Option ModuleAdmission
  | "replayed" => some .replayed
  | "sealed" => some .sealed
  | _ => none

/-- Session-shared replayable prefix kernel environment (seam S3).
`kenv` grows monotonically as obligations replay new prefix constants while
`shapes` caches their verified shapes. Suffix constants are always replayed
onto a fresh per-obligation branch of `kenv` and are never accumulated here. -/
structure PrefixEnv where
  baseKenv : Kernel.Environment
  baseModData : Std.HashMap Name ModuleData
  kenv : Kernel.Environment
  shapes : Std.HashMap Name ConstantInfo

/-- Initialize an empty `PrefixEnv` rooted at `base`. -/
def PrefixEnv.ofBase (base : Environment) : PrefixEnv :=
  let k := base.toKernelEnv
  let mods := Id.run do
    let mut acc : Std.HashMap Name ModuleData := {}
    for m in base.header.modules, d in base.header.moduleData do
      acc := acc.insert m.module d
    return acc
  { baseKenv := k, baseModData := mods, kenv := k, shapes := {} }

/-- State threaded across obligations inside `"target-session"`.
Never invokes `freeRegions` because cached `ConstantInfo` entries in
`prefixEnv?` may point into imported module regions across obligations. -/
structure SessionState where
  foundation : Array Name
  prefixEnv? : Option PrefixEnv := none

/-- Structured per-obligation verdict returned by `targetAuditObligation`. -/
inductive ObligationOutcome where
  | ok (report : Json)
  | isolated (reason : String)
  | rejected (phase category message : String)

/-- Predicate deciding whether constant `n` belongs to an obligation's exact
single-obligation `checkedEnv` domain (`foundation` ∪ `reached`), hiding extra
prefix constants cached in a session's shared `prefixKenv` from other
obligations. -/
def inReachScope (baseKenv : Kernel.Environment) (reached : NameSet)
    (n : Name) : Bool :=
  reached.contains n || (baseKenv.find? n).isSome

/-- Reach-scoped lookup in `env.checked`: returns `none` when `n` lies outside
the current obligation's `inScope` domain. -/
def findInScope? (env : Environment) (inScope : Name → Bool)
    (n : Name) : Option ConstantInfo :=
  if inScope n then env.checked.get.find? n else none

/-! ## JSON IPC and environment-loading helpers -/

/-- Throw a policy-rejection error prefixed with `"policy:"` (exit code 1). -/
def fail (message : String) : IO α :=
  throw <| IO.userError s!"policy:{message}"

/-- Preserve the kernel's result/error distinction in inspector reporting.
The pinned API calls these "Exceptions that can be raised by the kernel when
type checking new declarations" and includes resource and internal failures.
Treat the entire exception channel conservatively as operational, including
validation errors on deliberately malformed serialized proofs. All still reject;
only a completed comparison or an explicit policy check justifies policy:.
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L259-L279
-/
def kernelResult (operation : String) (result : Except Kernel.Exception α) :
    IO α := do
  match result with
  | .ok value => return value
  | .error error =>
    let detail ← (error.toMessageData {}).toString
    -- Keep a fixed operational prefix even if diagnostic names contain policy:.
    throw <| IO.userError s!"kernel operation failed ({operation}): {detail}"

/-- A completed false comparison is a policy mismatch; an exception is not.
The pinned isDefEqGuarded uses "else false" for errors, so it erases precisely
this reporting distinction. Call the unguarded Except API at each equality gate.
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L2795-L2799
-/
def requireKernelEquality (operation mismatch : String)
    (result : Except Kernel.Exception Bool) : IO Unit := do
  unless (← kernelResult operation result) do fail mismatch

/-- Extract and deserialize required field `key` from JSON object `j`. -/
def field [FromJson α] (j : Json) (key : String) : IO α :=
  IO.ofExcept <| j.getObjValAs? α key

/-- Extract an array of dot-separated Lean `Name`s from JSON field `key`. -/
def names (j : Json) (key : String) : IO (Array Name) := do
  return (← field (α := Array String) j key).map String.toName

/-- Build the explicit module-to-artifact map (`NameMap ImportArtifacts`) from
`"artifacts"`, rejecting duplicate module entries. -/
def artifacts (j : Json) : IO (NameMap ImportArtifacts) := do
  let entries ← field (α := Array (String × Array (Array String))) j "artifacts"
  entries.foldlM (init := {}) fun acc (n, parts) => do
    let modName := n.toName
    if (acc.find? modName).isSome then
      fail s!"duplicate artifact module {n}"
    return acc.insert modName
      (.ofArrays (parts.map (·.map System.FilePath.mk)))

/-- Serialize the compiled module header import DAG of `env` as JSON. -/
def graph (env : Environment) : Json :=
  Json.mkObj <|
    (env.header.modules.zip env.header.moduleData).toList.map fun (m, d) =>
      (m.module.toString, toJson d.imports)

/-- Verify every `(k, ci)` entry in `env.checked.get.constants` satisfies
`!k.isAnonymous && !ci.name.isAnonymous && k == ci.name`. -/
def verifyCheckedEnvKeys (env : Environment)
    (ctx : String := "environment") : IO Unit := do
  for (k, ci) in env.checked.get.constants do
    if k.isAnonymous || ci.name.isAnonymous || k != ci.name then
      fail s!"mismatched checked environment key {k} for {ci.name} in {ctx}"

/-- Verify module/data header alignment and checked-environment keys on an
imported `Environment` and disable exporting. -/
def finalizeImportedEnv (env : Environment) : IO Environment := do
  unless env.header.modules.size == env.header.moduleData.size do
    throw <| IO.userError "module/data array alignment failure"
  verifyCheckedEnvKeys env "imported environment"
  return env.setExporting false

/-- Import `roots` from the explicit artifact map in `j` at `trustLevel := 0`
with `level := .private`.

- In `"preflight"`, `extensions := true` loads the authenticated foundation's
  parser extensions and initializers. Parsing source commands does not elaborate
  them, but this imported runtime code is trusted.
- In `"audit"` and `"target-audit"`, `extensions := false` skips module
  initializers and persistent extension-state reconstruction callbacks. Raw
  serialized extension entries remain in module data; logically reached
  declarations still undergo kernel replay.
- `"target-audit"` must never pass `extensions := true`; its compiler-attribute
  checks read those raw entries. The pinned `finalizeImport` attaches each
  module's serialized entries to every registered extension before, and
  regardless of, its `loadExts` branch. That branch calls each extension's
  import callback and requires `enableInitializersExecution` to run every
  imported `[init]` declaration, such as a target `initialize` block.
  https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L2376-L2404

The pinned importer warns that loading extensions "may use the interpreter"
and requires `enableInitializersExecution`. These are runtime effects, distinct
from checking declarations in a kernel environment.
https://github.com/leanprover/lean4/blob/5045d0056413266e57c625dcd7c365b10e377c52/src/Lean/Environment.lean#L2427-L2431 -/
def importEnv (j : Json) (roots : Array Name)
    (extensions := false) : IO Environment := do
  let arts ← artifacts j
  if extensions then unsafe enableInitializersExecution
  let env ← importModules
    (roots.map fun n => { module := n, importAll := true }) {}
    (trustLevel := 0) (plugins := #[]) (loadExts := extensions)
    (level := .private) (arts := arts)
  finalizeImportedEnv env

/-- Import `roots` at `trustLevel := 0` with `plugins := #[]` and
`level := .private` using the configured search path.

- In `"correspondence-preflight"`, `extensions := true` (with
  `level := .private` and `enableInitializersExecution`) loads the Pass 2 union
  compile environment (`foundation`, Pass 1 `trusted/`, compiled untrusted Pass
  1 `theory/`, and pinned `vendorMiri`) so `Parser.parseCommand` sees unscoped
  syntax visible to `lean` during Pass 2 compilation and
  `collectScopedExtensionNamespaces` sees every namespace with scoped
  extensions. Doing so runs pinned vendored `[init]` initializers (via
  `finalizePersistentExtensions` -> `runInitAttrs`, which can register
  user-defined environment extensions), evaluates pinned vendored tactic
  `elab`s (via `KeyedDeclsAttribute.ofOLeanEntry` / `evalConstCheck`), and
  deserializes compiled Pass 1 `theory/` extension entries (limited to
  plain-data entries by Pass 1's closed attribute allowlist) inside the
  inspector process. Human review of pinned vendored compile-time code is the
  security control against vendored side effects.
- In `"correspondence-audit"`, `extensions := false` skips module initializers
  and persistent extension-state reconstruction callbacks. -/
def importCorrEnv (roots : Array Name) (extensions := false) :
    IO Environment := do
  if extensions then unsafe enableInitializersExecution
  let env ← importModules (roots.map fun n => { module := n }) {}
    (trustLevel := 0) (plugins := #[]) (loadExts := extensions)
    (level := .private)
  finalizeImportedEnv env

/-- Verify that the import DAG recorded in the `.olean` headers of `env` is
identical to the admitted `"graph"` from `"preflight"` or `"headers"`. -/
def validateGraph (j : Json) (env : Environment) : IO Unit := do
  let expected ← field (α := Json) j "graph"
  unless graph env == expected do
    fail "compiled module/import DAG differs from admitted DAG"

end TrustedBoundary
