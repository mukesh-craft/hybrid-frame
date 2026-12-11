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
public import Anneal.MirSymExec.V2.BinTreeLocals
public import Anneal.MirSymExec.V2.MemLaws
public import Anneal.MirSymExec.V2.Values
public import Anneal.MirSymExec.V2.Exec.AstHelpers
public import Anneal.MirSymExec.V2.Exec.OpsAndCoreCalls
public import Anneal.MirSymExec.V2.Exec.Eval
public import Anneal.MirSymExec.V2.Exec.CopyHazard
public import Anneal.MirSymExec.V2.Exec.Step

public section

/-!
# Stage A — Kernel-Reducible Profile v2 Symbolic Executor (`Anneal.MirSymExec.V2.Exec`)

Thin Pass-1 (`0` `._unsafe_rec`, `0` `_sparseCasesOn`, `0` `AST_REC`,
`{propext}`-only) stability barrel re-exporting all five submodules of the
Profile v2 symbolic executor so downstream consumers importing
`Anneal.MirSymExec.V2.Exec` preserve every declaration verbatim:

1. `Anneal.MirSymExec.V2.Exec.AstHelpers` — pure AST, projection, type
   inspection, list-indexing, and cut-site predicates.
2. `Anneal.MirSymExec.V2.Exec.OpsAndCoreCalls` — symbolic projection builders,
   static binary-op return types, `symEvalCoreCallV2`, and `evalSymConstV2`.
3. `Anneal.MirSymExec.V2.Exec.Eval` — dereference-place resolution, symbolic
   operand evaluation, `ptrToPtr` cast checks, and `symEvalRvalueWithTreesV2`.
4. `Anneal.MirSymExec.V2.Exec.CopyHazard` — local and dereference assignment
   copy-hazard checks (`symAssignHazardSafe`, `symDerefAssignHazardObs`).
5. `Anneal.MirSymExec.V2.Exec.Step` — `symStepStmtWithTreesV2`,
   `symStepTermWithTreesV2`, `symExecTreeV2WithTrees`, `symExecTreeV2`, and
   `symExecFromCutStepV2`.
-/

end
