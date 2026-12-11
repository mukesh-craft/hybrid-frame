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
public import Anneal.MirSymExec.V2.Soundness.TermSteps
public import Anneal.MirSymExec.V2.Soundness.CoreCalls
public import Anneal.MirSymExec.V2.Soundness.Tree
public import Anneal.MirSymExec.V2.Soundness.Adequacy

public section

/-!
# Top-Level Soundness & Adequacy (`Anneal.MirSymExec.V2.Soundness`)

Thin Pass-1 (`0` `._unsafe_rec`, `0` `_sparseCasesOn`, `0` `AST_REC`,
`{propext}`-only) stability barrel re-exporting all four submodules of
Profile v2 symbolic execution soundness so downstream consumers importing
`Anneal.MirSymExec.V2.Soundness` preserve every declaration verbatim:

1. `Anneal.MirSymExec.V2.Soundness.TermSteps` — single-step `evalStepV2`
   bridges for `.return_`, `.switchInt`, `.assert`, `.sysrootCall`, and
   immediate/partial local writes.
2. `Anneal.MirSymExec.V2.Soundness.CoreCalls` — `isSymSupportedCoreCallV2`
   and `symEvalCoreCallV2_sound`.
3. `Anneal.MirSymExec.V2.Soundness.Tree` — recursive `wpUntilOkV2` and
   `RunsV2` soundness for `symExecTreeV2WithTrees`, `symExecTreeV2`, and
   `symExecFromCutStepV2`.
4. `Anneal.MirSymExec.V2.Soundness.Adequacy` — entry `BinTree` concretization,
   end-to-end adequacy (`symExecV2_exact_of_tree_forArgs`,
   `symExecV2_exact_of_tree`), and `symExecV2_identity_verified`.
-/

end
