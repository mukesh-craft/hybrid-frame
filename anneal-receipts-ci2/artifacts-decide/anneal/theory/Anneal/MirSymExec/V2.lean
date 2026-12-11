-- Copyright 2026 The Fuchsia Authors
--
-- Licensed under a BSD-style license <LICENSE-BSD>, Apache License, Version 2.0
-- <LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0>, or the MIT
-- license <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your option.
-- This file may not be copied, modified, or distributed except according to
-- those terms.

module
prelude
public import Init.NotationExtra
public import Trusted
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
public import Anneal.MirSymExec.V2.Soundness
public import Anneal.MirSymExec.V2.AutoCuts

public section

namespace Anneal.MirSymExec.V2

/-!
# Profile v2 Modular Cutpoint Symbolic Executor (`Anneal.MirSymExec.V2`)

Thin Pass-1 (`0` `._unsafe_rec`, `0` `_sparseCasesOn`, `0` `AST_REC`,
`{propext}`-only axioms) umbrella re-exporting all submodules of the Profile v2
symbolic execution stack:

1. `Anneal.MirSymExec.V2.BinTreeLocals` — Balanced `O(log N)` span-indexed
   `BinTree` local frames, type/block tables, and `binTreeToListMapOpt`
   concretization bridge.
2. `Anneal.MirSymExec.V2.MemLawsBytes` — Byte-level `readBytes`/`writeBytes`
   and `loadIndirectV2`/`storeIndirectV2` read-after-write and disjointness
   laws, plus the typed `readMemPtrV2` and `writeMemPtrV2` dereference
   primitives.
3. `Anneal.MirSymExec.V2.MemLawsCodec` — Codec round-trip discharge lemmas for
   `Int`, `Bool`, `Unit`, and thin `PtrVal` encodings.
4. `Anneal.MirSymExec.V2.MemLaws` — Typed read-after-write and disjointness
   laws (`readMemPtrV2_writeMemPtrV2_same`,
   `readMemPtrV2_writeMemPtrV2_int_same`,
   `readMemPtrV2_writeMemPtrV2_bool_same`,
   `readMemPtrV2_writeMemPtrV2_disjoint`) and `memInCallerScope` preservation.
5. `Anneal.MirSymExec.V2.Values` — Mutual `SymMemV2` memory terms and
   `SymValV2` value expressions (`structVal`, `ptrAdd`, `load`, `ptrToPtr`,
   `sliceLen`, `sliceConstElemPtr`, `sliceDynElemPtr`, `discriminant`),
   `SymTreeV2`, `SymSwitchBranchesV2`, and `SymTreeHoldsV2`.
6. `Anneal.MirSymExec.V2.Exec` — Kernel-reducible `symStepStmtWithTreesV2`,
   `symStepTermWithTreesV2`, `isCutSiteV2` (`cutBlocks` / `cutSites`),
   `symExecTreeV2`, and `symExecFromCutStepV2`.
7. `Anneal.MirSymExec.V2.SoundnessOperand` — Symbolic operand, projection, and
   dereference soundness bridges to `Trusted.MirSemantics`.
8. `Anneal.MirSymExec.V2.SoundnessHelpers` — Rvalue evaluation soundness lemmas
   and ergonomic codec/projection verification helpers.
9. `Anneal.MirSymExec.V2.SoundnessCopyHazard` — Pointer write, `BinTree` slot
   preservation, operand copy-span, and aggregate copy-hazard lemmas.
10. `Anneal.MirSymExec.V2.SoundnessStmt` — Statement-level soundness for local,
    dereference, slice-element, and struct assignments plus copy-hazard checks.
11. `Anneal.MirSymExec.V2.Soundness` — Core `wpUntilOkV2`, `RunsV2`, and
    `symExecV2_exact_of_tree` adequacy bridges across statements and all
    supported terminators (including integer `SwitchInt`, `.coreCall`, and
    `.sysrootCall`).
12. `Anneal.MirSymExec.V2.AutoCuts` — `auto_cut_blocks` loop header + DAG
    join-explosion cutpoint discovery (`BinTree` traversal with sorted-list cut
    tracking, `O(V log V + E * (log V + H))`) and `Anneal.LoopInvV2`
    loop-composition combinators.
-/

end Anneal.MirSymExec.V2

end
