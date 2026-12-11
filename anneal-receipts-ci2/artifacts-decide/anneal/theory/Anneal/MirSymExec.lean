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
public import Anneal.MirSymExec.Exec

public section

namespace Anneal.MirSymExec

/-!
# Reflective Multi-Variable MIR Symbolic Executor (`Anneal.MirSymExec`)

Thin `public import` umbrella re-exporting the cohesive submodules of the
Profile v1 reflective symbolic executor under `Anneal.MirSymExec.*`.
-/

end Anneal.MirSymExec

end
