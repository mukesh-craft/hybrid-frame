module
prelude
public import Expected
import Anneal.MirWp

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp

-- Replace the placeholder hole below with `bodyVerified_of_safe` / `Anneal.MirWp`
-- proofs for each captured body in `Captured.program.bodies`.
-- Run `cargo anneal skill --example` or `cargo anneal init --standalone`
-- to inspect a complete worked proof.
public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, True.intro⟩
  exact ?_

end Proof
