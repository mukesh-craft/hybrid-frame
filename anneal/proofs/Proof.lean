module
prelude
public import Expected
import Anneal.MirWp
import Anneal.AiPcc.MirPcc

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc

-- TODO(CI, Ubuntu): discharge both holes from the generated capture;
-- neither can be completed from source alone on this macOS host
-- (no Lean / Linux Anneal toolchain), and no full verify has run yet.
-- 1. BodyVerified for the single captured decide body: pattern from
--    the bundled scalar asset (intro id body found; cases id ...)
--    or bodyVerified_of_safe (tests/corpora/scalar_specs).
-- 2. Spec.decideProperty Captured.program: per the scalar asset,
--    prove an execProg/wpProg execution of entry body 0 for
--    symbolic i64 args (via wpProg_of_execProg and
--    wellFormed_and_spec_of_wp), case-splitting on the decoded
--    arguments exactly where Spec.decideInt branches; the fuel and
--    step lemmas must come from the captured MIR (--artifacts).
-- The six rfls likewise assume the capture is Profile v1,
-- single-body, selected-unit decide at index 0, as
-- Spec.decideProperty states.
public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · intro defId body found
    cases defId with
    | zero =>
      injection found with hEq
      subst hEq
      exact AutoProve.bodyVerified_of_autoVerifyAcyclic rfl rfl (by decide)
    | succ _ => cases found

end Proof
