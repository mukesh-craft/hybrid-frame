-- Copyright 2026 The Fuchsia Authors
--
-- Licensed under a BSD-style license <LICENSE-BSD>, Apache License, Version 2.0
-- <LICENSE-APACHE or https://www.apache.org/licenses/LICENSE-2.0>, or the MIT
-- license <LICENSE-MIT or https://opensource.org/licenses/MIT>, at your option.
-- This file may not be copied, modified, or distributed except according to
-- those terms.

-- anneal-trust-tier: candidate:mir_semantics
module
prelude
public import Trusted.MirSemantics.Step.V1Core
public import Trusted.MirSemantics.Step.PlacesV2
public import Trusted.MirSemantics.Step.CoreDispatchV2
public import Trusted.MirSemantics.Step.RvaluesV2
public import Trusted.MirSemantics.Step.AssignV2
public import Trusted.MirSemantics.Step.CallsTermV2
public import Trusted.MirSemantics.Step.EvalStep

/-!
# Small-Step Execution Rules (`Trusted.MirSemantics.Step`)

Stability barrel re-exporting the seven acyclic `Trusted.MirSemantics.Step.*`
clusters so all downstream consumers continue importing
`Trusted.MirSemantics.Step` with unchanged constant names and types.
-/
