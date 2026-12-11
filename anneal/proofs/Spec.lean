-- Scaffolded by cargo anneal init (cargo-anneal 0.2.0-alpha.17).
-- TODO(spec): replace the True property with the decide() routing
-- contract mirrored in Lean (see src/lib.rs fn decide); keep in sync.
module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- Crate-level safety and functional specification.
Replace `property` (and any `unsafe` caller preconditions in `safety`) with
the behavior your crate must satisfy. -/
def specs : Specs where
  safety := fun _ _ => True
  property := fun _ => True

end Spec

end
