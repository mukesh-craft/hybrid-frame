-- Specification for decide in src/lib.rs (selected unit
-- anneal/requests/decide.json, roots = ["decide"]).
--
-- Scope note: decide calls no helpers -- it is pure i64
-- comparisons/branching over the ENG_*/OP_* constants, which capture
-- inlines -- so the captured program is the single decide body at
-- index 0. Everything else in the crate (select_engine, select_target,
-- the numeric-packing kernels) is outside this selected-unit scope and
-- is not claimed by this spec.
--
-- Contract channels (agreeing): the doc comment on decide in
-- src/lib.rs, its bit-identical Python mirror _select_engine_py in
-- hybrid_frame/_selector.py, and test_hybrid_frame_selector.py.
module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- Engine codes (src/lib.rs ENG_PANDAS / ENG_DUCKDB / ENG_NONE). -/
def engPandas : Int := 0
def engDuckdb : Int := 1
def engNone : Int := 2

/-- Operation codes (src/lib.rs OP_*, 0..10). -/
def opFilter : Int := 0
def opGroupby : Int := 1
def opSort : Int := 2
def opDistinct : Int := 3
def opJoin : Int := 4
def opSetop : Int := 5
def opSample : Int := 6
def opMetadata : Int := 7
def opPandasOnly : Int := 8
def opColumnar : Int := 9
def opFilterSimple : Int := 10

/-- Mathematical (signed i64) value of a well-typed scalar argument. -/
noncomputable def i64Int (bits : BitVec 128) : Int :=
  decodeScalar ⟨.i64, true, bits⟩

/-- Reference routing model over mathematical integers: the decision
table of decide (src/lib.rs, mirrored by _select_engine_py), stated
over decoded i64 values rather than MIR. Clauses, in Rust evaluation
order:

1. current = ENG_NONE: OP_PANDAS_ONLY -> ENG_PANDAS, else prefer
   (returned unchanged, whatever its value).
2. OP_METADATA / OP_COLUMNAR (current != ENG_NONE): stay --
   return current unchanged.
3. OP_PANDAS_ONLY (current != ENG_NONE): ENG_PANDAS.
4. current = ENG_DUCKDB (remaining ops): stay ENG_DUCKDB.
5. Otherwise (in particular current = ENG_PANDAS): small-data bypass --
   bypassable ops (GROUPBY/SORT/DISTINCT/FILTER_SIMPLE) with known size
   (rows >= 0 and rows < thrRows) and the bytes guard
   (thrBytes <= 0 disables it, otherwise nbytes < 0 (unknown) or
   nbytes < thrBytes) stay ENG_PANDAS.
6. Everything else -> ENG_DUCKDB; in particular FILTER/JOIN/SETOP/SAMPLE
   from Pandas always route to DuckDB, as do bypassable ops at or over
   either threshold.

Clause 5 is reached for every current outside {ENG_NONE, ENG_DUCKDB};
the model deliberately has no extra current = ENG_PANDAS guard,
because the Rust has none. -/
def decideInt (current op rows nbytes thrRows thrBytes prefer : Int) : Int :=
  if current = engNone then
    (if op = opPandasOnly then engPandas else prefer)
  else if op = opMetadata then
    current
  else if op = opPandasOnly then
    engPandas
  else if op = opColumnar then
    current
  else if current = engDuckdb then
    engDuckdb
  else if (op = opGroupby ∨ op = opSort ∨ op = opDistinct ∨
        op = opFilterSimple) ∧
      0 ≤ rows ∧ rows < thrRows ∧
      (thrBytes ≤ 0 ∨ nbytes < 0 ∨ nbytes < thrBytes) then
    engPandas
  else
    engDuckdb

/-- Expected terminal outcome: .returned of the i64 engine code
decideInt ... (truncated to i64 bits, as in the multi-arg scalar
corpus specs), with empty caller memory. -/
noncomputable def expectedOut
    (current op rows nbytes thrRows thrBytes prefer : Int) : TerminalOut :=
  .returned ⟨.scalar ⟨.i64, true,
      truncateBits .i64 (bvOfInt 128
        (decideInt current op rows nbytes thrRows thrBytes prefer))⟩,
    ⟨[]⟩⟩

/-- Total correctness of decide for every well-typed i64 argument
tuple, in the shape of the bundled scalar example's returnsZero
(SatisfiesPost + non-divergence + Behavior), generalised from
zero arguments to the seven i64 parameters in Rust signature order
(current, op, rows, nbytes, thr_rows, thr_bytes, prefer). -/
noncomputable def decideProperty (program : Program) : Prop :=
  ∃ body, program.bodies = [body] ∧
    ∀ bCurrent bOp bRows bNbytes bThrRows bThrBytes bPrefer : BitVec 128,
      truncateBits .i64 bCurrent = bCurrent →
      truncateBits .i64 bOp = bOp →
      truncateBits .i64 bRows = bRows →
      truncateBits .i64 bNbytes = bNbytes →
      truncateBits .i64 bThrRows = bThrRows →
      truncateBits .i64 bThrBytes = bThrBytes →
      truncateBits .i64 bPrefer = bPrefer →
      let entry := entryProgForBody program 0
      let call : Query :=
        { args :=
          [.scalar ⟨.i64, true, bCurrent⟩,
           .scalar ⟨.i64, true, bOp⟩,
           .scalar ⟨.i64, true, bRows⟩,
           .scalar ⟨.i64, true, bNbytes⟩,
           .scalar ⟨.i64, true, bThrRows⟩,
           .scalar ⟨.i64, true, bThrBytes⟩,
           .scalar ⟨.i64, true, bPrefer⟩] }
      let expected := expectedOut (i64Int bCurrent) (i64Int bOp)
        (i64Int bRows) (i64Int bNbytes) (i64Int bThrRows)
        (i64Int bThrBytes) (i64Int bPrefer)
      SatisfiesPost entry call (fun outcome => outcome = expected) ∧
        (¬ Diverges entry call) ∧ Behavior entry call expected

/-- decide is a safe function, Specs.safety is never consulted for
it (BodyVerified applies safetyPre only when body.isUnsafe), and
it is total over all i64 tuples (rows = -1 means "size unknown",
thr_bytes <= 0 disables the bytes check), so there is no caller
precondition to state: safety is True (non-vacuous -- the property
quantifies over all truncated i64 tuples, e.g. the all-zero tuple) and
the whole contract lives in property. -/
noncomputable def specs : Specs := ⟨fun _ _ => True, decideProperty⟩

end Spec

end
