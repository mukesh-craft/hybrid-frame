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
public import Anneal.InitLemmas
public import Anneal.BitVec
public import Anneal.PureLift.BvLin
public import Anneal.Auto.LinCert
public import Anneal.BitTrieLrat

public section

/-!
# Bundled Residual-Discharge Theory Umbrella (`Anneal.Auto`)

Zero-TCB, Pass-1-audited (`foundation-lock.json` only, `{propext}`-only)
umbrella re-exporting Anneal's reflective residual-obligation libraries:

- `Anneal.Auto.LinCert`: sparse integer Farkas certificate checker sealed
  behind `BoolCertCut` (`{propext}`-only).
- `Anneal.BitVec`: arbitrary-width `getLsbD`, `getMsbD`, and bitwise algebra
  lemmas definitionally compatible with `Init.Data.BitVec.Basic`.
- `Anneal.PureLift.BvLin`: zero-axiom modular linear `BitVec` normalizer.
- `Anneal.BitTrieLrat`: reflective LRAT checker for bit-blasted goals.

Because Pass-1 `theory/` modules stay strictly tactic-restricted and free of
`Lean.Elab`/`Lean.Meta` imports (enforced by `TrustedBoundary.lean`), the
untrusted Lean 4 metaprogramming frontend (`anneal_auto` tactic, early
axiom-ceiling gating, Farkas oracle, and Core `Lean.addDecl` deferred
certificate helper) lives separately in `tools/anneal-auto/AnnealAuto.lean`.
-/

namespace Anneal.Auto

open Anneal.InitLemmas
open Anneal.BitVec
open Anneal.Auto.LinCert

/-! ## Constructive `BitVec` Bit-Mask Preservation Lemmas -/

/-- Setting bit `i` via `|||` and clearing a disjoint mask via `&&& ~~~maskClr`
preserves `getMsbD _ i = true`. Definitionally matches standard `|||`, `&&&`,
`~~~`, and `BitVec.getMsbD`. -/
theorem bv_getMsbD_or_and_not_true {w : Nat} (x maskSet maskClr : BitVec w)
    {i : Nat} (hi : i < w)
    (hSet : getMsbD maskSet i = true)
    (hClr : getMsbD maskClr i = false) :
    getMsbD (and (or x maskSet) (not maskClr)) i = true := by
  rw [getMsbD_and, getMsbD_or, getMsbD_not_of_lt _ hi, hSet, hClr,
    Bool.or_true]
  rfl

/-- Analogous `getLsbD` mask-preservation lemma for
`(x ||| maskSet) &&& ~~~maskClr`. -/
theorem bv_getLsbD_or_and_not_true {w : Nat} (x maskSet maskClr : BitVec w)
    {i : Nat} (hi : i < w)
    (hSet : getLsbD maskSet i = true)
    (hClr : getLsbD maskClr i = false) :
    getLsbD (and (or x maskSet) (not maskClr)) i = true := by
  rw [getLsbD_and, getLsbD_or, getLsbD_not_of_lt _ hi, hSet, hClr,
    Bool.or_true]
  rfl

/-- Clearing a bit via `&&& ~~~maskClr` guarantees `getMsbD _ i = false`. -/
theorem bv_getMsbD_and_not_false {w : Nat} (x maskClr : BitVec w)
    {i : Nat} (hi : i < w)
    (hClr : getMsbD maskClr i = true) :
    getMsbD (and x (not maskClr)) i = false := by
  rw [getMsbD_and, getMsbD_not_of_lt _ hi, hClr]
  exact Bool.and_false (getMsbD x i)

/-- Clearing a bit via `&&& ~~~maskClr` guarantees `getLsbD _ i = false`. -/
theorem bv_getLsbD_and_not_false {w : Nat} (x maskClr : BitVec w)
    {i : Nat} (hi : i < w)
    (hClr : getLsbD maskClr i = true) :
    getLsbD (and x (not maskClr)) i = false := by
  rw [getLsbD_and, getLsbD_not_of_lt _ hi, hClr]
  exact Bool.and_false (getLsbD x i)

/-! ## Funext-Free `{propext}` `BitVec` ↔ `Nat.testBit` Bridge

Bridge lemmas re-exporting `Anneal.BitVec` and `Anneal.NatBitwise`'s
`funext`-free (`Nat.fix` unfolding, zero `Quot.sound`, zero `Classical.choice`)
`Nat.testBit` characterizations directly under `Anneal.Auto`. Because
`Anneal.BitVec.getMsbD`, `Anneal.BitVec.getLsbD`, `Nat.land`, `Nat.lor`, and
`Nat.xor` are definitionally equal (`rfl`) to `Init.Data.BitVec.Basic`'s
counterparts, customer proof modules importing only `Anneal.Auto` can discharge
bit-mask goals without importing `Init.Data.BitVec.Lemmas` or `Lean`. -/

/-- Reduce `getMsbD x i` directly to `x.toNat.testBit (w - 1 - i)` when `i < w`.
Definitionally matches `BitVec.getMsbD`. -/
theorem bv_getMsbD_eq_testBit {w : Nat} (x : BitVec w) (i : Nat) (hi : i < w) :
    getMsbD x i = x.toNat.testBit (w - 1 - i) := by
  unfold getMsbD getLsbD
  rw [decide_eq_true hi]
  rfl

/-- `getLsbD x i` is definitionally `x.toNat.testBit i`. -/
theorem bv_getLsbD_eq_testBit {w : Nat} (x : BitVec w) (i : Nat) :
    getLsbD x i = x.toNat.testBit i :=
  rfl

/-- Funext-free `{propext}` `Nat.testBit` distribution over `Nat.land`
(`&&&`). -/
theorem nat_testBit_land (n m i : Nat) :
    (Nat.land n m).testBit i = (n.testBit i && m.testBit i) :=
  Anneal.NatBitwise.testBit_land n m i

/-- Funext-free `{propext}` `Nat.testBit` distribution over `Nat.lor`
(`|||`). -/
theorem nat_testBit_lor (n m i : Nat) :
    (Nat.lor n m).testBit i = (n.testBit i || m.testBit i) :=
  Anneal.NatBitwise.testBit_lor n m i

/-- Funext-free `{propext}` `Nat.testBit` distribution over `Nat.xor`
(`^^^`). -/
theorem nat_testBit_xor (n m i : Nat) :
    (Nat.xor n m).testBit i = (n.testBit i != m.testBit i) :=
  Anneal.NatBitwise.testBit_xor n m i

/-- Zero-axiom `false != b = b` helper (avoids `Init.Data.Bool` in `prelude`
proofs). -/
theorem bool_false_bne (b : Bool) : (false != b) = b := by
  cases b <;> rfl

/-- Zero-axiom `a != false = a` helper (avoids `Init.Data.Bool` in `prelude`
proofs). -/
theorem bool_bne_false (a : Bool) : (a != false) = a := by
  cases a <;> rfl

/-! ## Constructive Arithmetic Residual Helpers (Zero Axioms) -/

/-- Every `BitVec w` satisfies `b.toNat < Nat.pow 2 w`. -/
@[simp] theorem bv_toNat_lt {w : Nat} (b : BitVec w) :
    b.toNat < Nat.pow 2 w :=
  b.isLt

/-- `Int.ofNat n` is never negative. -/
@[simp] theorem int_not_ofNat_lt_zero (n : Nat) : ¬ (Int.ofNat n < 0) :=
  fun h => nomatch h

/-- `a + b < c → b < c` on `Nat`. -/
theorem nat_lt_of_add_lt_right {a b c : Nat} (h : a + b < c) : b < c :=
  Nat.lt_of_le_of_lt (Nat.le_add_left b a) h

/-- `a + b < c → a < c` on `Nat`. -/
theorem nat_lt_of_add_lt_left {a b c : Nat} (h : a + b < c) : a < c :=
  Nat.lt_of_le_of_lt (Nat.le_add_right a b) h

/-- `a - b < c` whenever `a < c` on `Nat`. -/
theorem nat_sub_lt_of_lt {a b c : Nat} (h : a < c) : a - b < c :=
  Nat.lt_of_le_of_lt (Nat.sub_le a b) h

/-- `a + (b - a) = b` when `a ≤ b` on `Nat`. -/
theorem nat_add_sub_of_le {a b : Nat} (h : a ≤ b) : a + (b - a) = b :=
  Nat.add_sub_of_le h

/-- `Nat.pow 2 64 < Nat.pow 2 128`. -/
theorem nat_pow64_lt_pow128 : Nat.pow 2 64 < Nat.pow 2 128 := by
  decide

end Anneal.Auto
end
