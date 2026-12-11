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
public import Trusted.MirSemantics
public import Anneal.InitLemmas
public import Anneal.SccSharding.BinChunkTree

public section

/-!
# Balanced `BinTree` Frame Operations (`Anneal.MirSymExec.V2.BinTreeLocals`)

Pass-1-clean (`0` `._unsafe_rec`, `{propext}`-only axioms) `O(log N)` lookup and
update operations over `Anneal.SccSharding.BinChunkTree`, used to store MIR
locals (`SymFrameV2.locals`), body types, and basic blocks without `O(N)` list
scans:

1. **Balanced Construction (`binTreeOfList`):** Bottom-up `O(N)` pairwise merge
   preserving exact `toList` element order and `wf`.
2. **`O(log N)` Update (`binTreeSet?`):** Replaces an element at 0-based index
   `idx` in `⌈log₂ N⌉` branches while preserving subtree `size` and `wf`.
3. **Generic Concretization Bridge (`binTreeToListMapOpt`):** Maps a partial
   translator `f : α → Option β` across leaves into `Option (List β)`, with
   exact `getElem?` and `setElem?` preservation theorems on
   `Trusted.MirSemantics`.
-/

namespace Anneal.MirSymExec.V2

open Trusted.MirSemantics Anneal.SccSharding

/-- Balanced span-indexed binary tree re-exporting `BinChunkTree`. -/
abbrev BinTree (α : Type) := BinChunkTree α

/-- `O(log N)` random-access lookup on `BinTree`. -/
noncomputable abbrev binTreeGet? {α : Type} (t : BinTree α)
    (idx : Nat) : Option α :=
  BinChunkTree.get? t idx

/-- Structural well-formedness check on `BinTree`. -/
noncomputable abbrev binTreeWf {α : Type} (t : BinTree α) : Bool :=
  BinChunkTree.wf t

/-- Flatten `BinTree` to a list in left-to-right order. -/
noncomputable abbrev binTreeToList {α : Type} (t : BinTree α) :
    List α :=
  BinChunkTree.toList t

/-- Number of elements stored in `BinTree`. -/
noncomputable abbrev binTreeSize {α : Type} (t : BinTree α) : Nat :=
  BinChunkTree.size t

/-! ## 1. `O(log N)` Functional Update (`binTreeSet?`) -/

/-- Update element `idx` in `t` (`@BinChunkTree.rec`, zero `._unsafe_rec`),
returning `none` iff `idx ≥ t.size`. Preserves `size` and `wf`. -/
@[expose] noncomputable def binTreeSet? {α : Type} (t : BinTree α)
    (idx : Nat) (v : α) : Option (BinTree α) :=
  @BinChunkTree.rec α (fun _ => Nat → Option (BinTree α))
    (fun _ => none)
    (fun _ i => if Nat.beq i 0 then some (.leaf v) else none)
    (fun half l r setL setR i =>
      if Nat.blt i half then
        match setL i with
        | some l' => some (.branch half l' r)
        | none => none
      else
        match setR (i - half) with
        | some r' => some (.branch half l r')
        | none => none)
    t idx

private theorem bool_and_left {a b : Bool} (h : (a && b) = true) :
    a = true := by
  cases a with
  | false => cases b <;> nomatch h
  | true => rfl

private theorem bool_and_right {a b : Bool} (h : (a && b) = true) :
    b = true := by
  cases a with
  | false => cases b <;> nomatch h
  | true => exact h

private theorem ite_bool_true {α : Type} {c : Bool} {t e : α} (h : c = true) :
    (if c = true then t else e) = t := by
  rw [h]; rfl

private theorem ite_bool_false {α : Type} {c : Bool} {t e : α} (h : c = false) :
    (if c = true then t else e) = e := by
  rw [h]; rfl

private theorem setElem?_append_left {α : Type} :
    ∀ {xs ys : List α} {idx : Nat} {v : α},
      idx < xs.length →
      Trusted.MirSemantics.setElem? (xs ++ ys) idx v =
        (Trusted.MirSemantics.setElem? xs idx v).map (· ++ ys)
  | [], _, _, _, h => False.elim (Nat.not_lt_zero _ h)
  | _ :: _, _, 0, _, _ => rfl
  | x :: xs, ys, k + 1, v, h => by
    have hK : k < xs.length := Nat.lt_of_succ_lt_succ h
    change (match Trusted.MirSemantics.setElem? (xs ++ ys) k v with
      | some a => some (x :: a)
      | none => none) =
      (match Trusted.MirSemantics.setElem? xs k v with
       | some a => some (x :: a)
       | none => none).map (· ++ ys)
    rw [setElem?_append_left hK]
    cases Trusted.MirSemantics.setElem? xs k v <;> rfl

private theorem setElem?_append_right {α : Type} :
    ∀ {xs ys : List α} {idx : Nat} {v : α},
      xs.length ≤ idx →
      Trusted.MirSemantics.setElem? (xs ++ ys) idx v =
        (Trusted.MirSemantics.setElem? ys (idx - xs.length) v).map (xs ++ ·)
  | [], ys, idx, v, _ => by
    change Trusted.MirSemantics.setElem? ys idx v =
      (Trusted.MirSemantics.setElem? ys (idx - 0) v).map ([] ++ ·)
    rw [Nat.sub_zero]
    cases Trusted.MirSemantics.setElem? ys idx v <;> rfl
  | _ :: _, _, 0, _, h => False.elim (Nat.not_succ_le_zero _ h)
  | x :: xs, ys, k + 1, v, h => by
    have hK : xs.length ≤ k := Nat.le_of_succ_le_succ h
    change (match Trusted.MirSemantics.setElem? (xs ++ ys) k v with
      | some a => some (x :: a)
      | none => none) =
      (Trusted.MirSemantics.setElem? ys ((k + 1) - (xs.length + 1)) v).map
        (fun a => (x :: xs) ++ a)
    rw [setElem?_append_right hK, Nat.succ_sub_succ]
    cases Trusted.MirSemantics.setElem? ys (k - xs.length) v <;> rfl

private theorem binTreeSet?_leaf {α : Type} (x : α) (idx : Nat) (v : α) :
    binTreeSet? (.leaf x) idx v =
      if Nat.beq idx 0 then some (.leaf v) else none := rfl

private theorem binTreeSet?_branch {α : Type} (half : Nat)
    (l r : BinTree α) (idx : Nat) (v : α) :
    binTreeSet? (.branch half l r) idx v =
      if Nat.blt idx half then
        match binTreeSet? l idx v with
        | some l' => some (.branch half l' r)
        | none => none
      else
        match binTreeSet? r (idx - half) v with
        | some r' => some (.branch half l r')
        | none => none := rfl

/-- `binTreeSet?` preserves `BinChunkTree.size`. -/
theorem binTreeSet?_size {α : Type} :
    ∀ {t t' : BinTree α} {idx : Nat} {v : α},
      binTreeSet? t idx v = some t' →
      BinChunkTree.size t' = BinChunkTree.size t
  | .empty, _, _, _, h => by cases h
  | .leaf x, _, idx, v, h => by
    rw [binTreeSet?_leaf x idx v] at h
    cases hZ : Nat.beq idx 0 with
    | false => rw [hZ] at h; cases h
    | true => rw [hZ] at h; cases h; rfl
  | .branch half l r, t', idx, v, h => by
    rw [binTreeSet?_branch half l r idx v] at h
    cases hLt : Nat.blt idx half with
    | true =>
      rw [hLt, ite_bool_true rfl] at h
      cases hL : binTreeSet? l idx v with
      | none => rw [hL] at h; cases h
      | some l' =>
        rw [hL] at h; cases h
        change BinChunkTree.size l' + BinChunkTree.size r =
          BinChunkTree.size l + BinChunkTree.size r
        rw [binTreeSet?_size hL]
    | false =>
      rw [hLt, ite_bool_false rfl] at h
      cases hR : binTreeSet? r (idx - half) v with
      | none => rw [hR] at h; cases h
      | some r' =>
        rw [hR] at h; cases h
        change BinChunkTree.size l + BinChunkTree.size r' =
          BinChunkTree.size l + BinChunkTree.size r
        rw [binTreeSet?_size hR]

/-- `binTreeSet?` preserves `BinChunkTree.wf`. -/
theorem binTreeSet?_wf {α : Type} :
    ∀ {t t' : BinTree α} {idx : Nat} {v : α},
      BinChunkTree.wf t = true →
      binTreeSet? t idx v = some t' →
      BinChunkTree.wf t' = true
  | .empty, _, _, _, _, h => by cases h
  | .leaf x, _, idx, v, _, h => by
    rw [binTreeSet?_leaf x idx v] at h
    cases hZ : Nat.beq idx 0 with
    | false => rw [hZ] at h; cases h
    | true => rw [hZ] at h; cases h; rfl
  | .branch half l r, t', idx, v, hWf, h => by
    change (Nat.beq (BinChunkTree.size l) half &&
      (BinChunkTree.wf l && BinChunkTree.wf r)) = true at hWf
    have hHalf := bool_and_left hWf
    have hRest := bool_and_right hWf
    have hWfL := bool_and_left hRest
    have hWfR := bool_and_right hRest
    rw [binTreeSet?_branch half l r idx v] at h
    cases hLt : Nat.blt idx half with
    | true =>
      rw [hLt, ite_bool_true rfl] at h
      cases hL : binTreeSet? l idx v with
      | none => rw [hL] at h; cases h
      | some l' =>
        rw [hL] at h; cases h
        change (Nat.beq (BinChunkTree.size l') half &&
          (BinChunkTree.wf l' && BinChunkTree.wf r)) = true
        rw [binTreeSet?_size hL, hHalf, binTreeSet?_wf hWfL hL, hWfR]
        rfl
    | false =>
      rw [hLt, ite_bool_false rfl] at h
      cases hR : binTreeSet? r (idx - half) v with
      | none => rw [hR] at h; cases h
      | some r' =>
        rw [hR] at h; cases h
        change (Nat.beq (BinChunkTree.size l) half &&
          (BinChunkTree.wf l && BinChunkTree.wf r')) = true
        rw [hHalf, hWfL, binTreeSet?_wf hWfR hR]
        rfl

/-- Exact equivalence between `binTreeSet?` and `Trusted.MirSemantics.setElem?`
on `BinChunkTree.toList`. -/
theorem setElem?_toList_eq_binTreeSet? {α : Type} :
    ∀ {t : BinTree α},
      BinChunkTree.wf t = true →
      ∀ (idx : Nat) (v : α),
        Trusted.MirSemantics.setElem? (BinChunkTree.toList t) idx v =
          (binTreeSet? t idx v).map BinChunkTree.toList
  | .empty, _, idx, _ => by
    cases idx <;> rfl
  | .leaf _, _, idx, v => by
    cases idx with
    | zero => rfl
    | succ k => cases k <;> rfl
  | .branch half l r, hWf, idx, v => by
    change (Nat.beq (BinChunkTree.size l) half &&
      (BinChunkTree.wf l && BinChunkTree.wf r)) = true at hWf
    have hHalf : BinChunkTree.size l = half :=
      Nat.eq_of_beq_eq_true (bool_and_left hWf)
    have hRest := bool_and_right hWf
    have hWfL := bool_and_left hRest
    have hWfR := bool_and_right hRest
    change Trusted.MirSemantics.setElem?
        (BinChunkTree.toList l ++ BinChunkTree.toList r) idx v =
      (binTreeSet? (.branch half l r) idx v).map BinChunkTree.toList
    rw [binTreeSet?_branch half l r idx v]
    cases hBlt : Nat.blt idx half with
    | true =>
      have hLt : idx < (BinChunkTree.toList l).length := by
        rw [BinChunkTree.toList_length l, hHalf]
        exact Nat.ble_eq.mp hBlt
      rw [setElem?_append_left hLt, setElem?_toList_eq_binTreeSet? hWfL idx v,
        ite_bool_true rfl]
      cases binTreeSet? l idx v <;> rfl
    | false =>
      have hGe : (BinChunkTree.toList l).length ≤ idx := by
        rw [BinChunkTree.toList_length l, hHalf]
        refine Nat.not_lt.mp (fun hLt => ?_)
        have hb : Nat.blt idx half = true := Nat.ble_eq.mpr hLt
        rw [hb] at hBlt
        cases hBlt
      rw [setElem?_append_right hGe, BinChunkTree.toList_length l, hHalf,
        setElem?_toList_eq_binTreeSet? hWfR (idx - half) v,
        ite_bool_false rfl]
      cases binTreeSet? r (idx - half) v <;> rfl

/-! ## 2. `O(N)` Balanced `BinTree` Construction (`binTreeOfList`) -/

/-- Single adjacent-pair merging pass over size-annotated trees (`0`
`._unsafe_rec`, linear time). -/
@[expose] noncomputable def pairPassLoop {α : Type} :
    Option (Nat × BinTree α) → List (Nat × BinTree α) →
      List (Nat × BinTree α)
  | none, [] => []
  | some p, [] => [p]
  | none, p :: rest => pairPassLoop (some p) rest
  | some p1, p2 :: rest =>
    (p1.1 + p2.1, .branch p1.1 p1.2 p2.2) :: pairPassLoop none rest

/-- Right-fold fallback if `mergeLevels` runs out of merge fuel (preserves exact
list order and `wf`). -/
@[expose] noncomputable def foldRightBranches {α : Type} :
    List (Nat × BinTree α) → BinTree α
  | [] => .empty
  | p :: rest =>
    match rest with
    | [] => p.2
    | _ :: _ => .branch p.1 p.2 (foldRightBranches rest)

/-- Run up to `fuel` pairwise merge passes, stopping immediately when at most
one tree remains. -/
@[expose] noncomputable def mergeLevels {α : Type} :
    Nat → List (Nat × BinTree α) → BinTree α
  | 0, ts => foldRightBranches ts
  | _, [] => .empty
  | n + 1, p :: rest =>
    match rest with
    | [] => p.2
    | _ :: _ => mergeLevels n (pairPassLoop none (p :: rest))

/-- Build a balanced `BinTree α` of depth `⌈log₂ N⌉` from `xs` in `O(N)` work
(`0` `._unsafe_rec`, zero extra axioms). -/
@[expose] noncomputable def binTreeOfList {α : Type} (xs : List α) : BinTree α :=
  mergeLevels (xs.length + 1) (xs.map (fun x => (1, BinChunkTree.leaf x)))

/-- Size-invariant and `wf` predicate for annotated trees. -/
@[expose] noncomputable def sizedTreesWf {α : Type} :
    List (Nat × BinTree α) → Bool
  | [] => true
  | (s, t) :: rest =>
    Nat.beq (BinChunkTree.size t) s && BinChunkTree.wf t && sizedTreesWf rest

/-- Flatten a list of size-annotated trees into a single list of elements. -/
@[expose] noncomputable def flattenSizedTrees {α : Type} :
    List (Nat × BinTree α) → List α
  | [] => []
  | (_, t) :: rest => BinChunkTree.toList t ++ flattenSizedTrees rest

private theorem sizedTreesWf_pairPassLoop {α : Type} :
    ∀ (pend : Option (Nat × BinTree α)) (ts : List (Nat × BinTree α)),
      (match pend with
       | none => True
       | some p => Nat.beq (BinChunkTree.size p.2) p.1 = true ∧ BinChunkTree.wf p.2 = true) →
      sizedTreesWf ts = true →
      sizedTreesWf (pairPassLoop pend ts) = true
  | none, [], _, _ => rfl
  | some (s, t), [], ⟨hSz, hWf⟩, _ => by
    dsimp only [pairPassLoop, sizedTreesWf]
    rw [hSz, hWf]
    rfl
  | none, (s, t) :: rest, _, hTs => by
    dsimp only [sizedTreesWf] at hTs
    have hS : Nat.beq (BinChunkTree.size t) s = true :=
      bool_and_left (bool_and_left hTs)
    have hW : BinChunkTree.wf t = true := bool_and_right (bool_and_left hTs)
    have hR : sizedTreesWf rest = true := bool_and_right hTs
    exact sizedTreesWf_pairPassLoop (some (s, t)) rest ⟨hS, hW⟩ hR
  | some (s1, t1), (s2, t2) :: rest, ⟨hS1, hW1⟩, hTs => by
    dsimp only [sizedTreesWf] at hTs
    have hS2 : Nat.beq (BinChunkTree.size t2) s2 = true :=
      bool_and_left (bool_and_left hTs)
    have hW2 : BinChunkTree.wf t2 = true := bool_and_right (bool_and_left hTs)
    have hR : sizedTreesWf rest = true := bool_and_right hTs
    have hSub : sizedTreesWf (pairPassLoop none rest) = true :=
      sizedTreesWf_pairPassLoop none rest trivial hR
    dsimp only [pairPassLoop, sizedTreesWf]
    have hSum : Nat.beq (BinChunkTree.size (BinChunkTree.branch s1 t1 t2)) (s1 + s2) = true := by
      change Nat.beq (BinChunkTree.size t1 + BinChunkTree.size t2) (s1 + s2) = true
      rw [Nat.eq_of_beq_eq_true hS1, Nat.eq_of_beq_eq_true hS2, Nat.beq_refl]
    have hBrWf : BinChunkTree.wf (BinChunkTree.branch s1 t1 t2) = true := by
      change (Nat.beq (BinChunkTree.size t1) s1 &&
        (BinChunkTree.wf t1 && BinChunkTree.wf t2)) = true
      rw [hS1, hW1, hW2]
      rfl
    rw [hSum, hBrWf, hSub]
    rfl

private theorem flatten_pairPassLoop {α : Type} :
    ∀ (pend : Option (Nat × BinTree α)) (ts : List (Nat × BinTree α)),
      flattenSizedTrees (pairPassLoop pend ts) =
        (match pend with
         | none => []
         | some p => BinChunkTree.toList p.2) ++ flattenSizedTrees ts
  | none, [] => rfl
  | some (_, t), [] => by
    change BinChunkTree.toList t ++ [] = BinChunkTree.toList t ++ []
    rfl
  | none, (s, t) :: rest => by
    dsimp only [pairPassLoop, flattenSizedTrees]
    rw [flatten_pairPassLoop (some (s, t)) rest]
    rfl
  | some (_, t1), (_, t2) :: rest => by
    dsimp only [pairPassLoop, flattenSizedTrees]
    rw [flatten_pairPassLoop none rest]
    change (BinChunkTree.toList t1 ++ BinChunkTree.toList t2) ++
        ([] ++ flattenSizedTrees rest) =
      BinChunkTree.toList t1 ++ (BinChunkTree.toList t2 ++ flattenSizedTrees rest)
    rw [List.nil_append, List.append_assoc]

private theorem wf_foldRightBranches {α : Type} :
    ∀ {ts : List (Nat × BinTree α)},
      sizedTreesWf ts = true → BinChunkTree.wf (foldRightBranches ts) = true
  | [], _ => rfl
  | (s, t) :: rest, hTs => by
    dsimp only [sizedTreesWf] at hTs
    have hS := bool_and_left (bool_and_left hTs)
    have hW := bool_and_right (bool_and_left hTs)
    have hR := bool_and_right hTs
    cases rest with
    | nil => exact hW
    | cons h t2 =>
      change (Nat.beq (BinChunkTree.size t) s &&
        (BinChunkTree.wf t && BinChunkTree.wf (foldRightBranches (h :: t2)))) = true
      rw [hS, hW, wf_foldRightBranches hR]
      rfl

private theorem toList_foldRightBranches {α : Type} :
    ∀ (ts : List (Nat × BinTree α)),
      BinChunkTree.toList (foldRightBranches ts) = flattenSizedTrees ts
  | [] => rfl
  | (_, t) :: rest => by
    cases rest with
    | nil =>
      change BinChunkTree.toList t = BinChunkTree.toList t ++ []
      rw [List.append_nil]
    | cons h t2 =>
      change BinChunkTree.toList t ++
          BinChunkTree.toList (foldRightBranches (h :: t2)) =
        BinChunkTree.toList t ++ flattenSizedTrees (h :: t2)
      rw [toList_foldRightBranches (h :: t2)]

private theorem wf_mergeLevels {α : Type} :
    ∀ (fuel : Nat) {ts : List (Nat × BinTree α)},
      sizedTreesWf ts = true → BinChunkTree.wf (mergeLevels fuel ts) = true
  | 0, _, h => wf_foldRightBranches h
  | _ + 1, [], _ => rfl
  | n + 1, (s, t) :: rest, hTs => by
    cases rest with
    | nil =>
      dsimp only [sizedTreesWf] at hTs
      exact bool_and_right (bool_and_left hTs)
    | cons p2 rest2 =>
      exact wf_mergeLevels n
        (sizedTreesWf_pairPassLoop none ((s, t) :: p2 :: rest2) trivial hTs)

private theorem toList_mergeLevels {α : Type} :
    ∀ (fuel : Nat) (ts : List (Nat × BinTree α)),
      BinChunkTree.toList (mergeLevels fuel ts) = flattenSizedTrees ts
  | 0, ts => toList_foldRightBranches ts
  | _ + 1, [] => rfl
  | n + 1, (s, t) :: rest => by
    cases rest with
    | nil =>
      change BinChunkTree.toList t = BinChunkTree.toList t ++ []
      rw [List.append_nil]
    | cons p2 rest2 =>
      change BinChunkTree.toList
          (mergeLevels n (pairPassLoop none ((s, t) :: p2 :: rest2))) =
        flattenSizedTrees ((s, t) :: p2 :: rest2)
      rw [toList_mergeLevels n, flatten_pairPassLoop none]
      rfl

private theorem sizedTreesWf_map_leaf {α : Type} :
    ∀ xs : List α,
      sizedTreesWf (xs.map (fun x => (1, BinChunkTree.leaf x))) = true
  | [] => rfl
  | _ :: xs => sizedTreesWf_map_leaf xs

private theorem flattenSizedTrees_map_leaf {α : Type} :
    ∀ xs : List α,
      flattenSizedTrees (xs.map (fun x => (1, BinChunkTree.leaf x))) = xs
  | [] => rfl
  | x :: xs => congrArg (x :: ·) (flattenSizedTrees_map_leaf xs)

/-- `binTreeOfList xs` is always structurally well-formed (`wf = true`). -/
theorem binTreeOfList_wf {α : Type} (xs : List α) :
    BinChunkTree.wf (binTreeOfList xs) = true :=
  wf_mergeLevels (xs.length + 1) (sizedTreesWf_map_leaf xs)

/-- `BinChunkTree.toList (binTreeOfList xs)` equals `xs`. -/
theorem toList_binTreeOfList {α : Type} (xs : List α) :
    BinChunkTree.toList (binTreeOfList xs) = xs := by
  dsimp only [binTreeOfList]
  rw [toList_mergeLevels, flattenSizedTrees_map_leaf]

/-- Lookup in `binTreeOfList xs` matches `Trusted.MirSemantics.getElem? xs`. -/
theorem binTreeGet?_ofList {α : Type} (xs : List α) (idx : Nat) :
    binTreeGet? (binTreeOfList xs) idx = Trusted.MirSemantics.getElem? xs idx := by
  dsimp only [binTreeGet?]
  rw [← BinChunkTree.getElem?_toList_eq_get? (binTreeOfList_wf xs) idx,
    toList_binTreeOfList]

/-! ## 3. Generic Partial Leaf-Concretization Bridge (`binTreeToListMapOpt`) -/

/-- Apply `f : α → Option β` across every leaf of `t` (`@BinChunkTree.rec`,
zero `._unsafe_rec`), returning `none` if any leaf fails. -/
@[expose] noncomputable def binTreeToListMapOpt {α β : Type}
    (f : α → Option β) (t : BinTree α) : Option (List β) :=
  @BinChunkTree.rec α (fun _ => Option (List β))
    (some [])
    (fun a =>
      match f a with
      | some b => some [b]
      | none => none)
    (fun _ _ _ ihL ihR =>
      match ihL with
      | none => none
      | some ls =>
        match ihR with
        | none => none
        | some rs => some (ls ++ rs))
    t

/-- List-level sequential partial map (`List.foldr`, zero `._unsafe_rec`). -/
@[expose] noncomputable def listMapOpt {α β : Type} (f : α → Option β)
    (xs : List α) : Option (List β) :=
  xs.foldr
    (fun a acc =>
      match f a with
      | none => none
      | some b =>
        match acc with
        | none => none
        | some bs => some (b :: bs))
    (some [])

private theorem listMapOpt_cons {α β : Type} (f : α → Option β) (x : α)
    (xs : List α) :
    listMapOpt f (x :: xs) =
      match f x with
      | none => none
      | some b =>
        match listMapOpt f xs with
        | none => none
        | some bs => some (b :: bs) := rfl

private theorem listMapOpt_append {α β : Type} (f : α → Option β) :
    ∀ xs ys : List α,
      listMapOpt f (xs ++ ys) =
        match listMapOpt f xs with
        | none => none
        | some ls =>
          match listMapOpt f ys with
          | none => none
          | some rs => some (ls ++ rs)
  | [], ys => by
    change listMapOpt f ys =
      match listMapOpt f ys with
      | none => none
      | some rs => some ([] ++ rs)
    cases listMapOpt f ys <;> rfl
  | x :: xs, ys => by
    change listMapOpt f (x :: (xs ++ ys)) = _
    rw [listMapOpt_cons, listMapOpt_cons, listMapOpt_append f xs ys]
    cases hFx : f x with
    | none => rfl
    | some b =>
      cases listMapOpt f xs with
      | none => rfl
      | some ls => cases listMapOpt f ys <;> rfl

/-- `binTreeToListMapOpt f t` equals `listMapOpt f (BinChunkTree.toList t)`
for every `t : BinTree α`. -/
theorem binTreeToListMapOpt_eq_listMapOpt {α β : Type} (f : α → Option β) :
    ∀ t : BinTree α,
      binTreeToListMapOpt f t = listMapOpt f (BinChunkTree.toList t)
  | .empty => rfl
  | .leaf a => by
    dsimp only [binTreeToListMapOpt, BinChunkTree.toList, listMapOpt, List.foldr]
    cases f a <;> rfl
  | .branch _ l r => by
    change (match binTreeToListMapOpt f l with
      | none => none
      | some ls =>
        match binTreeToListMapOpt f r with
        | none => none
        | some rs => some (ls ++ rs)) =
      listMapOpt f (BinChunkTree.toList l ++ BinChunkTree.toList r)
    rw [binTreeToListMapOpt_eq_listMapOpt f l,
      binTreeToListMapOpt_eq_listMapOpt f r,
      listMapOpt_append]

private theorem listMapOpt_length {α β : Type} (f : α → Option β) :
    ∀ {xs : List α} {bs : List β},
      listMapOpt f xs = some bs → bs.length = xs.length
  | [], _, h => by cases h; rfl
  | x :: xs, bs, h => by
    change (match f x with
      | none => none
      | some b =>
        match listMapOpt f xs with
        | none => none
        | some rest => some (b :: rest)) = some bs at h
    cases hX : f x with
    | none => rw [hX] at h; cases h
    | some b =>
      rw [hX] at h
      cases hR : listMapOpt f xs with
      | none => rw [hR] at h; cases h
      | some rest =>
        rw [hR] at h; cases h
        exact congrArg Nat.succ (listMapOpt_length f hR)

private theorem listMapOpt_getElem? {α β : Type} (f : α → Option β) :
    ∀ {xs : List α} {bs : List β} {idx : Nat} {a : α},
      listMapOpt f xs = some bs →
      Trusted.MirSemantics.getElem? xs idx = some a →
      ∃ b : β, f a = some b ∧ Trusted.MirSemantics.getElem? bs idx = some b
  | [], _, _, _, _, hGet => by cases hGet
  | x :: xs, bs, idx, a, hMap, hGet => by
    change (match f x with
      | none => none
      | some b =>
        match listMapOpt f xs with
        | none => none
        | some rest => some (b :: rest)) = some bs at hMap
    cases hX : f x with
    | none => rw [hX] at hMap; cases hMap
    | some b =>
      rw [hX] at hMap
      cases hR : listMapOpt f xs with
      | none => rw [hR] at hMap; cases hMap
      | some rest =>
        rw [hR] at hMap; cases hMap
        cases idx with
        | zero =>
          cases hGet
          exact ⟨b, hX, rfl⟩
        | succ k =>
          dsimp only [Trusted.MirSemantics.getElem?] at hGet
          dsimp only [Trusted.MirSemantics.getElem?]
          exact listMapOpt_getElem? f hR hGet

private theorem listMapOpt_setElem? {α β : Type} (f : α → Option β) :
    ∀ {xs xs' : List α} {bs : List β} {idx : Nat} {newA : α} {newB : β},
      listMapOpt f xs = some bs →
      Trusted.MirSemantics.setElem? xs idx newA = some xs' →
      f newA = some newB →
      ∃ bs' : List β,
        Trusted.MirSemantics.setElem? bs idx newB = some bs' ∧
        listMapOpt f xs' = some bs'
  | [], _, _, _, _, _, _, hSet, _ => by cases hSet
  | x :: xs, xs', bs, idx, newA, newB, hMap, hSet, hF => by
    change (match f x with
      | none => none
      | some b =>
        match listMapOpt f xs with
        | none => none
        | some rest => some (b :: rest)) = some bs at hMap
    cases hX : f x with
    | none => rw [hX] at hMap; cases hMap
    | some b =>
      rw [hX] at hMap
      cases hR : listMapOpt f xs with
      | none => rw [hR] at hMap; cases hMap
      | some rest =>
        rw [hR] at hMap; cases hMap
        cases idx with
        | zero =>
          cases hSet
          refine ⟨newB :: rest, rfl, ?_⟩
          change (match f newA with
            | none => none
            | some b' =>
              match listMapOpt f xs with
              | none => none
              | some rs => some (b' :: rs)) = some (newB :: rest)
          rw [hF, hR]
        | succ k =>
          dsimp only [Trusted.MirSemantics.setElem?] at hSet
          cases hS : Trusted.MirSemantics.setElem? xs k newA with
          | none => rw [hS] at hSet; cases hSet
          | some rest' =>
            rw [hS] at hSet; cases hSet
            let ⟨bs', hSetBs, hMapBs⟩ := listMapOpt_setElem? f hR hS hF
            refine ⟨b :: bs', ?_, ?_⟩
            · dsimp only [Trusted.MirSemantics.setElem?]; rw [hSetBs]
            · change (match f x with
                | none => none
                | some b' =>
                  match listMapOpt f rest' with
                  | none => none
                  | some rs => some (b' :: rs)) = some (b :: bs')
              rw [hX, hMapBs]

/-- Leaf lookup through `binTreeToListMapOpt`. -/
theorem binTreeToListMapOpt_get? {α β : Type} {f : α → Option β}
    {t : BinTree α} {bs : List β} {idx : Nat} {a : α}
    (hWf : BinChunkTree.wf t = true)
    (hMap : binTreeToListMapOpt f t = some bs)
    (hGet : binTreeGet? t idx = some a) :
    ∃ b : β, f a = some b ∧ Trusted.MirSemantics.getElem? bs idx = some b := by
  dsimp only [binTreeGet?] at hGet
  rw [binTreeToListMapOpt_eq_listMapOpt] at hMap
  rw [← BinChunkTree.getElem?_toList_eq_get? hWf idx] at hGet
  exact listMapOpt_getElem? f hMap hGet

/-- Leaf update through `binTreeToListMapOpt` and `binTreeSet?`. -/
theorem binTreeToListMapOpt_set? {α β : Type} {f : α → Option β}
    {t t' : BinTree α} {bs : List β} {idx : Nat} {newA : α} {newB : β}
    (hWf : BinChunkTree.wf t = true)
    (hMap : binTreeToListMapOpt f t = some bs)
    (hSet : binTreeSet? t idx newA = some t')
    (hF : f newA = some newB) :
    ∃ bs' : List β,
      Trusted.MirSemantics.setElem? bs idx newB = some bs' ∧
      binTreeToListMapOpt f t' = some bs' ∧
      BinChunkTree.wf t' = true := by
  rw [binTreeToListMapOpt_eq_listMapOpt] at hMap
  have hListSet :
      Trusted.MirSemantics.setElem? (BinChunkTree.toList t) idx newA =
        some (BinChunkTree.toList t') := by
    rw [setElem?_toList_eq_binTreeSet? hWf idx newA, hSet]
    rfl
  let ⟨bs', hSetBs, hMapBs⟩ := listMapOpt_setElem? f hMap hListSet hF
  refine ⟨bs', hSetBs, ?_, binTreeSet?_wf hWf hSet⟩
  rw [binTreeToListMapOpt_eq_listMapOpt]
  exact hMapBs

/-- `binTreeToListMapOpt f (binTreeOfList xs)` equals `listMapOpt f xs`. -/
theorem binTreeToListMapOpt_ofList {α β : Type} (f : α → Option β)
    (xs : List α) :
    binTreeToListMapOpt f (binTreeOfList xs) = listMapOpt f xs := by
  rw [binTreeToListMapOpt_eq_listMapOpt, toList_binTreeOfList]

end Anneal.MirSymExec.V2

end
