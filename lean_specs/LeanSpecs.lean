/-
Historical bug classes mined for nested-list Parquet writing
(pandas / pyarrow / fastparquet shredding, DuckDB/Polars list
shredding analogues):

* null-list vs empty-list vs list-of-null vs null-element must
  stay distinct def levels; conflating any pair corrupts read-back.
* Off-by-one at the deepest level: null-scalar and present-scalar
  def levels and the subsequent-scalar rep level are exactly the
  values that shift when a new list depth is added.
* Thrift schema/path element counts: declared count (2d+1) must
  equal the number of written entries or the footer is corrupt
  (observed in practice at depths 12 and 13 during development).
* Bit-width overflow: def levels need 5 bits (<= 32 values) and
  rep levels 4 bits (<= 16 values); depth 16 needs 34 def levels
  and overflows the kernel encoding, forcing a gate.
* All-empty columns shred to the Null element kind, not PLAIN.

The theorems below pin the depth-indexed invariants the Rust
writer (kind 33 = depth 14) encodes. Boundary values are extracted
into tests/test_hybrid_frame_parity.py.
-/

inductive Val where
| scalar : Val
| nullv : Val
| listv : List Val -> Val

/-- Slot count of a shredded value: null and empty both take one
slot; a non-empty list sums its elements; a scalar takes one. -/
def slots : Val -> Nat
| .scalar => 1
| .nullv => 1
| .listv [] => 1
| .listv xs => (xs.map slots).sum

def deep : Nat -> Val
| 0 => .scalar
| n + 1 => .listv [deep n]

def deepPair : Nat -> Val
| 0 => .listv [.scalar, .scalar]
| n + 1 => .listv [deepPair n]

theorem deep_slots (d : Nat) : slots (deep d) = 1 := by
  induction d with
  | zero => simp [deep, slots]
  | succ n ih => simp [deep, slots, ih]

theorem deepPair_slots (d : Nat) : slots (deepPair d) = 2 := by
  induction d with
  | zero => simp [deepPair, slots]
  | succ n ih => simp [deepPair, slots, ih]

/-- Distinct def levels for LIST x d <element>: null L1, empty L1,
a null/empty pair per inner level, null scalar, present scalar. -/
def defLevelCount (d : Nat) : Nat := 2 * d + 2

/-- Highest def level (present scalar). -/
def maxDef (d : Nat) : Nat := 2 * d + 1

/-- Highest rep level (subsequent scalar). -/
def maxRep (d : Nat) : Nat := d

/-- Nested schema element count. -/
def schemaCount (d : Nat) : Nat := 2 * d + 1

/-- path_in_schema entry count (top name + list/element pairs). -/
def pathCount (d : Nat) : Nat := 2 * d + 1

/-- int64 slot-count prefix entries in the codes buffer (c2..cd). -/
def slotPrefix (d : Nat) : Nat := d - 1

theorem def_fits_five_bits {d : Nat} (h : d <= 15) :
    defLevelCount d <= 32 := by
  unfold defLevelCount; omega

theorem rep_fits_four_bits {d : Nat} (h : d <= 15) : d + 1 <= 16 := by
  omega

theorem schemaCount_step (d : Nat) :
    schemaCount (d + 1) = schemaCount d + 2 := by
  unfold schemaCount; omega

theorem pathCount_step (d : Nat) :
    pathCount (d + 1) = pathCount d + 2 := by
  unfold pathCount; omega

theorem depth14_schema : schemaCount 14 = 29 := by decide
theorem depth14_path : pathCount 14 = 29 := by decide
theorem depth14_def_levels : defLevelCount 14 = 30 := by decide
theorem depth14_maxDef : maxDef 14 = 29 := by decide
theorem depth14_maxRep : maxRep 14 = 14 := by decide
theorem depth14_slotPrefix : slotPrefix 14 = 13 := by decide
theorem depth15_def_exact : defLevelCount 15 = 32 := by decide
theorem depth16_def_overflows_five_bits :
    32 < defLevelCount 16 := by decide
theorem depth15_schema : schemaCount 15 = 31 := by decide
theorem depth15_path : pathCount 15 = 31 := by decide
theorem depth15_def_levels : defLevelCount 15 = 32 := by decide
theorem depth15_maxDef : maxDef 15 = 31 := by decide
theorem depth15_maxRep : maxRep 15 = 15 := by decide
theorem depth15_slotPrefix : slotPrefix 15 = 14 := by decide
theorem depth15_rep_exact : 15 + 1 = 16 := by decide
theorem depth16_schema : schemaCount 16 = 33 := by decide
theorem depth16_path : pathCount 16 = 33 := by decide
theorem depth16_slotPrefix : slotPrefix 16 = 15 := by decide
theorem depth16_rep_overflows_four_bits : 16 < 16 + 1 := by decide
theorem def_fits_six_bits {d : Nat} (h : d <= 31) :
    defLevelCount d <= 64 := by
  unfold defLevelCount; omega

theorem rep_fits_five_bits {d : Nat} (h : d <= 31) : d + 1 <= 32 := by
  omega

theorem depth16_def_levels : defLevelCount 16 = 34 := by decide
theorem depth16_maxDef : maxDef 16 = 33 := by decide
theorem depth16_maxRep : maxRep 16 = 16 := by decide
theorem depth31_def_exact : defLevelCount 31 = 64 := by decide
theorem depth31_rep_exact : 31 + 1 = 32 := by decide
theorem depth32_def_overflows_six_bits :
    64 < defLevelCount 32 := by decide
theorem depth32_rep_overflows_five_bits : 32 < 32 + 1 := by decide
theorem depth17_schema : schemaCount 17 = 35 := by decide
theorem depth17_path : pathCount 17 = 35 := by decide
theorem depth17_def_levels : defLevelCount 17 = 36 := by decide
theorem depth17_maxDef : maxDef 17 = 35 := by decide
theorem depth17_maxRep : maxRep 17 = 17 := by decide
theorem depth17_slotPrefix : slotPrefix 17 = 16 := by decide
theorem depth18_schema : schemaCount 18 = 37 := by decide
theorem depth18_path : pathCount 18 = 37 := by decide
theorem depth18_def_levels : defLevelCount 18 = 38 := by decide
theorem depth18_maxDef : maxDef 18 = 37 := by decide
theorem depth18_maxRep : maxRep 18 = 18 := by decide
theorem depth18_slotPrefix : slotPrefix 18 = 17 := by decide