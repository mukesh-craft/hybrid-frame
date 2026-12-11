# Anneal — formal verification tester for the Rust kernel

> Status at 0.4.0 (Dec 2026): the CI pipeline runs end to end on
> Ubuntu (capture + spec preflight pass); the `decide` Lean proof
> holes remain open — see "Current status" below. Nothing here
> affects runtime behavior.

[Anneal](https://anneal.rs/) (google/anneal) is Google's formal verifier
for Rust. It extends Rust's compile-time memory-safety promise to
`unsafe` code and developer-stated contracts: it captures `rustc` MIR,
lowers it to Lean 4 definitions, and checks machine-generated proofs
in Lean's small trusted kernel. A successful run prints a human
verification card and can emit a Receipt Schema v3 JSON binding the
verified scope, compilation configuration, input digests, and
assumptions (what was proven vs. assumed/trusted).

- Project: https://github.com/google/anneal (site: https://anneal.rs/)
- Command: `cargo anneal verify`
- Status (researched Dec 2026): alpha (0.2.0-alpha series), Stage 0.
  The downloadable toolchain archive requires **x86_64 Linux with
  glibc**; other hosts build a local omnibus archive with Nix
  (`nix build .#omnibus-archive`) and install it with
  `cargo anneal setup --local-archive <result>`.
- Alpha scope: Profile v1 verifies selected pointer-free scalar
  functions (`selected_unit` / `UnitTheorem`) on
  `x86_64-unknown-linux-gnu`; whole-crate (`crate` / `CrateTheorem`)
  verification requires a single library/binary crate with **no
  required normal or build dependencies**. Profile v2 (references,
  raw pointers, slices) is experimental. Lean elaboration is
  sandboxed on Linux (bwrap/Landlock); macOS needs
  `--allow-unsandboxed-elaboration`.

## Integration in this repo

- Pinned frontend: `cargo-anneal 0.2.0-alpha.17`
  (`cargo install --locked cargo-anneal@0.2.0-alpha.17`).
- `scripts/anneal_verify.sh` — installs the pinned frontend if
  missing, runs `cargo anneal setup`, then attempts (1) whole-crate
  verify via `--manifest-path` and (2) selected-unit verify of the
  pure scalar routing function `decide`
  (`anneal/requests/decide.json`, proofs in `anneal/proofs/`
  scaffolded by `cargo anneal init`).
- `.github/workflows/anneal.yml` — runs the script on
  `ubuntu-24.04` (x86_64 Linux, where the toolchain archive works),
  manually or weekly; receipts are uploaded as artifacts.

## Current status for hybrid-frame-core

- **Whole crate: fail-closed by alpha scope.** Verified locally:
  `[FAIL] ... Cargo manifest Cargo.toml is unsupported by the Cargo
  shortcut (table [profile])` — and beyond that, the pyo3/rayon
  normal dependencies are outside alpha crate scope. This is an
  explicit rejection, not a silent pass.
- **Selected units: the intended path.** `decide()` is pure scalar
  logic (Profile v1 eligible). `anneal/proofs/Spec.lean` now carries
  a real total-correctness contract (`decideProperty` over a Lean
  reference model `decideInt` mirroring the Rust decision table);
  its transcription was machine-checked against the compiled Rust
  body and the Python mirror over 423,360 input combinations.
  CI status (Ubuntu, runs 48759119169 et seq.): capture of the
  verbatim-extraction probe crate succeeds, Lean toolchain
  admits, and specification preflight passes; verification then
  fails only at the two `?_` proof holes in `Proof.lean`
  (`proof_failed`, phase `audit`). The captured `decide` MIR
  (437 lines, single body at index 0, branching blocks) is
  collected via `--artifacts` for proof authoring following the
  corpus `executes_*` pattern; completing it needs iterative
  Lean elaboration cycles on a Linux host. Note: the
  `AutoProve.bodyVerified_of_autoVerifyAcyclic` shortcut was
  tried for the BodyVerified component (CI run 48760776790) and
  computes to `false` on the decide body (abstract interpreter
  rejects some construct in it), so both components go through
  the manual `executes_decide` lemma. Locally (macOS), verify
  still stops at toolchain discovery before spec parsing.
- **Local macOS runs are blocked** at toolchain setup:
  `the downloadable alpha toolchain requires x86-64 Linux with glibc`.
  The `--local-archive` route needs a Nix-built omnibus; Nix on
  macOS requires a multi-user (sudo) install. The frontend binary
  itself installs and runs (`cargo anneal init`, `--help`, and the
  fail-closed verify path above all work locally).
- Pointer-heavy kernels (PyBuffer/unsafe scatter/groupby) are
  Profile v2 territory: track upstream v2 maturity before attempting
  bulk verification; until then the Rust gates remain
  `RUSTFLAGS="-D warnings"` builds + `cargo clippy -- -D warnings`
  + the regression suite, with Anneal receipts as the formal layer
  for scalar units.

## Local clone

A depth-1 clone of google/anneal is kept outside the repo at
`~/.local/share/opencode/files/anneal` (not vendored into git).
Refresh with `git -C ~/.local/share/opencode/files/anneal pull`.