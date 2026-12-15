#!/usr/bin/env bash
# Anneal verification entry point (Google's Lean-4 MIR verifier for Rust).
# Pins cargo-anneal 0.2.0-alpha.17, installs the toolchain archive via
# 'cargo anneal setup' (x86_64 Linux glibc hosts only for the remote
# archive; macOS users build a local archive with Nix - see docs/ANNEAL.md),
# then attempts:
#   1. whole-crate verify via --manifest-path (alpha fail-closed today:
#      pyo3/rayon normal dependencies are outside alpha scope)
#   2. selected-unit verify for the pure scalar routing function
#      'decide' (anneal/requests/decide.json) - the Profile v1 path
# Scope rejections are classified distinctly from verification failures.
set -u
PIN="0.2.0-alpha.17"
cd "$(dirname "$0")/.."

if ! cargo anneal --version >/dev/null 2>&1; then
  echo "installing cargo-anneal@${PIN} ..."
  cargo install --locked "cargo-anneal@${PIN}" || exit 2
fi
cargo anneal --version

echo "== toolchain setup =="
if ! cargo anneal setup; then
  echo "SETUP-BLOCKED: downloadable toolchain needs x86_64 Linux glibc;"
  echo "on macOS build the omnibus with Nix and use --local-archive (docs/ANNEAL.md)."
  exit 3
fi

echo "== whole-crate verify (--manifest-path) =="
cargo anneal verify --manifest-path Cargo.toml --proof-dir anneal/proofs --receipt-out anneal/receipt-crate.json 2>&1 | tail -20
echo "crate verify done"

echo "== selected-unit verify (decide) =="
python3 scripts/extract_decide_probe.py
rm -rf anneal/artifacts-decide
cargo anneal verify --request anneal/requests/decide.json --receipt-out anneal/receipt-decide.json --artifacts anneal/artifacts-decide 2>&1 | tail -20
echo "decide verify done"