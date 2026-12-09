import CheckersProofs.Slice4pc

/-!
# `cert_cli` entry point

Deliberately outside the `CheckersProofs` namespace (Lake's `lean_exe` looks
up an unqualified top-level `main`): a one-line wrapper around
`CheckersProofs.certMain`, the actual argument-dispatching implementation
(mirrors `CheckersCore.CodegenMain`'s `codegen_cli` wrapper).

`lake exe cert_cli --write` is the only way `regenerateCert4pc`'s real
`bitwuzla` process + `reports/cert_4pc.json` write now runs; a plain
`lake build` no longer triggers it (see `scripts/reproduce_all.sh`'s
`cert_4pc` job).
-/

def main (args : List String) : IO UInt32 := CheckersProofs.certMain args
