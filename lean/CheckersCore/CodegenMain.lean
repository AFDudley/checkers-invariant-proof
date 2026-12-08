import CheckersCore.Codegen

/-!
# `codegen_cli` entry point

Deliberately outside the `CheckersCore` namespace (Lake's `lean_exe` looks up
an unqualified top-level `main`): a one-line wrapper around
`CheckersCore.codegenMain`, the actual argument-dispatching implementation.
-/

def main (args : List String) : IO UInt32 := CheckersCore.codegenMain args
