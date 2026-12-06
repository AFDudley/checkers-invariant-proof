import Lake
open Lake DSL

package «checkers_invariant_proof» where
  leanOptions := #[⟨`autoImplicit, false⟩]

lean_lib «CheckersCore»

lean_lib «CheckersProofs»
