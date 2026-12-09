import Lake
open Lake DSL

package «checkers_invariant_proof» where
  leanOptions := #[⟨`autoImplicit, false⟩]

@[default_target]
lean_lib «CheckersCore» where
  globs := #[.submodules `CheckersCore]

@[default_target]
lean_lib «CheckersProofs» where
  globs := #[.submodules `CheckersProofs]

lean_exe cert_cli where
  root := `CheckersProofs.CertMain

lean_exe codegen_cli where
  root := `CheckersCore.CodegenMain
