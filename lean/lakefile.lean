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

@[default_target]
lean_lib «GenericSFE» where
  globs := #[.submodules `GenericSFE]

@[default_target]
lean_lib «CheckersSynth» where
  globs := #[.submodules `CheckersSynth]

lean_exe cert_cli where
  root := `CheckersProofs.CertMain

lean_exe codegen_cli where
  root := `CheckersCore.CodegenMain

lean_exe synth_cli where
  root := `CheckersSynth.Main
