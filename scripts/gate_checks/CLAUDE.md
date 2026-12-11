# `scripts/gate_checks/` — Modular Dynamic-Dispatch Checks

`scripts/gate.sh` hardcodes its p01..p22/arch-*/hyp-*/sfe-*/generic-sfe/
`*-selfcheck` targets inline. Any `--check <target>` that is **not** one of
those built-ins falls through to dynamic dispatch: `gate.sh` turns `<target>`
into `<target_with_underscores>`, imports
`scripts/gate_checks/<target_with_underscores>.py` by file path (never via
`sys.path`/package import — this directory is not a package), and calls its
module-level `run(ctx)`. A target naming no such file still fails with
`unknown_target`, exactly as an unrecognized built-in target always has.

## The `ctx` contract

`run(ctx)` receives a `GateCtx` (defined in `gate.sh`) exposing exactly:

- `ctx.root` — repo root `Path`.
- `ctx.checks` / `ctx.surfaced` — the gate's live module-global dicts; writes
  are visible in the final flat JSON (`surfaced` keys appear top-level,
  `checks` entries become `{name: bool}` plus the full `checks[name]` detail).
- `ctx.fail(name, msg)` / `ctx.pass_(name, detail="ok")` — register a named
  sub-check; `fail` flips the gate's overall exit code to non-zero.
- `ctx.require_files(name, paths)`, `ctx.require_json_keys(name, rel_path,
  keys, ...)`, `ctx.run_lake_build(name, module=None)`,
  `ctx.current_ir_sha256()`, `ctx.check_lean_source_clean(name, rel_paths,
  ...)`, `ctx.run_against_fixture(label, build_fixture, check_fn)` — the same
  primitives the built-in checks use. A dispatched module calls these rather
  than re-implementing file/JSON/Lean-build/fixture-rejection logic: never a
  second, independently-drifting copy.

A dispatched module owns no state of its own across invocations — each
`bash scripts/gate.sh --check <target>` run is a fresh `python3` process.

## Example

`cheese_gate_hardening.py` is the `--check cheese-gate-hardening` self-check
proving three structural properties of the hardened gate: that dynamic
dispatch itself works (this module only runs because it was imported this
way), that `check_hyp_model`/`check_recurrent_sae` verify the actual on-disk
SHA-256 of `ml/train_4pc_checkpoint.npz` against the recorded
`checkpoint_sha256` rather than trusting the field, and that
`check_lean_source_clean`'s `#print axioms` marker search runs against
comment-stripped Lean source (a commented-out `-- #print axioms Foo` must not
satisfy the requirement).
