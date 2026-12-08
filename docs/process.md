# Process

Adapted from `exophial/docs/process.md` and `rust-watcher/docs/process.md` for
`checkers-invariant-proof`.

## The One Rule

**BUILD THE WHOLE VERTICAL SLICE, SHALLOW AND FORMALLY VERIFIED AT 4 PIECES, BEFORE SCALING TO 6 AND 8 PIECES.**

Stage 0 locks the closed domain types, formal Alternating Closure obligations,
atomic English draughts transitions, validity-preservation proofs, and
hash-verified codegen inside Lean 4.35.0 (`lean/CheckersCore/`). Stage 1
delivers the complete 4-piece end-to-end slice (CUDA retrograde oracle, all
three classical baselines, ResNet+SAE training, bitboard IR distillation,
bidirectional hybrid CEGAR, and Bitwuzla + Lean 4 `bv_decide` LRAT
certification). Stage 2 scales to 6 pieces and enforces a hard **Go/No-Go
gate** before Stage 3 (8 pieces) is unparked.

## Layers

1. **Authoritative Formal Core (`lean/CheckersCore/`):** Lean 4.35.0 closed
   types (`State.lean`), transition-independent invariants (`Invariant.lean`
   imports no `Transition.lean`), exact English draughts atomic transitions
   with mid-jump factoring (`Transition.lean`), `bv_decide` validity and
   perft proofs (`Theorems.lean`, zero `sorry`, clean `#print axioms`), and
   deterministic codegen (`Codegen.lean`) to `QF_BV` SMT-LIB2 and
   hash-stamped `cpp/generated/checkers_ir.cuh`.
2. **Untrusted Accelerator & ML Shell (`cpp/`, `ml/`, `cegar/`, `baselines/`):**
   Vectorized CUDA retrograde solver using strictly `cpp/generated/checkers_ir.cuh`
   (zero duplicate hand-written move generators), ResNet + Top-$k$ SAE trainer,
   leakage-ranked bitboard IR distillation, bidirectional hybrid CEGAR, and
   mandatory baselines (`Explicit`/`zstd`, `CUDD` BDD + Berkeley `ABC` AIG +
   CART, `Hand-Crafted`).
3. **Trusted Formal Verification Kernel (`lean/CheckersProofs/`, Bitwuzla):**
   Every reported Tier 2 point $(F, \pi, T)$ must pass Bitwuzla `unsat` and
   Lean 4 `bv_decide` LRAT verification with zero `sorry` and clean
   `#print axioms`. Untrusted oracles and neural networks never enter the TCB.
4. **Fleet Execution (`kelce`, `arcade`, `marks`):** Exophial runs on `kelce`
   with single-integrator merges onto `integrated`. Remote workers on `arcade`
   (`/home`, via `-J barda.ny1.vaasl.io` as `rix`) and `marks` (`10.5.5.1`)
   are provisioned via idempotent Ansible playbooks and execute strictly from
   pinned git commits.

## Two-Zone Compute/Verify Boundary and Fleet Time-Space Scheduling

The fleet's work splits into exactly two zones, matching the Layers above:

- **Compute zone** (Layer 2, untrusted): every `ComputeJob` kind
  `scripts/fleet_schedule.py` schedules except `smt_cert` produces a number
  or a benchmark report, never a proof, and never enters the TCB --
  `cuda_retrograde`
  (the CUDA/host retrograde WLD solve, `cpp/retrograde/solve_tb.cu`),
  `ml_train` (ResNet + Top-$k$ SAE training, `ml/train_az_sae.py` /
  `ml/distill_ir.py`), `bdd_aig_baseline` (CUDD BDD + Berkeley `abc` AIG
  baselines, `baselines/run_baselines.py`), and `cegar_sweep` (bidirectional
  hybrid CEGAR, `cegar/hybrid_cegar.py`).
- **Verify zone** (Layer 3, trusted): `smt_cert` is the one `ComputeJob` kind
  that crosses into the trusted kernel -- Bitwuzla `unsat` plus Lean 4
  `bv_decide` LRAT certification over `lean/CheckersProofs/Slice4pc.lean`
  (`scripts/write_cert_4pc.py` assembles the result). Its output is checked
  by the kernel, not merely reported.

`scripts/fleet_schedule.py` places each closed `ComputeJob` kind on exactly
one physical host per run -- this is time-*space* scheduling because the
same kelce GPU is reused across jobs over time rather than partitioned
across space (no job gets a fractional GPU):

| `ComputeJob` kind    | Zone    | Host                           | Why |
|----------------------|---------|--------------------------------|-----|
| `cuda_retrograde`    | Compute | `kelce` GPU                    | real CUDA device required, no CPU/MPS fallback |
| `ml_train`           | Compute | `kelce` GPU, else `marks` MPS  | PyTorch; falls back when no kelce GPU has headroom |
| `bdd_aig_baseline`   | Compute | `marks`                        | large-RAM native arm64 CUDD (`~/fleet-tools/dd-venv`) |
| `cegar_sweep`        | Compute | `arcade`                       | high-RAM parallel CPU (32 vCPU / 123 GiB RAM, `/home/rix/checkers-fleet`) |
| `smt_cert`           | Verify  | `marks`                        | single-thread high-IPC SAT/UNSAT proof search |

`kelce` carries two GPUs: GPU 0 (an RTX 5090, frequently occupied by a
resident vLLM server) and GPU 1 (an RTX 5070, ~10.7 GiB free). GPU-anchored
jobs probe both live via `nvidia-smi`, prefer GPU 1, and select GPU 0 only
when it alone has `required_mib + 1024` MiB free -- an exclusive `flock`
lease under `/tmp/checkers-gpu-<idx>.lock` makes two jobs placed on the same
GPU index take turns (time-multiplex) instead of racing for VRAM.

`scripts/reproduce_all.sh --report <name>` maps a committed
`reports/<name>.json` to its `ComputeJob` kind and hands the underlying
command to `scripts/fleet_schedule.py run --job <kind> -- <cmd>`, which
takes the GPU lease (if any) and executes in place. `scripts/fleet_dispatch.py`
is the ssh layer above that: it narrows a pinned-commit dispatch to the
single `arcade`/`marks` host `fleet_schedule.decide_placement` currently
names for a report's job kind -- never `kelce`, which `ansible/inventory.yml`
provisions but never ssh-dispatches to, since it is the control node, not a
benchmark-report executor -- and prefixes the remote `PATH` with
`~/.local/bin:~/.elan/bin:~/fleet-tools/dd-venv/bin` so the native dd-venv
`python3` (`numpy`, `zstandard`, `pyyaml`, `dd[cudd]`,
`ansible/provision_workers.yml`) is what actually runs the report.

## Strata and Executable Gates

Every gate emits one flat JSON object on stdout via `scripts/gate.sh` and exits
non-zero on failure. No skipped tests, no `xfail`, no ratchets.

- **Stratum 0 (`stratum_0` — Vocabulary):** Static gate checks every public
  type in `lean/CheckersCore/` appears in `glossary.md` (mapped in snake/kebab
  case) and `.exophial/lkb/`.
- **Stratum 1 (`stratum_1` — Closed State Space):** `BoardState`, `Side`,
  `AtomicMove`, `ValidState`, `BitboardExpr`, `PolicyExpr`, and `HybridProof`
  are closed Lean types with zero raw `Nat`/`String` board encodings.
- **Stratum 2 (`stratum_2` — Invariant First):** Static gate checks
  `lean/CheckersCore/Invariant.lean` does not import `Transition.lean`; zero
  literal `sorry` and clean `#print axioms` on all proof modules.
- **Stratum 3 (`stratum_3` — Single Authoritative Core & Hash Lock):** Static
  gate re-runs `CheckersCore.Codegen`, asserts SHA-256 of
  `cpp/generated/checkers_ir.cuh` matches the committed hash, and rejects any
  hand-written duplicate move generator outside `cpp/generated/`.
- **Stratum 4 (`stratum_4` — Reachability):** Every atomic move kind (quiet
  step, single jump, mid-jump continuation, king-row promotion stop) has a
  reachability theorem in `Theorems.lean`.
- **Stratum 5 (`stratum_5` — Totality & Differential Equivalence):** Mutation
  gate adds a variant to the core enum in a temp copy and asserts `lake build`
  fails; $10^6$-board differential check confirms zero discrepancies between
  Lean `#eval` and generated CUDA/C++.
- **Stratum 6 (`stratum_6` — End-to-End Proofs & Baselines):** Verifies
  committed slice proofs in Bitwuzla (`unsat`) + Lean 4 `bv_decide` (LRAT) and
  validates benchmark JSON reports against all three mandatory baselines.

## Stage 2 Go/No-Go Gate (`P16`)

Stage 3 (8-piece pebbles `P17`–`P19`) starts **PARKED** via `exophial pebble park`.
- **GO:** Unpark `P17`–`P19` only if 6-piece NN+SAE hybrid fortresses achieve
  at least $5\times$ smaller `AST(F) + AST(π) + |T|` than both classical
  `CUDD`/`ABC` and hand-crafted baselines on single-root weak solutions with
  Bitwuzla `UNSAT` closing within 30 minutes per instance.
- **PIVOT:** Otherwise keep `P17`–`P19` parked and execute Stage 4 (`P20`–`P22`)
  to publish the quantitative inductive-leakage separation result on 4 and 6 pieces.
