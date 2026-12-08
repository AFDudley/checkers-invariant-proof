#!/usr/bin/env bash
# scripts/reproduce_all.sh -- reproduce one committed benchmark-report (chk-8f5
# g0: a fleet worker that executes a benchmark-report reports a result) on
# whichever physical host this runs on (kelce, arcade, or marks).
#
# This script never decides WHICH host a report belongs on -- that is
# docs/process.md's Two-Zone Compute/Verify boundary, implemented once in
# scripts/fleet_schedule.py and consulted by scripts/fleet_dispatch.py before
# it ever ssh's here. reproduce_all.sh only maps a --report name to the
# underlying command and hands it to `fleet_schedule.py run --job <kind>`,
# which takes the kelce GPU flock lease when the kind is GPU-anchored and
# then executes the command in place.
#
# Usage:
#   scripts/reproduce_all.sh --report <name>
#
# <name> is one of:
#   slices_4pc    (cuda_retrograde)     cpp/retrograde/solve_tb.cu  -> reports/slices_4pc.json
#   train_4pc     (ml_train)            ml/train_az_sae.py          -> reports/train_4pc.json
#   distill_4pc   (ml_train)            ml/distill_ir.py            -> reports/distill_4pc.json
#   baselines_4pc (bdd_aig_baseline)    baselines/run_baselines.py  -> reports/baselines_4pc.json
#   cegar_4pc     (cegar_sweep)         cegar/hybrid_cegar.py       -> reports/cegar_4pc.json
#   cert_4pc      (smt_cert)            lake build + write_cert_4pc.py -> reports/cert_4pc.json
#
# Uses the native ~/fleet-tools/dd-venv (ansible/provision_workers.yml:
# dd[cudd] + numpy + zstandard + pyyaml) python3 for every report whose
# underlying script needs it, falling back to the system python3 only when
# dd-venv is absent (e.g. a from-source kelce checkout that never touches
# CUDD).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

REPORT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --report)
      REPORT="${2:?--report requires a value}"
      shift 2
      ;;
    *)
      echo "reproduce_all.sh: unknown argument '$1'" >&2
      exit 2
      ;;
  esac
done
if [ -z "$REPORT" ]; then
  echo "reproduce_all.sh: --report <name> is required" >&2
  exit 2
fi

DD_VENV_PY="$HOME/fleet-tools/dd-venv/bin/python3"
if [ -x "$DD_VENV_PY" ]; then
  PY="$DD_VENV_PY"
else
  PY="python3"
fi

JOB=""
CMD=()
case "$REPORT" in
  slices_4pc)
    JOB="cuda_retrograde"
    CMD=(bash -c '
      set -euo pipefail
      bin="$(mktemp -d)/solve_tb"
      if command -v nvcc >/dev/null 2>&1; then
        nvcc -O3 -x cu cpp/retrograde/solve_tb.cu -o "$bin"
      else
        g++ -O2 -std=c++17 -x c++ cpp/retrograde/solve_tb.cu -o "$bin"
      fi
      "$bin" cpp/generated/checkers_ir.cuh reports/slices_4pc.json
    ')
    ;;
  train_4pc)
    JOB="ml_train"
    CMD=("$PY" ml/train_az_sae.py)
    ;;
  distill_4pc)
    JOB="ml_train"
    CMD=("$PY" ml/distill_ir.py)
    ;;
  baselines_4pc)
    JOB="bdd_aig_baseline"
    CMD=("$PY" baselines/run_baselines.py)
    ;;
  cegar_4pc)
    JOB="cegar_sweep"
    CMD=("$PY" cegar/hybrid_cegar.py)
    ;;
  cert_4pc)
    JOB="smt_cert"
    CMD=(bash -c 'cd lean && lake build CheckersProofs.Slice4pc && cd .. && python3 scripts/write_cert_4pc.py')
    ;;
  *)
    echo "reproduce_all.sh: unknown --report '$REPORT'" >&2
    exit 2
    ;;
esac

exec python3 scripts/fleet_schedule.py run --job "$JOB" -- "${CMD[@]}"
