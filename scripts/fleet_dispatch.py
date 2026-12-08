#!/usr/bin/env python3
"""Dispatch a pinned-commit benchmark-report run to every fleet worker.

CHK-007 / docs/process.md "Fleet Execution": remote fleet workers on arcade
and marks (ansible/inventory.yml's `fleet_workers` group) execute strictly
from pinned git commits of AFDudley/checkers-invariant-proof, never a branch
name or the dispatcher's own HEAD. chk-8f5 g0: if a fleet worker executes a
benchmark-report, it reports a result -- `dispatch_fleet` always returns one
`BenchmarkReport` per targeted worker, success or failure.

`scripts/fleet_schedule.py` owns the Two-Zone Compute/Verify placement
policy (docs/process.md): `remote_workers_for_report` consults its
`decide_placement` to narrow dispatch to the single `arcade`/`marks` host a
report's `ComputeJobKind` actually belongs on, instead of blindly fanning
every report out to the whole closed fleet. A report whose kind places on
`kelce` is a programming error to pass here -- `kelce` is the control node
(ansible/inventory.yml) and is never an ssh dispatch target; run it directly
via `scripts/fleet_schedule.py run` instead.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.fleet_schedule as fleet_schedule  # noqa: E402  Two-Zone placement policy

REPO_URL = "https://github.com/AFDudley/checkers-invariant-proof.git"
_PINNED_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_PROXY_JUMP_RE = re.compile(r"ProxyJump=(\S+)")
_INVENTORY_PATH = ROOT / "ansible" / "inventory.yml"

# Which closed ComputeJobKind each committed benchmark-report name needs --
# fleet_schedule.decide_placement(kind) is what actually picks the host.
REPORT_JOB_KIND: dict[str, "fleet_schedule.ComputeJobKind"] = {
    "slices_4pc": fleet_schedule.ComputeJobKind.CUDA_RETROGRADE,
    "train_4pc": fleet_schedule.ComputeJobKind.ML_TRAIN,
    "distill_4pc": fleet_schedule.ComputeJobKind.ML_TRAIN,
    "baselines_4pc": fleet_schedule.ComputeJobKind.BDD_AIG_BASELINE,
    "cegar_4pc": fleet_schedule.ComputeJobKind.CEGAR_SWEEP,
    "cert_4pc": fleet_schedule.ComputeJobKind.SMT_CERT,
}


@dataclasses.dataclass(frozen=True)
class FleetWorker:
    """One host from the `fleet_workers` group of ansible/inventory.yml."""

    name: str
    ansible_host: str
    ansible_user: str
    remote_work_dir: str
    fleet_user_home: str
    jump_host: str | None = None


@dataclasses.dataclass(frozen=True)
class PinnedCommit:
    """A git commit sha; refuses construction unless it is a 40-hex sha.

    Parse, don't validate: every caller downstream of this type can execute
    `git checkout --detach <sha>` without re-checking it is not a movable
    branch or tag name.
    """

    sha: str

    def __post_init__(self) -> None:
        if not _PINNED_COMMIT_RE.match(self.sha):
            raise ValueError(f"not a pinned 40-hex git commit sha: {self.sha!r}")


@dataclasses.dataclass(frozen=True)
class BenchmarkReport:
    """One fleet worker's reported result for a benchmark-report run (g0)."""

    worker: str
    commit_sha: str
    report_name: str
    exit_code: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    def to_json_dict(self) -> dict[str, object]:
        return {
            "worker": self.worker,
            "commit_sha": self.commit_sha,
            "report_name": self.report_name,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "ok": self.ok,
        }


def load_fleet_workers(
    inventory_path: pathlib.Path = _INVENTORY_PATH,
) -> list[FleetWorker]:
    """Parse the closed `fleet_workers` group out of ansible/inventory.yml.

    Only the `fleet_workers` group is returned -- `control` (kelce) is
    provisioned by ansible/provision_workers.yml but is never a dispatch
    target (CHK-007: fleet workers are arcade and marks, not the integrator).
    """
    import yaml  # deferred: only a dispatch run needs the inventory parsed

    data = yaml.safe_load(inventory_path.read_text(encoding="utf-8"))
    hosts = data["all"]["children"]["fleet_workers"]["hosts"]
    workers: list[FleetWorker] = []
    for name, host_vars in hosts.items():
        ssh_common_args = host_vars.get("ansible_ssh_common_args", "")
        jump_match = _PROXY_JUMP_RE.search(ssh_common_args)
        workers.append(
            FleetWorker(
                name=name,
                ansible_host=host_vars["ansible_host"],
                ansible_user=host_vars["ansible_user"],
                remote_work_dir=host_vars["remote_work_dir"],
                fleet_user_home=host_vars["fleet_user_home"],
                jump_host=jump_match.group(1) if jump_match else None,
            )
        )
    return workers


def build_dispatch_argv(
    worker: FleetWorker, commit: PinnedCommit, report_name: str
) -> list[str]:
    """Build the `ssh` argv that checks out `commit` and runs `report_name`.

    Pure: (FleetWorker, PinnedCommit, str) -> argv, no I/O. The remote shell
    clones once (`repo/.git` absent), then always fetches and detaches onto
    the pinned sha -- never a branch, so a worker never silently drifts onto
    a commit no dispatch call named. PATH is prefixed with the remote tool
    locations ansible/provision_workers.yml installs into
    `worker.fleet_user_home`: `~/.local/bin` (bitwuzla, abc),
    `~/.elan/bin` (Lean 4.35.0), and `~/fleet-tools/dd-venv/bin`
    (`dd[cudd]` + numpy + zstandard + pyyaml) -- so `reproduce_all.sh`'s
    native dd-venv python3 is first on PATH without reproduce_all.sh itself
    having to know each worker's home directory layout.
    """
    ssh_argv = ["ssh"]
    if worker.jump_host:
        ssh_argv += ["-J", worker.jump_host]
    ssh_argv += [f"{worker.ansible_user}@{worker.ansible_host}"]
    home = worker.fleet_user_home
    remote_path = f"{home}/.local/bin:{home}/.elan/bin:{home}/fleet-tools/dd-venv/bin:$PATH"
    remote_script = (
        f"set -euo pipefail; "
        f"export PATH={remote_path}; "
        f"mkdir -p {worker.remote_work_dir}; cd {worker.remote_work_dir}; "
        f"if [ ! -d repo/.git ]; then git clone {REPO_URL} repo; fi; "
        f"cd repo; git fetch origin {commit.sha}; "
        f"git checkout --detach {commit.sha}; "
        f"bash scripts/reproduce_all.sh --report {report_name}"
    )
    return ssh_argv + [remote_script]


Runner = Callable[..., subprocess.CompletedProcess]


def dispatch_one(
    worker: FleetWorker,
    commit: PinnedCommit,
    report_name: str,
    runner: Runner = subprocess.run,
    timeout_seconds: int = 3600,
) -> BenchmarkReport:
    """Execute one fleet worker's benchmark-report and capture its result.

    Always returns a BenchmarkReport (g0: a fleet worker that executes a
    benchmark-report reports a result) -- a nonzero remote exit code is a
    reported failing result, not a raised exception swallowed here.
    """
    argv = build_dispatch_argv(worker, commit, report_name)
    proc = runner(argv, capture_output=True, text=True, timeout=timeout_seconds)
    return BenchmarkReport(
        worker=worker.name,
        commit_sha=commit.sha,
        report_name=report_name,
        exit_code=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def remote_workers_for_report(
    report_name: str, workers: Sequence[FleetWorker]
) -> list[FleetWorker]:
    """Every host `report_name`'s benchmark-report should ssh-dispatch to.

    `REPORT_JOB_KIND` names a `ComputeJobKind` for every report this fleet
    currently reproduces; `fleet_schedule.decide_placement` turns that into
    the single `arcade`/`marks` host currently responsible for it (time-space
    scheduling: the same job kind can route differently run to run only for
    `ml_train`'s live-VRAM GPU fallback, which never lands on arcade/marks
    anyway -- see the kelce guard below). An unmapped `report_name` dispatches
    to the full closed fleet, unchanged from before `fleet_schedule` existed.
    """
    job_kind = REPORT_JOB_KIND.get(report_name)
    if job_kind is None:
        return list(workers)
    decision = fleet_schedule.decide_placement(job_kind)
    if decision.host is fleet_schedule.FleetHost.KELCE:
        raise ValueError(
            f"{report_name!r} ({job_kind.value}) placed on kelce by "
            "fleet_schedule.decide_placement; kelce is the control node and "
            "is never an ssh dispatch target (ansible/inventory.yml) -- run "
            f"it directly via `scripts/fleet_schedule.py run --job {job_kind.value} -- ...`"
        )
    return [w for w in workers if w.name == decision.host.value]


def dispatch_fleet(
    commit_sha: str,
    report_name: str,
    workers: Sequence[FleetWorker] | None = None,
    runner: Runner = subprocess.run,
) -> list[BenchmarkReport]:
    """Dispatch `report_name` at pinned `commit_sha` to the fleet worker(s)
    `remote_workers_for_report` places it on."""
    commit = PinnedCommit(commit_sha)
    all_workers = list(workers) if workers is not None else load_fleet_workers()
    targets = remote_workers_for_report(report_name, all_workers)
    return [dispatch_one(w, commit, report_name, runner=runner) for w in targets]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[2])
    parser.add_argument(
        "--commit", required=True, help="40-hex pinned git commit sha to dispatch"
    )
    parser.add_argument(
        "--report", required=True, help="benchmark-report name to execute remotely"
    )
    args = parser.parse_args(argv)

    reports = dispatch_fleet(args.commit, args.report)
    payload = {
        "ok": all(r.ok for r in reports),
        "reports": [r.to_json_dict() for r in reports],
    }
    print(json.dumps(payload))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
