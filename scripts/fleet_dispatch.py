#!/usr/bin/env python3
"""Dispatch a pinned-commit benchmark-report run to every fleet worker.

CHK-007 / docs/process.md "Fleet Execution": remote fleet workers on arcade
and marks (ansible/inventory.yml's `fleet_workers` group) execute strictly
from pinned git commits of AFDudley/checkers-invariant-proof, never a branch
name or the dispatcher's own HEAD. chk-8f5 g0: if a fleet worker executes a
benchmark-report, it reports a result -- `dispatch_fleet` always returns one
`BenchmarkReport` per targeted worker, success or failure.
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

REPO_URL = "https://github.com/AFDudley/checkers-invariant-proof.git"
_PINNED_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_PROXY_JUMP_RE = re.compile(r"ProxyJump=(\S+)")
_INVENTORY_PATH = (
    pathlib.Path(__file__).resolve().parent.parent / "ansible" / "inventory.yml"
)


@dataclasses.dataclass(frozen=True)
class FleetWorker:
    """One host from the `fleet_workers` group of ansible/inventory.yml."""

    name: str
    ansible_host: str
    ansible_user: str
    remote_work_dir: str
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
    a commit no dispatch call named.
    """
    ssh_argv = ["ssh"]
    if worker.jump_host:
        ssh_argv += ["-J", worker.jump_host]
    ssh_argv += [f"{worker.ansible_user}@{worker.ansible_host}"]
    remote_script = (
        f"set -euo pipefail; "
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


def dispatch_fleet(
    commit_sha: str,
    report_name: str,
    workers: Sequence[FleetWorker] | None = None,
    runner: Runner = subprocess.run,
) -> list[BenchmarkReport]:
    """Dispatch `report_name` at pinned `commit_sha` to every fleet worker."""
    commit = PinnedCommit(commit_sha)
    targets = list(workers) if workers is not None else load_fleet_workers()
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
