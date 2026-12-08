#!/usr/bin/env python3
"""Time-space compute scheduler across the closed fleet (`kelce`, `arcade`,
`marks`) -- docs/process.md's "Two-Zone Compute/Verify boundary".

A closed `ComputeJob` kind carries a fixed `ResourceBudget`. Placement is a
pure function of that budget plus the live GPU state on `kelce`: GPU-anchored
work (`cuda_retrograde`, `ml_train`) probes `kelce`'s real VRAM via
`nvidia-smi` (or a `--mock-gpus` fixture) and prefers GPU 1 (an RTX 5070,
~10.7 GiB free) over GPU 0 (an RTX 5090, frequently occupied by a resident
vLLM server) -- GPU 0 is only chosen when it alone has `required_mib + 1024`
MiB free. Two GPU-anchored jobs placed on the same `kelce` GPU index
time-multiplex through an exclusive `flock` lease under
`/tmp/checkers-gpu-<idx>.lock` rather than racing for VRAM. High-RAM,
highly-parallel CPU work (`cegar_sweep`) always routes to `arcade` (32 vCPU /
123 GiB RAM, `/home/rix/checkers-fleet`). Single-thread high-IPC SAT/UNSAT
proof work (`smt_cert`) and large-RAM native arm64 CUDD BDD construction
(`bdd_aig_baseline`, via `~/fleet-tools/dd-venv/bin/python3`) always route to
`marks` (Apple M4 Pro, 14C / 64 GiB unified RAM) -- `marks` is also the
PyTorch MPS fallback for `ml_train` when no `kelce` GPU has room.

CLI:
    fleet_schedule.py plan --job <kind> [--vram-mib N] [--ram-gib M] [--mock-gpus JSON]
        Decides placement with no side effects; prints one deterministic
        JSON object (the `PlacementDecision`) to stdout.
    fleet_schedule.py run --job <kind> [...same flags...] -- <cmd> ...
        Re-decides placement, then executes `<cmd>` *on this host*, taking
        the GPU flock lease first when the decision names a `kelce` GPU
        index. `run` assumes the caller already put it on the right
        physical host (`scripts/fleet_dispatch.py` decides remote routing
        via `plan` before ever invoking `run` over ssh); it only adds the
        on-host GPU time-multiplexing a non-None `gpu_index` requires.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import enum
import fcntl
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

GPU_LOCK_DIR = Path("/tmp")
_NVIDIA_SMI_ARGS = [
    "nvidia-smi",
    "--query-gpu=index,name,memory.free",
    "--format=csv,noheader,nounits",
]


class ComputeJobKind(enum.Enum):
    """The closed set of benchmark-report compute shapes this fleet runs.
    Adding a sixth kind is a defect unless `decide_placement` is extended
    to route it -- the exhaustiveness check at the bottom of that function
    is what makes an unrouted kind a loud `AssertionError`, not a silent
    kelce default.
    """

    CUDA_RETROGRADE = "cuda_retrograde"
    ML_TRAIN = "ml_train"
    BDD_AIG_BASELINE = "bdd_aig_baseline"
    SMT_CERT = "smt_cert"
    CEGAR_SWEEP = "cegar_sweep"


class FleetHost(enum.Enum):
    KELCE = "kelce"
    ARCADE = "arcade"
    MARKS = "marks"


@dataclasses.dataclass(frozen=True)
class ResourceBudget:
    """What one `ComputeJob` kind needs, parsed once into typed fields so
    every placement decision downstream reads validated values instead of
    re-checking a raw dict. `vram_mib=None` means the job never touches a
    GPU at all (it is not "zero VRAM", which would still be GPU-anchored).
    """

    vram_mib: int | None = None
    ram_gib: float = 0.0
    parallel: bool = False
    single_thread_high_ipc: bool = False

    def __post_init__(self) -> None:
        if self.vram_mib is not None and self.vram_mib <= 0:
            raise ValueError(f"vram_mib must be positive when a job is GPU-anchored: {self.vram_mib!r}")
        if self.ram_gib < 0:
            raise ValueError(f"ram_gib must be non-negative: {self.ram_gib!r}")


# Fixed resource profile per closed ComputeJob kind. Only `vram_mib` is ever
# re-probed live (kelce's free VRAM changes run to run); ram_gib/parallel/
# single_thread_high_ipc describe a kind, not a moment, so they are static.
_JOB_BUDGETS: dict[ComputeJobKind, ResourceBudget] = {
    ComputeJobKind.CUDA_RETROGRADE: ResourceBudget(vram_mib=4096, ram_gib=8.0),
    ComputeJobKind.ML_TRAIN: ResourceBudget(vram_mib=8192, ram_gib=24.0),
    ComputeJobKind.BDD_AIG_BASELINE: ResourceBudget(ram_gib=32.0),
    ComputeJobKind.SMT_CERT: ResourceBudget(ram_gib=4.0, single_thread_high_ipc=True),
    ComputeJobKind.CEGAR_SWEEP: ResourceBudget(ram_gib=48.0, parallel=True),
}


@dataclasses.dataclass(frozen=True)
class GpuStatus:
    """One parsed `nvidia-smi` row (or one `--mock-gpus` fixture row) --
    `plan`/`decide_placement` never branch on where a GpuStatus came from.
    """

    index: int
    name: str
    free_mib: int


@dataclasses.dataclass(frozen=True)
class PlacementDecision:
    host: FleetHost
    job: ComputeJobKind
    gpu_index: int | None
    reason: str
    lease_path: str | None

    def to_json_dict(self) -> dict[str, object]:
        return {
            "host": self.host.value,
            "job": self.job.value,
            "gpu_index": self.gpu_index,
            "reason": self.reason,
            "lease_path": self.lease_path,
        }


class GpuProbeUnavailable(RuntimeError):
    """`nvidia-smi` could not be run or returned unparseable output -- this
    is "could not check", never collapsed into "zero GPUs free" (the judge
    doctrine's distinction between no-violation-found and inconclusive)."""


class GpuUnavailable(RuntimeError):
    """Every kelce GPU is short of the required VRAM and the job kind has
    no CPU/MPS fallback (`cuda_retrograde` needs a real CUDA device)."""


def parse_nvidia_smi_csv(text: str) -> list[GpuStatus]:
    """Pure parse of `nvidia-smi --query-gpu=index,name,memory.free
    --format=csv,noheader,nounits` output."""
    gpus = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            raise GpuProbeUnavailable(f"unparseable nvidia-smi row: {line!r}")
        index_s, name, free_s = parts
        try:
            gpus.append(GpuStatus(index=int(index_s), name=name, free_mib=int(free_s)))
        except ValueError as e:
            raise GpuProbeUnavailable(f"unparseable nvidia-smi row: {line!r} ({e})") from e
    return gpus


Runner = Callable[..., subprocess.CompletedProcess]


def probe_kelce_gpus(runner: Runner = subprocess.run) -> list[GpuStatus]:
    """Live VRAM probe via `nvidia-smi` on kelce. Raises `GpuProbeUnavailable`
    rather than returning `[]` when the probe itself fails (kelce's GPUs did
    not vanish -- the probe failed to observe them), so a placement decision
    never silently treats "could not check" as "no GPU is free"."""
    try:
        proc = runner(_NVIDIA_SMI_ARGS, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GpuProbeUnavailable(f"nvidia-smi did not run: {e}") from e
    if proc.returncode != 0:
        raise GpuProbeUnavailable(f"nvidia-smi exited {proc.returncode}: {proc.stderr.strip()}")
    return parse_nvidia_smi_csv(proc.stdout)


def select_kelce_gpu(gpus: Sequence[GpuStatus], required_mib: int) -> GpuStatus | None:
    """Prefers GPU 1 (RTX 5070, ~10.7 GiB free) over GPU 0 (RTX 5090, often
    occupied by a resident vLLM server); either is eligible only with
    `required_mib + 1024` MiB free, so a selection never leaves zero
    headroom for driver/allocator overhead."""
    margin = required_mib + 1024
    by_index = {g.index: g for g in gpus}
    for preferred_index in (1, 0):
        gpu = by_index.get(preferred_index)
        if gpu is not None and gpu.free_mib >= margin:
            return gpu
    return None


def decide_placement(
    job: ComputeJobKind,
    *,
    vram_mib_override: int | None = None,
    ram_gib_override: float | None = None,
    gpus: Sequence[GpuStatus] | None = None,
    gpu_probe: Callable[[], Sequence[GpuStatus]] = probe_kelce_gpus,
) -> PlacementDecision:
    """(ComputeJobKind, live/mock GPU state) -> PlacementDecision. Pure given
    its `gpus`/`gpu_probe` input: `nvidia-smi` is only ever invoked when the
    job is GPU-anchored and no `gpus` fixture was supplied."""
    budget = _JOB_BUDGETS[job]
    if vram_mib_override is not None or ram_gib_override is not None:
        budget = dataclasses.replace(
            budget,
            vram_mib=vram_mib_override if vram_mib_override is not None else budget.vram_mib,
            ram_gib=ram_gib_override if ram_gib_override is not None else budget.ram_gib,
        )

    if budget.vram_mib is not None:
        gpu_list = list(gpus) if gpus is not None else list(gpu_probe())
        chosen = select_kelce_gpu(gpu_list, budget.vram_mib)
        if chosen is not None:
            return PlacementDecision(
                host=FleetHost.KELCE,
                job=job,
                gpu_index=chosen.index,
                reason=(
                    f"kelce GPU {chosen.index} ({chosen.name}) has {chosen.free_mib} MiB free, "
                    f">= required {budget.vram_mib} MiB + 1024 MiB headroom"
                ),
                lease_path=str(GPU_LOCK_DIR / f"checkers-gpu-{chosen.index}.lock"),
            )
        probed = [(g.index, g.name, g.free_mib) for g in gpu_list]
        if job is ComputeJobKind.ML_TRAIN:
            return PlacementDecision(
                host=FleetHost.MARKS,
                job=job,
                gpu_index=None,
                lease_path=None,
                reason=(
                    f"no kelce GPU has {budget.vram_mib} MiB + 1024 MiB free (probed: {probed}); "
                    "falling back to marks' PyTorch MPS backend"
                ),
            )
        raise GpuUnavailable(
            f"{job.value} requires a real CUDA device and no kelce GPU has "
            f"{budget.vram_mib} MiB + 1024 MiB free (probed: {probed}); "
            f"{job.value} has no CPU/MPS fallback"
        )

    if job in (ComputeJobKind.BDD_AIG_BASELINE, ComputeJobKind.SMT_CERT):
        return PlacementDecision(
            host=FleetHost.MARKS,
            job=job,
            gpu_index=None,
            lease_path=None,
            reason=(
                f"{job.value} is single-thread high-IPC / large-RAM native arm64 CUDD "
                "work routed to marks (Apple M4 Pro 14C / 64 GiB unified RAM)"
            ),
        )
    if job is ComputeJobKind.CEGAR_SWEEP:
        return PlacementDecision(
            host=FleetHost.ARCADE,
            job=job,
            gpu_index=None,
            lease_path=None,
            reason="cegar_sweep is high-RAM parallel CPU work routed to arcade's 32 vCPU / 123 GiB RAM",
        )
    raise AssertionError(f"unreachable: every ComputeJobKind must be routed above, got {job!r}")


@contextlib.contextmanager
def gpu_lease(gpu_index: int, lease_root: Path = GPU_LOCK_DIR) -> Iterator[None]:
    """Exclusive per-GPU `flock` under `/tmp/checkers-gpu-<idx>.lock`: two
    jobs placed on the same kelce GPU index time-multiplex (the second
    blocks until the first releases) instead of racing for VRAM. Blocking
    is the correct primitive here -- a waiting turn, not a retry loop."""
    lease_path = lease_root / f"checkers-gpu-{gpu_index}.lock"
    fd = os.open(lease_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def run_job(
    decision: PlacementDecision,
    cmd: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    runner: Runner = subprocess.run,
) -> int:
    """Executes `cmd` on this host, honoring `decision`'s GPU lease when
    present. Does not itself ssh anywhere: remote routing is `plan`'s job,
    consumed by `scripts/fleet_dispatch.py` before it ever connects to
    `arcade`/`marks`."""
    run_env = dict(os.environ if env is None else env)
    if decision.gpu_index is None:
        proc = runner(list(cmd), env=run_env)
        return proc.returncode
    run_env["CUDA_VISIBLE_DEVICES"] = str(decision.gpu_index)
    with gpu_lease(decision.gpu_index):
        proc = runner(list(cmd), env=run_env)
    return proc.returncode


def parse_mock_gpus(text: str) -> list[GpuStatus]:
    """Parses `--mock-gpus` JSON into the same typed `GpuStatus` list a live
    probe would produce, so `decide_placement` never branches on whether
    the GPU list came from hardware or a fixture."""
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"--mock-gpus is not valid JSON: {e}") from e
    if not isinstance(raw, list):
        raise ValueError(f"--mock-gpus must be a JSON array, got {type(raw).__name__}")
    gpus: list[GpuStatus] = []
    for i, row in enumerate(raw):
        try:
            gpus.append(GpuStatus(index=int(row["index"]), name=str(row["name"]), free_mib=int(row["free_mib"])))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"--mock-gpus[{i}] malformed: {row!r} ({e})") from e
    return gpus


_JOB_KIND_CHOICES = [k.value for k in ComputeJobKind]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fleet_schedule.py",
        description="Time-space compute scheduler across kelce/arcade/marks (docs/process.md Two-Zone boundary).",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--job", required=True, choices=_JOB_KIND_CHOICES)
        p.add_argument("--vram-mib", type=int, default=None, help="override the job kind's default VRAM requirement")
        p.add_argument("--ram-gib", type=float, default=None, help="override the job kind's default RAM requirement")
        p.add_argument(
            "--mock-gpus",
            default=None,
            help='JSON array of {"index","name","free_mib"} overriding the live nvidia-smi probe',
        )

    add_common(sub.add_parser("plan", help="decide placement for --job; no side effects"))
    add_common(sub.add_parser("run", help="decide placement for --job, then execute the trailing -- <cmd>"))

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        sep = raw_argv.index("--")
        parsed_argv, cmd = raw_argv[:sep], raw_argv[sep + 1 :]
    else:
        parsed_argv, cmd = raw_argv, []

    parser = _build_parser()
    args = parser.parse_args(parsed_argv)
    if args.subcommand == "run" and not cmd:
        parser.error("run requires a trailing `-- <cmd> ...`")

    job = ComputeJobKind(args.job)
    try:
        gpus = parse_mock_gpus(args.mock_gpus) if args.mock_gpus is not None else None
        decision = decide_placement(
            job,
            vram_mib_override=args.vram_mib,
            ram_gib_override=args.ram_gib,
            gpus=gpus,
        )
    except (GpuUnavailable, GpuProbeUnavailable, ValueError) as e:
        print(json.dumps({"ok": False, "job": job.value, "error": str(e)}, sort_keys=True))
        return 1

    if args.subcommand == "plan":
        print(json.dumps({"ok": True, **decision.to_json_dict()}, sort_keys=True))
        return 0

    print(json.dumps({"ok": True, **decision.to_json_dict()}, sort_keys=True), file=sys.stderr)
    return run_job(decision, cmd)


if __name__ == "__main__":
    sys.exit(main())
