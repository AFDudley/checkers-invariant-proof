# `tests/` — Pure-Stdlib Test Suite

No `pytest` on `PATH` in this sandbox (checked 2026-12-06: no network
egress, no wheel on disk) despite `.claude/doctrine/testing-python.md`
naming it as the convention; every test here uses stdlib `unittest`
instead, mirroring `testing-base.md`/`testing-python.md`'s real-fixture,
one-assertion-per-reason, independent-oracle conventions on the runner that
is actually available. Structure mirrors the source tree one directory at
a time (see `tests/baselines/CLAUDE.md`, `tests/cegar/CLAUDE.md`).
