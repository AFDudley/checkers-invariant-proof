# Vendored third-party libraries

`baselines/run_baselines.py`'s CUDD BDD baseline (Baseline 2a) needs a real
`dd.cudd` (Cython bindings to the CUDD BDD package) at runtime. Vendored
here instead of fetched at baseline-run time so the baseline suite is
reproducible without network access and so `scripts/gate.sh`'s commit-boundary
gate never depends on PyPI being reachable.

Provenance (all from PyPI, retrieved 2026-12-07):

- `dd/` -- trimmed from `dd-0.6.0-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl`
  (https://pypi.org/project/dd/0.6.0/). Only the modules `dd.cudd` actually
  imports at runtime are kept (`__init__.py`, `_abc.py`, `_copy.py`,
  `_parser.py`, `_utils.py`, `autoref.py`, `bdd.py`, `_version.py`,
  `py.typed`); `dd.sylvan`, `dd.buddy`, `dd.cudd_zdd`, and the Cython `.pyx`/
  generated `.c` sources are dropped. `dd/cudd.cpython-312-x86_64-linux-gnu.so`
  is `strip --strip-unneeded`'d (5.4 MB -> 1.1 MB; behavior unaffected --
  this only removes debug/unneeded symbols, verified by re-running the BDD
  baseline after stripping).
- `astutils/` -- `astutils-0.0.6.tar.gz` (https://pypi.org/project/astutils/0.0.6/),
  `dd._parser`'s only dependency.
- `ply/` -- `ply-3.11-py2.py3-none-any.whl` (https://pypi.org/project/ply/3.11/),
  `astutils`'s only dependency (`ply.lex`/`ply.yacc`); only those two modules
  plus `__init__.py` are kept.

CUDD itself (the C library `dd.cudd` links) is NOT vendored here -- the Nix
gate environment (`nix/pins.nix` via `nixpkgs`) already provides
`cudd-3.0.0`, and the manylinux wheel's `.so` statically links its own CUDD
build (confirmed: imports and runs correctly with no system `libcudd.so` on
`LD_LIBRARY_PATH`).

`baselines/run_baselines.py` inserts this directory onto `sys.path` before
`import dd.cudd`; no `pip install` or network access happens at baseline-run
time.
