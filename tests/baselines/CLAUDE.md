# `tests/baselines/` — Tests for `baselines/`

One `test_<module>.py` per `baselines/<module>.py`, each oracle independent
of the implementation under test (brute-force enumeration for
`threshold_bdd`/`threshold_aig`, `math.comb`/direct `lzma.compress` for
`explicit_baseline`, an arithmetically-decidable linearly-separable label
for `hand_crafted_baseline`). Run with `python3 -m unittest discover -s
tests/baselines -v` from the repo root with `PYTHONPATH=.` set (no
`pytest`, no installed package manifest in this sandbox).
