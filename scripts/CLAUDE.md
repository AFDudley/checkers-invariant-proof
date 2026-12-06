# `scripts/` — Closed Gate Entrypoint & Fleet Orchestration

`scripts/gate.sh` is the sole declared `oracle_entrypoints` script in `.exophial/config.yaml`. Every check emits one flat JSON object on stdout and exits non-zero on failure.
