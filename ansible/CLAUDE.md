# `ansible/` — Closed Fleet Provisioning

`inventory.yml` declares the closed three-host fleet (`kelce` control, `arcade`/`marks` under the `fleet_workers` group) CHK-007 pins; `provision_workers.yml` idempotently installs bitwuzla, Berkeley abc, `dd[cudd]`, and Lean 4.35.0 on it. `scripts/fleet_dispatch.py` reads the `fleet_workers` group to dispatch pinned-commit benchmark-report runs.
