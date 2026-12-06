---
name: integrate
description: >-
  Integrate finished worker branches, unpark stalled pebbles, or apply
  already-verified non-test/non-script/non-spec branches via `exophial integrate`,
  `exophial pebble unpark`, and `exophial apply`.
---

# `exophial integrate` — Sole-Integrator Landing

Only the sole integrator advances `integrated` / `main` and reaps worker
worktrees. Never run `git merge`, `git update-ref`, `git push <remote> integrated`,
or `git worktree remove` by hand.

## Workflow

1. **Land a finished worker branch**:
   ```sh
   exophial integrate <id>
   ```
   This validates the typed handoff, re-runs the commit-boundary gate,
   fast-forward merges onto the integration branch, pushes, and reaps the
   worktree.
2. **Recover a parked pebble**:
   Check the verdict via `exophial pebble verdict <id>`. If the blocker is
   resolved or was transient drift, run:
   ```sh
   exophial pebble unpark <id>
   ```
3. **Apply a small verified change** (touching no tests, scripts, or specs):
   ```sh
   exophial apply <branch> --reason "<why>"
   ```

## Tracked Git Subtree Edits (`subtrees.tsv`)

When committing edits under a tracked subtree prefix (e.g. `aspergillus/`) inside
an exophial-coordinated repo without first pushing to the upstream subtree remote:

- **NEVER record an unpushed local SHA in `git-subtree-split:`** — doing so tells
  `exophial subtree sync` that upstream already contains that commit, so its 3-way
  merge treats upstream as having *deleted* your edits and silently reverts them.
- Preserve the **real last-synced upstream SHA** in `git-subtree-split:` (from the
  latest `exophial subtree sync` commit) alongside `git-subtree-dir:` and
  `git-subtree-mainline:` so `subtree sync` sees `base == theirs` and publishes
  your addition upstream cleanly.
