"""Repo-root pytest bootstrap: no packaging config exists yet
(`pyproject.toml`/`setup.cfg`), so this inserts the repo root onto
`sys.path` once, letting `tests/` import `cegar.*` as an implicit namespace
package (Python >=3.3) without adding build tooling this repo does not
otherwise need.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
