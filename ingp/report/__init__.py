"""Turn the results store and the exported pictures into figures, tables and viewer data."""
from __future__ import annotations

import json
from pathlib import Path

from ingp.report.figures import FIGURES
from ingp.report.tables import write_tables
from ingp.store import Store


def build_report(store: Store, runs_dir: Path, results: Path, quiet: bool = False) -> list[str]:
    results = Path(results)
    (results / "figures").mkdir(parents=True, exist_ok=True)
    written = [figure(store, results / "pictures", results / "figures") for figure in FIGURES]
    write_tables(store, results)
    (results / "viewer_data.json").write_text(json.dumps(store.get("pictures", "index"), indent=1))
    if not quiet:
        print(f"wrote {len(written)} figures, tables.md, summary.json and viewer_data.json to {results}")
    return written
