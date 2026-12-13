"""SQLite store for finished runs and for measurements derived from them.

Two tables:
    runs          one row per trained run: its sweep, config and stored result
    measurements  (experiment, key) -> JSON value, written by the experiments and read by the report
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    name TEXT PRIMARY KEY, sweep TEXT NOT NULL, config TEXT NOT NULL, result TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS measurements (
    experiment TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (experiment, key));
"""


class Store:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ runs
    def put_run(self, name: str, sweep: str, result: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?)",
                        (name, sweep, json.dumps(result["config"], sort_keys=True), json.dumps(result)))
        self.db.commit()

    def runs(self, sweep: str | None = None) -> list[dict]:
        query, args = "SELECT name, sweep, result FROM runs", ()
        if sweep is not None:
            query, args = query + " WHERE sweep = ?", (sweep,)
        return [{"name": n, "sweep": s, **json.loads(r)} for n, s, r in self.db.execute(query + " ORDER BY name", args)]

    def run(self, name: str) -> dict:
        row = self.db.execute("SELECT name, sweep, result FROM runs WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise KeyError(f"no run named {name!r} in {self.path}")
        return {"name": row[0], "sweep": row[1], **json.loads(row[2])}

    # ------------------------------------------------------------------ measurements
    def put(self, experiment: str, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO measurements VALUES (?, ?, ?)", (experiment, key, json.dumps(value)))
        self.db.commit()

    def get(self, experiment: str, key: str):
        row = self.db.execute("SELECT value FROM measurements WHERE experiment = ? AND key = ?", (experiment, key)).fetchone()
        if row is None:
            raise KeyError(f"no measurement {experiment}/{key} in {self.path}")
        return json.loads(row[0])

    def experiment(self, experiment: str) -> dict:
        rows = self.db.execute("SELECT key, value FROM measurements WHERE experiment = ? ORDER BY key", (experiment,))
        return {k: json.loads(v) for k, v in rows}

    def query(self, sql: str, args: tuple = ()) -> list[tuple]:
        """Read-only SQL for ad-hoc questions."""
        if not sql.lstrip().lower().startswith("select"):
            raise ValueError("only SELECT statements are allowed")
        return self.db.execute(sql, args).fetchall()
