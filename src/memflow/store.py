"""SQLite persistence for experiment metadata and measured benchmark runs."""

from __future__ import annotations
import json
import os
import sqlite3
from pathlib import Path
from typing import Any


class BenchmarkStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.environ.get("MEMFLOW_DB_PATH", "results/experiments.sqlite3"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = self._connect()
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS benchmarks (
                id TEXT PRIMARY KEY, started_at TEXT NOT NULL, model_id TEXT NOT NULL,
                method TEXT NOT NULL, status TEXT NOT NULL, result_json TEXT NOT NULL)""")
            db.commit()
        finally:
            db.close()

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def save_benchmark(self, result: dict[str, Any]) -> None:
        db = self._connect()
        try:
            db.execute("INSERT OR REPLACE INTO benchmarks VALUES (?, ?, ?, ?, ?, ?)",
                       (result["benchmark_id"], result["started_at"], result["model_id"],
                        result["method"], result["status"], json.dumps(result)))
            db.commit()
        finally:
            db.close()

    def get_benchmark(self, benchmark_id: str) -> dict[str, Any] | None:
        db = self._connect()
        try:
            row = db.execute("SELECT result_json FROM benchmarks WHERE id=?", (benchmark_id,)).fetchone()
        finally:
            db.close()
        return json.loads(row["result_json"]) if row else None

    def list_benchmarks(self, limit: int = 100) -> list[dict[str, Any]]:
        db = self._connect()
        try:
            rows = db.execute("SELECT result_json FROM benchmarks ORDER BY started_at DESC LIMIT ?",
                              (limit,)).fetchall()
        finally:
            db.close()
        return [json.loads(row["result_json"]) for row in rows]
