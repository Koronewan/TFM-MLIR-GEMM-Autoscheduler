from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from actions.schedule import Schedule

log = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    compile_success: bool
    reward: float
    runtime_ms: Optional[float] = None
    tflops: Optional[float] = None
    compile_time_ms: Optional[float] = None
    baseline_tflops: Optional[float] = None


class EvaluationDB:
    def __init__(self, path: str) -> None:
        self.conn = sqlite3.connect(path)
        self._create_schema()
        log.info("Evaluation DB opened at %s", path)

    def _create_schema(self) -> None:
        self.conn.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_name   TEXT,
            step              INTEGER,

            problem_m         INTEGER,
            problem_n         INTEGER,
            problem_k         INTEGER,

            cta_m             INTEGER,
            cta_n             INTEGER,
            cta_k             INTEGER,

            warps_m           INTEGER,
            warps_n           INTEGER,
            num_warps         INTEGER,

            use_shared_memory INTEGER,

            compile_success   INTEGER,
            runtime_ms        REAL,
            tflops            REAL,
            baseline_tflops   REAL,
            reward            REAL,
            compile_time_ms   REAL,

            hits              INTEGER NOT NULL DEFAULT 0,

            schedule_hash     TEXT UNIQUE,
            timestamp         TEXT
        )
        """)

        self.conn.commit()

    @staticmethod
    def _schedule_hash(schedule: Schedule) -> str:
        params = {
            "problem_m_size": schedule.problem_m_size,
            "problem_n_size": schedule.problem_n_size,
            "problem_k_size": schedule.problem_k_size,
            "cta_m": schedule.cta_m,
            "cta_n": schedule.cta_n,
            "cta_k": schedule.cta_k,
            "warps_m": schedule.warps_m,
            "warps_n": schedule.warps_n,
            "use_shared_memory": schedule.use_shared_memory,
        }
        return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()

    def lookup(self, schedule: Schedule) -> Optional[EvaluationResult]:
        h = self._schedule_hash(schedule)
        row = self.conn.execute(
            "SELECT compile_success, runtime_ms, tflops, baseline_tflops, reward, compile_time_ms "
            "FROM evaluations WHERE schedule_hash = ?",
            (h,),
        ).fetchone()
        if row is None:
            return None
        return EvaluationResult(
            compile_success=bool(row[0]),
            runtime_ms=row[1],
            tflops=row[2],
            baseline_tflops=row[3],
            reward=row[4],
            compile_time_ms=row[5],
        )

    def increment_hits(self, schedule: Schedule) -> None:
        h = self._schedule_hash(schedule)
        try:
            self.conn.execute(
                "UPDATE evaluations SET hits = hits + 1 WHERE schedule_hash = ?", (h,)
            )
            self.conn.commit()
        except sqlite3.Error:
            log.exception("Failed to increment hits for schedule %s", schedule)

    def insert(
        self,
        experiment_name: str,
        step: int,
        schedule: Schedule,
        result: EvaluationResult,
    ) -> None:
        h = self._schedule_hash(schedule)
        num_warps = (
            schedule.warps_m * schedule.warps_n
            if schedule.warps_m is not None and schedule.warps_n is not None
            else None
        )
        use_sm = (
            int(schedule.use_shared_memory)
            if schedule.use_shared_memory is not None
            else None
        )
        try:
            self.conn.execute(
                """
                INSERT OR IGNORE INTO evaluations (
                    experiment_name, step,
                    problem_m, problem_n, problem_k,
                    cta_m, cta_n, cta_k,
                    warps_m, warps_n, num_warps,
                    use_shared_memory,
                    compile_success, runtime_ms, tflops, baseline_tflops, reward, compile_time_ms,
                    schedule_hash, timestamp
                ) VALUES (
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?
                )
                """,
                (
                    experiment_name,
                    step,
                    schedule.problem_m_size,
                    schedule.problem_n_size,
                    schedule.problem_k_size,
                    schedule.cta_m,
                    schedule.cta_n,
                    schedule.cta_k,
                    schedule.warps_m,
                    schedule.warps_n,
                    num_warps,
                    use_sm,
                    int(result.compile_success),
                    result.runtime_ms,
                    result.tflops,
                    result.baseline_tflops,
                    result.reward,
                    result.compile_time_ms,
                    h,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self.conn.commit()
        except sqlite3.Error:
            log.exception("Failed to insert evaluation for schedule %s", schedule)

    def close(self) -> None:
        self.conn.close()
