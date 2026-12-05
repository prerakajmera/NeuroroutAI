import json
import sqlite3
import threading
from datetime import datetime
from typing import Optional

from config import (
    DB_PATH,
    ExecutionResult,
    TraceEntry,
    EscalationEvent,
)


class DatabaseManager:
    def __init__(self, db_path: Optional[str] = None):
        self._db_path = str(db_path or DB_PATH)
        self._local = threading.local()
        self._create_tables()

    def _get_connection(self) -> sqlite3.Connection:
        if not hasattr(self._local, "connection") or self._local.connection is None:
            self._local.connection = sqlite3.connect(self._db_path, timeout=10, check_same_thread=False)
            self._local.connection.row_factory = sqlite3.Row
            self._local.connection.execute("PRAGMA journal_mode=WAL")
        return self._local.connection

    def _create_tables(self):
        connection = self._get_connection()
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS executions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                response TEXT NOT NULL,
                complexity_level TEXT,
                complexity_task_type TEXT,
                route_type TEXT,
                primary_model TEXT,
                budget_mode TEXT,
                total_latency_ms REAL DEFAULT 0.0,
                total_cost_usd REAL DEFAULT 0.0,
                total_model_calls INTEGER DEFAULT 0,
                total_tool_calls INTEGER DEFAULT 0,
                verification_passed INTEGER,
                verification_confidence REAL,
                model_reported_confidence REAL,
                evidence_coverage REAL,
                verification_score REAL,
                quality_assessment TEXT,
                cost_source TEXT DEFAULT 'estimated',
                total_tokens_in INTEGER DEFAULT 0,
                total_tokens_out INTEGER DEFAULT 0,
                route_rationale TEXT DEFAULT '',
                escalation_count INTEGER DEFAULT 0,
                timestamp TEXT NOT NULL,
                success INTEGER DEFAULT 1,
                error TEXT DEFAULT ''
            )
            """
        )

        existing_cols = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(executions)").fetchall()
        }
        migrations = {
            "model_reported_confidence": "REAL",
            "evidence_coverage": "REAL",
            "verification_score": "REAL",
            "quality_assessment": "TEXT",
            "cost_source": "TEXT DEFAULT 'estimated'",
            "total_tokens_in": "INTEGER DEFAULT 0",
            "total_tokens_out": "INTEGER DEFAULT 0",
            "route_rationale": "TEXT DEFAULT ''",
        }
        for col_name, col_type in migrations.items():
            if col_name not in existing_cols:
                connection.execute(f"ALTER TABLE executions ADD COLUMN {col_name} {col_type}")

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS trace_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                execution_id INTEGER NOT NULL,
                component TEXT NOT NULL,
                operation TEXT NOT NULL,
                latency_ms REAL DEFAULT 0.0,
                tokens_in INTEGER DEFAULT 0,
                tokens_out INTEGER DEFAULT 0,
                estimated_cost_usd REAL DEFAULT 0.0,
                success INTEGER DEFAULT 1,
                error TEXT DEFAULT '',
                timestamp TEXT NOT NULL,
                FOREIGN KEY (execution_id) REFERENCES executions(id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS escalation_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                execution_id INTEGER NOT NULL,
                reason TEXT NOT NULL,
                from_model TEXT NOT NULL,
                to_model TEXT NOT NULL,
                attempt INTEGER DEFAULT 0,
                timestamp TEXT NOT NULL,
                FOREIGN KEY (execution_id) REFERENCES executions(id)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS benchmark_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                dataset_size INTEGER NOT NULL,
                fixed_model TEXT NOT NULL,
                summary_json TEXT NOT NULL,
                results_json TEXT NOT NULL
            )
            """
        )
        connection.commit()

    def save_execution(self, result: ExecutionResult) -> int:
        connection = self._get_connection()
        try:
            complexity_level = result.complexity.level.value if result.complexity else None
            complexity_task_type = result.complexity.task_type.value if result.complexity else None
            route_type = result.route_plan.route_type.value if result.route_plan else None
            primary_model = result.route_plan.primary_model_id if result.route_plan else None
            route_rationale = result.route_plan.rationale if result.route_plan else ""

            verification_passed = None
            verification_confidence = None
            model_reported_confidence = None
            evidence_coverage = None
            verification_score = None
            quality_assessment = None

            if result.verification:
                if result.verification.verification_method == "none":
                    verification_passed = None
                    verification_confidence = None
                    model_reported_confidence = None
                    evidence_coverage = result.verification.evidence_coverage
                    verification_score = None
                    quality_assessment = result.verification.quality_assessment
                else:
                    verification_passed = 1 if result.verification.passed else 0
                    verification_confidence = result.verification.confidence
                    model_reported_confidence = result.verification.model_reported_confidence
                    evidence_coverage = result.verification.evidence_coverage
                    verification_score = result.verification.verification_score
                    quality_assessment = result.verification.quality_assessment

            cursor = connection.execute(
                """
                INSERT INTO executions (
                    query, response, complexity_level, complexity_task_type,
                    route_type, primary_model, budget_mode, total_latency_ms,
                    total_cost_usd, total_model_calls, total_tool_calls,
                    verification_passed, verification_confidence,
                    model_reported_confidence, evidence_coverage,
                    verification_score, quality_assessment,
                    cost_source, total_tokens_in, total_tokens_out,
                    route_rationale, escalation_count,
                    timestamp, success, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.query,
                    result.response,
                    complexity_level,
                    complexity_task_type,
                    route_type,
                    primary_model,
                    result.budget_mode.value,
                    result.total_latency_ms,
                    result.total_cost_usd,
                    result.total_model_calls,
                    result.total_tool_calls,
                    verification_passed,
                    verification_confidence,
                    model_reported_confidence,
                    evidence_coverage,
                    verification_score,
                    quality_assessment,
                    result.cost_source,
                    result.total_tokens_in,
                    result.total_tokens_out,
                    route_rationale,
                    len(result.escalation_events),
                    result.timestamp.isoformat(),
                    1 if result.success else 0,
                    result.error,
                ),
            )
            execution_id = cursor.lastrowid

            for trace_entry in result.trace:
                connection.execute(
                    """
                    INSERT INTO trace_entries (
                        execution_id, component, operation, latency_ms,
                        tokens_in, tokens_out, estimated_cost_usd,
                        success, error, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        execution_id,
                        trace_entry.component,
                        trace_entry.operation,
                        trace_entry.latency_ms,
                        trace_entry.tokens_in,
                        trace_entry.tokens_out,
                        trace_entry.estimated_cost_usd,
                        1 if trace_entry.success else 0,
                        trace_entry.error,
                        trace_entry.timestamp.isoformat(),
                    ),
                )

            for escalation in result.escalation_events:
                connection.execute(
                    """
                    INSERT INTO escalation_events (
                        execution_id, reason, from_model, to_model,
                        attempt, timestamp
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        execution_id,
                        escalation.reason,
                        escalation.from_model,
                        escalation.to_model,
                        escalation.attempt,
                        escalation.timestamp.isoformat(),
                    ),
                )

            connection.commit()
            return execution_id
        except Exception:
            connection.rollback()
            raise

    def get_executions(self, limit: int = 50, offset: int = 0) -> list[dict]:
        connection = self._get_connection()
        rows = connection.execute(
            "SELECT * FROM executions ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_execution_by_id(self, execution_id: int) -> dict:
        connection = self._get_connection()
        row = connection.execute(
            "SELECT * FROM executions WHERE id = ?", (execution_id,)
        ).fetchone()
        if not row:
            return {}

        execution = dict(row)

        trace_rows = connection.execute(
            "SELECT * FROM trace_entries WHERE execution_id = ? ORDER BY id",
            (execution_id,),
        ).fetchall()
        execution["trace"] = [dict(r) for r in trace_rows]

        escalation_rows = connection.execute(
            "SELECT * FROM escalation_events WHERE execution_id = ? ORDER BY id",
            (execution_id,),
        ).fetchall()
        execution["escalations"] = [dict(r) for r in escalation_rows]

        return execution

    def get_analytics_summary(self) -> dict:
        connection = self._get_connection()

        totals = connection.execute(
            """
            SELECT
                COUNT(*) as total_queries,
                AVG(total_latency_ms) as avg_latency,
                SUM(total_cost_usd) as total_cost,
                AVG(verification_confidence) as avg_verification_confidence,
                SUM(escalation_count) as escalation_count
            FROM executions
            """
        ).fetchone()

        model_rows = connection.execute(
            """
            SELECT primary_model, COUNT(*) as count
            FROM executions
            WHERE primary_model IS NOT NULL
            GROUP BY primary_model
            """
        ).fetchall()
        model_usage_distribution = {row["primary_model"]: row["count"] for row in model_rows}

        route_rows = connection.execute(
            """
            SELECT route_type, COUNT(*) as count
            FROM executions
            WHERE route_type IS NOT NULL
            GROUP BY route_type
            """
        ).fetchall()
        route_distribution = {row["route_type"]: row["count"] for row in route_rows}

        complexity_rows = connection.execute(
            """
            SELECT complexity_level, COUNT(*) as count
            FROM executions
            WHERE complexity_level IS NOT NULL
            GROUP BY complexity_level
            """
        ).fetchall()
        complexity_distribution = {row["complexity_level"]: row["count"] for row in complexity_rows}

        verification_stats = connection.execute(
            """
            SELECT
                COUNT(*) as total_verified,
                SUM(CASE WHEN verification_passed = 1 THEN 1 ELSE 0 END) as passed
            FROM executions
            WHERE verification_passed IS NOT NULL
            """
        ).fetchone()

        total_verified = verification_stats["total_verified"] or 0
        verification_pass_rate = (
            (verification_stats["passed"] / total_verified) if total_verified > 0 else 0.0
        )

        return {
            "total_queries": totals["total_queries"] or 0,
            "avg_latency": totals["avg_latency"] or 0.0,
            "total_cost": totals["total_cost"] or 0.0,
            "avg_verification_confidence": totals["avg_verification_confidence"] or 0.0,
            "model_usage_distribution": model_usage_distribution,
            "route_distribution": route_distribution,
            "escalation_count": totals["escalation_count"] or 0,
            "complexity_distribution": complexity_distribution,
            "verification_pass_rate": verification_pass_rate,
        }

    def get_recent_executions(self, limit: int = 10) -> list[dict]:
        return self.get_executions(limit=limit, offset=0)

    def get_model_usage_stats(self) -> dict:
        connection = self._get_connection()
        rows = connection.execute(
            """
            SELECT
                primary_model,
                COUNT(*) as total_calls,
                AVG(total_latency_ms) as avg_latency,
                SUM(total_cost_usd) as total_cost,
                AVG(total_cost_usd) as avg_cost
            FROM executions
            WHERE primary_model IS NOT NULL
            GROUP BY primary_model
            ORDER BY total_calls DESC
            """
        ).fetchall()
        return {
            row["primary_model"]: {
                "total_calls": row["total_calls"],
                "avg_latency": row["avg_latency"] or 0.0,
                "total_cost": row["total_cost"] or 0.0,
                "avg_cost": row["avg_cost"] or 0.0,
            }
            for row in rows
        }

    def get_route_distribution(self) -> dict:
        connection = self._get_connection()
        rows = connection.execute(
            """
            SELECT route_type, COUNT(*) as count
            FROM executions
            WHERE route_type IS NOT NULL
            GROUP BY route_type
            ORDER BY count DESC
            """
        ).fetchall()
        return {row["route_type"]: row["count"] for row in rows}

    def get_latency_history(self, limit: int = 100) -> list[dict]:
        connection = self._get_connection()
        rows = connection.execute(
            """
            SELECT id, total_latency_ms, timestamp
            FROM executions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_cost_history(self, limit: int = 100) -> list[dict]:
        connection = self._get_connection()
        rows = connection.execute(
            """
            SELECT id, total_cost_usd, timestamp
            FROM executions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]

    def save_benchmark_run(
        self,
        dataset_size: int,
        fixed_model: str,
        summary: dict,
        results: dict,
    ) -> int:
        connection = self._get_connection()
        cursor = connection.execute(
            """
            INSERT INTO benchmark_runs (timestamp, dataset_size, fixed_model, summary_json, results_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(),
                dataset_size,
                fixed_model,
                json.dumps(summary),
                json.dumps(results),
            ),
        )
        connection.commit()
        return cursor.lastrowid

    def get_benchmark_runs(self, limit: int = 20) -> list[dict]:
        connection = self._get_connection()
        rows = connection.execute(
            "SELECT id, timestamp, dataset_size, fixed_model, summary_json FROM benchmark_runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        runs = []
        for row in rows:
            item = dict(row)
            item["summary"] = json.loads(item.pop("summary_json"))
            runs.append(item)
        return runs

    def get_benchmark_run_by_id(self, run_id: int) -> dict:
        connection = self._get_connection()
        row = connection.execute(
            "SELECT * FROM benchmark_runs WHERE id = ?", (run_id,)
        ).fetchone()
        if not row:
            return {}
        item = dict(row)
        item["summary"] = json.loads(item.pop("summary_json"))
        item["results"] = json.loads(item.pop("results_json"))
        return item

    def close(self):
        if hasattr(self._local, "connection") and self._local.connection is not None:
            self._local.connection.close()
            self._local.connection = None
