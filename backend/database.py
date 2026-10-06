"""Persistent SQLite database manager for DeepGuard AI analysis history."""

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from backend.config import settings


class DatabaseManager:
    """Manages SQLite storage for analysis jobs, persistent history, and forensic results."""

    def __init__(self, db_path: str = str(settings.DB_PATH)):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create tables and indexes if they do not exist."""
        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    file_size_bytes INTEGER DEFAULT 0,
                    created_at TIMESTAMP NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER DEFAULT 0,
                    current_step TEXT DEFAULT '',
                    error TEXT DEFAULT NULL,
                    verdict TEXT DEFAULT NULL,
                    confidence REAL DEFAULT NULL,
                    raw_score REAL DEFAULT NULL,
                    visual_score REAL DEFAULT NULL,
                    pattern_score REAL DEFAULT NULL,
                    movement_score REAL DEFAULT NULL,
                    stability_status TEXT DEFAULT NULL,
                    stability_delta REAL DEFAULT NULL,
                    summary_explanation TEXT DEFAULT '',
                    result_json TEXT DEFAULT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at DESC)")
            conn.commit()

    def create_record(
        self,
        job_id: str,
        filename: str,
        media_type: str,
        file_size_bytes: int = 0,
        status: str = "queued",
        current_step: str = "Queued for processing",
    ) -> None:
        """Insert a newly queued analysis record."""
        now = datetime.now(timezone.utc).isoformat()
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    id, filename, media_type, file_size_bytes, created_at, status, progress, current_step
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (job_id, filename, media_type, file_size_bytes, now, status, current_step),
            )
            conn.commit()

    def update_progress(self, job_id: str, progress: int, current_step: str) -> None:
        """Update live processing progress and step description."""
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE analyses
                SET status = 'processing', progress = ?, current_step = ?
                WHERE id = ?
                """,
                (progress, current_step, job_id),
            )
            conn.commit()

    def complete_record(
        self,
        job_id: str,
        result: Dict[str, Any],
        verdict: str,
        confidence: Optional[float] = None,
        raw_score: Optional[float] = None,
        visual_score: Optional[float] = None,
        pattern_score: Optional[float] = None,
        movement_score: Optional[float] = None,
        stability_status: Optional[str] = None,
        stability_delta: Optional[float] = None,
        summary_explanation: str = "",
    ) -> None:
        """Mark record as completed with all forensic scores and serialized result payload."""
        result_json_str = json.dumps(result)
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE analyses
                SET status = 'completed',
                    progress = 100,
                    current_step = 'Analysis complete',
                    verdict = ?,
                    confidence = ?,
                    raw_score = ?,
                    visual_score = ?,
                    pattern_score = ?,
                    movement_score = ?,
                    stability_status = ?,
                    stability_delta = ?,
                    summary_explanation = ?,
                    result_json = ?
                WHERE id = ?
                """,
                (
                    verdict,
                    confidence,
                    raw_score,
                    visual_score,
                    pattern_score,
                    movement_score,
                    stability_status,
                    stability_delta,
                    summary_explanation,
                    result_json_str,
                    job_id,
                ),
            )
            conn.commit()

    def fail_record(self, job_id: str, error_msg: str) -> None:
        """Mark record as failed with descriptive error message."""
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE analyses
                SET status = 'failed',
                    current_step = 'Analysis failed',
                    error = ?
                WHERE id = ?
                """,
                (error_msg, job_id),
            )
            conn.commit()

    def get_record(self, job_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve single analysis record by ID."""
        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM analyses WHERE id = ?", (job_id,))
            row = cursor.fetchone()
            if not row:
                return None
            data = dict(row)
            if data["result_json"]:
                try:
                    data["result"] = json.loads(data["result_json"])
                except Exception:
                    data["result"] = None
            else:
                data["result"] = None
            return data

    def list_records(self, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        """List past analyses sorted by recency."""
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT id, filename, media_type, file_size_bytes, created_at, status,
                       verdict, confidence, raw_score, visual_score, pattern_score,
                       movement_score, stability_status, summary_explanation
                FROM analyses
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            )
            return [dict(r) for r in cursor.fetchall()]

    def delete_record(self, job_id: str) -> bool:
        """Delete an analysis record."""
        with self._get_connection() as conn:
            cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (job_id,))
            conn.commit()
            return cursor.rowcount > 0


# Global database instance
db_manager = DatabaseManager()
